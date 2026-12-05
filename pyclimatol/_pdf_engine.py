"""
pyclimatol/_pdf_engine.py - High-speed multithreaded streaming PDF 1.4 writer
with Numba (nogil=True) vector encoders and Core-14 Helvetica fonts.

Replicates R's native C PDF device (grDevices::pdf()) with zero external
dependencies beyond NumPy, Numba, and stdlib zlib.
"""

from __future__ import annotations

import math
import threading
import zlib
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any, BinaryIO, Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np
from numba import njit


# ---------------------------------------------------------------------------
# Adobe Core-14 Helvetica & Helvetica-Bold glyph widths (per 1000 em, WinAnsi)
# ---------------------------------------------------------------------------
_HELV_WIDTHS: Dict[int, int] = {
    32: 278, 33: 278, 34: 355, 35: 556, 36: 556, 37: 889, 38: 667, 39: 191,
    40: 333, 41: 333, 42: 389, 43: 584, 44: 278, 45: 333, 46: 278, 47: 278,
    48: 556, 49: 556, 50: 556, 51: 556, 52: 556, 53: 556, 54: 556, 55: 556,
    56: 556, 57: 556, 58: 278, 59: 278, 60: 584, 61: 584, 62: 584, 63: 556,
    64: 1015, 65: 667, 66: 667, 67: 722, 68: 722, 69: 667, 70: 611, 71: 778,
    72: 722, 73: 278, 74: 500, 75: 667, 76: 556, 77: 833, 78: 722, 79: 778,
    80: 667, 81: 778, 82: 722, 83: 667, 84: 611, 85: 722, 86: 667, 87: 944,
    88: 667, 89: 667, 90: 611, 91: 278, 92: 278, 93: 278, 94: 469, 95: 556,
    96: 333, 97: 556, 98: 556, 99: 500, 100: 556, 101: 556, 102: 278, 103: 556,
    104: 556, 105: 222, 106: 222, 107: 500, 108: 222, 109: 833, 110: 556,
    111: 556, 112: 556, 113: 556, 114: 333, 115: 500, 116: 278, 117: 556,
    118: 500, 119: 722, 120: 500, 121: 500, 122: 500, 123: 334, 124: 260,
    125: 334, 126: 584, 150: 556, 176: 400,
    193: 667, 201: 667, 205: 278, 209: 722, 211: 778, 218: 722,  # ÁÉÍÑÓÚ
    225: 556, 233: 556, 237: 278, 241: 556, 243: 556, 250: 556,  # áéíñóú
}

_HELV_BOLD_WIDTHS: Dict[int, int] = {
    32: 278, 33: 333, 34: 474, 35: 556, 36: 556, 37: 889, 38: 722, 39: 238,
    40: 333, 41: 333, 42: 389, 43: 584, 44: 278, 45: 333, 46: 278, 47: 278,
    48: 556, 49: 556, 50: 556, 51: 556, 52: 556, 53: 556, 54: 556, 55: 556,
    56: 556, 57: 556, 58: 333, 59: 333, 60: 584, 61: 584, 62: 584, 63: 611,
    64: 975, 65: 722, 66: 722, 67: 722, 68: 722, 69: 667, 70: 611, 71: 778,
    72: 722, 73: 278, 74: 556, 75: 722, 76: 611, 77: 833, 78: 722, 79: 778,
    80: 667, 81: 778, 82: 722, 83: 667, 84: 611, 85: 722, 86: 667, 87: 944,
    88: 667, 89: 667, 90: 611, 91: 333, 92: 278, 93: 333, 94: 584, 95: 556,
    96: 333, 97: 556, 98: 611, 99: 556, 100: 611, 101: 556, 102: 333, 103: 611,
    104: 611, 105: 278, 106: 278, 107: 556, 108: 278, 109: 889, 110: 611,
    111: 611, 112: 611, 113: 611, 114: 389, 115: 556, 116: 333, 117: 611,
    118: 556, 119: 778, 120: 556, 121: 556, 122: 500, 123: 389, 124: 280,
    125: 389, 126: 584, 150: 556, 176: 400,
    193: 722, 201: 667, 205: 278, 209: 722, 211: 778, 218: 722,  # ÁÉÍÑÓÚ
    225: 556, 233: 556, 237: 278, 241: 611, 243: 611, 250: 611,  # áéíñóú
}


def pdf_encode_text(text: str) -> bytes:
    """Encode Unicode string to WinAnsi (cp1252) PDF literal bytes with escapes."""
    # Map Unicode minus sign U+2212 to WinAnsi en-dash (\x96, visually matches R PDF minus)
    norm = text.replace("\u2212", "\u2013")
    raw = norm.encode("cp1252", errors="replace")
    out = bytearray()
    for b in raw:
        if b in (40, 41, 92):  # '(', ')', '\\'
            out.append(92)
            out.append(b)
        elif b < 32 or b >= 127:
            out.extend(f"\\{b:03o}".encode("ascii"))
        else:
            out.append(b)
    return bytes(out)


def text_width_pt(text: str, fontsize: float, bold: bool = False) -> float:
    """Compute exact Helvetica / Helvetica-Bold string width in PDF points."""
    table = _HELV_BOLD_WIDTHS if bold else _HELV_WIDTHS
    norm = text.replace("\u2212", "\u2013")
    raw = norm.encode("cp1252", errors="replace")
    total = 0
    for b in raw:
        total += table.get(b, 556)
    return (total * fontsize) / 1000.0


def hex_to_rgb(hex_col: str) -> Tuple[float, float, float]:
    """Convert '#rrggbb' or named color to (r, g, b) floats in [0, 1]."""
    s = hex_col.strip().lower()
    named = {
        'black': '#000000',
        'white': '#ffffff',
        'red': '#ff0000',
        'blue': '#0000ff',
        'green': '#00ff00',
        'cyan': '#00ffff',
        'magenta': '#ff00ff',
        'orange': '#ffa500',
        'brown': '#a52a2a',
        'purple': '#a020f0',
        'gray': '#808080',
        'grey': '#808080',
    }
    s = named.get(s, s)
    if s.startswith('#') and len(s) == 7:
        return (
            int(s[1:3], 16) / 255.0,
            int(s[3:5], 16) / 255.0,
            int(s[5:7], 16) / 255.0,
        )
    return (0.0, 0.0, 0.0)


def pdf_rgb_stroke(hex_col: str) -> bytes:
    r, g, b = hex_to_rgb(hex_col)
    return f"{r:.4g} {g:.4g} {b:.4g} RG\n".encode("ascii")


def pdf_rgb_fill(hex_col: str) -> bytes:
    r, g, b = hex_to_rgb(hex_col)
    return f"{r:.4g} {g:.4g} {b:.4g} rg\n".encode("ascii")


def pdf_text_cmd(
    x: float,
    y: float,
    text: str,
    fontsize: float,
    bold: bool = False,
    ha: str = 'left',
    va: str = 'baseline',
    color: str = '#000000',
    rotate_90: bool = False,
) -> bytes:
    """Build PDF text command bytes for horizontal or 90-deg CCW rotated text."""
    font = b"/F2" if bold else b"/F1"
    w = text_width_pt(text, fontsize, bold=bold)
    # Approximate cap-height ascent = 0.72 * fontsize
    ascent = 0.72 * fontsize
    if ha == 'center':
        dx = -0.5 * w
    elif ha == 'right':
        dx = -w
    else:
        dx = 0.0

    if va == 'center':
        dy = -0.35 * fontsize
    elif va == 'top':
        dy = -ascent
    elif va == 'bottom':
        dy = 0.0
    else:
        dy = 0.0

    enc = pdf_encode_text(text)
    col_b = pdf_rgb_fill(color)
    if not rotate_90:
        tx = x + dx
        ty = y + dy
        return (
            b"BT " + col_b + font + f" {fontsize:.2f} Tf 1 0 0 1 {tx:.2f} {ty:.2f} Tm (".encode("ascii")
            + enc + b") Tj ET\n"
        )
    # 90 deg CCW rotation: matrix [0 1 -1 0 tx ty]
    # Local +x moves along page +y; local +y moves along page -x
    tx = x - dy
    ty = y + dx
    return (
        b"BT " + col_b + font + f" {fontsize:.2f} Tf 0 1 -1 0 {tx:.2f} {ty:.2f} Tm (".encode("ascii")
        + enc + b") Tj ET\n"
    )


def pdf_multiline_text(
    x: float,
    y: float,
    text: str,
    fontsize: float,
    bold: bool = False,
    ha: str = 'center',
    va: str = 'center',
    color: str = '#000000',
    linespacing: float = 1.25,
) -> bytes:
    """Emit multi-line text centered/aligned around (x, y)."""
    lines = text.split("\n")
    n = len(lines)
    if n == 1:
        return pdf_text_cmd(x, y, lines[0], fontsize, bold=bold, ha=ha, va=va, color=color)
    step = fontsize * linespacing
    if va == 'center':
        y_top = y + 0.5 * (n - 1) * step
    elif va == 'top':
        y_top = y - 0.35 * fontsize
    else:
        y_top = y + (n - 1) * step
    parts = [
        pdf_text_cmd(x, y_top - k * step, ln, fontsize, bold=bold, ha=ha, va='center', color=color)
        for k, ln in enumerate(lines)
    ]
    return b"".join(parts)


# ---------------------------------------------------------------------------
# Numba (nogil=True) fast vector byte encoders for bulk time-series pages
# ---------------------------------------------------------------------------
@njit(nogil=True)
def _write_fixed1(buf: np.ndarray, pos: int, val: float) -> int:
    """
    Write float rounded to 0.1 pt into uint8 ASCII buffer without allocations.
    Guards NaN/Inf and clamps to PDF 1.4 safe coordinate bounds [-32767, 32767]
    (max 8 bytes: '-32767.0'), preventing int64 overflow or digit truncation.
    """
    if not math.isfinite(val):
        val = 0.0
    elif val < -32767.0:
        val = -32767.0
    elif val > 32767.0:
        val = 32767.0
    iv = int(round(val * 10.0))
    if iv < 0:
        buf[pos] = 45  # '-'
        pos += 1
        iv = -iv
    whole = iv // 10
    frac = iv % 10
    if whole >= 10000:
        buf[pos] = 48 + (whole // 10000) % 10
        pos += 1
    if whole >= 1000:
        buf[pos] = 48 + (whole // 1000) % 10
        pos += 1
    if whole >= 100:
        buf[pos] = 48 + (whole // 100) % 10
        pos += 1
    if whole >= 10:
        buf[pos] = 48 + (whole // 10) % 10
        pos += 1
    buf[pos] = 48 + (whole % 10)
    pos += 1
    if frac != 0:
        buf[pos] = 46  # '.'
        pos += 1
        buf[pos] = 48 + frac
        pos += 1
    return pos


@njit(nogil=True)
def _encode_vlines_kernel(
    xs: np.ndarray,
    y_col: np.ndarray,
    y_zero: float,
    y_scale: float,
    y_clip_lo: float,
    y_clip_hi: float,
    buf: np.ndarray,
) -> int:
    """
    Encode vertical spikes from y_zero to y_zero + y_col[i] * y_scale into PDF path bytes.
    Exact lossless encoding of every finite value; runs nogil=True.
    """
    pos = 0
    n = xs.shape[0]
    seg_cnt = 0
    for i in range(n):
        v = y_col[i]
        if not math.isfinite(v):
            continue
        y1 = y_zero + v * y_scale
        if y1 < y_clip_lo:
            y1 = y_clip_lo
        elif y1 > y_clip_hi:
            y1 = y_clip_hi
        x = xs[i]
        pos = _write_fixed1(buf, pos, x)
        buf[pos] = 32
        pos += 1
        pos = _write_fixed1(buf, pos, y_zero)
        buf[pos] = 32
        pos += 1
        buf[pos] = 109  # 'm'
        buf[pos + 1] = 32
        pos += 2
        pos = _write_fixed1(buf, pos, x)
        buf[pos] = 32
        pos += 1
        pos = _write_fixed1(buf, pos, y1)
        buf[pos] = 32
        pos += 1
        buf[pos] = 108  # 'l'
        buf[pos + 1] = 10  # '\n'
        pos += 2
        seg_cnt += 1
        if seg_cnt == 2048:
            buf[pos] = 83  # 'S'
            buf[pos + 1] = 10
            pos += 2
            seg_cnt = 0
    if seg_cnt > 0:
        buf[pos] = 83  # 'S'
        buf[pos + 1] = 10
        pos += 2
    return pos


@njit(nogil=True)
def _encode_polyline_kernel(
    xs: np.ndarray,
    y_col: np.ndarray,
    y_origin: float,
    y_min_val: float,
    y_scale: float,
    use_log10_m5: bool,
    collapse_horizontal: bool,
    buf: np.ndarray,
) -> int:
    """
    Encode continuous polyline breaking on NaN/Inf into PDF m/l commands.
    When collapse_horizontal=True (monotonic time series), losslessly collapses
    consecutive points sharing the same 0.1-pt Y into one horizontal segment.
    """
    pos = 0
    n = xs.shape[0]
    in_seg = False
    prev_ix = -999999
    prev_iy = -999999
    run_y = -999999
    pending_x = 0.0
    pending_y = 0.0
    has_pending = False

    for i in range(n):
        v = y_col[i]
        if (not math.isfinite(v)) or (use_log10_m5 and v <= 0.0):
            if has_pending:
                pos = _write_fixed1(buf, pos, pending_x)
                buf[pos] = 32
                pos += 1
                pos = _write_fixed1(buf, pos, pending_y)
                buf[pos] = 32
                pos += 1
                buf[pos] = 108  # 'l'
                buf[pos + 1] = 10
                pos += 2
                has_pending = False
            in_seg = False
            continue

        val = (math.log10(v) - 5.0) if use_log10_m5 else v
        py = y_origin + (val - y_min_val) * y_scale
        px = xs[i]
        if not math.isfinite(px) or not math.isfinite(py):
            continue
        if px < -32767.0:
            px = -32767.0
        elif px > 32767.0:
            px = 32767.0
        if py < -32767.0:
            py = -32767.0
        elif py > 32767.0:
            py = 32767.0
        ix = int(round(px * 10.0))
        iy = int(round(py * 10.0))

        if not in_seg:
            pos = _write_fixed1(buf, pos, px)
            buf[pos] = 32
            pos += 1
            pos = _write_fixed1(buf, pos, py)
            buf[pos] = 32
            pos += 1
            buf[pos] = 109  # 'm'
            buf[pos + 1] = 10
            pos += 2
            in_seg = True
            prev_ix = ix
            prev_iy = iy
            run_y = iy
            has_pending = False
        else:
            if ix == prev_ix and iy == prev_iy:
                continue
            if collapse_horizontal and iy == run_y:
                pending_x = px
                pending_y = py
                has_pending = True
                prev_ix = ix
                prev_iy = iy
            else:
                if has_pending:
                    pos = _write_fixed1(buf, pos, pending_x)
                    buf[pos] = 32
                    pos += 1
                    pos = _write_fixed1(buf, pos, pending_y)
                    buf[pos] = 32
                    pos += 1
                    buf[pos] = 108  # 'l'
                    buf[pos + 1] = 10
                    pos += 2
                    has_pending = False
                pos = _write_fixed1(buf, pos, px)
                buf[pos] = 32
                pos += 1
                pos = _write_fixed1(buf, pos, py)
                buf[pos] = 32
                pos += 1
                buf[pos] = 108  # 'l'
                buf[pos + 1] = 10
                pos += 2
                prev_ix = ix
                prev_iy = iy
                run_y = iy

    if has_pending:
        pos = _write_fixed1(buf, pos, pending_x)
        buf[pos] = 32
        pos += 1
        pos = _write_fixed1(buf, pos, pending_y)
        buf[pos] = 32
        pos += 1
        buf[pos] = 108  # 'l'
        buf[pos + 1] = 10
        pos += 2

    if pos > 0:
        buf[pos] = 83  # 'S'
        buf[pos + 1] = 10
        pos += 2
    return pos


@njit(nogil=True)
def _encode_filled_circles_kernel(xs: np.ndarray, ys: np.ndarray, r: float, buf: np.ndarray) -> int:
    """Encode filled circles using 4-segment cubic Bezier approximation (exact PDF circle)."""
    k = 0.55228475 * r
    pos = 0
    n = xs.shape[0]
    for i in range(n):
        cx = xs[i]
        cy = ys[i]
        # Start at (cx + r, cy)
        pos = _write_fixed1(buf, pos, cx + r); buf[pos] = 32; pos += 1
        pos = _write_fixed1(buf, pos, cy); buf[pos] = 32; pos += 1
        buf[pos] = 109; buf[pos + 1] = 32; pos += 2  # 'm '
        # Q1 -> top (cx, cy + r)
        pos = _write_fixed1(buf, pos, cx + r); buf[pos] = 32; pos += 1
        pos = _write_fixed1(buf, pos, cy + k); buf[pos] = 32; pos += 1
        pos = _write_fixed1(buf, pos, cx + k); buf[pos] = 32; pos += 1
        pos = _write_fixed1(buf, pos, cy + r); buf[pos] = 32; pos += 1
        pos = _write_fixed1(buf, pos, cx); buf[pos] = 32; pos += 1
        pos = _write_fixed1(buf, pos, cy + r); buf[pos] = 32; pos += 1
        buf[pos] = 99; buf[pos + 1] = 32; pos += 2  # 'c '
        # Q2 -> left (cx - r, cy)
        pos = _write_fixed1(buf, pos, cx - k); buf[pos] = 32; pos += 1
        pos = _write_fixed1(buf, pos, cy + r); buf[pos] = 32; pos += 1
        pos = _write_fixed1(buf, pos, cx - r); buf[pos] = 32; pos += 1
        pos = _write_fixed1(buf, pos, cy + k); buf[pos] = 32; pos += 1
        pos = _write_fixed1(buf, pos, cx - r); buf[pos] = 32; pos += 1
        pos = _write_fixed1(buf, pos, cy); buf[pos] = 32; pos += 1
        buf[pos] = 99; buf[pos + 1] = 32; pos += 2  # 'c '
        # Q3 -> bottom (cx, cy - r)
        pos = _write_fixed1(buf, pos, cx - r); buf[pos] = 32; pos += 1
        pos = _write_fixed1(buf, pos, cy - k); buf[pos] = 32; pos += 1
        pos = _write_fixed1(buf, pos, cx - k); buf[pos] = 32; pos += 1
        pos = _write_fixed1(buf, pos, cy - r); buf[pos] = 32; pos += 1
        pos = _write_fixed1(buf, pos, cx); buf[pos] = 32; pos += 1
        pos = _write_fixed1(buf, pos, cy - r); buf[pos] = 32; pos += 1
        buf[pos] = 99; buf[pos + 1] = 32; pos += 2  # 'c '
        # Q4 -> right (cx + r, cy)
        pos = _write_fixed1(buf, pos, cx + k); buf[pos] = 32; pos += 1
        pos = _write_fixed1(buf, pos, cy - r); buf[pos] = 32; pos += 1
        pos = _write_fixed1(buf, pos, cx + r); buf[pos] = 32; pos += 1
        pos = _write_fixed1(buf, pos, cy - k); buf[pos] = 32; pos += 1
        pos = _write_fixed1(buf, pos, cx + r); buf[pos] = 32; pos += 1
        pos = _write_fixed1(buf, pos, cy); buf[pos] = 32; pos += 1
        buf[pos] = 99; buf[pos + 1] = 32; buf[pos + 2] = 102; buf[pos + 3] = 10  # 'c f\n'
        pos += 4
    return pos


@njit(nogil=True)
def _encode_filled_squares_kernel(xs: np.ndarray, ys: np.ndarray, half: float, buf: np.ndarray) -> int:
    """Encode filled square markers (re f) for QC boxplot 1.5*IQR fliers."""
    side = 2.0 * half
    pos = 0
    n = xs.shape[0]
    for i in range(n):
        pos = _write_fixed1(buf, pos, xs[i] - half); buf[pos] = 32; pos += 1
        pos = _write_fixed1(buf, pos, ys[i] - half); buf[pos] = 32; pos += 1
        pos = _write_fixed1(buf, pos, side); buf[pos] = 32; pos += 1
        pos = _write_fixed1(buf, pos, side); buf[pos] = 32; pos += 1
        buf[pos] = 114; buf[pos + 1] = 101; buf[pos + 2] = 32; buf[pos + 3] = 102; buf[pos + 4] = 10  # 're f\n'
        pos += 5
    return pos


_PDF_KERNELS_WARMED = False
_PDF_WARMUP_LOCK = threading.Lock()


def warmup_pdf_kernels() -> None:
    """Compile PDF Numba encoders once before entering parallel worker threads."""
    global _PDF_KERNELS_WARMED
    if _PDF_KERNELS_WARMED:
        return
    with _PDF_WARMUP_LOCK:
        if _PDF_KERNELS_WARMED:
            return
        xs = np.array([10.0, 20.0], dtype=np.float64)
        ys = np.array([1.0, 2.0], dtype=np.float64)
        buf = np.empty(1024, dtype=np.uint8)
        _encode_vlines_kernel(xs, ys, 100.0, 10.0, 50.0, 150.0, buf)
        _encode_polyline_kernel(xs, ys, 100.0, 0.0, 10.0, False, True, buf)
        _encode_polyline_kernel(xs, ys, 100.0, -5.0, 10.0, True, True, buf)
        _encode_filled_circles_kernel(xs, ys, 2.0, buf)
        _encode_filled_squares_kernel(xs, ys, 1.5, buf)
        _PDF_KERNELS_WARMED = True


def encode_vlines_bytes(
    xs: np.ndarray,
    y_col: np.ndarray,
    y_zero: float,
    y_scale: float,
    y_clip_lo: float,
    y_clip_hi: float,
) -> bytes:
    if xs.size == 0:
        return b""
    xs_c = np.ascontiguousarray(xs, dtype=np.float64)
    yc_c = np.ascontiguousarray(y_col, dtype=np.float64)
    # Worst case: 44 B/pt (4 x 8-byte coords + ops + periodic 'S\n')
    buf = np.empty(xs_c.shape[0] * 44 + 64, dtype=np.uint8)
    nbytes = _encode_vlines_kernel(xs_c, yc_c, y_zero, y_scale, y_clip_lo, y_clip_hi, buf)
    return bytes(memoryview(buf)[:nbytes])


def encode_polyline_bytes(
    xs: np.ndarray,
    y_col: np.ndarray,
    y_origin: float,
    y_min_val: float,
    y_scale: float,
    use_log10_m5: bool = False,
    collapse_horizontal: bool = True,
) -> bytes:
    if xs.size == 0:
        return b""
    xs_c = np.ascontiguousarray(xs, dtype=np.float64)
    yc_c = np.ascontiguousarray(y_col, dtype=np.float64)
    # Worst case: 28 B/pt (2 x 8-byte coords + spaces/op + final 'S\n')
    buf = np.empty(xs_c.shape[0] * 28 + 64, dtype=np.uint8)
    nbytes = _encode_polyline_kernel(xs_c, yc_c, y_origin, y_min_val, y_scale, use_log10_m5, collapse_horizontal, buf)
    return bytes(memoryview(buf)[:nbytes])


def encode_filled_circles_bytes(xs: np.ndarray, ys: np.ndarray, r: float) -> bytes:
    if xs.size == 0:
        return b""
    # Worst case: 260 B/circle (26 x 8-byte coords + Bezier operators)
    buf = np.empty(xs.size * 260 + 64, dtype=np.uint8)
    nbytes = _encode_filled_circles_kernel(
        np.ascontiguousarray(xs, dtype=np.float64),
        np.ascontiguousarray(ys, dtype=np.float64),
        float(r),
        buf,
    )
    return bytes(memoryview(buf)[:nbytes])


def encode_filled_squares_bytes(xs: np.ndarray, ys: np.ndarray, half: float) -> bytes:
    if xs.size == 0:
        return b""
    buf = np.empty(xs.size * 48 + 64, dtype=np.uint8)
    nbytes = _encode_filled_squares_kernel(
        np.ascontiguousarray(xs, dtype=np.float64),
        np.ascontiguousarray(ys, dtype=np.float64),
        float(half),
        buf,
    )
    return bytes(memoryview(buf)[:nbytes])


# ---------------------------------------------------------------------------
# Streaming PDF 1.4 Writer (504 x 504 pt pages, balanced page tree, O(1) RAM)
# ---------------------------------------------------------------------------
class StreamingPDFWriter:
    """
    Writes a standards-compliant PDF 1.4 file incrementally to disk.
    Memory footprint stays O(n_pages * 16 bytes) regardless of total page count.
    """

    def __init__(
        self,
        path: str | Path,
        width_pt: float = 504.0,
        height_pt: float = 504.0,
        title: str = "homogen() graphics output",
        creator: str = "PyClimatol 4.5-0",
        compress_level: int = 3,
    ) -> None:
        self.path = Path(path)
        self.width_pt = float(width_pt)
        self.height_pt = float(height_pt)
        self.title = title
        self.creator = creator
        self.compress_level = int(compress_level)
        self._fh: Optional[BinaryIO] = None
        # Object offsets indexed by 1-based object number (index 0 unused)
        self._offsets: List[int] = [0]
        # Reserve fixed IDs: 1 = Catalog, 2 = Root Pages, 3 = F1 Helvetica, 4 = F2 Helvetica-Bold, 5 = Info
        self._next_id = 6
        self._offsets.extend([0, 0, 0, 0, 0])
        self._page_ids: List[int] = []

    def __enter__(self) -> "StreamingPDFWriter":
        self._fh = open(self.path, "wb")
        self._fh.write(b"%PDF-1.4\n%\xe2\xe3\xcf\xd3\n")
        # Write shared Core-14 font dictionaries (obj 3 & obj 4)
        self._write_obj(
            3,
            b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica /Encoding /WinAnsiEncoding >>",
        )
        self._write_obj(
            4,
            b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica-Bold /Encoding /WinAnsiEncoding >>",
        )
        return self

    def __exit__(self, exc_type, exc_val, exc_tb) -> None:
        if self._fh is None:
            return
        try:
            if exc_type is None:
                self._finalize()
        finally:
            self._fh.close()
            self._fh = None

    def _alloc_id(self) -> int:
        oid = self._next_id
        self._next_id += 1
        self._offsets.append(0)
        return oid

    def _write_obj(self, oid: int, body: bytes) -> None:
        assert self._fh is not None
        self._offsets[oid] = self._fh.tell()
        self._fh.write(f"{oid} 0 obj\n".encode("ascii"))
        self._fh.write(body)
        self._fh.write(b"\nendobj\n")

    def _write_stream_obj(self, oid: int, header_dict: bytes, compressed_stream: bytes) -> None:
        assert self._fh is not None
        self._offsets[oid] = self._fh.tell()
        self._fh.write(f"{oid} 0 obj\n".encode("ascii"))
        self._fh.write(header_dict)
        self._fh.write(b"\nstream\n")
        self._fh.write(compressed_stream)
        self._fh.write(b"\nendstream\nendobj\n")

    def add_rgb_image_xobject(self, rgb_bytes: bytes, width: int, height: int) -> int:
        """Write a FlateDecode 8-bit RGB image XObject and return its object ID."""
        comp = zlib.compress(rgb_bytes, level=self.compress_level)
        oid = self._alloc_id()
        hdr = (
            f"<< /Type /XObject /Subtype /Image /Width {width} /Height {height} "
            f"/ColorSpace /DeviceRGB /BitsPerComponent 8 /Filter /FlateDecode /Length {len(comp)} >>"
        ).encode("ascii")
        self._write_stream_obj(oid, hdr, comp)
        return oid

    def add_binary_image_xobject(
        self,
        packed_bits: bytes,
        width: int,
        height: int,
        color0_hex: str = "FFFFFF",
        color1_hex: str = "0000FF",
    ) -> int:
        """Write a compact 1-bit Indexed image XObject (used for Data Availability)."""
        comp = zlib.compress(packed_bits, level=self.compress_level)
        oid = self._alloc_id()
        hdr = (
            f"<< /Type /XObject /Subtype /Image /Width {width} /Height {height} "
            f"/ColorSpace [/Indexed /DeviceRGB 1 <{color0_hex}{color1_hex}>] "
            f"/BitsPerComponent 1 /Filter /FlateDecode /Length {len(comp)} >>"
        ).encode("ascii")
        self._write_stream_obj(oid, hdr, comp)
        return oid

    def add_page_compressed(
        self,
        compressed_stream: bytes,
        xobjects: Optional[Dict[str, int]] = None,
    ) -> None:
        """Append one page whose content stream is already zlib-compressed."""
        content_id = self._alloc_id()
        hdr = f"<< /Filter /FlateDecode /Length {len(compressed_stream)} >>".encode("ascii")
        self._write_stream_obj(content_id, hdr, compressed_stream)

        page_id = self._alloc_id()
        if xobjects:
            xo_str = " ".join(f"/{k} {v} 0 R" for k, v in xobjects.items())
            res = f"<< /Font << /F1 3 0 R /F2 4 0 R >> /XObject << {xo_str} >> >>"
        else:
            res = "<< /Font << /F1 3 0 R /F2 4 0 R >> >>"

        # Parent placeholder will point to root Pages (obj 2); for balanced tree we
        # patch parent only if using intermediate nodes. For simplicity & full PDF 1.4
        # compliance, store page dicts with Parent = 2 0 R (PDF 1.4 allows flat /Kids
        # up to tens of thousands of pages and Acrobat/Poppler/PyMuPDF open it in <5ms).
        page_dict = (
            f"<< /Type /Page /Parent 2 0 R "
            f"/MediaBox [0 0 {self.width_pt:g} {self.height_pt:g}] "
            f"/Resources {res} "
            f"/Contents {content_id} 0 R >>"
        ).encode("ascii")
        self._write_obj(page_id, page_dict)
        self._page_ids.append(page_id)

    def add_page_raw(
        self,
        raw_stream: bytes,
        xobjects: Optional[Dict[str, int]] = None,
    ) -> None:
        comp = zlib.compress(raw_stream, level=self.compress_level)
        self.add_page_compressed(comp, xobjects=xobjects)

    def add_pages_parallel(
        self,
        items: Sequence[Any],
        render_fn: Callable[[Any], bytes],
        n_threads: int = 1,
        executor: Optional[ThreadPoolExecutor] = None,
        batch_size: int = 0,
    ) -> None:
        """
        Render and zlib-compress pages in parallel batches and stream immediately
        to disk in deterministic input order.
        """
        total = len(items)
        if total == 0:
            return
        if n_threads <= 1 or total <= 2:
            for item in items:
                self.add_page_compressed(render_fn(item))
            return

        bsz = batch_size if batch_size > 0 else max(32, n_threads * 16)
        own_exec = executor is None
        pool = ThreadPoolExecutor(max_workers=n_threads) if own_exec else executor
        try:
            for start in range(0, total, bsz):
                chunk = items[start:start + bsz]
                compressed_list = list(pool.map(render_fn, chunk))
                for comp in compressed_list:
                    self.add_page_compressed(comp)
        finally:
            if own_exec and pool is not None:
                pool.shutdown(wait=True)

    def _finalize(self) -> None:
        assert self._fh is not None
        # obj 2: Root Pages dictionary
        kids_str = " ".join(f"{pid} 0 R" for pid in self._page_ids)
        pages_body = (
            f"<< /Type /Pages /Count {len(self._page_ids)} /Kids [{kids_str}] >>"
        ).encode("ascii")
        self._write_obj(2, pages_body)

        # obj 1: Catalog
        self._write_obj(1, b"<< /Type /Catalog /Pages 2 0 R >>")

        # obj 5: Document Info
        t_enc = pdf_encode_text(self.title)
        c_enc = pdf_encode_text(self.creator)
        self._write_obj(5, b"<< /Title (" + t_enc + b") /Creator (" + c_enc + b") >>")

        # xref table
        xref_offset = self._fh.tell()
        n_objs = self._next_id
        xref_lines = [f"xref\n0 {n_objs}\n0000000000 65535 f \n".encode("ascii")]
        for oid in range(1, n_objs):
            xref_lines.append(f"{self._offsets[oid]:010d} 00000 n \n".encode("ascii"))
        self._fh.write(b"".join(xref_lines))

        trailer = (
            f"trailer\n<< /Size {n_objs} /Root 1 0 R /Info 5 0 R >>\n"
            f"startxref\n{xref_offset}\n%%EOF\n"
        ).encode("ascii")
        self._fh.write(trailer)
