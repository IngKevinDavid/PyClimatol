"""
pyclimatol/graphics.py - High-speed native streaming PDF 1.4 diagnostic graphics
with exact visual and structural parity to R climatol 4.5-0 (clihomog.R L1437-2758).

Uses Numba (nogil=True) vector encoders + multithreaded zlib compression via
pyclimatol._pdf_engine (zero Matplotlib overhead, Core-14 Helvetica fonts,
bounded streaming RAM, bit-for-bit deterministic across n_threads).
"""

from __future__ import annotations

import colorsys
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
import math
import re
import zlib
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
from scipy.cluster.hierarchy import dendrogram

from ._pdf_engine import (
    StreamingPDFWriter,
    encode_filled_circles_bytes,
    encode_filled_squares_bytes,
    encode_polyline_bytes,
    encode_vlines_bytes,
    hex_to_rgb,
    pdf_multiline_text,
    pdf_rgb_fill,
    pdf_rgb_stroke,
    pdf_text_cmd,
    warmup_pdf_kernels,
)
from ._world_map import _load_world_borders


# Exact R climatol 4.5-0 color palette (clihomog.R lines 1315-1319)
_C1 = '#000000'  # black
_C2 = '#ff0000'  # red
_C3 = '#008b00'  # green4
_C4 = '#0000ff'  # blue
_C5 = '#00cdcd'  # cyan3
_C6 = '#ff00ff'  # magenta
_C7 = '#ee9a00'  # orange2
_C8 = '#a52a2a'  # brown

_COLORES = [_C1, _C2, _C3, _C4, _C5, _C6, _C7, _C8]
_COLORES2 = _COLORES + [
    '#a020f0',  # purple
    '#00688b',  # deepskyblue4
    '#20b2aa',  # lightseagreen
    '#66cd00',  # chartreuse3
    '#d2691e',  # chocolate
    '#cdad00',  # gold3
    '#0000cd',  # mediumblue
    '#66cdaa',  # mediumaquamarine
]
_SDIF_FILL = '#ccff80'    # R hsv(0.2, 0.5, 1)
_SANOM_GREEN = '#00ff00'  # R 'green'

# Standard R pdf() square page geometry (7 x 7 inches = 504 x 504 pt)
_PAGE_W = 504.0
_PAGE_H = 504.0
# Standard plot box (matches R par(mar=c(5.1, 4.1, 4.1, 2.1)))
_BOX_STD = (70.0, 74.0, 474.0, 438.0)     # x0, y0, x1, y1
_BOX_ANOM = (70.0, 74.0, 460.0, 438.0)    # extra right room for min.d./n.ref.
_BOX_FINAL_TOP = (70.0, 256.0, 474.0, 438.0)
_BOX_FINAL_BOT = (70.0, 74.0, 474.0, 256.0)
_COMPRESS_LEVEL = 3


# ---------------------------------------------------------------------------
# Color, tick, histogram, and moving-filter utilities (exact R semantics)
# ---------------------------------------------------------------------------
def _parse_r_color(col: Optional[str], default: str = '#666666') -> str:
    if not col:
        return default
    s = str(col).strip()
    m = re.match(r'^gr[ae]y\s*\(\s*([0-9]*\.?[0-9]+)\s*\)$', s, flags=re.IGNORECASE)
    if m:
        val = max(0.0, min(1.0, float(m.group(1))))
        v = int(round(val * 255))
        return f'#{v:02x}{v:02x}{v:02x}'
    r_named = {
        'green4': _C3,
        'cyan3': _C5,
        'orange2': _C7,
        'deepskyblue4': '#00688b',
        'chartreuse3': '#66cd00',
        'gold3': '#cdad00',
    }
    return r_named.get(s.lower(), s)


def _r_rainbow_rev_rgb(n: int = 16) -> np.ndarray:
    """Return (n, 3) uint8 RGB array replicating R rev(rainbow(n, start=0, end=2/3))."""
    out = np.zeros((max(1, n), 3), dtype=np.uint8)
    if n <= 1:
        out[0] = (0, 0, 255)
        return out
    for k in range(n):
        hue = (2.0 / 3.0) * (1.0 - float(k) / float(n - 1))
        r, g, b = colorsys.hsv_to_rgb(hue, 1.0, 1.0)
        out[k] = (int(round(r * 255)), int(round(g * 255)), int(round(b * 255)))
    return out


def _r_pretty(lo: float, hi: float, n: int = 5) -> np.ndarray:
    if not np.isfinite(lo) or not np.isfinite(hi):
        return np.array([0.0, 1.0])
    if hi <= lo:
        delta = abs(lo) * 0.1 if lo != 0.0 else 1.0
        lo, hi = lo - delta, hi + delta
    raw_step = (hi - lo) / max(1, n)
    mag = 10.0 ** math.floor(math.log10(raw_step))
    norm = raw_step / mag
    if norm <= 1.4:
        step = 1.0 * mag
    elif norm <= 3.0:
        step = 2.0 * mag
    elif norm <= 7.0:
        step = 5.0 * mag
    else:
        step = 10.0 * mag
    start = math.floor(lo / step) * step
    stop = math.ceil(hi / step) * step
    n_steps = max(1, int(round((stop - start) / step)))
    arr = start + np.arange(n_steps + 1, dtype=np.float64) * step
    arr[np.abs(arr) < step * 1e-10] = 0.0
    return arr


def _r_hist_breaks(vals: np.ndarray, nbins: Optional[int] = None) -> np.ndarray:
    vmin = float(np.min(vals))
    vmax = float(np.max(vals))
    n_target = max(1, int(math.ceil(math.log2(max(1, vals.size)) + 1.0))) if nbins is None else max(1, int(nbins))
    return _r_pretty(vmin, vmax, n=n_target)


def _r_hist_counts(vals: np.ndarray, breaks: np.ndarray) -> np.ndarray:
    k = len(breaks) - 1
    if k <= 0 or vals.size == 0:
        return np.zeros(max(0, k), dtype=np.int64)
    in_range = vals[(vals >= breaks[0]) & (vals <= breaks[-1])]
    if in_range.size == 0:
        return np.zeros(k, dtype=np.int64)
    idx = np.searchsorted(breaks, in_range, side='left') - 1
    idx = np.clip(idx, 0, k - 1)
    return np.bincount(idx, minlength=k)


def _r_boxplot_stats_fallback(col: np.ndarray, coef: float = 1.5) -> Optional[Dict[str, Any]]:
    v = col[np.isfinite(col)]
    n = v.size
    if n == 0:
        return None
    v = np.sort(v)
    n4 = float((n + 3) // 2) / 2.0
    d = (1.0, n4, (n + 1.0) / 2.0, n + 1.0 - n4, float(n))
    five = [0.5 * (float(v[int(math.floor(dk)) - 1]) + float(v[int(math.ceil(dk)) - 1])) for dk in d]
    q1, med, q3 = five[1], five[2], five[3]
    iqr = q3 - q1
    out_mask = (v < q1 - coef * iqr) | (v > q3 + coef * iqr)
    inside = v[~out_mask]
    return {
        'med': med,
        'q1': q1,
        'q3': q3,
        'whislo': float(inside[0]) if inside.size > 0 else q1,
        'whishi': float(inside[-1]) if inside.size > 0 else q3,
        'fliers': v[out_mask].copy(),
    }


def _r_pad(lo: float, hi: float, frac: float = 0.04) -> Tuple[float, float]:
    span = hi - lo
    if span <= 0.0 or not np.isfinite(span):
        pad = abs(lo) * frac if lo != 0.0 else 0.5
        return lo - pad, hi + pad
    pad = span * frac
    return lo - pad, hi + pad


def _fmt_num(v: float) -> str:
    if abs(v) < 1e-12:
        return "0"
    if abs(v - round(v)) < 1e-9:
        val = int(round(v))
        return f"\u2212{-val}" if val < 0 else str(val)
    s = f"{abs(v):g}"
    return f"\u2212{s}" if v < 0 else s


def _fmt_log_tick(exp: int) -> str:
    return f"1e+{exp:02d}" if exp >= 0 else f"1e\u2212{-exp:02d}"


def _centered_moving_filter(y: np.ndarray, window: int) -> np.ndarray:
    """Vectorized centered moving sum replicating R's stats::filter(y, rep(1, w), sides=2)."""
    n = y.shape[0]
    if window <= 1:
        return y.astype(np.float64, copy=True)
    if window > n:
        return np.full_like(y, np.nan, dtype=np.float64)

    half_left = (window - 1) // 2
    half_right = window - 1 - half_left

    if y.ndim == 1:
        arr = np.asarray(y, dtype=np.float64)
        nan_mask = np.isnan(arr)
        clean = np.where(nan_mask, 0.0, arr)
        cs = np.concatenate(([0.0], np.cumsum(clean, dtype=np.float64)))
        cn = np.concatenate(([0], np.cumsum(nan_mask.astype(np.int32))))
        sums = cs[window:] - cs[:-window]
        nans = cn[window:] - cn[:-window]
        out = np.full(n, np.nan, dtype=np.float64)
        out[half_left:n - half_right] = np.where(nans == 0, sums, np.nan)
        return out

    arr2 = np.asarray(y, dtype=np.float64)
    nan_mask = np.isnan(arr2)
    clean = np.where(nan_mask, 0.0, arr2)
    cs = np.vstack((np.zeros((1, arr2.shape[1]), dtype=np.float64), np.cumsum(clean, axis=0, dtype=np.float64)))
    cn = np.vstack((np.zeros((1, arr2.shape[1]), dtype=np.int32), np.cumsum(nan_mask.astype(np.int32), axis=0)))
    sums = cs[window:, :] - cs[:-window, :]
    nans = cn[window:, :] - cn[:-window, :]
    out2 = np.full(arr2.shape, np.nan, dtype=np.float64)
    out2[half_left:n - half_right, :] = np.where(nans == 0, sums, np.nan)
    return out2


# ---------------------------------------------------------------------------
# Precomputed Time-Axis & Low-Level PDF Primitive Helpers
# ---------------------------------------------------------------------------
def _dates_to_ordinals(x_dates: Sequence[Any]) -> Tuple[np.ndarray, bool]:
    """Convert DatetimeIndex/datetime sequence to float64 days (or index if numeric)."""
    if len(x_dates) == 0:
        return np.empty(0, dtype=np.float64), False
    first = x_dates[0]
    if hasattr(first, 'year'):
        # Convert via timestamp / ordinal days accurately (handles subdaily too)
        vals = np.empty(len(x_dates), dtype=np.float64)
        for i, dt in enumerate(x_dates):
            vals[i] = float(dt.toordinal()) + (
                getattr(dt, 'hour', 0) * 3600.0
                + getattr(dt, 'minute', 0) * 60.0
                + getattr(dt, 'second', 0)
            ) / 86400.0
        return vals, True
    return np.asarray(x_dates, dtype=np.float64), False


def _compute_time_axis(
    t_vals: np.ndarray,
    is_date: bool,
    x0: float,
    x1: float,
) -> Tuple[np.ndarray, List[Tuple[float, str]]]:
    """Map time vector onto [x0, x1] with 4% R padding and compute R axis.Date ticks."""
    if t_vals.size == 0:
        return np.empty(0, dtype=np.float64), []
    t_lo, t_hi = _r_pad(float(t_vals[0]), float(t_vals[-1]), 0.04)
    span = max(1e-9, t_hi - t_lo)
    w = x1 - x0
    xs_px = x0 + (t_vals - t_lo) * (w / span)

    ticks: List[Tuple[float, str]] = []
    if is_date:
        d0 = datetime.fromordinal(max(1, int(math.floor(t_lo))))
        d1 = datetime.fromordinal(max(1, int(math.ceil(t_hi))))
        yr_span = (t_hi - t_lo) / 365.25
        if yr_span >= 3.0:
            yr_ticks = _r_pretty(float(d0.year), float(d1.year + 1), n=5)
            yr_ints = sorted({int(round(y)) for y in yr_ticks if abs(y - round(y)) < 1e-6})
            for yr in yr_ints:
                if yr < 1:
                    continue
                ord_v = float(datetime(yr, 1, 1).toordinal())
                if t_lo <= ord_v <= t_hi:
                    ticks.append((x0 + (ord_v - t_lo) * (w / span), str(yr)))
        elif yr_span >= 0.6:
            # Step every 3 or 6 months
            step_m = 6 if yr_span >= 1.5 else 3
            y, m = d0.year, 1
            while y <= d1.year + 1:
                ord_v = float(datetime(y, m, 1).toordinal())
                if t_lo <= ord_v <= t_hi:
                    ticks.append((x0 + (ord_v - t_lo) * (w / span), f"{y}-{m:02d}"))
                m += step_m
                if m > 12:
                    m -= 12
                    y += 1
        else:
            raw_t = _r_pretty(t_lo, t_hi, n=5)
            for tv in raw_t:
                if t_lo <= tv <= t_hi:
                    dt = datetime.fromordinal(max(1, int(round(tv))))
                    ticks.append((x0 + (tv - t_lo) * (w / span), dt.strftime("%Y-%m-%d")))
    else:
        for tv in _r_pretty(t_lo, t_hi, n=5):
            if t_lo <= tv <= t_hi:
                ticks.append((x0 + (tv - t_lo) * (w / span), _fmt_num(tv)))

    return np.ascontiguousarray(xs_px, dtype=np.float64), ticks


def _pdf_box_frame(x0: float, y0: float, x1: float, y1: float, lw: float = 0.75) -> bytes:
    return (
        f"q 0 0 0 RG {lw:.2f} w [] 0 d "
        f"{x0:.2f} {y0:.2f} {x1 - x0:.2f} {y1 - y0:.2f} re S Q\n"
    ).encode("ascii")


def _pdf_dotted_grid(
    x0: float,
    y0: float,
    x1: float,
    y1: float,
    x_positions: Sequence[float],
    y_positions: Sequence[float],
    grd_hex: str,
) -> bytes:
    if not x_positions and not y_positions:
        return b""
    parts = [b"q ", pdf_rgb_stroke(grd_hex), b"0.7 w [1 3] 0 d\n"]
    for xp in x_positions:
        if x0 < xp < x1:
            parts.append(f"{xp:.2f} {y0:.2f} m {xp:.2f} {y1:.2f} l\n".encode("ascii"))
    for yp in y_positions:
        if y0 < yp < y1:
            parts.append(f"{x0:.2f} {yp:.2f} m {x1:.2f} {yp:.2f} l\n".encode("ascii"))
    parts.append(b"S Q\n")
    return b"".join(parts)


def _pdf_x_ticks(
    ticks: Sequence[Tuple[float, str]],
    y0: float,
    tick_fs: float,
    tick_len: float = 5.5,
    rotate_90: bool = False,
) -> bytes:
    parts = [b"q 0 0 0 RG 0.75 w [] 0 d\n"]
    for xp, _ in ticks:
        parts.append(f"{xp:.2f} {y0:.2f} m {xp:.2f} {y0 - tick_len:.2f} l\n".encode("ascii"))
    parts.append(b"S Q\n")
    for xp, lbl in ticks:
        if not lbl:
            continue
        if rotate_90:
            parts.append(
                pdf_text_cmd(xp, y0 - tick_len - 4.0, lbl, tick_fs, ha='right', va='center', rotate_90=True)
            )
        else:
            parts.append(
                pdf_text_cmd(xp, y0 - tick_len - tick_fs * 1.02, lbl, tick_fs, ha='center', va='baseline')
            )
    return b"".join(parts)


def _pdf_y_ticks(
    ticks: Sequence[Tuple[float, str]],
    x0: float,
    tick_fs: float,
    tick_len: float = 5.5,
    rotate_90: bool = False,
) -> bytes:
    parts = [b"q 0 0 0 RG 0.75 w [] 0 d\n"]
    for yp, _ in ticks:
        parts.append(f"{x0:.2f} {yp:.2f} m {x0 - tick_len:.2f} {yp:.2f} l\n".encode("ascii"))
    parts.append(b"S Q\n")
    for yp, lbl in ticks:
        if not lbl:
            continue
        if rotate_90:
            parts.append(
                pdf_text_cmd(x0 - tick_len - 6.0, yp, lbl, tick_fs, ha='center', va='bottom', rotate_90=True)
            )
        else:
            parts.append(
                pdf_text_cmd(x0 - tick_len - 4.5, yp, lbl, tick_fs, ha='right', va='center')
            )
    return b"".join(parts)


def _pdf_open_axes_lines(x0: float, y0: float, x1: float, y1: float, show_bottom: bool = True) -> bytes:
    """Base-R open left (+ optional bottom) axis spines slightly offset outward."""
    parts = [b"q 0 0 0 RG 0.75 w [] 0 d\n"]
    parts.append(f"{x0 - 4.0:.2f} {y0:.2f} m {x0 - 4.0:.2f} {y1:.2f} l S\n".encode("ascii"))
    if show_bottom:
        parts.append(f"{x0:.2f} {y0 - 4.0:.2f} m {x1:.2f} {y0 - 4.0:.2f} l S\n".encode("ascii"))
    parts.append(b"Q\n")
    return b"".join(parts)


def _build_text_page_compressed(
    top_text: str,
    bottom_text: str,
    top_size: float = 34.0,
    bottom_size: float = 24.0,
    top_y_norm: float = 0.4,
    bottom_y_norm: float = -0.3,
) -> bytes:
    """Render blank 504x504 cover / divider page matching R plot(-1:1, -1:1, type='n')."""
    # Map [-1, 1] onto [40, 464]
    y_top = 252.0 + top_y_norm * 212.0
    y_bot = 252.0 + bottom_y_norm * 212.0
    raw = (
        pdf_multiline_text(252.0, y_top, top_text, top_size, bold=False, ha='center', va='center')
        + pdf_multiline_text(252.0, y_bot, bottom_text, bottom_size, bold=False, ha='center', va='center', linespacing=1.22)
    )
    return zlib.compress(raw, level=_COMPRESS_LEVEL)


def _pdf_pch_marker(cx: float, cy: float, pch: int, r: float, col_hex: str) -> bytes:
    """Render exact R pch=1..9 vector marker centered at (cx, cy) with radius r."""
    stroke = pdf_rgb_stroke(col_hex)
    if pch == 1:
        # Open circle (4-segment Bezier)
        k = 0.55228475 * r
        return (
            b"q " + stroke + b"0.9 w "
            + f"{cx+r:.2f} {cy:.2f} m "
              f"{cx+r:.2f} {cy+k:.2f} {cx+k:.2f} {cy+r:.2f} {cx:.2f} {cy+r:.2f} c "
              f"{cx-k:.2f} {cy+r:.2f} {cx-r:.2f} {cy+k:.2f} {cx-r:.2f} {cy:.2f} c "
              f"{cx-r:.2f} {cy-k:.2f} {cx-k:.2f} {cy-r:.2f} {cx:.2f} {cy-r:.2f} c "
              f"{cx+k:.2f} {cy-r:.2f} {cx+r:.2f} {cy-k:.2f} {cx+r:.2f} {cy:.2f} c S Q\n".encode("ascii")
        )
    if pch == 2:
        # Open triangle up
        return (
            b"q " + stroke + b"0.9 w "
            + f"{cx:.2f} {cy+r*1.15:.2f} m {cx-r:.2f} {cy-r*0.85:.2f} l {cx+r:.2f} {cy-r*0.85:.2f} l h S Q\n".encode("ascii")
        )
    if pch == 3:
        # Plus '+'
        return (
            b"q " + stroke + b"0.9 w "
            + f"{cx-r:.2f} {cy:.2f} m {cx+r:.2f} {cy:.2f} l {cx:.2f} {cy-r:.2f} m {cx:.2f} {cy+r:.2f} l S Q\n".encode("ascii")
        )
    if pch == 4:
        # Cross 'x'
        d = r * 0.78
        return (
            b"q " + stroke + b"0.9 w "
            + f"{cx-d:.2f} {cy-d:.2f} m {cx+d:.2f} {cy+d:.2f} l {cx-d:.2f} {cy+d:.2f} m {cx+d:.2f} {cy-d:.2f} l S Q\n".encode("ascii")
        )
    if pch == 5:
        # Open diamond
        d = r * 1.15
        return (
            b"q " + stroke + b"0.9 w "
            + f"{cx:.2f} {cy+d:.2f} m {cx+d:.2f} {cy:.2f} l {cx:.2f} {cy-d:.2f} l {cx-d:.2f} {cy:.2f} l h S Q\n".encode("ascii")
        )
    if pch == 6:
        # Open triangle down
        return (
            b"q " + stroke + b"0.9 w "
            + f"{cx:.2f} {cy-r*1.15:.2f} m {cx-r:.2f} {cy+r*0.85:.2f} l {cx+r:.2f} {cy+r*0.85:.2f} l h S Q\n".encode("ascii")
        )
    if pch == 7:
        # Open square with internal 'x' (exact R pch=7)
        d = r * 0.85
        return (
            b"q " + stroke + b"0.85 w "
            + f"{cx-d:.2f} {cy-d:.2f} {2*d:.2f} {2*d:.2f} re "
              f"{cx-d:.2f} {cy-d:.2f} m {cx+d:.2f} {cy+d:.2f} l "
              f"{cx-d:.2f} {cy+d:.2f} m {cx+d:.2f} {cy-d:.2f} l S Q\n".encode("ascii")
        )
    if pch == 8:
        # Asterisk '*' (plus + cross, exact R pch=8)
        d = r * 0.72
        return (
            b"q " + stroke + b"0.85 w "
            + f"{cx-r:.2f} {cy:.2f} m {cx+r:.2f} {cy:.2f} l {cx:.2f} {cy-r:.2f} m {cx:.2f} {cy+r:.2f} l "
              f"{cx-d:.2f} {cy-d:.2f} m {cx+d:.2f} {cy+d:.2f} l {cx-d:.2f} {cy+d:.2f} m {cx+d:.2f} {cy-d:.2f} l S Q\n".encode("ascii")
        )
    # pch == 9: Open diamond with internal '+' (exact R pch=9)
    d = r * 1.15
    return (
        b"q " + stroke + b"0.85 w "
        + f"{cx:.2f} {cy+d:.2f} m {cx+d:.2f} {cy:.2f} l {cx:.2f} {cy-d:.2f} l {cx-d:.2f} {cy:.2f} l h "
          f"{cx-d:.2f} {cy:.2f} m {cx+d:.2f} {cy:.2f} l {cx:.2f} {cy-d:.2f} m {cx:.2f} {cy+d:.2f} l S Q\n".encode("ascii")
    )


# ---------------------------------------------------------------------------
# Individual Page Renderers (return compressed PDF stream bytes)
# ---------------------------------------------------------------------------
def _render_boxplot_page(
    ke: np.ndarray,
    stats_all: Sequence[Optional[Dict[str, Any]]],
    bp_outliers: Dict[str, List[Any]],
    facecolor: str,
    outlier_color: str,
    show_special_outliers: bool,
    ylabel: str,
    title: str,
    grd_hex: str,
    base_pt: float,
    title_pt: float,
) -> bytes:
    x0, y0, x1, y1 = _BOX_STD
    w, h = x1 - x0, y1 - y0
    gsx = len(ke)
    x_lo, x_hi = 0.2, float(gsx) + 0.8

    # Gather Y bounds across boxes, whiskers, fliers, and special outliers
    ymin_v, ymax_v = float('inf'), float('-inf')
    for st_idx in ke:
        st = stats_all[int(st_idx)]
        if st is None:
            continue
        ymin_v = min(ymin_v, float(st['whislo']))
        ymax_v = max(ymax_v, float(st['whishi']))
        fl = st['fliers']
        if fl is not None and len(fl) > 0:
            ymin_v = min(ymin_v, float(np.min(fl)))
            ymax_v = max(ymax_v, float(np.max(fl)))

    special_xs, special_ys = [], []
    if show_special_outliers and bp_outliers:
        ke_map = {int(st_idx): pos for pos, st_idx in enumerate(ke, start=1)}
        for g, val in zip(bp_outliers.get('group', []), bp_outliers.get('out', [])):
            if int(g) in ke_map and np.isfinite(val):
                fv = float(val)
                special_xs.append(ke_map[int(g)])
                special_ys.append(fv)
                ymin_v = min(ymin_v, fv)
                ymax_v = max(ymax_v, fv)

    if not np.isfinite(ymin_v) or not np.isfinite(ymax_v):
        ymin_v, ymax_v = 0.0, 1.0
    y_lo, y_hi = _r_pad(ymin_v, ymax_v, 0.04)
    yspan = max(1e-9, y_hi - y_lo)
    xspan = x_hi - x_lo

    def mx(xv: float) -> float:
        return x0 + (xv - x_lo) * (w / xspan)

    def my(yv: float) -> float:
        return y0 + (yv - y_lo) * (h / yspan)

    # Compute ticks & grid
    rot_x = int(np.max(ke)) + 1 > 100
    step_x = (2 if gsx > 32 else 1) if rot_x else (3 if gsx > 25 else 1)
    x_ticks = [(mx(float(pos)), str(int(k) + 1) if (idx % step_x == 0) else '') for idx, (pos, k) in enumerate(zip(range(1, gsx + 1), ke))]
    grid_x = [mx(float(pos)) for pos in range(1, gsx + 1, max(1, gsx // 4))]
    y_ticks_raw = [v for v in _r_pretty(y_lo, y_hi, n=5) if y_lo <= v <= y_hi]
    y_ticks = [(my(v), _fmt_num(v)) for v in y_ticks_raw]

    parts = [
        _pdf_dotted_grid(x0, y0, x1, y1, grid_x, [yp for yp, _ in y_ticks], grd_hex),
        f"q {x0:.2f} {y0:.2f} {w:.2f} {h:.2f} re W n\n".encode("ascii"),
    ]

    # Boxes, dashed whiskers, caps, and thick medians
    half_bw = 0.32 * (w / xspan)
    cap_hw = 0.16 * (w / xspan)
    flier_xs, flier_ys = [], []

    # 1. Dashed whiskers
    parts.append(b"q 0 0 0 RG 0.75 w [3 3] 0 d\n")
    for pos, st_idx in enumerate(ke, start=1):
        st = stats_all[int(st_idx)]
        if st is None:
            continue
        cx = mx(float(pos))
        parts.append(
            f"{cx:.2f} {my(float(st['whislo'])):.2f} m {cx:.2f} {my(float(st['q1'])):.2f} l "
            f"{cx:.2f} {my(float(st['q3'])):.2f} m {cx:.2f} {my(float(st['whishi'])):.2f} l\n".encode("ascii")
        )
    parts.append(b"S Q\n")

    # 2. Solid whisker caps
    parts.append(b"q 0 0 0 RG 0.75 w [] 0 d\n")
    for pos, st_idx in enumerate(ke, start=1):
        st = stats_all[int(st_idx)]
        if st is None:
            continue
        cx = mx(float(pos))
        yw0, yw1 = my(float(st['whislo'])), my(float(st['whishi']))
        parts.append(
            f"{cx - cap_hw:.2f} {yw0:.2f} m {cx + cap_hw:.2f} {yw0:.2f} l "
            f"{cx - cap_hw:.2f} {yw1:.2f} m {cx + cap_hw:.2f} {yw1:.2f} l\n".encode("ascii")
        )
    parts.append(b"S Q\n")

    # 3. Filled boxes
    parts.append(b"q " + pdf_rgb_fill(facecolor) + b"0 0 0 RG 0.75 w [] 0 d\n")
    for pos, st_idx in enumerate(ke, start=1):
        st = stats_all[int(st_idx)]
        if st is None:
            continue
        cx = mx(float(pos))
        yq1, yq3 = my(float(st['q1'])), my(float(st['q3']))
        parts.append(f"{cx - half_bw:.2f} {yq1:.2f} {2.0 * half_bw:.2f} {max(0.5, yq3 - yq1):.2f} re B\n".encode("ascii"))
        fl = st['fliers']
        if fl is not None and len(fl) > 0:
            flier_xs.extend([cx] * len(fl))
            flier_ys.extend([my(float(fv)) for fv in fl])
    parts.append(b"Q\n")

    # 4. Thick black medians
    parts.append(b"q 0 0 0 RG 2.1 w [] 0 d\n")
    for pos, st_idx in enumerate(ke, start=1):
        st = stats_all[int(st_idx)]
        if st is None:
            continue
        cx = mx(float(pos))
        ym = my(float(st['med']))
        parts.append(f"{cx - half_bw:.2f} {ym:.2f} m {cx + half_bw:.2f} {ym:.2f} l\n".encode("ascii"))
    parts.append(b"S Q\n")

    # 5. Regular 1.5*IQR fliers (black squares)
    if flier_xs:
        parts.append(b"q 0 0 0 rg\n")
        parts.append(encode_filled_squares_bytes(np.asarray(flier_xs), np.asarray(flier_ys), 1.5))
        parts.append(b"Q\n")

    # 6. Special QC outliers (red or cyan3 filled circles)
    if special_xs:
        sx_px = np.asarray([mx(float(p)) for p in special_xs], dtype=np.float64)
        sy_px = np.asarray([my(float(v)) for v in special_ys], dtype=np.float64)
        parts.append(b"q " + pdf_rgb_fill(outlier_color))
        parts.append(encode_filled_circles_bytes(sx_px, sy_px, 2.8))
        parts.append(b"Q\n")

    parts.append(b"Q\n")  # end clip
    parts.append(_pdf_box_frame(x0, y0, x1, y1))
    parts.append(_pdf_x_ticks(x_ticks, y0, 9.5 if rot_x else base_pt * 0.94, rotate_90=rot_x))
    parts.append(_pdf_y_ticks(y_ticks, x0, base_pt * 0.94))
    parts.append(pdf_text_cmd(0.5 * (x0 + x1), 22.0, "Stations", base_pt, ha='center', va='baseline'))
    parts.append(pdf_text_cmd(20.0, 0.5 * (y0 + y1), ylabel, base_pt, ha='center', va='center', rotate_90=True))
    parts.append(pdf_multiline_text(0.5 * (x0 + x1), y1 + 26.0, title, title_pt, bold=True, ha='center', va='center'))
    return zlib.compress(b"".join(parts), level=_COMPRESS_LEVEL)


def _render_runlen_page(
    ke: np.ndarray,
    rlenu: Sequence[np.ndarray],
    rleth: Sequence[int],
    rlenx: Sequence[int],
    snout: Sequence[int],
    metad: bool,
    nm: int,
    varcli: str,
    grd_hex: str,
    base_pt: float,
    title_pt: float,
) -> bytes:
    x0, y0, x1, y1 = _BOX_STD
    w, h = x1 - x0, y1 - y0
    ylim_top = max(10, max(int(rlenx[int(idx)]) for idx in ke))
    x_lo, x_hi = _r_pad(float(np.min(ke) + 1), float(np.max(ke) + 1), 0.04)
    y_lo, y_hi = _r_pad(1.0, float(ylim_top), 0.04)
    xspan, yspan = max(1e-9, x_hi - x_lo), max(1e-9, y_hi - y_lo)

    def mx(v: float) -> float:
        return x0 + (v - x_lo) * (w / xspan)

    def my(v: float) -> float:
        return y0 + (v - y_lo) * (h / yspan)

    xs_b, ys_b, xs_r, ys_r = [], [], [], []
    for k in ke:
        ki = int(k)
        st_num = float(ki + 1)
        is_ex = int(snout[ki]) > 0
        th = int(rleth[ki])
        for val in rlenu[ki]:
            iv = int(val)
            if is_ex and not (metad and nm < 1) and iv > th:
                xs_r.append(mx(st_num))
                ys_r.append(my(float(iv)))
            else:
                xs_b.append(mx(st_num))
                ys_b.append(my(float(iv)))

    x_ticks = [(mx(v), _fmt_num(v)) for v in _r_pretty(x_lo, x_hi, n=5) if x_lo <= v <= x_hi]
    y_ticks = [(my(v), _fmt_num(v)) for v in _r_pretty(y_lo, y_hi, n=5) if y_lo <= v <= y_hi]
    rot_x = int(np.max(ke)) + 1 > 100

    parts = [
        _pdf_dotted_grid(x0, y0, x1, y1, [xp for xp, _ in x_ticks], [yp for yp, _ in y_ticks], grd_hex),
        f"q {x0:.2f} {y0:.2f} {w:.2f} {h:.2f} re W n\n".encode("ascii"),
    ]
    if xs_b:
        parts.append(b"q " + pdf_rgb_fill(_C4) + encode_filled_circles_bytes(np.asarray(xs_b), np.asarray(ys_b), 2.6) + b"Q\n")
    if xs_r:
        parts.append(b"q " + pdf_rgb_fill(_C2) + encode_filled_circles_bytes(np.asarray(xs_r), np.asarray(ys_r), 2.6) + b"Q\n")
    parts.append(b"Q\n")
    parts.append(_pdf_box_frame(x0, y0, x1, y1))
    parts.append(_pdf_x_ticks(x_ticks, y0, base_pt * 0.94, rotate_90=rot_x))
    parts.append(_pdf_y_ticks(y_ticks, x0, base_pt * 0.94))
    parts.append(pdf_text_cmd(0.5 * (x0 + x1), 22.0, "Stations", base_pt, ha='center', va='baseline'))
    parts.append(pdf_text_cmd(20.0, 0.5 * (y0 + y1), "No. of identical consecutive values", base_pt, ha='center', va='center', rotate_90=True))
    parts.append(pdf_text_cmd(0.5 * (x0 + x1), y1 + 26.0, f"{varcli} run lengths", title_pt, bold=True, ha='center', va='center'))
    return zlib.compress(b"".join(parts), level=_COMPRESS_LEVEL)


def _render_open_hist_page(
    vals: np.ndarray,
    color: str,
    xlabel: str,
    ylabel: str,
    title: str,
    base_pt: float,
    title_pt: float,
    breaks: Optional[np.ndarray] = None,
    nbins: int = 20,
) -> Optional[bytes]:
    clean = vals[np.isfinite(vals)]
    if clean.size == 0:
        return None
    if breaks is None:
        breaks = _r_hist_breaks(clean, nbins=nbins)
    counts = _r_hist_counts(clean, breaks)
    x0, y0, x1, y1 = _BOX_STD
    w, h = x1 - x0, y1 - y0
    x_lo, x_hi = _r_pad(float(breaks[0]), float(breaks[-1]), 0.03)
    ymax = max(1.0, float(np.max(counts)))
    y_lo, y_hi = 0.0, ymax * 1.04
    xspan = max(1e-9, x_hi - x_lo)

    def mx(v: float) -> float:
        return x0 + (v - x_lo) * (w / xspan)

    def my(v: float) -> float:
        return y0 + (v - y_lo) * (h / y_hi)

    parts = [b"q " + pdf_rgb_fill(color) + b"0 0 0 RG 0.75 w [] 0 d\n"]
    for i in range(len(counts)):
        bx0 = mx(float(breaks[i]))
        bx1 = mx(float(breaks[i + 1]))
        bh = my(float(counts[i])) - y0
        if counts[i] > 0:
            parts.append(f"{bx0:.2f} {y0:.2f} {bx1 - bx0:.2f} {bh:.2f} re B\n".encode("ascii"))
        else:
            parts.append(f"{bx0:.2f} {y0:.2f} m {bx1:.2f} {y0:.2f} l S\n".encode("ascii"))
    parts.append(b"Q\n")

    # Open base-R left + bottom axes
    parts.append(_pdf_open_axes_lines(x0, y0, x1, y1, show_bottom=True))
    x_ticks = [(mx(v), _fmt_num(v)) for v in _r_pretty(float(breaks[0]), float(breaks[-1]), n=5) if breaks[0] - 1e-9 <= v <= breaks[-1] + 1e-9]
    y_ticks_raw = [v for v in _r_pretty(0.0, ymax, n=5) if 0.0 <= v <= y_hi and abs(v - round(v)) < 1e-6]
    y_ticks = [(my(v), _fmt_num(v)) for v in y_ticks_raw]
    parts.append(_pdf_x_ticks(x_ticks, y0 - 4.0, base_pt * 0.94))
    parts.append(_pdf_y_ticks(y_ticks, x0 - 4.0, base_pt * 0.94))
    parts.append(pdf_text_cmd(0.5 * (x0 + x1), 22.0, xlabel, base_pt, ha='center', va='baseline'))
    parts.append(pdf_text_cmd(20.0, 0.5 * (y0 + y1), ylabel, base_pt, ha='center', va='center', rotate_90=True))
    parts.append(pdf_text_cmd(0.5 * (x0 + x1), y1 + 26.0, title, title_pt, bold=True, ha='center', va='center'))
    return zlib.compress(b"".join(parts), level=_COMPRESS_LEVEL)


def _render_log_barplot_page(
    breaks: np.ndarray,
    layers: Sequence[Tuple[np.ndarray, str]],
    xlabel: str,
    title: str,
    base_pt: float,
    title_pt: float,
    label_edges: bool,
) -> bytes:
    """Render R barplot(..., log='y', space=0, ylim=c(0.9, max*2)) with 1-3 overlaid layers."""
    x0, y0, x1, y1 = _BOX_STD
    w, h = x1 - x0, y1 - y0
    max_cnt = max(1.0, float(np.max(layers[0][0])))
    log_lo = math.log10(0.9)
    log_hi = math.log10(max_cnt * 2.0)
    log_span = max(1e-9, log_hi - log_lo)
    x_lo, x_hi = _r_pad(float(breaks[0]), float(breaks[-1]), 0.02)
    xspan = max(1e-9, x_hi - x_lo)

    def mx(v: float) -> float:
        return x0 + (v - x_lo) * (w / xspan)

    def my_log(cnt: float) -> float:
        return y0 + (math.log10(max(0.9, cnt)) - log_lo) * (h / log_span)

    parts: List[bytes] = []
    for counts, col_hex in layers:
        if counts.size == 0 or int(np.max(counts)) == 0:
            continue
        parts.append(b"q " + pdf_rgb_fill(col_hex) + b"0 0 0 RG 0.7 w [] 0 d\n")
        for i in range(len(counts)):
            if counts[i] <= 0:
                continue
            bx0 = mx(float(breaks[i]))
            bx1 = mx(float(breaks[i + 1]))
            by1 = my_log(float(counts[i]))
            parts.append(f"{bx0:.2f} {y0:.2f} {bx1 - bx0:.2f} {max(0.5, by1 - y0):.2f} re B\n".encode("ascii"))
        parts.append(b"Q\n")

    # Left log spine from 1e+00 up to highest decade <= max_cnt*2
    max_exp = int(math.floor(log_hi))
    y_ticks = [(my_log(10.0 ** e), _fmt_log_tick(e)) for e in range(0, max_exp + 1)]
    spine_y0 = y_ticks[0][0] if y_ticks else y0
    spine_y1 = y_ticks[-1][0] if y_ticks else y1
    parts.append(f"q 0 0 0 RG 0.75 w [] 0 d {x0 - 4.0:.2f} {spine_y0:.2f} m {x0 - 4.0:.2f} {spine_y1:.2f} l S Q\n".encode("ascii"))
    parts.append(_pdf_y_ticks(y_ticks, x0 - 4.0, base_pt * 0.90))

    if label_edges:
        # Standardized anomalies histogram: ticks at every break edge with thinned labels
        parts.append(f"q 0 0 0 RG 0.75 w [] 0 d {mx(float(breaks[0])):.2f} {y0 - 4.0:.2f} m {mx(float(breaks[-1])):.2f} {y0 - 4.0:.2f} l S Q\n".encode("ascii"))
        step_x = max(1, int(math.ceil(len(breaks) / 13.0)))
        x_ticks = [
            (mx(float(v)), _fmt_num(float(v)) if (i % step_x == 0 or i == len(breaks) - 1) else '')
            for i, v in enumerate(breaks)
        ]
        parts.append(_pdf_x_ticks(x_ticks, y0 - 4.0, base_pt * 0.92))
    else:
        # Histogram of all data: midpoint labels below bars without bottom spine
        mids = 0.5 * (breaks[:-1] + breaks[1:])
        step_m = max(1, int(math.ceil(len(mids) / 12.0)))
        for idx_m in range(0, len(mids), step_m):
            parts.append(
                pdf_text_cmd(mx(float(mids[idx_m])), y0 - 16.0, _fmt_num(float(mids[idx_m])), base_pt * 0.92, ha='center', va='baseline')
            )

    parts.append(pdf_text_cmd(0.5 * (x0 + x1), 22.0, xlabel, base_pt, ha='center', va='baseline'))
    parts.append(pdf_text_cmd(15.0, 0.5 * (y0 + y1), "Frequency", base_pt, ha='center', va='center', rotate_90=True))
    parts.append(pdf_text_cmd(0.5 * (x0 + x1), y1 + 26.0, title, title_pt, bold=True, ha='center', va='center'))
    return zlib.compress(b"".join(parts), level=_COMPRESS_LEVEL)


def _build_anomaly_static_bg(
    time_ticks: Sequence[Tuple[float, str]],
    grd_hex: str,
    base_pt: float,
    cex: float,
) -> bytes:
    """Precompute the static frame, dotted grid, Y ticks, time ticks, and right-margin labels once."""
    x0, y0, x1, y1 = _BOX_ANOM
    h = y1 - y0
    y_lo, y_hi = -5.4, 5.4
    y_scale = h / (y_hi - y_lo)

    def my(v: float) -> float:
        return y0 + (v - y_lo) * y_scale

    y_tick_vals = (-4.0, -2.0, 0.0, 2.0, 4.0)
    y_ticks = [(my(v), _fmt_num(v)) for v in y_tick_vals]
    grid_ys = [my(v) for v in (-5.0, -4.0, -3.0, -2.0, 0.0, 2.0, 4.0)]

    lbl_fs = 10.0 * float(cex)
    rx = x1 + 4.5
    parts = [
        _pdf_dotted_grid(x0, y0, x1, y1, [xp for xp, _ in time_ticks], grid_ys, grd_hex),
        _pdf_box_frame(x0, y0, x1, y1),
        _pdf_x_ticks(time_ticks, y0, base_pt * 0.94),
        _pdf_y_ticks(y_ticks, x0, base_pt * 0.94),
        pdf_text_cmd(0.5 * (x0 + x1), 22.0, "Time", base_pt, ha='center', va='baseline'),
        pdf_text_cmd(20.0, 0.5 * (y0 + y1), "Standardized anomalies (observed \u2212 computed)", base_pt, ha='center', va='center', rotate_90=True),
        # Right-margin min.d. & n.ref. diagnostic labels (clihomog.R L2407-2412)
        pdf_text_cmd(rx, my(-5.0), "1", lbl_fs, ha='left', va='center', color=_C3),
        pdf_text_cmd(rx, my(-4.0), "10", lbl_fs, ha='left', va='center', color=_C3),
        pdf_text_cmd(rx, my(-3.0), "100", lbl_fs, ha='left', va='center', color=_C3),
        pdf_text_cmd(rx, my(-2.0), "(km)", lbl_fs, ha='left', va='center', color=_C3),
        pdf_text_cmd(rx - 1.5, my(-5.42), "min.d.", lbl_fs * 0.94, ha='left', va='center', color=_C3),
        pdf_text_cmd(rx - 1.5, my(-5.85), "n.ref.", lbl_fs * 0.94, ha='left', va='center', color=_C7),
    ]
    return b"".join(parts)


def _render_anomaly_page_compressed(
    static_bg: bytes,
    xs_px: np.ndarray,
    sanom_col: np.ndarray,
    nrefs_col: Optional[np.ndarray],
    mindist_col: Optional[np.ndarray],
    title: str,
    lw: float,
    title_pt: float,
    score_fs: float,
    markers: Sequence[Tuple[float, str, bytes, float, str, str]],
) -> bytes:
    """
    Fast thread-safe anomaly page renderer (Numba nogil=True + zlib).
    markers: (x_px, col_hex, dash_pdf_bytes, text_y_val, text_str, text_col_hex)
    """
    x0, y0, x1, y1 = _BOX_ANOM
    w, h = x1 - x0, y1 - y0
    y_lo, y_hi = -5.4, 5.4
    y_scale = h / (y_hi - y_lo)
    y_zero = y0 + (0.0 - y_lo) * y_scale

    def my(v: float) -> float:
        return y0 + (v - y_lo) * y_scale

    parts = [
        static_bg,
        f"q {x0:.2f} {y0:.2f} {w:.2f} {h:.2f} re W n\n".encode("ascii"),
    ]

    # 1. Blue vertical anomaly spikes (Numba nogil)
    v_bytes = encode_vlines_bytes(xs_px, np.ascontiguousarray(sanom_col, dtype=np.float64), y_zero, y_scale, y0, y1)
    if v_bytes:
        parts.append(b"q " + pdf_rgb_stroke(_C4) + f"{lw:.2f} w [] 0 d\n".encode("ascii") + v_bytes + b"Q\n")

    # 2. nrefs orange2 curve (Numba nogil, lossless horizontal run collapsing)
    if nrefs_col is not None and nrefs_col.shape[0] == xs_px.shape[0]:
        nr_bytes = encode_polyline_bytes(xs_px, np.ascontiguousarray(nrefs_col, dtype=np.float64), y0, y_lo, y_scale, True)
        if nr_bytes:
            parts.append(b"q " + pdf_rgb_stroke(_C7) + b"0.95 w [] 0 d\n" + nr_bytes + b"Q\n")

    # 3. mindist green4 curve (Numba nogil)
    if mindist_col is not None and mindist_col.shape[0] == xs_px.shape[0]:
        md_bytes = encode_polyline_bytes(xs_px, np.ascontiguousarray(mindist_col, dtype=np.float64), y0, y_lo, y_scale, True)
        if md_bytes:
            parts.append(b"q " + pdf_rgb_stroke(_C3) + b"0.95 w [] 0 d\n" + md_bytes + b"Q\n")

    # 4. Break / SNHT vertical indicator lines
    y_m5 = my(-5.0)
    y_p48 = my(4.8)
    for x_mk, col_mk, dash_b, _ty, _tstr, _tcol in markers:
        parts.append(
            b"q " + pdf_rgb_stroke(col_mk) + b"0.95 w " + dash_b + b" d "
            + f"{x_mk:.2f} {y_m5:.2f} m {x_mk:.2f} {y_p48:.2f} l S Q\n".encode("ascii")
        )

    parts.append(b"Q\n")  # end clip

    # 5. Score labels (outside clip so y=5.02 / -5.2 are never clipped)
    for x_mk, _col, _dash, ty_val, tstr, tcol in markers:
        parts.append(pdf_text_cmd(x_mk, my(ty_val), tstr, score_fs, ha='center', va='center', color=tcol))

    # 6. Bold 2-line title
    parts.append(pdf_multiline_text(0.5 * (x0 + x1), y1 + 31.0, title, title_pt, bold=True, ha='center', va='center', linespacing=1.18))
    return zlib.compress(b"".join(parts), level=_COMPRESS_LEVEL)


def _render_final_adj_corr_page(
    st_idx: int,
    wi: Sequence[int],
    xs_px: np.ndarray,
    time_ticks: Sequence[Tuple[float, str]],
    dat_q: np.ndarray,
    dah: np.ndarray,
    w_flt: int,
    scale_flt: float,
    std: int,
    ylabd: str,
    ylab_c: str,
    title: str,
    grd_hex: str,
    base_pt: float,
    title_pt: float,
) -> bytes:
    """Fast thread-safe 50/50 stacked Adjusted Series + Applied Corrections renderer."""
    x0, y_mid, x1, y_top = _BOX_FINAL_TOP
    _, y_bot, _, _ = _BOX_FINAL_BOT
    w = x1 - x0
    h_top = y_top - y_mid
    h_bot = y_mid - y_bot
    palette = _COLORES2[1:16]

    yo = dat_q[:, st_idx]
    yo_f = _centered_moving_filter(yo, w_flt) * scale_flt
    y_sub = dah[:, wi]
    yf_mat = _centered_moving_filter(y_sub, w_flt) * scale_flt

    # Top panel Y limits
    yf_fin = yf_mat[np.isfinite(yf_mat)]
    if yf_fin.size > 0:
        y1_lo_r = float(math.floor(float(np.min(yf_fin))))
        y1_hi_r = float(math.ceil(float(np.max(yf_fin))))
    else:
        y1_lo_r, y1_hi_r = 0.0, 1.0
    y1_lo, y1_hi = _r_pad(y1_lo_r, y1_hi_r, 0.04)
    y1_scale = h_top / max(1e-9, y1_hi - y1_lo)

    # Bottom panel corrections & Y limits (exact clihomog.R L2602-2611)
    if std == 2:
        yo_nz = np.where(yo == 0.0, np.nan, yo)[:, None]
        y_nz = np.where(y_sub == 0.0, np.nan, y_sub)
        with np.errstate(divide='ignore', invalid='ignore'):
            yd_mat = y_nz / yo_nz
    else:
        yd_mat = y_sub - yo[:, None]

    yd_fin = yd_mat[np.isfinite(yd_mat)]
    if yd_fin.size > 0:
        y2_lo_r = float(math.floor(float(np.min(yd_fin))))
        y2_hi_r = float(math.ceil(float(np.max(yd_fin))))
    else:
        y2_lo_r, y2_hi_r = (0.0, 2.0) if std == 2 else (-1.0, 1.0)
    if std == 2 and y2_hi_r <= 2.0:
        y2_lo_r, y2_hi_r = 0.0, 2.0
    if std != 2 and y2_lo_r >= -1.0 and y2_hi_r <= 1.0:
        y2_lo_r, y2_hi_r = -1.0, 1.0
    y2_lo, y2_hi = _r_pad(y2_lo_r, y2_hi_r, 0.04)
    y2_scale = h_bot / max(1e-9, y2_hi - y2_lo)

    t1_vals = [v for v in _r_pretty(y1_lo_r, y1_hi_r, n=4) if y1_lo <= v <= y1_hi]
    t2_vals = [v for v in _r_pretty(y2_lo_r, y2_hi_r, n=4) if y2_lo <= v <= y2_hi]
    y1_ticks = [(y_mid + (v - y1_lo) * y1_scale, _fmt_num(v)) for v in t1_vals]
    y2_ticks = [(y_bot + (v - y2_lo) * y2_scale, _fmt_num(v)) for v in t2_vals]
    x_grid = [xp for xp, _ in time_ticks]

    parts = [
        # Top grid + clipped curves (homogenized first, black original ON TOP)
        _pdf_dotted_grid(x0, y_mid, x1, y_top, x_grid, [yp for yp, _ in y1_ticks], grd_hex),
        f"q {x0:.2f} {y_mid:.2f} {w:.2f} {h_top:.2f} re W n\n".encode("ascii"),
    ]
    for j_pos in range(len(wi)):
        col_j = palette[j_pos % len(palette)]
        pb = encode_polyline_bytes(xs_px, np.ascontiguousarray(yf_mat[:, j_pos], dtype=np.float64), y_mid, y1_lo, y1_scale, False)
        if pb:
            parts.append(b"q " + pdf_rgb_stroke(col_j) + b"0.9 w [] 0 d\n" + pb + b"Q\n")
    pb_o = encode_polyline_bytes(xs_px, np.ascontiguousarray(yo_f, dtype=np.float64), y_mid, y1_lo, y1_scale, False)
    if pb_o:
        parts.append(b"q 0 0 0 RG 0.95 w [] 0 d\n" + pb_o + b"Q\n")
    parts.append(b"Q\n")

    # Bottom grid + clipped correction curves
    parts.append(_pdf_dotted_grid(x0, y_bot, x1, y_mid, x_grid, [yp for yp, _ in y2_ticks], grd_hex))
    parts.append(f"q {x0:.2f} {y_bot:.2f} {w:.2f} {h_bot:.2f} re W n\n".encode("ascii"))
    for j_pos in range(len(wi)):
        col_j = palette[j_pos % len(palette)]
        pb_d = encode_polyline_bytes(xs_px, np.ascontiguousarray(yd_mat[:, j_pos], dtype=np.float64), y_bot, y2_lo, y2_scale, False)
        if pb_d:
            parts.append(b"q " + pdf_rgb_stroke(col_j) + b"0.9 w [] 0 d\n" + pb_d + b"Q\n")
    parts.append(b"Q\n")

    # Frames, ticks, axis labels, and bold title
    parts.append(_pdf_box_frame(x0, y_mid, x1, y_top))
    parts.append(_pdf_box_frame(x0, y_bot, x1, y_mid))
    parts.append(_pdf_y_ticks(y1_ticks, x0, base_pt * 0.92))
    parts.append(_pdf_y_ticks(y2_ticks, x0, base_pt * 0.92))
    parts.append(_pdf_x_ticks(time_ticks, y_bot, base_pt * 0.94))
    parts.append(pdf_text_cmd(0.5 * (x0 + x1), 22.0, "Time", base_pt, ha='center', va='baseline'))
    parts.append(pdf_text_cmd(18.0, 0.5 * (y_mid + y_top), ylabd, base_pt, ha='center', va='center', rotate_90=True))
    parts.append(pdf_text_cmd(18.0, 0.5 * (y_bot + y_mid), ylab_c, base_pt, ha='center', va='center', rotate_90=True))
    parts.append(pdf_multiline_text(0.5 * (x0 + x1), y_top + 31.0, title, title_pt, bold=True, ha='center', va='center', linespacing=1.18))
    return zlib.compress(b"".join(parts), level=_COMPRESS_LEVEL)


# ---------------------------------------------------------------------------
# Main Public PDF Generator Entry Point
# ---------------------------------------------------------------------------
def generate_pdf(
    fbas: str,
    dat_o: Optional[np.ndarray],
    dat_q: np.ndarray,
    dah: np.ndarray,
    dat: np.ndarray,
    sanom: np.ndarray,
    nrefs: np.ndarray,
    mindist: np.ndarray,
    rmse: np.ndarray,
    snht_final: np.ndarray,
    tVx_final: np.ndarray,
    kpx_w_final: np.ndarray,
    kpx_g_final: np.ndarray,
    est_c,
    est_i,
    iest: Sequence[int],
    nsp: Sequence[int],
    nsy: Sequence[int],
    x,
    nd: int,
    na: int,
    nei: int,
    ne: int,
    nm: int,
    std: int,
    ndec: int,
    varcli: str = 'Var',
    anyi: int = 1961,
    anyf: int = 2005,
    inht: Sequence[float] = (25.0, 25.0),
    inhtest: str = 'SNHT',
    annual: str = 'mean',
    uni: Optional[str] = None,
    qc_info: Optional[Dict[str, Any]] = None,
    corm: Optional[np.ndarray] = None,
    est_d_clust: Optional[np.ndarray] = None,
    hc_tree: Optional[np.ndarray] = None,
    cutlev: Optional[float] = None,
    ct: Optional[np.ndarray] = None,
    splc: Optional[np.ndarray] = None,
    split_plots: Optional[List[Dict[str, Any]]] = None,
    stage_hist_tvx: Optional[Dict[int, np.ndarray]] = None,
    stages_executed: Optional[List[Dict[str, Any]]] = None,
    out_df=None,
    outan: Optional[np.ndarray] = None,
    delout: Optional[List[float]] = None,
    breakpoints: Optional[List[Dict[str, Any]]] = None,
    swa: Optional[int] = None,
    wd: Optional[Sequence[float]] = None,
    nref: Optional[Sequence[int]] = None,
    metad: bool = False,
    cumc: Optional[float] = None,
    nclust: int = 300,
    grdcol: str = '#666666',
    mapcol: str = '#666666',
    cex: float = 1.1,
    only_qc: bool = False,
    expl: bool = False,
    verb: bool = True,
    n_threads: int = 1,
    executor: Optional[ThreadPoolExecutor] = None,
) -> Optional[str]:
    """
    Generate diagnostic PDF matching R climatol 4.5-0 using native streaming
    PDF 1.4 + Numba (nogil=True) vector encoders + multithreaded zlib compression.
    """
    warmup_pdf_kernels()
    n_threads = max(1, int(n_threads))
    grd_hex = _parse_r_color(grdcol, '#666666')
    map_hex = _parse_r_color(mapcol, '#666666')
    pdf_file = f"{fbas}.pdf"
    if verb:
        print(f"\n Generating diagnostic graphics: {pdf_file}")

    base_pt = 11.5 * float(cex)
    title_pt = 13.5 * float(cex)
    score_fs = 10.5 * float(cex)
    unit_suffix = f" ({uni})" if uni else ""

    x_dates = list(x.to_pydatetime()) if hasattr(x, 'to_pydatetime') else list(x)
    t_vals, is_date = _dates_to_ordinals(x_dates)
    xs_std, ticks_std = _compute_time_axis(t_vals, is_date, _BOX_STD[0], _BOX_STD[2])
    xs_anom, ticks_anom = _compute_time_axis(t_vals, is_date, _BOX_ANOM[0], _BOX_ANOM[2])
    lw_anom = 2.4 if nd < 100 else (1.5 if nd < 300 else 0.75)
    qc_out_col = _C5 if (metad and nm < 1) else _C2

    own_exec = (executor is None) and (n_threads > 1)
    pool = ThreadPoolExecutor(max_workers=n_threads) if own_exec else executor

    try:
        with StreamingPDFWriter(
            pdf_file,
            width_pt=_PAGE_W,
            height_pt=_PAGE_H,
            title="homogen() graphics output",
            creator="PyClimatol 4.5-0",
            compress_level=_COMPRESS_LEVEL,
        ) as writer:
            # 1. Cover Page (clihomog.R L1441-1443)
            writer.add_page_compressed(
                _build_text_page_compressed(
                    top_text="CLIMATOL 4.5\u22120",
                    bottom_text=f"Homogenization\ngraphic output of\n{varcli}\n{anyi}\u2212{anyf}",
                    top_size=40.0,
                    bottom_size=30.0,
                    top_y_norm=0.35,
                    bottom_y_norm=-0.38,
                )
            )

            # 2. QC Boxplots & Run Lengths (parallel batched)
            gs = 40
            groups = [np.arange(k, min(k + gs, nei)) for k in range(0, nei, gs)]
            if len(groups) > 1 and len(groups[-1]) <= 10:
                groups[-2] = np.concatenate([groups[-2], groups[-1]])
                groups.pop()

            qc_dict = qc_info or {}
            skewed = bool(qc_dict.get('skewed', False))

            # 2a. Raw data boxplots
            qc_box_data = qc_dict.get('qc_box_data')
            if qc_box_data is None:
                src_raw = dat_o if dat_o is not None else dat_q
                qc_box_data = [_r_boxplot_stats_fallback(src_raw[:, idx], coef=1.5) for idx in range(nei)]
            bp_data = qc_dict.get('bp_data', {'group': [], 'out': []})
            writer.add_pages_parallel(
                groups,
                lambda ke: _render_boxplot_page(
                    ke, qc_box_data, bp_data, _C5, qc_out_col, True,
                    uni if uni else "Values", f"{varcli} data", grd_hex, base_pt, title_pt,
                ),
                n_threads=n_threads,
                executor=pool,
            )

            # 2b. Second differences boxplots
            qc_box_sdif = qc_dict.get('qc_box_sdif')
            if qc_box_sdif is None:
                daf_fb = np.diff(np.diff(dat_q, axis=0), axis=0)
                qc_box_sdif = [_r_boxplot_stats_fallback(daf_fb[:, idx], coef=1.5) for idx in range(nei)]
            bp_sdif = qc_dict.get('bp_sdif', {'group': [], 'out': []})
            writer.add_pages_parallel(
                groups,
                lambda ke: _render_boxplot_page(
                    ke, qc_box_sdif, bp_sdif, _SDIF_FILL, qc_out_col, (not skewed),
                    f"Increments{unit_suffix}", f"{varcli} second differences", grd_hex, base_pt, title_pt,
                ),
                n_threads=n_threads,
                executor=pool,
            )

            # 2c. Run lengths
            if 'rlenu' in qc_dict:
                rlenu = qc_dict['rlenu']
                rleth = qc_dict['rleth']
                rlenx = qc_dict['rlenx']
                snout = qc_dict['snout']
                writer.add_pages_parallel(
                    groups,
                    lambda ke: _render_runlen_page(
                        ke, rlenu, rleth, rlenx, snout, metad, nm, varcli, grd_hex, base_pt, title_pt,
                    ),
                    n_threads=n_threads,
                    executor=pool,
                )

            # 3. Initial Diagnostics
            # 3a. Data Availability (1-bit Indexed PDF XObject image)
            if nm >= 0:
                x0, y0, x1, y1 = _BOX_STD
                w, h = x1 - x0, y1 - y0
                avail_top_down = (~np.isnan(dat_q)).astype(np.uint8).T[::-1]  # shape (nei, nd)
                packed = np.packbits(avail_top_down, axis=1).tobytes()
                img_oid = writer.add_binary_image_xobject(packed, width=nd, height=nei, color0_hex="FFFFFF", color1_hex="0000FF")

                yy = np.array([dt.year for dt in x_dates], dtype=np.int32) if is_date else np.arange(1, nd + 1, dtype=np.int32)
                yy_axis = np.arange(1, nd + 1, dtype=np.int32) if np.unique(yy).size < 3 else yy
                lb_x = _r_pretty(float(yy_axis.min()), float(yy_axis.max()), n=5)
                lb_x_ints = sorted({
                    int(round(v)) for v in lb_x
                    if abs(v - round(v)) < 1e-6 and int(yy_axis.min()) <= int(round(v)) <= int(yy_axis.max())
                }) or sorted({int(yy_axis.min()), int(yy_axis.max())})
                denom_x = max(1, nd - 1)
                x_ticks_av = []
                for vi in lb_x_ints:
                    m_idx = np.where(yy_axis == vi)[0]
                    if m_idx.size > 0:
                        x_ticks_av.append((x0 + (float(m_idx[0]) / float(denom_x)) * w, str(vi)))

                lb_y = _r_pretty(1.0, float(nei), n=5)
                lb_y_ints = sorted({
                    int(round(v)) for v in lb_y
                    if abs(v - round(v)) < 1e-6 and 1 <= int(round(v)) <= nei
                }) or list(range(1, nei + 1))
                denom_y = max(1, nei - 1)
                y_ticks_av = [(y0 + ((float(v) - 1.0) / float(denom_y)) * h, str(v)) for v in lb_y_ints]

                parts_av = [
                    f"q {w:.2f} 0 0 {h:.2f} {x0:.2f} {y0:.2f} cm /Im1 Do Q\n".encode("ascii"),
                    _pdf_dotted_grid(x0, y0, x1, y1, [xp for xp, _ in x_ticks_av], [yp for yp, _ in y_ticks_av], grd_hex),
                    _pdf_x_ticks(x_ticks_av, y0, base_pt * 0.94),
                    _pdf_y_ticks(y_ticks_av, x0, base_pt * 0.94),
                    pdf_text_cmd(0.5 * (x0 + x1), 22.0, "Time", base_pt, ha='center', va='baseline'),
                    pdf_text_cmd(20.0, 0.5 * (y0 + y1), "Series", base_pt, ha='center', va='center', rotate_90=True),
                    pdf_text_cmd(0.5 * (x0 + x1), y1 + 26.0, f"{varcli} data availability", title_pt, bold=True, ha='center', va='center'),
                ]
                writer.add_page_raw(b"".join(parts_av), xobjects={"Im1": img_oid})

            # 3b. Number of data in all stations
            x0, y0, x1, y1 = _BOX_STD
            w, h = x1 - x0, y1 - y0
            numdat = np.sum(~np.isnan(dat_q), axis=1).astype(np.float64)
            y_lo_n, y_hi_n = _r_pad(0.0, float(max(nei, 5)), 0.04)
            y_sc_n = h / max(1e-9, y_hi_n - y_lo_n)
            y_ticks_n = [(y0 + (v - y_lo_n) * y_sc_n, _fmt_num(v)) for v in _r_pretty(0.0, float(max(nei, 5)), n=5) if y_lo_n <= v <= y_hi_n]
            y5_px = y0 + (5.0 - y_lo_n) * y_sc_n
            y3_px = y0 + (3.0 - y_lo_n) * y_sc_n
            pb_num = encode_polyline_bytes(xs_std, numdat, y0, y_lo_n, y_sc_n, False)
            parts_n = [
                _pdf_dotted_grid(x0, y0, x1, y1, [xp for xp, _ in ticks_std], [yp for yp, _ in y_ticks_n], grd_hex),
                f"q {x0:.2f} {y0:.2f} {w:.2f} {h:.2f} re W n\n".encode("ascii"),
                b"q " + pdf_rgb_stroke(_C4) + b"0.95 w [] 0 d\n" + pb_num + b"Q\n",
                b"q " + pdf_rgb_stroke(_C3) + f"0.95 w [4 4] 0 d {x0:.2f} {y5_px:.2f} m {x1:.2f} {y5_px:.2f} l S Q\n".encode("ascii"),
                b"q " + pdf_rgb_stroke(_C2) + f"0.95 w [4 4] 0 d {x0:.2f} {y3_px:.2f} m {x1:.2f} {y3_px:.2f} l S Q\n".encode("ascii"),
                b"Q\n",
                _pdf_box_frame(x0, y0, x1, y1),
                _pdf_x_ticks(ticks_std, y0, base_pt * 0.94),
                _pdf_y_ticks(y_ticks_n, x0, base_pt * 0.94),
                pdf_text_cmd(0.5 * (x0 + x1), 22.0, "Time", base_pt, ha='center', va='baseline'),
                pdf_text_cmd(20.0, 0.5 * (y0 + y1), "Number of data", base_pt, ha='center', va='center', rotate_90=True),
                pdf_text_cmd(0.5 * (x0 + x1), y1 + 26.0, f"Number of {varcli} data in all stations", title_pt, bold=True, ha='center', va='center'),
            ]
            writer.add_page_raw(b"".join(parts_n))

            # 3c. Histogram of all data (log barplot)
            valid_all = dat_q[~np.isnan(dat_q)]
            if valid_all.size > 0:
                zx_all = _r_hist_breaks(valid_all)
                zy_all = _r_hist_counts(valid_all, zx_all)
                writer.add_page_compressed(
                    _render_log_barplot_page(
                        zx_all, [(zy_all, _C5)], varcli, "Histogram of all data",
                        base_pt, title_pt, label_edges=False,
                    )
                )

            # 4. Correlogram, Dendrogram, and Station Map (clihomog.R L1755-1840)
            if nei > 2 and corm is not None and est_d_clust is not None:
                # 4a. Correlogram (100x100 RGB XObject image)
                x0, y0, x1, y1 = _BOX_STD
                w, h = x1 - x0, y1 - y0
                xd_full = est_d_clust.ravel()
                yc_full = corm.ravel()
                valid_c = np.isfinite(xd_full) & np.isfinite(yc_full)
                xmin, xmax, ymin, ymax = 0.0, 1.0, -1.0, 1.0
                corr_xobj: Optional[Dict[str, int]] = None
                img_cmd = b""
                if np.any(valid_c):
                    xd_v = xd_full[valid_c]
                    yc_v = yc_full[valid_c]
                    xmin = float(math.floor(min(0.0, float(np.min(xd_v)))))
                    xmax = float(math.ceil(float(np.max(xd_v))))
                    if xmax <= xmin:
                        xmax = xmin + 1.0
                    ymin = float(math.floor(min(0.0, float(np.min(yc_v)))))
                    ymax = float(math.ceil(float(np.max(yc_v))))
                    if ymax <= ymin:
                        ymax = ymin + 1.0
                    xbin = np.linspace(xmin, xmax, 100)
                    ybin = np.linspace(ymin, ymax, 100)
                    ix = np.clip(np.searchsorted(xbin, xd_v, side='right') - 1, 0, 99)
                    iy = np.clip(np.searchsorted(ybin, yc_v, side='right') - 1, 0, 99)
                    freq2d = np.zeros((100, 100), dtype=np.int32)
                    np.add.at(freq2d, (iy, ix), 1)
                    nz_max = int(np.max(freq2d))
                    rgb_img = np.full((100, 100, 3), 255, dtype=np.uint8)
                    if nz_max > 0:
                        n_cols = min(16, nz_max)
                        pal = _r_rainbow_rev_rgb(16)[:n_cols]
                        # Flip vertically so row 0 is ymax (PDF top-down image)
                        f_top = freq2d[::-1]
                        nz_m = f_top > 0
                        if nz_max == 1:
                            c_idx = np.zeros_like(f_top)
                        else:
                            c_idx = np.clip(
                                np.floor((f_top - 1) * (n_cols - 1) / float(nz_max - 1)).astype(np.int32),
                                0,
                                n_cols - 1,
                            )
                        rgb_img[nz_m] = pal[c_idx[nz_m]]
                    c_oid = writer.add_rgb_image_xobject(rgb_img.tobytes(), width=100, height=100)
                    corr_xobj = {"Im1": c_oid}
                    img_cmd = f"q {w:.2f} 0 0 {h:.2f} {x0:.2f} {y0:.2f} cm /Im1 Do Q\n".encode("ascii")

                x_sc_c = w / max(1e-9, xmax - xmin)
                y_sc_c = h / max(1e-9, ymax - ymin)
                xt_c = [(x0 + (v - xmin) * x_sc_c, _fmt_num(v)) for v in _r_pretty(xmin, xmax, n=5) if xmin <= v <= xmax]
                yt_c = [(y0 + (v - ymin) * y_sc_c, _fmt_num(v)) for v in _r_pretty(ymin, ymax, n=5) if ymin <= v <= ymax]
                y_zero_c = y0 + (0.0 - ymin) * y_sc_c
                corr_title = (
                    f"Correlogram of {nclust} sampled {varcli} series\n(First differences)"
                    if nei > nclust
                    else f"Correlogram of first difference {varcli} series"
                )
                parts_c = [
                    img_cmd,
                    _pdf_dotted_grid(x0, y0, x1, y1, [xp for xp, _ in xt_c], [yp for yp, _ in yt_c], '#4d4d4d'),
                    (b"q " + pdf_rgb_stroke(_C2) + f"0.95 w [] 0 d {x0:.2f} {y_zero_c:.2f} m {x1:.2f} {y_zero_c:.2f} l S Q\n".encode("ascii")) if ymin <= 0.0 <= ymax else b"",
                    _pdf_box_frame(x0, y0, x1, y1),
                    _pdf_x_ticks(xt_c, y0, base_pt * 0.94),
                    _pdf_y_ticks(yt_c, x0, base_pt * 0.94),
                    pdf_text_cmd(0.5 * (x0 + x1), 22.0, "Distance (km)", base_pt, ha='center', va='baseline'),
                    pdf_text_cmd(20.0, 0.5 * (y0 + y1), "Correlation coefficient", base_pt, ha='center', va='center', rotate_90=True),
                    pdf_multiline_text(0.5 * (x0 + x1), y1 + 31.0, corr_title, title_pt, bold=True, ha='center', va='center', linespacing=1.18),
                ]
                writer.add_page_raw(b"".join(parts_c), xobjects=corr_xobj)

                # 4b. Dendrogram (scipy no_plot=True -> pure black PDF vector segments)
                if hc_tree is not None and splc is not None:
                    x0, y0, x1, y1 = _BOX_STD
                    w, h = x1 - x0, y1 - y0
                    labels_dn = [str(int(k) + 1) for k in splc]
                    dn_data = dendrogram(hc_tree, labels=labels_dn, no_plot=True)
                    icoord = np.asarray(dn_data['icoord'], dtype=np.float64)
                    dcoord = np.asarray(dn_data['dcoord'], dtype=np.float64)
                    ivl = dn_data['ivl']
                    n_leaves = max(1, len(ivl))
                    dx_lo, dx_hi = 0.0, float(n_leaves * 10)
                    dy_hi = max(1e-6, float(np.max(dcoord)) * 1.04) if dcoord.size > 0 else 1.0
                    dy_lo = 0.0
                    # Reserve small gap at bottom for vertical leaf labels
                    y_base = y0 + 18.0
                    h_dn = y1 - y_base

                    def mx_d(v: float) -> float:
                        return x0 + (v - dx_lo) * (w / max(1e-9, dx_hi - dx_lo))

                    def my_d(v: float) -> float:
                        return y_base + (v - dy_lo) * (h_dn / dy_hi)

                    parts_dn = [b"q 0 0 0 RG 0.7 w [] 0 d\n"]
                    for seg_x, seg_y in zip(icoord, dcoord):
                        parts_dn.append(
                            f"{mx_d(seg_x[0]):.2f} {my_d(seg_y[0]):.2f} m "
                            f"{mx_d(seg_x[1]):.2f} {my_d(seg_y[1]):.2f} l "
                            f"{mx_d(seg_x[2]):.2f} {my_d(seg_y[2]):.2f} l "
                            f"{mx_d(seg_x[3]):.2f} {my_d(seg_y[3]):.2f} l S\n".encode("ascii")
                        )
                    parts_dn.append(b"Q\n")

                    nc_dn = len(np.unique(ct)) if ct is not None else 1
                    if nc_dn > 1 and cutlev is not None and dy_lo <= cutlev <= dy_hi:
                        yc_px = my_d(float(cutlev))
                        parts_dn.append(
                            b"q " + pdf_rgb_stroke(_C2) + f"0.95 w [4 4] 0 d {x0:.2f} {yc_px:.2f} m {x1:.2f} {yc_px:.2f} l S Q\n".encode("ascii")
                        )

                    # Vertical leaf labels
                    leaf_fs = 4.2 if n_leaves > 150 else (6.5 if n_leaves > 60 else 9.0)
                    for idx_l, lbl in enumerate(ivl):
                        lx = mx_d(5.0 + 10.0 * idx_l)
                        parts_dn.append(pdf_text_cmd(lx, y_base - 3.0, str(lbl), leaf_fs, ha='right', va='center', rotate_90=True))

                    # Open left Y axis with rotated labels (matching R las=0)
                    yt_dn = [(my_d(v), _fmt_num(v)) for v in _r_pretty(0.0, dy_hi / 1.04, n=5) if 0.0 <= v <= dy_hi]
                    parts_dn.append(f"q 0 0 0 RG 0.75 w [] 0 d {x0 - 4.0:.2f} {my_d(0.0):.2f} m {x0 - 4.0:.2f} {yt_dn[-1][0] if yt_dn else y1:.2f} l S Q\n".encode("ascii"))
                    parts_dn.append(_pdf_y_ticks(yt_dn, x0 - 4.0, base_pt * 0.92, rotate_90=True))
                    dn_title = f"Dendrogram of {nclust} sampled stations" if nei > nclust else "Dendrogram of station clusters"
                    parts_dn.append(pdf_text_cmd(0.5 * (x0 + x1), 22.0, "Stations", base_pt, ha='center', va='baseline'))
                    parts_dn.append(pdf_text_cmd(20.0, 0.5 * (y_base + y1), "Dissimilarity", base_pt, ha='center', va='center', rotate_90=True))
                    parts_dn.append(pdf_text_cmd(0.5 * (x0 + x1), y1 + 26.0, dn_title, title_pt, bold=True, ha='center', va='center'))
                    writer.add_page_raw(b"".join(parts_dn))

                # 4c. Station locations map with embedded Natural Earth world borders
                if ct is not None and splc is not None:
                    xr = est_i['X'].to_numpy(dtype=np.float64)
                    yr = est_i['Y'].to_numpy(dtype=np.float64)
                    zxr_min, zxr_max = float(np.min(xr)), float(np.max(xr))
                    zyr_min, zyr_max = float(np.min(yr)), float(np.max(yr))
                    zxm = max((zxr_max - zxr_min) * 0.10, 0.05)
                    zym = max((zyr_max - zyr_min) * 0.10, 0.05)
                    xlim_m = (zxr_min - zxm, zxr_max + zxm)
                    ylim_m = (zyr_min - zym, zyr_max + zym)
                    mean_lat = 0.5 * (zyr_min + zyr_max)
                    cos_lat = max(0.05, abs(math.cos(math.radians(mean_lat))))
                    # Fit aspect box inside [68, 444] x [66, 438]
                    max_w, max_h = 376.0, 372.0
                    data_aspect = ((ylim_m[1] - ylim_m[0]) / max(1e-9, xlim_m[1] - xlim_m[0])) / cos_lat
                    if data_aspect >= max_h / max_w:
                        mh = max_h
                        mw = max_h / data_aspect
                    else:
                        mw = max_w
                        mh = max_w * data_aspect
                    mx0 = 256.0 - 0.5 * mw
                    mx1 = mx0 + mw
                    my0 = 252.0 - 0.5 * mh
                    my1 = my0 + mh
                    x_sc_m = mw / max(1e-9, xlim_m[1] - xlim_m[0])
                    y_sc_m = mh / max(1e-9, ylim_m[1] - ylim_m[0])

                    def map_x(v: float) -> float:
                        return mx0 + (v - xlim_m[0]) * x_sc_m

                    def map_y(v: float) -> float:
                        return my0 + (v - ylim_m[0]) * y_sc_m

                    xt_m = [(map_x(v), _fmt_num(v)) for v in _r_pretty(xlim_m[0], xlim_m[1], n=5) if xlim_m[0] <= v <= xlim_m[1]]
                    yt_m = [(map_y(v), _fmt_num(v)) for v in _r_pretty(ylim_m[0], ylim_m[1], n=5) if ylim_m[0] <= v <= ylim_m[1]]

                    parts_m = [
                        _pdf_dotted_grid(mx0, my0, mx1, my1, [xp for xp, _ in xt_m], [yp for yp, _ in yt_m], '#666666'),
                        f"q {mx0:.2f} {my0:.2f} {mw:.2f} {mh:.2f} re W n\n".encode("ascii"),
                    ]

                    # Draw embedded world borders intersecting viewport
                    w_lon, w_lat, w_starts, w_bbox = _load_world_borders()
                    if w_bbox.shape[0] > 0:
                        bmask = (
                            (w_bbox[:, 2] >= xlim_m[0]) & (w_bbox[:, 0] <= xlim_m[1])
                            & (w_bbox[:, 3] >= ylim_m[0]) & (w_bbox[:, 1] <= ylim_m[1])
                        )
                        idxs_b = np.where(bmask)[0]
                        if idxs_b.size > 0:
                            parts_m.append(b"q " + pdf_rgb_stroke(map_hex) + b"0.75 w [] 0 d\n")
                            for kb in idxs_b:
                                s0, s1 = int(w_starts[kb]), int(w_starts[kb + 1])
                                if s1 - s0 >= 2:
                                    bxs = mx0 + (w_lon[s0:s1].astype(np.float64) - xlim_m[0]) * x_sc_m
                                    pb_w = encode_polyline_bytes(
                                        bxs, w_lat[s0:s1].astype(np.float64), my0, ylim_m[0], y_sc_m,
                                        use_log10_m5=False, collapse_horizontal=False,
                                    )
                                    if pb_w:
                                        parts_m.append(pb_w)
                            parts_m.append(b"Q\n")

                    nc = len(np.unique(ct))
                    splc_arr = np.asarray(splc, dtype=np.int64)
                    if nei > 99:
                        in_sample = np.zeros(nei, dtype=bool)
                        in_sample[splc_arr] = True
                        unsampled = np.where(~in_sample)[0]
                        if unsampled.size > 0:
                            parts_m.append(b"q " + pdf_rgb_stroke(_C2) + b"0.6 w [] 0 d\n")
                            r_u = 1.9
                            for ui in unsampled:
                                ux, uy = map_x(float(xr[ui])), map_y(float(yr[ui]))
                                parts_m.append(
                                    f"{ux - r_u:.2f} {uy:.2f} m {ux + r_u:.2f} {uy:.2f} l "
                                    f"{ux:.2f} {uy - r_u:.2f} m {ux:.2f} {uy + r_u:.2f} l\n".encode("ascii")
                                )
                            parts_m.append(b"S Q\n")

                        for c_val in sorted(np.unique(ct)):
                            c_int = int(c_val)
                            idx_c = splc_arr[ct == c_val]
                            col_c = _C4 if nc == 1 else _COLORES2[(c_int - 1) % len(_COLORES2)]
                            pch_c = ((c_int - 1) % 9) + 1
                            for si in idx_c:
                                parts_m.append(_pdf_pch_marker(map_x(float(xr[si])), map_y(float(yr[si])), pch_c, 3.2, col_c))
                    else:
                        for idx_s in range(len(splc_arr)):
                            st_i = int(splc_arr[idx_s])
                            col_s = _C4 if nc == 1 else _COLORES2[(int(ct[idx_s]) - 1) % len(_COLORES2)]
                            parts_m.append(
                                pdf_text_cmd(map_x(float(xr[st_i])), map_y(float(yr[st_i])), str(st_i + 1), 10.5, ha='center', va='center', color=col_s)
                            )

                    parts_m.append(b"Q\n")  # end clip
                    parts_m.append(_pdf_box_frame(mx0, my0, mx1, my1))
                    parts_m.append(_pdf_x_ticks(xt_m, my0, base_pt * 0.94))
                    parts_m.append(_pdf_y_ticks(yt_m, mx0, base_pt * 0.94))
                    map_title = f"{varcli} station locations" if nc == 1 else f"{varcli} station locations ({nc} clusters)"
                    parts_m.append(pdf_text_cmd(0.5 * (mx0 + mx1), my1 + 26.0, map_title, title_pt, bold=True, ha='center', va='center'))
                    writer.add_page_raw(b"".join(parts_m))

            # onlyQC / cumc stops after initial graphics
            if only_qc:
                if verb:
                    print(f" PDF saved (onlyQC): {pdf_file}")
                return pdf_file

            # 5. Stage-by-Stage Dividers, Splits, Histograms & Stage 3 Final Anomalies
            swa_val = int(round(swa)) if swa is not None else (5 * nm if nm > 0 else 365)
            wd_seq = list(wd) if wd is not None else [0.0, 0.0, 100.0]
            nref_seq = list(nref) if nref is not None else [10, 10, 4]
            splits_all = split_plots or []
            stage_hists = stage_hist_tvx or {}

            if stages_executed is None:
                eff_inht = (0.0, 0.0) if (expl or metad) else inht
                stages_to_render: List[Dict[str, Any]] = []
                for ks in (1, 2, 3):
                    if ks < 3:
                        inh_k = float(eff_inht[ks - 1]) if ks - 1 < len(eff_inht) else 0.0
                        if inh_k == 0.0:
                            continue
                    else:
                        inh_k = 0.0
                    stages_to_render.append({
                        'ks': ks,
                        'inh': inh_k,
                        'wd': float(wd_seq[min(ks - 1, len(wd_seq) - 1)]),
                        'nref': int(nref_seq[min(ks - 1, len(nref_seq) - 1)]),
                        'draw_splits_summary': bool(ks == 2 or (ks < 3 and inh_k < 1.0)),
                    })
            else:
                stages_to_render = list(stages_executed)

            # Prebuild static background shared by ALL anomaly pages (splits + Stage 3)
            anom_bg = _build_anomaly_static_bg(ticks_anom, grd_hex, base_pt, cex)
            has_stage_tags = any('stage' in sp for sp in splits_all)
            splits_emitted = False

            for stg in stages_to_render:
                ks = int(stg['ks'])
                inh_k = float(stg.get('inh', 0.0))
                wd_k = float(stg.get('wd', wd_seq[min(ks - 1, len(wd_seq) - 1)]))
                nref_k = int(stg.get('nref', nref_seq[min(ks - 1, len(nref_seq) - 1)]))

                if cumc is None:
                    if ks == 1:
                        sub_txt = (
                            f"Binary splits on {swa_val} terms\n"
                            f"stepped windows with\n"
                            f"std={std}, {inhtest}>{int(round(inh_k))}\n"
                            f"and wd={int(round(wd_k))} km"
                        )
                        sub_sz = 22.0
                    elif ks == 2:
                        sub_txt = (
                            f"Binary splits on\n"
                            f"whole series with\n"
                            f"std={std}, {inhtest}>{int(round(inh_k))}\n"
                            f"and wd={int(round(wd_k))} km"
                        )
                        sub_sz = 24.5
                    else:
                        sub_txt = (
                            f"Final anomalies of the\n"
                            f"homogenized series with\n"
                            f"wd = {int(round(wd_k))} km and nref = {nref_k}"
                        )
                        sub_sz = 20.5
                    writer.add_page_compressed(
                        _build_text_page_compressed(f"Stage {ks}", sub_txt, top_size=31.0, bottom_size=sub_sz)
                    )

                if ks in (1, 2):
                    if has_stage_tags:
                        stage_splits = [sp for sp in splits_all if int(sp.get('stage', 1)) == ks]
                    elif not splits_emitted:
                        stage_splits = splits_all
                        splits_emitted = True
                    else:
                        stage_splits = []

                    def _render_split_item(sp: Dict[str, Any]) -> bytes:
                        kp_px = float(xs_anom[int(sp['kp']) - 1])
                        return _render_anomaly_page_compressed(
                            static_bg=anom_bg,
                            xs_px=xs_anom,
                            sanom_col=sp['sanom'],
                            nrefs_col=sp.get('nrefs'),
                            mindist_col=sp.get('mindist'),
                            title=sp['title'],
                            lw=lw_anom,
                            title_pt=title_pt,
                            score_fs=score_fs,
                            markers=[(kp_px, _C2, b"[4 4] 0", 5.02, str(int(sp['score'])), _C1)],
                        )

                    writer.add_pages_parallel(stage_splits, _render_split_item, n_threads=n_threads, executor=pool)

                    tvx_k = stage_hists.get(ks)
                    if tvx_k is not None:
                        z_pos = tvx_k[np.isfinite(tvx_k) & (tvx_k > 0.0)]
                        h_bytes = _render_open_hist_page(
                            z_pos, _C3 if ks == 1 else _C5, inhtest, "Frequency",
                            f"Histogram of maximum {inhtest} (Stage {ks})", base_pt, title_pt, nbins=20,
                        )
                        if h_bytes is not None:
                            writer.add_page_compressed(h_bytes)

                    if stg.get('draw_splits_summary', False):
                        nsp_arr = np.asarray(nsp, dtype=np.float64)
                        max_sp = max(9, int(np.max(nsp_arr)) + 1) if nsp_arr.size > 0 else 9
                        brks_sp = np.arange(0, max_sp + 1, dtype=np.float64) - 0.5
                        sp_bytes = _render_open_hist_page(
                            nsp_arr, _C7, "Number of splits", "Number of stations",
                            "Number of splits per station", base_pt, title_pt, breaks=brks_sp,
                        )
                        if sp_bytes is not None:
                            writer.add_page_compressed(sp_bytes)

                        # Splits per year (separate page, red vertical needles)
                        x0, y0, x1, y1 = _BOX_STD
                        w, h = x1 - x0, y1 - y0
                        yrs_axis = np.arange(anyi, anyf + 1, dtype=np.float64)
                        nsy_arr = np.asarray(nsy, dtype=np.float64)
                        ymax_yr = float(max(10, int(np.max(nsy_arr)))) if nsy_arr.size > 0 else 10.0
                        x_lo_y, x_hi_y = (float(anyi) - 0.5, float(anyf) + 0.5) if anyf <= anyi else _r_pad(float(anyi), float(anyf), 0.04)
                        y_lo_y, y_hi_y = _r_pad(0.0, ymax_yr, 0.04)
                        x_sc_y = w / max(1e-9, x_hi_y - x_lo_y)
                        y_sc_y = h / max(1e-9, y_hi_y - y_lo_y)
                        if anyf <= anyi:
                            xt_y = [(x0 + (float(anyi) - x_lo_y) * x_sc_y, str(anyi))]
                        else:
                            xt_y = [(x0 + (v - x_lo_y) * x_sc_y, _fmt_num(v)) for v in _r_pretty(float(anyi), float(anyf), n=5) if x_lo_y <= v <= x_hi_y]
                        yt_y = [(y0 + (v - y_lo_y) * y_sc_y, _fmt_num(v)) for v in _r_pretty(0.0, ymax_yr, n=5) if y_lo_y <= v <= y_hi_y]
                        w_bar = float(min(5, int(math.ceil(400.0 / max(1, na))))) * 0.85
                        y0_bar = y0 + (0.0 - y_lo_y) * y_sc_y
                        parts_yr = [
                            _pdf_dotted_grid(x0, y0, x1, y1, [xp for xp, _ in xt_y], [yp for yp, _ in yt_y], grd_hex),
                            f"q {x0:.2f} {y0:.2f} {w:.2f} {h:.2f} re W n\n".encode("ascii"),
                            b"q " + pdf_rgb_stroke(_C2) + f"{w_bar:.2f} w 1 J [] 0 d\n".encode("ascii"),
                        ]
                        for yv, nv in zip(yrs_axis, nsy_arr):
                            if nv > 0:
                                xp = x0 + (yv - x_lo_y) * x_sc_y
                                yp = y0 + (nv - y_lo_y) * y_sc_y
                                parts_yr.append(f"{xp:.2f} {y0_bar:.2f} m {xp:.2f} {yp:.2f} l\n".encode("ascii"))
                        parts_yr.append(b"S Q Q\n")
                        parts_yr.append(_pdf_box_frame(x0, y0, x1, y1))
                        parts_yr.append(_pdf_x_ticks(xt_y, y0, base_pt * 0.94))
                        parts_yr.append(_pdf_y_ticks(yt_y, x0, base_pt * 0.94))
                        parts_yr.append(pdf_text_cmd(0.5 * (x0 + x1), 22.0, "Years", base_pt, ha='center', va='baseline'))
                        parts_yr.append(pdf_text_cmd(20.0, 0.5 * (y0 + y1), "Number of splits", base_pt, ha='center', va='center', rotate_90=True))
                        parts_yr.append(pdf_text_cmd(0.5 * (x0 + x1), y1 + 26.0, "Number of splits per year", title_pt, bold=True, ha='center', va='center'))
                        writer.add_page_raw(b"".join(parts_yr))

                elif ks == 3:
                    # Pre-group derived series indices by original station (exact R loop order)
                    by_orig: List[List[int]] = [[] for _ in range(nei)]
                    for idx_s, orig_1b in enumerate(iest):
                        by_orig[orig_1b - 1].append(idx_s)
                    ordered_s = [i_s for group_s in by_orig for i_s in group_s]
                    has_nr = nrefs is not None and nrefs.ndim == 2 and nrefs.shape == (nd, ne)
                    has_md = mindist is not None and mindist.ndim == 2 and mindist.shape == (nd, ne)
                    codes_c = [str(c) for c in est_c['Code']]
                    names_c = [str(nm_s) for nm_s in est_c['Name']]

                    def _render_stage3_item(i_s: int) -> bytes:
                        markers_s: List[Tuple[float, str, bytes, float, str, str]] = []
                        tv_w = float(tVx_final[i_s]) if i_s < len(tVx_final) else np.nan
                        if np.isfinite(tv_w) and math.floor(tv_w) >= 1 and int(kpx_w_final[i_s]) > 0:
                            kp_w = float(xs_anom[int(kpx_w_final[i_s]) - 1])
                            markers_s.append((kp_w, _C3, b"[4 4] 0", 5.02, str(int(math.floor(tv_w))), _C3))
                        tv_g = float(snht_final[i_s]) if i_s < len(snht_final) else np.nan
                        if np.isfinite(tv_g) and math.floor(tv_g) >= 1 and int(kpx_g_final[i_s]) > 0:
                            kp_g = float(xs_anom[int(kpx_g_final[i_s]) - 1])
                            markers_s.append((kp_g, _C1, b"[4 2 1 2] 0", -5.2, str(int(math.floor(tv_g))), _C1))
                        return _render_anomaly_page_compressed(
                            static_bg=anom_bg,
                            xs_px=xs_anom,
                            sanom_col=sanom[:, i_s],
                            nrefs_col=nrefs[:, i_s] if has_nr else None,
                            mindist_col=mindist[:, i_s] if has_md else None,
                            title=f"{varcli}   {i_s + 1} ({codes_c[i_s]})\n{names_c[i_s]}",
                            lw=lw_anom,
                            title_pt=title_pt,
                            score_fs=score_fs,
                            markers=markers_s,
                        )

                    writer.add_pages_parallel(ordered_s, _render_stage3_item, n_threads=n_threads, executor=pool)

            # 6. Final Graphics Divider & Adjusted Series / Corrections (parallel batched)
            writer.add_page_compressed(
                _build_text_page_compressed(
                    "Final graphics",
                    "Adjusted series and\napplied corrections",
                    top_size=31.0,
                    bottom_size=22.5,
                )
            )

            ndpy = int(round(nd / max(1, na)))
            if nd <= 120 or nd < ndpy * 3:
                w_flt = 1
                ylabd = f"Data{unit_suffix}"
                scale_flt = 1.0
            else:
                w_flt = ndpy
                if annual == 'sum':
                    ylabd = f"Running annual totals{unit_suffix}"
                    scale_flt = 1.0
                else:
                    ylabd = f"Running annual means{unit_suffix}"
                    scale_flt = 1.0 / float(ndpy)
            ylab_c = "Correction factors" if std == 2 else f"Correction terms{unit_suffix}"

            by_orig_f: List[List[int]] = [[] for _ in range(nei)]
            for idx_s, orig_1b in enumerate(iest):
                by_orig_f[orig_1b - 1].append(idx_s)
            codes_i = [str(c) for c in est_c['Code'].iloc[:nei]]
            names_i = [str(nm_s) for nm_s in est_c['Name'].iloc[:nei]]

            def _render_final_item(st_i: int) -> bytes:
                return _render_final_adj_corr_page(
                    st_idx=st_i,
                    wi=by_orig_f[st_i],
                    xs_px=xs_std,
                    time_ticks=ticks_std,
                    dat_q=dat_q,
                    dah=dah,
                    w_flt=w_flt,
                    scale_flt=scale_flt,
                    std=std,
                    ylabd=ylabd,
                    ylab_c=ylab_c,
                    title=f"{varcli}   {st_i + 1} ({codes_i[st_i]})\n{names_i[st_i]}",
                    grd_hex=grd_hex,
                    base_pt=base_pt,
                    title_pt=title_pt,
                )

            writer.add_pages_parallel(list(range(nei)), _render_final_item, n_threads=n_threads, executor=pool)

            # 7. Final Histograms & Quality/Singularity
            inht_0 = float(inht[0]) if len(inht) > 0 else 0.0
            inht_1 = float(inht[1]) if len(inht) > 1 else inht_0

            if inht_0 > 0.0 or expl:
                z_w = tVx_final[np.isfinite(tVx_final) & (tVx_final > 0.0)]
                hw = _render_open_hist_page(
                    z_w, _C3, inhtest, "Frequency", f"Histogram of maximum windowed {inhtest}",
                    base_pt, title_pt, nbins=20,
                )
                if hw is not None:
                    writer.add_page_compressed(hw)

            if inht_1 > 0.0 or expl:
                z_g = snht_final[np.isfinite(snht_final)]
                hg = _render_open_hist_page(
                    z_g, _C5, inhtest, "Frequency", f"Histogram of maximum global {inhtest}",
                    base_pt, title_pt, nbins=20,
                )
                if hg is not None:
                    writer.add_page_compressed(hg)

            # Standardized anomalies histogram (green + orange2 restored + red deleted)
            combined_parts = [sanom.ravel()]
            if outan is not None:
                combined_parts.append(outan.ravel())
            combined = np.concatenate(combined_parts)
            combined = combined[np.isfinite(combined)]
            if combined.size > 0:
                zx_a = _r_hist_breaks(combined)
                zy_base = _r_hist_counts(combined, zx_a)
                del_anom = np.empty(0, dtype=np.float64)
                if out_df is not None and len(out_df) > 0 and 'Deleted' in out_df.columns:
                    col_an = 'Anomaly (std.devs.)' if 'Anomaly (std.devs.)' in out_df.columns else 'Anomaly'
                    if col_an in out_df.columns:
                        del_anom = out_df.loc[out_df['Deleted'] == 1, col_an].dropna().to_numpy(dtype=np.float64)
                del_set = set(float(v) for v in del_anom)
                restored_anom = np.asarray(
                    [float(v) for v in (delout or []) if np.isfinite(v) and float(v) not in del_set],
                    dtype=np.float64,
                )
                layers_a: List[Tuple[np.ndarray, str]] = [(zy_base, _SANOM_GREEN)]
                if restored_anom.size > 0:
                    layers_a.append((_r_hist_counts(restored_anom, zx_a), _C7))
                if del_anom.size > 0:
                    layers_a.append((_r_hist_counts(del_anom, zx_a), _C2))
                writer.add_page_compressed(
                    _render_log_barplot_page(
                        zx_a, layers_a, "Anomalies (standard deviations)",
                        "Histogram of standardized anomalies",
                        base_pt, title_pt, label_edges=True,
                    )
                )

            # Station's quality/singularity
            x0, y0, x1, y1 = _BOX_STD
            w, h = x1 - x0, y1 - y0
            rmse_fin = rmse[np.isfinite(rmse)]
            snht_fin = snht_final[np.isfinite(snht_final)]
            xmax_q = max(1.0, float(np.max(rmse_fin))) if rmse_fin.size > 0 else 1.0
            ymax_q = max(50.0, float(np.max(snht_fin))) if snht_fin.size > 0 else 50.0
            x_lo_q, x_hi_q = _r_pad(0.0, xmax_q, 0.04)
            y_lo_q, y_hi_q = _r_pad(0.0, ymax_q, 0.04)
            x_sc_q = w / max(1e-9, x_hi_q - x_lo_q)
            y_sc_q = h / max(1e-9, y_hi_q - y_lo_q)
            xt_q = [(x0 + (v - x_lo_q) * x_sc_q, _fmt_num(v)) for v in _r_pretty(0.0, xmax_q, n=5) if x_lo_q <= v <= x_hi_q]
            yt_q = [(y0 + (v - y_lo_q) * y_sc_q, _fmt_num(v)) for v in _r_pretty(0.0, ymax_q, n=5) if y_lo_q <= v <= y_hi_q]
            parts_q = [
                _pdf_dotted_grid(x0, y0, x1, y1, [xp for xp, _ in xt_q], [yp for yp, _ in yt_q], grd_hex),
                f"q {x0:.2f} {y0:.2f} {w:.2f} {h:.2f} re W n\n".encode("ascii"),
            ]
            for idx_s in range(ne):
                if np.isfinite(rmse[idx_s]) and np.isfinite(snht_final[idx_s]):
                    px = x0 + (float(rmse[idx_s]) - x_lo_q) * x_sc_q
                    py = y0 + (float(snht_final[idx_s]) - y_lo_q) * y_sc_q
                    parts_q.append(pdf_text_cmd(px, py, str(idx_s + 1), 10.5, ha='center', va='center', color=_C4))
            parts_q.append(b"Q\n")
            parts_q.append(_pdf_box_frame(x0, y0, x1, y1))
            parts_q.append(_pdf_x_ticks(xt_q, y0, base_pt * 0.94))
            parts_q.append(_pdf_y_ticks(yt_q, x0, base_pt * 0.94))
            parts_q.append(pdf_text_cmd(0.5 * (x0 + x1), 22.0, f"RMSE{unit_suffix}", base_pt, ha='center', va='baseline'))
            parts_q.append(pdf_text_cmd(20.0, 0.5 * (y0 + y1), inhtest, base_pt, ha='center', va='center', rotate_90=True))
            parts_q.append(pdf_text_cmd(0.5 * (x0 + x1), y1 + 26.0, "Station's quality/singularity", title_pt, bold=True, ha='center', va='center'))
            writer.add_page_raw(b"".join(parts_q))

        if verb:
            print(f" PDF saved: {pdf_file}")
        return pdf_file

    except Exception as exc:
        if verb:
            print(f" Error generating PDF: {exc}")
        return None
    finally:
        if own_exec and pool is not None:
            pool.shutdown(wait=True)
