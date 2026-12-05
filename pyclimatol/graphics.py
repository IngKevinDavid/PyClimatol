"""
pyclimatol/graphics.py - Diagnostic PDF graphics with visual and structural
parity to R climatol 4.5-0 (clihomog.R lines 1437-2758).
"""

from __future__ import annotations

import colorsys
import math
import re
from typing import Any, Dict, List, Optional, Sequence, Tuple

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.colors import ListedColormap
from matplotlib.ticker import FuncFormatter, LogLocator, MaxNLocator, NullLocator
import numpy as np
from scipy.cluster.hierarchy import dendrogram

from ._world_map import draw_world_borders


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
# Second differences boxplot fill: R hsv(0.2, 0.5, 1) -> (0.8, 1.0, 0.5)
_SDIF_FILL = '#ccff80'
# Standardized anomalies base fill: R 'green' -> #00ff00
_SANOM_GREEN = '#00ff00'

# R pch=1..9 marker mapping for station cluster map when ne > 99
# (circle, triangle-up, plus, cross, diamond, triangle-down, square-x/square, star, diamond-plus)
_R_PCH_MARKERS = {
    1: ('o', False),
    2: ('^', False),
    3: ('+', True),
    4: ('x', True),
    5: ('D', False),
    6: ('v', False),
    7: ('s', False),
    8: ('*', True),
    9: ('d', False),
}

# Standard R pdf() square page geometry (7 x 7 inches = 504 x 504 pt)
_FIGSIZE = (7.0, 7.0)
_DEFAULT_MARGINS = dict(left=0.14, right=0.94, bottom=0.145, top=0.87)
_ANOM_MARGINS = dict(left=0.14, right=0.915, bottom=0.145, top=0.87)
_MAP_MARGINS = dict(left=0.14, right=0.88, bottom=0.13, top=0.87)
_FINAL_MARGINS = dict(left=0.14, right=0.94, bottom=0.14, top=0.87, hspace=0.0)


def _parse_r_color(col: Optional[str], default: str = '#666666') -> str:
    """Convert R color expressions like grey(.4) or gray(0.3) to hex strings."""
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


def _r_rainbow_rev(n: int = 16) -> List[str]:
    """Replicate R rev(rainbow(n, start=0, end=2/3)) discrete colormap."""
    if n <= 1:
        return ['#0000ff']
    cols = []
    for k in range(n):
        hue = (2.0 / 3.0) * (1.0 - float(k) / float(n - 1))
        r, g, b = colorsys.hsv_to_rgb(hue, 1.0, 1.0)
        cols.append(f'#{int(round(r * 255)):02x}{int(round(g * 255)):02x}{int(round(b * 255)):02x}')
    return cols


def _r_pretty(lo: float, hi: float, n: int = 5) -> np.ndarray:
    """Approximate R's pretty(c(lo, hi), n) tick/break generator."""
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
    # Snap tiny floating-point noise near zero
    arr[np.abs(arr) < step * 1e-10] = 0.0
    return arr


def _r_hist_breaks(vals: np.ndarray, nbins: Optional[int] = None) -> np.ndarray:
    """Replicate R hist(..., breaks=...) using Sturges rule + pretty breaks."""
    vmin = float(np.min(vals))
    vmax = float(np.max(vals))
    if nbins is None:
        n_target = max(1, int(math.ceil(math.log2(max(1, vals.size)) + 1.0)))
    else:
        n_target = max(1, int(nbins))
    return _r_pretty(vmin, vmax, n=n_target)


def _r_hist_counts(vals: np.ndarray, breaks: np.ndarray) -> np.ndarray:
    """
    Replicate R hist(..., right=TRUE, include.lowest=TRUE) binning semantics:
    [b0, b1], (b1, b2], ..., (b_{k-1}, b_k].
    """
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
    """Fallback Tukey fivenum boxplot stats when qc_info did not precompute them."""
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
    """Apply base-R xaxs='r' / yaxs='r' 4% range expansion."""
    span = hi - lo
    if span <= 0.0 or not np.isfinite(span):
        pad = abs(lo) * frac if lo != 0.0 else 0.5
        return lo - pad, hi + pad
    pad = span * frac
    return lo - pad, hi + pad


def _fmt_num_label(v: float) -> str:
    """Format tick/bin label cleanly like base R."""
    if abs(v - round(v)) < 1e-9:
        return str(int(round(v)))
    return f"{v:g}"


def _r_style_rcparams(cex: float = 1.1) -> Dict[str, Any]:
    """Return Matplotlib rcParams dict matching base R pdf() Helvetica styling."""
    base_pt = 11.5 * float(cex)
    title_pt = 13.5 * float(cex)
    return {
        'font.family': 'sans-serif',
        'font.sans-serif': ['Helvetica', 'Arial', 'DejaVu Sans'],
        'axes.unicode_minus': True,
        'pdf.fonttype': 42,
        'axes.edgecolor': 'black',
        'axes.linewidth': 0.8,
        'axes.titlesize': title_pt,
        'axes.titleweight': 'bold',
        'axes.titlepad': 14.0,
        'axes.labelsize': base_pt,
        'axes.labelpad': 8.0,
        'xtick.labelsize': base_pt * 0.96,
        'ytick.labelsize': base_pt * 0.96,
        'xtick.direction': 'out',
        'ytick.direction': 'out',
        'xtick.major.size': 5.5,
        'ytick.major.size': 5.5,
        'xtick.major.width': 0.8,
        'ytick.major.width': 0.8,
        'xtick.major.pad': 5.5,
        'ytick.major.pad': 5.5,
        'figure.facecolor': 'white',
        'axes.facecolor': 'white',
        'savefig.facecolor': 'white',
    }


def _apply_r_grid(ax, grdcol: str, axis: str = 'both') -> None:
    """Apply R-style dotted background grid (lty=3)."""
    ax.set_axisbelow(True)
    ax.grid(True, which='major', axis=axis, color=grdcol, linestyle=(0, (1, 3)), linewidth=0.75, alpha=0.9)


def _apply_open_r_axes(ax, show_bottom: bool = True) -> None:
    """Replicate base-R hist()/barplot()/hclust() open spines (no top/right frame)."""
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)
    ax.spines['bottom'].set_visible(show_bottom)
    ax.spines['left'].set_position(('outward', 4))
    if show_bottom:
        ax.spines['bottom'].set_position(('outward', 4))
    else:
        ax.tick_params(axis='x', length=0)


def _r_log_formatter(val: float, _pos: Any = None) -> str:
    """Format log y-ticks as 1e+00, 1e+01, 1e+02, ... matching R barplot(log='y')."""
    if val <= 0:
        return ''
    exp = math.log10(val)
    if abs(exp - round(exp)) < 1e-6:
        return f"1e+{int(round(exp)):02d}" if exp >= 0 else f"1e-{int(round(-exp)):02d}"
    return ''


def _centered_moving_filter(y: np.ndarray, window: int) -> np.ndarray:
    """
    Vectorized centered moving sum replicating R's stats::filter(y, rep(1, w), sides=2).
    """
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
        valid = nans == 0
        out[half_left:n - half_right] = np.where(valid, sums, np.nan)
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


def _new_square_fig(margins: Optional[Dict[str, float]] = None):
    fig, ax = plt.subplots(figsize=_FIGSIZE)
    m = _DEFAULT_MARGINS if margins is None else margins
    fig.subplots_adjust(**m)
    return fig, ax


def _save_text_page(
    pdf: PdfPages,
    top_text: str,
    bottom_text: str,
    top_size: float = 34.0,
    bottom_size: float = 24.0,
    top_y: float = 0.4,
    bottom_y: float = -0.3,
) -> None:
    """Create a blank square R divider/cover page matching plot(-1:1, -1:1, type='n')."""
    fig, ax = plt.subplots(figsize=_FIGSIZE)
    fig.subplots_adjust(left=0.05, right=0.95, bottom=0.05, top=0.95)
    ax.set_xlim(-1.0, 1.0)
    ax.set_ylim(-1.0, 1.0)
    ax.axis('off')
    ax.text(0.0, top_y, top_text, fontsize=top_size, fontweight='normal', ha='center', va='center')
    ax.text(
        0.0,
        bottom_y,
        bottom_text,
        fontsize=bottom_size,
        fontweight='normal',
        ha='center',
        va='center',
        linespacing=1.22,
    )
    pdf.savefig(fig)
    plt.close(fig)


def _plot_r_boxplot_group(
    pdf: PdfPages,
    stats_all: Sequence[Optional[Dict[str, Any]]],
    ke: np.ndarray,
    bp_outliers: Dict[str, List[Any]],
    facecolor: str,
    outlier_color: str,
    show_special_outliers: bool,
    ylabel: str,
    title: str,
    grdcol: str,
) -> None:
    """Plot one group (up to 40-50 stations) of R-style QC boxplots."""
    fig, ax = _new_square_fig()
    valid_stats = []
    valid_pos = []
    for pos, st_idx in enumerate(ke, start=1):
        st = stats_all[int(st_idx)]
        if st is not None:
            valid_stats.append(st)
            valid_pos.append(pos)

    if valid_stats:
        ax.bxp(
            valid_stats,
            positions=valid_pos,
            widths=0.65,
            patch_artist=True,
            showfliers=True,
            boxprops=dict(facecolor=facecolor, edgecolor='black', linewidth=0.75),
            medianprops=dict(color='black', linewidth=2.2),
            whiskerprops=dict(color='black', linestyle=(0, (3, 3)), linewidth=0.8),
            capprops=dict(color='black', linewidth=0.8),
            flierprops=dict(marker='s', markerfacecolor='black', markeredgecolor='black', markersize=3.0),
        )

    if show_special_outliers and bp_outliers:
        grp_arr = bp_outliers.get('group', [])
        out_arr = bp_outliers.get('out', [])
        if grp_arr:
            ke_map = {int(st_idx): pos for pos, st_idx in enumerate(ke, start=1)}
            xs, ys = [], []
            for g, val in zip(grp_arr, out_arr):
                if int(g) in ke_map and np.isfinite(val):
                    xs.append(ke_map[int(g)])
                    ys.append(float(val))
            if xs:
                ax.scatter(xs, ys, color=outlier_color, s=28, edgecolors='none', zorder=5)

    gsx = len(ke)
    ax.set_xlim(0.2, gsx + 0.8)
    # Match R axis(1, 1:gsx, ke, las=ifelse(max(ke)>100, 2, 1)) with clean non-overlapping labels
    ax.set_xticks(range(1, gsx + 1))
    if int(np.max(ke)) + 1 > 100:
        # Thin labels only if > 32 stations in a vertical-label group would collide
        step = 2 if gsx > 32 else 1
        labels = [str(int(k) + 1) if (i % step == 0) else '' for i, k in enumerate(ke)]
        ax.set_xticklabels(labels, rotation=90, fontsize=9.5)
    else:
        step = 3 if gsx > 25 else 1
        labels = [str(int(k) + 1) if (i % step == 0) else '' for i, k in enumerate(ke)]
        ax.set_xticklabels(labels, rotation=0)

    ax.set_xlabel("Stations")
    ax.set_ylabel(ylabel)
    ax.set_title(title)
    _apply_r_grid(ax, grdcol)
    pdf.savefig(fig)
    plt.close(fig)


def _plot_r_anomaly_series(
    pdf: PdfPages,
    x_dates,
    sanom_col: np.ndarray,
    nrefs_col: Optional[np.ndarray],
    mindist_col: Optional[np.ndarray],
    title: str,
    lw: float,
    grdcol: str,
    cex: float,
    markers: Sequence[Tuple[Any, str, str, float, str, str]],
) -> None:
    """
    Plot an R climatol standardized-anomalies page (split or Stage 3 final),
    including the lower log10(mindist)-5 (green4) and log10(nrefs)-5 (orange2)
    curves and right-margin labels ('1', '10', '100', '(km)', 'min.d.', 'n.ref.').

    markers entries: (x_dt, color, linestyle, text_y, text_str, text_color)
    """
    fig, ax = _new_square_fig(_ANOM_MARGINS)

    valid = np.isfinite(sanom_col)
    if np.any(valid):
        ax.vlines(x_dates[valid], 0.0, sanom_col[valid], color=_C4, linewidth=lw, zorder=3)

    ax.set_ylim(-5.4, 5.4)
    ax.set_yticks([-4, -2, 0, 2, 4])
    _apply_r_grid(ax, grdcol)
    ax.axhline(-3.0, color=grdcol, linestyle=(0, (1, 3)), linewidth=0.75, zorder=1)
    ax.axhline(-5.0, color=grdcol, linestyle=(0, (1, 3)), linewidth=0.75, zorder=1)

    if nrefs_col is not None and len(nrefs_col) == len(x_dates):
        with np.errstate(divide='ignore', invalid='ignore'):
            ynr = np.where(np.isfinite(nrefs_col) & (nrefs_col > 0.0), np.log10(nrefs_col) - 5.0, np.nan)
        ax.plot(x_dates, ynr, color=_C7, linewidth=0.95, zorder=4)

    if mindist_col is not None and len(mindist_col) == len(x_dates):
        with np.errstate(divide='ignore', invalid='ignore'):
            ymd = np.where(np.isfinite(mindist_col) & (mindist_col > 0.0), np.log10(mindist_col) - 5.0, np.nan)
        ax.plot(x_dates, ymd, color=_C3, linewidth=0.95, zorder=4)

    # Right-margin diagnostic labels (clihomog.R lines 2407-2412 & 2529-2534)
    lbl_fs = 10.0 * float(cex)
    y_trans = ax.get_yaxis_transform()
    ax.text(1.012, -5.0, '1', transform=y_trans, color=_C3, fontsize=lbl_fs, ha='left', va='center', clip_on=False)
    ax.text(1.012, -4.0, '10', transform=y_trans, color=_C3, fontsize=lbl_fs, ha='left', va='center', clip_on=False)
    ax.text(1.012, -3.0, '100', transform=y_trans, color=_C3, fontsize=lbl_fs, ha='left', va='center', clip_on=False)
    ax.text(1.012, -2.0, '(km)', transform=y_trans, color=_C3, fontsize=lbl_fs, ha='left', va='center', clip_on=False)
    ax.text(1.006, -5.42, 'min.d.', transform=y_trans, color=_C3, fontsize=lbl_fs * 0.95, ha='left', va='center', clip_on=False)
    ax.text(1.006, -5.85, 'n.ref.', transform=y_trans, color=_C7, fontsize=lbl_fs * 0.95, ha='left', va='center', clip_on=False)

    score_fs = 10.5 * float(cex)
    for x_dt, col, ls, ty, tstr, tcol in markers:
        ax.plot([x_dt, x_dt], [-5.0, 4.8], color=col, linestyle=ls, linewidth=0.95, zorder=5)
        ax.text(x_dt, ty, tstr, color=tcol, fontsize=score_fs, ha='center', va='center', zorder=6, clip_on=False)

    ax.set_xlabel("Time")
    ax.set_ylabel("Standardized anomalies (observed \u2212 computed)")
    ax.set_title(title)
    pdf.savefig(fig)
    plt.close(fig)


def _plot_r_hist(
    pdf: PdfPages,
    vals: np.ndarray,
    color: str,
    xlabel: str,
    ylabel: str,
    title: str,
    breaks: Optional[np.ndarray] = None,
    nbins: int = 20,
) -> None:
    """Plot an open-axes base-R hist() figure on a 7x7 square page."""
    clean = vals[np.isfinite(vals)]
    if clean.size == 0:
        return
    if breaks is None:
        breaks = _r_hist_breaks(clean, nbins=nbins)
    counts = _r_hist_counts(clean, breaks)
    widths = np.diff(breaks)
    fig, ax = _new_square_fig()
    ax.bar(breaks[:-1], counts, width=widths, align='edge', color=color, edgecolor='black', linewidth=0.75)
    _apply_open_r_axes(ax, show_bottom=True)
    ax.set_xlim(*_r_pad(float(breaks[0]), float(breaks[-1]), 0.04))
    ymax = max(1.0, float(np.max(counts)))
    ax.set_ylim(0.0, ymax * 1.04)
    ax.yaxis.set_major_locator(MaxNLocator(nbins=5, integer=True))
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    ax.set_title(title)
    pdf.savefig(fig)
    plt.close(fig)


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
) -> Optional[str]:
    """
    Generate diagnostic PDF matching R climatol 4.5-0 page structure, data layers,
    typography, colors, and layout.
    """
    grd_hex = _parse_r_color(grdcol, '#666666')
    map_hex = _parse_r_color(mapcol, '#666666')
    pdf_file = f"{fbas}.pdf"
    if verb:
        print(f"\n Generating diagnostic graphics: {pdf_file}")

    unit_suffix = f" ({uni})" if uni else ""
    x_dates = np.asarray(x.to_pydatetime() if hasattr(x, 'to_pydatetime') else x)
    lw_anom = 2.4 if nd < 100 else (1.5 if nd < 300 else 0.75)

    # Color for QC outliers: cyan3 if daily/subdaily metad=True (not deleted), else red
    qc_out_col = _C5 if (metad and nm < 1) else _C2
    pdf_meta = {'Title': 'homogen() graphics output', 'Creator': 'PyClimatol 4.5-0'}
    fignums_before = set(plt.get_fignums())

    try:
        with plt.rc_context(_r_style_rcparams(cex=cex)), PdfPages(pdf_file, metadata=pdf_meta) as pdf:
            # 1. Cover Page (clihomog.R L1441-1443)
            _save_text_page(
                pdf,
                top_text="CLIMATOL 4.5\u22120",
                bottom_text=f"Homogenization\ngraphic output of\n{varcli}\n{anyi}\u2212{anyf}",
                top_size=40.0,
                bottom_size=30.0,
                top_y=0.4,
                bottom_y=-0.45,
            )

            # 2. QC Boxplots & Run Lengths (clihomog.R L1528-1679)
            gs = 40
            groups = [np.arange(k, min(k + gs, nei)) for k in range(0, nei, gs)]
            if len(groups) > 1 and len(groups[-1]) <= 10:
                groups[-2] = np.concatenate([groups[-2], groups[-1]])
                groups.pop()

            qc_dict = qc_info or {}
            skewed = bool(qc_dict.get('skewed', False))

            # 2a. Boxplots of raw data (pre-deletion dat.0)
            qc_box_data = qc_dict.get('qc_box_data')
            if qc_box_data is None:
                src_raw = dat_o if dat_o is not None else dat_q
                qc_box_data = [_r_boxplot_stats_fallback(src_raw[:, idx], coef=1.5) for idx in range(nei)]
            bp_data = qc_dict.get('bp_data', {'group': [], 'out': []})
            for ke in groups:
                _plot_r_boxplot_group(
                    pdf=pdf,
                    stats_all=qc_box_data,
                    ke=ke,
                    bp_outliers=bp_data,
                    facecolor=_C5,
                    outlier_color=qc_out_col,
                    show_special_outliers=True,
                    ylabel=uni if uni else "Values",
                    title=f"{varcli} data",
                    grdcol=grd_hex,
                )

            # 2b. Boxplots of second differences (pre-spike-deletion daf)
            qc_box_sdif = qc_dict.get('qc_box_sdif')
            if qc_box_sdif is None:
                daf_fb = np.diff(np.diff(dat_q, axis=0), axis=0)
                qc_box_sdif = [_r_boxplot_stats_fallback(daf_fb[:, idx], coef=1.5) for idx in range(nei)]
            bp_sdif = qc_dict.get('bp_sdif', {'group': [], 'out': []})
            for ke in groups:
                _plot_r_boxplot_group(
                    pdf=pdf,
                    stats_all=qc_box_sdif,
                    ke=ke,
                    bp_outliers=bp_sdif,
                    facecolor=_SDIF_FILL,
                    outlier_color=qc_out_col,
                    show_special_outliers=(not skewed),
                    ylabel=f"Increments{unit_suffix}",
                    title=f"{varcli} second differences",
                    grdcol=grd_hex,
                )

            # 2c. Run lengths plot (clihomog.R L1661-1679)
            if 'rlenu' in qc_dict:
                rlenu = qc_dict['rlenu']
                rleth = qc_dict['rleth']
                rlenx = qc_dict['rlenx']
                snout = qc_dict['snout']
                for ke in groups:
                    fig, ax = _new_square_fig()
                    ylim_top = max(10, max(int(rlenx[idx]) for idx in ke))
                    xs_b, ys_b, xs_r, ys_r = [], [], [], []
                    for k in ke:
                        uz = rlenu[int(k)]
                        st_num = int(k) + 1
                        is_ex = int(snout[int(k)]) > 0
                        th = int(rleth[int(k)])
                        for val in uz:
                            if is_ex and not (metad and nm < 1) and int(val) > th:
                                xs_r.append(st_num)
                                ys_r.append(int(val))
                            else:
                                xs_b.append(st_num)
                                ys_b.append(int(val))
                    if xs_b:
                        ax.scatter(xs_b, ys_b, color=_C4, s=26, edgecolors='none', zorder=3)
                    if xs_r:
                        ax.scatter(xs_r, ys_r, color=_C2, s=26, edgecolors='none', zorder=4)
                    ax.set_xlim(*_r_pad(float(np.min(ke) + 1), float(np.max(ke) + 1), 0.04))
                    ax.set_ylim(*_r_pad(1.0, float(ylim_top), 0.04))
                    if int(np.max(ke)) + 1 > 100:
                        ax.tick_params(axis='x', labelrotation=90)
                    ax.set_xlabel("Stations")
                    ax.set_ylabel("No. of identical consecutive values")
                    ax.set_title(f"{varcli} run lengths")
                    _apply_r_grid(ax, grd_hex)
                    pdf.savefig(fig)
                    plt.close(fig)

            # 3. Initial Diagnostics: Availability, Number of Data, Histogram of All Data
            # 3a. Data availability (clihomog.R L1700-1720)
            if nm >= 0:
                fig, ax = _new_square_fig()
                avail = (~np.isnan(dat_q)).astype(np.uint8).T
                cmap_avail = ListedColormap(['#ffffff', _C4])
                ax.imshow(
                    avail,
                    aspect='auto',
                    cmap=cmap_avail,
                    vmin=0,
                    vmax=1,
                    interpolation='nearest',
                    origin='lower',
                    extent=[0.0, 1.0, 0.0, 1.0],
                )
                # R-exact year ticks on X axis
                yy = np.array([dt.year for dt in x_dates], dtype=np.int32)
                if np.unique(yy).size < 3:
                    yy_axis = np.arange(1, nd + 1, dtype=np.int32)
                else:
                    yy_axis = yy
                lb_x = _r_pretty(float(yy_axis.min()), float(yy_axis.max()), n=5)
                lb_x_ints = sorted({
                    int(round(v)) for v in lb_x
                    if abs(v - round(v)) < 1e-6 and int(yy_axis.min()) <= int(round(v)) <= int(yy_axis.max())
                })
                if not lb_x_ints:
                    lb_x_ints = sorted({int(yy_axis.min()), int(yy_axis.max())})
                at_x, txt_x = [], []
                denom_x = max(1, nd - 1)
                for val_i in lb_x_ints:
                    matches = np.where(yy_axis == val_i)[0]
                    if matches.size > 0:
                        at_x.append(float(matches[0]) / float(denom_x))
                        txt_x.append(str(val_i))
                ax.set_xticks(at_x)
                ax.set_xticklabels(txt_x)
                for vx in at_x:
                    ax.axvline(vx, color=grd_hex, linestyle=(0, (1, 3)), linewidth=0.75)

                lb_y = _r_pretty(1.0, float(nei), n=5)
                lb_y_ints = sorted({
                    int(round(v)) for v in lb_y
                    if abs(v - round(v)) < 1e-6 and 1 <= int(round(v)) <= nei
                })
                if not lb_y_ints:
                    lb_y_ints = list(range(1, nei + 1))
                denom_y = max(1, nei - 1)
                at_y = [(float(v) - 1.0) / float(denom_y) for v in lb_y_ints]
                ax.set_yticks(at_y)
                ax.set_yticklabels([str(v) for v in lb_y_ints])
                for hy in at_y:
                    ax.axhline(hy, color=grd_hex, linestyle=(0, (1, 3)), linewidth=0.75)

                for sp_name in ('top', 'right', 'bottom', 'left'):
                    ax.spines[sp_name].set_visible(False)
                ax.set_xlabel("Time")
                ax.set_ylabel("Series")
                ax.set_title(f"{varcli} data availability")
                pdf.savefig(fig)
                plt.close(fig)

            # 3b. Number of data in all stations (clihomog.R L1722-1730)
            fig, ax = _new_square_fig()
            numdat = np.sum(~np.isnan(dat_q), axis=1)
            ax.plot(x_dates, numdat, color=_C4, linewidth=0.95)
            ax.axhline(5.0, color=_C3, linestyle='--', linewidth=0.95)
            ax.axhline(3.0, color=_C2, linestyle='--', linewidth=0.95)
            ax.set_ylim(*_r_pad(0.0, float(max(nei, 5)), 0.04))
            ax.set_xlabel("Time")
            ax.set_ylabel("Number of data")
            ax.set_title(f"Number of {varcli} data in all stations")
            _apply_r_grid(ax, grd_hex)
            pdf.savefig(fig)
            plt.close(fig)

            # 3c. Histogram of all data (clihomog.R L1732-1737)
            valid_all = dat_q[~np.isnan(dat_q)]
            if valid_all.size > 0:
                fig, ax = _new_square_fig()
                zx = _r_hist_breaks(valid_all)
                zy = _r_hist_counts(valid_all, zx)
                mids = 0.5 * (zx[:-1] + zx[1:])
                dx = np.diff(zx)
                max_zy = max(1.0, float(np.max(zy)))
                nz_mask = zy > 0
                ax.bar(
                    zx[:-1][nz_mask],
                    zy[nz_mask],
                    width=dx[nz_mask],
                    align='edge',
                    color=_C5,
                    edgecolor='black',
                    linewidth=0.75,
                )
                ax.set_yscale('log')
                ax.set_ylim(0.9, max_zy * 2.0)
                ax.yaxis.set_major_locator(LogLocator(base=10.0, numticks=10))
                ax.yaxis.set_minor_locator(NullLocator())
                ax.yaxis.set_major_formatter(FuncFormatter(_r_log_formatter))
                _apply_open_r_axes(ax, show_bottom=False)
                # Label midpoints without overlap like R barplot(names.arg=zh$mids)
                step_m = max(1, int(math.ceil(len(mids) / 12.0)))
                ax.set_xticks(mids[::step_m])
                ax.set_xticklabels([_fmt_num_label(v) for v in mids[::step_m]])
                ax.set_xlabel(varcli)
                ax.set_ylabel("Frequency")
                ax.set_title("Histogram of all data")
                pdf.savefig(fig)
                plt.close(fig)

            # 4. Correlogram, Dendrogram, and Station Map (clihomog.R L1755-1840)
            if nei > 2 and corm is not None and est_d_clust is not None:
                # 4a. Correlogram: 100x100 2D raster image with rev(rainbow(16, 0, 2/3))
                fig, ax = _new_square_fig()
                xd_full = est_d_clust.ravel()
                yc_full = corm.ravel()
                valid_c = np.isfinite(xd_full) & np.isfinite(yc_full)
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
                    freq2d = np.zeros((100, 100), dtype=np.float64)
                    np.add.at(freq2d, (iy, ix), 1.0)
                    freq2d[freq2d == 0.0] = np.nan
                    nz_max = int(np.nanmax(freq2d)) if not np.all(np.isnan(freq2d)) else 1
                    rb_cols = _r_rainbow_rev(16)[: min(16, max(1, nz_max))]
                    cmap_rb = ListedColormap(rb_cols)
                    cmap_rb.set_bad('white')
                    ax.imshow(
                        freq2d,
                        origin='lower',
                        aspect='auto',
                        interpolation='nearest',
                        extent=[xmin, xmax, ymin, ymax],
                        cmap=cmap_rb,
                        vmin=1.0,
                        vmax=float(max(1, nz_max)),
                    )
                    ax.set_xlim(xmin, xmax)
                    ax.set_ylim(ymin, ymax)
                ax.axhline(0.0, color=_C2, linewidth=0.95)
                _apply_r_grid(ax, '#4d4d4d')
                corr_title = (
                    f"Correlogram of {nclust} sampled {varcli} series\n(First differences)"
                    if nei > nclust
                    else f"Correlogram of first difference {varcli} series"
                )
                ax.set_xlabel("Distance (km)")
                ax.set_ylabel("Correlation coefficient")
                ax.set_title(corr_title)
                pdf.savefig(fig)
                plt.close(fig)

                # 4b. Dendrogram: pure black tree, open left axis, no grid
                if hc_tree is not None and splc is not None:
                    fig, ax = _new_square_fig()
                    labels_dn = [str(int(k) + 1) for k in splc]
                    leaf_fs = 5.0 if len(labels_dn) > 150 else (7.0 if len(labels_dn) > 60 else 9.5)
                    dendrogram(
                        hc_tree,
                        labels=labels_dn,
                        ax=ax,
                        link_color_func=lambda _k: 'black',
                        above_threshold_color='black',
                        leaf_rotation=90.0,
                        leaf_font_size=leaf_fs,
                    )
                    for coll in ax.collections:
                        coll.set_linewidth(0.75)
                    nc_dn = len(np.unique(ct)) if ct is not None else 1
                    if nc_dn > 1 and cutlev is not None:
                        ax.axhline(cutlev, color=_C2, linestyle='--', linewidth=0.95)
                    _apply_open_r_axes(ax, show_bottom=False)
                    ax.tick_params(axis='y', labelrotation=90)
                    dn_title = (
                        f"Dendrogram of {nclust} sampled stations"
                        if nei > nclust
                        else "Dendrogram of station clusters"
                    )
                    ax.set_xlabel("Stations")
                    ax.set_ylabel("Dissimilarity")
                    ax.set_title(dn_title)
                    pdf.savefig(fig)
                    plt.close(fig)

                # 4c. Station locations map with embedded Natural Earth world borders
                if ct is not None and splc is not None:
                    fig, ax = _new_square_fig(_MAP_MARGINS)
                    xr = est_i['X'].to_numpy(dtype=np.float64)
                    yr = est_i['Y'].to_numpy(dtype=np.float64)
                    zxr_min, zxr_max = float(np.min(xr)), float(np.max(xr))
                    zyr_min, zyr_max = float(np.min(yr)), float(np.max(yr))
                    zxm = max((zxr_max - zxr_min) * 0.10, 0.05)
                    zym = max((zyr_max - zyr_min) * 0.10, 0.05)
                    xlim = (zxr_min - zxm, zxr_max + zxm)
                    ylim = (zyr_min - zym, zyr_max + zym)
                    ax.set_xlim(*xlim)
                    ax.set_ylim(*ylim)
                    mean_lat = 0.5 * (zyr_min + zyr_max)
                    cos_lat = max(0.05, abs(math.cos(math.radians(mean_lat))))
                    ax.set_aspect(1.0 / cos_lat, adjustable='box')

                    draw_world_borders(ax, xlim, ylim, color=map_hex, linewidth=0.75, zorder=1.5)
                    _apply_r_grid(ax, '#666666')

                    nc = len(np.unique(ct))
                    splc_arr = np.asarray(splc, dtype=np.int64)
                    if nei > 99:
                        # Non-sampled stations first as small red '+'
                        in_sample = np.zeros(nei, dtype=bool)
                        in_sample[splc_arr] = True
                        unsampled = np.where(~in_sample)[0]
                        if unsampled.size > 0:
                            ax.scatter(
                                xr[unsampled],
                                yr[unsampled],
                                marker='+',
                                color=_C2,
                                s=14,
                                linewidths=0.65,
                                zorder=2.5,
                            )
                        # Sampled stations plotted with R pch=ct and colores2[ct]
                        for c_val in sorted(np.unique(ct)):
                            c_int = int(c_val)
                            idx_c = splc_arr[ct == c_val]
                            col_c = _C4 if nc == 1 else _COLORES2[(c_int - 1) % len(_COLORES2)]
                            marker_c, is_stroke_only = _R_PCH_MARKERS.get(((c_int - 1) % 9) + 1, ('o', False))
                            if is_stroke_only:
                                ax.scatter(
                                    xr[idx_c],
                                    yr[idx_c],
                                    marker=marker_c,
                                    color=col_c,
                                    s=36,
                                    linewidths=1.0,
                                    zorder=3.5,
                                )
                            else:
                                ax.scatter(
                                    xr[idx_c],
                                    yr[idx_c],
                                    marker=marker_c,
                                    facecolors='none',
                                    edgecolors=col_c,
                                    s=36,
                                    linewidths=1.0,
                                    zorder=3.5,
                                )
                    else:
                        for idx_s in range(len(splc_arr)):
                            st_i = int(splc_arr[idx_s])
                            col_s = _C4 if nc == 1 else _COLORES2[(int(ct[idx_s]) - 1) % len(_COLORES2)]
                            ax.text(
                                xr[st_i],
                                yr[st_i],
                                str(st_i + 1),
                                color=col_s,
                                fontsize=10.5,
                                fontweight='normal',
                                ha='center',
                                va='center',
                                zorder=3.5,
                            )

                    map_title = (
                        f"{varcli} station locations"
                        if nc == 1
                        else f"{varcli} station locations ({nc} clusters)"
                    )
                    ax.set_title(map_title)
                    pdf.savefig(fig)
                    plt.close(fig)

            # onlyQC stops after initial graphics (clihomog.R L1844-1873)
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

            # Fallback stage schedule if caller did not supply stages_executed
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

            has_stage_tags = any('stage' in sp for sp in splits_all)
            splits_emitted = False

            for stg in stages_to_render:
                ks = int(stg['ks'])
                inh_k = float(stg.get('inh', 0.0))
                wd_k = float(stg.get('wd', wd_seq[min(ks - 1, len(wd_seq) - 1)]))
                nref_k = int(stg.get('nref', nref_seq[min(ks - 1, len(nref_seq) - 1)]))

                # Stage divider page (clihomog.R L2011-2017)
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
                    _save_text_page(
                        pdf,
                        top_text=f"Stage {ks}",
                        bottom_text=sub_txt,
                        top_size=31.0,
                        bottom_size=sub_sz,
                        top_y=0.4,
                        bottom_y=-0.3,
                    )

                if ks in (1, 2):
                    # Emit split anomaly pages for stage ks (clihomog.R L2391-2415)
                    if has_stage_tags:
                        stage_splits = [sp for sp in splits_all if int(sp.get('stage', 1)) == ks]
                    elif not splits_emitted:
                        stage_splits = splits_all
                        splits_emitted = True
                    else:
                        stage_splits = []

                    for sp in stage_splits:
                        kp_dt = x_dates[int(sp['kp']) - 1]
                        _plot_r_anomaly_series(
                            pdf=pdf,
                            x_dates=x_dates,
                            sanom_col=sp['sanom'],
                            nrefs_col=sp.get('nrefs'),
                            mindist_col=sp.get('mindist'),
                            title=sp['title'],
                            lw=lw_anom,
                            grdcol=grd_hex,
                            cex=cex,
                            markers=[(kp_dt, _C2, '--', 5.02, str(int(sp['score'])), _C1)],
                        )

                    # Histogram of max test at end of Stage ks (clihomog.R L2477-2480)
                    tvx_k = stage_hists.get(ks)
                    if tvx_k is not None:
                        z_pos = tvx_k[np.isfinite(tvx_k) & (tvx_k > 0.0)]
                        if z_pos.size > 0:
                            _plot_r_hist(
                                pdf=pdf,
                                vals=z_pos,
                                color=_C3 if ks == 1 else _C5,
                                xlabel=inhtest,
                                ylabel="Frequency",
                                title=f"Histogram of maximum {inhtest} (Stage {ks})",
                                nbins=20,
                            )

                    # Two separate split summary pages at Stage 2 / inh<1 (clihomog.R L2481-2490)
                    if stg.get('draw_splits_summary', False):
                        nsp_arr = np.asarray(nsp, dtype=np.float64)
                        max_sp = max(9, int(np.max(nsp_arr)) + 1) if nsp_arr.size > 0 else 9
                        brks_sp = np.arange(0, max_sp + 1, dtype=np.float64) - 0.5
                        _plot_r_hist(
                            pdf=pdf,
                            vals=nsp_arr,
                            color=_C7,
                            xlabel="Number of splits",
                            ylabel="Number of stations",
                            title="Number of splits per station",
                            breaks=brks_sp,
                        )

                        fig, ax = _new_square_fig()
                        yrs_axis = np.arange(anyi, anyf + 1, dtype=np.int32)
                        nsy_arr = np.asarray(nsy, dtype=np.float64)
                        w_bar = min(5, int(math.ceil(400.0 / max(1, na))))
                        ax.vlines(
                            yrs_axis,
                            0.0,
                            nsy_arr,
                            color=_C2,
                            linewidth=float(w_bar) * 0.85,
                            capstyle='round',
                            zorder=3,
                        )
                        ymax_yr = float(max(10, int(np.max(nsy_arr)))) if nsy_arr.size > 0 else 10.0
                        if anyf <= anyi:
                            ax.set_xlim(float(anyi) - 0.5, float(anyf) + 0.5)
                        else:
                            ax.set_xlim(*_r_pad(float(anyi), float(anyf), 0.04))
                        ax.set_ylim(*_r_pad(0.0, ymax_yr, 0.04))
                        ax.set_xlabel("Years")
                        ax.set_ylabel("Number of splits")
                        ax.set_title("Number of splits per year")
                        _apply_r_grid(ax, grd_hex)
                        pdf.savefig(fig)
                        plt.close(fig)

                elif ks == 3:
                    # Stage 3 Final Standardized Anomalies per derived series (clihomog.R L2510-2554)
                    has_nr = nrefs is not None and nrefs.ndim == 2 and nrefs.shape == (nd, ne)
                    has_md = mindist is not None and mindist.ndim == 2 and mindist.shape == (nd, ne)
                    for io in range(nei):
                        wi = [idx for idx, val in enumerate(iest) if val == io + 1]
                        for i_s in wi:
                            markers_s = []
                            tv_w = float(tVx_final[i_s]) if i_s < len(tVx_final) else np.nan
                            if np.isfinite(tv_w) and math.floor(tv_w) >= 1 and int(kpx_w_final[i_s]) > 0:
                                kp_w = x_dates[int(kpx_w_final[i_s]) - 1]
                                markers_s.append((kp_w, _C3, '--', 5.02, str(int(math.floor(tv_w))), _C3))
                            tv_g = float(snht_final[i_s]) if i_s < len(snht_final) else np.nan
                            if np.isfinite(tv_g) and math.floor(tv_g) >= 1 and int(kpx_g_final[i_s]) > 0:
                                kp_g = x_dates[int(kpx_g_final[i_s]) - 1]
                                markers_s.append((kp_g, _C1, '-.', -5.2, str(int(math.floor(tv_g))), _C1))

                            _plot_r_anomaly_series(
                                pdf=pdf,
                                x_dates=x_dates,
                                sanom_col=sanom[:, i_s],
                                nrefs_col=nrefs[:, i_s] if has_nr else None,
                                mindist_col=mindist[:, i_s] if has_md else None,
                                title=f"{varcli}   {i_s + 1} ({est_c.iloc[i_s]['Code']})\n{est_c.iloc[i_s]['Name']}",
                                lw=lw_anom,
                                grdcol=grd_hex,
                                cex=cex,
                                markers=markers_s,
                            )

            # 6. Final Graphics Divider & Adjusted Series / Corrections (clihomog.R L2558-2624)
            _save_text_page(
                pdf,
                top_text="Final graphics",
                bottom_text="Adjusted series and\napplied corrections",
                top_size=31.0,
                bottom_size=22.5,
                top_y=0.4,
                bottom_y=-0.3,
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

            # R uses colores[2:16] -> _COLORES2[1:16]
            line_palette = _COLORES2[1:16]
            for i in range(nei):
                wi = [idx for idx, val in enumerate(iest) if val == i + 1]
                fig, (ax1, ax2) = plt.subplots(
                    2, 1, figsize=_FIGSIZE, sharex=True, gridspec_kw={'height_ratios': [1.0, 1.0]}
                )
                fig.subplots_adjust(**_FINAL_MARGINS)

                yo = dat_q[:, i]
                yo_f = _centered_moving_filter(yo, w_flt) * scale_flt
                y_sub = dah[:, wi]
                yf_mat = _centered_moving_filter(y_sub, w_flt) * scale_flt

                # Homogenized lines first, original black observations ON TOP (clihomog.R L2589-2590)
                for j_pos in range(len(wi)):
                    col_j = line_palette[j_pos % len(line_palette)]
                    ax1.plot(x_dates, yf_mat[:, j_pos], color=col_j, linewidth=0.95)
                ax1.plot(x_dates, yo_f, color=_C1, linewidth=0.95, zorder=4)

                yf_fin = yf_mat[np.isfinite(yf_mat)]
                if yf_fin.size > 0:
                    y1_lo = float(math.floor(float(np.min(yf_fin))))
                    y1_hi = float(math.ceil(float(np.max(yf_fin))))
                    ax1.set_ylim(*_r_pad(y1_lo, y1_hi, 0.04))
                ax1.tick_params(axis='x', which='both', bottom=False, labelbottom=False)
                ax1.set_ylabel(ylabd)
                ax1.set_title(f"{varcli}   {i + 1} ({est_c.iloc[i]['Code']})\n{est_c.iloc[i]['Name']}")
                _apply_r_grid(ax1, grd_hex)

                # Corrections bottom panel (clihomog.R L2601-2620)
                if std == 2:
                    yo_nz = np.where(yo == 0.0, np.nan, yo)[:, None]
                    y_nz = np.where(y_sub == 0.0, np.nan, y_sub)
                    with np.errstate(divide='ignore', invalid='ignore'):
                        yd_mat = y_nz / yo_nz
                    ylab_c = "Correction factors"
                else:
                    yd_mat = y_sub - yo[:, None]
                    ylab_c = f"Correction terms{unit_suffix}"

                for j_pos in range(len(wi)):
                    col_j = line_palette[j_pos % len(line_palette)]
                    ax2.plot(x_dates, yd_mat[:, j_pos], color=col_j, linewidth=0.95)

                yd_fin = yd_mat[np.isfinite(yd_mat)]
                if yd_fin.size > 0:
                    y2_lo = float(math.floor(float(np.min(yd_fin))))
                    y2_hi = float(math.ceil(float(np.max(yd_fin))))
                else:
                    y2_lo, y2_hi = (0.0, 2.0) if std == 2 else (-1.0, 1.0)
                if std == 2 and y2_hi <= 2.0:
                    y2_lo, y2_hi = 0.0, 2.0
                if std != 2 and y2_lo >= -1.0 and y2_hi <= 1.0:
                    y2_lo, y2_hi = -1.0, 1.0
                ax2.set_ylim(*_r_pad(y2_lo, y2_hi, 0.04))
                ax2.set_xlabel("Time")
                ax2.set_ylabel(ylab_c)
                _apply_r_grid(ax2, grd_hex)

                pdf.savefig(fig)
                plt.close(fig)

            # 7. Final Histograms & Quality/Singularity (clihomog.R L2663-2757)
            inht_0 = float(inht[0]) if len(inht) > 0 else 0.0
            inht_1 = float(inht[1]) if len(inht) > 1 else inht_0

            if inht_0 > 0.0 or expl:
                z_w = tVx_final[np.isfinite(tVx_final) & (tVx_final > 0.0)]
                if z_w.size > 0:
                    _plot_r_hist(
                        pdf=pdf,
                        vals=z_w,
                        color=_C3,
                        xlabel=inhtest,
                        ylabel="Frequency",
                        title=f"Histogram of maximum windowed {inhtest}",
                        nbins=20,
                    )

            if inht_1 > 0.0 or expl:
                z_g = snht_final[np.isfinite(snht_final)]
                if z_g.size > 0:
                    _plot_r_hist(
                        pdf=pdf,
                        vals=z_g,
                        color=_C5,
                        xlabel=inhtest,
                        ylabel="Frequency",
                        title=f"Histogram of maximum global {inhtest}",
                        nbins=20,
                    )

            # Standardized anomalies histogram: green + orange2 (restored) + red (deleted)
            combined_parts = [sanom.ravel()]
            if outan is not None:
                combined_parts.append(outan.ravel())
            combined = np.concatenate(combined_parts)
            combined = combined[np.isfinite(combined)]
            if combined.size > 0:
                fig, ax = _new_square_fig()
                zx = _r_hist_breaks(combined)
                zy = _r_hist_counts(combined, zx)
                dx = np.diff(zx)
                max_zy = max(1.0, float(np.max(zy)))
                nz = zy > 0
                ax.bar(
                    zx[:-1][nz],
                    zy[nz],
                    width=dx[nz],
                    align='edge',
                    color=_SANOM_GREEN,
                    edgecolor='black',
                    linewidth=0.75,
                )

                # Extract deleted (Deleted==1) and restored (delout not in Delout) matching R L2738-2751
                del_anom = np.empty(0, dtype=np.float64)
                if out_df is not None and len(out_df) > 0 and 'Deleted' in out_df.columns:
                    col_an = 'Anomaly (std.devs.)' if 'Anomaly (std.devs.)' in out_df.columns else 'Anomaly'
                    if col_an in out_df.columns:
                        del_anom = (
                            out_df.loc[out_df['Deleted'] == 1, col_an]
                            .dropna()
                            .to_numpy(dtype=np.float64)
                        )
                del_set = set(float(v) for v in del_anom)
                restored_anom = np.asarray(
                    [float(v) for v in (delout or []) if np.isfinite(v) and float(v) not in del_set],
                    dtype=np.float64,
                )

                if restored_anom.size > 0:
                    zy_o = _r_hist_counts(restored_anom, zx)
                    nz_o = zy_o > 0
                    if np.any(nz_o):
                        ax.bar(
                            zx[:-1][nz_o],
                            zy_o[nz_o],
                            width=dx[nz_o],
                            align='edge',
                            color=_C7,
                            edgecolor='black',
                            linewidth=0.75,
                        )

                if del_anom.size > 0:
                    zy_r = _r_hist_counts(del_anom, zx)
                    nz_r = zy_r > 0
                    if np.any(nz_r):
                        ax.bar(
                            zx[:-1][nz_r],
                            zy_r[nz_r],
                            width=dx[nz_r],
                            align='edge',
                            color=_C2,
                            edgecolor='black',
                            linewidth=0.75,
                        )

                ax.set_yscale('log')
                ax.set_ylim(0.9, max_zy * 2.0)
                ax.yaxis.set_major_locator(LogLocator(base=10.0, numticks=10))
                ax.yaxis.set_minor_locator(NullLocator())
                ax.yaxis.set_major_formatter(FuncFormatter(_r_log_formatter))
                _apply_open_r_axes(ax, show_bottom=True)
                ax.set_xticks(zx)
                step_x = max(1, int(math.ceil(len(zx) / 13.0)))
                ax.set_xticklabels([_fmt_num_label(v) if (i % step_x == 0 or i == len(zx) - 1) else '' for i, v in enumerate(zx)])
                ax.set_xlim(*_r_pad(float(zx[0]), float(zx[-1]), 0.03))
                ax.set_xlabel("Anomalies (standard deviations)")
                ax.set_ylabel("Frequency")
                ax.set_title("Histogram of standardized anomalies")
                pdf.savefig(fig)
                plt.close(fig)

            # Station's quality/singularity (clihomog.R L2753-2756)
            fig, ax = _new_square_fig()
            rmse_fin = rmse[np.isfinite(rmse)]
            snht_fin = snht_final[np.isfinite(snht_final)]
            xmax_q = max(1.0, float(np.max(rmse_fin))) if rmse_fin.size > 0 else 1.0
            ymax_q = max(50.0, float(np.max(snht_fin))) if snht_fin.size > 0 else 50.0
            ax.set_xlim(*_r_pad(0.0, xmax_q, 0.04))
            ax.set_ylim(*_r_pad(0.0, ymax_q, 0.04))
            _apply_r_grid(ax, grd_hex)
            for idx_s in range(ne):
                if np.isfinite(rmse[idx_s]) and np.isfinite(snht_final[idx_s]):
                    ax.text(
                        float(rmse[idx_s]),
                        float(snht_final[idx_s]),
                        str(idx_s + 1),
                        color=_C4,
                        fontsize=10.5,
                        ha='center',
                        va='center',
                    )
            ax.set_xlabel(f"RMSE{unit_suffix}")
            ax.set_ylabel(inhtest)
            ax.set_title("Station's quality/singularity")
            pdf.savefig(fig)
            plt.close(fig)

        if verb:
            print(f" PDF saved: {pdf_file}")
        return pdf_file

    except Exception as exc:
        if verb:
            print(f" Error generating PDF: {exc}")
        return None
    finally:
        for fnum in set(plt.get_fignums()) - fignums_before:
            plt.close(fnum)
