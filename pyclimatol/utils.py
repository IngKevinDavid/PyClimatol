"""
pyclimatol/utils.py - Auxiliary functions replicating R climatol 4.5-0 utilities.
"""

from __future__ import annotations

import math
from typing import Any, Sequence, Tuple, Union

import numpy as np
import pandas as pd

from ._kernels import r_rle_lengths_kernel, r_round_1d_kernel, r_round_scalar_kernel


def unsufix(s: Union[str, Sequence[str]]) -> Union[str, list[str]]:
    """
    Remove numeric suffix from station code(s).

    R reference:
        unsufix <- function(str) sapply(strsplit(str,'-'), function(x) x[1])
    """
    if isinstance(s, str):
        return s.split('-')[0]
    return [str(item).split('-')[0] for item in s]


def r3(x: Union[float, np.ndarray]) -> Union[float, np.ndarray]:
    """
    Cubic root preserving sign (and NaNs).

    R reference:
        r3 <- function(x) sign(x)*abs(x)^(1/3)
    """
    return np.sign(x) * np.power(np.abs(x), 1.0 / 3.0)


def r_round(x: Union[float, np.ndarray], ndec: int = 0) -> Union[float, np.ndarray]:
    """
    Round values matching R 4.0+ fround ("3d.C") round-half-to-even without -0.0 artifacts.
    """
    ndec_i = int(ndec)
    if isinstance(x, np.ndarray):
        if x.size == 0:
            return np.array(x, dtype=np.float64, copy=True)
        if x.dtype == np.float64 and (x.flags['C_CONTIGUOUS'] or x.flags['F_CONTIGUOUS']):
            order = 'C' if x.flags['C_CONTIGUOUS'] else 'F'
            out = np.empty(x.shape, dtype=np.float64, order=order)
            r_round_1d_kernel(x.ravel(order='K'), out.ravel(order='K'), ndec_i)
            return out
        src = np.ascontiguousarray(x, dtype=np.float64)
        out = np.empty_like(src)
        r_round_1d_kernel(src.ravel(), out.ravel(), ndec_i)
        return out
    if x is None or (isinstance(x, float) and math.isnan(x)):
        return np.nan
    xf = float(x)
    if math.isnan(xf):
        return np.nan
    return float(r_round_scalar_kernel(xf, ndec_i))


def r_fivenum(x: np.ndarray) -> np.ndarray:
    """
    Exact replica of R's stats::fivenum(x, na.rm = TRUE).

    Returns [min, lower_hinge, median, upper_hinge, max].
    """
    arr = np.asarray(x, dtype=np.float64)
    valid = arr[~np.isnan(arr)]
    n = valid.size
    if n == 0:
        return np.full(5, np.nan, dtype=np.float64)
    valid = np.sort(valid)
    n4 = ((n + 3) // 2) / 2.0
    d = (1.0, n4, (n + 1.0) / 2.0, n + 1.0 - n4, float(n))
    out = np.empty(5, dtype=np.float64)
    for idx, di in enumerate(d):
        lo = int(math.floor(di)) - 1
        hi = int(math.ceil(di)) - 1
        out[idx] = 0.5 * (valid[lo] + valid[hi])
    return out


def r_boxplot_outliers(col: np.ndarray, range_factor: float = 1.5) -> np.ndarray:
    """
    Exact replica of R's grDevices::boxplot.stats(x, coef=range_factor)$out.

    Uses Tukey hinges (r_fivenum) and preserves original order of occurrences.
    """
    arr = np.asarray(col, dtype=np.float64)
    valid = arr[~np.isnan(arr)]
    if valid.size == 0:
        return np.empty(0, dtype=np.float64)
    fn = r_fivenum(valid)
    iqr = fn[3] - fn[1]
    if range_factor < 0:
        raise ValueError("range_factor must be >= 0")
    if iqr == 0.0 and range_factor == 0.0:
        return np.empty(0, dtype=np.float64)
    lo = fn[1] - range_factor * iqr
    hi = fn[3] + range_factor * iqr
    mask = (valid < lo) | (valid > hi)
    return valid[mask]


def r_rle(col: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """
    Exact replica of R's base::rle(x) on numeric vectors.

    CRITICAL: In R, `NA != NA`, so each NaN forms its own run of length 1.
    """
    arr = np.ascontiguousarray(col, dtype=np.float64)
    return r_rle_lengths_kernel(arr)


def format_date(date: Any, tinc: Union[str, None] = None, tz: str = 'utc') -> str:
    """
    Format a date or timestamp matching R's `format(x)` for Date / POSIXct.
    """
    if isinstance(date, pd.Timestamp):
        if tinc is not None or (date.hour != 0 or date.minute != 0 or date.second != 0):
            return date.strftime('%Y-%m-%d %H:%M:%S')
        return date.strftime('%Y-%m-%d')
    if hasattr(date, 'strftime'):
        if tinc is not None:
            return date.strftime('%Y-%m-%d %H:%M:%S')
        return date.strftime('%Y-%m-%d')
    s = str(date)
    return s[:19] if tinc is not None and len(s) >= 19 else s[:10]
