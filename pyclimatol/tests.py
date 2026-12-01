"""
pyclimatol/tests.py - Homogeneity tests (snht, cuct, wtest) matching R climatol 4.5-0.
"""

from __future__ import annotations

from typing import Tuple

import numpy as np

from ._kernels import cuct_1d_kernel, snht_1d_kernel, wtest_1d_kernel


def snht(y: np.ndarray, mints: int = 3) -> Tuple[float, int]:
    """
    Standard Normal Homogeneity Test (SNHT), matching R climatol::snht().

    Returns (T_max, position_1_based).
    """
    arr = np.ascontiguousarray(y, dtype=np.float64)
    val, pos = snht_1d_kernel(arr, int(mints))
    return float(val), int(pos)


def cuct(y: np.ndarray, mints: int = 3) -> Tuple[float, int]:
    """
    Cucconi test for shifts in location and scale, matching R climatol::cuct().

    Returns (T_max, position_1_based).
    """
    arr = np.ascontiguousarray(y, dtype=np.float64)
    val, pos = cuct_1d_kernel(arr, int(mints))
    return float(val), int(pos)


def wtest(x: np.ndarray, nt: int = 48, sts: int = 3, test: str = 'snht') -> Tuple[float, int]:
    """
    Homogeneity test on overlapping 2*nt-term windows, matching R climatol::wtest().

    Returns (T_max, position_1_based).
    """
    arr = np.ascontiguousarray(x, dtype=np.float64)
    use_cuct = test.lower() == 'cuct'
    val, pos = wtest_1d_kernel(arr, int(nt), int(sts), use_cuct)
    return float(val), int(pos)
