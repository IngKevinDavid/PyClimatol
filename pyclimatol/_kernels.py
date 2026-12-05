"""
pyclimatol/_kernels.py - Numba GIL-free compiled kernels and ThreadPoolExecutor dispatchers.

All numerical loops match R climatol 4.5-0 order of operations so results are
bit-for-bit deterministic regardless of n_threads (1 vs 4+).
"""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import math
from typing import Callable, Optional, Tuple

import numpy as np

try:
    from numba import njit
    HAS_NUMBA = True
except ImportError:  # pragma: no cover - fallback when numba is absent
    HAS_NUMBA = False

    def njit(*args, **kwargs):
        def decorator(fn):
            return fn
        return decorator


def dispatch_parallel(
    n_items: int,
    n_threads: int,
    executor: Optional[ThreadPoolExecutor],
    fn: Callable,
    *args,
) -> None:
    """
    Execute `fn(start, end, *args)` over [0, n_items) sequentially or in parallel chunks.
    """
    if n_items <= 0:
        return
    workers = min(max(1, int(n_threads)), n_items)
    if workers <= 1 or executor is None:
        fn(0, n_items, *args)
        return

    base, rem = divmod(n_items, workers)
    futures = []
    start = 0
    for w in range(workers):
        end = start + base + (1 if w < rem else 0)
        if end > start:
            futures.append(executor.submit(fn, start, end, *args))
        start = end
    for fut in futures:
        fut.result()


@njit(nogil=True, cache=True)
def compute_distances_chunk(
    i_start: int,
    i_end: int,
    X: np.ndarray,
    Y: np.ndarray,
    Z: np.ndarray,
    wz: float,
    est_d: np.ndarray,
) -> None:
    """
    Compute inter-station 3D distances in km for rows [i_start, i_end).
    Matches clihomog.R lines 1891-1898 exactly.
    """
    ne = X.shape[0]
    rad_factor = math.pi / 360.0
    for i in range(i_start, i_end):
        xi = X[i]
        yi = Y[i]
        zi = Z[i]
        for j in range(ne):
            if i == j:
                est_d[i, j] = 0.0
            else:
                dx = (xi - X[j]) * 111.0 * math.cos((yi + Y[j]) * rad_factor)
                dy = (yi - Y[j]) * 111.0
                dz = (zi - Z[j]) * wz
                est_d[i, j] = math.sqrt(dx * dx + dy * dy + dz * dz)


@njit(nogil=True, cache=True)
def compute_weights_kernel(est_d: np.ndarray, wd: float, est_w: np.ndarray) -> None:
    """
    Compute inverse-distance weight matrix: wd^2 / (wd^2 + d^2).
    Matches clihomog.R lines 1995-2006.
    """
    nei = est_d.shape[0]
    if wd <= 0.0:
        for i in range(nei):
            for j in range(nei):
                est_w[i, j] = 1.0
        return

    wd2 = wd * wd
    for i in range(nei):
        est_w[i, i] = 1.0
        for j in range(i + 1, nei):
            d = est_d[i, j]
            w = wd2 / (wd2 + d * d)
            est_w[i, j] = w
            est_w[j, i] = w


@njit(nogil=True, cache=True)
def compute_proximity_chunk_kernel(
    i_start: int,
    i_end: int,
    est_d: np.ndarray,
    est_p0: np.ndarray,
) -> None:
    """
    Compute 0-based proximity index matrix rows [i_start, i_end) matching R's order()
    using mergesort directly into int32 est_p0.
    """
    nei = est_d.shape[1]
    for i in range(i_start, i_end):
        order = np.argsort(est_d[i], kind="mergesort")
        for j in range(nei):
            est_p0[i, j] = np.int32(order[j])


@njit(nogil=True, cache=True)
def fill_non_zr_chunk_kernel(
    i_start: int,
    i_end: int,
    est_d: np.ndarray,
    ref_arr: np.ndarray,
    row_offsets: np.ndarray,
    buf: np.ndarray,
) -> None:
    """
    Collect est_d[i, j] where ref_arr[i] == ref_arr[j] into flat buffer without allocating a boolean mask.
    """
    nei = est_d.shape[1]
    for i in range(i_start, i_end):
        ri = ref_arr[i]
        pos = row_offsets[i]
        for j in range(nei):
            if ref_arr[j] == ri:
                buf[pos] = est_d[i, j]
                pos += 1


@njit(nogil=True, cache=True)
def apply_raway_chunk_kernel(
    i_start: int,
    i_end: int,
    est_d: np.ndarray,
    ref_arr: np.ndarray,
    mdist: float,
    raway: float,
) -> None:
    """
    Apply distance inflation (d + mdist) * raway in-place where ref_arr[i] != ref_arr[j].
    """
    nei = est_d.shape[1]
    for i in range(i_start, i_end):
        ri = ref_arr[i]
        for j in range(nei):
            if ref_arr[j] != ri:
                est_d[i, j] = (est_d[i, j] + mdist) * raway


@njit(nogil=True, cache=True)
def build_active_frag_chunk(
    j_start: int,
    j_end: int,
    dat_na: np.ndarray,
    iest0: np.ndarray,
    nei: int,
    active_frag: np.ndarray,
) -> None:
    """
    For each time step j in [j_start, j_end) and original station kr in 0..nei-1,
    store the unique fragment index f (iest0[f] == kr) with valid data, else -1.
    Matches R's `krf <- which(iest==kr); k <- which(!dat.na[j,krf]); if(length(k)!=1) next`.
    """
    ne = dat_na.shape[1]
    for j in range(j_start, j_end):
        for kr in range(nei):
            active_frag[j, kr] = -1
        for f in range(ne):
            if not dat_na[j, f]:
                kr = iest0[f]
                cur = active_frag[j, kr]
                if cur == -1:
                    active_frag[j, kr] = f
                else:
                    # Multiple fragments active simultaneously -> invalid (-2 sentinel)
                    active_frag[j, kr] = -2


@njit(nogil=True, cache=True)
def estimate_chunk_kernel(
    i_start: int,
    i_end: int,
    dat_z: np.ndarray,
    active_frag: np.ndarray,
    est_p0: np.ndarray,
    est_d: np.ndarray,
    est_w: np.ndarray,
    iest0: np.ndarray,
    refhom: np.ndarray,
    std: int,
    nrefk: int,
    aref: bool,
    skip_refhom: bool,
    dat_e: np.ndarray,
    nrefs: np.ndarray,
    mindist: np.ndarray,
    oneref: np.ndarray,
    used: np.ndarray,
    last_nr: np.ndarray,
) -> None:
    """
    Estimate normalized series values from nearest available neighbor references.
    Writes disjoint columns i in [i_start, i_end) so threads never collide.
    Matches clihomog.R lines 2076-2113 and 2288-2325 bit-for-bit.
    """
    nd = dat_z.shape[0]
    nei = est_p0.shape[1]
    n_refhom = refhom.shape[0]

    for i in range(i_start, i_end):
        if skip_refhom and i < n_refhom and refhom[i]:
            last_nr[i] = -1
            continue

        ik = iest0[i]
        nr_final = 0
        for j in range(nd):
            se = 0.0
            sw = 0.0
            nr = 0
            trusted = False

            for ir in range(nei):
                kr = est_p0[ik, ir]
                k = active_frag[j, kr]
                if k < 0 or k == i:
                    continue
                nr += 1
                used[i, k] = True
                if nr == 1:
                    d_val = est_d[ik, kr]
                    mindist[j, i] = d_val if d_val > 1.0 else 1.0
                w = est_w[ik, kr]
                se += w * dat_z[j, k]
                sw += w
                if ir < n_refhom and refhom[ir]:
                    trusted = True
                if nr >= nrefk or (aref and ir == 0):
                    break

            if nr == 0:
                dat_e[j, i] = dat_z[j, i]
                nrefs[j, i] = np.nan
            else:
                nrefs[j, i] = float(nr)
                if nr == 1 and not trusted:
                    oneref[j, i] = True
                if std == 2 and se < 0.0:
                    se = 0.0
                dat_e[j, i] = se / sw
            nr_final = nr

        last_nr[i] = nr_final


@njit(nogil=True, cache=True)
def estimate_cols_chunk_kernel(
    idx_start: int,
    idx_end: int,
    col_indices: np.ndarray,
    dat_z: np.ndarray,
    dat_m: np.ndarray,
    dat_s: np.ndarray,
    has_dat_s: bool,
    active_frag: np.ndarray,
    est_p0: np.ndarray,
    est_d: np.ndarray,
    est_w: np.ndarray,
    iest0: np.ndarray,
    refhom: np.ndarray,
    std: int,
    nrefk: int,
    aref: bool,
    dat_e: np.ndarray,
    dat_c: np.ndarray,
    nrefs: np.ndarray,
    mindist: np.ndarray,
    oneref: np.ndarray,
    used: np.ndarray,
    last_nr: np.ndarray,
) -> None:
    """
    Estimate normalized and unnormalized series values for active columns `col_indices[idx_start:idx_end]`.
    Distributes active (non-trusted during stages, or all during readjustment) columns evenly across threads.
    """
    nd = dat_z.shape[0]
    nei = est_p0.shape[1]
    n_refhom = refhom.shape[0]

    for idx in range(idx_start, idx_end):
        i = col_indices[idx]
        ik = iest0[i]
        dm = dat_m[i]
        ds = dat_s[i] if has_dat_s else 1.0
        nr_final = 0

        for j in range(nd):
            se = 0.0
            sw = 0.0
            nr = 0
            trusted = False

            for ir in range(nei):
                kr = est_p0[ik, ir]
                k = active_frag[j, kr]
                if k < 0 or k == i:
                    continue
                nr += 1
                used[i, k] = True
                if nr == 1:
                    d_val = est_d[ik, kr]
                    mindist[j, i] = d_val if d_val > 1.0 else 1.0
                w = est_w[ik, kr]
                se += w * dat_z[j, k]
                sw += w
                if ir < n_refhom and refhom[ir]:
                    trusted = True
                if nr >= nrefk or (aref and ir == 0):
                    break

            if nr == 0:
                val_e = dat_z[j, i]
                nrefs[j, i] = np.nan
            else:
                nrefs[j, i] = float(nr)
                if nr == 1 and not trusted:
                    oneref[j, i] = True
                if std == 2 and se < 0.0:
                    se = 0.0
                val_e = se / sw

            dat_e[j, i] = val_e
            if std == 1:
                dat_c[j, i] = val_e + dm
            elif std == 2:
                dat_c[j, i] = val_e * dm
            elif std == 3:
                dat_c[j, i] = val_e * ds + dm
            else:
                dat_c[j, i] = val_e
            nr_final = nr

        last_nr[i] = nr_final


@njit(nogil=True, cache=True)
def estimate_cols_fast_kernel(
    idx_start: int,
    idx_end: int,
    col_indices: np.ndarray,
    dat_z: np.ndarray,
    dat_m: np.ndarray,
    dat_s: np.ndarray,
    has_dat_s: bool,
    active_frag: np.ndarray,
    est_p0: np.ndarray,
    est_d: np.ndarray,
    est_w: np.ndarray,
    wd2: float,
    use_wd_inline: bool,
    iest0: np.ndarray,
    refhom: np.ndarray,
    std: int,
    nrefk: int,
    aref: bool,
    track_mindist: bool,
    dat_e: np.ndarray,
    dat_c: np.ndarray,
    nrefs: np.ndarray,
    mindist: np.ndarray,
    oneref: np.ndarray,
    used: np.ndarray,
    last_nr: np.ndarray,
) -> None:
    """
    Memory-optimized neighbor estimation kernel:
    - Computes inverse-distance weights on the fly (eliminating nei x nei est_w matrix).
    - Reads int32 est_p0 and writes int16 nrefs (0 = no reference).
    - Optionally skips mindist writes when graphics=False.
    """
    nd = dat_z.shape[0]
    nei = est_p0.shape[1]
    n_refhom = refhom.shape[0]

    for idx in range(idx_start, idx_end):
        i = col_indices[idx]
        ik = iest0[i]
        dm = dat_m[i]
        ds = dat_s[i] if has_dat_s else 1.0
        nr_final = 0

        for j in range(nd):
            se = 0.0
            sw = 0.0
            nr = 0
            trusted = False

            for ir in range(nei):
                kr = int(est_p0[ik, ir])
                k = active_frag[j, kr]
                if k < 0 or k == i:
                    continue
                nr += 1
                used[i, k] = True
                if use_wd_inline:
                    if wd2 <= 0.0:
                        if track_mindist and nr == 1:
                            d_val = est_d[ik, kr]
                            mindist[j, i] = d_val if d_val > 1.0 else 1.0
                        w = 1.0
                    else:
                        d_val = est_d[ik, kr]
                        if track_mindist and nr == 1:
                            mindist[j, i] = d_val if d_val > 1.0 else 1.0
                        w = wd2 / (wd2 + d_val * d_val)
                else:
                    if track_mindist and nr == 1:
                        d_val = est_d[ik, kr]
                        mindist[j, i] = d_val if d_val > 1.0 else 1.0
                    w = est_w[ik, kr]
                se += w * dat_z[j, k]
                sw += w
                if ir < n_refhom and refhom[ir]:
                    trusted = True
                if nr >= nrefk or (aref and ir == 0):
                    break

            if nr == 0:
                val_e = dat_z[j, i]
                nrefs[j, i] = 0
            else:
                nrefs[j, i] = np.int16(nr)
                if nr == 1 and not trusted:
                    oneref[j, i] = True
                if std == 2 and se < 0.0:
                    se = 0.0
                val_e = se / sw

            dat_e[j, i] = val_e
            if std == 1:
                dat_c[j, i] = val_e + dm
            elif std == 2:
                dat_c[j, i] = val_e * dm
            elif std == 3:
                dat_c[j, i] = val_e * ds + dm
            else:
                dat_c[j, i] = val_e
            nr_final = nr

        last_nr[i] = nr_final


@njit(nogil=True, cache=True)
def fill_and_maxdiff_chunk_kernel(
    i_start: int,
    i_end: int,
    dat_d: np.ndarray,
    dat_c: np.ndarray,
    dat_na: np.ndarray,
    track_diff: bool,
    col_maxdiff: np.ndarray,
) -> None:
    """
    Fill missing positions dat_na in dat_d with dat_c and optionally track max(|dat_c - dat_d|)
    in-place without allocating dat_d0 or ddif matrices.
    """
    nd = dat_d.shape[0]
    for i in range(i_start, i_end):
        md = -1.0
        for j in range(nd):
            if dat_na[j, i]:
                vc = dat_c[j, i]
                if track_diff:
                    vd = dat_d[j, i]
                    if not (math.isnan(vc) or math.isnan(vd)):
                        d = vc - vd
                        if d < 0.0:
                            d = -d
                        if d > md:
                            md = d
                dat_d[j, i] = vc
        col_maxdiff[i] = md


@njit(nogil=True, cache=True)
def compute_rmse_chunk_kernel(
    i_start: int,
    i_end: int,
    dat_c: np.ndarray,
    dat_q: np.ndarray,
    dat_na: np.ndarray,
    iest0: np.ndarray,
    rmse_raw: np.ndarray,
) -> None:
    """
    Compute RMSE between dat_c and original dat_q[, iest0] across observed cells without allocating zo.
    """
    nd = dat_c.shape[0]
    for i in range(i_start, i_end):
        io = iest0[i]
        ss = 0.0
        cnt = 0
        for j in range(nd):
            if not dat_na[j, i]:
                vc = dat_c[j, i]
                vq = dat_q[j, io]
                if not (math.isnan(vc) or math.isnan(vq)):
                    d = vc - vq
                    ss += d * d
                    cnt += 1
        rmse_raw[i] = math.sqrt(ss / cnt) if cnt > 0 else np.nan


@njit(nogil=True, cache=True)
def dd2m_chunk_kernel(
    i_start: int,
    i_end: int,
    dat_v: np.ndarray,
    row_ids_v: np.ndarray,
    zp: np.ndarray,
    n_months: int,
    valm: int,
    namax_frac: float,
    dm: np.ndarray,
) -> None:
    """
    Pure Numba nogil monthly aggregation for dd2m() over station columns [i_start, i_end).
    Uses Knuth TwoSum (106-bit compensated accumulation) to match R's x87 80-bit LDOUBLE sum/mean.
    valm: 1=sum, 2=mean (2-pass compensated), 3=max, 4=min, 5=sd (ddof=1).
    """
    nrows = dat_v.shape[0]
    s = np.empty(n_months, dtype=np.float64)
    s_err = np.empty(n_months, dtype=np.float64)
    corr = np.empty(n_months, dtype=np.float64)
    corr_err = np.empty(n_months, dtype=np.float64)
    c = np.empty(n_months, dtype=np.int64)
    na_c = np.empty(n_months, dtype=np.int64)

    for ie in range(i_start, i_end):
        for m in range(n_months):
            c[m] = 0
            na_c[m] = 0
            if valm == 3:
                s[m] = -np.inf
            elif valm == 4:
                s[m] = np.inf
            else:
                s[m] = 0.0
            s_err[m] = 0.0
            corr[m] = 0.0
            corr_err[m] = 0.0

        for r in range(nrows):
            m = row_ids_v[r]
            v = dat_v[r, ie]
            if math.isnan(v):
                na_c[m] += 1
            else:
                c[m] += 1
                if valm == 3:
                    if v > s[m]:
                        s[m] = v
                elif valm == 4:
                    if v < s[m]:
                        s[m] = v
                else:
                    # Knuth TwoSum for exact compensated accumulation
                    t = s[m] + v
                    bb = t - s[m]
                    s_err[m] += (s[m] - (t - bb)) + (v - bb)
                    s[m] = t

        if valm == 1:
            for m in range(n_months):
                s[m] = s[m] + s_err[m]
        elif valm == 2 or valm == 5:
            for m in range(n_months):
                if c[m] > 0:
                    s[m] = (s[m] + s_err[m]) / c[m]
            for r in range(nrows):
                m = row_ids_v[r]
                v = dat_v[r, ie]
                if not math.isnan(v):
                    d = v - s[m]
                    t = corr[m] + d
                    bb = t - corr[m]
                    corr_err[m] += (corr[m] - (t - bb)) + (d - bb)
                    corr[m] = t
            for m in range(n_months):
                if c[m] > 0:
                    s[m] = s[m] + (corr[m] + corr_err[m]) / c[m]

        if valm == 5:
            for m in range(n_months):
                corr[m] = 0.0
                corr_err[m] = 0.0
            for r in range(nrows):
                m = row_ids_v[r]
                v = dat_v[r, ie]
                if not math.isnan(v):
                    d = v - s[m]
                    sq = d * d
                    t = corr[m] + sq
                    bb = t - corr[m]
                    corr_err[m] += (corr[m] - (t - bb)) + (sq - bb)
                    corr[m] = t

        for m in range(n_months):
            if na_c[m] / zp[m] > namax_frac:
                dm[m, ie] = np.nan
            elif valm == 1:
                dm[m, ie] = s[m]
            elif valm == 5:
                dm[m, ie] = math.sqrt((corr[m] + corr_err[m]) / (c[m] - 1)) if c[m] >= 2 else np.nan
            else:
                dm[m, ie] = s[m] if c[m] > 0 else np.nan


@njit(nogil=True, cache=True)
def is_skewed_quantiles_kernel(
    i_start: int,
    i_end: int,
    dat: np.ndarray,
    q01: np.ndarray,
    q10: np.ndarray,
) -> None:
    """
    Compute 1% and 10% linear quantiles per column in parallel (for is_skewed check).
    """
    nd = dat.shape[0]
    tmp = np.empty(nd, dtype=np.float64)
    for col in range(i_start, i_end):
        n = 0
        for j in range(nd):
            v = dat[j, col]
            if not math.isnan(v):
                tmp[n] = v
                n += 1
        if n == 0:
            q01[col] = np.nan
            q10[col] = np.nan
            continue
        sub = np.sort(tmp[:n])
        h01 = 0.01 * (n - 1)
        lo1 = int(math.floor(h01))
        hi1 = int(math.ceil(h01))
        q01[col] = sub[lo1] + (h01 - lo1) * (sub[hi1] - sub[lo1])

        h10 = 0.10 * (n - 1)
        lo2 = int(math.floor(h10))
        hi2 = int(math.ceil(h10))
        q10[col] = sub[lo2] + (h10 - lo2) * (sub[hi2] - sub[lo2])


@njit(nogil=True, cache=True)
def compute_sanom_chunk_kernel(
    idx_start: int,
    idx_end: int,
    col_indices: np.ndarray,
    dat_z: np.ndarray,
    dat_e: np.ndarray,
    dat_na: np.ndarray,
    sanom: np.ndarray,
) -> None:
    """
    Compute standardized anomalies (dat_z - dat_e masked by dat_na) in parallel over active columns,
    using R-style 2-pass mean and ddof=1 sample std without empty-slice warnings.
    """
    nd = dat_z.shape[0]
    for idx in range(idx_start, idx_end):
        i = col_indices[idx]
        n = 0
        s = 0.0
        for j in range(nd):
            if not dat_na[j, i]:
                v = dat_z[j, i] - dat_e[j, i]
                if not math.isnan(v):
                    s += v
                    n += 1

        if n < 2:
            for j in range(nd):
                sanom[j, i] = np.nan
            continue

        m0 = s / n
        corr = 0.0
        for j in range(nd):
            if not dat_na[j, i]:
                v = dat_z[j, i] - dat_e[j, i]
                if not math.isnan(v):
                    corr += v - m0
        m = m0 + corr / n

        ss = 0.0
        for j in range(nd):
            if not dat_na[j, i]:
                v = dat_z[j, i] - dat_e[j, i]
                if not math.isnan(v):
                    d = v - m
                    ss += d * d
        sd = math.sqrt(ss / (n - 1))
        if sd == 0.0 or math.isnan(sd):
            for j in range(nd):
                sanom[j, i] = np.nan
            continue

        inv_sd = 1.0 / sd
        for j in range(nd):
            if dat_na[j, i]:
                sanom[j, i] = np.nan
            else:
                v = dat_z[j, i] - dat_e[j, i]
                if math.isnan(v):
                    sanom[j, i] = np.nan
                else:
                    sanom[j, i] = (v - m) * inv_sd


@njit(nogil=True, cache=True)
def update_stats_and_norm_chunk_kernel(
    i_start: int,
    i_end: int,
    dat_d: np.ndarray,
    std: int,
    dat_m: np.ndarray,
    dat_s: np.ndarray,
    has_dat_s: bool,
    dat_z: np.ndarray,
) -> None:
    """
    Update column means/stds from filled dat_d and normalize into dat_z in parallel.
    """
    nd = dat_d.shape[0]
    for i in range(i_start, i_end):
        n = 0
        s = 0.0
        for j in range(nd):
            v = dat_d[j, i]
            if not math.isnan(v):
                s += v
                n += 1
        if n == 0:
            dat_m[i] = np.nan
            if has_dat_s and std == 3:
                dat_s[i] = np.nan
            for j in range(nd):
                dat_z[j, i] = np.nan
            continue

        m0 = s / n
        corr = 0.0
        for j in range(nd):
            v = dat_d[j, i]
            if not math.isnan(v):
                corr += v - m0
        m = m0 + corr / n
        dat_m[i] = m

        if std == 1:
            for j in range(nd):
                dat_z[j, i] = dat_d[j, i] - m
        elif std == 2:
            if m != 0.0:
                inv_m = 1.0 / m
                for j in range(nd):
                    dat_z[j, i] = dat_d[j, i] * inv_m
            else:
                for j in range(nd):
                    dat_z[j, i] = dat_d[j, i] / m
        elif std == 3:
            if n < 2:
                sd = np.nan
            else:
                ss = 0.0
                for j in range(nd):
                    v = dat_d[j, i]
                    if not math.isnan(v):
                        d = v - m
                        ss += d * d
                sd = math.sqrt(ss / (n - 1))
            if has_dat_s:
                dat_s[i] = sd
            for j in range(nd):
                dat_z[j, i] = (dat_d[j, i] - m) / sd
        else:
            for j in range(nd):
                dat_z[j, i] = dat_d[j, i]


@njit(nogil=True, cache=True)
def snht_1d_kernel(y: np.ndarray, mints: int) -> Tuple[float, int]:
    """
    O(n) prefix-sum Standard Normal Homogeneity Test matching R's snht().
    Returns (T_max, 1_based_position).
    """
    ntot = y.shape[0]
    n = 0
    for idx in range(ntot):
        if not math.isnan(y[idx]):
            n += 1

    if n < mints * 2:
        return 0.0, 0

    x = np.empty(n, dtype=np.float64)
    yav = np.empty(n, dtype=np.int64)
    pos = 0
    s = 0.0
    for idx in range(ntot):
        v = y[idx]
        if not math.isnan(v):
            x[pos] = v
            yav[pos] = idx
            s += v
            pos += 1

    mean_x = s / n
    ss = 0.0
    for m in range(n):
        d = x[m] - mean_x
        ss += d * d
    sd_x = math.sqrt(ss / (n - 1))
    if sd_x == 0.0 or math.isnan(sd_x):
        return 0.0, 0

    z = np.empty(n, dtype=np.float64)
    total_z = 0.0
    for m in range(n):
        zm = (x[m] - mean_x) / sd_x
        z[m] = zm
        total_z += zm

    # Prefix sum up to mints
    s1 = 0.0
    for m in range(mints):
        s1 += z[m]

    t_max = -1.0
    k_best = -1
    for k in range(mints, n - mints + 1):
        n1 = k
        n2 = n - k
        z1 = s1 / n1
        z2 = (total_z - s1) / n2
        t_val = n1 * z1 * z1 + n2 * z2 * z2
        if t_val > t_max:
            t_max = t_val
            k_best = k
        if k < n - mints:
            s1 += z[k]

    if k_best < 0:
        return 0.0, 0

    return t_max, int(yav[k_best] + 1)


@njit(nogil=True, cache=True)
def cuct_1d_kernel(y: np.ndarray, mints: int) -> Tuple[float, int]:
    """
    O(n) suffix-sum Cucconi Test matching R's cuct() (clihomog.R lines 3177-3201).
    Returns (T_max, 1_based_position).
    """
    ntot = y.shape[0]
    n = 0
    for idx in range(ntot):
        if not math.isnan(y[idx]):
            n += 1

    if n < mints * 2:
        return np.nan, 0

    x = np.empty(n, dtype=np.float64)
    yav = np.empty(n, dtype=np.int64)
    pos = 0
    for idx in range(ntot):
        v = y[idx]
        if not math.isnan(v):
            x[pos] = v
            yav[pos] = idx
            pos += 1

    # Stable argsort matches R's rank(x, ties.method="first")
    order = np.argsort(x, kind="mergesort")
    rkx2 = np.empty(n, dtype=np.float64)
    rkz2 = np.empty(n, dtype=np.float64)
    for rank_0 in range(n):
        orig_idx = order[rank_0]
        r_val = float(rank_0 + 1)
        rz_val = float(n + 1 - (rank_0 + 1))
        rkx2[orig_idx] = r_val * r_val
        rkz2[orig_idx] = rz_val * rz_val

    tot1 = 0.0
    tot2 = 0.0
    for m in range(n):
        tot1 += rkx2[m]
        tot2 += rkz2[m]

    pref1 = 0.0
    pref2 = 0.0
    for m in range(mints):
        pref1 += rkx2[m]
        pref2 += rkz2[m]

    nf = float(n)
    nz1 = nf + 1.0
    nz2 = 2.0 * nf + 1.0
    nz8 = 8.0 * nf + 11.0
    r = 2.0 * (nf * nf - 4.0) / (nz2 * nz8) - 1.0
    denom_r = 2.0 * (1.0 - r * r)

    tx = 0.0
    kx = -1
    for k in range(mints, n - mints + 1):
        n1 = float(k)
        n2 = float(n - k)
        s1 = tot1 - pref1
        s2 = tot2 - pref2
        den = math.sqrt(n1 * n2 * nz1 * nz2 * nz8 / 5.0)
        if den > 0.0 and denom_r != 0.0:
            u = (6.0 * s1 - n2 * nz1 * nz2) / den
            v = (6.0 * s2 - n2 * nz1 * nz2) / den
            t_val = (u * u + v * v - 2.0 * r * u * v) / denom_r
            if t_val > tx:
                tx = t_val
                kx = k
        if k < n - mints:
            pref1 += rkx2[k]
            pref2 += rkz2[k]

    if kx < 0:
        return np.nan, 0

    return tx, int(yav[kx] + 1)


@njit(nogil=True, cache=True)
def wtest_1d_kernel(x: np.ndarray, nt: int, sts: int, use_cuct: bool) -> Tuple[float, int]:
    """
    Overlapping 2*nt-term sliding-window test matching R's wtest() (lines 3148-3174).
    Returns (tV, 1_based_position).
    """
    ntt = x.shape[0]
    ntv = 0
    for idx in range(ntt):
        if not math.isnan(x[idx]):
            ntv += 1

    if 2 * nt > ntv:
        return 0.0, 0

    tV = 0.0
    pk = 0

    # Initialize a1-b1, a2-b2 (0-based indices)
    k = 0
    while k < ntt - 1 and math.isnan(x[k]):
        k += 1
    a1 = k

    n_cnt = 1
    while n_cnt < nt and k < ntt - 1:
        k += 1
        if not math.isnan(x[k]):
            n_cnt += 1
    b1 = k  # noqa: F841

    k += 1
    while k < ntt - 1 and math.isnan(x[k]):
        k += 1
    if k >= ntt:
        if use_cuct:
            stx, stp = cuct_1d_kernel(x[a1:b1 + 1], sts)
        else:
            stx, stp = snht_1d_kernel(x[a1:b1 + 1], sts)
        if not math.isnan(stx) and stx > tV:
            return stx, int(stp + a1)
        return tV, pk
    a2 = k

    n_cnt = 1
    while n_cnt < nt and k < ntt - 1:
        k += 1
        if not math.isnan(x[k]):
            n_cnt += 1
    b2 = k

    while True:
        win = x[a1:b2 + 1]
        if use_cuct:
            stx, stp = cuct_1d_kernel(win, sts)
        else:
            stx, stp = snht_1d_kernel(win, sts)

        if not math.isnan(tV) and not math.isnan(stx) and stx > tV:
            tV = stx
            pk = int(round(float(stp))) + a1

        if b2 >= ntt - 1:
            return tV, pk

        a1 = a2
        b1 = b2
        k = b2 + 1
        while k < ntt - 1 and math.isnan(x[k]):
            k += 1
        if k >= ntt or math.isnan(x[k]):
            return tV, pk
        a2 = k

        n_cnt = 1
        while n_cnt < nt and k < ntt - 1:
            k += 1
            if not math.isnan(x[k]):
                n_cnt += 1
        b2 = k


@njit(nogil=True, cache=True)
def run_tests_chunk_kernel(
    i_start: int,
    i_end: int,
    y: np.ndarray,
    windowed: bool,
    swa: int,
    sts: int,
    use_cuct: bool,
    tVx: np.ndarray,
    kpx: np.ndarray,
) -> None:
    """
    Run homogeneity tests across series columns [i_start, i_end) in parallel.
    """
    for j in range(i_start, i_end):
        col = y[:, j]
        if windowed:
            tv, kp = wtest_1d_kernel(col, swa, sts, use_cuct)
        elif use_cuct:
            tv, kp = cuct_1d_kernel(col, sts)
        else:
            tv, kp = snht_1d_kernel(col, sts)
        tVx[j] = tv
        kpx[j] = kp


@njit(nogil=True, cache=True)
def run_tests_cols_chunk_kernel(
    idx_start: int,
    idx_end: int,
    col_indices: np.ndarray,
    y: np.ndarray,
    windowed: bool,
    swa: int,
    sts: int,
    use_cuct: bool,
    tVx: np.ndarray,
    kpx: np.ndarray,
) -> None:
    """
    Run homogeneity tests across selected active columns `col_indices[idx_start:idx_end]`.
    """
    for idx in range(idx_start, idx_end):
        j = col_indices[idx]
        col = y[:, j]
        if windowed:
            tv, kp = wtest_1d_kernel(col, swa, sts, use_cuct)
        elif use_cuct:
            tv, kp = cuct_1d_kernel(col, sts)
        else:
            tv, kp = snht_1d_kernel(col, sts)
        tVx[j] = tv
        kpx[j] = kp


@njit(nogil=True, cache=True)
def pairwise_diff_corr_chunk_kernel(
    i_start: int,
    i_end: int,
    difd: np.ndarray,
    corm: np.ndarray,
    mc: np.ndarray,
) -> None:
    """
    Compute pairwise Pearson correlations and common counts for first differences.
    Matches R's `cor(difd, use='p')` and `mc[i,j] <- sum(!is.na(difd[,i]+difd[,j]))`
    for i != j, keeping mc[i,i] = 0 so diagonal doesn't bias mean imputation if needed.
    """
    nrows = difd.shape[0]
    nec = difd.shape[1]
    for i in range(i_start, i_end):
        corm[i, i] = 1.0
        mc[i, i] = nrows  # diagonal has all valid pairs
        for j in range(nec):
            if i == j:
                continue
            n = 0
            sx = 0.0
            sy = 0.0
            for r in range(nrows):
                vx = difd[r, i]
                vy = difd[r, j]
                if not (math.isnan(vx) or math.isnan(vy)):
                    n += 1
                    sx += vx
                    sy += vy
            mc[i, j] = n
            if n < 2:
                corm[i, j] = np.nan
                continue
            mx = sx / n
            my = sy / n
            sxx = 0.0
            syy = 0.0
            sxy = 0.0
            for r in range(nrows):
                vx = difd[r, i]
                vy = difd[r, j]
                if not (math.isnan(vx) or math.isnan(vy)):
                    dx = vx - mx
                    dy = vy - my
                    sxx += dx * dx
                    syy += dy * dy
                    sxy += dx * dy
            denom = math.sqrt(sxx * syy)
            if denom == 0.0:
                corm[i, j] = np.nan
            else:
                val = sxy / denom
                if val > 1.0:
                    val = 1.0
                elif val < -1.0:
                    val = -1.0
                corm[i, j] = val


@njit(nogil=True, cache=True)
def r_rle_lengths_kernel(col: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """
    Compiled R-compatible rle() where each NaN forms a run of length 1.
    Returns (lengths, values).
    """
    n = col.shape[0]
    if n == 0:
        return np.empty(0, dtype=np.int64), np.empty(0, dtype=np.float64)

    lengths = np.empty(n, dtype=np.int64)
    values = np.empty(n, dtype=np.float64)
    count = 0
    i = 0
    while i < n:
        v = col[i]
        if math.isnan(v):
            lengths[count] = 1
            values[count] = np.nan
            count += 1
            i += 1
        else:
            j = i + 1
            while j < n and not math.isnan(col[j]) and col[j] == v:
                j += 1
            lengths[count] = j - i
            values[count] = v
            count += 1
            i = j

    return lengths[:count].copy(), values[:count].copy()


@njit(nogil=True, cache=True)
def r_round_scalar_kernel(x: float, ndec: int) -> float:
    """
    Exact replica of R 4.0+ fround ("3d.C") round-to-nearest-even in decimal digits.
    """
    if not math.isfinite(x) or x == 0.0:
        return 0.0 if x == 0.0 else x
    if ndec == 0:
        v = float(np.rint(x))
        return 0.0 if v == 0.0 else v

    sgn = -1.0 if x < 0.0 else 1.0
    ax = -x if x < 0.0 else x
    max_exact = 4503599627370496.0  # 2^52

    if ndec > 0:
        pow10 = 10.0 ** ndec
        y = ax * pow10
        if not math.isfinite(y) or y >= max_exact:
            return x
        f = math.floor(y)
        if f / pow10 > ax:
            f -= 1.0
        c = f + 1.0
        if c / pow10 < ax:
            f += 1.0
            c += 1.0
        lo = f / pow10
        hi = c / pow10
    else:
        pow10 = 10.0 ** (-ndec)
        y = ax / pow10
        if not math.isfinite(y) or y >= max_exact:
            return x
        f = math.floor(y)
        if f * pow10 > ax:
            f -= 1.0
        c = f + 1.0
        if c * pow10 < ax:
            f += 1.0
            c += 1.0
        lo = f * pow10
        hi = c * pow10

    d_lo = ax - lo
    d_hi = hi - ax
    if d_lo < d_hi:
        res = lo
    elif d_hi < d_lo:
        res = hi
    else:
        res = lo if (f % 2.0 == 0.0) else hi
    out = sgn * res
    return 0.0 if out == 0.0 else out


@njit(nogil=True, cache=True)
def r_round_1d_kernel(src: np.ndarray, out: np.ndarray, ndec: int) -> None:
    """Apply exact R 4.0+ decimal rounding over a contiguous 1D float64 array."""
    n = src.shape[0]
    for k in range(n):
        out[k] = r_round_scalar_kernel(src[k], ndec)


def warmup_kernels() -> None:
    """
    Pre-compile Numba kernels once on tiny arrays so benchmarks measure pure compute.
    """
    if not HAS_NUMBA:
        return
    x = np.array([0.0, 1.0], dtype=np.float64)
    r_rle_lengths_kernel(x)
    r_round_scalar_kernel(37.45, 1)
    r_round_1d_kernel(x, x.copy(), 1)
    d = np.zeros((2, 2), dtype=np.float64)
    w = np.ones((2, 2), dtype=np.float64)
    compute_distances_chunk(0, 2, x, x, x, 0.001, d)
    compute_weights_kernel(d, 100.0, w)
    p0_i32 = np.zeros((2, 2), dtype=np.int32)
    compute_proximity_chunk_kernel(0, 2, d, p0_i32)
    rh = np.array([True, False], dtype=np.bool_)
    ro = np.array([0, 1], dtype=np.int64)
    buf = np.zeros(2, dtype=np.float64)
    fill_non_zr_chunk_kernel(0, 2, d, rh, ro, buf)
    apply_raway_chunk_kernel(0, 2, d.copy(), rh, 10.0, 2.0)
    na = np.zeros((2, 2), dtype=np.bool_)
    iest0 = np.array([0, 1], dtype=np.int64)
    af = np.zeros((2, 2), dtype=np.int32)
    build_active_frag_chunk(0, 2, na, iest0, 2, af)
    p0 = np.array([[0, 1], [1, 0]], dtype=np.int64)
    rh = np.array([False, False], dtype=np.bool_)
    de = np.zeros((2, 2), dtype=np.float64)
    nr = np.zeros((2, 2), dtype=np.float64)
    md = np.zeros((2, 2), dtype=np.float64)
    oneref = np.zeros((2, 2), dtype=np.bool_)
    used = np.zeros((2, 2), dtype=np.bool_)
    lnr = np.zeros(2, dtype=np.int64)
    estimate_chunk_kernel(0, 2, d, af, p0, d, w, iest0, rh, 3, 2, False, True, de, nr, md, oneref, used, lnr)
    cols = np.array([0, 1], dtype=np.int64)
    dc = np.zeros((2, 2), dtype=np.float64)
    dm = np.array([1.0, 2.0], dtype=np.float64)
    ds = np.array([1.0, 1.0], dtype=np.float64)
    estimate_cols_chunk_kernel(0, 2, cols, d, dm, ds, True, af, p0, d, w, iest0, rh, 3, 2, False, de, dc, nr, md, oneref, used, lnr)
    nr_i16 = np.zeros((2, 2), dtype=np.int16)
    estimate_cols_fast_kernel(0, 2, cols, d, dm, ds, True, af, p0_i32, d, w, 100.0, True, iest0, rh, 3, 2, False, True, de, dc, nr_i16, md, oneref, used, lnr)
    fill_and_maxdiff_chunk_kernel(0, 2, d.copy(), dc, na, True, dm.copy())
    compute_rmse_chunk_kernel(0, 2, dc, d, na, iest0, dm.copy())
    rids = np.array([0, 0], dtype=np.int64)
    zp = np.array([2.0], dtype=np.float64)
    dd2m_chunk_kernel(0, 2, d, rids, zp, 1, 2, 0.3, np.zeros((1, 2), dtype=np.float64))
    is_skewed_quantiles_kernel(0, 2, d, np.zeros(2, dtype=np.float64), np.zeros(2, dtype=np.float64))
    san = np.zeros((2, 2), dtype=np.float64)
    compute_sanom_chunk_kernel(0, 2, cols, d, de, na, san)
    update_stats_and_norm_chunk_kernel(0, 2, d, 3, dm, ds, True, d.copy())
    y_test = np.array([1.0, 2.0, 3.0, 10.0, 11.0, 12.0], dtype=np.float64)
    snht_1d_kernel(y_test, 2)
    cuct_1d_kernel(y_test, 2)
    wtest_1d_kernel(y_test, 3, 2, False)
    ym = np.column_stack([y_test, y_test])
    tv = np.zeros(2, dtype=np.float64)
    kp = np.zeros(2, dtype=np.int64)
    run_tests_chunk_kernel(0, 2, ym, False, 3, 2, False, tv, kp)
    run_tests_cols_chunk_kernel(0, 2, cols, ym, False, 3, 2, False, tv, kp)
    corm = np.zeros((2, 2), dtype=np.float64)
    mc = np.zeros((2, 2), dtype=np.int64)
    pairwise_diff_corr_chunk_kernel(0, 2, ym, corm, mc)
