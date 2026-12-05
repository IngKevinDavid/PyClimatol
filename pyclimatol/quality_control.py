"""
pyclimatol/quality_control.py - Initial Quality Control matching R climatol 4.5-0.

Exact replica of clihomog.R lines 1448-1688.
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

import numpy as np
import pandas as pd
from scipy.stats import poisson

from ._kernels import dispatch_parallel, is_skewed_quantiles_kernel
from .utils import format_date, r3, r_boxplot_outliers, r_rle


def _r_boxplot_stats(col: np.ndarray, coef: float = 1.5) -> Optional[Dict[str, Any]]:
    """
    Compute R's exact grDevices::boxplot.stats(x, coef=1.5) using Tukey fivenum hinges.
    Returns a Matplotlib ax.bxp-compatible stats dict (or None if all values are NaN).
    """
    v = col[np.isfinite(col)]
    n = v.size
    if n == 0:
        return None
    v = np.sort(v)
    n4 = float((n + 3) // 2) / 2.0
    d = (1.0, n4, (n + 1.0) / 2.0, n + 1.0 - n4, float(n))
    five = []
    for dk in d:
        lo = int(np.floor(dk)) - 1
        hi = int(np.ceil(dk)) - 1
        five.append(0.5 * (float(v[lo]) + float(v[hi])))
    q1, med, q3 = five[1], five[2], five[3]
    iqr = q3 - q1
    lo_lim = q1 - coef * iqr
    hi_lim = q3 + coef * iqr
    out_mask = (v < lo_lim) | (v > hi_lim)
    inside = v[~out_mask]
    whislo = float(inside[0]) if inside.size > 0 else q1
    whishi = float(inside[-1]) if inside.size > 0 else q3
    fliers = v[out_mask].copy()
    return {
        'med': med,
        'q1': q1,
        'q3': q3,
        'whislo': whislo,
        'whishi': whishi,
        'fliers': fliers,
    }


def is_skewed(
    dat: np.ndarray,
    n_threads: int = 1,
    executor: Optional[Any] = None,
) -> bool:
    """
    Determine whether series are skewed and zero-bounded (e.g. precipitation).

    R reference (clihomog.R lines 1451-1456):
        mn1 <- apply(dat, 2, quantile, prob=.1, na.rm=TRUE)
        mn0 <- apply(dat, 2, quantile, prob=.01, na.rm=TRUE)
        if(median(mn0)==0) skewed <- TRUE
        else if(median(mn1)==0) skewed <- TRUE
        else skewed <- FALSE
    """
    ne = dat.shape[1]
    mn0 = np.empty(ne, dtype=np.float64)
    mn1 = np.empty(ne, dtype=np.float64)
    dispatch_parallel(ne, n_threads, executor, is_skewed_quantiles_kernel, dat, mn0, mn1)
    med0 = float(np.nanmedian(mn0))
    med1 = float(np.nanmedian(mn1))
    return (med0 == 0.0) or (med1 == 0.0)


def quality_control(
    dat: np.ndarray,
    est_c: Optional[pd.DataFrame] = None,
    x: Optional[Sequence[Any]] = None,
    niqd: Union[float, Sequence[float]] = (5.0, 6.0, 3.0),
    vmin: Optional[float] = None,
    vmax: Optional[float] = None,
    rlemin: Optional[float] = None,
    rlemax: Optional[float] = None,
    nm: int = 12,
    metad: bool = False,
    onlyQC: bool = False,
    std: Optional[int] = None,
    tinc: Optional[str] = None,
    tz: str = 'utc',
    graphics: bool = True,
    n_threads: int = 1,
    executor: Optional[Any] = None,
    verb: bool = True,
    log_fn: Optional[Any] = None,
) -> Tuple[np.ndarray, Dict[str, Any]]:
    """
    Perform initial Quality Control on climate series matrix (nd x ne),
    replicating R climatol 4.5-0 (clihomog.R lines 1448-1688).
    """
    def _log(msg: str = '') -> None:
        if log_fn is not None:
            log_fn(msg)
        elif verb:
            print(msg)

    dat = np.array(dat, dtype=np.float64, copy=True)
    nd, ne = dat.shape

    if est_c is None:
        est_c = pd.DataFrame({'Code': [f"st{i + 1:02d}" for i in range(ne)]})
    if x is None:
        x = pd.date_range('1961-01-01', periods=nd, freq='MS')

    # Complete niqd to length 3 (R line 1371)
    if np.isscalar(niqd):
        niqd_list = [float(niqd)] * 3
    else:
        niqd_seq = [float(v) for v in niqd]
        if len(niqd_seq) < 3:
            mval = max(niqd_seq)
            niqd_list = [mval] * 3
        else:
            niqd_list = niqd_seq[:3]

    skewed = is_skewed(dat, n_threads=n_threads, executor=executor)
    if skewed:
        if vmin is None:
            vmin = 0.0
        if nm < 1 and rlemin is None:
            rlemin = 0.1
        if std is None and vmin == 0.0:
            std = 2
    elif std is None:
        std = 3

    out_rows: List[Dict[str, Any]] = []
    deld = 0
    codes_list = [str(c) for c in est_c['Code']]
    dates_str = [format_date(dt, tinc=tinc, tz=tz) for dt in x]

    # 1. Range checks [vmin, vmax]
    deleted_vmin = 0
    if vmin is not None:
        with np.errstate(invalid='ignore'):
            zout = dat < vmin
        nout = int(np.sum(zout))
        if nout > 0:
            for k in range(ne):
                kz = np.where(zout[:, k])[0]
                for j in kz:
                    out_rows.append({
                        'Code': codes_list[k],
                        'Date': dates_str[j],
                        'Observed': float(dat[j, k]),
                        'Estimated': np.nan,
                        'Anomaly': np.nan,
                        'Deleted': 1,
                    })
            dat[zout] = np.nan
            _log(f"\n Warning: deleted {nout} data lower than {vmin}")
            deld += nout
            deleted_vmin = nout

    deleted_vmax = 0
    if vmax is not None:
        with np.errstate(invalid='ignore'):
            zout = dat > vmax
        nout = int(np.sum(zout))
        if nout > 0:
            for k in range(ne):
                kz = np.where(zout[:, k])[0]
                for j in kz:
                    out_rows.append({
                        'Code': codes_list[k],
                        'Date': dates_str[j],
                        'Observed': float(dat[j, k]),
                        'Estimated': np.nan,
                        'Anomaly': np.nan,
                        'Deleted': 1,
                    })
            dat[zout] = np.nan
            _log(f"\n Warning: deleted {nout} data greater than {vmax}")
            deld += nout
            deleted_vmax = nout

    # Check series with zero data
    valid_counts = np.sum(~np.isnan(dat), axis=0)
    if np.any(valid_counts == 0):
        empty_idx = np.where(valid_counts == 0)[0]
        _log("There are series with no data!!!:")
        _log(str(est_c.iloc[empty_idx]))
        raise ValueError("Please, remove these series from the input files and run homogen() again")

    # 2. Big outliers (niqd[0])
    ktrust = {i for i, code in enumerate(codes_list) if code.startswith('*')}
    non_trust = [i for i in range(ne) if i not in ktrust]
    use_sub = not graphics
    active_cols = non_trust if use_sub else list(range(ne))

    if use_sub:
        dat_0 = np.array(dat[:, non_trust], dtype=np.float64, copy=True) if non_trust else np.empty((nd, 0), dtype=np.float64)
        if rlemin is not None and dat_0.shape[1] > 0:
            with np.errstate(invalid='ignore'):
                dat_0[dat_0 < rlemin] = np.nan
        if skewed and dat_0.shape[1] > 0:
            da3 = r3(dat_0)
            da3[dat[:, non_trust] == 0.0] = np.nan
            work_mat = da3
        else:
            work_mat = dat_0
    else:
        dat_0 = dat.copy()
        if rlemin is not None:
            with np.errstate(invalid='ignore'):
                dat_0[dat < rlemin] = np.nan
        if skewed:
            da3 = r3(dat_0)
            da3[dat == 0.0] = np.nan
            work_mat = da3
        else:
            work_mat = dat_0

    bp_group: List[int] = []
    bp_out: List[float] = []
    qc_box_data: Optional[List[Optional[Dict[str, Any]]]] = None
    if graphics:
        qc_box_data = [_r_boxplot_stats(dat_0[:, col], coef=1.5) for col in range(ne)]

    for local_idx, col in enumerate(active_cols):
        if col in ktrust:
            continue
        wcol = work_mat[:, local_idx]
        col_out = r_boxplot_outliers(wcol, range_factor=niqd_list[0])
        if col_out.size > 0:
            if skewed:
                # Map back from cubic root to original data values (R lines 1551-1556)
                for oval in col_out:
                    kj = np.where(wcol == oval)[0]
                    bp_group.append(col)
                    bp_out.append(float(dat[kj[0], col]))
            else:
                for oval in col_out:
                    bp_group.append(col)
                    bp_out.append(float(oval))

    col_to_work = {col: idx for idx, col in enumerate(active_cols)}
    nout_big = len(bp_out)
    outliers_info: List[Dict[str, Any]] = []
    if nout_big > 0 and (nm > 0 or not metad):
        hdr = "\n Warning: {} big outliers deleted{}".format(
            nout_big, " before homogenization:\n" if not onlyQC else ":\n"
        )
        _log(hdr)
        # Preserve group order of appearance (like R unique(bp$group))
        seen_grp: list[int] = []
        for g in bp_group:
            if g not in seen_grp:
                seen_grp.append(g)
        for j in seen_grp:
            zout_vals = [val for grp, val in zip(bp_group, bp_out) if grp == j]
            if len(zout_vals) <= 10:
                _log(f"{j + 1} {codes_list[j]} : {' '.join(str(v) for v in zout_vals)}")
            else:
                _log(f"{j + 1} {codes_list[j]} : {' '.join(str(v) for v in zout_vals[:10])} ... etc")
            kk = np.where(np.isin(dat[:, j], zout_vals))[0]
            w_j = col_to_work[j]
            for row_idx in kk:
                val_obs = float(dat[row_idx, j])
                out_rows.append({
                    'Code': codes_list[j],
                    'Date': dates_str[row_idx],
                    'Observed': val_obs,
                    'Estimated': np.nan,
                    'Anomaly': np.nan,
                    'Deleted': 1,
                })
                outliers_info.append({'col': j, 'row': int(row_idx), 'value': val_obs})
                dat_0[row_idx, w_j] = np.nan
                dat[row_idx, j] = np.nan
        deld += nout_big

    # 3. Spikes via second differences (niqd[1])
    sdif_group: List[int] = []
    sdif_out: List[float] = []
    spikes_info: List[Dict[str, Any]] = []
    qc_box_sdif: Optional[List[Optional[Dict[str, Any]]]] = None
    if (graphics or not skewed) and dat_0.shape[1] > 0:
        daf = np.diff(np.diff(dat_0, axis=0), axis=0)
        if graphics:
            qc_box_sdif = [_r_boxplot_stats(daf[:, col], coef=1.5) for col in range(ne)]
        for local_idx, col in enumerate(active_cols):
            if col in ktrust:
                continue
            col_out = r_boxplot_outliers(daf[:, local_idx], range_factor=niqd_list[1])
            for oval in col_out:
                sdif_group.append(col)
                sdif_out.append(float(oval))

    nout_spikes = len(sdif_out)
    if not skewed and nout_spikes > 0 and not (metad and nm < 1):
        hdr = "\n Warning: {} big spikes deleted{}".format(
            nout_spikes, " before homogenization:\n" if not onlyQC else ":\n"
        )
        _log(hdr)
        seen_grp = []
        for g in sdif_group:
            if g not in seen_grp:
                seen_grp.append(g)
        for j in seen_grp:
            zout_vals = [val for grp, val in zip(sdif_group, sdif_out) if grp == j]
            if len(zout_vals) <= 10:
                _log(f"{j + 1} {codes_list[j]} : {' '.join(str(v) for v in zout_vals)}")
            else:
                _log(f"{j + 1} {codes_list[j]} : {' '.join(str(v) for v in zout_vals[:10])} ... etc")
            w_j = col_to_work[j]
            kk = np.where(np.isin(daf[:, w_j], zout_vals))[0]
            for row_idx in kk:
                target_row = int(row_idx + 1)
                val_obs = float(dat[target_row, j])
                # Note: R line 1624 logs format(x[kk[k]]) and dat[kk[k]+1, j]
                out_rows.append({
                    'Code': codes_list[j],
                    'Date': dates_str[row_idx],
                    'Observed': val_obs,
                    'Estimated': np.nan,
                    'Anomaly': np.nan,
                    'Deleted': 1,
                })
                spikes_info.append({'col': j, 'row': target_row, 'value': val_obs})
                dat_0[target_row, w_j] = np.nan
                dat[target_row, j] = np.nan
        deld += nout_spikes

    # 4. Excessive constant-value run lengths (R 4.5-0 Poisson qpois)
    if rlemax is not None and dat_0.shape[1] > 0:
        with np.errstate(invalid='ignore'):
            if use_sub:
                dat_0[dat[:, non_trust] > rlemax] = np.nan
            else:
                dat_0[dat > rlemax] = np.nan

    empty_i = np.empty(0, dtype=np.int64)
    rlen: List[np.ndarray] = [empty_i] * ne
    rlenu: List[np.ndarray] = [empty_i] * ne
    rlenx: List[int] = [0] * ne
    rleth: List[int] = [0] * ne
    snout = np.zeros(ne, dtype=int)

    prob_q = 1.0 - (10.0 ** (-niqd_list[2]))
    for local_idx, i in enumerate(active_cols):
        lengths, _ = r_rle(dat_0[:, local_idx])
        rlen[i] = lengths
        if graphics or i not in ktrust:
            uniq = np.unique(lengths)
            rlenu[i] = uniq
            rlenx[i] = int(np.max(uniq)) if uniq.size > 0 else 0
        mu = float(np.mean(lengths)) if lengths.size > 0 else 0.0
        th = int(poisson.ppf(prob_q, mu))
        rleth[i] = th
        if i in ktrust:
            snout[i] = 0
        else:
            snout[i] = int(np.sum(lengths > th))

    sdel: List[int] = []
    rdel: List[Tuple[int, int, int]] = []  # (series_idx, start_row, end_row)
    runs_info: List[Dict[str, Any]] = []

    if int(np.sum(snout)) > 0:
        for ks in np.where(snout > 0)[0]:
            lengths_ks = rlen[ks]
            th_ks = rleth[ks]
            kzx = np.where(lengths_ks > th_ks)[0]
            kx = np.concatenate(([0], np.cumsum(lengths_ks)))
            for kk in kzx:
                nrun = int(lengths_ks[kk])
                kr1 = int(kx[kk])
                out_rows.append({
                    'Code': codes_list[ks],
                    'Date': dates_str[kr1],
                    'Observed': float(dat[kr1, ks]),
                    'Estimated': np.nan,
                    'Anomaly': np.nan,
                    'Deleted': nrun,
                })
                sdel.append(int(ks))
                rdel.append((int(ks), kr1, kr1 + nrun))
        _log("\n Warning: excessive long runs of identical values deleted in series:")
        _log(" ".join(f'"{codes_list[idx]}"' for idx in np.where(snout > 0)[0]))

    if len(sdel) > 0 and not (metad and nm < 1):
        for ks, r_start, r_end in rdel:
            for r in range(r_start, r_end):
                runs_info.append({
                    'col': ks,
                    'row': r,
                    'value': float(dat[r, ks]) if not np.isnan(dat[r, ks]) else np.nan,
                    'length': r_end - r_start,
                })
            dat[r_start:r_end, ks] = np.nan
            deld += (r_end - r_start)

    qc_info = {
        'std': std,
        'vmin': vmin,
        'rlemin': rlemin,
        'skewed': skewed,
        'deld': deld,
        'deleted_vmin': deleted_vmin,
        'deleted_vmax': deleted_vmax,
        'deleted_outliers': nout_big,
        'deleted_spikes': nout_spikes,
        'deleted_runs': len(runs_info),
        'outliers': outliers_info,
        'spikes': spikes_info,
        'runs_deleted': runs_info,
        'out_rows': out_rows,
        'bp_data': {'group': bp_group, 'out': bp_out},
        'bp_sdif': {'group': sdif_group, 'out': sdif_out},
        'qc_box_data': qc_box_data,
        'qc_box_sdif': qc_box_sdif,
        'rlen': rlen,
        'rlenu': rlenu,
        'rlenx': rlenx,
        'rleth': rleth,
        'snout': snout,
    }
    return dat, qc_info
