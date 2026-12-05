"""
pyclimatol/homogen.py - Automatic homogenization of climate series.

Exact replica of homogen() in R climatol 4.5-0 (Rclimatol/R/clihomog.R lines 1229-2782),
accelerated with Numba GIL-free compiled kernels and ThreadPoolExecutor multithreading.
"""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
import math
import os
import shutil
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

import numpy as np
import pandas as pd
from scipy.cluster.hierarchy import fcluster, linkage
from scipy.spatial.distance import pdist

from ._kernels import (
    apply_raway_chunk_kernel,
    build_active_frag_chunk,
    compute_distances_chunk,
    compute_proximity_chunk_kernel,
    compute_rmse_chunk_kernel,
    compute_sanom_chunk_kernel,
    compute_weights_kernel,
    dispatch_parallel,
    estimate_chunk_kernel,
    estimate_cols_chunk_kernel,
    estimate_cols_fast_kernel,
    fill_and_maxdiff_chunk_kernel,
    fill_non_zr_chunk_kernel,
    pairwise_diff_corr_chunk_kernel,
    run_tests_chunk_kernel,
    run_tests_cols_chunk_kernel,
    update_stats_and_norm_chunk_kernel,
    warmup_kernels,
)
from .io.rda import load_homogen_data, save_homogen_rda
from .io.read_dat import read_dat
from .quality_control import quality_control
from .tests import cuct, snht, wtest
from .utils import format_date, r_rle, r_round, unsufix


CLIMATOL_VERSION = "4.5-0"


class _DualLogger:
    """Write console messages simultaneously to stdout (if verb) and optional log file."""

    def __init__(self, log_path: Optional[str], verb: bool) -> None:
        self.verb = verb
        self._fh = open(log_path, 'w', encoding='utf-8') if log_path else None

    def write(self, msg: str = '', end: str = '\n') -> None:
        text = f"{msg}{end}"
        if self.verb:
            print(msg, end=end)
        if self._fh is not None:
            self._fh.write(text)

    def close(self) -> None:
        if self._fh is not None:
            self._fh.close()
            self._fh = None


def _normalize_str_arg(val: Union[str, Sequence[str]]) -> str:
    if isinstance(val, (list, tuple)):
        return str(val[0])
    return str(val)


def _normalize_num_seq(val: Union[float, int, Sequence[float]], length: int, pad_val: float) -> List[float]:
    if isinstance(val, (int, float, np.number)):
        seq = [float(val)]
    else:
        seq = [float(v) for v in val]
    if len(seq) < length:
        if length == 2:
            return [seq[0], seq[0]]
        return [float(pad_val)] * (length - len(seq)) + seq
    return seq[:length]


def _normalize_int_seq(val: Union[int, Sequence[int]], length: int, pad_val: int) -> List[int]:
    if isinstance(val, (int, np.integer)):
        seq = [int(val)]
    else:
        seq = [int(v) for v in val]
    if len(seq) < length:
        return [int(pad_val)] * (length - len(seq)) + seq
    return seq[:length]


def _map_hc_method(hc_method: str) -> str:
    m = hc_method.strip()
    mapping = {
        'ward.D2': 'ward',
        'ward.d2': 'ward',
        'ward': 'ward',
        'single': 'single',
        'complete': 'complete',
        'average': 'average',
        'mcquitty': 'weighted',
        'median': 'median',
        'centroid': 'centroid',
    }
    return mapping.get(m, m.lower())


def compute_distances(
    est_c: pd.DataFrame,
    wz: float = 0.001,
    n_threads: int = 1,
    executor: Optional[ThreadPoolExecutor] = None,
) -> np.ndarray:
    """
    Compute 3D inter-station distance matrix in km matching clihomog.R lines 1891-1898.
    """
    ne = len(est_c)
    est_d = np.zeros((ne, ne), dtype=np.float64)
    if ne <= 1:
        return est_d
    X = np.ascontiguousarray(est_c['X'].to_numpy(dtype=np.float64))
    Y = np.ascontiguousarray(est_c['Y'].to_numpy(dtype=np.float64))
    Z = np.ascontiguousarray(est_c['Z'].to_numpy(dtype=np.float64))
    dispatch_parallel(ne, n_threads, executor, compute_distances_chunk, X, Y, Z, float(wz), est_d)
    return est_d


def compute_proximity_matrix(est_d: np.ndarray) -> np.ndarray:
    """
    Compute 1-based proximity index matrix matching R's `t(apply(est.d, 1, order))`.
    """
    return np.argsort(est_d, axis=1, kind='mergesort') + 1


def compute_weights(est_d: np.ndarray, wd: float = 100.0) -> np.ndarray:
    """
    Compute inverse-distance weights `wd^2 / (wd^2 + d^2)` matching clihomog.R lines 1995-2006.
    """
    nei = est_d.shape[0]
    est_w = np.ones((nei, nei), dtype=np.float64)
    compute_weights_kernel(np.ascontiguousarray(est_d, dtype=np.float64), float(wd), est_w)
    return est_w


def estimate_data(
    dat: np.ndarray,
    dat_z: np.ndarray,
    dat_m: np.ndarray,
    dat_s: Optional[np.ndarray],
    dat_na: np.ndarray,
    est_d: np.ndarray,
    est_p: Optional[np.ndarray],
    est_w: Optional[np.ndarray],
    iest: Sequence[int],
    nei: int,
    std: int = 3,
    nref: int = 10,
    refhom: Optional[Sequence[bool]] = None,
    aref: bool = False,
    skip_refhom: bool = True,
    n_threads: int = 1,
    executor: Optional[ThreadPoolExecutor] = None,
    est_p0: Optional[np.ndarray] = None,
    wd: Optional[float] = None,
    track_mindist: bool = True,
    raw_nrefs_i16: bool = False,
    out_dat_e: Optional[np.ndarray] = None,
    out_dat_c: Optional[np.ndarray] = None,
    out_nrefs: Optional[np.ndarray] = None,
    out_mindist: Optional[np.ndarray] = None,
    out_active_frag: Optional[np.ndarray] = None,
    out_oneref: Optional[np.ndarray] = None,
    out_used: Optional[np.ndarray] = None,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, int]:
    """
    Estimate normalized and unnormalized series from nearest neighbor references.
    Returns (dat_e, dat_c, nrefs, mindist, oneref, used, last_nr).
    """
    nd, ne = dat.shape
    dat_e = out_dat_e if out_dat_e is not None else np.full((nd, ne), np.nan, dtype=np.float64, order='F')
    dat_c = out_dat_c if out_dat_c is not None else np.full((nd, ne), np.nan, dtype=np.float64, order='F')
    if out_nrefs is not None:
        nrefs = out_nrefs
    else:
        nrefs = np.zeros((nd, ne), dtype=np.int16, order='F')
    if out_mindist is not None:
        mindist = out_mindist
    elif track_mindist:
        mindist = np.full((nd, ne), np.nan, dtype=np.float64, order='F')
    else:
        mindist = np.empty((1, 1), dtype=np.float64)

    if out_oneref is not None:
        oneref = out_oneref
        oneref.fill(False)
    else:
        oneref = np.zeros((nd, ne), dtype=np.bool_)

    if out_used is not None:
        used = out_used
        used.fill(False)
    else:
        used = np.zeros((ne, ne), dtype=np.bool_)

    if refhom is None:
        refhom_arr = np.zeros(ne, dtype=np.bool_)
    else:
        refhom_arr = np.ascontiguousarray(refhom, dtype=np.bool_)

    iest0 = np.asarray([int(v) - 1 for v in iest], dtype=np.int64)
    if est_p0 is not None:
        est_p0_c = est_p0 if est_p0.dtype == np.int32 else np.ascontiguousarray(est_p0, dtype=np.int32)
    else:
        assert est_p is not None
        est_p0_c = np.ascontiguousarray(est_p - 1, dtype=np.int32)

    dat_na_b = dat_na if (dat_na.dtype == np.bool_ and (dat_na.flags['F_CONTIGUOUS'] or dat_na.flags['C_CONTIGUOUS'])) else np.ascontiguousarray(dat_na, dtype=np.bool_)
    dat_z_c = dat_z if (dat_z.dtype == np.float64 and (dat_z.flags['F_CONTIGUOUS'] or dat_z.flags['C_CONTIGUOUS'])) else np.ascontiguousarray(dat_z, dtype=np.float64)
    dat_m_c = np.ascontiguousarray(dat_m, dtype=np.float64)
    has_dat_s = dat_s is not None and std == 3
    dat_s_c = np.ascontiguousarray(dat_s, dtype=np.float64) if dat_s is not None else np.empty(0, dtype=np.float64)
    est_d_c = est_d if (est_d.dtype == np.float64 and est_d.flags['C_CONTIGUOUS']) else np.ascontiguousarray(est_d, dtype=np.float64)

    use_wd_inline = est_w is None
    if use_wd_inline:
        wd_val = float(wd) if wd is not None else 0.0
        wd2 = wd_val * wd_val if wd_val > 0.0 else 0.0
        est_w_c = np.empty((1, 1), dtype=np.float64)
    else:
        wd2 = 0.0
        est_w_c = np.ascontiguousarray(est_w, dtype=np.float64)

    active_frag = out_active_frag if out_active_frag is not None else np.empty((nd, nei), dtype=np.int32)
    dispatch_parallel(nd, n_threads, executor, build_active_frag_chunk, dat_na_b, iest0, int(nei), active_frag)

    if skip_refhom:
        col_indices = np.where(~refhom_arr[:ne])[0].astype(np.int64)
    else:
        col_indices = np.arange(ne, dtype=np.int64)

    last_nr_arr = np.full(ne, -1, dtype=np.int64)
    if col_indices.size > 0:
        dispatch_parallel(
            int(col_indices.size),
            n_threads,
            executor,
            estimate_cols_fast_kernel,
            col_indices,
            dat_z_c,
            dat_m_c,
            dat_s_c,
            bool(has_dat_s),
            active_frag,
            est_p0_c,
            est_d_c,
            est_w_c,
            float(wd2),
            bool(use_wd_inline),
            iest0,
            refhom_arr,
            int(std),
            int(nref),
            bool(aref),
            bool(track_mindist),
            dat_e,
            dat_c,
            nrefs,
            mindist,
            oneref,
            used,
            last_nr_arr,
        )

    valid_nr = last_nr_arr[last_nr_arr >= 0]
    last_nr = int(valid_nr[-1]) if valid_nr.size > 0 else 0

    if not raw_nrefs_i16:
        nrefs_out = np.where(nrefs > 0, nrefs.astype(np.float64), np.nan)
        return dat_e, dat_c, nrefs_out, mindist, oneref, used, last_nr
    return dat_e, dat_c, nrefs, mindist, oneref, used, last_nr


def split_series(
    dat: np.ndarray,
    est_c: pd.DataFrame,
    est_i: pd.DataFrame,
    iest: List[int],
    nsp: List[int],
    kp: int,
    i: int,
    dat_m: np.ndarray,
    dat_s: Optional[np.ndarray],
    nd: int,
    mindat: int,
    std: int,
    check_zero_mean: bool = True,
    verb: bool = True,
    log_fn: Optional[Any] = None,
) -> Tuple[np.ndarray, pd.DataFrame, List[int], List[int], np.ndarray, Optional[np.ndarray], int]:
    """
    Split series column `i` (0-based) at 1-based breakpoint `kp`.
    Matches clihomog.R lines 2420-2460.
    """
    def _log(msg: str = '') -> None:
        if log_fn is not None:
            log_fn(msg)
        elif verb:
            print(msg)

    nn = 0
    kp_idx = kp - 1
    nd1 = int(np.sum(~np.isnan(dat[:kp_idx, i])))
    nd2 = int(np.sum(~np.isnan(dat[kp_idx:, i])))

    if check_zero_mean and nd1 < mindat and nd2 < mindat:
        raise ValueError(
            f"Both fragments have less than {mindat} data. Please, remove this series\n"
            "from the input files or decrease the mindat parameter."
        )

    deleted = 0
    if check_zero_mean and std == 2:
        md1 = float(np.nanmean(dat[:kp_idx, i])) if nd1 > 0 else 0.0
        md2 = float(np.nanmean(dat[kp_idx:, i])) if nd2 > 0 else 0.0
    else:
        md1 = md2 = 1.0

    if nd1 < mindat:
        dat[:kp_idx, i] = np.nan
        deleted += 1
        _log(f" Fragment with less than {mindat} data DELETED")
    elif nd2 < mindat:
        dat[kp_idx:, i] = np.nan
        deleted += 1
        _log(f" Fragment with less than {mindat} data DELETED")

    if check_zero_mean and deleted == 0:
        if md1 == 0.0:
            dat[:kp_idx, i] = np.nan
            deleted += 1
            _log(" Fragment with zero mean DELETED")
        elif md2 == 0.0:
            dat[kp_idx:, i] = np.nan
            deleted += 1
            _log(" Fragment with zero mean DELETED")

    if deleted == 0:
        nn = 1
        orig_1based = iest[i]
        orig_0based = orig_1based - 1
        iest.append(orig_1based)
        nsp[orig_0based] += 1

        new_dat = np.empty((nd, dat.shape[1] + 1), dtype=np.float64, order='F')
        new_dat[:, :-1] = dat
        new_dat[:kp_idx, -1] = dat[:kp_idx, i]
        new_dat[kp_idx:, -1] = np.nan
        new_dat[:kp_idx, i] = np.nan
        dat = new_dat

        new_row = est_i.iloc[[orig_0based]].copy()
        suffix = f"-{1 + nsp[orig_0based]}"
        new_row['Code'] = f"{est_i.iloc[orig_0based]['Code']}{suffix}"
        new_row['Name'] = f"{est_i.iloc[orig_0based]['Name']}{suffix}"
        est_c = pd.concat([est_c, new_row], ignore_index=True)

        dat_m = np.append(dat_m, dat_m[i])
        if std == 3 and dat_s is not None:
            dat_s = np.append(dat_s, dat_s[i])

    return dat, est_c, iest, nsp, dat_m, dat_s, nn


def _normalize_matrix(dat_d: np.ndarray, dat_m: np.ndarray, dat_s: Optional[np.ndarray], std: int) -> np.ndarray:
    if std == 1:
        return dat_d - dat_m[None, :]
    if std == 2:
        return dat_d / dat_m[None, :]
    if std == 3:
        assert dat_s is not None
        return (dat_d - dat_m[None, :]) / dat_s[None, :]
    return dat_d.copy()


def homogen(
    varcli: str,
    anyi: int,
    anyf: int,
    test: str = 'snht',
    nref: Optional[Union[int, Sequence[int]]] = None,
    std: Optional[int] = None,
    swa: Optional[int] = None,
    ndec: int = 1,
    niqd: Union[float, Sequence[float]] = (5.0, 6.0, 3.0),
    dz_max: Union[float, Sequence[float]] = 0.01,
    dz_min: Optional[Union[float, Sequence[float]]] = None,
    cumc: Optional[float] = None,
    wd: Optional[Union[float, Sequence[float]]] = None,
    inht: Union[float, Sequence[float]] = 25.0,
    sts: int = 5,
    tol: float = 0.02,
    maxdif: Optional[float] = None,
    maxite: int = 999,
    force: bool = False,
    wz: float = 0.001,
    mindat: Optional[int] = None,
    onlyQC: bool = False,
    annual: str = 'mean',
    x: Optional[Union[np.ndarray, pd.DatetimeIndex, Sequence[Any]]] = None,
    ini: Optional[str] = None,
    na_strings: Union[str, Sequence[str]] = 'NA',
    vmin: Optional[float] = None,
    vmax: Optional[float] = None,
    hc_method: str = 'ward.D2',
    nclust: int = 300,
    cutlev: Optional[float] = None,
    grdcol: str = '#666666',
    mapcol: str = '#666666',
    expl: bool = False,
    metad: bool = False,
    sufbrk: str = 'm',
    tinc: Optional[str] = None,
    tz: str = 'utc',
    rlemin: Optional[float] = None,
    rlemax: Optional[float] = None,
    cex: float = 1.1,
    uni: Optional[str] = None,
    raway: float = 2.0,
    graphics: bool = True,
    verb: bool = True,
    logf: bool = True,
    snht1: Optional[float] = None,
    snht2: Optional[float] = None,
    gp: Optional[int] = None,
    n_threads: int = 1,
    working_dir: Optional[str] = None,
) -> Optional[Dict[str, Any]]:
    """
    Automatic homogenization of climate series (exact R climatol 4.5-0 replica).
    """
    n_threads = max(1, int(n_threads))
    if n_threads > 1:
        warmup_kernels()

    original_dir = os.getcwd()
    if working_dir:
        os.chdir(working_dir)

    logger: Optional[_DualLogger] = None
    executor: Optional[ThreadPoolExecutor] = None

    try:
        # Deprecated parameters compatibility (R lines 1297-1312)
        if snht1 is not None:
            inht = snht1
        if snht2 is not None:
            inht = [float(inht[0] if isinstance(inht, (list, tuple)) else inht), float(snht2)]
        if snht1 is not None or snht2 is not None:
            if verb:
                print("Please, note that parameters snht1 and snht2 are deprecated.\nUse inht in future applications of Climatol.")
        if gp is not None:
            graphics = True
            if gp == 0:
                graphics = False
            elif gp == 1:
                onlyQC = True
            elif gp == 4:
                annual = 'sum'
            if verb:
                print("Please, note that parameter gp is deprecated.")

        if onlyQC and not graphics:
            graphics = True

        annual = _normalize_str_arg(annual).lower()
        if annual == 'total':
            annual = 'sum'
        if annual not in ('mean', 'sum'):
            raise ValueError(f"annual must be 'mean', 'sum', or 'total', got {annual!r}")

        if test.lower() == 'cuct':
            inhtest = 'CucT'
            test = 'cuct'
        else:
            inhtest = 'SNHT'
            test = 'snht'

        if std is not None:
            std = int(std)
            if std < 1:
                if verb:
                    print("Warning: std lower than 1 has been forced to 1")
                std = 1
            elif std > 3:
                if verb:
                    print("Warning: std greater than 3 has been forced to 3")
                std = 3

        if nref is None:
            nref_list = [10, 10, 2 if cumc is not None else 4]
        else:
            nref_list = _normalize_int_seq(nref, 3, 10)

        if wd is None:
            wd_list = [0.0, 0.0, 10.0 if cumc is not None else 100.0]
        else:
            wd_list = _normalize_num_seq(wd, 3, 0.0)

        if maxdif is None:
            maxdif = 10.0 ** (-ndec) / 2.0

        if expl or metad:
            inht_list = [0.0, 0.0]
        else:
            inht_list = _normalize_num_seq(inht, 2, 25.0)

        dz_max_seq = [float(dz_max)] if isinstance(dz_max, (int, float, np.number)) else [float(v) for v in dz_max]
        if dz_min is None:
            dz_min_seq = [-v for v in dz_max_seq]
        elif isinstance(dz_min, (int, float, np.number)):
            dz_min_seq = [-abs(float(dz_min))]
        else:
            dz_min_seq = [-abs(float(v)) for v in dz_min]

        fbas = f"{varcli}_{anyi}-{anyf}"
        log_path = f"{fbas}.txt" if logf else None
        logger = _DualLogger(log_path, verb=verb)
        log = logger.write

        time_start = datetime.now()
        log(f"\nHOMOGEN() APPLICATION OUTPUT  (From Python's pyclimatol {CLIMATOL_VERSION})")
        log(f"\n=========== Homogenization of {varcli}, {anyi}-{anyf}. ({time_start.strftime('%a %b %d %H:%M:%S %Y')})")
        log(
            f"\n Parameters: varcli={varcli}, anyi={anyi}, anyf={anyf}, test={test}, "
            f"nref={' '.join(map(str, nref_list))}, std={std}, swa={swa}, ndec={ndec}, "
            f"niqd={' '.join(map(str, niqd))}, dz.max={' '.join(map(str, dz_max_seq))}, "
            f"dz.min={' '.join(map(str, dz_min_seq))}, wd={' '.join(map(str, wd_list))}, "
            f"inht={' '.join(map(str, inht_list))}, sts={sts}, tol={tol}, maxdif={maxdif}, "
            f"maxite={maxite}, force={force}, wz={wz}, mindat={mindat}, onlyQC={onlyQC}, "
            f"expl={expl}, metad={metad}, n_threads={n_threads}\n"
        )

        outdel = not expl
        if expl:
            nref_list[2] = nref_list[0]

        if sum(dz_max_seq) > 1.0:
            dz_maxw: Optional[float] = min(dz_max_seq)
            dz_maxd: float = max(dz_max_seq)
            dz_minw: Optional[float] = max(dz_min_seq)
            dz_mind: float = min(dz_min_seq)
        else:
            dz_maxw = None
            dz_maxd = np.inf
            dz_minw = None
            dz_mind = -np.inf
        if len(dz_max_seq) == 1:
            dz_maxw = None
        if len(dz_min_seq) == 1:
            dz_minw = None

        if n_threads > 1:
            executor = ThreadPoolExecutor(max_workers=n_threads)

        # 1. Read input data
        data = read_dat(
            varcli,
            anyi,
            anyf,
            x=x,
            ini=ini,
            tinc=tinc,
            na_strings=na_strings,
            tz=tz,
            n_threads=n_threads,
            executor=executor,
            verb=False,
        )
        log(f"Data matrix: {data['nd']} data x {data['ne']} stations")
        est_c: pd.DataFrame = data['est_c'].copy()
        dat: np.ndarray = np.asfortranarray(data['dat'], dtype=np.float64)
        na: int = int(data['na'])
        nd: int = int(data['nd'])
        ne: int = int(data['ne'])
        x_vec: pd.DatetimeIndex = data['x']
        nm: int = int(data['nm'])
        ini_val = data['ini']
        tinc = data['tinc']
        del data
        dat_o: Optional[np.ndarray] = None if (not graphics and nd * ne > 10_000_000) else dat.copy()

        if nm < 1:
            if not onlyQC and not metad and not expl and not force and cumc is None:
                raise ValueError(
                    "These series seem to be daily or sub-daily. Their direct homogenization\n"
                    "  is not recommended. Please, use dd2m() and homogenize the monthly\n"
                    "  series first or set force=TRUE to avoid this message."
                )
        elif nm not in (1, 2, 3, 4, 6, 12):
            raise ValueError(
                f"Calculated no. of data per year and station: nm={nm}. "
                "Complete years of monthly or seasonal data are required (1, 2, 3, 4, 6, 12)."
            )

        if mindat is None:
            if nm <= 0:
                mindat = int(nd / na / 4)
            else:
                mindat = max(5, nm)

        z_counts = np.sum(~np.isnan(dat), axis=0)
        zk = np.where(z_counts < mindat)[0]
        if zk.size > 0:
            log(str(pd.DataFrame({'No. of data': z_counts[zk], 'Code': est_c.iloc[zk]['Code'], 'Name': est_c.iloc[zk]['Name']})))
            raise ValueError(f"Series have less than {mindat} data. Remove them and run homogen() again.")

        # 2. Daily precipitation accumulation pre-processing (cumc)
        cumA: List[np.ndarray] = []
        cumB: List[np.ndarray] = []
        cumv: List[np.ndarray] = []
        if cumc is not None:
            has_cum = False
            for j in range(ne):
                idx = np.where(dat[:, j] == cumc)[0]
                if idx.size > 0:
                    has_cum = True
                if idx.size == 0:
                    cumA.append(np.empty(0, dtype=np.int64))
                    cumB.append(np.empty(0, dtype=np.int64))
                else:
                    zdif = np.diff(idx) > 1
                    cA = idx[np.concatenate(([True], zdif))]
                    cB = idx[np.concatenate((zdif, [True]))]
                    cumA.append(cA)
                    cumB.append(cB + 1)
            if not has_cum:
                log(f"\n There are no data coded as cumc = {cumc} . Nothing done.")
                return None
            dat[dat == cumc] = np.nan
            for j in range(ne):
                if cumB[j].size > 0:
                    vals = dat[cumB[j], j].copy()
                    dat[cumB[j], j] = np.nan
                    cumv.append(vals)
                else:
                    cumv.append(np.empty(0, dtype=np.float64))

        nsy = np.zeros(na, dtype=int)
        if swa is None:
            if nm > 0:
                swa = 5 * nm
            else:
                yr_vals = x_vec.year.to_numpy()
                _, counts = np.unique(yr_vals, return_counts=True)
                c_vals, c_freqs = np.unique(counts, return_counts=True)
                swa = int(c_vals[np.argmax(c_freqs)])
        if swa > nd / 4:
            swa = int(math.ceil(nd / 4))

        # 3. Initial Quality Control
        dat, qc_info = quality_control(
            dat,
            est_c=est_c,
            x=x_vec,
            niqd=niqd,
            vmin=vmin,
            vmax=vmax,
            rlemin=rlemin,
            rlemax=rlemax,
            nm=nm,
            metad=metad,
            onlyQC=onlyQC,
            std=std,
            tinc=tinc,
            tz=tz,
            graphics=graphics,
            n_threads=n_threads,
            executor=executor,
            verb=verb,
            log_fn=log,
        )
        std = int(qc_info['std'])
        vmin = qc_info['vmin']
        rlemin = qc_info['rlemin']
        deld = int(qc_info['deld'])
        out_rows: List[Dict[str, Any]] = list(qc_info['out_rows'])

        numdat = np.sum(~np.isnan(dat), axis=1)
        if int(np.min(numdat)) == 0:
            zz = np.where(numdat == 0)[0]
            raise ValueError(
                f"{zz.size} time steps between {format_date(x_vec[zz[0]], tinc, tz)} and "
                f"{format_date(x_vec[zz[-1]], tinc, tz)} have missing data in all stations!"
            )

        dat_q = np.array(dat, dtype=np.float64, order='F', copy=True)
        nei = ne
        est_i = est_c.copy()
        nsp = [0] * nei
        iest = list(range(1, ne + 1))
        outan: Optional[np.ndarray] = np.full((nd, ne), np.nan, dtype=np.float64) if graphics else None

        # 4. Clustering & Initial Correlogram (computed only when graphics=True, matching clihomog.R L1698-1842)
        corm: Optional[np.ndarray] = None
        ct: Optional[np.ndarray] = None
        hc_tree: Optional[np.ndarray] = None
        cutlev_used: Optional[float] = None
        splc: Optional[np.ndarray] = None
        est_d_clust: Optional[np.ndarray] = None

        if graphics and ne > 2:
            if ne > nclust:
                rng = np.random.default_rng(42)
                splc = np.sort(rng.choice(ne, size=nclust, replace=False))
                nec = nclust
            else:
                splc = np.arange(ne, dtype=np.int64)
                nec = ne

            est_d_clust = compute_distances(est_c.iloc[splc].reset_index(drop=True), wz=wz, n_threads=n_threads, executor=executor)
            difd = np.ascontiguousarray(np.diff(dat[:, splc], axis=0), dtype=np.float64)
            corm = np.empty((nec, nec), dtype=np.float64)
            mc = np.zeros((nec, nec), dtype=np.int64)
            dispatch_parallel(nec, n_threads, executor, pairwise_diff_corr_chunk_kernel, difd, corm, mc)
            # Match R lines 1760-1764: diagonal mc[i,i]=0 in R, then corm[mc<10] <- NA,
            # EXCEPT R fills diagonal of corm with 1 before cor() so diagonal mc=0 becomes NA before mean imputation!
            np.fill_diagonal(mc, 0)
            corm[mc < 10] = np.nan
            corm_imp = corm.copy()
            corm_mean = float(np.nanmean(corm_imp)) if not np.all(np.isnan(corm_imp)) else 0.0
            corm_imp[np.isnan(corm_imp)] = corm_mean

            dism = pdist(corm_imp, metric='euclidean')
            dism[np.isnan(dism)] = 1.0
            hc_tree = linkage(dism, method=_map_hc_method(hc_method))

            if cutlev is None:
                cutlev_used = float(np.mean(hc_tree[:, 2]) + np.std(hc_tree[:, 2], ddof=1))
            else:
                cutlev_used = float(cutlev)

            ct = fcluster(hc_tree, t=cutlev_used, criterion='distance')
            while len(np.unique(ct)) >= 10:
                cutlev_used += 0.1
                ct = fcluster(hc_tree, t=cutlev_used, criterion='distance')

            nc = len(np.unique(ct))
            if nc > 1 and ne <= nclust:
                log("\n-------------------------------------------")
                log(f"Stations in the {nc} clusters:\n")
                for c_id in sorted(np.unique(ct)):
                    members = " ".join(str(int(splc[idx] + 1)) for idx in np.where(ct == c_id)[0])
                    log(f"$`{c_id}`\n[1] {members}\n")
                log("---------------------------------------------")

        # 5. onlyQC exit path (R lines 1844-1873)
        if onlyQC:
            if graphics:
                from .graphics import generate_pdf
                generate_pdf(
                    fbas=fbas,
                    dat_o=dat_o,
                    dat_q=dat_q,
                    dah=dat_q,
                    dat=dat,
                    sanom=np.empty((1, 1), dtype=np.float64),
                    nrefs=np.empty((1, 1), dtype=np.float64),
                    mindist=np.empty((1, 1), dtype=np.float64),
                    rmse=np.empty(0, dtype=np.float64),
                    snht_final=np.empty(0, dtype=np.float64),
                    tVx_final=np.empty(0, dtype=np.float64),
                    kpx_w_final=np.empty(0, dtype=np.int64),
                    kpx_g_final=np.empty(0, dtype=np.int64),
                    est_c=est_c,
                    est_i=est_i,
                    iest=iest,
                    nsp=nsp,
                    nsy=nsy,
                    x=x_vec,
                    nd=nd,
                    na=na,
                    nei=nei,
                    ne=ne,
                    nm=nm,
                    std=std,
                    ndec=ndec,
                    varcli=varcli,
                    anyi=anyi,
                    anyf=anyf,
                    inht=inht_list,
                    inhtest=inhtest,
                    annual=annual,
                    uni=uni,
                    qc_info=qc_info,
                    corm=corm,
                    est_d_clust=est_d_clust,
                    hc_tree=hc_tree,
                    cutlev=cutlev_used,
                    ct=ct,
                    splc=splc,
                    swa=swa,
                    wd=wd_list,
                    nref=nref_list,
                    metad=metad,
                    cumc=cumc,
                    nclust=nclust,
                    grdcol=grdcol,
                    mapcol=mapcol,
                    cex=cex,
                    only_qc=True,
                    expl=expl,
                    verb=verb,
                    n_threads=n_threads,
                    executor=executor,
                )
            if deld > 0:
                from .tools import outrename
                fori = f"{varcli}-ori_{anyi}-{anyf}"
                shutil.move(f"{fbas}.dat", f"{fori}.dat")
                with open(f"{fbas}.dat", 'w', encoding='utf-8') as fh:
                    flat = dat.flatten(order='F')
                    ncol = 12 if nm > 0 else 10
                    for k in range(0, flat.size, ncol):
                        row = flat[k:k + ncol]
                        fh.write(" ".join('NA' if np.isnan(v) else str(v) for v in row) + "\n")
                shutil.move(f"{fbas}.est", f"{fori}.est")
                with open(f"{fbas}.est", 'w', encoding='utf-8') as fh:
                    for idx_row in range(len(est_c)):
                        r = est_c.iloc[idx_row]
                        fh.write(f'{r["X"]} {r["Y"]} {r["Z"]:g} "{r["Code"]}" "{r["Name"]}"\n')
                logger.close()
                logger = None
                outrename(varcli, anyi, anyf, 'QC', verb=verb)
            return {'corm': corm, 'ct': ct} if ct is not None else None

        # 6. Distance and proximity rank matrices (R lines 1884-1909)
        log("Computing inter-station distances ..." + "".join(f"  {i}" for i in range(1, ne)))
        refhom = [str(c).startswith('*') for c in est_c['Code']]
        est_d = compute_distances(est_c, wz=wz, n_threads=n_threads, executor=executor)
        if raway > 1.0 and ne > 1:
            ref_arr = np.ascontiguousarray(refhom, dtype=np.bool_)
            n_t = int(np.sum(ref_arr))
            n_f = ne - n_t
            if n_t > 0 and n_f > 0:
                total_non_zr = n_t * n_t + n_f * n_f
                row_offsets = np.empty(ne, dtype=np.int64)
                acc = 0
                for idx_r in range(ne):
                    row_offsets[idx_r] = acc
                    acc += n_t if ref_arr[idx_r] else n_f
                buf = np.empty(total_non_zr, dtype=np.float64)
                dispatch_parallel(ne, n_threads, executor, fill_non_zr_chunk_kernel, est_d, ref_arr, row_offsets, buf)
                mid = total_non_zr // 2
                if total_non_zr % 2 == 1:
                    mdist = float(np.partition(buf, mid)[mid])
                else:
                    part = np.partition(buf, (mid - 1, mid))
                    mdist = 0.5 * float(part[mid - 1] + part[mid])
                del buf, row_offsets
                if mdist < 10.0:
                    mdist = 10.0
                dispatch_parallel(ne, n_threads, executor, apply_raway_chunk_kernel, est_d, ref_arr, float(mdist), float(raway))
        est_p0 = np.empty((nei, nei), dtype=np.int32)
        dispatch_parallel(nei, n_threads, executor, compute_proximity_chunk_kernel, est_d, est_p0)

        # 7. Initial means and std devs ONCE before stages (R lines 1911-1917)
        dat_m = np.nanmean(dat, axis=0)
        if std == 2 and float(np.min(dat_m)) == 0.0:
            pos_m = dat_m[dat_m > 0.0]
            if pos_m.size > 0:
                dat_m[dat_m == 0.0] = float(np.min(pos_m))
        dat_s: Optional[np.ndarray] = np.nanstd(dat, axis=0, ddof=1) if std == 3 else None

        # 8. Metadata split mode (metad=True, R lines 1919-1973)
        if metad:
            log("\nSplitting the series following the metadata file...:")
            fichbrk = f"{varcli}_{anyi}-{anyf}_brk.csv" if sufbrk == '' else f"{varcli}-{sufbrk}_{anyi}-{anyf}_brk.csv"
            brk_df = pd.read_csv(fichbrk, dtype=str)
            nn_meta = 0
            if len(brk_df) < 1:
                log("No break-points in the metadata file.")
            else:
                x_dates_str = [format_date(dt, tinc=tinc, tz=tz) for dt in x_vec]
                date_to_idx = {d: idx for idx, d in enumerate(x_dates_str)}
                ne_orig = dat.shape[1]
                cur_codes = est_c['Code'].astype(str).tolist()
                code_to_col: Dict[str, int] = {}
                for idx_c, code_str in enumerate(cur_codes):
                    if code_str not in code_to_col:
                        code_to_col[code_str] = idx_c

                pending_cols: List[np.ndarray] = []
                pending_orig_idx: List[int] = []
                pending_new_codes: List[str] = []
                pending_new_names: List[str] = []
                pending_dat_m: List[float] = []
                pending_dat_s: List[float] = []

                for kb in range(len(brk_df)):
                    b_code = str(brk_df.iloc[kb, 0])
                    b_date = str(brk_df.iloc[kb, 1]).strip()
                    i_idx = code_to_col.get(b_code)
                    if i_idx is None:
                        log(f"\nCode {b_code} not found in station list; break skipped")
                        continue

                    if b_date in date_to_idx:
                        kp = date_to_idx[b_date] + 1
                    else:
                        b_ts = pd.Timestamp(b_date)
                        gt = np.where(x_vec > b_ts)[0]
                        kp = int(gt[0] + 1) if gt.size > 0 else 1

                    b_date_fmt = x_dates_str[kp - 1]
                    log(f"\n{cur_codes[i_idx]}({i_idx + 1}) breaks at {b_date_fmt}")
                    if kp > 1 and nm > 0:
                        yr_b = int(b_date_fmt[:4])
                        if 0 <= (yr_b - anyi) < na:
                            nsy[yr_b - anyi] += 1

                    # Batched split_series(..., check_zero_mean=False) avoiding N matrix reallocations
                    col_view = dat[:, i_idx] if i_idx < ne_orig else pending_cols[i_idx - ne_orig]
                    kp_idx = kp - 1
                    nd1 = int(np.sum(~np.isnan(col_view[:kp_idx])))
                    nd2 = int(np.sum(~np.isnan(col_view[kp_idx:])))
                    if nd1 < mindat:
                        col_view[:kp_idx] = np.nan
                        log(f" Fragment with less than {mindat} data DELETED")
                    elif nd2 < mindat:
                        col_view[kp_idx:] = np.nan
                        log(f" Fragment with less than {mindat} data DELETED")
                    else:
                        orig_1based = iest[i_idx]
                        orig_0based = orig_1based - 1
                        iest.append(orig_1based)
                        nsp[orig_0based] += 1

                        new_col = np.full(nd, np.nan, dtype=np.float64)
                        new_col[:kp_idx] = col_view[:kp_idx]
                        col_view[:kp_idx] = np.nan
                        pending_cols.append(new_col)

                        suffix = f"-{1 + nsp[orig_0based]}"
                        orig_row = est_i.iloc[orig_0based]
                        new_code = f"{orig_row['Code']}{suffix}"
                        new_name = f"{orig_row['Name']}{suffix}"
                        new_col_idx = ne_orig + len(pending_cols) - 1
                        cur_codes.append(new_code)
                        if new_code not in code_to_col:
                            code_to_col[new_code] = new_col_idx

                        pending_orig_idx.append(orig_0based)
                        pending_new_codes.append(new_code)
                        pending_new_names.append(new_name)
                        src_m = dat_m[i_idx] if i_idx < ne_orig else pending_dat_m[i_idx - ne_orig]
                        pending_dat_m.append(float(src_m))
                        if std == 3 and dat_s is not None:
                            src_s = dat_s[i_idx] if i_idx < ne_orig else pending_dat_s[i_idx - ne_orig]
                            pending_dat_s.append(float(src_s))
                        nn_meta += 1

                if pending_cols:
                    new_dat = np.empty((nd, ne_orig + len(pending_cols)), dtype=np.float64, order='F')
                    new_dat[:, :ne_orig] = dat
                    for k_p, col_p in enumerate(pending_cols):
                        new_dat[:, ne_orig + k_p] = col_p
                    dat = new_dat
                    pending_cols.clear()

                    ext_est = est_i.iloc[pending_orig_idx].copy()
                    ext_est['Code'] = pending_new_codes
                    ext_est['Name'] = pending_new_names
                    est_c = pd.concat([est_c, ext_est], ignore_index=True)

                    dat_m = np.concatenate([dat_m, np.asarray(pending_dat_m, dtype=np.float64)])
                    if std == 3 and dat_s is not None:
                        dat_s = np.concatenate([dat_s, np.asarray(pending_dat_s, dtype=np.float64)])

                ne = dat.shape[1]
                log(f"\n Update number of series: {ne - nn_meta} + {nn_meta} = {ne}\n")
                refhom = [str(c).startswith('*') for c in est_c['Code']]
            inht_list = [0.0, 0.0]

        # 9. Three-stage homogenization loop (R lines 1974-2501)
        delout: List[float] = []
        breakpoints: List[Dict[str, Any]] = []
        split_plots: List[Dict[str, Any]] = []
        stage_hist_tvx: Dict[int, np.ndarray] = {}
        stages_executed: List[Dict[str, Any]] = []
        wbrconv = False

        # Placeholders populated inside loop
        dat_d = dat
        dat_c = dat
        dat_na = np.isnan(dat_d)
        sanom = np.empty((1, 1), dtype=np.float64)
        nrefs = np.empty((1, 1), dtype=np.int16)
        mindist = np.empty((1, 1), dtype=np.float64)
        wd_cur = 100.0
        dates_str = [format_date(dt, tinc=tinc, tz=tz) for dt in x_vec]

        for ks in (1, 2, 3):
            inh = 0.0
            if ks < 3:
                inh = inht_list[ks - 1]
                if inh == 0.0:
                    continue

            if cumc is None:
                if ks == 1:
                    log(f"\n\n========== STAGE 1 ({inhtest} on overlapping temporal windows) ===========")
                elif ks == 2:
                    log(f"\n\n========== STAGE 2 ({inhtest} on the whole series) =======================")
                else:
                    log("\n\n========== STAGE 3 (Final calculation of all missing data) ==========")
            else:
                log(f"\n====== Disaggregating daily precipitation accumulations (coded as {cumc})")

            if ks == 1:
                cwm = True
            elif ks == 2:
                cwm = (inht_list[0] == 0.0) or (wd_list[1] != wd_list[0])
            else:
                cwm = wd_list[2] != wd_list[1]

            wd_cur = float(wd_list[ks - 1])
            if cwm and wd_cur > 0.0:
                log("Computing inter-station weights... (done)")

            aref = (ks == 3)
            nrefk = nref_list[ks - 1]
            stages_executed.append({
                'ks': ks,
                'inh': float(inh),
                'wd': float(wd_cur),
                'nref': int(nrefk),
                'draw_splits_summary': bool(ks == 2 or (ks < 3 and inh < 1.0)),
            })

            while True:  # repeat until no series split (or once for stage 3)
                ne = dat.shape[1]
                if len(refhom) < ne:
                    refhom.extend([False] * (ne - len(refhom)))

                dat_d = np.array(dat, dtype=np.float64, order='F', copy=True)
                dat_na = np.isnan(dat_d)
                numdat_step = np.sum(~dat_na, axis=1)
                if int(np.min(numdat_step)) == 0:
                    zz = np.where(numdat_step == 0)[0]
                    raise ValueError(
                        f"There are terms with NO DATA at {dates_str[zz[0]]}! "
                        "Shorten the study period, add series, or be more tolerant to outliers."
                    )

                dat_z = np.empty((nd, ne), dtype=np.float64, order='F')
                if std == 1:
                    np.subtract(dat_d, dat_m[None, :], out=dat_z)
                elif std == 2:
                    np.divide(dat_d, dat_m[None, :], out=dat_z)
                elif std == 3:
                    assert dat_s is not None
                    np.subtract(dat_d, dat_m[None, :], out=dat_z)
                    np.divide(dat_z, dat_s[None, :], out=dat_z)
                else:
                    np.copyto(dat_z, dat_d)

                dat_e = np.full((nd, ne), np.nan, dtype=np.float64, order='F')
                dat_c = np.full((nd, ne), np.nan, dtype=np.float64, order='F')
                nrefs = np.zeros((nd, ne), dtype=np.int16, order='F')
                mindist = np.full((nd, ne), np.nan, dtype=np.float64, order='F') if graphics else np.empty((1, 1), dtype=np.float64)
                active_frag = np.empty((nd, nei), dtype=np.int32)
                oneref = np.zeros((nd, ne), dtype=np.bool_)
                oneref_step = np.zeros((nd, ne), dtype=np.bool_)
                used = np.zeros((ne, ne), dtype=np.bool_)
                sanom = np.full((nd, ne), np.nan, dtype=np.float64, order='F')
                col_maxdiff = np.empty(ne, dtype=np.float64)

                ite = 0
                if expl or not outdel:
                    log("\n Calculation of missing data")
                elif cumc is None:
                    log("\n Calculation of missing data with outlier removal")
                    log("(Suggested data replacements are provisional)")
                if cumc is None and ks == 3:
                    if outdel:
                        log("\n The following lines will have one of these formats:")
                        log("  Station(rank) Date: Observed -> Suggested (Anomaly, in std. devs.)")
                        log("  Iteration Max_data_difference (Station_code)")
                    else:
                        log("Iteration Max_data_difference (Station_code)")

                maxddif0 = 99999.0
                last_nr = 0
                ref_mask_ne = np.asarray(refhom[:ne], dtype=bool)
                active_cols_ne = np.where(~ref_mask_ne)[0].astype(np.int64)
                all_cols_ne = np.arange(ne, dtype=np.int64)
                dat_na_b = np.asfortranarray(dat_na, dtype=np.bool_)
                est_codes = est_c['Code'].astype(str).tolist()

                while True:  # inner estimation convergence loop
                    ite += 1
                    dat_e, dat_c, nrefs, mindist, oneref_step, used, last_nr = estimate_data(
                        dat_d,
                        dat_z,
                        dat_m,
                        dat_s,
                        dat_na_b,
                        est_d,
                        None,
                        None,
                        iest,
                        nei,
                        std=std,
                        nref=nrefk,
                        refhom=refhom,
                        aref=False,
                        skip_refhom=True,
                        n_threads=n_threads,
                        executor=executor,
                        est_p0=est_p0,
                        wd=wd_cur,
                        track_mindist=graphics,
                        raw_nrefs_i16=True,
                        out_dat_e=dat_e,
                        out_dat_c=dat_c,
                        out_nrefs=nrefs,
                        out_mindist=mindist,
                        out_active_frag=active_frag,
                        out_oneref=oneref_step,
                        out_used=used,
                    )
                    # Accumulate oneref flags (R sets TRUE on existing matrix without resetting inside ite)
                    oneref |= oneref_step

                    n_nan = int(np.sum(np.isnan(dat_e[:, active_cols_ne]))) if active_cols_ne.size > 0 else 0
                    if n_nan > 0:
                        log(f"{n_nan} NaN's in dat.e ! (changing them to NA's...)")

                    # Daily precipitation disaggregation (cumc != None)
                    if cumc is not None:
                        for ke in range(ne):
                            for j_c in range(cumv[ke].size):
                                val_acc = cumv[ke][j_c]
                                if np.isnan(val_acc):
                                    if j_c + 1 < cumv[ke].size and cumA[ke][j_c + 1] == cumB[ke][j_c] + 1:
                                        cumA[ke][j_c + 1] = cumA[ke][j_c]
                                    continue
                                a_idx, b_idx = int(cumA[ke][j_c]), int(cumB[ke][j_c])
                                seg = dat_c[a_idx:b_idx + 1, ke]
                                sumc = float(np.sum(seg))
                                if sumc == 0.0:
                                    dat[a_idx:b_idx + 1, ke] = 0.0
                                    dat[b_idx, ke] = val_acc
                                    continue
                                zc = seg * (val_acc / sumc)
                                zk_max = int(np.argmax(zc))
                                zc = r_round(zc, ndec)
                                zd = val_acc - float(np.sum(zc))
                                if zd != 0.0:
                                    zc[zk_max] += zd
                                dat[a_idx:b_idx + 1, ke] = zc
                        fcum = f"{varcli}-cum_{anyi}-{anyf}"
                        shutil.move(f"{fbas}.dat", f"{fcum}.dat")
                        with open(f"{fbas}.dat", 'w', encoding='utf-8') as fh:
                            flat = dat.flatten(order='F')
                            for k in range(0, flat.size, 10):
                                fh.write(" ".join('NA' if np.isnan(v) else str(v) for v in flat[k:k + 10]) + "\n")
                        shutil.move(f"{fbas}.est", f"{fcum}.est")
                        with open(f"{fbas}.est", 'w', encoding='utf-8') as fh:
                            for idx_row in range(len(est_c)):
                                r = est_c.iloc[idx_row]
                                fh.write(f'{r["X"]} {r["Y"]} {r["Z"]:g} "{r["Code"]}" "{r["Name"]}"\n')
                        if graphics:
                            from .graphics import generate_pdf
                            generate_pdf(
                                fbas=fbas, dat_o=dat_o, dat_q=dat_q, dah=dat_q, dat=dat,
                                sanom=np.empty((1, 1), dtype=np.float64),
                                nrefs=np.empty((1, 1), dtype=np.float64),
                                mindist=np.empty((1, 1), dtype=np.float64),
                                rmse=np.empty(0, dtype=np.float64),
                                snht_final=np.empty(0, dtype=np.float64),
                                tVx_final=np.empty(0, dtype=np.float64),
                                kpx_w_final=np.empty(0, dtype=np.int64),
                                kpx_g_final=np.empty(0, dtype=np.int64),
                                est_c=est_c, est_i=est_i, iest=iest, nsp=nsp, nsy=nsy,
                                x=x_vec, nd=nd, na=na, nei=nei, ne=ne, nm=nm, std=std, ndec=ndec,
                                varcli=varcli, anyi=anyi, anyf=anyf, inht=inht_list, inhtest=inhtest,
                                annual=annual, uni=uni, qc_info=qc_info, corm=corm,
                                est_d_clust=est_d_clust, hc_tree=hc_tree, cutlev=cutlev_used,
                                ct=ct, splc=splc, swa=swa, wd=wd_list, nref=nref_list,
                                metad=metad, cumc=cumc, nclust=nclust, grdcol=grdcol,
                                mapcol=mapcol, cex=cex, only_qc=True, expl=expl, verb=verb,
                                n_threads=n_threads, executor=executor,
                            )
                        return {'dat': dat, 'est_c': est_c}

                    # Anomalies and standardization (parallel over non-trusted active columns)
                    if active_cols_ne.size > 0:
                        dispatch_parallel(
                            int(active_cols_ne.size),
                            n_threads,
                            executor,
                            compute_sanom_chunk_kernel,
                            active_cols_ne,
                            dat_z,
                            dat_e,
                            dat_na_b,
                            sanom,
                        )

                    # Spatial outlier removal (only once across whole run in R 4.5-0!)
                    if outdel:
                        outdel = False
                        if sum(dz_max_seq) <= 1.0:
                            z_vec = sanom[~np.isnan(sanom)]
                            if z_vec.size > 0:
                                p_hi = 1.0 - dz_max_seq[0] / 100.0
                                p_whi = 1.0 - dz_max_seq[0] / 10.0
                                p_lo = dz_max_seq[0] / 100.0
                                p_wlo = dz_max_seq[0] / 10.0
                                dz_maxd = float(np.quantile(z_vec, p_hi, method='linear'))
                                dz_maxw = float(np.quantile(z_vec, p_whi, method='linear'))
                                dz_mind = float(np.quantile(z_vec, p_lo, method='linear'))
                                dz_minw = float(np.quantile(z_vec, p_wlo, method='linear'))
                            dz_max_seq = [99.0]

                        with np.errstate(invalid='ignore'):
                            elim = (sanom < dz_mind) | (sanom > dz_maxd)
                        elim[np.isnan(sanom)] = False
                        for idx_r, is_tr in enumerate(refhom[:ne]):
                            if is_tr:
                                elim[:, idx_r] = False

                        if int(np.sum(elim)) > 0:
                            for i_col in range(ne):
                                rows_e = np.where(elim[:, i_col])[0]
                                for j_row in rows_e:
                                    orig_st = iest[i_col] - 1
                                    if outan is not None:
                                        outan[j_row, orig_st] = sanom[j_row, i_col]
                                    do_val = float(dat_d[j_row, i_col])
                                    dc_val = float(dat_c[j_row, i_col])
                                    sa_val = float(sanom[j_row, i_col])
                                    msg = (
                                        f"{est_codes[i_col]}({i_col + 1}) {dates_str[j_row]}: "
                                        f"{do_val} -> {r_round(dc_val, ndec)} ({r_round(sa_val, 2)})"
                                    )
                                    if oneref[j_row, i_col] and nrefk > 1:
                                        msg += " Only 1 reference! (Unchanged)"
                                        elim[j_row, i_col] = False
                                    else:
                                        out_rows.append({
                                            'Code': est_codes[orig_st],
                                            'Date': dates_str[j_row],
                                            'Observed': r_round(do_val, ndec),
                                            'Estimated': r_round(dc_val, ndec),
                                            'Anomaly': r_round(sa_val, 2),
                                            'Deleted': 1,
                                        })
                                        delout.append(sa_val)
                                    log(msg)
                            dat[elim] = np.nan
                            dat_na[elim] = True
                            dat_na_b = np.asfortranarray(dat_na, dtype=np.bool_)
                            maxddif0 = 99999.0
                        elif not aref:
                            log("(No detected outliers)")

                    # Suspect values (Stage 3 only)
                    if ks == 3 and not expl and (dz_maxw is not None or dz_minw is not None):
                        with np.errstate(invalid='ignore'):
                            cond_lo = (sanom < dz_minw) & (sanom >= dz_mind) if dz_minw is not None else np.zeros_like(sanom, dtype=bool)
                            cond_hi = (sanom > dz_maxw) & (sanom <= dz_maxd) if dz_maxw is not None else np.zeros_like(sanom, dtype=bool)
                            susp = cond_lo | cond_hi
                        susp[np.isnan(sanom)] = False
                        for idx_r, is_tr in enumerate(refhom[:ne]):
                            if is_tr:
                                susp[:, idx_r] = False
                        if int(np.sum(susp)) > 0:
                            for i_col in range(ne):
                                rows_s = np.where(susp[:, i_col])[0]
                                for j_row in rows_s:
                                    if oneref[j_row, i_col] and nrefk > 1:
                                        susp[j_row, i_col] = False
                                    else:
                                        orig_st = iest[i_col] - 1
                                        out_rows.append({
                                            'Code': est_codes[orig_st],
                                            'Date': dates_str[j_row],
                                            'Observed': r_round(float(dat_d[j_row, i_col]), ndec),
                                            'Estimated': r_round(float(dat_c[j_row, i_col]), ndec),
                                            'Anomaly': r_round(float(sanom[j_row, i_col]), 2),
                                            'Deleted': 0,
                                        })

                    # Missing data filling + maxdiff tracking in-place (eliminates dat_d0 and ddif)
                    dispatch_parallel(
                        ne,
                        n_threads,
                        executor,
                        fill_and_maxdiff_chunk_kernel,
                        dat_d,
                        dat_c,
                        dat_na_b,
                        bool(ite > 1),
                        col_maxdiff,
                    )
                    if ite > 1:
                        kmaxest = int(np.argmax(col_maxdiff))
                        maxddif = float(col_maxdiff[kmaxest])
                        if maxddif < 0.0:
                            maxddif = 0.0
                    else:
                        maxddif = 0.0
                        kmaxest = 0

                    # Update dat_m, dat_s, dat_z from filled dat_d in parallel (R lines 2251-2258)
                    dat_s_buf = dat_s if dat_s is not None else np.empty(0, dtype=np.float64)
                    dispatch_parallel(
                        ne,
                        n_threads,
                        executor,
                        update_stats_and_norm_chunk_kernel,
                        dat_d,
                        int(std),
                        dat_m,
                        dat_s_buf,
                        bool(std == 3 and dat_s is not None),
                        dat_z,
                    )

                    if not aref:
                        break
                    if ite > 1:
                        log(f"{ite} {r_round(maxddif, ndec + 2)} ({est_codes[kmaxest]})")
                        if maxddif > maxddif0:
                            log("Data convergence broken\n")
                            wbrconv = True
                            break
                        if maxddif <= maxdif:
                            log("Prescribed convergence reached\n")
                            break
                        if ite == maxite:
                            log(f"\n Average calculation skipped after {ite} iterations")
                            break
                        maxddif0 = maxddif

                # Stage 3: Last series readjustment with self-correction (R lines 2284-2352)
                if aref:
                    log("Last series readjustment (please, be patient...)")
                    dat_e, dat_c, nrefs, mindist, oneref_readj, used, last_nr = estimate_data(
                        dat_d,
                        dat_z,
                        dat_m,
                        dat_s,
                        dat_na_b,
                        est_d,
                        None,
                        None,
                        iest,
                        nei,
                        std=std,
                        nref=nrefk,
                        refhom=refhom,
                        aref=True,
                        skip_refhom=False,
                        n_threads=n_threads,
                        executor=executor,
                        est_p0=est_p0,
                        wd=wd_cur,
                        track_mindist=graphics,
                        raw_nrefs_i16=True,
                        out_dat_e=dat_e,
                        out_dat_c=dat_c,
                        out_nrefs=nrefs,
                        out_mindist=mindist,
                        out_active_frag=active_frag,
                        out_oneref=oneref_step,
                        out_used=used,
                    )
                    oneref |= oneref_readj
                    dispatch_parallel(
                        ne,
                        n_threads,
                        executor,
                        fill_and_maxdiff_chunk_kernel,
                        dat_d,
                        dat_c,
                        dat_na_b,
                        False,
                        col_maxdiff,
                    )
                    if vmax is not None:
                        dat_d[dat_d > vmax] = vmax
                    if vmin is not None:
                        dat_d[dat_d < vmin] = vmin
                    dat_s_buf = dat_s if dat_s is not None else np.empty(0, dtype=np.float64)
                    dispatch_parallel(
                        ne,
                        n_threads,
                        executor,
                        update_stats_and_norm_chunk_kernel,
                        dat_d,
                        int(std),
                        dat_m,
                        dat_s_buf,
                        bool(std == 3 and dat_s is not None),
                        dat_z,
                    )

                # Recalculate final anomalies BEFORE shift detection (R lines 2354-2358)
                sanom_cols = all_cols_ne if aref else active_cols_ne
                if sanom_cols.size > 0:
                    dispatch_parallel(
                        int(sanom_cols.size),
                        n_threads,
                        executor,
                        compute_sanom_chunk_kernel,
                        sanom_cols,
                        dat_z,
                        dat_e,
                        dat_na_b,
                        sanom,
                    )

                if ks > 2:
                    break

                # Shift detection (binary split)
                nn = 0
                splt = np.zeros(ne, dtype=np.float64)
                modif = False
                log(f"\n Performing shift analysis on the {ne} series...")

                y_test = np.array(sanom, dtype=np.float64, order='F', copy=True)
                y_test[nrefs == 0] = np.nan
                for idx_r, is_tr in enumerate(refhom[:ne]):
                    if is_tr:
                        y_test[:, idx_r] = np.nan

                tVx = np.full(ne, np.nan if test == 'cuct' else 0.0, dtype=np.float64)
                kpx = np.zeros(ne, dtype=np.int64)
                if active_cols_ne.size > 0:
                    dispatch_parallel(
                        int(active_cols_ne.size),
                        n_threads,
                        executor,
                        run_tests_cols_chunk_kernel,
                        active_cols_ne,
                        y_test,
                        ks == 1,
                        int(swa),
                        int(sts),
                        test == 'cuct',
                        tVx,
                        kpx,
                    )

                tVxx = float(np.nanmax(tVx)) if not np.all(np.isnan(tVx)) else 0.0
                while tVxx > inh:
                    i_brk = int(np.nanargmax(tVx))
                    used_mask = used[i_brk, :ne]
                    n_used = int(np.sum(used_mask))
                    if n_used > 0 and float(np.max(splt[used_mask])) > tVxx * (1.0 + tol * min(last_nr, n_used)):
                        break

                    kp = int(kpx[i_brk])
                    if kp <= 0:
                        tVx[i_brk] = 0.0
                        tVxx = float(np.nanmax(tVx))
                        continue

                    if bool(oneref[kp - 1, i_brk]) and nrefk > 1:
                        tVx[i_brk] = -1.0
                        tVxx = float(np.nanmax(tVx))
                        continue

                    b_date = dates_str[kp - 1]
                    b_score = float(tVx[i_brk])
                    log(f"\n {est_c.iloc[i_brk]['Code']}({i_brk + 1}) breaks at {b_date} ({b_score:.1f})")
                    breakpoints.append({
                        'Code': str(est_c.iloc[iest[i_brk] - 1]['Code']),
                        'Date': b_date,
                        'SNHT': float(r_round(b_score, 1)),
                    })

                    if graphics:
                        nr_col = nrefs[:, i_brk]
                        split_plots.append({
                            'stage': ks,
                            'sanom': sanom[:, i_brk].copy(),
                            'nrefs': np.where(nr_col > 0, nr_col.astype(np.float64), np.nan),
                            'mindist': mindist[:, i_brk].copy(),
                            'kp': kp,
                            'score': math.floor(tVxx),
                            'title': f"{varcli}   {i_brk + 1} ({est_c.iloc[i_brk]['Code']})\n{est_c.iloc[i_brk]['Name']}",
                        })

                    yr_brk = int(b_date[:4]) - anyi
                    if 0 <= yr_brk < na:
                        nsy[yr_brk] += 1

                    dat, est_c, iest, nsp, dat_m, dat_s, nn_new = split_series(
                        dat, est_c, est_i, iest, nsp, kp, i_brk, dat_m, dat_s, nd, mindat, std, verb=verb, log_fn=log
                    )
                    nn += nn_new
                    modif = True
                    splt[i_brk] = tVx[i_brk]
                    tVx[i_brk] = 0.0
                    tVxx = float(np.nanmax(tVx))

                if nn > 0:
                    ne_new = dat.shape[1]
                    log(f"\n Update number of series: {ne} + {nn} = {ne_new}")
                    ne = ne_new
                    refhom.extend([False] * nn)

                if not nn and not modif:
                    stage_hist_tvx[ks] = tVx.copy()
                    oneref_cols = np.where(tVx < 0.0)[0]
                    if oneref_cols.size > 0:
                        log("Series that could break but had only one reference:")
                        log(" ".join(f'"{est_c.iloc[c]["Code"]}"' for c in oneref_cols))
                    break

        # 10. Final calculations (R lines 2503-2673)
        ne = dat.shape[1]
        iest0 = np.asarray([v - 1 for v in iest], dtype=np.int64)
        rmse_raw = np.empty(ne, dtype=np.float64)
        dispatch_parallel(ne, n_threads, executor, compute_rmse_chunk_kernel, dat_c, dat_q, dat_na_b, iest0, rmse_raw)

        tVx_final = np.zeros(ne, dtype=np.float64)
        kpx_w_final = np.zeros(ne, dtype=np.int64)
        inhx_raw = np.zeros(ne, dtype=np.float64)
        kpx_g_final = np.zeros(ne, dtype=np.int64)

        dispatch_parallel(ne, n_threads, executor, run_tests_chunk_kernel, sanom, True, int(swa), int(sts), test == 'cuct', tVx_final, kpx_w_final)
        dispatch_parallel(ne, n_threads, executor, run_tests_chunk_kernel, sanom, False, int(swa), int(sts), test == 'cuct', inhx_raw, kpx_g_final)
        inhx = r_round(inhx_raw, 1)

        dah = r_round(dat_d, ndec)
        pod = np.floor(100.0 * (nd - np.sum(dat_na, axis=0)) / nd).astype(int)

        # Free large intermediate buffers before disk serialization
        del est_d, est_p0, dat_z, dat_e, dat_c, active_frag, used, oneref, oneref_step, dat_d, dat_na_b, dat_na
        if not graphics:
            del dat_q, mindist

        if dat_o is None:
            dat_o = read_dat(
                varcli, anyi, anyf, x=x, ini=ini, tinc=tinc, na_strings=na_strings,
                tz=tz, n_threads=n_threads, executor=executor, verb=False,
            )['dat']

        elapsed = datetime.now() - time_start
        if sum(inht_list) > 0:
            log(f"\n======== End of the homogenization process, after {elapsed.total_seconds():.2f} secs")
        else:
            log(f"\n======== End of the missing data infilling process, after {elapsed.total_seconds():.2f} secs")

        def _fmt_r_summary(arr: np.ndarray) -> str:
            valid = arr[np.isfinite(arr)]
            if valid.size == 0:
                return "   Min. 1st Qu.  Median    Mean 3rd Qu.    Max.\n     NA      NA      NA      NA      NA      NA"
            q0, q25, q50, q75, q100 = np.quantile(valid, [0.0, 0.25, 0.50, 0.75, 1.0], method='linear')
            mn = float(np.mean(valid))
            return (
                "   Min. 1st Qu.  Median    Mean 3rd Qu.    Max.\n"
                f"{q0:7.2f} {q25:7.2f} {q50:7.2f} {mn:7.2f} {q75:7.2f} {q100:7.2f}"
            )

        def _fmt_r_tail(arr: np.ndarray, probs: Sequence[float], labels: Sequence[str]) -> str:
            valid = arr[np.isfinite(arr)]
            hdr = " ".join(f"{lb:>6s}" for lb in labels)
            if valid.size == 0:
                vals_s = " ".join(f"{'NA':>6s}" for _ in labels)
            else:
                qs = r_round(np.quantile(valid, probs, method='linear'), 1)
                vals_s = " ".join(f"{float(v):6.1f}" for v in qs)
            return f"{hdr}\n{vals_s}"

        log("\n----------- Final calculations :")
        if inhtest == 'SNHT':
            log("\n SNHT: Standard normal homogeneity test (on anomaly series)")
        else:
            log("\n CucT: Cucconi test (on anomaly series)")
        log(_fmt_r_summary(inhx))

        log("\n RMSE: Root mean squared error of the estimated data")
        log(_fmt_r_summary(rmse_raw))

        mean_rmse = float(np.nanmean(rmse_raw))
        sedec = max(1, 2 - int(math.ceil(math.log10(mean_rmse)))) if mean_rmse > 0.0 else 1
        rmse = r_round(rmse_raw, sedec)

        log("\n POD: Percentage of original data")
        log(_fmt_r_summary(pod.astype(np.float64)))

        est_c = est_c.copy()
        est_c['pod'] = pod.astype(np.float64)
        est_c[test] = inhx
        est_c['rmse'] = rmse
        est_c.index = np.arange(1, ne + 1)

        # Per-station diagnostic table matching R clihomog.R lines 2645-2647
        codes_final = est_c['Code'].astype(str).tolist()
        names_final = est_c['Name'].astype(str).tolist()
        code_w = max(4, max((len(c) for c in codes_final), default=4))
        log(f"\n      {inhtest:>6s}  {'RMSE':>7s}  {'POD':>4s}  {'Code':<{code_w}s}  Name")
        for idx_r in range(ne):
            s_v = "NA" if np.isnan(inhx[idx_r]) else f"{inhx[idx_r]:6.1f}"
            r_v = "NA" if np.isnan(rmse[idx_r]) else f"{rmse[idx_r]:7.{sedec}f}"
            log(f"{idx_r + 1:4d}  {s_v:>6s}  {r_v:>7s}  {int(pod[idx_r]):4d}  {codes_final[idx_r]:<{code_w}s}  {names_final[idx_r]}")

        # Frequency distribution tails of residual anomalies and SNHT (R lines 2648-2656)
        log(f"\nFrequency distribution tails of residual anomalies and {inhtest}\n")
        log("Left tail of standardized anomalies:")
        log(_fmt_r_tail(sanom, (0.001, 0.002, 0.005, 0.01, 0.02, 0.05, 0.1), ("0.1%", "0.2%", "0.5%", "1%", "2%", "5%", "10%")))
        log("Right tail of standardized anomalies:")
        log(_fmt_r_tail(sanom, (0.9, 0.95, 0.98, 0.99, 0.995, 0.998, 0.999), ("90%", "95%", "98%", "99%", "99.5%", "99.8%", "99.9%")))
        log(f"Right tail of {inhtest} on windows of {2 * int(swa)} terms with up to {nref_list[2]} references:")
        log(_fmt_r_tail(tVx_final, (0.9, 0.95, 0.98, 0.99, 0.995, 0.998, 0.999), ("90%", "95%", "98%", "99%", "99.5%", "99.8%", "99.9%")))
        log(f"Right tail of {inhtest} with up to {nref_list[2]} references:")
        log(_fmt_r_tail(inhx, (0.9, 0.95, 0.98, 0.99, 0.995, 0.998, 0.999), ("90%", "95%", "98%", "99%", "99.5%", "99.8%", "99.9%")))

        # Save outputs in native R .rda (RDX3 gzip) format matching clihomog.R lines 2674-2679
        rda_results: Dict[str, Any] = {
            'dat': dat_o,
            'dah': dah,
            'nd': nd,
            'ndec': ndec,
            'uni': uni,
            'est_c': est_c,
            'nei': nei,
            'ne': ne,
            'nm': nm,
            'std': std,
            'x': x_vec,
            'ini': ini_val,
            'iest': iest,
            'nsp': nsp,
            'nsy': nsy,
            'breakpoints': breakpoints,
            'tVx': tVx_final,
            'inhx': inhx,
            'snht': inhx,
            'rmse': rmse,
            'pod': pod,
        }
        if corm is not None and ct is not None:
            rda_results['corm'] = corm
            rda_results['ct'] = ct

        rda_file = f"{fbas}.rda"
        save_homogen_rda(rda_file, rda_results)

        results: Dict[str, Any] = dict(rda_results)
        results['sanom'] = sanom

        # Breakpoints CSV (sorted by Code, Date)
        if not metad:
            brk_file = f"{fbas}_brk.csv"
            brk_out = pd.DataFrame(breakpoints, columns=['Code', 'Date', 'SNHT'])
            if len(brk_out) > 0:
                brk_out = brk_out.sort_values(by=['Code', 'Date'], kind='mergesort')
            brk_out.columns = ['Code', 'Date', inhtest]
            brk_out.to_csv(brk_file, index=False, encoding='utf-8-sig')

        # Outliers CSV (deduplicate, update Estimated from final dah, drop Observed==Estimated, flag reciprocal -1)
        out_file = f"{fbas}_out.csv"
        out_cols = ['Code', 'Date', 'Observed', 'Estimated', 'Anomaly (std.devs.)', 'Deleted']
        if len(out_rows) > 0:
            out_df = pd.DataFrame(out_rows)
            out_df.columns = out_cols
        else:
            out_df = pd.DataFrame(columns=out_cols)

        restore_needed = False
        if len(out_df) > 1:
            out_df = out_df.sort_values(by=['Code', 'Date'], kind='mergesort').reset_index(drop=True)
            keep_mask = np.ones(len(out_df), dtype=bool)
            for k in range(1, len(out_df)):
                if out_df.loc[k - 1, 'Code'] == out_df.loc[k, 'Code'] and out_df.loc[k - 1, 'Date'] == out_df.loc[k, 'Date']:
                    if float(out_df.loc[k - 1, 'Deleted']) > float(out_df.loc[k, 'Deleted']):
                        keep_mask[k] = False
                    else:
                        keep_mask[k - 1] = False
            out_df = out_df.loc[keep_mask].reset_index(drop=True)

        if len(out_df) > 0:
            code_to_ke = {str(c): idx for idx, c in enumerate(est_c['Code'].tolist()[:nei])}
            date_to_kx = {d: idx for idx, d in enumerate(dates_str)}
            for k in range(len(out_df)):
                if float(out_df.loc[k, 'Deleted']) == 0.0:
                    continue
                ke = code_to_ke.get(str(out_df.loc[k, 'Code']))
                kx = date_to_kx.get(str(out_df.loc[k, 'Date']))
                if ke is not None and kx is not None:
                    out_df.loc[k, 'Estimated'] = float(dah[kx, ke])

            eq_mask = (out_df['Observed'] == out_df['Estimated']).fillna(False)
            if eq_mask.any():
                out_df = out_df.loc[~eq_mask].reset_index(drop=True)

            dou = out_df[(out_df['Deleted'] == 1) & out_df['Anomaly (std.devs.)'].notna()]
            dup_dates = dou.loc[dou['Date'].duplicated(keep=False), 'Date'].unique()
            for dt_val in dup_dates:
                sub = dou[dou['Date'] == dt_val]
                anom_vals = sub['Anomaly (std.devs.)'].to_numpy(dtype=np.float64)
                if np.sum(anom_vals > 0.0) == len(sub):
                    continue
                for c_val in sub['Code']:
                    out_df.loc[(out_df['Code'] == c_val) & (out_df['Date'] == dt_val), 'Deleted'] = -1
                restore_needed = True

        out_df.to_csv(out_file, index=False, na_rep='NA', encoding='utf-8-sig')
        if restore_needed:
            from .tools import datrestore
            datrestore(varcli, anyi, anyf, verb=verb, log_fn=log)
            restored_data, _ = load_homogen_data(rda_file)
            results['dah'] = restored_data['dah']

        log("\n----------- Generated output files: -------------------------\n")
        log(f"{fbas}.txt : Text output of the whole process")
        log(f"{fbas}_out.csv : List of corrected outliers")
        if not metad:
            log(f"{fbas}_brk.csv : List of corrected breaks")
        if graphics:
            log(f"{fbas}.pdf : Diagnostic graphics")
        log(f"{fbas}.rda : Homogenization results (native R RDX3 format, compatible with R climatol & pyclimatol)")

        # Stats CSV (convenience summary matching existing pyclimatol output)
        stats_df = pd.DataFrame({
            'X': est_c['X'].to_numpy(),
            'Y': est_c['Y'].to_numpy(),
            'Z': est_c['Z'].to_numpy(),
            'Code': est_c['Code'].to_numpy(),
            'Name': est_c['Name'].to_numpy(),
            inhtest: inhx,
            'RMSE': rmse,
            'POD': pod,
        })
        stats_df.to_csv(f"{fbas}_stats.csv", index=False, encoding='utf-8-sig')

        # 11. Diagnostic PDF graphics
        if graphics:
            from .graphics import generate_pdf
            generate_pdf(
                fbas=fbas,
                dat_o=dat_o,
                dat_q=dat_q,
                dah=dah,
                dat=dat,
                sanom=sanom,
                nrefs=np.where(nrefs > 0, nrefs.astype(np.float64), np.nan),
                mindist=mindist,
                rmse=rmse,
                snht_final=inhx,
                tVx_final=tVx_final,
                kpx_w_final=kpx_w_final,
                kpx_g_final=kpx_g_final,
                est_c=est_c,
                est_i=est_i,
                iest=iest,
                nsp=nsp,
                nsy=nsy,
                x=x_vec,
                nd=nd,
                na=na,
                nei=nei,
                ne=ne,
                nm=nm,
                std=std,
                ndec=ndec,
                varcli=varcli,
                anyi=anyi,
                anyf=anyf,
                inht=inht_list,
                inhtest=inhtest,
                annual=annual,
                uni=uni,
                qc_info=qc_info,
                corm=corm,
                est_d_clust=est_d_clust,
                hc_tree=hc_tree,
                cutlev=cutlev_used,
                ct=ct,
                splc=splc,
                split_plots=split_plots,
                stage_hist_tvx=stage_hist_tvx,
                stages_executed=stages_executed,
                out_df=out_df,
                outan=outan,
                delout=delout,
                breakpoints=breakpoints,
                swa=swa,
                wd=wd_list,
                nref=nref_list,
                metad=metad,
                cumc=cumc,
                nclust=nclust,
                grdcol=grdcol,
                mapcol=mapcol,
                cex=cex,
                only_qc=False,
                expl=expl,
                verb=verb,
                n_threads=n_threads,
                executor=executor,
            )

        if wbrconv:
            log("\nIMPORTANT WARNING! Estimated series averages did not converge!")

        return results

    finally:
        if executor is not None:
            executor.shutdown(wait=True)
        if logger is not None:
            logger.close()
        if working_dir:
            os.chdir(original_dir)
