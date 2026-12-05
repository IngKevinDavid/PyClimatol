"""
pyclimatol/tools.py - Auxiliary data management and QC tools from R climatol 4.5-0:
  - outrename
  - datrestore
  - datsubset
  - QCthresholds
"""

from __future__ import annotations

import math
import os
import pickle
import shutil
from typing import Any, Dict, Optional, Sequence, Union

import numpy as np
import pandas as pd

from .io.rda import load_homogen_data, save_homogen_rda, save_rda
from .io.read_dat import read_dat
from .utils import format_date, r_rle, r_round, unsufix


def outrename(
    varcli: str,
    anyi: int,
    anyf: int,
    suffix: str,
    working_dir: Optional[str] = None,
    verb: bool = True,
) -> None:
    """
    Copy homogenization output files inserting `-suffix` into their names.
    Matches R climatol 4.5-0 outrename() (clihomog.R lines 2785-2799).
    """
    original_dir = os.getcwd()
    if working_dir:
        os.chdir(working_dir)
    try:
        fbn = f"{varcli}_{anyi}-{anyf}"
        fbn2 = f"{varcli}-{suffix}_{anyi}-{anyf}"
        for ext in ('.txt', '.pdf', '.rda', '.pkl', '_out.csv', '_brk.csv', '_stats.csv'):
            src = f"{fbn}{ext}"
            dst = f"{fbn2}{ext}"
            if os.path.exists(src):
                shutil.copy2(src, dst)
                if verb:
                    print(dst)
    finally:
        if working_dir:
            os.chdir(original_dir)


def datrestore(
    varcli: str,
    anyi: int,
    anyf: int,
    QCout: bool = False,
    working_dir: Optional[str] = None,
    verb: bool = True,
    log_fn: Optional[Any] = None,
) -> None:
    """
    Restore outliers flagged with Deleted < 0 into the homogenized series `dah`.
    Supports native R .rda files (and falls back to legacy .pkl).
    Matches R climatol 4.5-0 datrestore() (clihomog.R lines 2802-2831).
    """
    def _log(msg: str = '') -> None:
        if log_fn is not None:
            log_fn(msg)
        elif verb:
            print(msg)

    original_dir = os.getcwd()
    if working_dir:
        os.chdir(working_dir)
    try:
        fbn = f"{varcli}_{anyi}-{anyf}"
        data, resolved_path = load_homogen_data(fbn)

        out_path = f"{varcli}-QC_{anyi}-{anyf}_out.csv" if QCout else f"{fbn}_out.csv"
        dout = pd.read_csv(out_path)
        if 'Anomaly (std.devs.)' in dout.columns:
            anom_col = 'Anomaly (std.devs.)'
        else:
            anom_col = dout.columns[4]
        del_col = 'Deleted' if 'Deleted' in dout.columns else dout.columns[5]

        dout = dout[dout[anom_col].notna() & (dout[del_col] < 0)].reset_index(drop=True)
        if len(dout) == 0:
            _log("\nNo deleted data to restore!")
            return

        x_vec = pd.DatetimeIndex(data['x']) if not isinstance(data['x'], pd.DatetimeIndex) else data['x']
        dates_str = [format_date(dt) for dt in x_vec]
        date_to_idx = {d: idx for idx, d in enumerate(dates_str)}
        est_c: pd.DataFrame = data['est_c']
        dah: np.ndarray = np.asarray(data['dah'], dtype=np.float64).copy()
        codes_all = est_c['Code'].astype(str).tolist()
        codo_all = list(unsufix(codes_all))

        _log("\nRestoring outliers with Deleted<0 in homogenized series:")
        for k in range(len(dout)):
            code = str(dout.iloc[k, 0])
            dt_str = str(dout.iloc[k, 1])[:10]
            obs_val = float(dout.iloc[k, 2])
            del_val = int(dout.iloc[k, 5])
            i_start = date_to_idx.get(dt_str)
            if i_start is None:
                continue
            i_end = i_start - del_val  # since del_val < 0, length = -del_val
            j2 = [idx for idx, c in enumerate(codo_all) if c == code]
            obs_fmt = f"{int(obs_val)}" if obs_val.is_integer() else f"{obs_val:g}"
            _log(f"{code} {dt_str} : {-del_val} {obs_fmt} restored")
            if j2:
                dah[i_start:i_end, j2] = obs_val

        data['dah'] = dah
        if resolved_path.endswith('.pkl'):
            with open(resolved_path, 'wb') as fh:
                pickle.dump(data, fh, protocol=pickle.HIGHEST_PROTOCOL)
        else:
            save_homogen_rda(resolved_path, data)
        _log(f"Homogenized series updated in the file {resolved_path}")
    finally:
        if working_dir:
            os.chdir(original_dir)


def datsubset(
    varcli: str,
    anyi: int,
    anyf: int,
    anyis: Optional[int] = None,
    anyfs: Optional[int] = None,
    minny: Optional[float] = None,
    codes: Optional[Sequence[str]] = None,
    na_strings: Union[str, Sequence[str]] = 'NA',
    ini: Optional[str] = None,
    n_threads: int = 1,
    working_dir: Optional[str] = None,
    verb: bool = True,
) -> None:
    """
    Subset Climatol input files by subperiod, minimum years with data, or station codes.
    Matches R climatol 4.5-0 datsubset() (clihomog.R lines 940-992).
    """
    original_dir = os.getcwd()
    if working_dir:
        os.chdir(working_dir)
    try:
        if anyis is None:
            anyis = anyi
        if anyfs is None:
            anyfs = anyf

        if anyis == anyi and anyfs == anyf and minny is None and codes is None:
            raise ValueError("No subsetting required!")
        if anyis < anyi:
            raise ValueError("Asked initial selected year before first year of data!")
        if anyfs > anyf:
            raise ValueError("Asked final selected year beyond last year of data!")

        z = read_dat(varcli, anyi, anyf, ini=ini, na_strings=na_strings, n_threads=n_threads, verb=verb)
        est_c: pd.DataFrame = z['est_c'].copy()
        dat: np.ndarray = z['dat']
        na: int = int(z['na'])
        ne: int = int(z['ne'])
        nm: int = int(z['nm'])
        x_idx = pd.DatetimeIndex(z['x']) if not isinstance(z['x'], pd.DatetimeIndex) else z['x']

        nas = anyfs - anyis + 1
        fbas = f"{varcli}_{anyi}-{anyf}"
        fbas2 = f"{varcli}_{anyis}-{anyfs}"
        if fbas == fbas2:
            shutil.move(f"{fbas}.dat", f"{fbas}-ori.dat")
            shutil.move(f"{fbas}.est", f"{fbas}-ori.est")
            if verb:
                print(f"Original files renamed to {fbas}-ori.dat and {fbas}-ori.est")

        if nas < na:
            yrs = x_idx.year.to_numpy()
            sel = (yrs >= anyis) & (yrs <= anyfs)
            dat = dat[sel, :]

        if minny is not None:
            minny_int = max(1, int(round(float(minny))))
            nad = np.sum(~np.isnan(dat), axis=0)
            nyd = (nad / nm) if nm > 0 else np.floor(nad / 365.25)
            sel_st = nyd >= minny_int
            nes = int(np.sum(sel_st))
            if nes == 0:
                raise ValueError(f"No series has >={minny_int} years of data")
            if nes < ne:
                dat = dat[:, sel_st]
                est_c = est_c.loc[sel_st].reset_index(drop=True)

        if codes is not None:
            code_set = [str(c) for c in codes]
            all_codes = est_c['Code'].astype(str).tolist()
            ke = [all_codes.index(c) for c in code_set if c in all_codes]
            if len(ke) == 0:
                raise ValueError("Selected codes does not meet the other requirements")
            dat = dat[:, ke]
            est_c = est_c.iloc[ke].reset_index(drop=True)

        ncl = nm if nm > 0 else 10
        flat = dat.flatten(order='F')
        # Format preserving full R write() precision (.15g) cleanly
        tokens = ['NA' if np.isnan(v) else f"{v:.15g}" for v in flat.tolist()]
        with open(f"{fbas2}.dat", 'w', encoding='utf-8') as fh:
            lines = [" ".join(tokens[k:k + ncl]) for k in range(0, len(tokens), ncl)]
            fh.write("\n".join(lines) + "\n")

        with open(f"{fbas2}.est", 'w', encoding='utf-8') as fh:
            for idx in range(len(est_c)):
                r = est_c.iloc[idx]
                z_str = f"{int(r['Z'])}" if float(r['Z']).is_integer() else f"{r['Z']:.15g}"
                fh.write(f'{r["X"]:.15g} {r["Y"]:.15g} {z_str} "{r["Code"]}" "{r["Name"]}"\n')

        if verb:
            print(f"Subset data written to files {fbas2}.dat and {fbas2}.est")
    finally:
        if working_dir:
            os.chdir(original_dir)


def QCthresholds(
    dat: Union[str, pd.DataFrame],
    ndec: int = 1,
    probs: Sequence[float] = (0.0, 0.001, 0.01, 0.99, 0.999, 1.0),
    minval: Optional[float] = None,
    maxval: Optional[float] = None,
    homog: bool = True,
    verb: bool = True,
    save_path: Optional[str] = 'QCthresholds.rda',
) -> Dict[str, Any]:
    """
    Obtain monthly quantiles for data, first differences, and run lengths.
    Accepts a DataFrame or a path to an .rda (or legacy .pkl) homogenization file.
    Matches R climatol 4.5-0 QCthresholds() (clihomog.R lines 2834-2898).
    """
    if isinstance(dat, pd.DataFrame):
        x_idx = pd.to_datetime(dat.iloc[:, 0])
        codes = [str(c) for c in dat.columns[1:]]
        mat = dat.iloc[:, 1:].to_numpy(dtype=np.float64)
    elif isinstance(dat, str):
        loaded, _ = load_homogen_data(dat)
        nei = int(loaded['nei'])
        codes = [str(c) for c in loaded['est_c']['Code'].iloc[:nei]]
        x_idx = pd.to_datetime(loaded['x'])
        mat = np.asarray(loaded['dah'][:, :nei] if homog else loaded['dat'][:, :nei], dtype=np.float64)
    else:
        raise TypeError("dat must be a DataFrame or path to an .rda/.pkl homogenization file")

    ne = len(codes)
    probs_arr = np.asarray(probs, dtype=np.float64)
    probs2 = probs_arr[probs_arr > 0.5]
    months = x_idx.month.to_numpy()

    thr1 = np.full((probs_arr.size, ne, 12), np.nan, dtype=np.float64)
    for m in range(1, 13):
        m_mask = months == m
        for i in range(ne):
            vals = mat[m_mask, i]
            vals = vals[~np.isnan(vals)]
            if vals.size > 0:
                thr1[:, i, m - 1] = r_round(np.quantile(vals, probs_arr, method='linear'), ndec)

    thr2 = np.full((ne, probs2.size), np.nan, dtype=np.float64)
    adiff = np.abs(np.diff(mat, axis=0))
    for i in range(ne):
        vals = adiff[:, i]
        vals = vals[~np.isnan(vals)]
        if vals.size > 0 and probs2.size > 0:
            thr2[i, :] = r_round(np.quantile(vals, probs2, method='linear'), ndec)

    mat_rle = mat.copy()
    if minval is not None:
        with np.errstate(invalid='ignore'):
            mat_rle[mat_rle < minval] = np.nan
    if maxval is not None:
        with np.errstate(invalid='ignore'):
            mat_rle[mat_rle > maxval] = np.nan

    thr3 = np.full((ne, probs2.size), np.nan, dtype=np.float64)
    for i in range(ne):
        lengths, _ = r_rle(mat_rle[:, i])
        if lengths.size > 0 and probs2.size > 0:
            thr3[i, :] = np.quantile(lengths.astype(np.float64), probs2, method='linear')

    out = {
        'thr1': thr1,
        'thr2': thr2,
        'thr3': thr3,
        'codes': codes,
        'probs': probs_arr,
        'probs2': probs2,
    }

    if save_path:
        if save_path.endswith('.pkl'):
            with open(save_path, 'wb') as fh:
                pickle.dump(out, fh, protocol=pickle.HIGHEST_PROTOCOL)
        else:
            save_rda(save_path, {'thr1': thr1, 'thr2': thr2, 'thr3': thr3})
        if verb:
            print(f"\nThresholds thr1, thr2, thr3 saved into {save_path}")

    return out
