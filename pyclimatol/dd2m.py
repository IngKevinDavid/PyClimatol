"""
pyclimatol/dd2m.py - Convert daily/subdaily series to monthly values.

Exact replica of dd2m() in R climatol 4.5-0 (Rclimatol/R/clihomog.R lines 1098-1151).
"""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import os
from typing import List, Optional, Sequence, Union

import numpy as np
import pandas as pd

from .io.read_dat import read_dat
from ._kernels import dd2m_chunk_kernel, dispatch_parallel, warmup_kernels
from .utils import r_round


def dd2m(
    varcli: str,
    anyi: int,
    anyf: int,
    ndec: int = 1,
    valm: int = 2,
    namax: float = 30.0,
    x: Optional[Union[np.ndarray, pd.DatetimeIndex, Sequence]] = None,
    na_strings: Union[str, Sequence[str]] = 'NA',
    tz: str = 'utc',
    n_threads: int = 1,
    working_dir: Optional[str] = None,
    verb: bool = True,
) -> None:
    """
    Calculate monthly values from daily or subdaily data matching R climatol::dd2m().
    """
    n_threads = max(1, int(n_threads))
    if n_threads > 1:
        warmup_kernels()

    original_dir = os.getcwd()
    if working_dir:
        os.chdir(working_dir)

    executor: Optional[ThreadPoolExecutor] = None
    try:
        if n_threads > 1:
            executor = ThreadPoolExecutor(max_workers=n_threads)

        z = read_dat(varcli, anyi, anyf, x=x, na_strings=na_strings, tz=tz, n_threads=n_threads, executor=executor, verb=verb)
        est_c: pd.DataFrame = z['est_c'].copy()
        dat: np.ndarray = z['dat']
        na: int = int(z['na'])
        ne: int = int(z['ne'])
        x_idx = pd.DatetimeIndex(z['x']) if not isinstance(z['x'], pd.DatetimeIndex) else z['x']
        del z

        if valm < 1 or valm > 5:
            valm = 2
        fun_names = ['sum', 'mean', 'max', 'min', 'std']
        fun_r_names = ['sum', 'mean', 'max', 'min', 'sd']
        fun_r = fun_r_names[valm - 1]

        # R: aggregate(dat[,ie], list(me, anyo), fun, na.rm=TRUE) varies `me` fastest inside `anyo`!
        # Group chronologically by (year, month) -> identical order to R's list(me, anyo)
        years = x_idx.year.to_numpy(dtype=np.int64)
        months = x_idx.month.to_numpy(dtype=np.int64)
        ym_keys = years * 100 + months
        unique_ym = np.unique(ym_keys)
        ndm = na * 12
        if unique_ym.size > ndm:
            unique_ym = unique_ym[:ndm]
        pos_idx = np.searchsorted(unique_ym, ym_keys)
        in_range = (pos_idx < unique_ym.size) & (unique_ym[np.minimum(pos_idx, max(0, unique_ym.size - 1))] == ym_keys)
        row_ids_v = np.ascontiguousarray(pos_idx[in_range], dtype=np.int64)
        dat_v = dat[in_range, :] if not np.all(in_range) else dat
        n_months = int(unique_ym.size)
        zp = np.bincount(row_ids_v, minlength=n_months).astype(np.float64)

        dm = np.full((ndm, ne), np.nan, dtype=np.float64, order='F')
        dispatch_parallel(
            ne,
            n_threads,
            executor,
            dd2m_chunk_kernel,
            dat_v,
            row_ids_v,
            zp,
            n_months,
            int(valm),
            float(namax) / 100.0,
            dm,
        )

        # Remove series with less than 12 monthly values (R lines 1131-1142)
        z_cnt = np.sum(~np.isnan(dm), axis=0)
        zk = np.where(z_cnt < 12)[0]
        if zk.size > 0:
            few_df = pd.DataFrame({
                'No. of data': z_cnt[zk],
                'Code': est_c.iloc[zk]['Code'].to_numpy(),
                'Name': est_c.iloc[zk]['Name'].to_numpy(),
            })
            few_df.to_csv('dd2m-few_data.csv', index=False, encoding='utf-8-sig')
            if verb:
                print("\n\nSeries removed because they have less than 12 monthly data:")
                print(few_df['Code'].tolist())
                print("See them in file dd2m-few_data.csv")
            keep = z_cnt >= 12
            dm = dm[:, keep]
            est_c = est_c.loc[keep].reset_index(drop=True)

        fichsal = f"{varcli}-m_{anyi}-{anyf}.dat"
        fichest = f"{varcli}-m_{anyi}-{anyf}.est"

        dm_rounded = r_round(dm, ndec)
        flat = dm_rounded.flatten(order='F')
        tokens = ['NA' if np.isnan(v) else (f"{v:.{ndec}f}" if ndec > 0 else f"{int(v)}") for v in flat.tolist()]
        with open(fichsal, 'w', encoding='utf-8') as fh:
            lines = [" ".join(tokens[k:k + 12]) for k in range(0, len(tokens), 12)]
            fh.write("\n".join(lines) + "\n")

        with open(fichest, 'w', encoding='utf-8') as fh:
            for idx in range(len(est_c)):
                r = est_c.iloc[idx]
                z_str = f"{int(r['Z'])}" if float(r['Z']).is_integer() else f"{r['Z']}"
                fh.write(f'{r["X"]} {r["Y"]} {z_str} "{r["Code"]}" "{r["Name"]}"\n')

        if verb:
            print(f"\nMonthly {fun_r} values saved to file {fichsal}")
            if namax > 0:
                print(f"(Months with more than {namax} % missing data have also been set to missing)\n")

    finally:
        if executor is not None:
            executor.shutdown(wait=True)
        if working_dir:
            os.chdir(original_dir)
