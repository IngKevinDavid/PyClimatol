"""
pyclimatol/dahstat.py - Extract series or statistics of homogenized data.

Exact replica of dahstat() in R climatol 4.5-0 (Rclimatol/R/clihomog.R lines 706-937).
"""

from __future__ import annotations

import os
import pickle
from typing import Any, List, Optional, Sequence, Union

import numpy as np
import pandas as pd
from scipy import stats

from .utils import format_date, r_round, unsufix


def dahstat(
    varcli: str,
    anyi: int,
    anyf: int,
    anyip: Optional[int] = None,
    anyfp: Optional[int] = None,
    stat: str = 'me',
    ndc: Optional[int] = None,
    vala: int = 2,
    valm: Optional[int] = None,
    cod: Optional[Sequence[str]] = None,
    prob: float = 0.5,
    all_series: bool = False,
    long: bool = False,
    relref: bool = False,
    pernyr: int = 10,
    estcol: Sequence[int] = (0, 1, 3),
    sep: str = ',',
    dec: str = '.',
    working_dir: Optional[str] = None,
    verb: bool = True,
    **kwargs: Any,
) -> Optional[pd.DataFrame]:
    """
    Extract series or statistics of homogenized data matching R climatol::dahstat().
    Accepts `all=True` as keyword alias for `all_series=True`.
    """
    if 'all' in kwargs:
        all_series = bool(kwargs.pop('all'))
    if kwargs:
        raise TypeError(f"Unexpected keyword argument(s): {list(kwargs.keys())}")

    original_dir = os.getcwd()
    if working_dir:
        os.chdir(working_dir)

    try:
        if anyip is None:
            anyip = anyi
        if anyfp is None:
            anyfp = anyf
        if valm is None:
            valm = vala
        if valm == 0:
            valm = 2

        if anyi > anyf:
            raise ValueError("First year of data greater than the last year!")
        if anyip < anyi:
            raise ValueError("Asked initial year before first year of data!")
        if anyfp > anyf:
            raise ValueError("Asked final year beyond last year of data!")

        valid_stats = {'me', 'mdn', 'max', 'min', 'std', 'q', 'tnd', 'series', 'mseries'}
        if stat not in valid_stats:
            raise ValueError(f"Option stat='{stat}' not recognized!")

        if stat == 'q':
            if not np.isscalar(prob):
                raise ValueError("Please, provide a unique probability to calculate quantiles")
            if prob < 0.0 or prob > 1.0:
                raise ValueError("prob must be a value between 0 and 1")

        mes3 = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]
        if all_series:
            long = False

        fbas = f"{varcli}_{anyi}-{anyf}"
        pkl_file = f"{fbas}.pkl"
        if not os.path.exists(pkl_file):
            raise FileNotFoundError(f"Homogenization results file not found: {pkl_file}")

        with open(pkl_file, 'rb') as fh:
            data = pickle.load(fh)

        dah: np.ndarray = np.asarray(data['dah'], dtype=np.float64)
        dat: np.ndarray = np.asarray(data['dat'], dtype=np.float64)
        est_c: pd.DataFrame = data['est_c'].copy().reset_index(drop=True)
        x = data['x']
        nm: int = int(data['nm'])
        nd: int = int(data['nd'])
        nei: int = int(data['nei'])
        ndec: int = int(data.get('ndec', 1))

        # Disregard trusted reference series ('*') unless relref=True (R lines 752-759)
        if not relref:
            kr = est_c['Code'].astype(str).str.startswith('*').to_numpy()
            if np.any(kr):
                n_kr_init = int(np.sum(kr[:nei]))
                est_c = est_c.loc[~kr].reset_index(drop=True)
                dat = dat[:, ~kr[:nei]]
                dah = dah[:, ~kr]
                nei = nei - n_kr_init

        ne = len(est_c)
        if ndc is not None:
            ndec = int(ndc)

        codo = list(unsufix(est_c['Code'].astype(str).tolist()))
        estvar = list(est_c.columns)

        if nm == 1 or stat == 'series':
            vala = 0
        else:
            if nm == 0:
                expected_days = len(pd.date_range(f"{anyi}-01-01", f"{anyf}-12-31", freq='D'))
                if expected_days != nd:
                    raise ValueError("Statistics need complete years to be calculated")
            if vala < 1 or vala > 4:
                vala = 2

        # Period subsetting
        x_dt = pd.DatetimeIndex(x) if not isinstance(x, pd.DatetimeIndex) else x
        if anyip != anyi or anyfp != anyf:
            yy = x_dt.year.to_numpy()
            idx_match = np.where((yy >= anyip) & (yy <= anyfp))[0]
            xk = np.arange(int(idx_match[0]), int(idx_match[-1]) + 1)
        else:
            xk = np.arange(nd)

        # Station selection (R lines 778-799)
        esel = np.ones(ne, dtype=bool)
        if cod is not None:
            cod_list = [str(c) for c in cod]
            esel = np.array([c in cod_list for c in codo], dtype=bool)
        else:
            cod_list = [str(c) for c in est_c['Code'].iloc[:nei]]

        if long:
            # Select longest homogeneous fragment (highest POD) per original station
            lsel = np.ones(ne, dtype=bool)
            for ko in range(nei):
                orig_code = str(est_c['Code'].iloc[ko])
                kest = [idx for idx, c in enumerate(codo) if c == orig_code]
                if len(kest) > 1 and 'pod' in est_c.columns:
                    pods = est_c['pod'].iloc[kest].to_numpy(dtype=np.float64)
                    best_local = int(np.argmax(pods))
                    for pos, k_idx in enumerate(kest):
                        if pos != best_local:
                            lsel[k_idx] = False
            esel = esel & lsel
        elif not all_series and ne > nei:
            esel[nei:] = False

        if not np.any(esel):
            raise ValueError("No station selected! (No output)")

        codo_sel = [c for c, flag in zip(codo, esel) if flag]
        est_c_sel = est_c.loc[esel].reset_index(drop=True)
        dah_sel = dah[np.ix_(xk, esel)]
        dat_sel = dat[np.ix_(xk, esel[:nei])]
        x_sel = x_dt[xk]
        ne_sel = int(np.sum(esel))
        na_sel = anyfp - anyip + 1

        # Mapping from selected fragments back to original columns in dat_sel (R line 803)
        cod_sel_orig = [str(c) for c in est_c['Code'].iloc[:nei][esel[:nei]]]
        # If cod was given and some original station had only non-last fragments selected, map to dat cols
        if all_series or long:
            orig_codes_all = [str(c) for c in est_c['Code'].iloc[:nei]]
            iest_orig = [orig_codes_all.index(c) for c in codo_sel]
            dat_for_flags = dat[np.ix_(xk, iest_orig)]
        else:
            iest_sel = [cod_sel_orig.index(c) for c in codo_sel]
            dat_for_flags = dat_sel[:, iest_sel]

        # 1. stat == 'series'
        if stat == 'series':
            with np.errstate(invalid='ignore'):
                eq = np.abs(dah_sel - dat_for_flags) < 1e-9
            flags = np.where(np.isnan(dat_for_flags), 1, np.where(eq, 0, 2)).astype(int)

            # Order columns by original station index (R line 822-824)
            order_idx = np.argsort(
                [cod_list.index(c) if c in cod_list else 0 for c in codo_sel],
                kind='mergesort',
            )
            dah_ord = dah_sel[:, order_idx]
            flags_ord = flags[:, order_idx]
            cols_ord = [str(est_c_sel['Code'].iloc[k]) for k in order_idx]
            dates_fmt = [format_date(dt) for dt in x_sel]

            df_dah = pd.DataFrame(dah_ord, columns=cols_ord)
            df_dah.insert(0, 'Date', dates_fmt)
            df_flg = pd.DataFrame(flags_ord, columns=cols_ord)
            df_flg.insert(0, 'Date', dates_fmt)

            ard = f"{varcli}_{anyi}-{anyf}_series.csv"
            arf = f"{varcli}_{anyi}-{anyf}_flags.csv"
            df_dah.to_csv(ard, index=False, sep=sep, decimal=dec, na_rep='NA', encoding='utf-8-sig')
            df_flg.to_csv(arf, index=False, sep=sep, decimal=dec, na_rep='NA', encoding='utf-8-sig')

            if verb:
                print(f"\nHomogenized values written to {ard},")
                print(f"with flags in {arf}:")
                print("  0: Observed data")
                print("  1: Missing data (filled in)")
                print("  2: Corrected data")
            return None

        # 2. Daily -> monthly aggregation if nm == 0 (R lines 835-865)
        if nm == 0:
            if verb:
                print("Computing monthly aggregates... ", end="")
            funm = {1: 'sum', 2: 'mean', 3: 'max', 4: 'min'}.get(valm, 'mean')
            ym_keys = x_sel.strftime('%Y-%m')
            df_tmp = pd.DataFrame(dah_sel, columns=range(ne_sel))
            df_tmp['_ym'] = ym_keys
            grouped = df_tmp.groupby('_ym', sort=True)
            if funm == 'sum':
                dm_df = grouped.sum()
            elif funm == 'max':
                dm_df = grouped.max()
            elif funm == 'min':
                dm_df = grouped.min()
            else:
                dm_df = grouped.mean()
            dm = r_round(dm_df.to_numpy(dtype=np.float64), ndec)
            xm = dm_df.index.tolist()
            if verb:
                print("Done.")
            nm = 12
            dah_sel = dm

            if stat == 'mseries':
                order_idx = np.argsort(
                    [cod_list.index(c) if c in cod_list else 0 for c in codo_sel],
                    kind='mergesort',
                )
                dah_ord = dah_sel[:, order_idx]
                cols_ord = [str(est_c_sel['Code'].iloc[k]) for k in order_idx]
                df_m = pd.DataFrame(dah_ord, columns=cols_ord)
                df_m.insert(0, 'Date', xm)
                ard = f"{varcli}_{anyi}-{anyf}_mseries.csv"
                df_m.to_csv(ard, index=False, sep=sep, decimal=dec, na_rep='NA', encoding='utf-8-sig')
                if verb:
                    print(f"\nHomogenized MONTHLY values written to {ard}")
                return None
        elif stat == 'mseries':
            xm = [dt.strftime('%Y-%m') for dt in x_sel]
            order_idx = np.argsort(
                [cod_list.index(c) if c in cod_list else 0 for c in codo_sel],
                kind='mergesort',
            )
            df_m = pd.DataFrame(dah_sel[:, order_idx], columns=[str(est_c_sel['Code'].iloc[k]) for k in order_idx])
            df_m.insert(0, 'Date', xm)
            ard = f"{varcli}_{anyi}-{anyf}_mseries.csv"
            df_m.to_csv(ard, index=False, sep=sep, decimal=dec, na_rep='NA', encoding='utf-8-sig')
            if verb:
                print(f"\nHomogenized MONTHLY values written to {ard}")
            return None

        # 3. Reshape (nm, na_sel, ne_sel) in Fortran order (R line 866)
        dah_cube = dah_sel.reshape((nm, na_sel, ne_sel), order='F')

        if nm > 1:
            if vala == 1:
                aval = np.sum(dah_cube, axis=0)
            elif vala == 3:
                aval = np.max(dah_cube, axis=0)
            elif vala == 4:
                aval = np.min(dah_cube, axis=0)
            else:
                aval = np.mean(dah_cube, axis=0)
            nc = nm + 1
            dah_full = np.empty((nc, na_sel, ne_sel), dtype=np.float64)
            dah_full[:nm, :, :] = dah_cube
            dah_full[nm, :, :] = aval
        else:
            nc = 1
            dah_full = dah_cube

        val = np.full((ne_sel, nc), np.nan, dtype=np.float64)
        pval = np.full((ne_sel, nc), np.nan, dtype=np.float64)

        if stat == 'tnd':
            ndec += 1
            yrs = np.arange(anyip, anyfp + 1, dtype=np.float64)
            for ie in range(ne_sel):
                for ic in range(nc):
                    y_arr = dah_full[ic, :, ie]
                    mask = ~np.isnan(y_arr)
                    if int(np.sum(mask)) >= 3:
                        res = stats.linregress(yrs[mask], y_arr[mask])
                        val[ie, ic] = r_round(res.slope * pernyr, ndec)
                        pval[ie, ic] = r_round(res.pvalue, 3)
        else:
            for ie in range(ne_sel):
                for ic in range(nc):
                    y_arr = dah_full[ic, :, ie]
                    if stat == 'me':
                        val[ie, ic] = r_round(float(np.mean(y_arr)), ndec)
                    elif stat == 'mdn':
                        val[ie, ic] = r_round(float(np.median(y_arr)), ndec)
                    elif stat == 'max':
                        val[ie, ic] = r_round(float(np.max(y_arr)), ndec)
                    elif stat == 'min':
                        val[ie, ic] = r_round(float(np.min(y_arr)), ndec)
                    elif stat == 'std':
                        val[ie, ic] = r_round(float(np.std(y_arr, ddof=1)), ndec)
                    elif stat == 'q':
                        val[ie, ic] = r_round(float(np.quantile(y_arr, prob, method='linear')), ndec)

        if nm == 12:
            period_cols = mes3 + ["Annual"]
        elif nm == 6:
            period_cols = [f"Bim{k}" for k in range(1, 7)] + ["Annual"]
        elif nm == 4:
            period_cols = [f"Qrt{k}" for k in range(1, 5)] + ["Annual"]
        elif nm == 3:
            period_cols = [f"4mn{k}" for k in range(1, 4)] + ["Annual"]
        elif nm == 2:
            period_cols = [f"Sem{k}" for k in range(1, 3)] + ["Annual"]
        elif nm == 1:
            period_cols = ["Annual"]
        else:
            raise ValueError("Number of data per year is none of 1,2,3,4,6,12")

        estcol_names = [estvar[idx] for idx in estcol if 0 <= idx < len(estvar)]
        sort_order = np.argsort(est_c_sel['Code'].astype(str).to_numpy(), kind='mergesort')

        dahs = pd.DataFrame(val, columns=period_cols)
        for pos, cname in enumerate(estcol_names):
            dahs.insert(pos, cname, est_c_sel[cname].to_numpy())
        dahs = dahs.iloc[sort_order].reset_index(drop=True)

        if stat == 'q':
            ars = f"{varcli}_{anyip}-{anyfp}_{stat}{int(round(100 * prob))}.csv"
        else:
            ars = f"{varcli}_{anyip}-{anyfp}_{stat}.csv"
        dahs.to_csv(ars, index=False, sep=sep, decimal=dec, na_rep='NA', encoding='utf-8-sig')

        if verb:
            labels = {
                'me': 'Mean',
                'mdn': 'Median',
                'max': 'Maximum',
                'min': 'Minimum',
                'std': 'Standard deviation',
                'q': f'{prob} prob. quantile',
                'tnd': 'Trend',
            }
            print(f"\n{labels[stat]} values of {varcli} ({anyip}-{anyfp})", end='')
            if stat == 'tnd':
                print(f", expressed in units per {pernyr} years,", end='')
            print(f"\n  written to {ars}")

        if stat == 'tnd':
            pval_df = pd.DataFrame(pval, columns=period_cols)
            for pos, cname in enumerate(estcol_names):
                pval_df.insert(pos, cname, est_c_sel[cname].to_numpy())
            pval_df = pval_df.iloc[sort_order].reset_index(drop=True)
            pval_file = f"{varcli}_{anyip}-{anyfp}_pval.csv"
            pval_df.to_csv(pval_file, index=False, sep=sep, decimal=dec, na_rep='NA', encoding='utf-8-sig')
            if verb:
                print(f"P-values written to {pval_file}")

        return dahs

    finally:
        if working_dir:
            os.chdir(original_dir)
