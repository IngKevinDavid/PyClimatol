"""
pyclimatol/io/read_dat.py - Read Climatol *.est and *.dat input files.

Exact replica of read.dat() in R climatol 4.5-0 (clihomog.R lines 2901-2998).
"""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from datetime import date as dt_date
import io
import math
import mmap
from pathlib import Path
import re
import shlex
from typing import Any, Dict, Optional, Sequence, Union

import numpy as np
import pandas as pd


def _parse_est_line(line: str) -> list[str]:
    """Parse a single *.est whitespace-delimited line honoring quotes (like R read.table)."""
    if "'" not in line and '\\' not in line:
        if '"' not in line:
            return line.split()
        parts = line.split()
        if len(parts) == 5 and '"' not in parts[0] and '"' not in parts[1] and '"' not in parts[2]:
            c = parts[3]
            n = parts[4]
            if len(c) >= 2 and c[0] == '"' and c[-1] == '"' and '"' not in c[1:-1]:
                if len(n) >= 2 and n[0] == '"' and n[-1] == '"' and '"' not in n[1:-1]:
                    return [parts[0], parts[1], parts[2], c[1:-1], n[1:-1]]
    return shlex.split(line, posix=True)


def _to_float_or_nan(token: str, na_set: set[str]) -> float:
    if token in na_set or token.upper() == 'NA':
        return np.nan
    return float(token)


def _parse_pd_chunk(chunk_buf: Any) -> np.ndarray:
    """Parse a single-space-delimited .dat byte buffer using pandas C engine."""
    with io.BytesIO(chunk_buf) as bio:
        df = pd.read_csv(
            bio,
            sep=' ',
            header=None,
            dtype=np.float64,
            na_values=['NA'],
            engine='c',
            memory_map=False,
        )
    return df.to_numpy(dtype=np.float64).ravel()


def _fast_parse_dat_file(
    fichd: str,
    ne: int,
    n_threads: int = 1,
    executor: Optional[ThreadPoolExecutor] = None,
) -> Optional[np.ndarray]:
    """
    Zero-copy mmap + parallel C-engine parser for standard single-space-delimited .dat files.
    Preallocates destination float64 array and frees chunk buffers incrementally to minimize peak RAM.
    """
    fsize = Path(fichd).stat().st_size
    if fsize == 0:
        return None

    with open(fichd, 'rb') as fh:
        with mmap.mmap(fh.fileno(), 0, access=mmap.ACCESS_READ) as mm:
            end = len(mm)
            while end > 0 and mm[end - 1] in (10, 13, 32, 9):
                end -= 1
            if end == 0:
                return None

            first_nl = mm.find(b'\n', 0, end)
            if first_nl == -1:
                return None

            head_sample = mm[:min(end, 4096)]
            if b'\t' in head_sample or b'  ' in head_sample or head_sample.startswith(b' '):
                return None

            first_line = mm[:first_nl]
            n_first = len(first_line.split())
            if n_first == 0:
                return None

            last_nl = mm.rfind(b'\n', 0, end)
            last_line = mm[last_nl + 1:end] if last_nl != -1 else b''
            if last_nl != -1 and len(last_line.split()) != n_first:
                if b'  ' in last_line or b'\t' in last_line:
                    return None
                body_end = last_nl + 1
                tail_bytes: Optional[bytes] = bytes(last_line)
            else:
                body_end = end
                tail_bytes = None

            try:
                workers = min(max(1, int(n_threads)), 32)
                mv = memoryview(mm)
                slices: list[memoryview] = []
                body_mv: Optional[memoryview] = None
                try:
                    if workers > 1 and body_end > 512_000:
                        bounds = [0]
                        for k in range(1, workers):
                            pos = mm.find(b'\n', (body_end * k) // workers, body_end)
                            if pos != -1 and pos + 1 > bounds[-1]:
                                bounds.append(pos + 1)
                        if bounds[-1] < body_end:
                            bounds.append(body_end)

                        slices = [mv[bounds[idx]:bounds[idx + 1]] for idx in range(len(bounds) - 1)]
                        if len(slices) > 1:
                            if executor is not None:
                                parts: list[Optional[np.ndarray]] = list(executor.map(_parse_pd_chunk, slices))
                            else:
                                with ThreadPoolExecutor(max_workers=len(slices)) as local_ex:
                                    parts = list(local_ex.map(_parse_pd_chunk, slices))
                        else:
                            body_mv = mv[:body_end]
                            parts = [_parse_pd_chunk(body_mv)]
                    else:
                        body_mv = mv[:body_end]
                        parts = [_parse_pd_chunk(body_mv)]

                    if tail_bytes is not None:
                        parts.append(_parse_pd_chunk(tail_bytes))
                finally:
                    for s in slices:
                        s.release()
                    slices.clear()
                    if body_mv is not None:
                        body_mv.release()
                    mv.release()

                total_size = sum(p.size for p in parts if p is not None)
                if total_size == 0 or total_size % ne != 0:
                    return None
                if len(parts) == 1 and parts[0] is not None:
                    return parts[0]

                arr = np.empty(total_size, dtype=np.float64)
                offset = 0
                for idx in range(len(parts)):
                    part = parts[idx]
                    parts[idx] = None
                    if part is not None and part.size > 0:
                        arr[offset:offset + part.size] = part
                        offset += part.size
                return arr
            except Exception:
                return None


def read_dat(
    varcli: str,
    anyi: int,
    anyf: int,
    x: Optional[Union[np.ndarray, pd.DatetimeIndex, Sequence[Any]]] = None,
    ini: Optional[str] = None,
    tinc: Optional[str] = None,
    na_strings: Union[str, Sequence[str]] = 'NA',
    tz: str = 'utc',
    n_threads: int = 1,
    executor: Optional[ThreadPoolExecutor] = None,
    verb: bool = True,
) -> Dict[str, Any]:
    """
    Read Climatol *.est and *.dat files.

    Returns dict with keys: est_c, dat, na, nd, ne, nm, x, ini, tinc, acomp.
    """
    if isinstance(na_strings, str):
        na_set = {na_strings, 'NA'}
    elif na_strings is None:
        na_set = {'NA'}
    else:
        na_set = set(str(s) for s in na_strings) | {'NA'}

    fbas = f"{varcli}_{anyi}-{anyf}"
    fiche = f"{fbas}.est"
    fichd = f"{fbas}.dat"

    rows: list[list[Any]] = []
    with open(fiche, 'r', encoding='utf-8') as fh:
        for raw_line in fh:
            line = raw_line.strip()
            if not line:
                continue
            tokens = _parse_est_line(line)
            if len(tokens) < 5:
                # Pad missing Name if trailing field omitted
                if len(tokens) == 4:
                    tokens.append('NA')
                else:
                    raise ValueError(f"Malformed station line in {fiche}: {raw_line!r}")
            x_val = _to_float_or_nan(tokens[0], na_set)
            y_val = _to_float_or_nan(tokens[1], na_set)
            z_val = _to_float_or_nan(tokens[2], na_set)
            code_val = np.nan if tokens[3] in na_set else str(tokens[3])
            name_val = np.nan if tokens[4] in na_set else str(tokens[4])
            rows.append([x_val, y_val, z_val, code_val, name_val])

    est_c = pd.DataFrame(rows, columns=['X', 'Y', 'Z', 'Code', 'Name'])
    est_c['X'] = est_c['X'].astype(np.float64)
    est_c['Y'] = est_c['Y'].astype(np.float64)
    est_c['Z'] = est_c['Z'].astype(np.float64)
    ne = len(est_c)

    if est_c['X'].isna().any() or est_c['Y'].isna().any() or est_c['Code'].isna().any():
        raise ValueError(
            "There are missing coordinates and/or station codes!\n"
            "Please, complete the *.est file and run this function again."
        )

    est_c['Code'] = est_c['Code'].astype(str)

    # Missing elevation -> 99
    knas = est_c['Z'].isna()
    if knas.any():
        if verb:
            print("Warning: Missing elevations are replaced by 99")
        est_c.loc[knas, 'Z'] = 99.0

    # Replace '-' with '_' in station codes
    replaced_codes = est_c['Code'].str.replace('-', '_', regex=False)
    if (replaced_codes != est_c['Code']).any():
        if verb:
            print("Characters '-' in codes have been changed to '_'\n")
        est_c['Code'] = replaced_codes

    # Duplicate codes check
    dups = est_c['Code'].duplicated()
    if dups.any():
        dup_codes = est_c.loc[dups, 'Code'].unique()
        if verb:
            print("Duplicated codes detected:")
            print(est_c.loc[est_c['Code'].isin(dup_codes), ['Code', 'Name']])
        raise ValueError("The station file *.est must contain unique codes.")

    # Missing station names -> Code
    name_nas = est_c['Name'].isna()
    if name_nas.any():
        if verb:
            print("Warning: Missing station names are replaced by their codes")
        est_c.loc[name_nas, 'Name'] = est_c.loc[name_nas, 'Code']
    est_c['Name'] = est_c['Name'].astype(str)

    # Coordinate range validation
    if est_c['X'].abs().max() > 180.0 or est_c['Y'].abs().max() > 90.0:
        raise ValueError(
            "Station coordinates must be in geographic degrees with decimals:\n"
            "-180 to 180 for X (longitude) and -90 to 90 for Y (latitude)"
        )

    # Read .dat data matrix (column-major / Fortran order like R matrix(scan(...), nd, ne))
    arr_vals: Optional[np.ndarray] = None
    if na_set == {'NA'}:
        arr_vals = _fast_parse_dat_file(fichd, ne=ne, n_threads=n_threads, executor=executor)
        if arr_vals is None:
            content = Path(fichd).read_text(encoding='utf-8')
            parsed = np.fromstring(content.replace('NA', 'nan'), sep=' ', dtype=np.float64)
            del content
            if parsed.size > 0 and parsed.size % ne == 0:
                arr_vals = parsed

    if arr_vals is None:
        content = Path(fichd).read_text(encoding='utf-8')
        tokens = content.split()
        del content
        total_vals = len(tokens)
        if ne == 0 or total_vals % ne != 0:
            if verb:
                print(f"{ne} stations read from {fiche}")
                print(f"{total_vals} data read from {fichd}")
            raise ValueError("The length of data is not a multiple of the number of stations!")
        arr_vals = np.empty(total_vals, dtype=np.float64)
        for idx, tok in enumerate(tokens):
            arr_vals[idx] = np.nan if tok in na_set else float(tok)

    total_vals = arr_vals.size
    if ne == 0 or total_vals % ne != 0:
        raise ValueError("The length of data is not a multiple of the number of stations!")

    nd = total_vals // ne
    if verb:
        print(f"Data matrix: {nd} data x {ne} stations")

    dat = arr_vals.reshape((nd, ne), order='F')

    na = anyf - anyi + 1
    if x is not None:
        nm = 0
    else:
        z_ratio = nd / na
        nm = int(math.floor(z_ratio)) if z_ratio >= 1.0 else z_ratio
        if nm > 366:
            nm = -1
        elif nm > 12:
            nm = 0

    ndp = (dt_date(anyf, 12, 31) - dt_date(anyi, 1, 1)).days + 1
    if nm > 0 and nd % nm == 0:
        acomp = True
    elif nd % ndp == 0:
        acomp = True
    else:
        acomp = False

    if tinc is None and nd > ndp:
        if nd / ndp < 2:
            raise ValueError("Inconsistent number of data for the period of study.")
        nh = 24.0 * ndp / nd
        if nh >= 1.0 and abs(24.0 % nh) < 1e-12:
            tinc = f"{int(round(nh))} hours"
        elif abs((nh * 60.0) - math.floor(nh * 60.0)) < 1e-12:
            tinc = f"{int(round(nh * 60.0))} mins"
        else:
            raise ValueError(
                "Your data seem to be sub-daily, but the number of values per day "
                "is not a round number of hours or minutes. Please check."
            )

    if x is None:
        if ini is None:
            ini = f"{anyi}-01-01"
        if nm > 0:
            step_months = int(round(12 / nm))
            x_idx = pd.date_range(start=ini, periods=nd, freq=pd.DateOffset(months=step_months))
        elif nm == 0:
            x_idx = pd.date_range(start=ini, periods=nd, freq='D')
        else:
            m = re.match(r'^\s*(\d+)\s*(hours?|mins?|secs?)\s*$', str(tinc), flags=re.IGNORECASE)
            if not m:
                raise ValueError(f"Unsupported tinc format: {tinc!r}")
            n_step = int(m.group(1))
            unit = m.group(2).lower()
            if unit.startswith('hour'):
                freq = f"{n_step}h"
            elif unit.startswith('min'):
                freq = f"{n_step}min"
            else:
                freq = f"{n_step}s"
            start_ts = pd.Timestamp(ini)
            if start_ts.tzinfo is None and tz:
                start_ts = start_ts.tz_localize(tz)
            x_idx = pd.date_range(start=start_ts, periods=nd, freq=freq)
    else:
        x_idx = pd.DatetimeIndex(x) if not isinstance(x, pd.DatetimeIndex) else x
        ini = x_idx[0]

    if len(x_idx) != nd:
        raise ValueError(
            f"The provided vector x has {len(x_idx)} dates, but there appear to be "
            f"{nd} data per station. Please, fix this inconsistency."
        )

    return {
        'est_c': est_c,
        'dat': dat,
        'na': na,
        'nd': nd,
        'ne': ne,
        'nm': nm,
        'x': x_idx,
        'ini': ini,
        'tinc': tinc,
        'acomp': acomp,
    }
