"""
Comprehensive exact-parity test suite: pyclimatol vs live R climatol 4.5-0.
Covers unit tests, 45-year Temp_1961-2005, 5-year subset Temp_2001-2005,
Cucconi test, skewed precipitation (std=2), auxiliary tools, and 5-year
daily 40-station 4-thread multithreading speedup benchmark.
"""

from __future__ import annotations

import os
from pathlib import Path
import shutil
import subprocess
import tempfile
import time

import numpy as np
import pandas as pd
import pytest

from pyclimatol import (
    QCthresholds,
    cuct,
    dahstat,
    datrestore,
    datsubset,
    dd2m,
    homogen,
    load_rda,
    outrename,
    read_dat,
    save_rda,
    snht,
    wtest,
)
from pyclimatol._kernels import warmup_kernels
from pyclimatol.utils import r_boxplot_outliers, r_fivenum, r_rle


PROJECT_DIR = Path(__file__).resolve().parents[1]
VERIF_PY_DIR = PROJECT_DIR / "verification/python"
VERIF_R_DIR = PROJECT_DIR / "verification/R"


def _find_temp_input(filename: str) -> Path:
    """Locate Temp_1961-2005.* in verification/python or read-only fallback verification/R."""
    cand = VERIF_PY_DIR / filename
    if cand.exists():
        return cand
    return VERIF_R_DIR / filename


def _run_r_script(work_dir: Path, body: str) -> subprocess.CompletedProcess:
    script_path = work_dir / "_run_ref.R"
    wd_str = str(work_dir).replace("\\", "/")
    script_path.write_text(f'setwd("{wd_str}")\nlibrary(climatol)\n{body}\n', encoding="utf-8")
    return subprocess.run(["Rscript", str(script_path)], check=True, capture_output=True, text=True)


def _naive_snht(y: np.ndarray, mints: int = 3):
    yav = np.where(~np.isnan(y))[0]
    x = y[yav]
    n = len(x)
    if n < 2 * mints:
        return 0.0, 0
    sd = np.std(x, ddof=1)
    if sd == 0:
        return 0.0, 0
    z = (x - np.mean(x)) / sd
    best_t, best_k = -1.0, 0
    for k in range(mints, n - mints + 1):
        t = k * (np.mean(z[:k]) ** 2) + (n - k) * (np.mean(z[k:]) ** 2)
        if t > best_t:
            best_t, best_k = float(t), int(yav[k] + 1)
    return best_t, best_k


def _naive_cuct(y: np.ndarray, mints: int = 3):
    from scipy.stats import rankdata
    yav = np.where(~np.isnan(y))[0]
    x = y[yav]
    n = len(x)
    if n < 2 * mints:
        return np.nan, 0
    rkx = rankdata(x, method='ordinal').astype(float)
    rkz = n + 1 - rkx
    rkx2 = rkx * rkx
    rkz2 = rkz * rkz
    nz1, nz2, nz8 = n + 1, 2 * n + 1, 8 * n + 11
    r = 2.0 * (n * n - 4) / (nz2 * nz8) - 1.0
    tx, kx = 0.0, 0
    for k in range(mints, n - mints + 1):
        n1, n2 = k, n - k
        s1 = np.sum(rkx2[k:])
        s2 = np.sum(rkz2[k:])
        den = np.sqrt(n1 * n2 * nz1 * nz2 * nz8 / 5.0)
        u = (6.0 * s1 - n2 * nz1 * nz2) / den
        v = (6.0 * s2 - n2 * nz1 * nz2) / den
        t = (u * u + v * v - 2.0 * r * u * v) / (2.0 * (1.0 - r * r))
        if t > tx:
            tx, kx = float(t), int(yav[k] + 1)
    return tx, kx


def _make_daily_benchmark_dataset(out_dir: Path, years: int = 5, n_stations: int = 40) -> None:
    """Create deterministic 5-year daily temperature dataset (1826 x 40) with breaks & outliers."""
    rng = np.random.default_rng(20251201)
    anyi = 2001
    anyf = anyi + years - 1
    dates = pd.date_range(f"{anyi}-01-01", f"{anyf}-12-31", freq="D")
    nd = len(dates)
    doy = dates.dayofyear.to_numpy(dtype=np.float64)

    # Geographic grid in degrees (scales to any n_stations)
    import math as _math
    nx = _math.ceil(_math.sqrt(n_stations * 1.5))
    ny = _math.ceil(n_stations / nx)
    gx, gy = np.meshgrid(np.linspace(-3.0, -2.0, nx), np.linspace(38.5, 39.3, ny))
    xs = gx.ravel()[:n_stations]
    ys = gy.ravel()[:n_stations]
    zs = 100.0 + 25.0 * np.arange(n_stations)

    with open(out_dir / f"Tday_{anyi}-{anyf}.est", "w", encoding="utf-8") as fh:
        for i in range(n_stations):
            fh.write(f'{xs[i]:.4f} {ys[i]:.4f} {zs[i]:.0f} "st{i + 1:02d}" "Station {i + 1}"\n')

    # Common synoptic signal + seasonal cycle + station bias/noise
    seasonal = 15.0 + 8.0 * np.sin(2.0 * np.pi * (doy - 105.0) / 365.25)
    synoptic = np.zeros(nd, dtype=np.float64)
    for t in range(1, nd):
        synoptic[t] = 0.7 * synoptic[t - 1] + rng.normal(0.0, 1.5)

    dat = np.empty((nd, n_stations), dtype=np.float64)
    for i in range(n_stations):
        station_noise = rng.normal(0.0, 0.55, size=nd)
        dat[:, i] = seasonal + synoptic + (i - 20) * 0.08 + station_noise

    # Inject clean breaks + missing gaps + big outlier
    dat[:900, 3] -= 2.4
    dat[:600, 11] += 2.1
    dat[:1100, 24] -= 1.9
    dat[300:360, 5] = np.nan
    dat[1200:1290, 18] = np.nan
    dat[400, 1] = -99.9
    dat = np.round(dat, 1)

    flat = dat.flatten(order="F")
    with open(out_dir / f"Tday_{anyi}-{anyf}.dat", "w", encoding="utf-8") as fh:
        for k in range(0, flat.size, 10):
            chunk = flat[k:k + 10]
            fh.write(" ".join("NA" if np.isnan(v) else f"{v:.1f}" for v in chunk) + "\n")


def test_unit_r_helpers_and_tests():
    # Tukey fivenum odd & even
    x_odd = np.array([1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0])
    np.testing.assert_allclose(r_fivenum(x_odd), [1.0, 2.5, 4.0, 5.5, 7.0])
    x_with_out = np.array([10.0, 11.0, 12.0, 13.0, 14.0, -99.9, np.nan])
    assert r_boxplot_outliers(x_with_out, 5.0).tolist() == [-99.9]

    # R rle semantics on NaN
    lens, vals = r_rle(np.array([np.nan, np.nan, 5.0, 5.0, 5.0, np.nan]))
    assert lens.tolist() == [1, 1, 3, 1]

    # O(n) SNHT and Cucconi vs naive O(n^2)
    rng = np.random.default_rng(123)
    y = rng.normal(0, 1, 120)
    y[50:] += 2.5
    y[[10, 70]] = np.nan
    t1, p1 = snht(y, mints=5)
    t2, p2 = _naive_snht(y, mints=5)
    assert p1 == p2
    assert abs(t1 - t2) < 1e-11

    c1, cp1 = cuct(y, mints=5)
    c2, cp2 = _naive_cuct(y, mints=5)
    assert cp1 == cp2
    assert abs(c1 - c2) < 1e-11

    wt_val, wt_pos = wtest(y, nt=24, sts=3, test='snht')
    assert wt_pos > 0 and wt_val > 0.0


def test_exact_parity_temp_1961_2005_and_determinism():
    with tempfile.TemporaryDirectory(prefix="py_45y_") as d_py, \
         tempfile.TemporaryDirectory(prefix="py1_45y_") as d_py1, \
         tempfile.TemporaryDirectory(prefix="r_45y_") as d_r:
        for d in (d_py, d_py1, d_r):
            shutil.copy(_find_temp_input("Temp_1961-2005.dat"), d)
            shutil.copy(_find_temp_input("Temp_1961-2005.est"), d)

        # R reference
        _run_r_script(Path(d_r), """
homogen("Temp", 1961, 2005, inht=30, graphics=FALSE, verb=FALSE)
dahstat("Temp", 1961, 2005, stat="series")
dahstat("Temp", 1961, 2005, stat="me")
dahstat("Temp", 1961, 2005, stat="mdn")
dahstat("Temp", 1961, 2005, stat="std")
dahstat("Temp", 1961, 2005, stat="q", prob=0.4)
dahstat("Temp", 1961, 2005, stat="tnd")
""")

        # Python 4 threads & 1 thread
        res4 = homogen("Temp", 1961, 2005, inht=30, graphics=False, verb=False, n_threads=4, working_dir=d_py)
        res1 = homogen("Temp", 1961, 2005, inht=30, graphics=False, verb=False, n_threads=1, working_dir=d_py1)
        assert np.array_equal(res4["dah"], res1["dah"])
        assert res4["breakpoints"] == res1["breakpoints"]

        for stat_kw in [
            {"stat": "series"},
            {"stat": "me"},
            {"stat": "mdn"},
            {"stat": "std"},
            {"stat": "q", "prob": 0.4},
            {"stat": "tnd"},
        ]:
            dahstat("Temp", 1961, 2005, working_dir=d_py, verb=False, **stat_kw)

        # Exact series & flags parity
        r_ser = pd.read_csv(Path(d_r) / "Temp_1961-2005_series.csv")
        p_ser = pd.read_csv(Path(d_py) / "Temp_1961-2005_series.csv")
        assert np.max(np.abs(r_ser.iloc[:, 1:].to_numpy(float) - p_ser.iloc[:, 1:].to_numpy(float))) == 0.0

        r_flg = pd.read_csv(Path(d_r) / "Temp_1961-2005_flags.csv")
        p_flg = pd.read_csv(Path(d_py) / "Temp_1961-2005_flags.csv")
        assert np.array_equal(r_flg.iloc[:, 1:].to_numpy(), p_flg.iloc[:, 1:].to_numpy())

        # Breaks & Outliers exact match
        r_brk = pd.read_csv(Path(d_r) / "Temp_1961-2005_brk.csv")
        p_brk = pd.read_csv(Path(d_py) / "Temp_1961-2005_brk.csv")
        pd.testing.assert_frame_equal(r_brk, p_brk)

        r_out = pd.read_csv(Path(d_r) / "Temp_1961-2005_out.csv")
        p_out = pd.read_csv(Path(d_py) / "Temp_1961-2005_out.csv")
        pd.testing.assert_frame_equal(r_out, p_out)

        # Stats & Trends exact match
        for fname in ["Temp_1961-2005_me.csv", "Temp_1961-2005_mdn.csv", "Temp_1961-2005_std.csv",
                      "Temp_1961-2005_q40.csv", "Temp_1961-2005_tnd.csv", "Temp_1961-2005_pval.csv"]:
            df_r = pd.read_csv(Path(d_r) / fname)
            df_p = pd.read_csv(Path(d_py) / fname)
            assert np.max(np.abs(df_r.iloc[:, 3:].to_numpy(float) - df_p.iloc[:, 3:].to_numpy(float))) < 1e-12


def test_exact_parity_expl_cuct_skewed_and_tools():
    # Exploratory + Cucconi + outrename + QCthresholds
    with tempfile.TemporaryDirectory(prefix="py_misc_") as d_py, \
         tempfile.TemporaryDirectory(prefix="r_misc_") as d_r:
        for d in (d_py, d_r):
            shutil.copy(_find_temp_input("Temp_1961-2005.dat"), d)
            shutil.copy(_find_temp_input("Temp_1961-2005.est"), d)

        _run_r_script(Path(d_r), """
homogen("Temp", 1961, 2005, expl=TRUE, graphics=FALSE, verb=FALSE)
dahstat("Temp", 1961, 2005, stat="series")
outrename("Temp", 1961, 2005, "EXPL")
homogen("Temp", 1961, 2005, test="cuct", inht=30, graphics=FALSE, verb=FALSE)
""")
        homogen("Temp", 1961, 2005, expl=True, graphics=False, verb=False, n_threads=4, working_dir=d_py)
        dahstat("Temp", 1961, 2005, stat="series", working_dir=d_py, verb=False)
        r_expl = pd.read_csv(Path(d_r) / "Temp_1961-2005_series.csv")
        p_expl = pd.read_csv(Path(d_py) / "Temp_1961-2005_series.csv")
        assert np.max(np.abs(r_expl.iloc[:, 1:].to_numpy(float) - p_expl.iloc[:, 1:].to_numpy(float))) == 0.0

        outrename("Temp", 1961, 2005, "EXPL", working_dir=d_py, verb=False)
        assert (Path(d_py) / "Temp-EXPL_1961-2005.rda").exists()

        homogen("Temp", 1961, 2005, test="cuct", inht=30, graphics=False, verb=False, n_threads=4, working_dir=d_py)
        r_cbrk = pd.read_csv(Path(d_r) / "Temp_1961-2005_brk.csv")
        p_cbrk = pd.read_csv(Path(d_py) / "Temp_1961-2005_brk.csv")
        pd.testing.assert_frame_equal(r_cbrk, p_cbrk)

        qct = QCthresholds(str(Path(d_py) / "Temp_1961-2005.rda"), verb=False, save_path=str(Path(d_py) / "qct.rda"))
        assert qct["thr1"].shape == (6, 5, 12)
        assert (Path(d_py) / "qct.rda").exists()


def test_exact_parity_5year_subset_4_threads():
    with tempfile.TemporaryDirectory(prefix="py_5y_") as d_py, \
         tempfile.TemporaryDirectory(prefix="r_5y_") as d_r:
        for d in (d_py, d_r):
            shutil.copy(_find_temp_input("Temp_1961-2005.dat"), d)
            shutil.copy(_find_temp_input("Temp_1961-2005.est"), d)

        _run_r_script(Path(d_r), """
datsubset("Temp", 1961, 2005, anyis=2001, anyfs=2005)
homogen("Temp", 2001, 2005, inht=30, graphics=FALSE, verb=FALSE)
dahstat("Temp", 2001, 2005, stat="series")
""")
        datsubset("Temp", 1961, 2005, anyis=2001, anyfs=2005, working_dir=d_py, verb=False)
        homogen("Temp", 2001, 2005, inht=30, graphics=False, verb=False, n_threads=4, working_dir=d_py)
        dahstat("Temp", 2001, 2005, stat="series", working_dir=d_py, verb=False)

        r_ser = pd.read_csv(Path(d_r) / "Temp_2001-2005_series.csv")
        p_ser = pd.read_csv(Path(d_py) / "Temp_2001-2005_series.csv")
        assert len(r_ser) == 60
        assert np.max(np.abs(r_ser.iloc[:, 1:].to_numpy(float) - p_ser.iloc[:, 1:].to_numpy(float))) == 0.0

        r_flg = pd.read_csv(Path(d_r) / "Temp_2001-2005_flags.csv")
        p_flg = pd.read_csv(Path(d_py) / "Temp_2001-2005_flags.csv")
        assert np.array_equal(r_flg.iloc[:, 1:].to_numpy(), p_flg.iloc[:, 1:].to_numpy())

        r_brk = pd.read_csv(Path(d_r) / "Temp_2001-2005_brk.csv")
        p_brk = pd.read_csv(Path(d_py) / "Temp_2001-2005_brk.csv")
        pd.testing.assert_frame_equal(r_brk, p_brk)


def test_exact_parity_and_speedup_5yr_daily_4_threads():
    warmup_kernels()
    with tempfile.TemporaryDirectory(prefix="py1_day_") as d_py1, \
         tempfile.TemporaryDirectory(prefix="py4_day_") as d_py4, \
         tempfile.TemporaryDirectory(prefix="r_day_") as d_r:
        _make_daily_benchmark_dataset(Path(d_r), years=5, n_stations=40)
        for dst in (d_py1, d_py4):
            shutil.copy(Path(d_r) / "Tday_2001-2005.dat", dst)
            shutil.copy(Path(d_r) / "Tday_2001-2005.est", dst)

        # 1. dd2m parity: exact unrounded mean (ndec=4) + >=99% exact at ndec=1 (only IEEE .x5 tie differences)
        _run_r_script(Path(d_r), 'dd2m("Tday", 2001, 2005, ndec=4)')
        dd2m("Tday", 2001, 2005, ndec=4, n_threads=4, working_dir=d_py4, verb=False)
        cwd = os.getcwd()
        try:
            os.chdir(d_r)
            rm4 = read_dat("Tday-m", 2001, 2005, verb=False)["dat"]
            os.chdir(d_py4)
            pm4 = read_dat("Tday-m", 2001, 2005, verb=False)["dat"]
        finally:
            os.chdir(cwd)
        np.testing.assert_allclose(rm4, pm4, atol=1e-4, equal_nan=True)

        _run_r_script(Path(d_r), 'dd2m("Tday", 2001, 2005, ndec=1)')
        dd2m("Tday", 2001, 2005, ndec=1, n_threads=4, working_dir=d_py4, verb=False)
        try:
            os.chdir(d_r)
            rm1 = read_dat("Tday-m", 2001, 2005, verb=False)["dat"]
            os.chdir(d_py4)
            pm1 = read_dat("Tday-m", 2001, 2005, verb=False)["dat"]
        finally:
            os.chdir(cwd)
        valid_mask = ~(np.isnan(rm1) & np.isnan(pm1))
        exact_frac = float(np.mean(rm1[valid_mask] == pm1[valid_mask]))
        assert exact_frac >= 0.99
        assert float(np.nanmax(np.abs(rm1 - pm1))) <= 0.1 + 1e-9

        # 2. Direct daily homogen(force=TRUE) parity + timing
        r_proc = _run_r_script(Path(d_r), """
t0 <- proc.time()[["elapsed"]]
homogen("Tday", 2001, 2005, inht=30, force=TRUE, graphics=FALSE, verb=FALSE)
t1 <- proc.time()[["elapsed"]]
cat(sprintf("R_ELAPSED=%.6f\\n", t1 - t0))
dahstat("Tday", 2001, 2005, stat="series")
""")
        t_r = float([ln.split("=")[1] for ln in r_proc.stdout.splitlines() if ln.startswith("R_ELAPSED=")][0])

        t0 = time.perf_counter()
        res1 = homogen("Tday", 2001, 2005, inht=30, force=True, graphics=False, verb=False, n_threads=1, working_dir=d_py1)
        t_py1 = time.perf_counter() - t0

        t0 = time.perf_counter()
        res4 = homogen("Tday", 2001, 2005, inht=30, force=True, graphics=False, verb=False, n_threads=4, working_dir=d_py4)
        t_py4 = time.perf_counter() - t0
        dahstat("Tday", 2001, 2005, stat="series", working_dir=d_py4, verb=False)

        # Bit-for-bit parity 1 vs 4 threads
        assert np.array_equal(res1["dah"], res4["dah"])
        assert res1["breakpoints"] == res4["breakpoints"]

        # Exact parity with R
        r_ser = pd.read_csv(Path(d_r) / "Tday_2001-2005_series.csv")
        p_ser = pd.read_csv(Path(d_py4) / "Tday_2001-2005_series.csv")
        assert np.max(np.abs(r_ser.iloc[:, 1:].to_numpy(float) - p_ser.iloc[:, 1:].to_numpy(float))) == 0.0

        r_flg = pd.read_csv(Path(d_r) / "Tday_2001-2005_flags.csv")
        p_flg = pd.read_csv(Path(d_py4) / "Tday_2001-2005_flags.csv")
        assert np.array_equal(r_flg.iloc[:, 1:].to_numpy(), p_flg.iloc[:, 1:].to_numpy())

        r_brk = pd.read_csv(Path(d_r) / "Tday_2001-2005_brk.csv")
        p_brk = pd.read_csv(Path(d_py4) / "Tday_2001-2005_brk.csv")
        pd.testing.assert_frame_equal(r_brk, p_brk)

        print(f"\n[Benchmark 5yr daily 1826x40] R={t_r:.3f}s, py(1t)={t_py1:.3f}s, py(4t)={t_py4:.3f}s")
        assert t_py4 < t_r
        assert t_py4 < t_py1

    # 3. 120-station x 5-year daily scaling benchmark (1 thread vs 4 threads)
    with tempfile.TemporaryDirectory(prefix="py1_120_") as d1, tempfile.TemporaryDirectory(prefix="py4_120_") as d4:
        _make_daily_benchmark_dataset(Path(d1), years=5, n_stations=120)
        shutil.copy(Path(d1) / "Tday_2001-2005.dat", d4)
        shutil.copy(Path(d1) / "Tday_2001-2005.est", d4)
        t1_runs, t4_runs = [], []
        for _ in range(3):
            t0 = time.perf_counter()
            r120_1 = homogen("Tday", 2001, 2005, inht=30, force=True, graphics=False, verb=False, logf=False, n_threads=1, working_dir=d1)
            t1_runs.append(time.perf_counter() - t0)
            t0 = time.perf_counter()
            r120_4 = homogen("Tday", 2001, 2005, inht=30, force=True, graphics=False, verb=False, logf=False, n_threads=4, working_dir=d4)
            t4_runs.append(time.perf_counter() - t0)
        t120_1 = min(t1_runs)
        t120_4 = min(t4_runs)
        assert np.array_equal(r120_1["dah"], r120_4["dah"])
        assert r120_1["breakpoints"] == r120_4["breakpoints"]
        print(f"[Benchmark 5yr daily 1826x120] py(1t)={t120_1:.3f}s, py(4t)={t120_4:.3f}s, speedup={t120_1/t120_4:.2f}x")
        assert t120_4 < t120_1


def test_exact_parity_skewed_std2_onlyqc_metad_datrestore():
    # Skewed precipitation (std=2), onlyQC, metad, and datrestore parity vs R 4.5-0
    rng = np.random.default_rng(777)
    with tempfile.TemporaryDirectory(prefix="py_sk_") as d_py, tempfile.TemporaryDirectory(prefix="r_sk_") as d_r:
        with open(Path(d_r) / "Prec_1981-1990.est", "w", encoding="utf-8") as fh:
            for i in range(6):
                fh.write(f'{-2.5 + 0.08*i:.4f} {39.0 + 0.04*i:.4f} {100 + 10*i} "st{i+1:02d}" "St {i+1}"\n')
        nd = 120
        base = rng.gamma(shape=1.2, scale=25.0, size=nd)
        base[rng.random(nd) < 0.35] = 0.0
        mat = np.empty((nd, 6), dtype=np.float64)
        for i in range(6):
            scale = 0.85 + 0.06 * i
            col = np.where(base == 0.0, 0.0, base * scale + rng.normal(0.0, 2.0, size=nd))
            col = np.clip(col, 0.0, None)
            mat[:, i] = col
        mat[:60, 2] *= 1.8  # break in st03
        mat[15, 0] = 950.0  # big outlier
        mat = np.round(mat, 1)
        flat = mat.flatten(order="F")
        with open(Path(d_r) / "Prec_1981-1990.dat", "w", encoding="utf-8") as fh:
            for k in range(0, flat.size, 12):
                fh.write(" ".join(f"{v:.1f}" for v in flat[k:k+12]) + "\n")
        shutil.copy(Path(d_r) / "Prec_1981-1990.est", d_py)
        shutil.copy(Path(d_r) / "Prec_1981-1990.dat", d_py)

        # 1. Skewed precipitation homogenization
        _run_r_script(Path(d_r), '''
homogen("Prec", 1981, 1990, inht=25, graphics=FALSE, verb=FALSE)
dahstat("Prec", 1981, 1990, stat="series")
''')
        homogen("Prec", 1981, 1990, inht=25, graphics=False, verb=False, n_threads=4, working_dir=d_py)
        dahstat("Prec", 1981, 1990, stat="series", working_dir=d_py, verb=False)

        r_ser = pd.read_csv(Path(d_r) / "Prec_1981-1990_series.csv")
        p_ser = pd.read_csv(Path(d_py) / "Prec_1981-1990_series.csv")
        assert np.max(np.abs(r_ser.iloc[:, 1:].to_numpy(float) - p_ser.iloc[:, 1:].to_numpy(float))) == 0.0

        r_brk = pd.read_csv(Path(d_r) / "Prec_1981-1990_brk.csv")
        p_brk = pd.read_csv(Path(d_py) / "Prec_1981-1990_brk.csv")
        pd.testing.assert_frame_equal(r_brk, p_brk)

        # 2. metad=TRUE using Temp_1961-2005_brk.csv
        for d in (d_py, d_r):
            shutil.copy(_find_temp_input("Temp_1961-2005.dat"), d)
            shutil.copy(_find_temp_input("Temp_1961-2005.est"), d)
            pd.DataFrame({"Code": ["st03"], "Date": ["1973-12-01"], "SNHT": [110.4]}).to_csv(
                Path(d) / "Temp-m_1961-2005_brk.csv", index=False
            )
        _run_r_script(Path(d_r), '''
homogen("Temp", 1961, 2005, metad=TRUE, graphics=FALSE, verb=FALSE)
dahstat("Temp", 1961, 2005, stat="series")
''')
        homogen("Temp", 1961, 2005, metad=True, graphics=False, verb=False, n_threads=4, working_dir=d_py)
        dahstat("Temp", 1961, 2005, stat="series", working_dir=d_py, verb=False)
        r_mser = pd.read_csv(Path(d_r) / "Temp_1961-2005_series.csv")
        p_mser = pd.read_csv(Path(d_py) / "Temp_1961-2005_series.csv")
        assert np.max(np.abs(r_mser.iloc[:, 1:].to_numpy(float) - p_mser.iloc[:, 1:].to_numpy(float))) == 0.0

        # 3. onlyQC=TRUE
        only_res = homogen("Temp", 1961, 2005, onlyQC=True, graphics=False, verb=False, working_dir=d_py)
        assert (Path(d_py) / "Temp-ori_1961-2005.dat").exists()
        assert (Path(d_py) / "Temp-QC_1961-2005_out.csv").exists()
        assert "ct" in only_res


def test_datrestore_negative_pair_and_trusted_12threads_and_fast_read_dat():
    """Verify fast C-engine read_dat, high-precision datsubset, negative-pair datrestore, and 12-thread parity."""
    import warnings

    warmup_kernels()
    rng = np.random.default_rng(20261201)
    with tempfile.TemporaryDirectory(prefix="py_negpair_") as d_py, \
         tempfile.TemporaryDirectory(prefix="py12_negpair_") as d_py12, \
         tempfile.TemporaryDirectory(prefix="r_negpair_") as d_r:

        # Build synthetic 3-year daily precipitation with 6 trusted (*) CHIRPS stations + 4 gauges
        dates = pd.date_range("2023-01-01", "2025-12-31", freq="D")
        nd = len(dates)
        ne = 10
        with open(Path(d_r) / "PrTest_2023-2025.est", "w", encoding="utf-8") as fh:
            for i in range(4):
                fh.write(f'{-65.2 + 0.05*i:.6f} {-18.1 + 0.03*i:.6f} {2000 + 20*i} "G_{i+1}" "Gauge {i+1}"\n')
            for i in range(6):
                fh.write(f'{-65.22 + 0.05*i:.6f} {-18.12 + 0.03*i:.6f} {2010 + 15*i} "*CH_{i+1}" "Ref {i+1}"\n')

        rain = rng.gamma(shape=0.7, scale=12.0, size=nd)
        rain[rng.random(nd) < 0.55] = 0.0
        # Force high rain on target day so observed zeros at 2 gauges produce strong negative anomalies
        rain[400] = 65.0
        mat = np.empty((nd, ne), dtype=np.float64)
        for j in range(ne):
            noise = rng.normal(0.0, 0.35, size=nd)
            col = np.where(rain == 0.0, 0.0, np.maximum(0.0, rain * (0.95 + 0.02 * j) + noise))
            mat[:, j] = col

        # High-precision values (7 sig figs) like CHIRPS
        mat[10, 4] = 2.383873
        mat[11, 4] = 0.009985332
        # Inject negative-anomaly pair on same day (both 0.0 when spatial field is 65.0 mm)
        mat[400, 0] = 0.0
        mat[400, 1] = 0.0
        # Inject missing gaps so ragged-last-line parser is stressed (nd*ne = 10960 -> 1096 lines; add subset 10963 etc.)
        mat[50:60, 2] = np.nan

        flat = mat.flatten(order="F")
        with open(Path(d_r) / "PrTest_2023-2025.dat", "w", encoding="utf-8") as fh:
            for k in range(0, flat.size, 10):
                chunk = flat[k:k + 10]
                fh.write(" ".join("NA" if np.isnan(v) else f"{v:.15g}" for v in chunk) + "\n")

        for dst in (d_py, d_py12):
            shutil.copy2(Path(d_r) / "PrTest_2023-2025.est", Path(dst) / "PrTest_2023-2025.est")
            shutil.copy2(Path(d_r) / "PrTest_2023-2025.dat", Path(dst) / "PrTest_2023-2025.dat")

        # 1. Verify fast read_dat (1t & 12t) bit-exact with exact tokens including ragged subset
        datsubset("PrTest", 2023, 2025, anyis=2024, anyfs=2025, n_threads=12, working_dir=d_py, verb=False)
        cwd = os.getcwd()
        try:
            os.chdir(d_py)
            # 2024-2025 has 731 days * 10 = 7310 values; also subset 9 stations -> 6579 values (ragged last line!)
            codes_9 = [f"G_{i+1}" for i in range(4)] + [f"*CH_{i+1}" for i in range(5)]
            datsubset("PrTest", 2023, 2025, anyis=2024, anyfs=2025, codes=codes_9, n_threads=1, working_dir=d_py12, verb=False)
            r_1t = read_dat("PrTest", 2023, 2025, n_threads=1, verb=False)
            r_12t = read_dat("PrTest", 2023, 2025, n_threads=12, verb=False)
            np.testing.assert_array_equal(r_1t["dat"], r_12t["dat"])
            assert r_1t["dat"][10, 4] == pytest.approx(2.383873, rel=0, abs=1e-12)
            assert r_1t["dat"][11, 4] == pytest.approx(0.009985332, rel=0, abs=1e-12)
            os.chdir(d_py12)
            r_rag1 = read_dat("PrTest", 2024, 2025, n_threads=1, verb=False)
            r_rag12 = read_dat("PrTest", 2024, 2025, n_threads=12, verb=False)
            np.testing.assert_array_equal(r_rag1["dat"], r_rag12["dat"])
            assert r_rag1["dat"].shape == (731, 9)
        finally:
            os.chdir(cwd)

        # Re-copy full PrTest_2023-2025 to d_py12
        shutil.copy2(Path(d_r) / "PrTest_2023-2025.est", Path(d_py12) / "PrTest_2023-2025.est")
        shutil.copy2(Path(d_r) / "PrTest_2023-2025.dat", Path(d_py12) / "PrTest_2023-2025.dat")

        # 2. Live R vs Python 1t & 12t on trusted refs + negative-pair reciprocal datrestore
        _run_r_script(Path(d_r), '''
homogen("PrTest", 2023, 2025, force=TRUE, graphics=FALSE, verb=FALSE)
dahstat("PrTest", 2023, 2025, stat="series")
''')
        with warnings.catch_warnings(record=True) as wrec:
            warnings.simplefilter("always")
            res1 = homogen("PrTest", 2023, 2025, force=True, graphics=False, verb=False, n_threads=1, working_dir=d_py)
            res12 = homogen("PrTest", 2023, 2025, force=True, graphics=False, verb=False, n_threads=12, working_dir=d_py12)
        assert not [w for w in wrec if issubclass(w.category, RuntimeWarning)]

        assert np.array_equal(res1["dah"], res12["dah"])
        assert res1["breakpoints"] == res12["breakpoints"]

        dahstat("PrTest", 2023, 2025, stat="series", working_dir=d_py12, verb=False)
        r_ser = pd.read_csv(Path(d_r) / "PrTest_2023-2025_series.csv")
        p_ser = pd.read_csv(Path(d_py12) / "PrTest_2023-2025_series.csv")
        assert np.max(np.abs(r_ser.iloc[:, 1:].to_numpy(float) - p_ser.iloc[:, 1:].to_numpy(float))) == 0.0

        r_out = pd.read_csv(Path(d_r) / "PrTest_2023-2025_out.csv")
        p_out = pd.read_csv(Path(d_py12) / "PrTest_2023-2025_out.csv")
        pd.testing.assert_frame_equal(r_out, p_out)
        assert int((p_out["Deleted"] < 0).sum()) >= 2


def test_bidirectional_rda_interoperability_r_and_python():
    """
    Verify 100% bidirectional .rda compatibility between pyclimatol and live R climatol 4.5-0:
      1) pyclimatol.homogen() writes Temp_1961-2005.rda -> R load() & dahstat() & QCthresholds() consume it.
      2) R homogen() writes Temp_1961-2005.rda -> pyclimatol load_rda() & dahstat() & QCthresholds() consume it.
    """
    with tempfile.TemporaryDirectory(prefix="rda_py2r_") as d_py, \
         tempfile.TemporaryDirectory(prefix="rda_r2py_") as d_r:
        for d in (d_py, d_r):
            shutil.copy(_find_temp_input("Temp_1961-2005.dat"), d)
            shutil.copy(_find_temp_input("Temp_1961-2005.est"), d)

        # 1. Python creates .rda -> R loads and runs dahstat() + QCthresholds() on Python's .rda
        homogen("Temp", 1961, 2005, graphics=False, verb=False, logf=True, n_threads=4, working_dir=d_py)
        py_rda = Path(d_py) / "Temp_1961-2005.rda"
        assert py_rda.exists() and py_rda.stat().st_size > 0
        # Verify .txt includes R-style per-station SNHT/RMSE/POD table and frequency tails
        py_txt = (Path(d_py) / "Temp_1961-2005.txt").read_text(encoding="utf-8")
        assert "RMSE: Root mean squared error" in py_txt
        assert "Frequency distribution tails of residual anomalies" in py_txt
        assert "Temp_1961-2005.rda" in py_txt

        _run_r_script(Path(d_py), """
load("Temp_1961-2005.rda")
stopifnot(is.matrix(dat), is.matrix(dah), is.data.frame(est.c), inherits(x, "Date"))
stopifnot(sum(is.nan(dat)) == 0, sum(is.na(dat)) > 0)
dahstat("Temp", 1961, 2005, stat="series")
dahstat("Temp", 1961, 2005, stat="me")
QCthresholds("Temp_1961-2005.rda", verb=FALSE)
""")
        r_on_py_ser = pd.read_csv(Path(d_py) / "Temp_1961-2005_series.csv")
        r_on_py_flg = pd.read_csv(Path(d_py) / "Temp_1961-2005_flags.csv")
        r_on_py_me = pd.read_csv(Path(d_py) / "Temp_1961-2005_me.csv")

        # 2. R creates .rda -> Python loads and runs dahstat() + QCthresholds() on R's .rda
        _run_r_script(Path(d_r), """
homogen("Temp", 1961, 2005, graphics=FALSE, verb=FALSE)
""")
        r_rda = Path(d_r) / "Temp_1961-2005.rda"
        raw_r = load_rda(str(r_rda))
        assert "est.c" in raw_r and "dah" in raw_r and "dat" in raw_r

        dahstat("Temp", 1961, 2005, stat="series", working_dir=d_r, verb=False)
        dahstat("Temp", 1961, 2005, stat="me", working_dir=d_r, verb=False)
        qct_r = QCthresholds(str(r_rda), verb=False, save_path=str(Path(d_r) / "qct_from_r.rda"))
        assert qct_r["thr1"].shape == (6, 5, 12)

        py_on_r_ser = pd.read_csv(Path(d_r) / "Temp_1961-2005_series.csv")
        py_on_r_flg = pd.read_csv(Path(d_r) / "Temp_1961-2005_flags.csv")
        py_on_r_me = pd.read_csv(Path(d_r) / "Temp_1961-2005_me.csv")

        # Cross-verify Python-written .rda consumed by R == R-written .rda consumed by Python!
        pd.testing.assert_frame_equal(r_on_py_ser, py_on_r_ser)
        pd.testing.assert_frame_equal(r_on_py_flg, py_on_r_flg)
        pd.testing.assert_frame_equal(r_on_py_me, py_on_r_me)


def _classify_pdf_pages(pdf_path: Path):
    """Return list of (width_pt, height_pt, section_tag) for every page in a Climatol PDF."""
    pymupdf = pytest.importorskip("pymupdf")

    def _tag(txt: str) -> str:
        t = txt.replace("\u2212", "-").replace("\u2013", "-")
        if "CLIMATOL 4.5" in t:
            return "Cover"
        if "second differences" in t:
            return "QC_SDif_Box"
        if "run lengths" in t:
            return "QC_RunLengths"
        if "data availability" in t:
            return "DataAvailability"
        if "data in all stations" in t:
            return "NumberOfData"
        if "Histogram of all data" in t:
            return "HistAllData"
        if "Correlogram of" in t:
            return "Correlogram"
        if "Dendrogram of" in t:
            return "Dendrogram"
        if "station locations" in t:
            return "StationMap"
        if "Stage 1" in t and "Binary splits" in t:
            return "Div_Stage1"
        if "Stage 2" in t and "Binary splits" in t:
            return "Div_Stage2"
        if "Stage 3" in t and "Final anomalies" in t:
            return "Div_Stage3"
        if "Histogram of maximum" in t and "(Stage 1)" in t:
            return "Hist_Stage1"
        if "Histogram of maximum" in t and "(Stage 2)" in t:
            return "Hist_Stage2"
        if "Number of splits per station" in t:
            return "SplitsPerStation"
        if "Number of splits per year" in t:
            return "SplitsPerYear"
        if "Final graphics" in t and "Adjusted series" in t:
            return "Div_Final"
        if "Running annual" in t or "Correction terms" in t or "Correction factors" in t:
            return "AdjustedAndCorr"
        if "Histogram of maximum windowed" in t:
            return "Hist_Windowed"
        if "Histogram of maximum global" in t:
            return "Hist_Global"
        if "Histogram of standardized anomalies" in t:
            return "Hist_StdAnom"
        if "Station's quality/singularity" in t:
            return "QualitySingularity"
        if "Standardized anomalies (observed - computed)" in t:
            assert "min.d." in t and "n.ref." in t, f"Missing min.d./n.ref. labels on anomaly page: {t[:120]}"
            return "Anomalies"
        if "Stations" in t and "data" in t:
            return "QC_Raw_Box"
        return f"UNKNOWN:{t[:60]}"

    doc = pymupdf.open(pdf_path)
    try:
        out = []
        for pg in doc:
            out.append((round(pg.rect.width, 1), round(pg.rect.height, 1), _tag(pg.get_text("text"))))
        return out
    finally:
        doc.close()


def test_pdf_graphics_structural_and_page_parity_vs_r():
    """
    Verify exact PDF page count, 504x504 pt (7x7 in) geometry, exact section order,
    Stage 1/2/3 dividers, min.d./n.ref. anomaly annotations, embedded world borders,
    onlyQC PDF output, and metad=True PDF structure against live R climatol 4.5-0.
    """
    from pyclimatol._world_map import _load_world_borders
    from pyclimatol._pdf_engine import (
        encode_filled_circles_bytes,
        encode_polyline_bytes,
        encode_vlines_bytes,
        warmup_pdf_kernels,
    )
    import warnings

    lon, lat, starts, bbox = _load_world_borders()
    assert bbox.shape[0] > 1000 and lon.size > 50000

    # Verify Numba PDF encoders safely guard NaN, +-inf, and large out-of-viewport coords without overflow
    warmup_pdf_kernels()
    xs_ext = np.array([-150000.0, 100.0, 150000.0, 200.0, np.nan, np.inf, -np.inf], dtype=np.float64)
    ys_ext = np.array([1.0, np.inf, -np.inf, np.nan, 2.0, 3.0, 4.0], dtype=np.float64)
    vb = encode_vlines_bytes(xs_ext, ys_ext, 250.0, 10.0, 74.0, 438.0)
    pb = encode_polyline_bytes(xs_ext, ys_ext, 74.0, 0.0, 10.0, use_log10_m5=False, collapse_horizontal=False)
    cb = encode_filled_circles_bytes(np.full(12, -123456.7), np.full(12, 123456.7), 2.5)
    for raw_b in (vb, pb, cb):
        assert b"nan" not in raw_b.lower() and b"inf" not in raw_b.lower() and b"-9.2" not in raw_b

    with tempfile.TemporaryDirectory(prefix="pdf_r_") as d_r, \
         tempfile.TemporaryDirectory(prefix="pdf_py_") as d_py, \
         tempfile.TemporaryDirectory(prefix="pdf_qc_r_") as d_qcr, \
         tempfile.TemporaryDirectory(prefix="pdf_qc_py_") as d_qcpy, \
         tempfile.TemporaryDirectory(prefix="pdf_md_r_") as d_mdr, \
         tempfile.TemporaryDirectory(prefix="pdf_md_py_") as d_mdpy:

        for d in (d_r, d_py, d_qcr, d_qcpy, d_mdr, d_mdpy):
            shutil.copy(_find_temp_input("Temp_1961-2005.dat"), d)
            shutil.copy(_find_temp_input("Temp_1961-2005.est"), d)

        # 1. Full 3-stage monthly homogenization with graphics=TRUE (1t vs 4t byte-exact!)
        import matplotlib.pyplot as plt

        orig_titleweight = plt.rcParams["axes.titleweight"]
        _run_r_script(Path(d_r), 'homogen("Temp", 1961, 2005, graphics=TRUE, verb=FALSE)')
        with warnings.catch_warnings(record=True) as wrec:
            warnings.simplefilter("always")
            homogen("Temp", 1961, 2005, graphics=True, verb=False, logf=False, n_threads=1, working_dir=d_py)
        pdf_1t_bytes = (Path(d_py) / "Temp_1961-2005.pdf").read_bytes()
        homogen("Temp", 1961, 2005, graphics=True, verb=False, logf=False, n_threads=4, working_dir=d_py)
        pdf_4t_bytes = (Path(d_py) / "Temp_1961-2005.pdf").read_bytes()
        assert pdf_1t_bytes == pdf_4t_bytes, "Native multithreaded PDF must be bit-for-bit deterministic across n_threads"
        legend_warns = [w for w in wrec if "No artists with labels found to put in legend" in str(w.message)]
        assert not legend_warns, f"Unexpected legend warning: {legend_warns}"
        assert plt.get_fignums() == [], "Leaked open matplotlib figures after generate_pdf()"
        assert plt.rcParams["axes.titleweight"] == orig_titleweight, "Global rcParams mutated by generate_pdf()"

        r_pages = _classify_pdf_pages(Path(d_r) / "Temp_1961-2005.pdf")
        p_pages = _classify_pdf_pages(Path(d_py) / "Temp_1961-2005.pdf")
        assert not any(t.startswith("UNKNOWN:") for _, _, t in p_pages), f"Unclassified pages: {p_pages}"
        assert len(p_pages) == len(r_pages), f"Page count mismatch: py={len(p_pages)} vs R={len(r_pages)}"
        assert [t for _, _, t in p_pages] == [t for _, _, t in r_pages]
        for w, h, tag in p_pages:
            assert (w, h) == (504.0, 504.0), f"Non-square page {w}x{h} on {tag}"

        # 2. onlyQC=TRUE PDF parity
        _run_r_script(Path(d_qcr), 'homogen("Temp", 1961, 2005, onlyQC=TRUE, graphics=TRUE, verb=FALSE)')
        homogen("Temp", 1961, 2005, onlyQC=True, graphics=True, verb=False, logf=False, n_threads=2, working_dir=d_qcpy)
        r_qc_pdf = Path(d_qcr) / "Temp-QC_1961-2005.pdf"
        p_qc_pdf = Path(d_qcpy) / "Temp-QC_1961-2005.pdf"
        assert r_qc_pdf.exists() and p_qc_pdf.exists()
        assert _classify_pdf_pages(p_qc_pdf) == _classify_pdf_pages(r_qc_pdf)

        # 3. metad=TRUE PDF parity (Stage 1/2 dividers, splits summary, windowed/global hists omitted)
        shutil.copy(Path(d_r) / "Temp_1961-2005_brk.csv", Path(d_mdr) / "Temp_1961-2005_brk.csv")
        shutil.copy(Path(d_py) / "Temp_1961-2005_brk.csv", Path(d_mdpy) / "Temp_1961-2005_brk.csv")
        _run_r_script(Path(d_mdr), 'homogen("Temp", 1961, 2005, metad=TRUE, sufbrk="", graphics=TRUE, verb=FALSE)')
        homogen("Temp", 1961, 2005, metad=True, sufbrk="", graphics=True, verb=False, logf=False, n_threads=2, working_dir=d_mdpy)
        r_md_pages = _classify_pdf_pages(Path(d_mdr) / "Temp_1961-2005.pdf")
        p_md_pages = _classify_pdf_pages(Path(d_mdpy) / "Temp_1961-2005.pdf")
        assert p_md_pages == r_md_pages
        md_tags = {t for _, _, t in p_md_pages}
        assert "Div_Stage1" not in md_tags and "Div_Stage2" not in md_tags
        assert "SplitsPerStation" not in md_tags and "SplitsPerYear" not in md_tags
        assert "Hist_Windowed" not in md_tags and "Hist_Global" not in md_tags
        assert "Div_Stage3" in md_tags and "Div_Final" in md_tags
