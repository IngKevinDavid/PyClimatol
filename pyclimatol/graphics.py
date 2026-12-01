"""
pyclimatol/graphics.py - Diagnostic PDF graphics matching R climatol 4.5-0.
"""

from __future__ import annotations

import math
from typing import Any, Dict, List, Optional, Sequence

import matplotlib
matplotlib.use('Agg')
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
import numpy as np
from scipy.cluster.hierarchy import dendrogram

from .utils import r3


def _configure_matplotlib() -> None:
    plt.rcParams["font.sans-serif"] = ["Segoe UI", "Arial", "DejaVu Sans"]
    plt.rcParams["axes.unicode_minus"] = False


def _centered_moving_filter(y: np.ndarray, window: int) -> np.ndarray:
    """
    Centered moving sum/mean filter replicating R's stats::filter(y, rep(1, w)/w, sides=2).
    """
    n = y.shape[0]
    if window <= 1:
        return y.copy()
    out = np.full_like(y, np.nan, dtype=np.float64)
    half_left = (window - 1) // 2
    half_right = window - 1 - half_left
    weights = 1.0 / float(window)

    if y.ndim == 1:
        for i in range(half_left, n - half_right):
            seg = y[i - half_left:i + half_right + 1]
            if not np.any(np.isnan(seg)):
                out[i] = float(np.sum(seg))
        return out

    for col in range(y.shape[1]):
        for i in range(half_left, n - half_right):
            seg = y[i - half_left:i + half_right + 1, col]
            if not np.any(np.isnan(seg)):
                out[i, col] = float(np.sum(seg))
    return out


def generate_pdf(
    fbas: str,
    dat_o: np.ndarray,
    dat_q: np.ndarray,
    dah: np.ndarray,
    dat: np.ndarray,
    sanom: np.ndarray,
    nrefs: np.ndarray,
    mindist: np.ndarray,
    rmse: np.ndarray,
    snht_final: np.ndarray,
    tVx_final: np.ndarray,
    kpx_w_final: np.ndarray,
    kpx_g_final: np.ndarray,
    est_c,
    est_i,
    iest: Sequence[int],
    nsp: Sequence[int],
    nsy: Sequence[int],
    x,
    nd: int,
    na: int,
    nei: int,
    ne: int,
    nm: int,
    std: int,
    ndec: int,
    varcli: str = 'Var',
    anyi: int = 1961,
    anyf: int = 2005,
    inht: Sequence[float] = (25.0, 25.0),
    inhtest: str = 'SNHT',
    annual: str = 'mean',
    uni: Optional[str] = None,
    qc_info: Optional[Dict[str, Any]] = None,
    corm: Optional[np.ndarray] = None,
    est_d_clust: Optional[np.ndarray] = None,
    hc_tree: Optional[np.ndarray] = None,
    cutlev: Optional[float] = None,
    ct: Optional[np.ndarray] = None,
    splc: Optional[np.ndarray] = None,
    split_plots: Optional[List[Dict[str, Any]]] = None,
    stage_hist_tvx: Optional[Dict[int, np.ndarray]] = None,
    out_df=None,
    outan: Optional[np.ndarray] = None,
    delout: Optional[List[float]] = None,
    breakpoints: Optional[List[Dict[str, Any]]] = None,
    expl: bool = False,
    verb: bool = True,
) -> Optional[str]:
    """
    Generate diagnostic PDF matching R climatol 4.5-0 output pages.
    """
    _configure_matplotlib()
    pdf_file = f"{fbas}.pdf"
    if verb:
        print(f"\n Generating diagnostic graphics: {pdf_file}")

    colores = ['black', 'red', 'forestgreen', 'blue', 'darkturquoise', 'magenta', 'darkorange', 'brown']
    colores2 = colores + [
        'purple', 'deepskyblue', 'lightseagreen', 'chartreuse',
        'chocolate', 'gold', 'mediumblue', 'mediumaquamarine',
    ]
    unit_suffix = f" ({uni})" if uni else ""
    x_dates = x.to_pydatetime() if hasattr(x, 'to_pydatetime') else np.asarray(x)

    try:
        with PdfPages(pdf_file) as pdf:
            # 1. Cover Page
            fig, ax = plt.subplots(figsize=(10, 7.5))
            ax.axis('off')
            ax.text(0.5, 0.65, "CLIMATOL 4.5-0", fontsize=28, ha='center', fontweight='bold')
            ax.text(0.5, 0.43, f"Homogenization\ngraphic output of\n{varcli}\n{anyi}-{anyf}",
                    fontsize=20, ha='center', va='center')
            ax.text(0.5, 0.14, f"{nei} stations, {ne} final series | {len(breakpoints or [])} break-points",
                    fontsize=12, ha='center', color='#444444')
            pdf.savefig(fig, bbox_inches='tight')
            plt.close(fig)

            # 2. QC Boxplots (Data, Second Differences, Run Lengths)
            gs = 40
            groups = [np.arange(k, min(k + gs, nei)) for k in range(0, nei, gs)]
            if len(groups) > 1 and len(groups[-1]) <= 10:
                groups[-2] = np.concatenate([groups[-2], groups[-1]])
                groups.pop()

            # 2a. Boxplots of raw data with big outliers in red
            bp_data = (qc_info or {}).get('bp_data', {'group': [], 'out': []})
            skewed = bool((qc_info or {}).get('skewed', False))
            for ke in groups:
                fig, ax = plt.subplots(figsize=(11, 5.5))
                series_list = [dat_o[~np.isnan(dat_o[:, idx]), idx] for idx in ke]
                bp = ax.boxplot(series_list, patch_artist=True, showfliers=False)
                for box in bp['boxes']:
                    box.set_facecolor('cyan')
                for idx_pos, st_idx in enumerate(ke, start=1):
                    vals = [val for grp, val in zip(bp_data['group'], bp_data['out']) if grp == st_idx]
                    if vals:
                        ax.scatter([idx_pos] * len(vals), vals, color='red', s=25, zorder=4)
                ax.set_xticks(range(1, len(ke) + 1))
                ax.set_xticklabels([str(k + 1) for k in ke], rotation=90 if max(ke) >= 99 else 0)
                ax.set_xlabel("Stations")
                ax.set_ylabel(uni if uni else "Values")
                ax.set_title(f"{varcli} data")
                ax.grid(True, alpha=0.3, linestyle=':')
                pdf.savefig(fig, bbox_inches='tight')
                plt.close(fig)

            # 2b. Boxplots of second differences
            bp_sdif = (qc_info or {}).get('bp_sdif', {'group': [], 'out': []})
            daf = np.diff(np.diff(dat_q, axis=0), axis=0)
            for ke in groups:
                fig, ax = plt.subplots(figsize=(11, 5.5))
                sd_list = [daf[~np.isnan(daf[:, idx]), idx] for idx in ke]
                if any(len(s) > 0 for s in sd_list):
                    bp = ax.boxplot(sd_list, patch_artist=True, showfliers=False)
                    for box in bp['boxes']:
                        box.set_facecolor('#b2ff8c')
                    if not skewed:
                        for idx_pos, st_idx in enumerate(ke, start=1):
                            vals = [val for grp, val in zip(bp_sdif['group'], bp_sdif['out']) if grp == st_idx]
                            if vals:
                                ax.scatter([idx_pos] * len(vals), vals, color='red', s=25, zorder=4)
                ax.set_xticks(range(1, len(ke) + 1))
                ax.set_xticklabels([str(k + 1) for k in ke], rotation=90 if max(ke) >= 99 else 0)
                ax.set_xlabel("Stations")
                ax.set_ylabel(f"Increments{unit_suffix}")
                ax.set_title(f"{varcli} second differences")
                ax.grid(True, alpha=0.3, linestyle=':')
                pdf.savefig(fig, bbox_inches='tight')
                plt.close(fig)

            # 2c. Run lengths plot
            if qc_info and 'rlenu' in qc_info:
                rlenu = qc_info['rlenu']
                rleth = qc_info['rleth']
                rlenx = qc_info['rlenx']
                snout = qc_info['snout']
                for ke in groups:
                    fig, ax = plt.subplots(figsize=(11, 5.5))
                    ylim_top = max(10, max(rlenx[idx] for idx in ke))
                    for k in ke:
                        uz = rlenu[k]
                        cols = ['red' if (snout[k] > 0 and val > rleth[k]) else 'blue' for val in uz]
                        ax.scatter([k + 1] * len(uz), uz, c=cols, s=28, zorder=3)
                    ax.set_xlim(min(ke) + 0.5, max(ke) + 1.5)
                    ax.set_ylim(0.5, ylim_top + 0.5)
                    ax.set_xlabel("Stations")
                    ax.set_ylabel("No. of identical consecutive values")
                    ax.set_title(f"{varcli} run lengths")
                    ax.grid(True, alpha=0.3, linestyle=':')
                    pdf.savefig(fig, bbox_inches='tight')
                    plt.close(fig)

            # 3. Data Availability & Station Count & Histogram
            if nm >= 0:
                fig, ax = plt.subplots(figsize=(11, 5.5))
                avail = (~np.isnan(dat_q)).astype(float).T
                ax.imshow(avail, aspect='auto', cmap='Blues', interpolation='nearest', origin='lower')
                ax.set_xlabel("Time step")
                ax.set_ylabel("Series")
                ax.set_title(f"{varcli} data availability")
                yticks = np.arange(nei)
                if nei <= 30:
                    ax.set_yticks(yticks)
                    ax.set_yticklabels([str(k + 1) for k in yticks])
                ax.grid(True, alpha=0.25, linestyle=':')
                pdf.savefig(fig, bbox_inches='tight')
                plt.close(fig)

            fig, ax = plt.subplots(figsize=(11, 5.5))
            numdat = np.sum(~np.isnan(dat_q), axis=1)
            ax.plot(x_dates, numdat, color='blue', linewidth=1.2)
            ax.axhline(5, color='green', linestyle='--', linewidth=1.0, label='5 stations')
            ax.axhline(3, color='red', linestyle='--', linewidth=1.0, label='3 stations')
            ax.set_ylim(0, max(nei, 5) + 0.5)
            ax.set_xlabel("Time")
            ax.set_ylabel("Number of data")
            ax.set_title(f"Number of {varcli} data in all stations")
            ax.legend(loc='best')
            ax.grid(True, alpha=0.3, linestyle=':')
            pdf.savefig(fig, bbox_inches='tight')
            plt.close(fig)

            fig, ax = plt.subplots(figsize=(10, 5.5))
            valid_all = dat_q[~np.isnan(dat_q)]
            if valid_all.size > 0:
                ax.hist(valid_all, bins=30, color='cyan', edgecolor='black', log=True)
                ax.set_xlabel(f"{varcli}{unit_suffix}")
                ax.set_ylabel("Frequency (log scale)")
                ax.set_title("Histogram of all data")
                ax.grid(True, alpha=0.3, axis='y', linestyle=':')
            pdf.savefig(fig, bbox_inches='tight')
            plt.close(fig)

            # 4. Correlogram, Dendrogram, and Station Map
            if nei > 2 and corm is not None and est_d_clust is not None:
                fig, ax = plt.subplots(figsize=(10, 6))
                iu = np.triu_indices_from(est_d_clust, k=1)
                xd = est_d_clust[iu]
                yc = corm[iu]
                valid_c = ~np.isnan(xd) & ~np.isnan(yc)
                if np.any(valid_c):
                    hb = ax.hexbin(xd[valid_c], yc[valid_c], gridsize=35, mincnt=1, cmap='turbo')
                    plt.colorbar(hb, ax=ax, label='Pair count')
                ax.axhline(0.0, color='red', linewidth=1.0)
                ax.set_xlabel("Distance (km)")
                ax.set_ylabel("Correlation coefficient")
                ax.set_title(f"Correlogram of first difference {varcli} series")
                ax.grid(True, alpha=0.3, linestyle=':')
                pdf.savefig(fig, bbox_inches='tight')
                plt.close(fig)

                if hc_tree is not None and splc is not None:
                    fig, ax = plt.subplots(figsize=(11, 5.5))
                    labels_dn = [str(int(k + 1)) for k in splc]
                    dendrogram(hc_tree, labels=labels_dn, ax=ax, color_threshold=cutlev)
                    if cutlev is not None:
                        ax.axhline(cutlev, color='red', linestyle='--', linewidth=1.2)
                    ax.set_xlabel("Stations")
                    ax.set_ylabel("Dissimilarity")
                    ax.set_title("Dendrogram of station clusters")
                    ax.grid(True, alpha=0.3, axis='y', linestyle=':')
                    pdf.savefig(fig, bbox_inches='tight')
                    plt.close(fig)

                if ct is not None:
                    fig, ax = plt.subplots(figsize=(9, 7))
                    xr = est_i['X'].to_numpy(dtype=np.float64)
                    yr = est_i['Y'].to_numpy(dtype=np.float64)
                    dx = max((xr.max() - xr.min()) * 0.12, 0.05)
                    dy = max((yr.max() - yr.min()) * 0.12, 0.05)
                    ax.set_xlim(xr.min() - dx, xr.max() + dx)
                    ax.set_ylim(yr.min() - dy, yr.max() + dy)
                    nc = len(np.unique(ct))
                    for idx_s in range(len(splc)):
                        st_i = int(splc[idx_s])
                        col = 'blue' if nc == 1 else colores2[(int(ct[idx_s]) - 1) % len(colores2)]
                        ax.text(xr[st_i], yr[st_i], str(st_i + 1), color=col, fontsize=11, fontweight='bold', ha='center', va='center')
                    ax.set_xlabel("Longitude (deg)")
                    ax.set_ylabel("Latitude (deg)")
                    ax.set_title(f"{varcli} station locations" + (f" ({nc} clusters)" if nc > 1 else ""))
                    ax.set_aspect('equal', adjustable='box')
                    ax.grid(True, alpha=0.3, linestyle=':')
                    pdf.savefig(fig, bbox_inches='tight')
                    plt.close(fig)

            # 5. Split Breakpoint Plots & Stage Histograms
            for sp in (split_plots or []):
                fig, ax = plt.subplots(figsize=(11, 5))
                y_s = np.nan_to_num(sp['sanom'], nan=0.0)
                ax.vlines(x_dates, 0.0, y_s, color='blue', linewidth=1.0)
                ax.axhline(-3.0, color='gray', linestyle=':', linewidth=0.8)
                ax.axhline(3.0, color='gray', linestyle=':', linewidth=0.8)
                kp_dt = x_dates[sp['kp'] - 1]
                ax.axvline(kp_dt, color='red', linestyle='--', linewidth=1.4, label=f"Break ({inhtest}={sp['score']})")
                ax.set_ylim(-5.2, 5.2)
                ax.set_xlabel("Time")
                ax.set_ylabel("Standardized anomalies (observed - computed)")
                ax.set_title(sp['title'])
                ax.legend(loc='upper right')
                ax.grid(True, alpha=0.3, linestyle=':')
                pdf.savefig(fig, bbox_inches='tight')
                plt.close(fig)

            for ks, tvx in sorted((stage_hist_tvx or {}).items()):
                z_pos = tvx[~np.isnan(tvx) & (tvx > 0.0)]
                if z_pos.size > 0:
                    fig, ax = plt.subplots(figsize=(10, 5))
                    ax.hist(z_pos, bins=20, color='green' if ks == 1 else 'cyan', edgecolor='black')
                    ax.set_xlabel(inhtest)
                    ax.set_ylabel("Frequency")
                    ax.set_title(f"Histogram of maximum {inhtest} (Stage {ks})")
                    ax.grid(True, alpha=0.3, axis='y', linestyle=':')
                    pdf.savefig(fig, bbox_inches='tight')
                    plt.close(fig)

            if not expl:
                fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4.5))
                ax1.hist(nsp, bins=np.arange(0, max(9, max(nsp) + 2)) - 0.5, color='orange', edgecolor='black')
                ax1.set_xlabel("Number of splits")
                ax1.set_ylabel("Number of stations")
                ax1.set_title("Number of splits per station")
                ax1.grid(True, alpha=0.3, axis='y', linestyle=':')

                yrs_axis = np.arange(anyi, anyf + 1)
                ax2.bar(yrs_axis, nsy, color='red', width=0.8)
                ax2.set_ylim(0, max(10, int(np.max(nsy)) + 1))
                ax2.set_xlabel("Years")
                ax2.set_ylabel("Number of splits")
                ax2.set_title("Number of splits per year")
                ax2.grid(True, alpha=0.3, axis='y', linestyle=':')
                plt.tight_layout()
                pdf.savefig(fig, bbox_inches='tight')
                plt.close(fig)

            # 6. Final Standardized Anomalies per Series
            for io in range(nei):
                wi = [idx for idx, val in enumerate(iest) if val == io + 1]
                for i_s in wi:
                    fig, ax = plt.subplots(figsize=(11, 4.8))
                    y_s = np.nan_to_num(sanom[:, i_s], nan=0.0)
                    ax.vlines(x_dates, 0.0, y_s, color='blue', linewidth=0.9)
                    ax.axhline(0.0, color='black', linewidth=0.6)
                    ax.axhline(-3.0, color='gray', linestyle=':', linewidth=0.8)
                    ax.axhline(3.0, color='gray', linestyle=':', linewidth=0.8)
                    if tVx_final[i_s] >= 1.0 and kpx_w_final[i_s] > 0:
                        ax.axvline(x_dates[kpx_w_final[i_s] - 1], color='green', linestyle='--', linewidth=1.2,
                                   label=f"Window {inhtest}={int(math.floor(tVx_final[i_s]))}")
                    if snht_final[i_s] >= 1.0 and kpx_g_final[i_s] > 0:
                        ax.axvline(x_dates[kpx_g_final[i_s] - 1], color='black', linestyle='-.', linewidth=1.2,
                                   label=f"Global {inhtest}={snht_final[i_s]:.1f}")
                    ax.set_ylim(-5.2, 5.2)
                    ax.set_xlabel("Time")
                    ax.set_ylabel("Standardized anomalies (observed - computed)")
                    ax.set_title(f"{varcli}   {i_s + 1} ({est_c.iloc[i_s]['Code']})\n{est_c.iloc[i_s]['Name']}")
                    ax.legend(loc='upper right', fontsize=8)
                    ax.grid(True, alpha=0.3, linestyle=':')
                    pdf.savefig(fig, bbox_inches='tight')
                    plt.close(fig)

            # 7. Final Adjusted Series & Corrections
            fig_t, ax_t = plt.subplots(figsize=(10, 7.5))
            ax_t.axis('off')
            ax_t.text(0.5, 0.6, "Final graphics", fontsize=26, ha='center', fontweight='bold')
            ax_t.text(0.5, 0.35, "Adjusted series and\napplied corrections", fontsize=20, ha='center')
            pdf.savefig(fig_t, bbox_inches='tight')
            plt.close(fig_t)

            ndpy = round(nd / na)
            if nd <= 120 or nd < ndpy * 3:
                w_flt = 1
                ylabd = f"Data{unit_suffix}"
                scale_flt = 1.0
            else:
                w_flt = int(ndpy)
                if annual == 'sum':
                    ylabd = f"Running annual totals{unit_suffix}"
                    scale_flt = 1.0
                else:
                    ylabd = f"Running annual means{unit_suffix}"
                    scale_flt = 1.0 / float(ndpy)

            for i in range(nei):
                wi = [idx for idx, val in enumerate(iest) if val == i + 1]
                fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(11, 7), sharex=True, gridspec_kw={'height_ratios': [1.3, 1.0]})
                yo = dat_q[:, i]
                yo_f = _centered_moving_filter(yo, w_flt) * scale_flt
                ax1.plot(x_dates, yo_f, color='black', linewidth=1.2, label='Original (QC)')
                for j_pos, idx_s in enumerate(wi):
                    yh_f = _centered_moving_filter(dah[:, idx_s], w_flt) * scale_flt
                    col = colores[(j_pos + 1) % len(colores)]
                    ax1.plot(x_dates, yh_f, color=col, linewidth=1.2, label=str(est_c.iloc[idx_s]['Code']))
                ax1.set_ylabel(ylabd)
                ax1.set_title(f"{varcli}   {i + 1} ({est_c.iloc[i]['Code']})\n{est_c.iloc[i]['Name']}")
                ax1.legend(loc='best', fontsize=8)
                ax1.grid(True, alpha=0.3, linestyle=':')

                for j_pos, idx_s in enumerate(wi):
                    col = colores[(j_pos + 1) % len(colores)]
                    if std == 2:
                        with np.errstate(divide='ignore', invalid='ignore'):
                            yd = np.where((yo == 0.0) | (dah[:, idx_s] == 0.0), np.nan, dah[:, idx_s] / yo)
                        ylab_c = "Correction factors"
                    else:
                        yd = dah[:, idx_s] - yo
                        ylab_c = f"Correction terms{unit_suffix}"
                    ax2.plot(x_dates, yd, color=col, linewidth=1.1)
                ax2.axhline(1.0 if std == 2 else 0.0, color='gray', linewidth=0.8, linestyle='--')
                ax2.set_xlabel("Years" if nm > 0 else "Dates")
                ax2.set_ylabel(ylab_c)
                ax2.grid(True, alpha=0.3, linestyle=':')
                plt.tight_layout()
                pdf.savefig(fig, bbox_inches='tight')
                plt.close(fig)

            # 8. Final Histograms & Quality/Singularity Scatter
            if inht[0] > 0 or expl:
                z_w = tVx_final[~np.isnan(tVx_final) & (tVx_final > 0.0)]
                if z_w.size > 0:
                    fig, ax = plt.subplots(figsize=(10, 5))
                    ax.hist(z_w, bins=20, color='green', edgecolor='black')
                    ax.set_xlabel(inhtest)
                    ax.set_ylabel("Frequency")
                    ax.set_title(f"Histogram of maximum windowed {inhtest}")
                    ax.grid(True, alpha=0.3, axis='y', linestyle=':')
                    pdf.savefig(fig, bbox_inches='tight')
                    plt.close(fig)

            if inht[1] > 0 or expl:
                z_g = snht_final[~np.isnan(snht_final)]
                if z_g.size > 0:
                    fig, ax = plt.subplots(figsize=(10, 5))
                    ax.hist(z_g, bins=20, color='cyan', edgecolor='black')
                    ax.set_xlabel(inhtest)
                    ax.set_ylabel("Frequency")
                    ax.set_title(f"Histogram of maximum global {inhtest}")
                    ax.grid(True, alpha=0.3, axis='y', linestyle=':')
                    pdf.savefig(fig, bbox_inches='tight')
                    plt.close(fig)

            # Standardized anomalies histogram (green / orange restored / red deleted)
            combined = sanom.ravel()
            if outan is not None:
                combined = np.concatenate([combined, outan.ravel()])
            combined = combined[~np.isnan(combined)]
            if combined.size > 0:
                fig, ax = plt.subplots(figsize=(10, 5))
                counts, bin_edges, _ = ax.hist(combined, bins=25, color='green', edgecolor='black', log=True, label='Residual anomalies')
                if out_df is not None and len(out_df) > 0:
                    del_anom = out_df.loc[out_df['Deleted'] == 1, 'Anomaly (std.devs.)'].dropna().to_numpy(dtype=np.float64)
                    if del_anom.size > 0:
                        ax.hist(del_anom, bins=bin_edges, color='red', edgecolor='black', log=True, label='Deleted outliers')
                ax.set_xlabel("Anomalies (standard deviations)")
                ax.set_ylabel("Frequency (log scale)")
                ax.set_title("Histogram of standardized anomalies")
                ax.legend(loc='best')
                ax.grid(True, alpha=0.3, axis='y', linestyle=':')
                pdf.savefig(fig, bbox_inches='tight')
                plt.close(fig)

            # Station's quality/singularity
            fig, ax = plt.subplots(figsize=(9, 7))
            ax.set_xlim(0.0, max(1.0, float(np.nanmax(rmse)) * 1.08))
            ax.set_ylim(0.0, max(50.0, float(np.nanmax(snht_final)) * 1.08))
            for idx_s in range(ne):
                if not np.isnan(rmse[idx_s]) and not np.isnan(snht_final[idx_s]):
                    ax.text(float(rmse[idx_s]), float(snht_final[idx_s]), str(idx_s + 1),
                            color='blue', fontsize=10, ha='center', va='center')
            ax.set_xlabel(f"RMSE{unit_suffix}")
            ax.set_ylabel(inhtest)
            ax.set_title("Station's quality/singularity")
            ax.grid(True, alpha=0.3, linestyle=':')
            pdf.savefig(fig, bbox_inches='tight')
            plt.close(fig)

        if verb:
            print(f" PDF saved: {pdf_file}")
        return pdf_file

    except Exception as exc:
        if verb:
            print(f" Error generating PDF: {exc}")
        return None
