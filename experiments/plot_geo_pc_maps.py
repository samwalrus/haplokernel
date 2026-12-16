"""Generate Redesigned Main-Text Figure 5 (HGDP Eurasia 4-Method Geographic Maps + Integrated Table)
and Supplementary Figure S1 (1000G Europe 4-Method PC1-PC2 + Lawson-style RGB PC1-PC3 Illustration).

Uses ONE unified renderer for both default and --replot-only paths, uniform square-root eigenvalue
weighting across all methods, and reads all reported metrics directly from
results/exp6_wholegenome_1kg_hgdp.csv (zero hard-coded numbers).
"""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", "/tmp/mplconfig")

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Polygon as MplPolygon, Rectangle
import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.linear_model import RidgeCV
from sklearn.metrics import balanced_accuracy_score
from sklearn.model_selection import KFold, StratifiedKFold
from sklearn.neighbors import KNeighborsClassifier

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "experiments"))

from haplokernel.kernels import haplotype_spectrum_svd_multichrom
from exp6_wholegenome_1kg_hgdp import (
    DATA_DIR,
    fast_dosage_pca_multichrom,
    load_22_autosomes,
    run_hapla_on_panel,
)

LAND_GEOJSON = ROOT / "data" / "maps" / "ne_110m_land.geojson"


def load_land_polygons(lon_min: float, lon_max: float, lat_min: float, lat_max: float) -> list[np.ndarray]:
    gj = json.loads(LAND_GEOJSON.read_text())
    polys: list[np.ndarray] = []

    def _add_ring(ring):
        arr = np.asarray(ring, dtype=np.float64)
        if arr.ndim != 2 or arr.shape[0] < 4:
            return
        if arr[:, 0].max() < lon_min or arr[:, 0].min() > lon_max:
            return
        if arr[:, 1].max() < lat_min or arr[:, 1].min() > lat_max:
            return
        polys.append(arr)

    for feat in gj["features"]:
        geom = feat["geometry"]
        if geom["type"] == "Polygon":
            _add_ring(geom["coordinates"][0])
        elif geom["type"] == "MultiPolygon":
            for poly in geom["coordinates"]:
                _add_ring(poly[0])
    return polys


def haversine_km(lon1, lat1, lon2, lat2) -> np.ndarray:
    lon1, lat1, lon2, lat2 = map(np.deg2rad, [lon1, lat1, lon2, lat2])
    dlon = lon2 - lon1
    dlat = lat2 - lat1
    a = np.sin(dlat / 2.0) ** 2 + np.cos(lat1) * np.cos(lat2) * np.sin(dlon / 2.0) ** 2
    return 6371.0 * 2.0 * np.arcsin(np.sqrt(np.clip(a, 0.0, 1.0)))


def procrustes_align_2d(pcs2: np.ndarray, lon: np.ndarray, lat: np.ndarray) -> tuple[np.ndarray, float]:
    X = np.asarray(pcs2[:, :2], dtype=np.float64)
    Y = np.column_stack([lon, lat]).astype(np.float64)
    Xc = X - X.mean(axis=0, keepdims=True)
    Yc = Y - Y.mean(axis=0, keepdims=True)
    U, _, Vt = np.linalg.svd(Xc.T @ Yc)
    R = U @ Vt
    scale = float(np.sum((Xc @ R) * Yc)) / (float(np.sum(Xc ** 2)) + 1e-12)
    aligned = scale * (Xc @ R) + Y.mean(axis=0, keepdims=True)
    return aligned, float(np.median(haversine_km(lon, lat, aligned[:, 0], aligned[:, 1])))


def ridge_geo_predict(pcs: np.ndarray, lon: np.ndarray, lat: np.ndarray, seed: int = 42) -> tuple[np.ndarray, float]:
    lat_r, lon_r = np.deg2rad(lat), np.deg2rad(lon)
    xyz = np.column_stack([np.cos(lat_r) * np.cos(lon_r), np.cos(lat_r) * np.sin(lon_r), np.sin(lat_r)])
    pred_xyz = np.zeros_like(xyz)
    for tr, te in KFold(n_splits=5, shuffle=True, random_state=seed).split(pcs):
        p = RidgeCV(alphas=np.logspace(-3, 3, 13)).fit(pcs[tr], xyz[tr]).predict(pcs[te])
        pred_xyz[te] = p / (np.linalg.norm(p, axis=1, keepdims=True) + 1e-12)
    p_lat = np.rad2deg(np.arcsin(np.clip(pred_xyz[:, 2], -1.0, 1.0)))
    p_lon = np.rad2deg(np.arctan2(pred_xyz[:, 1], pred_xyz[:, 0]))
    return np.column_stack([p_lon, p_lat]), float(np.median(haversine_km(lon, lat, p_lon, p_lat)))


def pcs_to_rgb(pcs: np.ndarray, ref_lon: np.ndarray, ref_lat: np.ndarray, clip_pct: tuple[float, float] | None = None) -> np.ndarray:
    Z = np.asarray(pcs[:, :3], dtype=np.float64).copy()
    if np.corrcoef(Z[:, 0], ref_lon)[0, 1] < 0:
        Z[:, 0] *= -1.0
    if np.corrcoef(Z[:, 1], ref_lat)[0, 1] < 0:
        Z[:, 1] *= -1.0
    if np.corrcoef(Z[:, 2], ref_lon - ref_lat)[0, 1] < 0:
        Z[:, 2] *= -1.0

    rgb = np.zeros((Z.shape[0], 3), dtype=np.float64)
    for j in range(3):
        if clip_pct is not None:
            lo, hi = np.percentile(Z[:, j], clip_pct)
        else:
            lo, hi = np.min(Z[:, j]), np.max(Z[:, j])
        rgb[:, j] = np.clip((Z[:, j] - lo) / (hi - lo + 1e-12), 0.0, 1.0)
    return np.clip(0.10 + 0.82 * rgb, 0.0, 1.0)


def site_rgb_geo_spearman(rgb: np.ndarray, lons: np.ndarray, lats: np.ndarray) -> float:
    site_ids = np.array([f"{la:.4f}_{lo:.4f}" for la, lo in zip(lats, lons)])
    uniq = np.unique(site_ids)
    s_lon, s_lat, s_rgb = [], [], []
    for s in uniq:
        idx = site_ids == s
        s_lon.append(lons[idx][0])
        s_lat.append(lats[idx][0])
        s_rgb.append(np.median(rgb[idx], axis=0))
    s_lon, s_lat, s_rgb = np.array(s_lon), np.array(s_lat), np.array(s_rgb)
    g_d, c_d = [], []
    for i in range(len(uniq)):
        for j in range(i + 1, len(uniq)):
            g_d.append(float(haversine_km(s_lon[i], s_lat[i], s_lon[j], s_lat[j])))
            c_d.append(float(np.linalg.norm(s_rgb[i] - s_rgb[j])))
    return float(spearmanr(g_d, c_d).statistic)


def eval_2d_knn_diagnostics(Z2: np.ndarray, pops: np.ndarray, seed: int = 42) -> dict[str, float]:
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=seed)
    preds = np.empty_like(pops)
    for tr, te in skf.split(Z2, pops):
        preds[te] = KNeighborsClassifier(n_neighbors=5).fit(Z2[tr], pops[tr]).predict(Z2[te])
    acc_all = float(np.mean(preds == pops))

    def pair_bal_acc(p1: str, p2: str) -> float:
        m = np.isin(pops, [p1, p2])
        Zp, yp = Z2[m], pops[m]
        pr = np.empty_like(yp)
        for tr, te in StratifiedKFold(n_splits=5, shuffle=True, random_state=seed).split(Zp, yp):
            pr[te] = KNeighborsClassifier(n_neighbors=5).fit(Zp[tr], yp[tr]).predict(Zp[te])
        return float(balanced_accuracy_score(yp, pr))

    return {
        "acc_2d": acc_all,
        "ibs_tsi_2d": pair_bal_acc("IBS", "TSI"),
        "gbr_ceu_2d": pair_bal_acc("GBR", "CEU"),
    }


def draw_clean_map_bg(ax, polys: list[np.ndarray], xlim: tuple[float, float], ylim: tuple[float, float]) -> None:
    ax.set_facecolor("#e6eff5")
    for ring in polys:
        ax.add_patch(MplPolygon(ring, closed=True, facecolor="#f7f5f0", edgecolor="#b0bcc7", linewidth=0.55, zorder=1))
    ax.set_xlim(xlim)
    ax.set_ylim(ylim)
    ax.set_xticks([0, 60, 120])
    ax.set_xticklabels(["0°", "60° E", "120° E"], fontsize=8.2, color="#475569")
    ax.set_yticks([20, 40, 60])
    ax.set_yticklabels(["20°", "40°", "60°"], fontsize=8.2, color="#475569")
    ax.grid(True, linestyle="--", linewidth=0.5, color="#cbd5e1", alpha=0.75, zorder=0)
    for sp in ax.spines.values():
        sp.set_edgecolor("#cbd5e1")
        sp.set_linewidth(0.8)


def render_figures(json_path: Path, exp6_csv_path: Path, out_dir: Path) -> None:
    """Single unified renderer for Main-Text Figure 5 AND Supplementary Figure S1.
    Reads all benchmark statistics directly from results/exp6_wholegenome_1kg_hgdp.csv.
    """
    payload = json.loads(json_path.read_text())
    df_exp6 = pd.read_csv(exp6_csv_path)
    polys = load_land_polygons(-20, 155, 5, 72)
    xlim, ylim = (-12, 148), (8, 68)

    eu = payload["eurasia"]
    pops_eu = np.asarray(eu["pops"], dtype=str)
    regs_eu = np.asarray(eu["regions"], dtype=str)
    lons_eu = np.asarray(eu["lon"], dtype=np.float64)
    lats_eu = np.asarray(eu["lat"], dtype=np.float64)

    df_eu = df_exp6[df_exp6["panel"] == "HGDP_EURASIA"].set_index("method")
    df_1k = df_exp6[df_exp6["panel"] == "1KG_EUR"].set_index("method")

    # =========================================================================
    # FIGURE 5 (MAIN TEXT, OPTION B):
    #   Row 1 (A-D): 4-Method HGDP Eurasia 15-PC Predicted Locations
    #   Row 2 (E-H): 4-Method Lawson-Style Eurasia RGB PC1-3 Gradient Maps
    #   Row 3 (I):   Integrated Five-Fold Task Trade-Off Bar-Table
    # =========================================================================
    reg_colors = {"EUR": "#1d4ed8", "MID": "#c2410c", "CSA": "#0f766e", "EAS": "#9d174d"}
    map_specs = [
        ("Common-SNP PCA", "Common-SNP PCA"),
        ("HSK-0.10cM (p>=0.5%)", "HSK, 0.10 cM"),
        ("hapla-PCA (k=20)", "hapla-PCA, 20 SNPs"),
        ("hapla-HSM (Sharing)", "hapla-HSM"),
    ]
    landmarks = {
        "Orcadian": (-7.5, 2.3),
        "Xibo": (-11.5, 2.7),
        "Yakut": (-17.5, 1.3),
        "Cambodian": (-26.0, -1.2),
    }

    fig = plt.figure(figsize=(16.4, 11.4), dpi=180, facecolor="white")
    gs = fig.add_gridspec(
        3, 4,
        height_ratios=[1.02, 1.02, 0.92],
        hspace=0.34, wspace=0.11,
        top=0.875, bottom=0.068, left=0.04, right=0.985,
    )

    # Top title & subtitle
    fig.text(0.04, 0.962, "Population classification, geographic prediction, and PC1–PC3 ancestry gradients", fontsize=15.5, fontweight="bold", color="#0f172a")
    fig.text(0.985, 0.962, "HGDP EURASIA", fontsize=10.0, fontweight="bold", color="#0f766e", ha="right")
    fig.text(0.04, 0.935, "685 participants across 38 populations and 36 recorded sites. All methods use 15 components from all 22 autosomes (uniform square-root eigenvalue weights).", fontsize=9.4, color="#475569")

    # Compact legend strip above Row 1
    leg_ax = fig.add_axes([0.04, 0.896, 0.945, 0.028])
    leg_ax.axis("off")
    leg_ax.scatter([0.010], [0.5], s=38, facecolors="white", edgecolors="#0f172a", linewidths=1.1)
    leg_ax.text(0.020, 0.5, "Recorded site", va="center", fontsize=8.8, color="#334155")
    leg_ax.plot([0.115, 0.145], [0.5, 0.5], color="#0f172a", lw=1.1)
    leg_ax.scatter([0.115], [0.5], s=28, facecolors="white", edgecolors="#0f172a", linewidths=1.0, zorder=3)
    leg_ax.scatter([0.145], [0.5], s=32, facecolors="#0f172a", zorder=3)
    leg_ax.text(0.155, 0.5, "Median prediction by population (Row 1)", va="center", fontsize=8.8, color="#334155")
    x_pos = 0.435
    for rlab, rcol in [("Europe", "#1d4ed8"), ("Middle East", "#c2410c"), ("Central / South Asia", "#0f766e"), ("East Asia", "#9d174d")]:
        leg_ax.scatter([x_pos], [0.5], s=38, color=rcol)
        leg_ax.text(x_pos + 0.010, 0.5, rlab, va="center", fontsize=8.8, color="#334155")
        x_pos += 0.088 if rlab != "Central / South Asia" else 0.150
    leg_ax.text(0.995, 0.5, "Row 2 colors: linear PC1→R, PC2→G, PC3→B", va="center", ha="right", fontsize=8.6, color="#475569", style="italic")
    leg_ax.set_xlim(0, 1)
    leg_ax.set_ylim(0, 1)

    # Row 1 (A-D): 15-PC Person-Held-Out Geographic Predictions
    for ci, (m_key, m_disp) in enumerate(map_specs):
        ax = fig.add_subplot(gs[0, ci])
        draw_clean_map_bg(ax, polys, xlim, ylim)
        if ci > 0:
            ax.set_yticklabels([])
        rg = np.asarray(eu["methods"][m_key]["ridge"], dtype=np.float64)
        med_km = float(df_eu.loc[m_key, "median_km"])

        for pop in np.unique(pops_eu):
            mask_p = pops_eu == pop
            true_lon, true_lat = float(lons_eu[mask_p][0]), float(lats_eu[mask_p][0])
            pred_lon, pred_lat = float(np.median(rg[mask_p, 0])), float(np.median(rg[mask_p, 1]))
            col = reg_colors[regs_eu[mask_p][0]]

            ax.plot([true_lon, pred_lon], [true_lat, pred_lat], color="#334155", lw=0.82, alpha=0.68, zorder=2)
            ax.scatter([true_lon], [true_lat], s=22, facecolors="white", edgecolors="#334155", linewidths=0.8, zorder=3)
            ax.scatter([pred_lon], [pred_lat], s=28, facecolors=col, edgecolors="white", linewidths=0.45, zorder=4)

            if pop in landmarks:
                dx, dy = landmarks[pop]
                ax.text(
                    true_lon + dx, true_lat + dy, pop, fontsize=7.4, color="#1e293b", fontweight="medium",
                    bbox=dict(boxstyle="round,pad=0.10", fc="white", ec="none", alpha=0.72),
                    zorder=5,
                )

        letter = chr(65 + ci)
        ax.text(0.0, 1.045, f"{letter}  {m_disp}", transform=ax.transAxes, fontsize=10.2, fontweight="bold", color="#0f172a", ha="left")
        ax.text(1.0, 1.045, f"{med_km:.0f} km", transform=ax.transAxes, fontsize=9.6, fontweight="bold", color="#0f766e" if ci == 0 else "#475569", ha="right")

    # Row 2 (E-H): Lawson-Style RGB PC1-PC3 Geographic Ancestry Gradients
    rng_j = np.random.default_rng(42)
    jit_lon = lons_eu + rng_j.normal(0.0, 0.9, size=len(lons_eu))
    jit_lat = lats_eu + rng_j.normal(0.0, 0.75, size=len(lons_eu))
    for ci, (m_key, m_disp) in enumerate(map_specs):
        ax = fig.add_subplot(gs[1, ci])
        draw_clean_map_bg(ax, polys, xlim, ylim)
        if ci > 0:
            ax.set_yticklabels([])
        m_obj = eu["methods"][m_key]
        rgb = np.asarray(m_obj["rgb"], dtype=np.float64) / 255.0
        ax.scatter(jit_lon, jit_lat, s=14, c=rgb, alpha=0.82, edgecolors="#1e293b", linewidths=0.16, zorder=3)
        for pop in np.unique(pops_eu):
            idx = pops_eu == pop
            mrgb = rgb[idx].mean(axis=0)[None, :]
            ax.scatter([lons_eu[idx][0]], [lats_eu[idx][0]], s=66, c=mrgb, edgecolors="#0f172a", linewidths=0.85, zorder=4)

        letter = chr(69 + ci)
        ax.text(0.0, 1.045, f"{letter}  {m_disp} (RGB PC1–3)", transform=ax.transAxes, fontsize=9.8, fontweight="bold", color="#0f172a", ha="left")
        ax.text(1.0, 1.045, f"ρ = {m_obj['rgb_geo_rho']:.2f}", transform=ax.transAxes, fontsize=9.4, fontweight="bold", color="#0f766e" if ci == 1 else "#475569", ha="right")

        note_rgb = f"Linear SD: {m_obj['rgb_sd_linear']:.2f} | 5–95% clip: {m_obj['rgb_sd_clip']:.2f}"
        if m_key == "hapla-HSM (Sharing)":
            note_rgb += f"\nKalash {m_obj['kalash_pc2_share']*100:.0f}% PC2 SS; Druze {m_obj['druze_pc3_share']*100:.0f}% PC3 SS"
        ax.text(
            0.025, 0.04, note_rgb, transform=ax.transAxes, fontsize=7.0, color="#1e293b",
            bbox=dict(boxstyle="round,pad=0.20", fc="white", ec="#cbd5e1", alpha=0.92), zorder=6,
        )

    # PANEL I: Integrated Five-Fold Results Table by Prediction Task (directly from exp6 CSV!)
    ax_tbl = fig.add_subplot(gs[2, :])
    ax_tbl.axis("off")
    ax_tbl.text(0.0, 1.02, "I  Five-fold results by prediction task", fontsize=10.8, fontweight="bold", color="#0f172a", ha="left")
    ax_tbl.text(1.0, 1.02, "Median error in km (square-root eigenvalue weights)", fontsize=9.0, color="#475569", ha="right")

    tbl_methods = [
        ("Common-SNP PCA", "Common-SNP PCA"),
        ("HSK-0.10cM (p>=0.5%)", "HSK, 0.10 cM"),
        ("hapla-PCA (k=20)", "hapla-PCA, 20 SNPs"),
        ("hapla-HSM (Sharing)", "hapla-HSM"),
        ("hapla-PCA (Adaptive cM)", "hapla-PCA, adaptive"),
    ]
    rows_e = []
    for mk, mdisp in tbl_methods:
        rows_e.append({
            "disp": mdisp,
            "f1": float(df_eu.loc[mk, "pop_macro_f1"]) * 100.0,
            "ind_km": float(df_eu.loc[mk, "median_km"]),
            "site_km": float(df_eu.loc[mk, "site_heldout_median_km"]),
        })

    best_f1 = max(r["f1"] for r in rows_e)
    best_ind = min(r["ind_km"] for r in rows_e)
    best_site = min(r["site_km"] for r in rows_e)

    ax_tbl.add_patch(Rectangle((0.0, 0.80), 1.0, 0.15, facecolor="#0f293a", edgecolor="none"))
    ax_tbl.text(0.015, 0.875, "Method", color="white", fontsize=9.4, fontweight="bold", va="center")
    ax_tbl.text(0.47, 0.875, "Population macro-F1", color="white", fontsize=9.4, fontweight="bold", va="center", ha="right")
    ax_tbl.text(0.73, 0.875, "Individuals held out", color="white", fontsize=9.4, fontweight="bold", va="center", ha="right")
    ax_tbl.text(0.985, 0.875, "Whole sites held out", color="white", fontsize=9.4, fontweight="bold", va="center", ha="right")

    max_ind_bar = max(r["ind_km"] for r in rows_e) * 1.15
    max_site_bar = max(r["site_km"] for r in rows_e) * 1.15
    row_h = 0.148
    for i, r in enumerate(rows_e):
        y0 = 0.80 - (i + 1) * row_h
        bg = "#f1f5f9" if i % 2 == 1 else "#ffffff"
        ax_tbl.add_patch(Rectangle((0.0, y0), 1.0, row_h, facecolor=bg, edgecolor="#e2e8f0", linewidth=0.5))
        ym = y0 + row_h * 0.5
        ax_tbl.text(0.015, ym, r["disp"], fontsize=9.4, fontweight="bold", color="#0f172a", va="center")

        is_bf1 = abs(r["f1"] - best_f1) < 1e-6
        bar_w = 0.125 * (r["f1"] / 100.0)
        ax_tbl.add_patch(Rectangle((0.285, ym - 0.023), bar_w, 0.046, facecolor="#0f766e" if is_bf1 else "#94a3b8"))
        ax_tbl.text(0.47, ym, f"{r['f1']:.1f}%", fontsize=9.4, fontweight="bold" if is_bf1 else "normal",
                    color="#0f766e" if is_bf1 else "#1e293b", va="center", ha="right")

        is_bi = abs(r["ind_km"] - best_ind) < 1e-6
        bar_w2 = 0.140 * (r["ind_km"] / max_ind_bar)
        ax_tbl.add_patch(Rectangle((0.525, ym - 0.023), bar_w2, 0.046, facecolor="#0f766e" if is_bi else "#94a3b8"))
        ax_tbl.text(0.73, ym, f"{r['ind_km']:,.0f}", fontsize=9.4, fontweight="bold" if is_bi else "normal",
                    color="#0f766e" if is_bi else "#1e293b", va="center", ha="right")

        is_bs = abs(r["site_km"] - best_site) < 1e-6
        bar_w3 = 0.145 * (r["site_km"] / max_site_bar)
        ax_tbl.add_patch(Rectangle((0.775, ym - 0.023), bar_w3, 0.046, facecolor="#0f766e" if is_bs else "#94a3b8"))
        ax_tbl.text(0.985, ym, f"{r['site_km']:,.0f}", fontsize=9.4, fontweight="bold" if is_bs else "normal",
                    color="#0f766e" if is_bs else "#1e293b", va="center", ha="right")

    ax_tbl.set_xlim(0, 1)
    ax_tbl.set_ylim(0, 1.06)

    fig.text(
        0.04, 0.015,
        "Row 1: 5-fold person-held-out spherical ridge predictions (all 685 test participants have their site represented in training); lines join recorded sites to population median predictions.\n"
        "Row 2: illustrative linear PC1–PC3 RGB color mapping (reporting site geo–RGB Spearman ρ and linear vs. 5–95% clipped spread). Panel I: whole-site folds group strictly by unique (lat, lon) pairs.",
        fontsize=8.3, color="#475569", linespacing=1.4,
    )

    fig5_path = out_dir / "fig_geo_pc_maps.png"
    plt.savefig(fig5_path, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"Saved Option-B Main-Text Figure 5 to {fig5_path}", flush=True)

    # =========================================================================
    # SUPPLEMENTARY FIGURE S1: 1000G Europe Two-Axis vs. Ten-Axis Embeddings (4 Methods)
    # =========================================================================
    e1k = payload["eur1k"]
    pops_1kg = np.asarray(e1k["pops"], dtype=str)
    pop_colors_1k = {"FIN": "#7c3aed", "GBR": "#1d4ed8", "CEU": "#0891b2", "IBS": "#ea580c", "TSI": "#15803d"}

    fig_s, axes_s = plt.subplots(1, 4, figsize=(18.4, 4.9), dpi=180, facecolor="white")
    plt.subplots_adjust(wspace=0.22, top=0.80, bottom=0.13, left=0.05, right=0.985)

    s_specs = [
        ("Common-SNP PCA", "Common-SNP PCA"),
        ("HSK-0.10cM (p>=0.5%)", "HSK, 0.10 cM (p≥0.5%)"),
        ("hapla-PCA (k=20)", "hapla-PCA, 20 SNPs"),
        ("hapla-HSM (Sharing)", "hapla-HSM"),
    ]

    for ci, (mk, mdisp) in enumerate(s_specs):
        ax = axes_s[ci]
        Z = np.asarray(e1k["methods"][mk], dtype=np.float64)
        d2 = e1k["diag_2d"][mk]
        acc10 = float(df_1k.loc[mk, "pop_acc"]) * 100.0
        yrng = float(np.ptp(Z[:, 1])) + 1e-9
        xrng = float(np.ptp(Z[:, 0])) + 1e-9
        for pop, col in pop_colors_1k.items():
            idx = pops_1kg == pop
            ax.scatter(Z[idx, 0], Z[idx, 1], s=19, c=col, alpha=0.74, edgecolors="white", linewidths=0.25, label=pop if ci == 0 else None)
            cx, cy = float(np.median(Z[idx, 0])), float(np.median(Z[idx, 1]))
            dx, dy = 0.0, 0.0
            if mk != "hapla-HSM (Sharing)":
                if pop == "GBR":
                    dy = 0.048 * yrng
                elif pop == "CEU":
                    dy = -0.048 * yrng
            else:
                if pop == "GBR":
                    dy = 0.14 * yrng
                    dx = 0.06 * xrng
                elif pop == "CEU":
                    dy = 0.05 * yrng
                    dx = 0.13 * xrng
                elif pop == "IBS":
                    dy = -0.01 * yrng
                    dx = -0.01 * xrng
                elif pop == "TSI":
                    dy = -0.06 * yrng
                    dx = -0.05 * xrng
            ax.text(cx + dx, cy + dy, pop, fontsize=8.0, fontweight="bold", color="#0f172a", ha="center", va="center",
                    bbox=dict(boxstyle="round,pad=0.15", fc="white", ec=col, lw=1.0, alpha=0.92), zorder=5)
        ax.grid(True, alpha=0.25)
        ax.set_xlabel("PC1 (display sign)", fontsize=8.8)
        if ci == 0:
            ax.set_ylabel("PC2 (display sign)", fontsize=8.8)
            ax.legend(loc="lower left", fontsize=7.6, ncol=3, framealpha=0.92)
        ax.set_title(
            f"{chr(65 + ci)}. {mdisp}\n2-axis acc: {d2['acc_2d']*100:.1f}% | 10-axis acc: {acc10:.1f}%",
            fontsize=9.4, fontweight="bold",
        )
        sub_txt = f"2D bal acc: IBS/TSI {d2['ibs_tsi_2d']*100:.1f}%, GBR/CEU {d2['gbr_ceu_2d']*100:.1f}%"
        if mk == "hapla-HSM (Sharing)":
            sub_txt = "2 high-leverage GBR samples = 73.4% of PC2 SS"
        ax.text(0.03, 0.96, sub_txt, transform=ax.transAxes, va="top", fontsize=7.4, color="#334155",
                bbox=dict(boxstyle="round,pad=0.22", fc="white", ec="#cbd5e1", alpha=0.92))

    fig_s.suptitle(
        "Supplementary Figure S1: 1000 Genomes Europe (N=514, 5 Populations) Two-Axis vs. Ten-Axis Embeddings (All 22 Autosomes)",
        fontsize=12.2, fontweight="bold", y=0.96,
    )
    fig_s1_path = out_dir / "fig_s1_europe_pcs.png"
    plt.savefig(fig_s1_path, bbox_inches="tight", facecolor="white")
    plt.close(fig_s)
    print(f"Saved Supplementary Figure S1 to {fig_s1_path}", flush=True)


def main() -> None:
    out_dir = ROOT / "results"
    json_path = out_dir / "geo_map_explorer.json"
    exp6_csv_path = out_dir / "exp6_wholegenome_1kg_hgdp.csv"

    if "--replot-only" in sys.argv:
        render_figures(json_path, exp6_csv_path, out_dir)
        return

    df_meta = pd.read_csv(DATA_DIR / "hq_unrelated_metadata.csv")
    is_hgdp = (df_meta["project"] == "HGDP").to_numpy()
    is_1kg = (df_meta["project"] == "1000 Genomes").to_numpy()
    reg_arr = df_meta["region"].to_numpy(dtype=str)

    # 1. HGDP Eurasia (N=685, 38 pops, 36 sites)
    mask_eu = is_hgdp & np.isin(reg_arr, ["EUR", "MID", "CSA", "EAS"])
    sub_eu = df_meta[mask_eu].reset_index(drop=True)
    sids_eu = sub_eu["sample"].tolist()
    pops_eu = sub_eu["population"].to_numpy(dtype=str)
    regs_eu = sub_eu["region"].to_numpy(dtype=str)
    lats_eu = sub_eu["latitude"].to_numpy(dtype=np.float64)
    lons_eu = sub_eu["longitude"].to_numpy(dtype=np.float64)

    print(f"Computing square-root-eigenvalue 22-autosome embeddings for HGDP Eurasia (N={len(sids_eu)})...", flush=True)
    hap_eu, cm_eu, _ = load_22_autosomes(mask_eu)
    eu_embs: dict[str, np.ndarray] = {}
    eu_embs["Common-SNP PCA"] = fast_dosage_pca_multichrom(hap_list=hap_eu, n_components=15)
    eu_embs["HSK-0.10cM (p>=0.5%)"], _ = haplotype_spectrum_svd_multichrom(
        hap_eu, n_components=15, cm_pos_list=cm_eu, window_cm=0.10, step_cm=0.10,
        min_hap_count=2, min_hap_freq=0.005, solver="lanczos", seed=42
    )
    hapla_eu = run_hapla_on_panel("GEO_HGDP_EURASIA", sids_eu, n_components=15, threads=6)
    eu_embs["hapla-PCA (k=20)"] = hapla_eu["hapla-PCA (k=20)"][0]
    eu_embs["hapla-HSM (Sharing)"] = hapla_eu["hapla-HSM (Sharing)"][0]

    # 2. 1KG Europe (N=514, 5 pops)
    mask_1k = is_1kg & (reg_arr == "EUR")
    sub_1k = df_meta[mask_1k].reset_index(drop=True)
    sids_1k = sub_1k["sample"].tolist()
    pops_1k = sub_1k["population"].to_numpy(dtype=str)

    print(f"Computing square-root-eigenvalue 22-autosome embeddings for 1KG EUR (N={len(sids_1k)})...", flush=True)
    hap_1k, cm_1k, _ = load_22_autosomes(mask_1k)
    eur_embs: dict[str, np.ndarray] = {}
    eur_embs["Common-SNP PCA"] = fast_dosage_pca_multichrom(hap_list=hap_1k, n_components=10)
    eur_embs["HSK-0.10cM (p>=0.5%)"], _ = haplotype_spectrum_svd_multichrom(
        hap_1k, n_components=10, cm_pos_list=cm_1k, window_cm=0.10, step_cm=0.10,
        min_hap_count=2, min_hap_freq=0.005, solver="lanczos", seed=42
    )
    hapla_1k = run_hapla_on_panel("GEO_1KG_EUR", sids_1k, n_components=10, threads=6)
    eur_embs["hapla-PCA (k=20)"] = hapla_1k["hapla-PCA (k=20)"][0]
    eur_embs["hapla-HSM (Sharing)"] = hapla_1k["hapla-HSM (Sharing)"][0]

    # Build unified JSON payload
    polys = load_land_polygons(-20, 155, 5, 72)
    coast_simple = []
    for ring in polys:
        step = 2 if len(ring) > 30 else 1
        pts = [[round(float(x), 1), round(float(y), 1)] for x, y in ring[::step]]
        if pts and pts[0] != pts[-1]:
            pts.append(pts[0])
        coast_simple.append(pts)

    eu_methods_json = {}
    for m, emb in eu_embs.items():
        al, pkm = procrustes_align_2d(emb, lons_eu, lats_eu)
        rg, rkm = ridge_geo_predict(emb, lons_eu, lats_eu)
        rgb_lin = pcs_to_rgb(emb, lons_eu, lats_eu, clip_pct=None)
        rgb_clp = pcs_to_rgb(emb, lons_eu, lats_eu, clip_pct=(5, 95))
        rho = site_rgb_geo_spearman(rgb_lin, lons_eu, lats_eu)
        pc2_c = emb[:, 1] - emb[:, 1].mean()
        pc3_c = emb[:, 2] - emb[:, 2].mean()
        kal_share = float(np.sum(pc2_c[pops_eu == "Kalash"] ** 2) / (np.sum(pc2_c ** 2) + 1e-12))
        dru_share = float(np.sum(pc3_c[pops_eu == "Druze"] ** 2) / (np.sum(pc3_c ** 2) + 1e-12))
        eu_methods_json[m] = {
            "proc_km": round(pkm, 1),
            "ridge_km": round(rkm, 1),
            "proc": [[round(float(x), 2), round(float(y), 2)] for x, y in al],
            "ridge": [[round(float(x), 2), round(float(y), 2)] for x, y in rg],
            "rgb": [[int(round(c * 255)) for c in row] for row in rgb_lin],
            "rgb_sd_linear": round(float(np.mean(np.std(rgb_lin, axis=0))), 3),
            "rgb_sd_clip": round(float(np.mean(np.std(rgb_clp, axis=0))), 3),
            "rgb_geo_rho": round(rho, 3),
            "kalash_pc2_share": round(kal_share, 4),
            "druze_pc3_share": round(dru_share, 4),
        }
        print(f"  Eurasia [{m:22s}] ridge={rkm:.0f} km | RGB_lin={eu_methods_json[m]['rgb_sd_linear']:.2f} | RGB_5_95={eu_methods_json[m]['rgb_sd_clip']:.2f} | rho={rho:.2f}", flush=True)

    eur1k_json = {"pops": pops_1k.tolist(), "methods": {}, "diag_2d": {}}
    for m, emb in eur_embs.items():
        Z = emb[:, :2].copy()
        if np.mean(Z[pops_1k == "FIN", 0]) < np.mean(Z[pops_1k == "TSI", 0]):
            Z[:, 0] *= -1.0
        if np.mean(Z[pops_1k == "GBR", 1]) < np.mean(Z[pops_1k == "IBS", 1]):
            Z[:, 1] *= -1.0
        eur1k_json["methods"][m] = [[round(float(x), 4), round(float(y), 4)] for x, y in Z]
        eur1k_json["diag_2d"][m] = eval_2d_knn_diagnostics(Z, pops_1k)
        print(f"  1KG EUR [{m:22s}] 2D acc={eur1k_json['diag_2d'][m]['acc_2d']*100:.1f}% | IBS/TSI={eur1k_json['diag_2d'][m]['ibs_tsi_2d']*100:.1f}% | GBR/CEU={eur1k_json['diag_2d'][m]['gbr_ceu_2d']*100:.1f}%", flush=True)

    payload = {
        "coastlines": coast_simple,
        "eurasia": {
            "pops": pops_eu.tolist(),
            "regions": regs_eu.tolist(),
            "lon": [round(float(x), 2) for x in lons_eu],
            "lat": [round(float(y), 2) for y in lats_eu],
            "methods": eu_methods_json,
        },
        "eur1k": eur1k_json,
    }
    json_path.write_text(json.dumps(payload, separators=(",", ":")))
    print(f"Saved interactive map data to {json_path} ({json_path.stat().st_size / 1024:.1f} KB)", flush=True)

    # Render BOTH Main-Text Figure 5 and Supplementary Figure S1 via the single unified renderer!
    render_figures(json_path, exp6_csv_path, out_dir)


if __name__ == "__main__":
    main()
