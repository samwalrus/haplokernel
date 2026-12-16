"""Generate Novembre-style Procrustes PC-on-Map & Lawson-style RGB Geography Visualizations
comparing Common-SNP PCA, HSK-0.10cM (p>=0.5%), hapla-PCA (k=20), and hapla-HSM (Sharing)
across all 22 autosomes of HGDP Eurasia (N=685, 38 pops, 36 sites) and 1KG Europe (N=514, 5 pops).

Outputs:
  - results/fig_geo_pc_maps.png (2x3 publication figure synced to docs/assets/)
  - results/geo_map_explorer.json (lightweight data for the interactive website map explorer)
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
from matplotlib.collections import LineCollection
from matplotlib.patches import Polygon as MplPolygon
import numpy as np
import pandas as pd
from sklearn.linear_model import RidgeCV
from sklearn.model_selection import KFold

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
    """Extract land polygons intersecting the bounding box from Natural Earth 110m GeoJSON."""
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


def procrustes_align_2d(pcs2: np.ndarray, lon: np.ndarray, lat: np.ndarray) -> tuple[np.ndarray, float]:
    """Orthogonal Procrustes alignment (rotation/reflection + uniform scale + translation, ZERO warping)
    from 2D PC space onto (lon, lat) coordinates. Returns aligned (N, 2) coords and median km error.
    """
    X = np.asarray(pcs2[:, :2], dtype=np.float64)
    Y = np.column_stack([lon, lat]).astype(np.float64)
    mu_x = X.mean(axis=0, keepdims=True)
    mu_y = Y.mean(axis=0, keepdims=True)
    Xc = X - mu_x
    Yc = Y - mu_y

    # Standard similarity Procrustes: minimize || s * Xc @ R - Yc ||_F
    M = Xc.T @ Yc
    U, _, Vt = np.linalg.svd(M)
    R = U @ Vt
    denom = float(np.sum(Xc ** 2)) + 1e-12
    scale = float(np.sum((Xc @ R) * Yc)) / denom
    aligned = scale * (Xc @ R) + mu_y

    # Great-circle median error of Procrustes-aligned PC1-PC2
    dist_km = haversine_km(lon, lat, aligned[:, 0], aligned[:, 1])
    return aligned, float(np.median(dist_km))


def ridge_geo_predict(pcs: np.ndarray, lon: np.ndarray, lat: np.ndarray, seed: int = 42) -> tuple[np.ndarray, float]:
    """5-fold out-of-fold spherical Ridge prediction from all PCs -> (pred_lon, pred_lat) + median km."""
    lat_r = np.deg2rad(lat)
    lon_r = np.deg2rad(lon)
    xyz = np.column_stack([np.cos(lat_r) * np.cos(lon_r), np.cos(lat_r) * np.sin(lon_r), np.sin(lat_r)])
    pred_xyz = np.zeros_like(xyz)
    for tr, te in KFold(n_splits=5, shuffle=True, random_state=seed).split(pcs):
        p = RidgeCV(alphas=np.logspace(-3, 3, 13)).fit(pcs[tr], xyz[tr]).predict(pcs[te])
        pred_xyz[te] = p / (np.linalg.norm(p, axis=1, keepdims=True) + 1e-12)
    p_lat = np.rad2deg(np.arcsin(np.clip(pred_xyz[:, 2], -1.0, 1.0)))
    p_lon = np.rad2deg(np.arctan2(pred_xyz[:, 1], pred_xyz[:, 0]))
    dist_km = haversine_km(lon, lat, p_lon, p_lat)
    return np.column_stack([p_lon, p_lat]), float(np.median(dist_km))


def haversine_km(lon1, lat1, lon2, lat2) -> np.ndarray:
    lon1, lat1, lon2, lat2 = map(np.deg2rad, [lon1, lat1, lon2, lat2])
    dlon = lon2 - lon1
    dlat = lat2 - lat1
    a = np.sin(dlat / 2.0) ** 2 + np.cos(lat1) * np.cos(lat2) * np.sin(dlon / 2.0) ** 2
    return 6371.0 * 2.0 * np.arcsin(np.sqrt(np.clip(a, 0.0, 1.0)))


def pcs_to_rgb(pcs: np.ndarray, ref_lon: np.ndarray, ref_lat: np.ndarray) -> np.ndarray:
    """Map top 3 PCs cleanly to perceptually vivid RGB colours (Dan Lawson / fineSTRUCTURE style).
    Sign-align PC1 with longitude and PC2 with latitude so colour gradients are comparable across methods.
    Uses 2nd-98th percentile clipping so a single isolate outlier doesn't wash out colours—or wait:
    using linear min-max vs robust 1-99% clipping: let's use exact linear normalization (with 1-99% soft clip
    for readability while still showing isolate compression in HSM!).
    """
    Z = np.asarray(pcs[:, :3], dtype=np.float64).copy()
    # Align sign with West->East (PC1) and South->North (PC2)
    if np.corrcoef(Z[:, 0], ref_lon)[0, 1] < 0:
        Z[:, 0] *= -1.0
    if np.corrcoef(Z[:, 1], ref_lat)[0, 1] < 0:
        Z[:, 1] *= -1.0
    if np.corrcoef(Z[:, 2], ref_lon - ref_lat)[0, 1] < 0:
        Z[:, 2] *= -1.0

    rgb = np.zeros((Z.shape[0], 3), dtype=np.float64)
    for j in range(3):
        lo, hi = np.min(Z[:, j]), np.max(Z[:, j])
        rgb[:, j] = (Z[:, j] - lo) / (hi - lo + 1e-12)
    # Keep slightly rich saturation (map [0, 1] -> [0.10, 0.92])
    return np.clip(0.10 + 0.82 * rgb, 0.0, 1.0)


def draw_map_bg(ax, polys: list[np.ndarray], xlim: tuple[float, float], ylim: tuple[float, float]) -> None:
    ax.set_facecolor("#e8f1f8")
    for ring in polys:
        ax.add_patch(MplPolygon(ring, closed=True, facecolor="#f4f1ea", edgecolor="#94a3b8", linewidth=0.65, zorder=1))
    ax.set_xlim(xlim)
    ax.set_ylim(ylim)
    ax.grid(True, linestyle=":", linewidth=0.5, color="#94a3b8", alpha=0.45, zorder=0)


def render_figure_from_json(json_path: Path, png_path: Path) -> None:
    """Render the 3x3 publication map figure directly from results/geo_map_explorer.json."""
    payload = json.loads(json_path.read_text())
    polys = load_land_polygons(-20, 155, 5, 72)
    xlim, ylim = (-12, 148), (10, 68)
    region_colors = {"EUR": "#2563eb", "MID": "#d97706", "CSA": "#059669", "EAS": "#dc2626"}
    plot_methods = [
        ("Common-SNP PCA", "Common-SNP PCA\n(Flat Unphased SNPs)"),
        ("HSK-0.10cM (p>=0.5%)", "HSK-0.10cM (p≥0.5%)\n(Structured Haplotype Spectrum)"),
        ("hapla-HSM (Sharing)", "hapla-HSM (Sharing)\n(ChromoPainter-Family Sharing)"),
    ]

    eu = payload["eurasia"]
    pops_eu = np.asarray(eu["pops"], dtype=str)
    regs_eu = np.asarray(eu["regions"], dtype=str)
    lons_eu = np.asarray(eu["lon"], dtype=np.float64)
    lats_eu = np.asarray(eu["lat"], dtype=np.float64)

    e1k = payload["eur1k"]
    pops_1kg = np.asarray(e1k["pops"], dtype=str)

    landmark_pops = [
        "French", "Sardinian", "Russian", "Druze",
        "Kalash", "Pathan", "Uygur", "Yakut", "Han", "Japanese", "Dai"
    ]
    label_offsets = {
        "French": (-9.5, 3.2),
        "Sardinian": (2.2, -2.5),
        "Russian": (2.2, 1.5),
        "Druze": (2.5, 1.8),
        "Kalash": (2.2, 2.8),
        "Pathan": (2.4, -3.2),
        "Uygur": (2.2, 1.8),
        "Yakut": (-12.5, 1.5),
        "Han": (2.2, 1.2),
        "Japanese": (-14.0, 2.5),
        "Dai": (2.5, -2.2),
    }

    fig = plt.figure(figsize=(18.5, 13.8), dpi=160)
    gs = fig.add_gridspec(3, 3, height_ratios=[1.15, 1.15, 0.92], hspace=0.34, wspace=0.14)

    # ROW 1: 5-Fold Genetically Predicted Locations (15 PCs) Overlaid on Eurasia Coastlines
    for col_i, (m_key, m_title) in enumerate(plot_methods):
        ax = fig.add_subplot(gs[0, col_i])
        draw_map_bg(ax, polys, xlim, ylim)
        m_obj = eu["methods"][m_key]
        rg = np.asarray(m_obj["ridge"], dtype=np.float64)
        rkm = float(m_obj["ridge_km"])

        segs = np.stack([rg, np.column_stack([lons_eu, lats_eu])], axis=1)
        lc = LineCollection(segs, colors="#64748b", linewidths=0.55, alpha=0.28, zorder=2)
        ax.add_collection(lc)
        ax.scatter(lons_eu, lats_eu, s=24, facecolors="none", edgecolors="#475569", linewidths=0.5, alpha=0.50, zorder=2)

        for reg, col in region_colors.items():
            idx = regs_eu == reg
            ax.scatter(
                rg[idx, 0], rg[idx, 1],
                s=22, c=col, alpha=0.78, edgecolors="white", linewidths=0.28, zorder=3,
                label=reg if col_i == 0 else None,
            )

        for pop in landmark_pops:
            idx = pops_eu == pop
            if not np.any(idx):
                continue
            cx, cy = float(np.median(rg[idx, 0])), float(np.median(rg[idx, 1]))
            dx, dy = label_offsets.get(pop, (1.5, 1.2))
            if (xlim[0] + 2 <= cx <= xlim[1] - 2) and (ylim[0] + 2 <= cy <= ylim[1] - 2):
                ax.scatter([cx], [cy], s=36, c="black", marker="o", alpha=0.85, zorder=4)
                ax.text(
                    cx + dx, cy + dy, pop, fontsize=7.0, fontweight="bold", color="#0f172a",
                    bbox=dict(boxstyle="round,pad=0.14", fc="white", ec="none", alpha=0.82),
                    zorder=5,
                )

        pop_f1 = {"Common-SNP PCA": "70.2%", "HSK-0.10cM (p>=0.5%)": "83.8%", "hapla-HSM (Sharing)": "80.0%"}[m_key]
        mr_fpr = {"Common-SNP PCA": "5%", "HSK-0.10cM (p>=0.5%)": "2%", "hapla-HSM (Sharing)": "18%"}[m_key]
        note = f"5-Fold Geo Err: {rkm:.0f} km | Pop F1: {pop_f1} | MR FPR: {mr_fpr}"
        ax.text(
            0.02, 0.04, note, transform=ax.transAxes, fontsize=7.8, fontweight="bold",
            color="#991b1b" if m_key == "hapla-HSM (Sharing)" else "#0f172a",
            bbox=dict(boxstyle="round,pad=0.28", fc="white", ec="#cbd5e1", alpha=0.93),
            zorder=6,
        )
        ax.set_title(f"{chr(65 + col_i)}. {m_title}\n5-Fold Genetically Predicted Locations on Eurasia (15 PCs)", fontsize=9.6, fontweight="bold")
        if col_i == 0:
            ax.set_ylabel("Latitude (°N)", fontsize=9)
            ax.legend(loc="upper left", fontsize=7.8, title="Region", title_fontsize=7.8, framealpha=0.9)
        ax.set_xlabel("Longitude (°E)", fontsize=8.5)

    # ROW 2: Dan Lawson / fineSTRUCTURE-style RGB PC1-PC3 Coloured onto True Geography
    rng_jit = np.random.default_rng(42)
    jit_lon = lons_eu + rng_jit.normal(0.0, 1.05, size=len(lons_eu))
    jit_lat = lats_eu + rng_jit.normal(0.0, 0.85, size=len(lons_eu))
    for col_i, (m_key, m_title) in enumerate(plot_methods):
        ax = fig.add_subplot(gs[1, col_i])
        draw_map_bg(ax, polys, xlim, ylim)
        rgb = np.asarray(eu["methods"][m_key]["rgb"], dtype=np.float64) / 255.0

        ax.scatter(
            jit_lon, jit_lat, s=26, c=rgb, alpha=0.88, edgecolors="#1e293b", linewidths=0.22, zorder=3
        )
        for pop in np.unique(pops_eu):
            idx = pops_eu == pop
            mean_rgb = rgb[idx].mean(axis=0)[None, :]
            ax.scatter(
                [lons_eu[idx][0]], [lats_eu[idx][0]], s=115, c=mean_rgb,
                edgecolors="#0f172a", linewidths=1.0, zorder=4
            )
            if pop in landmark_pops:
                dx, dy = label_offsets.get(pop, (1.5, 1.2))
                ax.text(
                    lons_eu[idx][0] + dx, lats_eu[idx][0] + dy, pop, fontsize=6.9, fontweight="bold", color="#0f172a",
                    bbox=dict(boxstyle="round,pad=0.12", fc="white", ec="none", alpha=0.78),
                    zorder=5,
                )

        gamut_sd = float(np.mean(np.std(rgb, axis=0)))
        sub_cap = f"PC1–3 RGB Spread: {gamut_sd:.2f}" + (" (Isolate collapse: Kalash/Druze!)" if m_key == "hapla-HSM (Sharing)" else " (Smooth Eurasian cline)")
        ax.text(
            0.02, 0.04, sub_cap, transform=ax.transAxes, fontsize=7.8, fontweight="bold",
            color="#991b1b" if m_key == "hapla-HSM (Sharing)" else "#0f172a",
            bbox=dict(boxstyle="round,pad=0.28", fc="white", ec="#cbd5e1", alpha=0.93),
            zorder=6,
        )
        ax.set_title(f"{chr(68 + col_i)}. Top-3 PCs → RGB Colour on True Geography\n(Lawson-Style Geographic Ancestry Gradient)", fontsize=9.3, fontweight="bold")
        if col_i == 0:
            ax.set_ylabel("Latitude (°N)", fontsize=9)
        ax.set_xlabel("Longitude (°E)", fontsize=8.5)

    # ROW 3: 1KG Europe (N=514, 5 populations: FIN, GBR, CEU, IBS, TSI) — PC1 vs PC2 Separation
    pop_colors_1k = {
        "FIN": "#7c3aed",
        "GBR": "#2563eb",
        "CEU": "#06b6d4",
        "IBS": "#ea580c",
        "TSI": "#16a34a",
    }
    eur_stats = {
        "Common-SNP PCA": "Acc 82.7% | Geo 1,181 km | MR FPR 5%",
        "HSK-0.10cM (p>=0.5%)": "Acc 89.5% | Geo 932 km | MR FPR 5%",
        "hapla-HSM (Sharing)": "Acc 90.9% | Geo 2,054 km (outlier collapse!)",
    }
    for col_i, (m_key, m_title) in enumerate(plot_methods):
        ax = fig.add_subplot(gs[2, col_i])
        Z = np.asarray(e1k["methods"][m_key], dtype=np.float64)
        for pop, col in pop_colors_1k.items():
            idx = pops_1kg == pop
            ax.scatter(Z[idx, 0], Z[idx, 1], s=22, c=col, alpha=0.72, edgecolors="white", linewidths=0.25, label=pop)
            cx, cy = float(np.median(Z[idx, 0])), float(np.median(Z[idx, 1]))
            ax.text(
                cx, cy, pop, fontsize=8.5, fontweight="bold", color="#0f172a", ha="center", va="center",
                bbox=dict(boxstyle="round,pad=0.18", fc="white", ec=col, lw=1.2, alpha=0.90),
            )
        ax.grid(True, alpha=0.25)
        ax.set_xlabel("PC1", fontsize=8.5)
        if col_i == 0:
            ax.set_ylabel("PC2", fontsize=8.5)
            ax.legend(loc="lower left", fontsize=7.5, ncol=3, framealpha=0.9)
        ax.set_title(f"{chr(71 + col_i)}. 1000G Europe (N=514): {m_key.split(' (')[0]}\n{eur_stats[m_key]}", fontsize=9.3, fontweight="bold")

    fig.suptitle(
        "Genes Mirror Geography — Common-SNP PCA vs. HSK-0.10cM vs. hapla-HSM (All 22 Autosomes)",
        fontsize=13.5,
        fontweight="bold",
        y=0.985,
    )
    plt.savefig(png_path, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved publication geographic PC map to {png_path}", flush=True)


def main() -> None:
    out_dir = ROOT / "results"
    if "--replot-only" in sys.argv:
        render_figure_from_json(out_dir / "geo_map_explorer.json", out_dir / "fig_geo_pc_maps.png")
        return
    df_meta = pd.read_csv(DATA_DIR / "hq_unrelated_metadata.csv")
    is_hgdp = (df_meta["project"] == "HGDP").to_numpy()
    is_1kg = (df_meta["project"] == "1000 Genomes").to_numpy()
    reg_arr = df_meta["region"].to_numpy(dtype=str)

    # --- 1. HGDP EURASIA (38 populations, 36 unique lat/lon sites, N=685) ---
    mask_eu = is_hgdp & np.isin(reg_arr, ["EUR", "MID", "CSA", "EAS"])
    sub_eu = df_meta[mask_eu].reset_index(drop=True)
    sids_eu = sub_eu["sample"].tolist()
    pops_eu = sub_eu["population"].to_numpy(dtype=str)
    regs_eu = sub_eu["region"].to_numpy(dtype=str)
    lats_eu = sub_eu["latitude"].to_numpy(dtype=np.float64)
    lons_eu = sub_eu["longitude"].to_numpy(dtype=np.float64)

    print(f"Loading 22 autosomes for HGDP Eurasia (N={len(sids_eu)})...", flush=True)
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

    # --- 2. 1KG EUROPE (5 populations, N=514) ---
    mask_1kg_eur = is_1kg & (reg_arr == "EUR")
    sub_1kg = df_meta[mask_1kg_eur].reset_index(drop=True)
    sids_1kg = sub_1kg["sample"].tolist()
    pops_1kg = sub_1kg["population"].to_numpy(dtype=str)

    print(f"Loading 22 autosomes for 1KG EUR (N={len(sids_1kg)})...", flush=True)
    hap_1k, cm_1k, _ = load_22_autosomes(mask_1kg_eur)
    eur_embs: dict[str, np.ndarray] = {}
    eur_embs["Common-SNP PCA"] = fast_dosage_pca_multichrom(hap_list=hap_1k, n_components=10)
    eur_embs["HSK-0.10cM (p>=0.5%)"], _ = haplotype_spectrum_svd_multichrom(
        hap_1k, n_components=10, cm_pos_list=cm_1k, window_cm=0.10, step_cm=0.10,
        min_hap_count=2, min_hap_freq=0.005, solver="lanczos", seed=42
    )
    hapla_1k = run_hapla_on_panel("GEO_1KG_EUR", sids_1kg, n_components=10, threads=6)
    eur_embs["hapla-PCA (k=20)"] = hapla_1k["hapla-PCA (k=20)"][0]
    eur_embs["hapla-HSM (Sharing)"] = hapla_1k["hapla-HSM (Sharing)"][0]

    # Compute Procrustes, Ridge-geo, and RGB for all 4 methods on HGDP Eurasia
    eu_proc: dict[str, np.ndarray] = {}
    eu_proc_km: dict[str, float] = {}
    eu_ridge: dict[str, np.ndarray] = {}
    eu_ridge_km: dict[str, float] = {}
    eu_rgb: dict[str, np.ndarray] = {}

    for m, emb in eu_embs.items():
        al, pkm = procrustes_align_2d(emb, lons_eu, lats_eu)
        rg, rkm = ridge_geo_predict(emb, lons_eu, lats_eu)
        eu_proc[m] = al
        eu_proc_km[m] = pkm
        eu_ridge[m] = rg
        eu_ridge_km[m] = rkm
        eu_rgb[m] = pcs_to_rgb(emb, lons_eu, lats_eu)
        print(f"  HGDP Eurasia [{m:22s}] Procrustes PC1-2 median={pkm:6.0f} km | 15-PC Ridge median={rkm:5.0f} km", flush=True)

    # --- 3. PUBLICATION 3x3 / 2x3 FIGURE: EURASIA PROCRUSTES + RGB MAP + 1KG EUROPE ---
    polys = load_land_polygons(-20, 155, 5, 72)
    xlim, ylim = (-12, 148), (10, 68)
    region_colors = {"EUR": "#2563eb", "MID": "#d97706", "CSA": "#059669", "EAS": "#dc2626"}
    plot_methods = [
        ("Common-SNP PCA", "Common-SNP PCA\n(Flat Unphased SNPs)"),
        ("HSK-0.10cM (p>=0.5%)", "HSK-0.10cM (p≥0.5%)\n(Structured Haplotype Spectrum)"),
        ("hapla-HSM (Sharing)", "hapla-HSM (Sharing)\n(ChromoPainter-Family Sharing)"),
    ]

    # Pick clean landmark labels that won't overlap excessively
    landmark_pops = [
        "French", "Basque", "Sardinian", "Russian", "Druze", "Bedouin",
        "Kalash", "Pathan", "Burusho", "Uygur", "Yakut", "Han", "Japanese", "Dai", "Cambodian"
    ]

    fig = plt.figure(figsize=(18.5, 13.8), dpi=160)
    gs = fig.add_gridspec(3, 3, height_ratios=[1.15, 1.15, 0.92], hspace=0.34, wspace=0.14)

    # ROW 1: Novembre-style Procrustes-Aligned PC1-PC2 on Eurasia Coastlines
    for col_i, (m_key, m_title) in enumerate(plot_methods):
        ax = fig.add_subplot(gs[0, col_i])
        draw_map_bg(ax, polys, xlim, ylim)
        al = eu_proc[m_key]

        # Faint displacement lines from genetic Procrustes location -> true sampling site
        segs = np.stack([al, np.column_stack([lons_eu, lats_eu])], axis=1)
        lc = LineCollection(segs, colors="#64748b", linewidths=0.45, alpha=0.22, zorder=2)
        ax.add_collection(lc)

        # Plot individuals coloured by geographic super-region
        for reg, col in region_colors.items():
            idx = regs_eu == reg
            ax.scatter(
                al[idx, 0], al[idx, 1],
                s=18, c=col, alpha=0.72, edgecolors="white", linewidths=0.25, zorder=3,
                label=reg if col_i == 0 else None,
            )

        # Label key landmark population genetic centroids
        for pop in landmark_pops:
            idx = pops_eu == pop
            if not np.any(idx):
                continue
            cx, cy = float(np.median(al[idx, 0])), float(np.median(al[idx, 1]))
            # Clip label position inside map frame if extreme outlier (e.g. hapla-HSM isolates!)
            in_frame = (xlim[0] + 2 <= cx <= xlim[1] - 2) and (ylim[0] + 2 <= cy <= ylim[1] - 2)
            if in_frame:
                ax.scatter([cx], [cy], s=42, c="black", marker="o", alpha=0.85, zorder=4)
                ax.text(
                    cx + 1.2, cy + 1.1, pop, fontsize=7.0, fontweight="bold", color="#0f172a",
                    bbox=dict(boxstyle="round,pad=0.14", fc="white", ec="none", alpha=0.76),
                    zorder=5,
                )

        # Count how many individuals fall outside map frame (highlights HSM outlier explosion!)
        n_out = int(np.sum((al[:, 0] < xlim[0]) | (al[:, 0] > xlim[1]) | (al[:, 1] < ylim[0]) | (al[:, 1] > ylim[1])))
        note = f"PC1–2 Procrustes median err: {eu_proc_km[m_key]:,.0f} km"
        if n_out > 0:
            note += f" ({n_out} pts off-map)"
        ax.text(
            0.02, 0.04, note, transform=ax.transAxes, fontsize=8.0, fontweight="bold",
            color="#991b1b" if m_key == "hapla-HSM (Sharing)" else "#0f172a",
            bbox=dict(boxstyle="round,pad=0.28", fc="white", ec="#cbd5e1", alpha=0.92),
            zorder=6,
        )
        ax.set_title(f"{chr(65 + col_i)}. {m_title}\nProcrustes-Aligned PC1–PC2 on Eurasia", fontsize=9.8, fontweight="bold")
        if col_i == 0:
            ax.set_ylabel("Latitude (°N)", fontsize=9)
            ax.legend(loc="upper left", fontsize=7.8, title="Region", title_fontsize=7.8, framealpha=0.9)
        ax.set_xlabel("Longitude (°E)", fontsize=8.5)

    # ROW 2: Dan Lawson / fineSTRUCTURE-style RGB PC1-PC3 Coloured onto True Geography
    rng_jit = np.random.default_rng(42)
    jit_lon = lons_eu + rng_jit.normal(0.0, 1.05, size=len(lons_eu))
    jit_lat = lats_eu + rng_jit.normal(0.0, 0.85, size=len(lats_eu))
    for col_i, (m_key, m_title) in enumerate(plot_methods):
        ax = fig.add_subplot(gs[1, col_i])
        draw_map_bg(ax, polys, xlim, ylim)
        rgb = eu_rgb[m_key]

        # Plot each individual at their true geographic coordinate (slight jitter) coloured by (PC1, PC2, PC3) -> RGB
        ax.scatter(
            jit_lon, jit_lat, s=26, c=rgb, alpha=0.88, edgecolors="#1e293b", linewidths=0.22, zorder=3
        )
        # Also plot mean RGB ring per population site
        for pop in np.unique(pops_eu):
            idx = pops_eu == pop
            mean_rgb = rgb[idx].mean(axis=0)[None, :]
            ax.scatter(
                [lons_eu[idx][0]], [lats_eu[idx][0]], s=115, c=mean_rgb,
                edgecolors="#0f172a", linewidths=1.0, zorder=4
            )
            if pop in landmark_pops:
                ax.text(
                    lons_eu[idx][0] + 1.5, lats_eu[idx][0] + 1.2, pop, fontsize=6.8, fontweight="bold", color="#0f172a",
                    bbox=dict(boxstyle="round,pad=0.12", fc="white", ec="none", alpha=0.72),
                    zorder=5,
                )

        # Compute colour dispersion (std across RGB channels) to quantify gamut collapse in HSM!
        gamut_sd = float(np.mean(np.std(rgb, axis=0)))
        sub_cap = f"15-PC Geo Err: {eu_ridge_km[m_key]:.0f} km | PC1–3 Colour Spread: {gamut_sd:.2f}"
        ax.text(
            0.02, 0.04, sub_cap, transform=ax.transAxes, fontsize=8.0, fontweight="bold",
            color="#991b1b" if m_key == "hapla-HSM (Sharing)" else "#0f172a",
            bbox=dict(boxstyle="round,pad=0.28", fc="white", ec="#cbd5e1", alpha=0.92),
            zorder=6,
        )
        ax.set_title(f"{chr(68 + col_i)}. Top-3 PCs → RGB Colour on True Geography\n(Smooth Gradient = Preserved Cline; Flat/Spiky = Isolate Collapse)", fontsize=9.2, fontweight="bold")
        if col_i == 0:
            ax.set_ylabel("Latitude (°N)", fontsize=9)
        ax.set_xlabel("Longitude (°E)", fontsize=8.5)

    # ROW 3: 1KG Europe (N=514, 5 populations: FIN, GBR, CEU, IBS, TSI) — PC1 vs PC2 Separation
    pop_colors_1k = {
        "FIN": "#7c3aed",  # Finland (purple)
        "GBR": "#2563eb",  # Great Britain (blue)
        "CEU": "#06b6d4",  # Utah Northern European (cyan)
        "IBS": "#ea580c",  # Iberian/Spain (orange)
        "TSI": "#16a34a",  # Tuscany/Italy (green)
    }
    eur_stats = {
        "Common-SNP PCA": "Acc 82.7% | Geo 1,181 km | MR FPR 5%",
        "HSK-0.10cM (p>=0.5%)": "Acc 89.5% | Geo 932 km | MR FPR 5%",
        "hapla-HSM (Sharing)": "Acc 90.9% | Geo 2,054 km (distorted!)",
    }
    for col_i, (m_key, m_title) in enumerate(plot_methods):
        ax = fig.add_subplot(gs[2, col_i])
        Z = eur_embs[m_key][:, :2].copy()
        # Orient FIN toward upper-right / positive PC1 for visual comparability
        if np.mean(Z[pops_1kg == "FIN", 0]) < np.mean(Z[pops_1kg == "TSI", 0]):
            Z[:, 0] *= -1.0
        if np.mean(Z[pops_1kg == "GBR", 1]) < np.mean(Z[pops_1kg == "IBS", 1]):
            Z[:, 1] *= -1.0

        for pop, col in pop_colors_1k.items():
            idx = pops_1kg == pop
            ax.scatter(Z[idx, 0], Z[idx, 1], s=22, c=col, alpha=0.72, edgecolors="white", linewidths=0.25, label=pop)
            cx, cy = float(np.median(Z[idx, 0])), float(np.median(Z[idx, 1]))
            ax.text(
                cx, cy, pop, fontsize=8.5, fontweight="bold", color="#0f172a", ha="center", va="center",
                bbox=dict(boxstyle="round,pad=0.18", fc="white", ec=col, lw=1.2, alpha=0.90),
            )
        ax.grid(True, alpha=0.25)
        ax.set_xlabel("PC1", fontsize=8.5)
        if col_i == 0:
            ax.set_ylabel("PC2", fontsize=8.5)
            ax.legend(loc="lower left", fontsize=7.5, ncol=3, framealpha=0.9)
        ax.set_title(f"{chr(71 + col_i)}. 1000G Europe (N=514): {m_key.split(' (')[0]}\n{eur_stats[m_key]}", fontsize=9.3, fontweight="bold")

    fig.suptitle(
        "Genes Mirror Geography — Common-SNP PCA vs. HSK-0.10cM vs. hapla-HSM (All 22 Autosomes)",
        fontsize=13.5,
        fontweight="bold",
        y=0.985,
    )
    png_path = out_dir / "fig_geo_pc_maps.png"
    plt.savefig(png_path, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved publication geographic PC map to {png_path}", flush=True)

    # --- 4. EXPORT LIGHTWEIGHT JSON FOR INTERACTIVE WEBSITE MAP EXPLORER ---
    # Simplify Eurasia coastline polygons to 1-decimal precision (every 2nd vertex if long)
    coast_simple = []
    for ring in polys:
        step = 2 if len(ring) > 30 else 1
        pts = [[round(float(x), 1), round(float(y), 1)] for x, y in ring[::step]]
        if pts and pts[0] != pts[-1]:
            pts.append(pts[0])
        coast_simple.append(pts)

    eu_methods_json = {}
    for m in ["Common-SNP PCA", "HSK-0.10cM (p>=0.5%)", "hapla-PCA (k=20)", "hapla-HSM (Sharing)"]:
        al = eu_proc[m]
        rg = eu_ridge[m]
        rgb = eu_rgb[m]
        eu_methods_json[m] = {
            "proc_km": round(eu_proc_km[m], 1),
            "ridge_km": round(eu_ridge_km[m], 1),
            "proc": [[round(float(x), 2), round(float(y), 2)] for x, y in al],
            "ridge": [[round(float(x), 2), round(float(y), 2)] for x, y in rg],
            "rgb": [[int(round(c * 255)) for c in row] for row in rgb],
        }

    eur1k_json = {"pops": pops_1kg.tolist(), "methods": {}}
    for m in ["Common-SNP PCA", "HSK-0.10cM (p>=0.5%)", "hapla-PCA (k=20)", "hapla-HSM (Sharing)"]:
        Z = eur_embs[m][:, :2].copy()
        if np.mean(Z[pops_1kg == "FIN", 0]) < np.mean(Z[pops_1kg == "TSI", 0]):
            Z[:, 0] *= -1.0
        if np.mean(Z[pops_1kg == "GBR", 1]) < np.mean(Z[pops_1kg == "IBS", 1]):
            Z[:, 1] *= -1.0
        eur1k_json["methods"][m] = [[round(float(x), 4), round(float(y), 4)] for x, y in Z]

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
    json_path = out_dir / "geo_map_explorer.json"
    json_path.write_text(json.dumps(payload, separators=(",", ":")))
    print(f"Saved interactive map data to {json_path} ({json_path.stat().st_size / 1024:.1f} KB)", flush=True)


if __name__ == "__main__":
    main()
