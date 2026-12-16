"""Experiment 3 (Phase 2): Real Human Haplotypes Benchmark on 1000 Genomes 30x (chr21 + chr22).

Evaluates Common-SNP PCA, WGS Rare-SNP PCA, HSK-k (k=5,10,20,40), Multi-Scale HSK,
Dual-Scale PCs (HSK-1 + HSK-20), and non-linear embeddings (RBF-KPCA, Isomap, UMAP, AE)
across:
  1. Within-Europe (EUR: CEU, GBR, FIN, IBS, TSI; N=503) + Latitude-confounded GWAS & MR
  2. Within-East-Asia (EAS: CHB, CHS, CDX, JPT, KHV; N=504) + Latitude-confounded GWAS & MR
  3. Within-Africa (AFR: YRI, ESN, GWD, MSL, LWK, ACB, ASW; N=661)
  4. Global 26-Population Hierarchy (ALL: N=2,504; 5 superpopulations & 26 subpopulations)
"""

from __future__ import annotations

import os
import sys
import time
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", "/tmp/mplconfig")

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import f1_score
from sklearn.model_selection import StratifiedKFold
from sklearn.neighbors import KNeighborsClassifier

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from haplokernel.embeddings import (
    bottleneck_autoencoder_embedding,
    isomap_on_snps,
    rbf_kpca_on_snps,
    umap_embedding,
)
from haplokernel.gwas_mr import (
    evaluate_confounded_gwas,
    evaluate_confounded_mr,
    evaluate_structure_recovery,
)
from haplokernel.kernels import (
    haplotype_spectrum_grm_multichrom,
    kernel_pca_from_gram,
    multiscale_haplotype_grm_multichrom,
    snp_dosage_grm,
)
from haplokernel.realdata import load_1kg_cache, parse_1kg_vcfs_to_cache


def eval_pop_classification(
    emb: np.ndarray, labels: np.ndarray, seed: int = 42
) -> tuple[float, float]:
    """5-fold stratified CV k-NN classification accuracy and macro-F1."""
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=seed)
    preds = np.empty_like(labels)
    for tr, te in skf.split(emb, labels):
        knn = KNeighborsClassifier(n_neighbors=7)
        knn.fit(emb[tr], labels[tr])
        preds[te] = knn.predict(emb[te])
    acc = float(np.mean(preds == labels))
    macro_f1 = float(f1_score(labels, preds, average="macro"))
    return acc, macro_f1


def run_panel_benchmark(
    panel_name: str,
    hap_list: list[np.ndarray],
    common_dosages: np.ndarray,
    rare_dosages: np.ndarray,
    pops: np.ndarray,
    super_pops: np.ndarray,
    coords: np.ndarray,
    run_gwas_mr: bool = True,
    n_comp: int = 10,
    seed: int = 42,
) -> tuple[pd.DataFrame, dict[str, np.ndarray]]:
    t0 = time.time()
    n_ind = common_dosages.shape[0]

    # Filter SNPs polymorphic *within this panel* (e.g., within EUR or within EAS)
    hap_panel = []
    common_d_list = []
    for H_chr in hap_list:
        d_c = H_chr[:, 0, :] + H_chr[:, 1, :]
        af = d_c.mean(axis=0) / 2.0
        maf = np.minimum(af, 1.0 - af)
        keep = maf >= 0.05
        hap_panel.append(H_chr[:, :, keep])
        common_d_list.append(d_c[:, keep])

    D_common = np.concatenate(common_d_list, axis=1)
    af_c = D_common.mean(axis=0) / 2.0
    mafs_common = np.minimum(af_c, 1.0 - af_c)

    af_r = rare_dosages.mean(axis=0) / 2.0
    mafs_r = np.minimum(af_r, 1.0 - af_r)
    rare_keep = (mafs_r >= 0.002) & (mafs_r < 0.05)
    D_rare = rare_dosages[:, rare_keep]
    mafs_rare = mafs_r[rare_keep]

    print(
        f"\n=== Panel {panel_name}: N={n_ind}, {len(np.unique(pops))} pops, "
        f"{D_common.shape[1]} common SNPs (MAF>=0.05), {D_rare.shape[1]} rare SNPs ===",
        flush=True,
    )

    embeddings: dict[str, np.ndarray | None] = {}
    runtimes: dict[str, float] = {}

    def rec(name: str, emb: np.ndarray, dt: float) -> None:
        embeddings[name] = emb
        runtimes[name] = dt
        print(f"  [{name:26s}] {dt:5.2f}s", flush=True)

    # 1. Common-SNP PCA (array-density common SNPs)
    t = time.time()
    K_common = snp_dosage_grm(D_common, mafs_common, min_maf=0.05)
    pcs_common_30, _ = kernel_pca_from_gram(K_common, n_components=30)
    rec("Common-SNP PCA", pcs_common_30[:, :n_comp], time.time() - t)

    # 2. Rare-SNP PCA (WGS rare variants)
    t = time.time()
    K_rare = snp_dosage_grm(D_rare, mafs_rare, min_maf=0.002, max_maf=0.05)
    pcs_rare, _ = kernel_pca_from_gram(K_rare, n_components=n_comp)
    rec("Rare-SNP PCA (WGS)", pcs_rare, time.time() - t)

    # 3. Single-scale HSK-k (Common SNPs ONLY!)
    hsk_cache: dict[int, np.ndarray] = {}
    for k in [5, 10, 20, 40]:
        t = time.time()
        K_k, _ = haplotype_spectrum_grm_multichrom(
            hap_panel, window_size=k, stride=max(1, k // 2), standardize=True, min_hap_count=2
        )
        pcs_k, _ = kernel_pca_from_gram(K_k, n_components=n_comp)
        hsk_cache[k] = pcs_k
        rec(f"HSK-{k} (Common)", pcs_k, time.time() - t)

    # 4. Multi-Scale HSK & Dual-Scale PCs (top half ancient HSK-1 + top half recent HSK-20)
    t = time.time()
    K_ms = multiscale_haplotype_grm_multichrom(
        hap_panel, window_sizes=(1, 10, 30), standardize=True, min_hap_count=2
    )
    pcs_ms, _ = kernel_pca_from_gram(K_ms, n_components=n_comp)
    rec("MS-HSK (1,10,30)", pcs_ms, time.time() - t)

    half = n_comp // 2
    dual_pcs = np.column_stack([pcs_common_30[:, :half], hsk_cache[20][:, : n_comp - half]])
    rec("Dual-Scale (SNP+HSK20)", dual_pcs, 0.01)

    # 5. Non-linear embeddings (Slice of Angle B)
    # For Global N=2504, run RBF-KPCA/Isomap on top 50 SNP PCs if N>1000 for speed, else raw SNPs
    if n_ind <= 1000:
        t = time.time()
        rec("RBF-KPCA (SNPs)", rbf_kpca_on_snps(D_common, mafs_common, n_components=n_comp), time.time() - t)
        t = time.time()
        rec("Isomap (SNPs)", isomap_on_snps(D_common, mafs_common, n_components=n_comp), time.time() - t)
    else:
        from sklearn.decomposition import KernelPCA
        from scipy.spatial.distance import pdist
        t = time.time()
        pcs50, _ = kernel_pca_from_gram(K_common, n_components=50)
        med_sq = float(np.median(pdist(pcs50, metric="sqeuclidean")))
        emb_rbf = KernelPCA(n_components=n_comp, kernel="rbf", gamma=1.0 / (med_sq + 1e-12)).fit_transform(pcs50)
        rec("RBF-KPCA (SNPs)", emb_rbf, time.time() - t)

    t = time.time()
    rec("UMAP (SNP PCs)", umap_embedding(pcs_common_30, n_components=n_comp, seed=seed), time.time() - t)
    t = time.time()
    rec("UMAP (HSK-20)", umap_embedding(hsk_cache[20], n_components=n_comp, seed=seed), time.time() - t)
    t = time.time()
    rec("Autoencoder (SNP PCs)", bottleneck_autoencoder_embedding(pcs_common_30, n_components=n_comp, hidden_dim=48, seed=seed), time.time() - t)

    # Prepare balanced real-genome GWAS/MR evaluation panel (if requested)
    if run_gwas_mr:
        c_step = max(1, D_common.shape[1] // 10000)
        r_step = max(1, D_rare.shape[1] // 10000)
        D_eval = np.concatenate([D_common[:, ::c_step], D_rare[:, ::r_step]], axis=1)
        mafs_eval = np.concatenate([mafs_common[::c_step], mafs_rare[::r_step]])

        # Real-world North-South latitude environmental confounder!
        lat = coords[:, 0]
        env_lat = (lat - lat.mean()) / (lat.std() + 1e-8)

    _, pop_int = np.unique(pops, return_inverse=True)

    eval_list: list[tuple[str, np.ndarray | None]] = [("Unadjusted", None)] + list(embeddings.items())
    if run_gwas_mr:
        eval_list.append(("Oracle Coords", coords))

    rows = []
    for name, cov in eval_list:
        row: dict[str, float | str] = {
            "panel": panel_name,
            "method": name,
            "runtime_s": runtimes.get(name, 0.0),
        }
        if cov is not None:
            acc, mf1 = eval_pop_classification(cov, pops, seed=seed)
            row["pop_acc"] = acc
            row["pop_macro_f1"] = mf1
            if len(np.unique(super_pops)) > 1:
                s_acc, _ = eval_pop_classification(cov, super_pops, seed=seed)
                row["super_pop_acc"] = s_acc
            else:
                row["super_pop_acc"] = np.nan
            s_met = evaluate_structure_recovery(cov, coords, pop_int, seed=seed)
            row["geo_r2"] = s_met["spatial_r2"]
        else:
            row["pop_acc"] = 1.0 / len(np.unique(pops))
            row["pop_macro_f1"] = 0.0
            row["super_pop_acc"] = np.nan
            row["geo_r2"] = 0.0

        if run_gwas_mr:
            g_res = evaluate_confounded_gwas(D_eval, mafs_eval, env_lat, cov, n_causal=20, seed=seed)
            row["lat_lambda_all"] = g_res["lambda_gc_all"]
            row["lat_lambda_rare"] = g_res["lambda_gc_rare"]
            row["lat_causal_power"] = g_res["causal_power_001"]

            mr_res = evaluate_confounded_mr(
                D_eval, mafs_eval, pop_int, env_lat, cov,
                true_beta_xy=0.0, n_instruments=15, n_replicates=25, seed=seed + 50
            )
            row["mr_null_abs_bias"] = mr_res["mr_gwas_abs_bias"]
            row["mr_null_fpr05"] = mr_res["mr_gwas_fpr05"]

        rows.append(row)

    df = pd.DataFrame(rows)
    print(f"\n--- {panel_name} RESULTS (total {time.time() - t0:.1f}s) ---", flush=True)
    show_cols = [c for c in ["method", "pop_acc", "pop_macro_f1", "super_pop_acc", "geo_r2", "lat_lambda_all", "lat_lambda_rare", "lat_causal_power", "mr_null_abs_bias", "mr_null_fpr05"] if c in df.columns]
    print(df[show_cols].to_string(index=False, float_format=lambda x: f"{x:.3f}"), flush=True)
    return df, embeddings


def main() -> None:
    data_dir = ROOT / "data" / "1kg"
    out_dir = ROOT / "results"
    out_dir.mkdir(parents=True, exist_ok=True)
    cache_path = data_dir / "chr21_22_cache.npz"

    if not cache_path.exists():
        parse_1kg_vcfs_to_cache(
            vcf_paths=[data_dir / "chr21.vcf.gz", data_dir / "chr22.vcf.gz"],
            panel_path=data_dir / "samples.panel",
            cache_path=cache_path,
            common_thin=3,   # ~30,000-40,000 common SNPs across chr21+22 (~400 SNPs/Mb array density)
            rare_thin=6,     # ~40,000-60,000 rare WGS SNPs across chr21+22
        )

    ds = load_1kg_cache(cache_path)
    print(
        f"Loaded 1000G cache: N={ds.samples.size} unrelated samples, "
        f"common SNPs={ds.common_dosages.shape[1]}, rare SNPs={ds.rare_dosages.shape[1]}",
        flush=True,
    )

    dfs = []
    emb_store: dict[str, dict[str, np.ndarray]] = {}
    meta_store: dict[str, np.ndarray] = {}

    # 1. Within-EUR, Within-EAS, Within-AFR (with real latitude-confounded GWAS & MR on EUR & EAS!)
    for sp, do_gwas in [("EUR", True), ("EAS", True), ("AFR", False)]:
        mask = ds.super_pops == sp
        df_sp, embs_sp = run_panel_benchmark(
            panel_name=sp,
            hap_list=[H[mask] for H in ds.common_haps],
            common_dosages=ds.common_dosages[mask],
            rare_dosages=ds.rare_dosages[mask],
            pops=ds.pops[mask],
            super_pops=ds.super_pops[mask],
            coords=ds.coords[mask],
            run_gwas_mr=do_gwas,
            n_comp=10,
        )
        dfs.append(df_sp)
        emb_store[sp] = embs_sp
        meta_store[sp] = ds.pops[mask]

    # 2. Global 26-population hierarchy (N=2,504; 20 components to span 5 superpops + 26 subpops!)
    df_all, embs_all = run_panel_benchmark(
        panel_name="GLOBAL_26",
        hap_list=ds.common_haps,
        common_dosages=ds.common_dosages,
        rare_dosages=ds.rare_dosages,
        pops=ds.pops,
        super_pops=ds.super_pops,
        coords=ds.coords,
        run_gwas_mr=False,
        n_comp=20,
    )
    dfs.append(df_all)
    emb_store["GLOBAL_26"] = embs_all
    meta_store["GLOBAL_26"] = ds.pops

    df_full = pd.concat(dfs, ignore_index=True)
    df_full.to_csv(out_dir / "exp3_1000g_benchmark.csv", index=False)

    make_1kg_figure(df_full, emb_store, meta_store, out_dir / "exp3_1000g_summary.png")
    print(f"\nSaved Phase 2 1000 Genomes outputs to {out_dir}", flush=True)


def make_1kg_figure(
    df_full: pd.DataFrame,
    emb_store: dict[str, dict[str, np.ndarray]],
    meta_store: dict[str, np.ndarray],
    out_path: Path,
) -> None:
    fig = plt.figure(figsize=(17, 11), dpi=150)
    gs = fig.add_gridspec(2, 3, hspace=0.38, wspace=0.28)

    # Row 1: Real Human 2D Embeddings — EUR (Common-SNP PCA vs HSK-20) & EAS (HSK-20)
    eur_pops = meta_store["EUR"]
    eas_pops = meta_store["EAS"]
    eur_colors = {"FIN": "#1f77b4", "GBR": "#2ca02c", "CEU": "#ff7f0e", "IBS": "#d62728", "TSI": "#9467bd"}
    eas_colors = {"JPT": "#1f77b4", "CHB": "#ff7f0e", "CHS": "#2ca02c", "CDX": "#d62728", "KHV": "#9467bd"}

    for idx, (panel, m_key, p_arr, cmap, title) in enumerate([
        ("EUR", "Common-SNP PCA", eur_pops, eur_colors, "A. Real 1000G EUR — Common-SNP PCA"),
        ("EUR", "HSK-20 (Common)", eur_pops, eur_colors, "B. Real 1000G EUR — HSK-20 (Common SNPs)"),
        ("EAS", "HSK-20 (Common)", eas_pops, eas_colors, "C. Real 1000G EAS — HSK-20 (Common SNPs)"),
    ]):
        ax = fig.add_subplot(gs[0, idx])
        emb = emb_store[panel][m_key]
        for pop_name, col in cmap.items():
            m = p_arr == pop_name
            ax.scatter(emb[m, 0], emb[m, 1], c=col, label=pop_name, s=16, alpha=0.8, edgecolors="none")
        acc = df_full[(df_full["panel"] == panel) & (df_full["method"] == m_key)]["pop_acc"].values[0]
        ax.set_title(f"{title}\n5-Fold Pop Acc = {acc:.1%}", fontsize=10, fontweight="bold")
        ax.set_xlabel("PC 1")
        ax.set_ylabel("PC 2")
        ax.legend(fontsize=8, markerscale=1.3, frameon=True)
        ax.grid(alpha=0.2)

    # Row 2 Col 0: Fine-Scale Population Classification Accuracy across EUR, EAS, AFR, GLOBAL_26
    ax3 = fig.add_subplot(gs[1, 0])
    panels = ["EUR", "EAS", "AFR", "GLOBAL_26"]
    show_m = [
        ("Common-SNP PCA", "#ff7f0e"),
        ("Rare-SNP PCA (WGS)", "#2ca02c"),
        ("HSK-10 (Common)", "#6baed6"),
        ("HSK-20 (Common)", "#1f77b4"),
        ("Dual-Scale (SNP+HSK20)", "#0b3c5d"),
        ("UMAP (SNP PCs)", "#8c564b"),
        ("Autoencoder (SNP PCs)", "#e377c2"),
    ]
    x = np.arange(len(panels))
    w = 0.80 / len(show_m)
    for i, (m, c) in enumerate(show_m):
        vals = [df_full[(df_full["panel"] == p) & (df_full["method"] == m)]["pop_acc"].values[0] for p in panels]
        ax3.bar(x + (i - (len(show_m) - 1) / 2.0) * w, vals, width=w * 0.9, color=c, label=m, alpha=0.9)
    ax3.set_xticks(x)
    ax3.set_xticklabels(["EUR\n(5 pops)", "EAS\n(5 pops)", "AFR\n(7 pops)", "Global\n(26 pops)"], fontsize=8.5, fontweight="bold")
    ax3.set_ylabel("5-Fold Stratified k-NN Accuracy ↑")
    ax3.set_title("D. Fine-Scale Real Population Accuracy\n(1000G Phase 3 chr21+22)", fontsize=10, fontweight="bold")
    ax3.legend(fontsize=7, loc="lower left", ncol=2)
    ax3.grid(axis="y", alpha=0.25)

    # Row 2 Col 1: Real-Genome Latitude-Confounded GWAS Inflation (EUR & EAS)
    ax4 = fig.add_subplot(gs[1, 1])
    gwas_panels = ["EUR", "EAS"]
    xg = np.arange(len(gwas_panels))
    gwas_m = [
        ("Unadjusted", "#7f7f7f"),
        ("Common-SNP PCA", "#ff7f0e"),
        ("Rare-SNP PCA (WGS)", "#2ca02c"),
        ("HSK-20 (Common)", "#1f77b4"),
        ("Dual-Scale (SNP+HSK20)", "#0b3c5d"),
        ("UMAP (SNP PCs)", "#8c564b"),
        ("Autoencoder (SNP PCs)", "#e377c2"),
    ]
    wg = 0.80 / len(gwas_m)
    for i, (m, c) in enumerate(gwas_m):
        vals = [df_full[(df_full["panel"] == p) & (df_full["method"] == m)]["lat_lambda_all"].values[0] for p in gwas_panels]
        ax4.bar(xg + (i - (len(gwas_m) - 1) / 2.0) * wg, vals, width=wg * 0.9, color=c, label=m, alpha=0.9)
    ax4.axhline(1.0, color="black", ls="--", lw=1.2)
    ax4.set_xticks(xg)
    ax4.set_xticklabels(["EUR (N=503)\nLatitude Confounder", "EAS (N=504)\nLatitude Confounder"], fontsize=9, fontweight="bold")
    ax4.set_ylabel("GWAS Genomic Inflation λ_GC (ideal = 1.0) ↓")
    ax4.set_title("E. Semi-Synthetic Latitude GWAS Inflation\n(On Real 1000G Haplotypes)", fontsize=10, fontweight="bold")
    ax4.legend(fontsize=7, loc="upper right")
    ax4.grid(axis="y", alpha=0.25)

    # Row 2 Col 2: Real-Genome Confounded Null MR False-Positive Rate (EUR & EAS)
    ax5 = fig.add_subplot(gs[1, 2])
    for i, (m, c) in enumerate(gwas_m):
        vals = [df_full[(df_full["panel"] == p) & (df_full["method"] == m)]["mr_null_fpr05"].values[0] for p in gwas_panels]
        ax5.bar(xg + (i - (len(gwas_m) - 1) / 2.0) * wg, vals, width=wg * 0.9, color=c, label=m, alpha=0.9)
    ax5.axhline(0.05, color="black", ls="--", lw=1.2)
    ax5.set_xticks(xg)
    ax5.set_xticklabels(["EUR (N=503)\nNull MR (25 reps)", "EAS (N=504)\nNull MR (25 reps)"], fontsize=9, fontweight="bold")
    ax5.set_ylabel("Null MR False-Positive Rate (α = 0.05) ↓")
    ax5.set_title("F. Real-Genome Confounded Null MR FPR\n(Common-SNP Haplotypes vs Baselines)", fontsize=10, fontweight="bold")
    ax5.grid(axis="y", alpha=0.25)

    fig.suptitle(
        "Phase 2 Real-Data Validation: 1000 Genomes Project Phase 3 Phased Haplotypes (chr21 + chr22, N=2,504 Unrelated)",
        fontsize=12.5,
        fontweight="bold",
        y=0.98,
    )
    plt.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    main()
