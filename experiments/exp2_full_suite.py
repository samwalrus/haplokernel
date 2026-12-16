"""Experiment 2: Full Phase 1 Multi-Regime, Multi-Seed Benchmark Suite.

Evaluates structured haplotype kernels (including Multi-Scale HSK), SNP PCA baselines,
WGS Rare-SNP PCA, and non-linear embeddings across 4 demographic regimes x 3 seeds,
3 environmental confounders (gradient, patch, nonlinear radial), and null + causal MR.
"""

from __future__ import annotations

import argparse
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
    make_spatial_confounder,
)
from haplokernel.kernels import (
    haplotype_spectrum_grm,
    kernel_pca_from_gram,
    multiscale_haplotype_grm,
    snp_dosage_grm,
    windowed_generalised_hamming_similarity,
    windowed_mismatch_kernel,
)
from haplokernel.simulate import (
    simulate_discrete_islands,
    simulate_hierarchical_tree,
    simulate_recent_admixture,
    simulate_stepping_stone_grid,
)


def simulate_regime(regime: str, seed: int):
    if regime == "SteppingStone":
        return simulate_stepping_stone_grid(
            grid_size=4,
            n_per_deme=30,
            seq_length=20e6,
            deme_ne=1000.0,
            ancestral_ne=10000.0,
            migration_rate=0.01,
            split_time=100.0,
            seed=seed,
        )
    if regime == "Islands":
        return simulate_discrete_islands(
            n_islands=6,
            n_per_island=60,
            seq_length=20e6,
            island_ne=1200.0,
            ancestral_ne=10000.0,
            migration_rate=0.002,
            split_time=150.0,
            seed=seed,
        )
    if regime == "Hierarchical":
        return simulate_hierarchical_tree(
            n_per_deme=50,
            seq_length=20e6,
            t_recent=80.0,
            t_mid=350.0,
            t_ancient=1500.0,
            seed=seed,
        )
    if regime == "Admixture":
        return simulate_recent_admixture(
            n_demes=8,
            n_per_deme=50,
            seq_length=20e6,
            t_admix=15.0,
            t_div=1500.0,
            seed=seed,
        )
    raise ValueError(f"Unknown regime: {regime}")


def run_single(
    regime: str,
    seed: int,
    wmk_alpha: float,
    wgh_gamma: float,
    n_comp: int = 10,
) -> list[dict]:
    t0 = time.time()
    cohort = simulate_regime(regime, seed)

    # Array-density common SNP panel (~10,000 SNPs on 20 Mb ≈ 500 SNPs/Mb)
    common_idx = np.flatnonzero(cohort.mafs >= 0.05)
    step = max(1, common_idx.size // 10000)
    arr_idx = common_idx[::step]
    H_arr = cohort.haplotypes[:, :, arr_idx]
    D_arr = cohort.dosages[:, arr_idx]
    mafs_arr = cohort.mafs[arr_idx]

    # Balanced GWAS/MR evaluation panel (common array SNPs + up to 10,000 rare SNPs)
    rare_idx = np.flatnonzero((cohort.mafs >= 0.002) & (cohort.mafs < 0.05))
    rare_step = max(1, rare_idx.size // 10000)
    eval_idx = np.sort(np.concatenate([arr_idx, rare_idx[::rare_step]]))
    D_eval = cohort.dosages[:, eval_idx]
    mafs_eval = cohort.mafs[eval_idx]

    embeddings: dict[str, np.ndarray | None] = {"Unadjusted": None}

    # 1. Common-SNP PCA & Rare-SNP PCA (WGS)
    K_common = snp_dosage_grm(D_arr, mafs_arr, min_maf=0.05)
    pcs_common_30, _ = kernel_pca_from_gram(K_common, n_components=30)
    embeddings["Common-SNP PCA"] = pcs_common_30[:, :n_comp]

    K_rare = snp_dosage_grm(cohort.dosages, cohort.mafs, min_maf=0.002, max_maf=0.05)
    pcs_rare, _ = kernel_pca_from_gram(K_rare, n_components=n_comp)
    embeddings["Rare-SNP PCA (WGS)"] = pcs_rare

    # 2. Single-scale & Multi-scale Structured Haplotype Kernels (consistent non-overlapping stride=k!)
    for k in [10, 20, 40]:
        K_k, _ = haplotype_spectrum_grm(
            H_arr, window_size=k, stride=k, standardize=True, min_hap_count=2
        )
        embeddings[f"HSK-{k} (Common)"] = kernel_pca_from_gram(K_k, n_components=n_comp)[0]

    K_ms = multiscale_haplotype_grm(
        H_arr, window_sizes=(1, 10, 30), weights=(1.0 / 3.0, 1.0 / 3.0, 1.0 / 3.0), standardize=True
    )
    pcs_ms, _ = kernel_pca_from_gram(K_ms, n_components=n_comp)
    embeddings["MS-HSK (1,10,30)"] = pcs_ms

    # 3. Sharp Mismatch & Generalised Hamming Kernels (Common SNPs ONLY!)
    K_wmk = windowed_mismatch_kernel(H_arr, window_size=20, alpha=wmk_alpha, stride=20)
    embeddings["WMK-20 (Sharp)"] = kernel_pca_from_gram(K_wmk, n_components=n_comp)[0]

    S_wgh = windowed_generalised_hamming_similarity(H_arr, window_size=20, gamma=wgh_gamma, stride=20)
    embeddings["WGH-20 (Sharp)"] = kernel_pca_from_gram(S_wgh, n_components=n_comp)[0]

    # 4. Non-linear embeddings (Slice of Angle B)
    embeddings["RBF-KPCA (SNPs)"] = rbf_kpca_on_snps(D_arr, mafs_arr, n_components=n_comp, min_maf=0.05)
    embeddings["Isomap (SNPs)"] = isomap_on_snps(D_arr, mafs_arr, n_components=n_comp, min_maf=0.05)
    embeddings["UMAP (SNP PCs)"] = umap_embedding(pcs_common_30, n_components=n_comp, seed=seed)
    embeddings["UMAP (MS-HSK)"] = umap_embedding(pcs_ms, n_components=n_comp, seed=seed)
    embeddings["Autoencoder (SNP PCs)"] = bottleneck_autoencoder_embedding(
        pcs_common_30, n_components=n_comp, hidden_dim=48, seed=seed
    )

    # 5. Oracle spatial coordinates
    embeddings["Oracle Coords"] = cohort.coords

    # Three environmental confounders: linear gradient, regional patch, nonlinear radial
    env_grad = make_spatial_confounder(cohort.coords, mode="gradient")
    env_patch = make_spatial_confounder(cohort.coords, mode="patch")
    env_nl = make_spatial_confounder(cohort.coords, mode="nonlinear")

    rows = []
    for name, cov in embeddings.items():
        row: dict[str, float | str | int] = {"regime": regime, "seed": seed, "method": name}

        if cov is not None:
            s_m = evaluate_structure_recovery(cov, cohort.coords, cohort.deme_ids, seed=seed)
            row["spatial_r2"] = s_m["spatial_r2"]
            row["deme_knn_acc"] = s_m["deme_knn_acc"]
            if cohort.coarse_ids is not None:
                c_m = evaluate_structure_recovery(cov, cohort.coords, cohort.coarse_ids, seed=seed)
                row["coarse_knn_acc"] = c_m["deme_knn_acc"]
            else:
                row["coarse_knn_acc"] = np.nan
        else:
            row["spatial_r2"] = 0.0
            row["deme_knn_acc"] = 1.0 / len(np.unique(cohort.deme_ids))
            row["coarse_knn_acc"] = np.nan

        g_grad = evaluate_confounded_gwas(D_eval, mafs_eval, env_grad, cov, n_causal=20, seed=seed)
        g_patch = evaluate_confounded_gwas(D_eval, mafs_eval, env_patch, cov, n_causal=20, seed=seed + 17)
        g_nl = evaluate_confounded_gwas(D_eval, mafs_eval, env_nl, cov, n_causal=20, seed=seed + 31)

        row["grad_lambda_all"] = g_grad["lambda_gc_all"]
        row["grad_lambda_rare"] = g_grad["lambda_gc_rare"]
        row["grad_causal_power"] = g_grad["causal_power_001"]
        row["patch_lambda_all"] = g_patch["lambda_gc_all"]
        row["nl_lambda_all"] = g_nl["lambda_gc_all"]

        # Calibrated Null MR (beta_xy = 0.0, 100 replicates) & True Causal MR (beta_xy = 0.30, 50 replicates)
        mr_null = evaluate_confounded_mr(
            D_eval, mafs_eval, cohort.deme_ids, env_grad, cov,
            true_beta_xy=0.0, n_instruments=15, n_replicates=100, seed=seed + 100
        )
        mr_caus = evaluate_confounded_mr(
            D_eval, mafs_eval, cohort.deme_ids, env_grad, cov,
            true_beta_xy=0.30, n_instruments=15, n_replicates=50, seed=seed + 200
        )
        row["mr_n_valid"] = mr_null["mr_n_valid"]
        row["mr_n_attempted"] = mr_null["mr_n_attempted"]
        row["mr_null_mae"] = mr_null["mr_score_mae"]
        row["mr_null_signed_bias"] = mr_null["mr_score_signed_bias"]
        row["mr_null_fpr05"] = mr_null["mr_score_fpr05"]
        row["mr_null_ivw_fpr05"] = mr_null["mr_ivw_fpr05"]
        row["mr_causal_mae"] = mr_caus["mr_score_mae"]
        row["mr_causal_power"] = mr_caus["mr_score_reject0_rate"]

        rows.append(row)

    print(f"  Completed {regime:14s} (seed={seed}) in {time.time() - t0:.1f}s", flush=True)
    return rows


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--wmk-alpha", type=float, default=20.0)
    parser.add_argument("--wgh-gamma", type=float, default=20.0)
    parser.add_argument("--seeds", type=int, nargs="+", default=[42, 101, 202])
    parser.add_argument("--replot-only", action="store_true", help="Regenerate Figure 2 from existing CSVs")
    args = parser.parse_args()

    out_dir = ROOT / "results"
    out_dir.mkdir(parents=True, exist_ok=True)
    regimes = ["SteppingStone", "Islands", "Hierarchical", "Admixture"]

    if args.replot_only:
        df_mean = pd.read_csv(out_dir / "exp2_multiregime_mean.csv")
        df_std = pd.read_csv(out_dir / "exp2_multiregime_std.csv")
        make_exp2_figure(df_mean, df_std, regimes, out_dir / "exp2_multiregime_summary.png")
        print(f"Replotted Figure 2 to {out_dir / 'exp2_multiregime_summary.png'}")
        return
    all_rows = []
    print(f"=== Running Experiment 2: 4 Regimes x {len(args.seeds)} Seeds (WMK alpha={args.wmk_alpha}, WGH gamma={args.wgh_gamma}) ===", flush=True)
    for regime in regimes:
        for seed in args.seeds:
            all_rows.extend(run_single(regime, seed, args.wmk_alpha, args.wgh_gamma))

    df_raw = pd.DataFrame(all_rows)
    df_raw.to_csv(out_dir / "exp2_multiregime_raw.csv", index=False)

    # Aggregate mean and std across seeds
    metric_cols = [
        "spatial_r2",
        "deme_knn_acc",
        "coarse_knn_acc",
        "grad_lambda_all",
        "grad_lambda_rare",
        "grad_causal_power",
        "patch_lambda_all",
        "nl_lambda_all",
        "mr_n_valid",
        "mr_n_attempted",
        "mr_null_mae",
        "mr_null_signed_bias",
        "mr_null_fpr05",
        "mr_null_ivw_fpr05",
        "mr_causal_mae",
        "mr_causal_power",
    ]
    method_order = [
        "Unadjusted",
        "Common-SNP PCA",
        "Rare-SNP PCA (WGS)",
        "HSK-10 (Common)",
        "HSK-20 (Common)",
        "HSK-40 (Common)",
        "MS-HSK (1,10,30)",
        "WMK-20 (Sharp)",
        "WGH-20 (Sharp)",
        "RBF-KPCA (SNPs)",
        "Isomap (SNPs)",
        "UMAP (SNP PCs)",
        "UMAP (MS-HSK)",
        "Autoencoder (SNP PCs)",
        "Oracle Coords",
    ]
    df_mean = df_raw.groupby(["regime", "method"], as_index=False)[metric_cols].mean()
    df_std = df_raw.groupby(["regime", "method"], as_index=False)[metric_cols].std()
    df_mean.to_csv(out_dir / "exp2_multiregime_mean.csv", index=False)
    df_std.to_csv(out_dir / "exp2_multiregime_std.csv", index=False)

    pd.set_option("display.max_columns", 20)
    pd.set_option("display.width", 180)
    for reg in regimes:
        print(f"\n=== REGIME: {reg} (Mean across {len(args.seeds)} seeds; 100 null MR reps/seed) ===", flush=True)
        sub = df_mean[df_mean["regime"] == reg].set_index("method").reindex(method_order).reset_index()
        cols = ["method", "spatial_r2", "deme_knn_acc", "grad_lambda_all", "nl_lambda_all", "grad_causal_power", "mr_null_mae", "mr_null_fpr05", "mr_null_ivw_fpr05", "mr_n_valid", "mr_causal_power"]
        print(sub[cols].to_string(index=False, float_format=lambda x: f"{x:.3f}"), flush=True)

    make_exp2_figure(df_mean, df_std, regimes, out_dir / "exp2_multiregime_summary.png")
    print(f"\nSaved Experiment 2 outputs to {out_dir}", flush=True)


def make_exp2_figure(
    df_mean: pd.DataFrame,
    df_std: pd.DataFrame,
    regimes: list[str],
    out_path: Path,
) -> None:
    show_methods = [
        "Common-SNP PCA",
        "Rare-SNP PCA (WGS)",
        "HSK-20 (Common)",
        "HSK-40 (Common)",
        "MS-HSK (1,10,30)",
        "RBF-KPCA (SNPs)",
        "Isomap (SNPs)",
        "UMAP (SNP PCs)",
        "Autoencoder (SNP PCs)",
        "Oracle Coords",
    ]
    colors = [
        "#ff7f0e",  # Common-SNP PCA
        "#2ca02c",  # Rare-SNP PCA
        "#6baed6",  # HSK-20
        "#08519c",  # HSK-40 (now explicitly plotted!)
        "#0b3c5d",  # MS-HSK
        "#9467bd",  # RBF-KPCA
        "#bcbd22",  # Isomap
        "#8c564b",  # UMAP SNPs
        "#e377c2",  # Autoencoder
        "#333333",  # Oracle Coords (negative control)
    ]

    fig, axes = plt.subplots(2, 2, figsize=(16, 11), dpi=150)
    plt.subplots_adjust(hspace=0.38, wspace=0.25)

    panels = [
        ("deme_knn_acc", "A. Fine-Scale Deme Classification Accuracy (5-Fold k-NN)", "Accuracy ↑", None),
        ("grad_lambda_all", "B. Confounded GWAS Inflation — Smooth Gradient", "Genomic Inflation λ_GC (ideal = 1.0) ↓", 1.0),
        ("nl_lambda_all", "C. Confounded GWAS Inflation — Non-Linear Confounder", "Genomic Inflation λ_GC (ideal = 1.0) ↓", 1.0),
        ("mr_null_fpr05", "D. Calibrated Null MR Score-Test FPR (α = 0.05; 300 reps/regime)", "MR FPR (ideal = 0.05) ↓", 0.05),
    ]

    x = np.arange(len(regimes))
    n_m = len(show_methods)
    width = 0.80 / n_m

    for ax, (col, title, ylabel, ref_line) in zip(axes.ravel(), panels):
        for i, (m, c) in enumerate(zip(show_methods, colors)):
            means = []
            stds = []
            for reg in regimes:
                m_val = df_mean[(df_mean["regime"] == reg) & (df_mean["method"] == m)][col].values[0]
                s_val = df_std[(df_std["regime"] == reg) & (df_std["method"] == m)][col].values[0]
                means.append(m_val)
                stds.append(0.0 if np.isnan(s_val) else s_val)
            offset = (i - (n_m - 1) / 2.0) * width
            ax.bar(x + offset, means, width=width * 0.92, yerr=stds, color=c, alpha=0.9, label=m, capsize=2, error_kw={"lw": 0.8})

        if ref_line is not None:
            ax.axhline(ref_line, color="black", ls="--", lw=1.2)
        ax.set_xticks(x)
        ax.set_xticklabels(regimes, fontsize=9.5, fontweight="bold")
        ax.set_ylabel(ylabel, fontsize=9.5)
        ax.set_title(title, fontsize=10.5, fontweight="bold")
        if col == "grad_lambda_all":
            ax.set_ylim(0.85, 2.08)
            ax.annotate("AE: 2.95±2.9", xy=(2 + (8 - 4.5) * width, 2.04), xytext=(1.55, 1.88),
                        fontsize=7.5, color="#b2182b", fontweight="bold",
                        arrowprops=dict(arrowstyle="->", color="#b2182b", lw=0.9))
        elif col == "nl_lambda_all":
            ax.set_ylim(0.85, 2.25)
            ax.annotate("Oracle 2D linear:\n4.50 (non-linear env)", xy=(2 + (9 - 4.5) * width, 2.22), xytext=(1.55, 1.93),
                        fontsize=7.3, color="#222222", fontweight="bold",
                        arrowprops=dict(arrowstyle="->", color="#222222", lw=0.9))
        ax.grid(axis="y", alpha=0.25)

    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=5, fontsize=9, frameon=True, bbox_to_anchor=(0.5, 0.01))
    fig.suptitle(
        "Experiment 2: Multi-Regime, Multi-Seed Benchmark (Structured Haplotype Kernels vs. SNP PCA & Non-Linear Embeddings)",
        fontsize=13,
        fontweight="bold",
        y=0.97,
    )
    plt.savefig(out_path, bbox_inches="tight", pad_inches=0.25)
    plt.close(fig)


if __name__ == "__main__":
    main()
