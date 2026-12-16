"""Phase 1 MVP Benchmark: Structured Haplotype Kernels vs. SNP PCA, Non-Linear Embeddings,
Rare-SNP PCA, and True Genealogical eGRM on Recent Fine-Scale Population Structure.
"""

from __future__ import annotations

import os
import sys
import time
from pathlib import Path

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
    snp_dosage_grm,
    windowed_generalised_hamming_similarity,
    windowed_mismatch_kernel,
)
from haplokernel.simulate import (
    compute_true_tree_sequence_pcs,
    inject_switch_errors,
    simulate_stepping_stone_grid,
)


def main() -> None:
    out_dir = ROOT / "results"
    out_dir.mkdir(parents=True, exist_ok=True)

    t0 = time.time()
    print("=== 1. Simulating recent 2D stepping-stone grid (msprime) ===")
    cohort = simulate_stepping_stone_grid(
        grid_size=4,
        n_per_deme=30,       # N = 480 diploids (960 haplotypes)
        seq_length=25e6,     # 25 Mb
        recombination_rate=1e-8,
        mutation_rate=1.5e-8,
        deme_ne=1000.0,
        ancestral_ne=10000.0,
        migration_rate=0.01,
        split_time=100.0,    # Recent split (~100 generations ago)
        seed=42,
    )
    n_ind, _, n_snps = cohort.haplotypes.shape
    common_mask = cohort.mafs >= 0.05
    rare_mask = (cohort.mafs >= 0.002) & (cohort.mafs < 0.05)
    print(
        f"Simulated N={n_ind} diploids, M={n_snps} biallelic SNPs "
        f"({common_mask.sum()} common MAF>=0.05, {rare_mask.sum()} rare) "
        f"in {time.time() - t0:.1f}s"
    )

    # Array-density common-SNP haplotypes (~12,000 SNPs across 25 Mb ≈ 480 SNPs/Mb,
    # matching Illumina Omni / UKB genotyping array density!)
    common_idx_all = np.flatnonzero(common_mask)
    step = max(1, common_idx_all.size // 12000)
    array_idx = common_idx_all[::step]
    H_common = cohort.haplotypes[:, :, array_idx]
    D_common = cohort.dosages[:, array_idx]
    mafs_common = cohort.mafs[array_idx]
    print(f"Array-density common SNP panel: {array_idx.size} SNPs (~{array_idx.size / 25.0:.0f} SNPs/Mb)", flush=True)

    # Evaluation GWAS panel: all array common SNPs + up to 12,000 rare SNPs (fast & balanced)
    rare_idx_all = np.flatnonzero(rare_mask)
    rare_step = max(1, rare_idx_all.size // 12000)
    eval_idx = np.sort(np.concatenate([array_idx, rare_idx_all[::rare_step]]))
    D_eval = cohort.dosages[:, eval_idx]
    mafs_eval = cohort.mafs[eval_idx]
    print(f"GWAS/MR evaluation panel: {eval_idx.size} SNPs ({array_idx.size} common + {eval_idx.size - array_idx.size} rare)", flush=True)
    n_comp = 10

    print("\n=== 2. Computing representations & embeddings ===")
    embeddings: dict[str, np.ndarray] = {}
    runtimes: dict[str, float] = {}
    psd_diag: dict[str, float] = {}

    def record(name: str, emb: np.ndarray, dt: float, neg_ratio: float = 0.0) -> None:
        embeddings[name] = emb
        runtimes[name] = dt
        psd_diag[name] = neg_ratio
        print(f"  [{name:26s}] done in {dt:5.2f}s (neg_eig_ratio={neg_ratio:.4f})", flush=True)

    # Baselines: Common-SNP PCA (array panel), Rare-SNP PCA (WGS), True Tree-Seq eGRM
    t = time.time()
    K_common = snp_dosage_grm(D_common, mafs_common, min_maf=0.05)
    pcs_common_30, diag = kernel_pca_from_gram(K_common, n_components=30)
    record("Common-SNP PCA", pcs_common_30[:, :n_comp], time.time() - t, diag["neg_eigenvalue_ratio"])

    t = time.time()
    K_rare = snp_dosage_grm(cohort.dosages, cohort.mafs, min_maf=0.002, max_maf=0.05)
    pcs_rare, diag = kernel_pca_from_gram(K_rare, n_components=n_comp)
    record("Rare-SNP PCA (WGS)", pcs_rare, time.time() - t, diag["neg_eigenvalue_ratio"])

    t = time.time()
    pcs_ts = compute_true_tree_sequence_pcs(cohort.ts, n_components=n_comp)
    record("True Tree-Seq eGRM", pcs_ts, time.time() - t, 0.0)

    # Sanity check: HSK-1 on common SNPs should match Common-SNP GRM
    K_hsk1, _ = haplotype_spectrum_grm(H_common, window_size=1, standardize=True, min_hap_count=1)
    corr_hsk1 = float(np.corrcoef(K_common.ravel(), K_hsk1.ravel())[0, 1])
    print(f"  [Sanity check] corr(Common-SNP GRM, HSK-1) = {corr_hsk1:.6f}")

    # Structured Haplotype Spectrum Kernel (HSK-k) sweep across window sizes k (Common SNPs ONLY!)
    hsk_ks = [1, 5, 10, 20, 40, 80]
    hsk_pcs_cache: dict[int, np.ndarray] = {}
    for k in hsk_ks:
        t = time.time()
        K_hsk, n_feat = haplotype_spectrum_grm(
            H_common, window_size=k, stride=max(1, k // 2) if k > 1 else 1, standardize=True, min_hap_count=2
        )
        pcs, diag = kernel_pca_from_gram(K_hsk, n_components=n_comp)
        hsk_pcs_cache[k] = pcs
        record(f"HSK-{k} (Common)", pcs, time.time() - t, diag["neg_eigenvalue_ratio"])

    # Windowed Mismatch Kernel (WMK-k, strictly PSD) & Windowed Generalised Hamming (WGH-k)
    for k in [10, 20, 40]:
        t = time.time()
        K_wmk = windowed_mismatch_kernel(H_common, window_size=k, alpha=3.0, stride=k)
        pcs, diag = kernel_pca_from_gram(K_wmk, n_components=n_comp)
        record(f"WMK-{k} (Common)", pcs, time.time() - t, diag["neg_eigenvalue_ratio"])

        t = time.time()
        S_wgh = windowed_generalised_hamming_similarity(H_common, window_size=k, gamma=3.0, stride=k)
        pcs, diag = kernel_pca_from_gram(S_wgh, n_components=n_comp)
        record(f"WGH-{k} (Common)", pcs, time.time() - t, diag["neg_eigenvalue_ratio"])

    # Slice of Angle B: Non-linear embeddings on flat Common SNPs & on HSK-20
    t = time.time()
    emb_rbf = rbf_kpca_on_snps(D_common, mafs_common, n_components=n_comp, min_maf=0.05)
    record("RBF-KPCA (SNPs)", emb_rbf, time.time() - t)

    t = time.time()
    emb_iso = isomap_on_snps(D_common, mafs_common, n_components=n_comp, min_maf=0.05)
    record("Isomap (SNPs)", emb_iso, time.time() - t)

    t = time.time()
    emb_umap_snp = umap_embedding(pcs_common_30, n_components=n_comp, seed=42)
    record("UMAP (SNP PCs)", emb_umap_snp, time.time() - t)

    t = time.time()
    emb_umap_hsk = umap_embedding(hsk_pcs_cache[20], n_components=n_comp, seed=42)
    record("UMAP (HSK-20)", emb_umap_hsk, time.time() - t)

    t = time.time()
    emb_ae = bottleneck_autoencoder_embedding(pcs_common_30, n_components=n_comp, hidden_dim=48, seed=42)
    record("Autoencoder (SNP PCs)", emb_ae, time.time() - t)

    print("\n=== 3. Evaluating Structure Recovery, Confounded GWAS & Confounded MR ===")
    env_grad = make_spatial_confounder(cohort.coords, mode="gradient")
    env_patch = make_spatial_confounder(cohort.coords, mode="patch")

    # Include Unadjusted and True Spatial Oracle
    eval_entries = [("Unadjusted", None)] + list(embeddings.items()) + [("Oracle Coords", cohort.coords)]

    rows = []
    for name, cov in eval_entries:
        row: dict[str, float | str] = {
            "method": name,
            "runtime_s": runtimes.get(name, 0.0),
            "neg_eig_ratio": psd_diag.get(name, 0.0),
        }
        if cov is not None:
            s_met = evaluate_structure_recovery(cov, cohort.coords, cohort.deme_ids, seed=42)
            row.update(s_met)
        else:
            row["spatial_r2"] = 0.0
            row["deme_knn_acc"] = 1.0 / 16.0

        # Confounded GWAS: smooth gradient
        g_grad = evaluate_confounded_gwas(
            D_eval, mafs_eval, env_grad, cov, n_causal=20, seed=42
        )
        for k_m, v_m in g_grad.items():
            row[f"grad_{k_m}"] = v_m

        # Confounded GWAS: sharp regional patch ("nuts on one island")
        g_patch = evaluate_confounded_gwas(
            D_eval, mafs_eval, env_patch, cov, n_causal=20, seed=99
        )
        row["patch_lambda_all"] = g_patch["lambda_gc_all"]
        row["patch_lambda_rare"] = g_patch["lambda_gc_rare"]
        row["patch_causal_power"] = g_patch["causal_power_001"]

        # Confounded Two-Sample MR (null true_beta_xy = 0.0)
        mr_res = evaluate_confounded_mr(
            D_eval,
            mafs_eval,
            cohort.deme_ids,
            env_grad,
            cov,
            true_beta_xy=0.0,
            n_instruments=15,
            n_replicates=25,
            seed=123,
        )
        row.update(mr_res)
        rows.append(row)

    df = pd.DataFrame(rows)
    df.to_csv(out_dir / "mvp_main_benchmark.csv", index=False)

    display_cols = [
        "method",
        "spatial_r2",
        "deme_knn_acc",
        "grad_lambda_gc_all",
        "grad_lambda_gc_rare",
        "grad_causal_power_001",
        "patch_lambda_all",
        "mr_gwas_abs_bias",
        "mr_gwas_fpr05",
    ]
    pd.set_option("display.max_columns", 20)
    pd.set_option("display.width", 160)
    print("\n--- MAIN BENCHMARK SUMMARY ---")
    print(df[display_cols].to_string(index=False, float_format=lambda x: f"{x:.3f}"))

    print("\n=== 4. Phasing Switch-Error Robustness Ablation ===")
    switch_rates = [0.0, 0.005, 0.01, 0.02, 0.05, 0.10]
    sw_rows = []
    rng = np.random.default_rng(777)
    for sr in switch_rates:
        H_err = inject_switch_errors(H_common, sr, rng)
        for label, fn in [
            ("HSK-10", lambda H: haplotype_spectrum_grm(H, window_size=10, stride=5, standardize=True)[0]),
            ("HSK-20", lambda H: haplotype_spectrum_grm(H, window_size=20, stride=10, standardize=True)[0]),
            ("HSK-40", lambda H: haplotype_spectrum_grm(H, window_size=40, stride=20, standardize=True)[0]),
            ("WMK-20", lambda H: windowed_mismatch_kernel(H, window_size=20, alpha=3.0, stride=20)),
            ("WGH-20", lambda H: windowed_generalised_hamming_similarity(H, window_size=20, gamma=3.0, stride=20)),
        ]:
            K_sw = fn(H_err)
            pcs_sw, _ = kernel_pca_from_gram(K_sw, n_components=n_comp)
            s_m = evaluate_structure_recovery(pcs_sw, cohort.coords, cohort.deme_ids, seed=42)
            g_m = evaluate_confounded_gwas(D_eval, mafs_eval, env_grad, pcs_sw, seed=42)
            sw_rows.append(
                {
                    "switch_rate": sr,
                    "method": label,
                    "spatial_r2": s_m["spatial_r2"],
                    "deme_knn_acc": s_m["deme_knn_acc"],
                    "grad_lambda_gc_all": g_m["lambda_gc_all"],
                }
            )
    df_sw = pd.DataFrame(sw_rows)
    df_sw.to_csv(out_dir / "mvp_switch_error.csv", index=False)
    print("\n--- SWITCH ERROR ROBUSTNESS (Spatial R^2) ---")
    print(df_sw.pivot(index="switch_rate", columns="method", values="spatial_r2").to_string(float_format=lambda x: f"{x:.3f}"))

    print("\n=== 5. Generating Summary Figures ===")
    make_summary_figure(cohort.coords, embeddings, df, df_sw, out_dir / "mvp_summary.png")
    print(f"Saved figures and CSVs to {out_dir}")


def make_summary_figure(
    coords: np.ndarray,
    embeddings: dict[str, np.ndarray],
    df: pd.DataFrame,
    df_sw: pd.DataFrame,
    out_path: Path,
) -> None:
    # Color each 2D grid point smoothly by (row, col)
    r_norm = coords[:, 0] / max(coords[:, 0].max(), 1.0)
    c_norm = coords[:, 1] / max(coords[:, 1].max(), 1.0)
    rgb = np.column_stack([r_norm, 0.35 * (1.0 - r_norm) + 0.35 * c_norm, 1.0 - c_norm])

    fig = plt.figure(figsize=(16, 10), dpi=150)
    gs = fig.add_gridspec(2, 3, hspace=0.35, wspace=0.28)

    # Row 1: 2D Embeddings comparison
    plot_methods = [
        ("Common-SNP PCA", "Common-SNP PCA (Baseline)"),
        ("HSK-20 (Common)", "HSK-20 (Common-SNP Haplotypes)"),
        ("True Tree-Seq eGRM", "True Tree-Seq eGRM (Oracle)"),
    ]
    for idx, (m_key, title) in enumerate(plot_methods):
        ax = fig.add_subplot(gs[0, idx])
        emb = embeddings[m_key]
        ax.scatter(emb[:, 0], emb[:, 1], c=rgb, s=18, alpha=0.85, edgecolors="none")
        r2_val = df.loc[df["method"] == m_key, "spatial_r2"].values[0]
        lam_val = df.loc[df["method"] == m_key, "grad_lambda_gc_all"].values[0]
        ax.set_title(f"{title}\nSpatial R²={r2_val:.2f} | GWAS λ_GC={lam_val:.2f}", fontsize=10, fontweight="bold")
        ax.set_xlabel("Dim 1")
        ax.set_ylabel("Dim 2")
        ax.grid(alpha=0.2)

    # Row 2 Col 0: Window-size k timescale filter curve
    ax1 = fig.add_subplot(gs[1, 0])
    ks = [1, 5, 10, 20, 40, 80]
    hsk_r2 = [df.loc[df["method"] == f"HSK-{k} (Common)", "spatial_r2"].values[0] for k in ks]
    hsk_lam = [df.loc[df["method"] == f"HSK-{k} (Common)", "grad_lambda_gc_all"].values[0] for k in ks]

    ax1.plot(ks, hsk_r2, "o-", color="#1f77b4", lw=2.2, label="HSK-k Spatial R²")
    ax1.axhline(df.loc[df["method"] == "Common-SNP PCA", "spatial_r2"].values[0], ls="--", color="gray", label="Common-SNP PCA")
    ax1.axhline(df.loc[df["method"] == "Rare-SNP PCA (WGS)", "spatial_r2"].values[0], ls=":", color="#2ca02c", lw=1.8, label="Rare-SNP PCA (WGS)")
    ax1.axhline(df.loc[df["method"] == "True Tree-Seq eGRM", "spatial_r2"].values[0], ls="-.", color="#d62728", lw=1.5, label="True Tree-Seq eGRM")
    ax1.set_xscale("log")
    ax1.set_xticks(ks)
    ax1.set_xticklabels([str(k) for k in ks])
    ax1.set_xlabel("Haplotype Window Size k (Common SNPs)")
    ax1.set_ylabel("Out-of-Sample Spatial R²")
    ax1.set_title("Window Size k as a Timescale Filter", fontsize=10, fontweight="bold")
    ax1.legend(fontsize=7.5, loc="lower right")
    ax1.grid(alpha=0.25)

    # Row 2 Col 1: GWAS Inflation & MR Bias bar comparison
    ax2 = fig.add_subplot(gs[1, 1])
    compare_names = [
        "Unadjusted",
        "Common-SNP PCA",
        "RBF-KPCA (SNPs)",
        "UMAP (SNP PCs)",
        "Autoencoder (SNP PCs)",
        "HSK-20 (Common)",
        "WMK-20 (Common)",
        "Rare-SNP PCA (WGS)",
        "True Tree-Seq eGRM",
    ]
    sub = df.set_index("method").loc[compare_names]
    y_pos = np.arange(len(compare_names))
    colors = ["#7f7f7f", "#ff7f0e", "#9467bd", "#8c564b", "#e377c2", "#1f77b4", "#17becf", "#2ca02c", "#d62728"]
    ax2.barh(y_pos, sub["grad_lambda_gc_all"], color=colors, alpha=0.88)
    ax2.axvline(1.0, color="black", ls="--", lw=1.2)
    ax2.set_yticks(y_pos)
    ax2.set_yticklabels(compare_names, fontsize=8)
    ax2.invert_yaxis()
    ax2.set_xlabel("GWAS Genomic Inflation λ_GC (ideal = 1.0)")
    ax2.set_title("Confounded GWAS Calibration (Gradient)", fontsize=10, fontweight="bold")
    ax2.grid(axis="x", alpha=0.25)

    # Row 2 Col 2: Phasing Switch-Error Robustness
    ax3 = fig.add_subplot(gs[1, 2])
    for m_label in ["HSK-10", "HSK-20", "HSK-40", "WMK-20", "WGH-20"]:
        sub_sw = df_sw[df_sw["method"] == m_label]
        ax3.plot(sub_sw["switch_rate"] * 100.0, sub_sw["spatial_r2"], "o-", lw=2, label=m_label)
    ax3.axhline(
        df.loc[df["method"] == "Common-SNP PCA", "spatial_r2"].values[0],
        ls="--",
        color="gray",
        label="Common-SNP PCA",
    )
    ax3.set_xlabel("Phasing Switch Error Rate (% per het site)")
    ax3.set_ylabel("Out-of-Sample Spatial R²")
    ax3.set_title("Robustness to Phasing Switch Errors", fontsize=10, fontweight="bold")
    ax3.legend(fontsize=8)
    ax3.grid(alpha=0.25)

    fig.suptitle(
        "MVP Benchmark: Structured Haplotype Kernels on Recent 2D Stepping-Stone Structure (N=480, 25 Mb)",
        fontsize=12,
        fontweight="bold",
        y=0.98,
    )
    plt.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    main()
