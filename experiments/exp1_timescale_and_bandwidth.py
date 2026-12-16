"""Experiment 1: Timescale Filter Theory (HSK-k vs. Time-Truncated ARG eGRM)
and Kernel Bandwidth / Standardization Ablation (WMK, WGH, HSK).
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

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from haplokernel.gwas_mr import (
    evaluate_confounded_gwas,
    evaluate_structure_recovery,
    make_spatial_confounder,
)
from haplokernel.kernels import (
    gram_rv_coefficient,
    haplotype_spectrum_grm,
    haplotype_spectrum_svd_multichrom,
    kernel_pca_from_gram,
    windowed_generalised_hamming_similarity,
    windowed_mismatch_kernel,
)
from haplokernel.simulate import (
    compute_true_tree_sequence_gram,
    inject_switch_errors,
    simulate_hierarchical_tree,
    simulate_stepping_stone_grid,
)


def _get_array_panel(cohort, target_snps: int = 12000):
    common_idx = np.flatnonzero(cohort.mafs >= 0.05)
    step = max(1, common_idx.size // target_snps)
    arr_idx = common_idx[::step]
    return cohort.haplotypes[:, :, arr_idx], arr_idx


def main() -> None:
    out_dir = ROOT / "results"
    out_dir.mkdir(parents=True, exist_ok=True)
    n_comp = 10

    print("=== 1A. Simulating Stepping-Stone Grid & Hierarchical Tree ===", flush=True)
    t0 = time.time()
    grid_cohort = simulate_stepping_stone_grid(
        grid_size=4,
        n_per_deme=30,
        seq_length=25e6,
        deme_ne=1000.0,
        ancestral_ne=10000.0,
        migration_rate=0.01,
        split_time=100.0,
        seed=42,
    )
    H_grid, grid_arr_idx = _get_array_panel(grid_cohort, target_snps=12000)

    hier_cohort = simulate_hierarchical_tree(
        n_per_deme=50,
        seq_length=20e6,
        t_recent=80.0,
        t_mid=350.0,
        t_ancient=1500.0,
        seed=42,
    )
    H_hier, _ = _get_array_panel(hier_cohort, target_snps=12000)
    print(f"Simulations done in {time.time() - t0:.1f}s (Grid array SNPs={H_grid.shape[2]}, Hier array SNPs={H_hier.shape[2]})", flush=True)

    # ------------------------------------------------------------------
    # Part 1: Timescale Filter Theory (HSK-k vs Time-Truncated ARG eGRM)
    # ------------------------------------------------------------------
    print("\n=== 1B. Computing Time-Truncated ARG eGRMs & HSK-k Sweep ===", flush=True)
    t_cutoffs: list[float | None] = [25.0, 50.0, 100.0, 200.0, 500.0, 2000.0, None]
    t_labels = ["25", "50", "100", "200", "500", "2000", "Inf"]
    ks = [1, 3, 5, 10, 20, 40, 80]

    # Grid ARG eGRMs
    K_arg_grid = {}
    arg_grid_rows = []
    env_grad = make_spatial_confounder(grid_cohort.coords, mode="gradient")

    # Balanced GWAS eval panel on grid
    rare_idx = np.flatnonzero((grid_cohort.mafs >= 0.002) & (grid_cohort.mafs < 0.05))
    eval_idx = np.sort(np.concatenate([grid_arr_idx, rare_idx[:: max(1, rare_idx.size // 10000)]]))
    D_eval = grid_cohort.dosages[:, eval_idx]
    mafs_eval = grid_cohort.mafs[eval_idx]

    for tmax, tlab in zip(t_cutoffs, t_labels):
        t = time.time()
        K_t = compute_true_tree_sequence_gram(grid_cohort.ts, max_time=tmax)
        K_arg_grid[tlab] = K_t
        pcs_t, _ = kernel_pca_from_gram(K_t, n_components=n_comp)
        s_m = evaluate_structure_recovery(pcs_t, grid_cohort.coords, grid_cohort.deme_ids, seed=42)
        g_m = evaluate_confounded_gwas(D_eval, mafs_eval, env_grad, pcs_t, seed=42)
        arg_grid_rows.append(
            {
                "max_time": tlab,
                "spatial_r2": s_m["spatial_r2"],
                "deme_knn_acc": s_m["deme_knn_acc"],
                "grad_lambda_gc": g_m["lambda_gc_all"],
                "causal_power": g_m["causal_power_001"],
            }
        )
        print(f"  [Grid ARG T<={tlab:>4s}] R2={s_m['spatial_r2']:.3f}, acc={s_m['deme_knn_acc']:.3f}, lam={g_m['lambda_gc_all']:.3f} ({time.time()-t:.2f}s)", flush=True)

    df_arg = pd.DataFrame(arg_grid_rows)
    df_arg.to_csv(out_dir / "exp1_arg_timescale_grid.csv", index=False)

    # Grid HSK-k: standardized vs unstandardized AND equal-window vs allele-count weighting (Oppong et al. 2022)
    K_hsk_grid_std = {}
    hsk_ablation_rows = []
    for k in ks:
        # Non-overlapping windows (stride=k) for protocol consistency across simulations and real data
        for std_flag in [True, False]:
            K_k, n_feat = haplotype_spectrum_grm(
                H_grid,
                window_size=k,
                stride=k,
                standardize=std_flag,
                min_hap_count=2 if k > 1 else 1,
            )
            if std_flag:
                K_hsk_grid_std[k] = K_k
            pcs_k, _ = kernel_pca_from_gram(K_k, n_components=n_comp)
            s_m = evaluate_structure_recovery(pcs_k, grid_cohort.coords, grid_cohort.deme_ids, seed=42)
            g_m = evaluate_confounded_gwas(D_eval, mafs_eval, env_grad, pcs_k, seed=42)
            hsk_ablation_rows.append(
                {
                    "k": k,
                    "standardized": std_flag,
                    "weighting": "allele_count",
                    "stride_mode": "non_overlapping",
                    "n_features": n_feat,
                    "spatial_r2": s_m["spatial_r2"],
                    "deme_knn_acc": s_m["deme_knn_acc"],
                    "grad_lambda_gc": g_m["lambda_gc_all"],
                }
            )
        # Equal-window weighting ablation (Oppong et al. 2022 regional block average)
        if k > 1:
            pcs_eq, nf_eq = haplotype_spectrum_svd_multichrom(
                [H_grid], n_components=n_comp, window_size=k, stride=k,
                standardize=True, min_hap_count=2, window_weighting="equal", solver="lanczos"
            )
            s_eq = evaluate_structure_recovery(pcs_eq, grid_cohort.coords, grid_cohort.deme_ids, seed=42)
            g_eq = evaluate_confounded_gwas(D_eval, mafs_eval, env_grad, pcs_eq, seed=42)
            hsk_ablation_rows.append(
                {
                    "k": k,
                    "standardized": True,
                    "weighting": "equal_window",
                    "stride_mode": "non_overlapping",
                    "n_features": nf_eq,
                    "spatial_r2": s_eq["spatial_r2"],
                    "deme_knn_acc": s_eq["deme_knn_acc"],
                    "grad_lambda_gc": g_eq["lambda_gc_all"],
                }
            )
    df_hsk_abl = pd.DataFrame(hsk_ablation_rows)
    df_hsk_abl.to_csv(out_dir / "exp1_hsk_standardization_ablation.csv", index=False)
    print("\n--- HSK-k Ablation: Standardized vs Unstandardized vs Equal-Window (Grid Spatial R^2) ---", flush=True)
    print(df_hsk_abl.pivot_table(index="k", columns=["weighting", "standardized"], values="spatial_r2").to_string(float_format=lambda x: f"{x:.4f}"), flush=True)

    # Compute RV coefficient matrix: HSK-k (rows) x ARG(T_max) (cols) on BOTH Grid & Hierarchical Tree
    rv_grid = np.zeros((len(ks), len(t_labels)), dtype=np.float64)
    for i, k in enumerate(ks):
        for j, tlab in enumerate(t_labels):
            rv_grid[i, j] = gram_rv_coefficient(K_hsk_grid_std[k], K_arg_grid[tlab], exclude_diag=True)

    df_rv_grid = pd.DataFrame(rv_grid, index=[f"HSK-{k}" for k in ks], columns=[f"T<={t}" for t in t_labels])
    df_rv_grid.to_csv(out_dir / "exp1_rv_matrix_grid.csv")
    print("\n--- RV Alignment Matrix: HSK-k vs Time-Truncated ARG eGRM (Stepping-Stone Grid) ---", flush=True)
    print(df_rv_grid.to_string(float_format=lambda x: f"{x:.3f}"), flush=True)

    # Hierarchical tree RV alignment (2 ancient continents T=1500, 4 regions T=350, 8 local T=80)
    K_arg_hier = {
        tlab: compute_true_tree_sequence_gram(hier_cohort.ts, max_time=tmax)
        for tmax, tlab in zip(t_cutoffs, t_labels)
    }
    K_hsk_hier = {
        k: haplotype_spectrum_grm(
            H_hier,
            window_size=k,
            stride=k,
            standardize=True,
            min_hap_count=2 if k > 1 else 1,
        )[0]
        for k in ks
    }
    rv_hier = np.zeros((len(ks), len(t_labels)), dtype=np.float64)
    for i, k in enumerate(ks):
        for j, tlab in enumerate(t_labels):
            rv_hier[i, j] = gram_rv_coefficient(K_hsk_hier[k], K_arg_hier[tlab], exclude_diag=True)

    df_rv_hier = pd.DataFrame(rv_hier, index=[f"HSK-{k}" for k in ks], columns=[f"T<={t}" for t in t_labels])
    df_rv_hier.to_csv(out_dir / "exp1_rv_matrix_hierarchical.csv")
    print("\n--- RV Alignment Matrix: HSK-k vs Time-Truncated ARG eGRM (Hierarchical Split Tree) ---", flush=True)
    print(df_rv_hier.to_string(float_format=lambda x: f"{x:.3f}"), flush=True)

    # ------------------------------------------------------------------
    # Part 2: Sharp-Bandwidth Mismatch (WMK) & WGH Sweep + Switch Errors
    # ------------------------------------------------------------------
    print("\n=== 1C. Sharp-Bandwidth WMK & WGH Sweep (0%, 2%, 5% Switch Error) ===", flush=True)
    bandwidths = [1.0, 3.0, 8.0, 15.0, 30.0, 60.0]
    rng = np.random.default_rng(777)
    H_sw_map = {
        0.0: H_grid,
        0.02: inject_switch_errors(H_grid, 0.02, rng),
        0.05: inject_switch_errors(H_grid, 0.05, rng),
    }

    bw_rows = []
    for sr, H_cur in H_sw_map.items():
        # Reference HSK-20 at this switch rate (non-overlapping stride=20 matching WMK-20 and WGH-20)
        K_ref, _ = haplotype_spectrum_grm(H_cur, window_size=20, stride=20, standardize=True)
        pcs_ref, _ = kernel_pca_from_gram(K_ref, n_components=n_comp)
        s_ref = evaluate_structure_recovery(pcs_ref, grid_cohort.coords, grid_cohort.deme_ids, seed=42)
        g_ref = evaluate_confounded_gwas(D_eval, mafs_eval, env_grad, pcs_ref, seed=42)
        bw_rows.append(
            {
                "switch_rate": sr,
                "kernel": "HSK-20",
                "bandwidth": np.nan,
                "spatial_r2": s_ref["spatial_r2"],
                "deme_knn_acc": s_ref["deme_knn_acc"],
                "grad_lambda_gc": g_ref["lambda_gc_all"],
                "neg_eig_ratio": 0.0,
            }
        )

        for bw in bandwidths:
            K_wmk = windowed_mismatch_kernel(H_cur, window_size=20, alpha=bw, stride=20)
            pcs_wmk, diag_wmk = kernel_pca_from_gram(K_wmk, n_components=n_comp)
            s_wmk = evaluate_structure_recovery(pcs_wmk, grid_cohort.coords, grid_cohort.deme_ids, seed=42)
            g_wmk = evaluate_confounded_gwas(D_eval, mafs_eval, env_grad, pcs_wmk, seed=42)
            bw_rows.append(
                {
                    "switch_rate": sr,
                    "kernel": "WMK-20",
                    "bandwidth": bw,
                    "spatial_r2": s_wmk["spatial_r2"],
                    "deme_knn_acc": s_wmk["deme_knn_acc"],
                    "grad_lambda_gc": g_wmk["lambda_gc_all"],
                    "neg_eig_ratio": diag_wmk["neg_eigenvalue_ratio"],
                }
            )

            S_wgh = windowed_generalised_hamming_similarity(H_cur, window_size=20, gamma=bw, stride=20)
            pcs_wgh, diag_wgh = kernel_pca_from_gram(S_wgh, n_components=n_comp)
            s_wgh = evaluate_structure_recovery(pcs_wgh, grid_cohort.coords, grid_cohort.deme_ids, seed=42)
            g_wgh = evaluate_confounded_gwas(D_eval, mafs_eval, env_grad, pcs_wgh, seed=42)
            bw_rows.append(
                {
                    "switch_rate": sr,
                    "kernel": "WGH-20",
                    "bandwidth": bw,
                    "spatial_r2": s_wgh["spatial_r2"],
                    "deme_knn_acc": s_wgh["deme_knn_acc"],
                    "grad_lambda_gc": g_wgh["lambda_gc_all"],
                    "neg_eig_ratio": diag_wgh["neg_eigenvalue_ratio"],
                }
            )
        print(f"  Finished bandwidth sweep for switch_rate={sr:.2%}", flush=True)

    df_bw = pd.DataFrame(bw_rows)
    df_bw.to_csv(out_dir / "exp1_bandwidth_sweep.csv", index=False)
    print("\n--- BANDWIDTH SWEEP SUMMARY (0% switch error) ---", flush=True)
    print(df_bw[df_bw["switch_rate"] == 0.0][["kernel", "bandwidth", "spatial_r2", "deme_knn_acc", "grad_lambda_gc", "neg_eig_ratio"]].to_string(index=False, float_format=lambda x: f"{x:.3f}"), flush=True)

    print("\n=== 1D. Plotting Experiment 1 Summary Figure ===", flush=True)
    make_exp1_figure(df_rv_grid, df_rv_hier, df_arg, df_hsk_abl, df_bw, out_dir / "exp1_timescale_bandwidth.png")
    print(f"Saved Experiment 1 outputs to {out_dir}", flush=True)


def make_exp1_figure(
    df_rv_grid: pd.DataFrame,
    df_rv_hier: pd.DataFrame,
    df_arg: pd.DataFrame,
    df_hsk_abl: pd.DataFrame,
    df_bw: pd.DataFrame,
    out_path: Path,
) -> None:
    fig = plt.figure(figsize=(17, 10), dpi=150)
    gs = fig.add_gridspec(2, 3, hspace=0.38, wspace=0.32)

    # Panel A: RV Heatmap (Stepping-Stone Grid)
    ax0 = fig.add_subplot(gs[0, 0])
    im0 = ax0.imshow(df_rv_grid.values, aspect="auto", cmap="viridis", vmin=0.0, vmax=1.0)
    ax0.set_xticks(range(len(df_rv_grid.columns)))
    ax0.set_xticklabels(df_rv_grid.columns, rotation=35, fontsize=8)
    ax0.set_yticks(range(len(df_rv_grid.index)))
    ax0.set_yticklabels(df_rv_grid.index, fontsize=8.5)
    for i in range(df_rv_grid.shape[0]):
        for j in range(df_rv_grid.shape[1]):
            val = df_rv_grid.values[i, j]
            ax0.text(j, i, f"{val:.2f}", ha="center", va="center", fontsize=7.5,
                     color="white" if val < 0.65 else "black")
    ax0.set_xlabel("True ARG Time Cutoff T_max (generations)")
    ax0.set_title("A. Timescale Alignment: Stepping-Stone Grid\n(Off-Diagonal Gram RV Coefficient)", fontsize=10, fontweight="bold")
    plt.colorbar(im0, ax=ax0, fraction=0.046, pad=0.04)

    # Panel B: RV Heatmap (Hierarchical Split Tree)
    ax1 = fig.add_subplot(gs[0, 1])
    im1 = ax1.imshow(df_rv_hier.values, aspect="auto", cmap="viridis", vmin=0.0, vmax=1.0)
    ax1.set_xticks(range(len(df_rv_hier.columns)))
    ax1.set_xticklabels(df_rv_hier.columns, rotation=35, fontsize=8)
    ax1.set_yticks(range(len(df_rv_hier.index)))
    ax1.set_yticklabels(df_rv_hier.index, fontsize=8.5)
    for i in range(df_rv_hier.shape[0]):
        for j in range(df_rv_hier.shape[1]):
            val = df_rv_hier.values[i, j]
            ax1.text(j, i, f"{val:.2f}", ha="center", va="center", fontsize=7.5,
                     color="white" if val < 0.65 else "black")
    ax1.set_xlabel("True ARG Time Cutoff T_max (generations)")
    ax1.set_title("B. Timescale Alignment: Hierarchical Tree\n(Splits at T=80, 350, 1500 gen)", fontsize=10, fontweight="bold")
    plt.colorbar(im1, ax=ax1, fraction=0.046, pad=0.04)

    # Panel C: True ARG(T_max) Deme Accuracy & Spatial R^2 vs Time Cutoff (transparently annotating negative R^2!)
    ax2 = fig.add_subplot(gs[0, 2])
    x_idx = np.arange(len(df_arg))
    r2_vals = df_arg["spatial_r2"].to_numpy()
    r2_plot = np.where(r2_vals >= 0.0, r2_vals, np.nan)
    hsk40_r2 = df_hsk_abl[(df_hsk_abl["k"] == 40) & (df_hsk_abl["standardized"]) & (df_hsk_abl["weighting"] == "allele_count")]["spatial_r2"].values[0]
    hsk1_r2 = df_hsk_abl[(df_hsk_abl["k"] == 1) & (df_hsk_abl["standardized"]) & (df_hsk_abl["weighting"] == "allele_count")]["spatial_r2"].values[0]
    ax2.plot(x_idx, r2_plot, "o-", color="#d62728", lw=2.2, label="True ARG Spatial R² (T>=100)")
    ax2.plot(x_idx, df_arg["deme_knn_acc"], "s--", color="#ff7f0e", lw=2.0, label="True ARG Deme k-NN Acc (all T)")
    ax2.axhline(hsk40_r2, ls="--", color="#1f77b4", lw=1.8, label=f"HSK-40 Spatial R² ({hsk40_r2:.2f})")
    ax2.axhline(hsk1_r2, ls=":", color="gray", lw=1.8, label=f"Common-SNP PCA R² ({hsk1_r2:.2f})")
    # Transparently report off-scale negative R^2 due to disconnected pedigree clusters at T<=25,50
    neg_txt = f"Off-scale linear R²\n(disconnected clades):\nT<=25: {r2_vals[0]:.1f}\nT<=50: {r2_vals[1]:.2f}"
    ax2.text(0.03, 0.96, neg_txt, transform=ax2.transAxes, va="top", ha="left", fontsize=7.2,
             bbox=dict(boxstyle="round,pad=0.3", fc="#fffbeb", ec="#f59e0b", alpha=0.92))
    ax2.set_xticks(x_idx)
    ax2.set_xticklabels(df_arg["max_time"])
    ax2.set_ylim(0.20, 0.85)
    ax2.set_xlabel("True ARG Time Truncation T_max (generations)")
    ax2.set_ylabel("Spatial R² / Deme Accuracy")
    ax2.set_title("C. Truncating Deep Branches Restores ARG Signal\n(HSK-40 Tracks Optimal ARG T<=200)", fontsize=10, fontweight="bold")
    ax2.legend(fontsize=7.3, loc="lower left")
    ax2.grid(alpha=0.25)

    # Panel D: Standardization & Equal-Window Weighting Ablation on HSK-k
    ax3 = fig.add_subplot(gs[1, 0])
    sub_std = df_hsk_abl[(df_hsk_abl["standardized"]) & (df_hsk_abl["weighting"] == "allele_count")]
    sub_eq = df_hsk_abl[(df_hsk_abl["standardized"]) & (df_hsk_abl["weighting"] == "equal_window")]
    sub_raw = df_hsk_abl[(~df_hsk_abl["standardized"]) & (df_hsk_abl["weighting"] == "allele_count")]
    ax3.plot(sub_std["k"], sub_std["spatial_r2"], "o-", lw=2.2, color="#1f77b4", label="HSK-k Allele-Weighted (Std)")
    ax3.plot(sub_eq["k"], sub_eq["spatial_r2"], "^-.", lw=2.0, color="#2ca02c", label="HSK-k Equal-Window (Oppong)")
    ax3.plot(sub_raw["k"], sub_raw["spatial_r2"], "s--", lw=2.0, color="#ff7f0e", label="HSK-k Unstandardized (Raw)")
    ax3.set_xscale("log")
    ax3.set_xticks(sub_std["k"])
    ax3.set_xticklabels([str(k) for k in sub_std["k"]])
    ax3.set_xlabel("Haplotype Window Size k (non-overlapping)")
    ax3.set_ylabel("Out-of-Sample Spatial R²")
    ax3.set_title("D. Role of Window Size, Weighting & Standardization", fontsize=10, fontweight="bold")
    ax3.legend(fontsize=7.5)
    ax3.grid(alpha=0.25)

    # Panel E: Sharp Bandwidth Sweep (0% switch error)
    ax4 = fig.add_subplot(gs[1, 1])
    sub0 = df_bw[df_bw["switch_rate"] == 0.0]
    wmk0 = sub0[sub0["kernel"] == "WMK-20"]
    wgh0 = sub0[sub0["kernel"] == "WGH-20"]
    hsk0 = sub0[sub0["kernel"] == "HSK-20"]["spatial_r2"].values[0]
    ax4.plot(wmk0["bandwidth"], wmk0["spatial_r2"], "o-", lw=2.2, color="#17becf", label="WMK-20 (PSD Mismatch Kernel)")
    ax4.plot(wgh0["bandwidth"], wgh0["spatial_r2"], "s-", lw=2.2, color="#9467bd", label="WGH-20 (Generalised Hamming)")
    ax4.axhline(hsk0, ls="--", color="#1f77b4", lw=1.8, label=f"HSK-20 Exact ({hsk0:.2f})")
    ax4.set_xscale("log")
    ax4.set_xticks(wmk0["bandwidth"])
    ax4.set_xticklabels([str(int(b)) for b in wmk0["bandwidth"]])
    ax4.set_xlabel("Kernel Sharpness Bandwidth (alpha / gamma)")
    ax4.set_ylabel("Out-of-Sample Spatial R²")
    ax4.set_title("E. Kernel Bandwidth Sweep (0% Switch Error)", fontsize=10, fontweight="bold")
    ax4.legend(fontsize=8)
    ax4.grid(alpha=0.25)

    # Panel F: Sharp Bandwidth under 5% Switch Error
    ax5 = fig.add_subplot(gs[1, 2])
    sub5 = df_bw[df_bw["switch_rate"] == 0.05]
    wmk5 = sub5[sub5["kernel"] == "WMK-20"]
    wgh5 = sub5[sub5["kernel"] == "WGH-20"]
    hsk5 = sub5[sub5["kernel"] == "HSK-20"]["spatial_r2"].values[0]
    ax5.plot(wmk5["bandwidth"], wmk5["spatial_r2"], "o-", lw=2.2, color="#17becf", label="WMK-20 (5% Switch Err)")
    ax5.plot(wgh5["bandwidth"], wgh5["spatial_r2"], "s-", lw=2.2, color="#9467bd", label="WGH-20 (5% Switch Err)")
    ax5.axhline(hsk5, ls="--", color="#1f77b4", lw=1.8, label=f"HSK-20 Exact ({hsk5:.2f})")
    ax5.set_xscale("log")
    ax5.set_xticks(wmk5["bandwidth"])
    ax5.set_xticklabels([str(int(b)) for b in wmk5["bandwidth"]])
    ax5.set_xlabel("Kernel Sharpness Bandwidth (alpha / gamma)")
    ax5.set_ylabel("Out-of-Sample Spatial R²")
    ax5.set_title("F. Bandwidth Sweep Under Heavy 5% Switch Error", fontsize=10, fontweight="bold")
    ax5.legend(fontsize=8)
    ax5.grid(alpha=0.25)

    fig.suptitle(
        "Experiment 1: Haplotype Window Size k as a Coalescent-Timescale Filter & Kernel Bandwidth Study",
        fontsize=12.5,
        fontweight="bold",
        y=0.98,
    )
    plt.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    main()
