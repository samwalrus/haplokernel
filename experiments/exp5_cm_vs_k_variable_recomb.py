"""Experiment 5: Genetic-Map (cM) Windowing vs. Fixed SNP-Count Windowing (k)
and PBWT-IBD under a Real Variable Human Recombination Map (GRCh38 chr22).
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
import msprime
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from haplokernel.gwas_mr import (
    evaluate_confounded_gwas,
    evaluate_confounded_mr,
    evaluate_structure_recovery,
    make_spatial_confounder,
)
from haplokernel.kernels import (
    haplotype_spectrum_svd_multichrom,
    kernel_pca_from_gram,
    snp_dosage_grm,
)
from haplokernel.pbwt import pbwt_ibd_sharing_matrix
from haplokernel.simulate import (
    SimulatedCohort,
    _extract_cohort_from_ts,
    compute_true_tree_sequence_pcs,
)


def load_plink_recomb_map(map_path: Path) -> tuple[np.ndarray, np.ndarray]:
    """Load PLINK genetic map (chrom, id, cM, bp) -> sorted unique (bp, cM)."""
    df = pd.read_csv(map_path, sep=r"\s+", header=None, names=["chrom", "id", "cm", "bp"])
    df = df.sort_values("bp").drop_duplicates(subset="bp", keep="first")
    bp = df["bp"].to_numpy(dtype=np.float64)
    cm = df["cm"].to_numpy(dtype=np.float64)
    # Enforce monotonic non-decreasing cM
    cm = np.maximum.accumulate(cm)
    return bp, cm


def make_msprime_ratemap_from_plink(
    bp: np.ndarray, cm: np.ndarray, start_bp: float = 16e6, span_bp: float = 25e6
) -> tuple[msprime.RateMap, np.ndarray, np.ndarray]:
    """Build an msprime.RateMap from a 25 Mb slice of real human chr22 recombination map."""
    mask = (bp >= start_bp) & (bp <= start_bp + span_bp)
    bp_sub = bp[mask] - start_bp
    cm_sub = cm[mask] - cm[mask][0]

    # Ensure 0 and span_bp endpoints
    if bp_sub[0] > 0.0:
        bp_sub = np.concatenate([[0.0], bp_sub])
        cm_sub = np.concatenate([[0.0], cm_sub])
    if bp_sub[-1] < span_bp:
        bp_sub = np.concatenate([bp_sub, [span_bp]])
        cm_sub = np.concatenate([cm_sub, [cm_sub[-1]]])

    dbp = np.diff(bp_sub)
    dcm = np.diff(cm_sub)
    # Rate in Morgans per bp = (dcm / 100) / dbp
    rates = np.maximum((dcm / 100.0) / np.maximum(dbp, 1.0), 1e-12)
    ratemap = msprime.RateMap(position=bp_sub, rate=rates)
    return ratemap, bp_sub, cm_sub


def simulate_grid_variable_recomb(
    ratemap: msprime.RateMap,
    grid_size: int = 4,
    n_per_deme: int = 30,
    seed: int = 42,
) -> SimulatedCohort:
    demography = msprime.Demography()
    deme_names = []
    for r in range(grid_size):
        for c in range(grid_size):
            name = f"d_{r}_{c}"
            deme_names.append(name)
            demography.add_population(name=name, initial_size=1000.0)
    demography.add_population(name="ancestral", initial_size=10000.0)

    for r in range(grid_size):
        for c in range(grid_size):
            src = f"d_{r}_{c}"
            for dr, dc in [(-1, 0), (1, 0), (0, -1), (0, 1)]:
                nr, nc = r + dr, c + dc
                if 0 <= nr < grid_size and 0 <= nc < grid_size:
                    demography.set_migration_rate(src, f"d_{nr}_{nc}", 0.01)

    demography.add_population_split(time=100.0, derived=deme_names, ancestral="ancestral")
    demography.sort_events()

    ts = msprime.sim_ancestry(
        samples={name: n_per_deme for name in deme_names},
        demography=demography,
        recombination_rate=ratemap,
        ploidy=2,
        random_seed=seed,
    )
    ts = msprime.sim_mutations(ts, rate=1.5e-8, random_seed=seed + 1)

    n_ind = ts.num_individuals
    coords = np.zeros((n_ind, 2), dtype=np.float64)
    deme_ids = np.zeros(n_ind, dtype=np.int64)
    for idx, ind in enumerate(ts.individuals()):
        pop_id = ts.node(ind.nodes[0]).population
        deme_ids[idx] = pop_id
        r, c = divmod(pop_id, grid_size)
        coords[idx] = [float(r), float(c)]
    return _extract_cohort_from_ts(ts, coords, deme_ids)


def main() -> None:
    out_dir = ROOT / "results"
    out_dir.mkdir(parents=True, exist_ok=True)
    map_path = ROOT / "data" / "maps" / "grch38" / "no_chr_in_chrom_field" / "plink.chr22.GRCh38.map"
    bp_map, cm_map = load_plink_recomb_map(map_path)
    ratemap, bp_ref, cm_ref = make_msprime_ratemap_from_plink(bp_map, cm_map, start_bp=16e6, span_bp=25e6)
    print(f"Loaded real GRCh38 chr22 recombination map slice: 25 Mb = {cm_ref[-1]:.2f} cM (mean {cm_ref[-1]/25.0:.2f} cM/Mb)", flush=True)

    seeds = [42, 101, 202, 303, 404, 505, 606, 707, 808, 909]
    n_comp = 10
    rows = []

    for seed in seeds:
        t0 = time.time()
        cohort = simulate_grid_variable_recomb(ratemap, seed=seed)
        common_idx = np.flatnonzero(cohort.mafs >= 0.05)
        step = max(1, common_idx.size // 12000)
        arr_idx = common_idx[::step]
        H_arr = cohort.haplotypes[:, :, arr_idx]
        D_arr = cohort.dosages[:, arr_idx]
        mafs_arr = cohort.mafs[arr_idx]
        cm_arr = np.interp(cohort.positions[arr_idx], bp_ref, cm_ref)

        rare_idx = np.flatnonzero((cohort.mafs >= 0.002) & (cohort.mafs < 0.05))
        eval_idx = np.sort(np.concatenate([arr_idx, rare_idx[:: max(1, rare_idx.size // 10000)]]))
        D_eval = cohort.dosages[:, eval_idx]
        mafs_eval = cohort.mafs[eval_idx]
        env_grad = make_spatial_confounder(cohort.coords, mode="gradient")

        methods: dict[str, tuple[np.ndarray, float]] = {}

        t = time.time()
        K_c = snp_dosage_grm(D_arr, mafs_arr, min_maf=0.05)
        methods["Common-SNP PCA"] = (kernel_pca_from_gram(K_c, n_components=n_comp)[0], time.time() - t)

        t = time.time()
        K_r = snp_dosage_grm(cohort.dosages, cohort.mafs, min_maf=0.002, max_maf=0.05)
        methods["Rare-SNP PCA (WGS)"] = (kernel_pca_from_gram(K_r, n_components=n_comp)[0], time.time() - t)

        t = time.time()
        methods["True ARG (T<=200)"] = (
            compute_true_tree_sequence_pcs(cohort.ts, n_components=n_comp, max_time=200.0),
            time.time() - t,
        )

        # Fixed SNP-count HSK-k (consistent non-overlapping stride=k)
        for k in [10, 20, 40, 80]:
            t = time.time()
            pcs, _ = haplotype_spectrum_svd_multichrom(
                [H_arr], n_components=n_comp, window_size=k, stride=k, solver="lanczos"
            )
            methods[f"HSK-k={k}"] = (pcs, time.time() - t)

        # Genetic-map (cM) HSK-cM (non-overlapping step_cm=w_cm) + equal-window Oppong ablation
        for w_cm in [0.02, 0.05, 0.10, 0.20, 0.50]:
            t = time.time()
            pcs, _ = haplotype_spectrum_svd_multichrom(
                [H_arr], n_components=n_comp, cm_pos_list=[cm_arr], window_cm=w_cm, step_cm=w_cm, solver="lanczos"
            )
            methods[f"HSK-{w_cm:.2f}cM"] = (pcs, time.time() - t)

        t = time.time()
        pcs_eq, _ = haplotype_spectrum_svd_multichrom(
            [H_arr], n_components=n_comp, cm_pos_list=[cm_arr], window_cm=0.20, step_cm=0.20,
            window_weighting="equal", solver="lanczos"
        )
        methods["HSK-0.20cM (equal-wt)"] = (pcs_eq, time.time() - t)

        # Durbin (2014) PBWT-IBD sharing PCA
        for min_cm in [0.25, 0.50, 1.00]:
            t = time.time()
            K_ibd, _ = pbwt_ibd_sharing_matrix([H_arr], [cm_arr], min_cm=min_cm, min_snps=15, log_transform=True)
            pcs_ibd, _ = kernel_pca_from_gram(K_ibd, n_components=n_comp)
            methods[f"PBWT-IBD (>={min_cm:.2f}cM)"] = (pcs_ibd, time.time() - t)

        methods["Oracle Coords"] = (cohort.coords, 0.0)

        for name, (cov, dt) in methods.items():
            s_m = evaluate_structure_recovery(cov, cohort.coords, cohort.deme_ids, seed=seed)
            g_m = evaluate_confounded_gwas(D_eval, mafs_eval, env_grad, cov, n_causal=20, seed=seed)
            mr_m = evaluate_confounded_mr(
                D_eval, mafs_eval, cohort.deme_ids, env_grad, cov,
                true_beta_xy=0.0, n_instruments=15, n_replicates=50, seed=seed + 100
            )
            rows.append(
                {
                    "seed": seed,
                    "method": name,
                    "runtime_s": dt,
                    "spatial_r2": s_m["spatial_r2"],
                    "deme_knn_acc": s_m["deme_knn_acc"],
                    "grad_lambda_all": g_m["lambda_gc_all"],
                    "grad_null_fpr_001": g_m["null_fpr_001"],
                    "grad_causal_power": g_m["causal_power_001"],
                    "mr_n_valid": mr_m["mr_n_valid"],
                    "mr_n_attempted": mr_m["mr_n_attempted"],
                    "mr_score_mae": mr_m["mr_score_mae"],
                    "mr_score_signed_bias": mr_m["mr_score_signed_bias"],
                    "mr_score_fpr05": mr_m["mr_score_fpr05"],
                    "mr_ivw_fpr05": mr_m["mr_ivw_fpr05"],
                }
            )
        print(f"  Completed variable-recomb seed={seed} in {time.time() - t0:.1f}s", flush=True)

    df_raw = pd.DataFrame(rows)
    df_mean = df_raw.groupby("method", as_index=False).mean(numeric_only=True)
    df_std = df_raw.groupby("method", as_index=False).std(numeric_only=True)
    df_raw.to_csv(out_dir / "exp5_cm_vs_k_raw.csv", index=False)
    df_mean.to_csv(out_dir / "exp5_cm_vs_k_mean.csv", index=False)

    order = [
        "Common-SNP PCA",
        "Rare-SNP PCA (WGS)",
        "True ARG (T<=200)",
        "HSK-k=10",
        "HSK-k=20",
        "HSK-k=40",
        "HSK-k=80",
        "HSK-0.02cM",
        "HSK-0.05cM",
        "HSK-0.10cM",
        "HSK-0.20cM",
        "HSK-0.20cM (equal-wt)",
        "HSK-0.50cM",
        "PBWT-IBD (>=0.25cM)",
        "PBWT-IBD (>=0.50cM)",
        "PBWT-IBD (>=1.00cM)",
        "Oracle Coords",
    ]
    sub = df_mean.set_index("method").reindex(order).reset_index()
    print(f"\n=== EXP 5: VARIABLE RECOMBINATION MAP (Real GRCh38 chr22 Map, Mean over {len(seeds)} Seeds) ===", flush=True)
    print(sub[["method", "spatial_r2", "deme_knn_acc", "grad_lambda_all", "grad_null_fpr_001", "mr_score_mae", "mr_score_fpr05", "mr_n_valid", "runtime_s"]].to_string(index=False, float_format=lambda x: f"{x:.3f}"), flush=True)

    # Paired 95% CI comparisons across all 10 seeds
    from scipy import stats
    piv_r2 = df_raw.pivot(index="seed", columns="method", values="spatial_r2")
    for comp in ["HSK-k=40", "True ARG (T<=200)", "HSK-0.20cM (equal-wt)"]:
        diff = piv_r2["HSK-0.20cM"] - piv_r2[comp]
        m_d = float(diff.mean())
        se_d = float(diff.std(ddof=1) / np.sqrt(len(diff)))
        ci_half = float(stats.t.ppf(0.975, df=len(diff) - 1) * se_d)
        print(f"  Paired ΔR² (HSK-0.20cM vs {comp:22s}): {m_d:+.4f} (95% CI [{m_d - ci_half:+.4f}, {m_d + ci_half:+.4f}], {(diff > 0).sum()}/{len(diff)} positive)", flush=True)

    plot_order = [m for m in order if m != "Oracle Coords"]
    sub_p = df_mean.set_index("method").reindex(plot_order).reset_index()
    sub_std = df_std.set_index("method").reindex(plot_order).reset_index()
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.5, 5.6), dpi=150)
    y_pos = np.arange(len(plot_order))
    colors = (
        ["#ff7f0e", "#2ca02c", "#d62728"]
        + ["#6baed6", "#3182bd", "#08519c", "#08306b"]
        + ["#a1d99b", "#74c476", "#31a354", "#006d2c", "#17becf", "#00441b"]
        + ["#bcbddc", "#807dba", "#54278f"]
    )
    ax1.barh(y_pos, sub_p["spatial_r2"], xerr=sub_std["spatial_r2"], color=colors, alpha=0.9, capsize=2)
    ax1.set_yticks(y_pos)
    ax1.set_yticklabels(plot_order, fontsize=8.5)
    ax1.invert_yaxis()
    ax1.set_xlabel("Out-of-Sample Spatial R² ↑")
    ax1.set_title("A. Spatial Recovery Under Variable Recombination\n(10 Seeds, Real GRCh38 chr22 Map)", fontsize=10, fontweight="bold")
    ax1.grid(axis="x", alpha=0.25)

    ax2.barh(y_pos, sub_p["grad_lambda_all"], xerr=sub_std["grad_lambda_all"], color=colors, alpha=0.9, capsize=2)
    ax2.axvline(1.0, color="black", ls="--", lw=1.2)
    ax2.set_yticks(y_pos)
    ax2.set_yticklabels([""] * len(plot_order))
    ax2.invert_yaxis()
    ax2.set_xlabel("GWAS Genomic Inflation λ_GC (ideal = 1.0) ↓")
    ax2.set_title("B. Confounded GWAS Calibration\n(Real Human chr22 Hotspots & Coldspots)", fontsize=10, fontweight="bold")
    ax2.grid(axis="x", alpha=0.25)

    plt.tight_layout()
    plt.savefig(out_dir / "exp5_cm_vs_k_variable_recomb.png", bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    main()
