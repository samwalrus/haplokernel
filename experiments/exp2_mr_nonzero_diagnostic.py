"""Targeted Diagnostics:
1. Experiment 2 nonzero causal effect (beta = 0.30) diagnostic: mean estimate, bias, 95% coverage,
   power, and Sample-2 score-on-exposure calibration slope for BOTH Allele-Score MR and LD-pruned IVW.
2. Experiment 5 exact marker coverage of 0.20 cM windows after min_snps=5, max_snps=160 bounds
   across all 10 archived seeds on the real GRCh38 chr22 map.
"""

from __future__ import annotations

import sys
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import norm

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "experiments"))

from exp5_cm_vs_k_variable_recomb import (
    load_plink_recomb_map,
    make_msprime_ratemap_from_plink,
    simulate_grid_variable_recomb,
)
from haplokernel.gwas_mr import make_spatial_confounder


def residualize(X: np.ndarray, C: np.ndarray | None) -> np.ndarray:
    n = X.shape[0]
    X_cov = np.ones((n, 1), dtype=np.float64) if (C is None or C.shape[1] == 0) else np.column_stack([np.ones(n), C])
    U, s, _ = np.linalg.svd(X_cov, full_matrices=False)
    Q = U[:, s > 1e-10 * s[0]]
    return X - Q @ (Q.T @ X)


from haplokernel.kernels import build_genetic_map_windows, haplotype_spectrum_grm, kernel_pca_from_gram
from haplokernel.simulate import (
    simulate_discrete_islands,
    simulate_hierarchical_tree,
    simulate_recent_admixture,
    simulate_stepping_stone_grid,
)


def eval_nonzero_mr_diagnostic(
    dosages: np.ndarray,
    mafs: np.ndarray,
    deme_ids: np.ndarray,
    env: np.ndarray,
    covariates: np.ndarray | None,
    true_beta_xy: float = 0.30,
    n_instruments: int = 15,
    n_replicates: int = 50,
    seed: int = 42,
) -> dict[str, float]:
    rng = np.random.default_rng(seed)
    n, m = dosages.shape
    perm = rng.permutation(n)
    half = n // 2
    idx1, idx2 = perm[:half], perm[half : 2 * half]

    G1, G2 = dosages[idx1].astype(np.float64), dosages[idx2].astype(np.float64)
    e1, e2 = env[idx1], env[idx2]
    C1 = covariates[idx1] if covariates is not None else None
    C2 = covariates[idx2] if covariates is not None else None

    G1_res = residualize(G1, C1)
    G2_res = residualize(G2, C2)
    g1_ss = np.sum(G1_res ** 2, axis=0)
    g2_ss = np.sum(G2_res ** 2, axis=0)
    mac1 = np.minimum(G1.sum(axis=0), 2 * half - G1.sum(axis=0))
    mac2 = np.minimum(G2.sum(axis=0), 2 * half - G2.sum(axis=0))
    estimable = (mac1 >= 5) & (mac2 >= 5) & (g1_ss > 1e-4) & (g2_ss > 1e-4)

    common_cand = np.where((mafs >= 0.05) & estimable)[0]
    G1_unit = G1_res / np.sqrt(np.maximum(g1_ss, 1e-12))[None, :]
    G2_unit = G2_res / np.sqrt(np.maximum(g2_ss, 1e-12))[None, :]
    df1 = max(half - (C1.shape[1] if C1 is not None else 0) - 2, 10)
    df2 = max(half - (C2.shape[1] if C2 is not None else 0) - 2, 10)

    sc_est, sc_cov, sc_pow, sc_cal = [], [], [], []
    ivw_est, ivw_cov, ivw_pow = [], [], []

    for _ in range(n_replicates):
        n_c = min(30, common_cand.size)
        c_idx = rng.choice(common_cand, size=n_c, replace=False)
        eff = rng.normal(0.0, 0.35, size=n_c)

        x1 = (G1[:, c_idx] @ eff) + 0.9 * e1 + rng.normal(0.0, 1.0, size=half)
        x2 = (G2[:, c_idx] @ eff) + 0.9 * e2 + rng.normal(0.0, 1.0, size=half)
        y2 = true_beta_xy * x2 + 0.9 * e2 + rng.normal(0.0, 1.0, size=half)

        x1_r = residualize(x1[:, None], C1)[:, 0]
        x2_r = residualize(x2[:, None], C2)[:, 0]
        y2_r = residualize(y2[:, None], C2)[:, 0]

        g1_hat = (G1_res.T @ x1_r) / np.maximum(g1_ss, 1e-12)
        ssr1 = np.maximum(float(np.sum(x1_r ** 2)) - (g1_hat ** 2) * g1_ss, 1e-12)
        se1 = np.sqrt((ssr1 / df1) / np.maximum(g1_ss, 1e-12))
        f1 = np.where(estimable, (g1_hat / se1) ** 2, -1.0)

        order = np.argsort(f1)[::-1]
        picked: list[int] = []
        for idx_s in order:
            if not estimable[idx_s] or f1[idx_s] <= 0.0:
                break
            if not picked:
                picked.append(int(idx_s))
            else:
                r1_sq = (G1_unit[:, picked].T @ G1_unit[:, idx_s]) ** 2
                r2_sq = (G2_unit[:, picked].T @ G2_unit[:, idx_s]) ** 2
                if float(np.max(r1_sq)) < 0.01 and float(np.max(r2_sq)) < 0.01:
                    picked.append(int(idx_s))
            if len(picked) >= n_instruments:
                break

        top_inst = np.asarray(picked, dtype=int)
        gx = g1_hat[top_inst]
        S2 = G2_res[:, top_inst] @ gx
        s2_ss = float(np.sum(S2 ** 2))

        # Score-on-outcome slope & exact SE
        b_sc = float(np.dot(S2, y2_r)) / s2_ss
        r_sc = y2_r - b_sc * S2
        se_sc = float(np.sqrt((np.sum(r_sc ** 2) / df2) / s2_ss))
        sc_est.append(b_sc)
        sc_cov.append(abs(b_sc - true_beta_xy) <= 1.95996398454 * se_sc)
        sc_pow.append(2.0 * norm.sf(abs(b_sc / se_sc)) < 0.05)
        # Calibration slope: direct regression of exposure x2_r on score S2 in outcome sample!
        sc_cal.append(float(np.dot(S2, x2_r)) / s2_ss)

        # LD-pruned IVW
        gy = (G2_res[:, top_inst].T @ y2_r) / g2_ss[top_inst]
        ssr2 = np.maximum(float(np.sum(y2_r ** 2)) - (gy ** 2) * g2_ss[top_inst], 1e-12)
        se_y = np.sqrt((ssr2 / df2) / g2_ss[top_inst])
        w = (gx ** 2) / (se_y ** 2)
        b_ivw = float(np.sum(w * (gy / gx)) / np.sum(w))
        se_ivw = float(np.sqrt(1.0 / np.sum(w)))
        ivw_est.append(b_ivw)
        ivw_cov.append(abs(b_ivw - true_beta_xy) <= 1.95996398454 * se_ivw)
        ivw_pow.append(2.0 * norm.sf(abs(b_ivw / se_ivw)) < 0.05)

    return {
        "score_mean": float(np.mean(sc_est)),
        "score_bias": float(np.mean(sc_est) - true_beta_xy),
        "score_cov95": float(np.mean(sc_cov)),
        "score_power": float(np.mean(sc_pow)),
        "score_exp_cal_slope": float(np.mean(sc_cal)),
        "ivw_mean": float(np.mean(ivw_est)),
        "ivw_bias": float(np.mean(ivw_est) - true_beta_xy),
        "ivw_cov95": float(np.mean(ivw_cov)),
        "ivw_power": float(np.mean(ivw_pow)),
    }


def main() -> None:
    out_dir = ROOT / "results"
    print("=== 1. Nonzero Causal MR Diagnostic (beta = 0.30, 4 Regimes x 3 Seeds x 50 Reps) ===", flush=True)
    reg_fns = {
        "SteppingStone": lambda s: simulate_stepping_stone_grid(seed=s),
        "Islands": lambda s: simulate_discrete_islands(seed=s),
        "Hierarchical": lambda s: simulate_hierarchical_tree(seed=s),
        "Admixture": lambda s: simulate_recent_admixture(seed=s),
    }
    rows = []
    for reg, fn in reg_fns.items():
        for seed in (42, 101, 202):
            coh = fn(seed)
            common = coh.mafs >= 0.05
            H_c = coh.haplotypes[:, :, common]
            K_c, _ = haplotype_spectrum_grm(H_c, window_size=1, stride=1, standardize=True, min_hap_count=1)
            pcs_snp, _ = kernel_pca_from_gram(K_c, n_components=10)
            K_40, _ = haplotype_spectrum_grm(H_c, window_size=40, stride=40, standardize=True, min_hap_count=2)
            pcs_40, _ = kernel_pca_from_gram(K_40, n_components=10)
            env = make_spatial_confounder(coh.coords, mode="gradient")
            for m_name, cov in [("Common-SNP PCA", pcs_snp), ("HSK-40 (Common)", pcs_40), ("Oracle Coords", coh.coords)]:
                res = eval_nonzero_mr_diagnostic(coh.dosages, coh.mafs, coh.deme_ids, env, cov, true_beta_xy=0.30, n_replicates=50, seed=seed + 250)
                rows.append({"regime": reg, "seed": seed, "method": m_name, **res})
    df_nz = pd.DataFrame(rows)
    df_nz.to_csv(out_dir / "exp2_mr_nonzero_diagnostic.csv", index=False)
    agg = df_nz.groupby("method")[["score_mean", "score_bias", "score_cov95", "score_power", "score_exp_cal_slope", "ivw_mean", "ivw_bias", "ivw_cov95", "ivw_power"]].mean()
    print(agg.to_string(float_format=lambda x: f"{x:.3f}"), flush=True)

    print("\n=== 2. Exp 5 Exact Marker Coverage of 0.20 cM Windows Across 10 Seeds ===", flush=True)
    bp_map, cm_map = load_plink_recomb_map(ROOT / "data" / "maps" / "grch38" / "no_chr_in_chrom_field" / "plink.chr22.GRCh38.map")
    ratemap, bp_sub, cm_sub = make_msprime_ratemap_from_plink(bp_map, cm_map)
    covs = []
    for seed in [42, 101, 202, 303, 404, 505, 606, 707, 808, 909]:
        coh = simulate_grid_variable_recomb(ratemap=ratemap, seed=seed)
        common_idx = np.flatnonzero(coh.mafs >= 0.05)
        arr_idx = common_idx[:: max(1, common_idx.size // 12000)]
        cm_common = np.interp(coh.positions[arr_idx], bp_sub, cm_sub)
        wins = build_genetic_map_windows(cm_common, window_cm=0.20, step_cm=0.20, min_snps=5, max_snps=160)
        covered = np.zeros(len(cm_common), dtype=bool)
        for lo, hi in wins:
            covered[lo:hi] = True
        covs.append(float(covered.mean()))
    print(f"  Mean array-SNP coverage of HSK-0.20cM across 10 seeds: {100*np.mean(covs):.2f}% (range {100*min(covs):.1f}%-{100*max(covs):.1f}%)", flush=True)


if __name__ == "__main__":
    main()
