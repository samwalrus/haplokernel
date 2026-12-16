"""Spatial structure evaluation, confounded GWAS, and Mendelian Randomization stress tests."""

from __future__ import annotations

from typing import Dict, Optional, Tuple

import numpy as np
from scipy import stats
from sklearn.linear_model import RidgeCV
from sklearn.model_selection import KFold
from sklearn.neighbors import KNeighborsClassifier


def evaluate_structure_recovery(
    embedding: np.ndarray, coords: np.ndarray, deme_ids: np.ndarray, seed: int = 42
) -> Dict[str, float]:
    """Measure out-of-sample continuous coordinate R^2 and discrete deme k-NN accuracy."""
    kf = KFold(n_splits=5, shuffle=True, random_state=seed)
    preds = np.zeros_like(coords)
    knn_correct = 0
    total = 0

    for tr, te in kf.split(embedding):
        reg = RidgeCV(alphas=np.logspace(-3, 3, 13))
        reg.fit(embedding[tr], coords[tr])
        preds[te] = reg.predict(embedding[te])

        knn = KNeighborsClassifier(n_neighbors=7)
        knn.fit(embedding[tr], deme_ids[tr])
        knn_correct += int(np.sum(knn.predict(embedding[te]) == deme_ids[te]))
        total += te.size

    ss_res = np.sum((coords - preds) ** 2, axis=0)
    ss_tot = np.sum((coords - coords.mean(axis=0, keepdims=True)) ** 2, axis=0)
    r2 = float(np.mean(1.0 - ss_res / (ss_tot + 1e-12)))

    return {
        "spatial_r2": r2,
        "deme_knn_acc": knn_correct / total,
    }


def make_spatial_confounder(
    coords: np.ndarray, mode: str = "gradient", rng: Optional[np.random.Generator] = None
) -> np.ndarray:
    """Generate a standardized spatially stratified environmental confounder E.

    Modes
    -----
    gradient : Smooth 2D diagonal geographic gradient.
    patch    : Sharp regional hotspot (the 'more nuts on one island' scenario).
    nonlinear: Radial / ring-shaped environmental confounder (tests non-linear structure).
    """
    c = (coords - coords.mean(axis=0)) / (coords.std(axis=0) + 1e-8)
    if mode == "gradient":
        E = 0.7 * c[:, 0] + 0.7 * c[:, 1]
    elif mode == "patch":
        # Top-right corner quadrant has elevated environmental exposure
        med0, med1 = np.median(coords[:, 0]), np.median(coords[:, 1])
        E = ((coords[:, 0] > med0) & (coords[:, 1] > med1)).astype(np.float64)
    elif mode == "nonlinear":
        # Distance from center of grid (radial pattern)
        E = np.sqrt(c[:, 0] ** 2 + c[:, 1] ** 2)
    else:
        raise ValueError(f"Unknown confounder mode: {mode}")

    E = (E - E.mean()) / (E.std() + 1e-8)
    return E


def _residualize_genotypes(
    dosages: np.ndarray, covariates: Optional[np.ndarray]
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, int]:
    """Pre-compute covariate orthonormal basis Q and residualized genotypes G_res."""
    n_ind = dosages.shape[0]
    if covariates is None or covariates.shape[1] == 0:
        X_cov = np.ones((n_ind, 1), dtype=np.float64)
    else:
        X_cov = np.column_stack([np.ones(n_ind, dtype=np.float64), covariates])

    U, s, _ = np.linalg.svd(X_cov, full_matrices=False)
    rank = int(np.sum(s > 1e-10 * s[0]))
    Q = U[:, :rank]
    df = n_ind - rank - 1
    if df <= 2:
        raise ValueError("Insufficient residual degrees of freedom for GWAS.")

    G = dosages.astype(np.float64)
    G_res = G - Q @ (Q.T @ G)
    g_ss = np.sum(G_res ** 2, axis=0)
    return Q, G_res, g_ss, df


def _gwas_from_precomputed(
    Q: np.ndarray, G_res: np.ndarray, g_ss: np.ndarray, df: int, y: np.ndarray
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Fast GWAS given pre-residualized G_res and basis Q."""
    n_snps = G_res.shape[1]
    y_res = y - Q @ (Q.T @ y)
    valid = g_ss > 1e-10

    betas = np.zeros(n_snps, dtype=np.float64)
    ses = np.full(n_snps, np.nan, dtype=np.float64)
    pvals = np.ones(n_snps, dtype=np.float64)

    g_y = G_res[:, valid].T @ y_res
    b = g_y / g_ss[valid]
    y_ss = float(np.dot(y_res, y_res))
    rss = np.maximum(y_ss - b * g_y, 1e-12)
    se = np.sqrt((rss / df) / g_ss[valid])
    t_stat = b / (se + 1e-12)
    p = 2.0 * stats.t.sf(np.abs(t_stat), df=df)

    betas[valid] = b
    ses[valid] = se
    pvals[valid] = p
    return betas, ses, pvals


def run_fast_gwas(
    dosages: np.ndarray, y: np.ndarray, covariates: Optional[np.ndarray] = None
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Vectorized OLS GWAS via SVD residualization: y ~ g_j + covariates + intercept."""
    Q, G_res, g_ss, df = _residualize_genotypes(dosages, covariates)
    return _gwas_from_precomputed(Q, G_res, g_ss, df, y)


def genomic_inflation_lambda(pvals: np.ndarray) -> float:
    """Compute standard genomic control inflation factor lambda_GC."""
    p_clip = np.clip(pvals, 1e-300, 1.0)
    chi2_vals = stats.chi2.isf(p_clip, df=1)
    return float(np.median(chi2_vals) / stats.chi2.ppf(0.5, df=1))


def evaluate_confounded_gwas(
    dosages: np.ndarray,
    mafs: np.ndarray,
    env_confounder: np.ndarray,
    covariates: Optional[np.ndarray],
    n_causal: int = 20,
    h2_causal: float = 0.25,
    env_var: float = 0.50,
    seed: int = 42,
) -> Dict[str, float]:
    """Evaluate GWAS calibration (lambda_GC, FPR on null SNPs) AND causal power.

    Testing causal power alongside null inflation explicitly detects over-adjustment
    (e.g., if a flexible non-linear embedding absorbs real genetic signal).
    """
    rng = np.random.default_rng(seed)
    n_ind, n_snps = dosages.shape

    # Sample causal SNPs spaced across common variants
    common_idx = np.flatnonzero(mafs >= 0.05)
    causal_idx = rng.choice(common_idx, size=n_causal, replace=False)
    causal_mask = np.zeros(n_snps, dtype=bool)
    causal_mask[causal_idx] = True

    # Null SNPs far from causal SNPs (simple index buffer of 50 SNPs to avoid LD tagging)
    null_mask = np.ones(n_snps, dtype=bool)
    for ci in causal_idx:
        null_mask[max(0, ci - 50) : min(n_snps, ci + 51)] = False

    G_causal = dosages[:, causal_idx].astype(np.float64)
    G_causal = (G_causal - G_causal.mean(axis=0)) / (G_causal.std(axis=0) + 1e-8)
    true_eff = rng.normal(0.0, 1.0, size=n_causal)
    g_component = G_causal @ true_eff
    g_component = np.sqrt(h2_causal) * g_component / (g_component.std() + 1e-8)

    e_component = np.sqrt(env_var) * env_confounder
    noise_var = max(1.0 - h2_causal - env_var, 0.05)
    eps = rng.normal(0.0, np.sqrt(noise_var), size=n_ind)

    # Pre-residualize genotypes once for both null and causal scans
    Q, G_res, g_ss, df = _residualize_genotypes(dosages, covariates)

    # 1. Purely null spatially confounded phenotype (cleanest lambda_GC measurement)
    y_null = e_component + rng.normal(0.0, np.sqrt(1.0 - env_var), size=n_ind)
    _, _, p_null = _gwas_from_precomputed(Q, G_res, g_ss, df, y_null)

    common_null = mafs >= 0.05
    rare_null = (mafs >= 0.005) & (mafs < 0.05)

    # 2. Causal + spatially confounded phenotype (measures power vs. over-adjustment)
    y_causal = g_component + e_component + eps
    _, _, p_causal = _gwas_from_precomputed(Q, G_res, g_ss, df, y_causal)

    return {
        "lambda_gc_all": genomic_inflation_lambda(p_null),
        "lambda_gc_common": genomic_inflation_lambda(p_null[common_null]),
        "lambda_gc_rare": genomic_inflation_lambda(p_null[rare_null]) if np.any(rare_null) else np.nan,
        "null_fpr_001": float(np.mean(p_null < 1e-3)),
        "null_fpr_05": float(np.mean(p_null < 0.05)),
        "causal_power_001": float(np.mean(p_causal[causal_idx] < 1e-3)),
        "causal_null_lambda": genomic_inflation_lambda(p_causal[null_mask]),
    }


def evaluate_confounded_mr(
    dosages: np.ndarray,
    mafs: np.ndarray,
    deme_ids: np.ndarray,
    env_confounder: np.ndarray,
    covariates: Optional[np.ndarray],
    true_beta_xy: float = 0.0,
    n_instruments: int = 15,
    n_replicates: int = 20,
    seed: int = 123,
) -> Dict[str, float]:
    """Two-sample Mendelian Randomization stress test under spatial confounding.

    Splits each deme evenly into Exposure Sample (S1) and Outcome Sample (S2).
    Tests BOTH:
      (a) Oracle instruments (true causal variants of X) — detects outcome-side stratification bias.
      (b) GWAS-selected instruments (top SNPs from S1 GWAS of X) — detects spurious
          spatially confounded instruments leaking into MR!
    """
    rng = np.random.default_rng(seed)
    n_ind, n_snps = dosages.shape
    common_idx = np.flatnonzero(mafs >= 0.05)

    # Stratified 50/50 split across demes so both samples share the spatial structure
    s1_idx, s2_idx = [], []
    for d in np.unique(deme_ids):
        members = np.flatnonzero(deme_ids == d)
        perm = rng.permutation(members)
        mid = perm.size // 2
        s1_idx.append(perm[:mid])
        s2_idx.append(perm[mid:])
    s1 = np.concatenate(s1_idx)
    s2 = np.concatenate(s2_idx)

    cov1 = None if covariates is None else covariates[s1]
    cov2 = None if covariates is None else covariates[s2]
    G1, G2 = dosages[s1], dosages[s2]

    # Pre-residualize genotype matrices ONCE across all replicates!
    Q1, G1_res, g1_ss, df1 = _residualize_genotypes(G1, cov1)
    Q2, G2_res, g2_ss, df2 = _residualize_genotypes(G2, cov2)

    oracle_betas = []
    oracle_pvals = []
    gwas_sel_betas = []
    gwas_sel_pvals = []
    gwas_sel_pvals_zero = []

    for rep in range(n_replicates):
        inst_idx = rng.choice(common_idx, size=n_instruments, replace=False)
        G_inst_all = dosages[:, inst_idx].astype(np.float64)
        G_inst_all = (G_inst_all - G_inst_all.mean(axis=0)) / (G_inst_all.std(axis=0) + 1e-8)

        alpha_eff = rng.uniform(0.18, 0.30, size=n_instruments) * rng.choice([-1.0, 1.0], size=n_instruments)
        g_x = G_inst_all @ alpha_eff
        g_x = np.sqrt(0.30) * g_x / (g_x.std() + 1e-8)

        # Exposure X and Outcome Y share strong spatial environmental confounder E
        X_all = g_x + np.sqrt(0.45) * env_confounder + rng.normal(0, np.sqrt(0.25), size=n_ind)
        Y_all = (
            true_beta_xy * X_all
            + np.sqrt(0.55) * env_confounder
            + rng.normal(0, np.sqrt(0.45), size=n_ind)
        )

        # Exposure GWAS in S1, Outcome GWAS in S2 (using pre-residualized genotypes)
        bx, sex, px = _gwas_from_precomputed(Q1, G1_res, g1_ss, df1, X_all[s1])
        by, sey, _ = _gwas_from_precomputed(Q2, G2_res, g2_ss, df2, Y_all[s2])

        # (a) Oracle instruments IVW
        w_o = (bx[inst_idx] ** 2) / (sey[inst_idx] ** 2 + 1e-12)
        if np.sum(w_o) > 0:
            b_ivw_o = float(np.sum(bx[inst_idx] * by[inst_idx] / (sey[inst_idx] ** 2 + 1e-12)) / np.sum(w_o))
            se_ivw_o = float(1.0 / np.sqrt(np.sum(w_o)))
            p_ivw_o = float(2.0 * stats.norm.sf(abs(b_ivw_o - true_beta_xy) / (se_ivw_o + 1e-12)))
            oracle_betas.append(b_ivw_o)
            oracle_pvals.append(p_ivw_o)

        # (b) GWAS-selected instruments (top 15 independent-ish peaks by greedy clumping)
        order = np.argsort(px)
        sel = []
        for idx in order:
            if all(abs(int(idx) - int(s)) > 50 for s in sel):
                sel.append(int(idx))
                if len(sel) >= n_instruments:
                    break
        sel_arr = np.array(sel, dtype=np.int64)
        w_s = (bx[sel_arr] ** 2) / (sey[sel_arr] ** 2 + 1e-12)
        if np.sum(w_s) > 0:
            b_ivw_s = float(np.sum(bx[sel_arr] * by[sel_arr] / (sey[sel_arr] ** 2 + 1e-12)) / np.sum(w_s))
            se_ivw_s = float(1.0 / np.sqrt(np.sum(w_s)))
            p_ivw_s = float(2.0 * stats.norm.sf(abs(b_ivw_s - true_beta_xy) / (se_ivw_s + 1e-12)))
            p_zero = float(2.0 * stats.norm.sf(abs(b_ivw_s) / (se_ivw_s + 1e-12)))
            gwas_sel_betas.append(b_ivw_s)
            gwas_sel_pvals.append(p_ivw_s)
            gwas_sel_pvals_zero.append(p_zero)

    ob = np.array(oracle_betas)
    sb = np.array(gwas_sel_betas)
    return {
        "mr_oracle_abs_bias": float(np.mean(np.abs(ob - true_beta_xy))),
        "mr_oracle_rmse": float(np.sqrt(np.mean((ob - true_beta_xy) ** 2))),
        "mr_oracle_fpr05": float(np.mean(np.array(oracle_pvals) < 0.05)),
        "mr_gwas_abs_bias": float(np.mean(np.abs(sb - true_beta_xy))),
        "mr_gwas_signed_bias": float(np.mean(sb - true_beta_xy)),
        "mr_gwas_rmse": float(np.sqrt(np.mean((sb - true_beta_xy) ** 2))),
        "mr_gwas_fpr05": float(np.mean(np.array(gwas_sel_pvals) < 0.05)),
        "mr_gwas_reject0_rate": float(np.mean(np.array(gwas_sel_pvals_zero) < 0.05)),
    }
