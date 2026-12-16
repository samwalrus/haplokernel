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
    nonlinear: Radial pattern (or non-linear harmonic sin(2*theta) when points lie
               on a constant-radius circle, such as symmetric discrete islands).
    """
    c = (coords - coords.mean(axis=0)) / (coords.std(axis=0) + 1e-8)
    if mode == "gradient":
        E = 0.7 * c[:, 0] + 0.7 * c[:, 1]
    elif mode == "patch":
        med0, med1 = np.median(coords[:, 0]), np.median(coords[:, 1])
        E = ((coords[:, 0] > med0) & (coords[:, 1] > med1)).astype(np.float64)
        if E.std() < 1e-6:
            E = (coords[:, 0] > med0).astype(np.float64)
    elif mode == "nonlinear":
        rad = np.sqrt(c[:, 0] ** 2 + c[:, 1] ** 2)
        if rad.std() < 1e-3:
            # Circular island layout: use alternating 2nd-harmonic wave (orthogonal to linear x, y)
            theta = np.arctan2(coords[:, 1], coords[:, 0])
            E = np.sin(2.0 * theta) + 0.5 * np.cos(3.0 * theta)
        else:
            E = rad
    else:
        raise ValueError(f"Unknown confounder mode: {mode}")

    if E.std() < 1e-6:
        raise ValueError(f"Degenerate confounder generated for mode={mode}")
    E = (E - E.mean()) / E.std()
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


def _select_ld_pruned_instruments(
    px: np.ndarray,
    eligible_mask: np.ndarray,
    G_norm1: np.ndarray,
    G_norm2: np.ndarray,
    n_instruments: int,
    max_r2: float = 0.01,
) -> np.ndarray:
    """Select top GWAS exposure peaks with strict pairwise LD pruning (r^2 < max_r2)
    enforced in BOTH exposure and outcome residualized genotype matrices.
    """
    cand_idx = np.flatnonzero(eligible_mask)
    order = cand_idx[np.argsort(px[cand_idx])]
    sel: list[int] = []
    sel_vecs1: list[np.ndarray] = []
    sel_vecs2: list[np.ndarray] = []

    for idx in order:
        v1 = G_norm1[:, idx]
        v2 = G_norm2[:, idx]
        if sel:
            r1 = np.abs(np.column_stack(sel_vecs1).T @ v1)
            if np.max(r1 * r1) > max_r2:
                continue
            r2 = np.abs(np.column_stack(sel_vecs2).T @ v2)
            if np.max(r2 * r2) > max_r2:
                continue
        sel.append(int(idx))
        sel_vecs1.append(v1)
        sel_vecs2.append(v2)
        if len(sel) >= n_instruments:
            break
    return np.array(sel, dtype=np.int64)


def evaluate_confounded_mr(
    dosages: np.ndarray,
    mafs: np.ndarray,
    deme_ids: np.ndarray,
    env_confounder: np.ndarray,
    covariates: Optional[np.ndarray],
    true_beta_xy: float = 0.0,
    n_instruments: int = 15,
    n_replicates: int = 100,
    max_ld_r2: float = 0.01,
    seed: int = 123,
) -> Dict[str, float]:
    """Calibrated two-sample Mendelian Randomization stress test under spatial confounding.

    Improvements following independent statistical audit:
      1. Screens candidate instruments for positive residual variance in BOTH exposure (S1)
         and outcome (S2) samples so estimability failures never silently drop replicates.
      2. Enforces strict pairwise LD clumping (r^2 < max_ld_r2 in both adjusted samples)
         rather than crude marker-index spacing.
      3. Evaluates BOTH the exact covariance-aware Allele-Score MR test (Burgess et al., 2016:
         regressing Y2 on the S1-weighted genotype score S2 controlling for C2, exact Student-t
         null calibration at 5.0%) AND LD-pruned IVW, reporting valid/attempted counts,
         signed bias, MAE, RMSE, and Type I error / power.
    """
    rng = np.random.default_rng(seed)
    n_ind, n_snps = dosages.shape

    # Stratified 50/50 split across demes so both samples share the spatial structure
    s1_idx, s2_idx = [], []
    for d in np.unique(deme_ids):
        members = np.flatnonzero(deme_ids == d)
        perm = rng.permutation(members)
        mid = perm.size // 2
        if mid > 0:
            s1_idx.append(perm[:mid])
        if perm.size - mid > 0:
            s2_idx.append(perm[mid:])
    s1 = np.concatenate(s1_idx)
    s2 = np.concatenate(s2_idx)

    cov1 = None if covariates is None else covariates[s1]
    cov2 = None if covariates is None else covariates[s2]
    G1, G2 = dosages[s1], dosages[s2]

    Q1, G1_res, g1_ss, df1 = _residualize_genotypes(G1, cov1)
    Q2, G2_res, g2_ss, df2 = _residualize_genotypes(G2, cov2)

    # Estimable variants in BOTH samples (MAF >= 0.05 overall & non-degenerate residual variance)
    mac1 = np.minimum(G1.sum(axis=0), 2 * G1.shape[0] - G1.sum(axis=0))
    mac2 = np.minimum(G2.sum(axis=0), 2 * G2.shape[0] - G2.sum(axis=0))
    eligible_mask = (mafs >= 0.05) & (mac1 >= 5) & (mac2 >= 5) & (g1_ss > 1e-4) & (g2_ss > 1e-4)
    eligible_idx = np.flatnonzero(eligible_mask)

    # Unit-norm residualized genotypes for exact pairwise r^2 LD clumping
    G_norm1 = np.zeros_like(G1_res)
    G_norm2 = np.zeros_like(G2_res)
    G_norm1[:, eligible_idx] = G1_res[:, eligible_idx] / np.sqrt(g1_ss[eligible_idx])[None, :]
    G_norm2[:, eligible_idx] = G2_res[:, eligible_idx] / np.sqrt(g2_ss[eligible_idx])[None, :]

    score_betas = []
    score_pvals = []
    score_pvals_zero = []
    ivw_betas = []
    ivw_pvals = []
    ivw_pvals_zero = []
    max_pair_r2s = []
    n_valid = 0

    for rep in range(n_replicates):
        # Sample independent true exposure instruments from eligible common SNPs
        inst_idx = rng.choice(eligible_idx, size=min(n_instruments, eligible_idx.size), replace=False)
        G_inst_all = dosages[:, inst_idx].astype(np.float64)
        G_inst_all = (G_inst_all - G_inst_all.mean(axis=0)) / (G_inst_all.std(axis=0) + 1e-8)

        alpha_eff = rng.uniform(0.18, 0.30, size=inst_idx.size) * rng.choice([-1.0, 1.0], size=inst_idx.size)
        g_x = G_inst_all @ alpha_eff
        g_x = np.sqrt(0.30) * g_x / (g_x.std() + 1e-8)

        X_all = g_x + np.sqrt(0.45) * env_confounder + rng.normal(0.0, np.sqrt(0.25), size=n_ind)
        Y_all = (
            true_beta_xy * X_all
            + np.sqrt(0.55) * env_confounder
            + rng.normal(0.0, np.sqrt(0.45), size=n_ind)
        )

        bx, sex, px = _gwas_from_precomputed(Q1, G1_res, g1_ss, df1, X_all[s1])
        by, sey, _ = _gwas_from_precomputed(Q2, G2_res, g2_ss, df2, Y_all[s2])

        sel_arr = _select_ld_pruned_instruments(
            px, eligible_mask, G_norm1, G_norm2, n_instruments=n_instruments, max_r2=max_ld_r2
        )
        if sel_arr.size < 3:
            continue

        # Record realized max pairwise r^2 in S2 among selected instruments
        V2 = G_norm2[:, sel_arr]
        R2_mat = (V2.T @ V2) ** 2
        np.fill_diagonal(R2_mat, 0.0)
        max_pair_r2s.append(float(R2_mat.max()))

        # (1) Covariance-aware Allele-Score MR Test (Burgess et al. 2016):
        #     Regress residualized Y2 on exposure-weighted score S2 = G2_res[:, sel] @ bx[sel]
        #     Note: exact Student-t distribution with df2 under null & no unmeasured confounding!
        y2_res = Y_all[s2] - Q2 @ (Q2.T @ Y_all[s2])
        s2_score = G2_res[:, sel_arr] @ bx[sel_arr]
        s2_ss = float(np.dot(s2_score, s2_score))
        if s2_ss <= 1e-10:
            continue

        b_score = float(np.dot(s2_score, y2_res) / s2_ss)
        rss_score = max(float(np.dot(y2_res, y2_res)) - b_score * float(np.dot(s2_score, y2_res)), 1e-12)
        se_score = float(np.sqrt((rss_score / df2) / s2_ss))
        p_score = float(2.0 * stats.t.sf(abs(b_score - true_beta_xy) / (se_score + 1e-12), df=df2))
        p_score_zero = float(2.0 * stats.t.sf(abs(b_score) / (se_score + 1e-12), df=df2))

        # (2) LD-pruned IVW estimator (r^2 < max_ld_r2)
        if np.any(np.isnan(sey[sel_arr])) or np.any(sey[sel_arr] <= 1e-12):
            continue
        w_s = (bx[sel_arr] ** 2) / (sey[sel_arr] ** 2)
        b_ivw = float(np.sum(bx[sel_arr] * by[sel_arr] / (sey[sel_arr] ** 2)) / np.sum(w_s))
        se_ivw = float(1.0 / np.sqrt(np.sum(w_s)))
        p_ivw = float(2.0 * stats.norm.sf(abs(b_ivw - true_beta_xy) / (se_ivw + 1e-12)))
        p_ivw_zero = float(2.0 * stats.norm.sf(abs(b_ivw) / (se_ivw + 1e-12)))

        n_valid += 1
        score_betas.append(b_score)
        score_pvals.append(p_score)
        score_pvals_zero.append(p_score_zero)
        ivw_betas.append(b_ivw)
        ivw_pvals.append(p_ivw)
        ivw_pvals_zero.append(p_ivw_zero)

    sb = np.array(score_betas, dtype=np.float64)
    ib = np.array(ivw_betas, dtype=np.float64)
    return {
        "mr_n_attempted": float(n_replicates),
        "mr_n_valid": float(n_valid),
        "mr_max_inst_r2": float(np.mean(max_pair_r2s)) if max_pair_r2s else np.nan,
        # Primary calibrated covariance-aware Allele-Score MR metrics
        "mr_score_signed_bias": float(np.mean(sb - true_beta_xy)) if n_valid else np.nan,
        "mr_score_mae": float(np.mean(np.abs(sb - true_beta_xy))) if n_valid else np.nan,
        "mr_score_rmse": float(np.sqrt(np.mean((sb - true_beta_xy) ** 2))) if n_valid else np.nan,
        "mr_score_fpr05": float(np.mean(np.array(score_pvals) < 0.05)) if n_valid else np.nan,
        "mr_score_reject0_rate": float(np.mean(np.array(score_pvals_zero) < 0.05)) if n_valid else np.nan,
        # Secondary LD-pruned IVW metrics (also calibrated under r^2 < 0.01)
        "mr_ivw_signed_bias": float(np.mean(ib - true_beta_xy)) if n_valid else np.nan,
        "mr_ivw_mae": float(np.mean(np.abs(ib - true_beta_xy))) if n_valid else np.nan,
        "mr_ivw_rmse": float(np.sqrt(np.mean((ib - true_beta_xy) ** 2))) if n_valid else np.nan,
        "mr_ivw_fpr05": float(np.mean(np.array(ivw_pvals) < 0.05)) if n_valid else np.nan,
        "mr_ivw_reject0_rate": float(np.mean(np.array(ivw_pvals_zero) < 0.05)) if n_valid else np.nan,
    }
