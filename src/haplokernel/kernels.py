"""Structured haplotype kernels and spectral decompositions for population structure."""

from __future__ import annotations

from typing import Dict, Tuple

import numpy as np
from scipy import sparse
from scipy.linalg import eigh


def center_kernel(K: np.ndarray) -> np.ndarray:
    """Double-center an N x N kernel/similarity matrix."""
    row_mean = K.mean(axis=1, keepdims=True)
    col_mean = K.mean(axis=0, keepdims=True)
    grand_mean = K.mean()
    return K - row_mean - col_mean + grand_mean


def kernel_pca_from_gram(
    K: np.ndarray, n_components: int = 15
) -> Tuple[np.ndarray, Dict[str, float]]:
    """Compute top Kernel PCs from a symmetric similarity/kernel matrix.

    Returns
    -------
    pcs : ndarray of shape (N, n_components)
        Eigenvectors scaled by sqrt(eigenvalue).
    diagnostics : dict
        Eigenvalue diagnostics including fraction of negative eigenvalue mass
        (useful for checking PSD deviation on optimal-assignment similarities).
    """
    K_sym = 0.5 * (K + K.T)
    K_c = center_kernel(K_sym)
    eigvals, eigvecs = eigh(K_c)

    # Sort descending
    order = np.argsort(eigvals)[::-1]
    eigvals = eigvals[order]
    eigvecs = eigvecs[:, order]

    pos_sum = float(np.sum(eigvals[eigvals > 0]))
    neg_sum = float(np.sum(np.abs(eigvals[eigvals < 0])))
    neg_ratio = neg_sum / (pos_sum + neg_sum + 1e-12)

    top_vals = np.maximum(eigvals[:n_components], 0.0)
    pcs = eigvecs[:, :n_components] * np.sqrt(top_vals)[None, :]

    diagnostics = {
        "neg_eigenvalue_ratio": neg_ratio,
        "top_var_explained": float(np.sum(top_vals) / (pos_sum + 1e-12)),
    }
    return pcs, diagnostics


def snp_dosage_grm(
    dosages: np.ndarray, mafs: np.ndarray, min_maf: float = 0.0, max_maf: float = 0.5
) -> np.ndarray:
    """Compute standardized SNP Genetic Relationship Matrix (VanRaden / Patterson)."""
    mask = (mafs >= min_maf) & (mafs <= max_maf)
    G = dosages[:, mask].astype(np.float64)
    if G.shape[1] == 0:
        raise ValueError(f"No SNPs found in MAF range [{min_maf}, {max_maf}].")

    p = G.mean(axis=0) / 2.0
    sd = np.sqrt(2.0 * p * (1.0 - p))
    valid = sd > 1e-8
    G = G[:, valid]
    p = p[valid]
    sd = sd[valid]

    Z = (G - 2.0 * p[None, :]) / sd[None, :]
    K = (Z @ Z.T) / Z.shape[1]
    return K


def _encode_window_haplotypes(W_haps: np.ndarray) -> np.ndarray:
    """Encode (2*N, k) binary haplotypes into integer codes (supports arbitrary k)."""
    n_haps, k = W_haps.shape
    if k <= 63:
        weights = (1 << np.arange(k, dtype=np.uint64))
        return (W_haps.astype(np.uint64) @ weights)
    # Fallback for k >= 64: pack bits into fixed-width byte rows
    packed = np.packbits(W_haps, axis=1)
    view = np.ascontiguousarray(packed).view(np.dtype((np.void, packed.shape[1]))).ravel()
    _, inv = np.unique(view, return_inverse=True)
    return inv


def haplotype_spectrum_grm(
    haplotypes: np.ndarray,
    window_size: int,
    stride: int | None = None,
    standardize: bool = True,
    min_hap_count: int = 2,
) -> Tuple[np.ndarray, int]:
    """Compute the strictly PSD Haplotype-Allele Spectrum Kernel / Haplotype GRM (HSK-k).

    Each genomic window of `window_size` consecutive markers defines a multi-allelic
    haplotype locus. At window_size=1 with standardize=True, this reduces mathematically
    to the standard SNP GRM.

    Returns
    -------
    K : ndarray of shape (N, N)
        PSD haplotype kernel / GRM matrix.
    n_features : int
        Total number of retained haplotype allele features across all windows.
    """
    n_ind, _, n_snps = haplotypes.shape
    if stride is None:
        stride = window_size

    starts = list(range(0, n_snps - window_size + 1, stride))
    if not starts:
        raise ValueError(f"window_size={window_size} exceeds n_snps={n_snps}.")

    H_flat = haplotypes.reshape(2 * n_ind, n_snps)

    rows_list = []
    cols_list = []
    vals_list = []
    col_offset = 0

    for st in starts:
        codes = _encode_window_haplotypes(H_flat[:, st : st + window_size])
        uniq, inv, counts = np.unique(codes, return_inverse=True, return_counts=True)

        # Keep haplotype alleles seen at least `min_hap_count` times and not fixed (monomorphic)
        keep_mask = (counts >= min_hap_count) & (counts < 2 * n_ind)
        if not np.any(keep_mask):
            continue

        # Remap kept alleles to contiguous column indices
        remap = np.full(uniq.size, -1, dtype=np.int64)
        n_kept = int(np.sum(keep_mask))
        remap[keep_mask] = np.arange(n_kept, dtype=np.int64)

        mapped = remap[inv].reshape(n_ind, 2)
        h0 = mapped[:, 0]
        h1 = mapped[:, 1]

        # Build sparse individual-by-haplotype-allele count entries
        valid0 = h0 >= 0
        if np.any(valid0):
            rows_list.append(np.flatnonzero(valid0))
            cols_list.append(h0[valid0] + col_offset)
            vals_list.append(np.ones(int(np.sum(valid0)), dtype=np.float64))

        valid1 = h1 >= 0
        if np.any(valid1):
            rows_list.append(np.flatnonzero(valid1))
            cols_list.append(h1[valid1] + col_offset)
            vals_list.append(np.ones(int(np.sum(valid1)), dtype=np.float64))

        col_offset += n_kept

    if col_offset == 0:
        raise ValueError("No informative haplotype alleles retained; reduce window_size or min_hap_count.")

    rows = np.concatenate(rows_list)
    cols = np.concatenate(cols_list)
    vals = np.concatenate(vals_list)

    Phi = sparse.csr_matrix((vals, (rows, cols)), shape=(n_ind, col_offset), dtype=np.float64)

    # Compute centered & optionally standardized Gram matrix without densifying Phi:
    # Let mu_j = 2 p_j, s_j = sqrt(2 p_j (1 - p_j)).
    # Z = (Phi - 1 mu^T) diag(1/s)
    # Z Z^T = Phi D^{-2} Phi^T - 1 (mu^T D^{-2} Phi^T) - (Phi D^{-2} mu) 1^T + (mu^T D^{-2} mu) 1 1^T
    counts_per_col = np.asarray(Phi.sum(axis=0)).ravel()
    p = counts_per_col / (2.0 * n_ind)
    mu = 2.0 * p

    if standardize:
        inv_sd = 1.0 / np.sqrt(np.maximum(2.0 * p * (1.0 - p), 1e-12))
    else:
        inv_sd = np.ones_like(p)

    Phi_scaled = Phi.multiply(inv_sd[None, :]).tocsr()
    G_raw = (Phi_scaled @ Phi_scaled.T).toarray()

    mu_scaled = mu * inv_sd
    proj = Phi_scaled @ mu_scaled  # shape (N,)
    const = float(np.dot(mu_scaled, mu_scaled))

    K = (G_raw - proj[:, None] - proj[None, :] + const) / col_offset
    return K, col_offset


def build_haplotype_spectrum_sparse(
    haplotypes: np.ndarray,
    window_size: int,
    stride: int | None = None,
    standardize: bool = True,
    min_hap_count: int = 2,
) -> Tuple[sparse.csr_matrix, np.ndarray]:
    """Build scaled sparse haplotype-allele matrix Phi_s and scaled column means m.

    The centered, standardized feature matrix is implicitly Z = Phi_s - 1 m^T,
    avoiding both dense N x P materialization and O(N^2) Gram matrices.
    """
    n_ind, _, n_snps = haplotypes.shape
    if stride is None:
        stride = window_size

    starts = list(range(0, n_snps - window_size + 1, stride))
    if not starts:
        raise ValueError(f"window_size={window_size} exceeds n_snps={n_snps}.")

    H_flat = haplotypes.reshape(2 * n_ind, n_snps)

    rows_list = []
    cols_list = []
    vals_list = []
    col_offset = 0

    for st in starts:
        codes = _encode_window_haplotypes(H_flat[:, st : st + window_size])
        uniq, inv, counts = np.unique(codes, return_inverse=True, return_counts=True)

        keep_mask = (counts >= min_hap_count) & (counts < 2 * n_ind)
        if not np.any(keep_mask):
            continue

        remap = np.full(uniq.size, -1, dtype=np.int32)
        n_kept = int(np.sum(keep_mask))
        remap[keep_mask] = np.arange(n_kept, dtype=np.int32)

        mapped = remap[inv].reshape(n_ind, 2)
        h0 = mapped[:, 0]
        h1 = mapped[:, 1]

        valid0 = h0 >= 0
        if np.any(valid0):
            rows_list.append(np.flatnonzero(valid0).astype(np.int32))
            cols_list.append((h0[valid0] + col_offset).astype(np.int32))
            vals_list.append(np.ones(int(np.sum(valid0)), dtype=np.float32))

        valid1 = h1 >= 0
        if np.any(valid1):
            rows_list.append(np.flatnonzero(valid1).astype(np.int32))
            cols_list.append((h1[valid1] + col_offset).astype(np.int32))
            vals_list.append(np.ones(int(np.sum(valid1)), dtype=np.float32))

        col_offset += n_kept

    if col_offset == 0:
        raise ValueError("No informative haplotype alleles retained.")

    rows = np.concatenate(rows_list)
    cols = np.concatenate(cols_list)
    vals = np.concatenate(vals_list)

    Phi = sparse.csr_matrix((vals, (rows, cols)), shape=(n_ind, col_offset), dtype=np.float32)
    counts_per_col = np.asarray(Phi.sum(axis=0), dtype=np.float64).ravel()
    p = counts_per_col / (2.0 * n_ind)
    mu = 2.0 * p

    if standardize:
        inv_sd = (1.0 / np.sqrt(np.maximum(2.0 * p * (1.0 - p), 1e-12))) / np.sqrt(col_offset)
    else:
        inv_sd = np.full_like(p, 1.0 / np.sqrt(col_offset))

    Phi_scaled = Phi.multiply(inv_sd.astype(np.float32)[None, :]).tocsr()
    m_scaled = (mu * inv_sd).astype(np.float64)
    return Phi_scaled, m_scaled


def haplotype_spectrum_svd_matrix_free(
    haplotypes: np.ndarray,
    window_size: int,
    n_components: int = 10,
    stride: int | None = None,
    standardize: bool = True,
    min_hap_count: int = 2,
    solver: str = "randomized",
    n_iter: int = 4,
    oversample: int = 12,
    seed: int = 42,
) -> Tuple[np.ndarray, int]:
    """Biobank-scalable, matrix-free HSK-k PCs via implicit sparse centering.

    Never forms the O(N^2) Gram matrix; memory scales as O(N * W) and runtime scales
    nearly linearly in N.

    Parameters
    ----------
    solver : {'randomized', 'lanczos'}
        'randomized' uses Halko-Martinsson-Tropp subspace iteration with BLAS-3 sparse
        matrix-matrix products; 'lanczos' uses scipy.sparse.linalg.svds.
    """
    from scipy.sparse.linalg import LinearOperator, svds

    Phi_s, m = build_haplotype_spectrum_sparse(
        haplotypes,
        window_size=window_size,
        stride=stride,
        standardize=standardize,
        min_hap_count=min_hap_count,
    )
    n_ind, n_feat = Phi_s.shape

    def matmat(V: np.ndarray) -> np.ndarray:
        # Z @ V = Phi_s @ V - 1 (m^T V), double-centered along rows (columns of Z already zero-mean)
        out = Phi_s @ V
        out = out - (m @ V)[None, :]
        return out

    def rmatmat(U: np.ndarray) -> np.ndarray:
        # Z^T @ U = Phi_s^T @ U - m (1^T U)
        out = Phi_s.T @ U
        out = out - np.outer(m, U.sum(axis=0))
        return out

    if solver == "randomized":
        rng = np.random.default_rng(seed)
        k_sub = min(n_components + oversample, n_ind - 1, n_feat - 1)
        Omega = rng.standard_normal((n_feat, k_sub))
        Y = matmat(Omega)
        Q, _ = np.linalg.qr(Y, mode="reduced")
        for _ in range(n_iter):
            W_tmp = rmatmat(Q)
            Q_w, _ = np.linalg.qr(W_tmp, mode="reduced")
            Y = matmat(Q_w)
            Q, _ = np.linalg.qr(Y, mode="reduced")

        # Project B = Q^T Z (shape k_sub x n_feat), then small SVD of B
        B = rmatmat(Q).T  # (k_sub, n_feat)
        # Note: B @ B^T is only (k_sub x k_sub)!
        G_small = B @ B.T
        G_small = 0.5 * (G_small + G_small.T)
        eigvals, eigvecs = eigh(G_small)
        order = np.argsort(eigvals)[::-1][:n_components]
        svals = np.sqrt(np.maximum(eigvals[order], 0.0))
        U_top = Q @ eigvecs[:, order]
        pcs = U_top * svals[None, :]
        # Center PCs cleanly for numerical hygiene
        pcs = pcs - pcs.mean(axis=0, keepdims=True)
        return pcs, n_feat

    if solver == "lanczos":
        op = LinearOperator(
            shape=(n_ind, n_feat),
            matvec=lambda v: (Phi_s @ v) - float(np.dot(m, v)),
            rmatvec=lambda u: (Phi_s.T @ u) - float(np.sum(u)) * m,
            matmat=matmat,
            rmatmat=rmatmat,
            dtype=np.float64,
        )
        U, s, _ = svds(op, k=n_components, tol=1e-4)
        order = np.argsort(s)[::-1]
        pcs = U[:, order] * s[order][None, :]
        pcs = pcs - pcs.mean(axis=0, keepdims=True)
        return pcs, n_feat

    raise ValueError(f"Unknown solver: {solver}")


def build_genetic_map_windows(
    cm_positions: np.ndarray,
    window_cm: float,
    step_cm: float | None = None,
    min_snps: int = 5,
    max_snps: int = 160,
) -> list[tuple[int, int]]:
    """Partition ordered SNPs into contiguous windows of fixed genetic length (cM).

    Equalizes recombination-clock span across recombination hotspots and coldspots.
    Returns list of (start_idx, end_idx) index slices.
    """
    if step_cm is None:
        step_cm = window_cm / 2.0

    cm = np.asarray(cm_positions, dtype=np.float64)
    if cm.size < min_snps:
        return []

    cm_start = float(cm[0])
    cm_end = float(cm[-1])
    windows: list[tuple[int, int]] = []
    seen: set[tuple[int, int]] = set()

    cur = cm_start
    while cur < cm_end:
        lo = int(np.searchsorted(cm, cur, side="left"))
        hi = int(np.searchsorted(cm, cur + window_cm, side="right"))
        if hi - lo >= min_snps:
            if hi - lo > max_snps:
                # Cap extremely dense coldspots symmetrically around window center
                mid = (lo + hi) // 2
                lo = mid - max_snps // 2
                hi = lo + max_snps
            key = (lo, hi)
            if key not in seen:
                seen.add(key)
                windows.append(key)
        cur += step_cm
    return windows


def build_haplotype_spectrum_sparse_from_windows(
    hap_list: list[np.ndarray],
    windows_per_chrom: list[list[tuple[int, int]]],
    standardize: bool = True,
    min_hap_count: int = 2,
) -> Tuple[sparse.csr_matrix, np.ndarray]:
    """Build matrix-free scaled sparse haplotype feature matrix across arbitrary multi-chrom windows."""
    n_ind = hap_list[0].shape[0]
    rows_list = []
    cols_list = []
    vals_list = []
    col_offset = 0

    for H_chr, win_list in zip(hap_list, windows_per_chrom):
        n_snps = H_chr.shape[2]
        H_flat = H_chr.reshape(2 * n_ind, n_snps)
        for lo, hi in win_list:
            codes = _encode_window_haplotypes(H_flat[:, lo:hi])
            uniq, inv, counts = np.unique(codes, return_inverse=True, return_counts=True)
            keep_mask = (counts >= min_hap_count) & (counts < 2 * n_ind)
            if not np.any(keep_mask):
                continue

            remap = np.full(uniq.size, -1, dtype=np.int32)
            n_kept = int(np.sum(keep_mask))
            remap[keep_mask] = np.arange(n_kept, dtype=np.int32)

            mapped = remap[inv].reshape(n_ind, 2)
            h0, h1 = mapped[:, 0], mapped[:, 1]

            v0 = h0 >= 0
            if np.any(v0):
                rows_list.append(np.flatnonzero(v0).astype(np.int32))
                cols_list.append((h0[v0] + col_offset).astype(np.int32))
                vals_list.append(np.ones(int(np.sum(v0)), dtype=np.float32))

            v1 = h1 >= 0
            if np.any(v1):
                rows_list.append(np.flatnonzero(v1).astype(np.int32))
                cols_list.append((h1[v1] + col_offset).astype(np.int32))
                vals_list.append(np.ones(int(np.sum(v1)), dtype=np.float32))

            col_offset += n_kept

    if col_offset == 0:
        raise ValueError("No informative haplotype alleles retained across windows.")

    Phi = sparse.csr_matrix(
        (np.concatenate(vals_list), (np.concatenate(rows_list), np.concatenate(cols_list))),
        shape=(n_ind, col_offset),
        dtype=np.float32,
    )
    counts_per_col = np.asarray(Phi.sum(axis=0), dtype=np.float64).ravel()
    p = counts_per_col / (2.0 * n_ind)
    mu = 2.0 * p

    if standardize:
        inv_sd = (1.0 / np.sqrt(np.maximum(2.0 * p * (1.0 - p), 1e-12))) / np.sqrt(col_offset)
    else:
        inv_sd = np.full_like(p, 1.0 / np.sqrt(col_offset))

    Phi_scaled = Phi.multiply(inv_sd.astype(np.float32)[None, :]).tocsr()
    m_scaled = (mu * inv_sd).astype(np.float64)
    return Phi_scaled, m_scaled


def haplotype_spectrum_svd_multichrom(
    hap_list: list[np.ndarray],
    n_components: int = 10,
    window_size: int | None = None,
    stride: int | None = None,
    cm_pos_list: list[np.ndarray] | None = None,
    window_cm: float | None = None,
    step_cm: float | None = None,
    standardize: bool = True,
    min_hap_count: int = 2,
    solver: str = "lanczos",
    n_iter: int = 4,
    oversample: int = 12,
    seed: int = 42,
) -> Tuple[np.ndarray, int]:
    """Matrix-free multi-chromosome HSK-SVD supporting BOTH fixed SNP windows and genetic-map (cM) windows."""
    from scipy.sparse.linalg import LinearOperator, svds

    windows_per_chrom: list[list[tuple[int, int]]] = []
    if window_cm is not None:
        if cm_pos_list is None:
            raise ValueError("cm_pos_list is required when window_cm is specified.")
        for cm_pos in cm_pos_list:
            windows_per_chrom.append(
                build_genetic_map_windows(cm_pos, window_cm=window_cm, step_cm=step_cm)
            )
    elif window_size is not None:
        st_step = stride if stride is not None else max(1, window_size // 2)
        for H_chr in hap_list:
            m_chr = H_chr.shape[2]
            windows_per_chrom.append(
                [(lo, lo + window_size) for lo in range(0, m_chr - window_size + 1, st_step)]
            )
    else:
        raise ValueError("Specify either window_size or window_cm.")

    Phi_s, m = build_haplotype_spectrum_sparse_from_windows(
        hap_list, windows_per_chrom, standardize=standardize, min_hap_count=min_hap_count
    )
    n_ind, n_feat = Phi_s.shape

    def matmat(V: np.ndarray) -> np.ndarray:
        return (Phi_s @ V) - (m @ V)[None, :]

    def rmatmat(U: np.ndarray) -> np.ndarray:
        return (Phi_s.T @ U) - np.outer(m, U.sum(axis=0))

    if solver == "randomized":
        rng = np.random.default_rng(seed)
        k_sub = min(n_components + oversample, n_ind - 1, n_feat - 1)
        Omega = rng.standard_normal((n_feat, k_sub))
        Y = matmat(Omega)
        Q, _ = np.linalg.qr(Y, mode="reduced")
        for _ in range(n_iter):
            Q_w, _ = np.linalg.qr(rmatmat(Q), mode="reduced")
            Q, _ = np.linalg.qr(matmat(Q_w), mode="reduced")
        B = rmatmat(Q).T
        G_small = 0.5 * (B @ B.T + (B @ B.T).T)
        eigvals, eigvecs = eigh(G_small)
        order = np.argsort(eigvals)[::-1][:n_components]
        svals = np.sqrt(np.maximum(eigvals[order], 0.0))
        pcs = (Q @ eigvecs[:, order]) * svals[None, :]
        pcs = pcs - pcs.mean(axis=0, keepdims=True)
        return pcs, n_feat

    if solver == "lanczos":
        op = LinearOperator(
            shape=(n_ind, n_feat),
            matvec=lambda v: (Phi_s @ v) - float(np.dot(m, v)),
            rmatvec=lambda u: (Phi_s.T @ u) - float(np.sum(u)) * m,
            matmat=matmat,
            rmatmat=rmatmat,
            dtype=np.float64,
        )
        U, s, _ = svds(op, k=n_components, tol=1e-4)
        order = np.argsort(s)[::-1]
        pcs = U[:, order] * s[order][None, :]
        pcs = pcs - pcs.mean(axis=0, keepdims=True)
        return pcs, n_feat

    raise ValueError(f"Unknown solver: {solver}")


def haplotype_spectrum_grm_multichrom(
    hap_list: list[np.ndarray],
    window_size: int,
    stride: int | None = None,
    standardize: bool = True,
    min_hap_count: int = 2,
) -> Tuple[np.ndarray, int]:
    """Compute strictly PSD HSK-k across multiple chromosomes without straddling boundaries."""
    K_acc = None
    total_feat = 0
    for H_chr in hap_list:
        if H_chr.shape[2] < window_size:
            continue
        K_c, n_f = haplotype_spectrum_grm(
            H_chr,
            window_size=window_size,
            stride=stride,
            standardize=standardize,
            min_hap_count=min_hap_count,
        )
        # Weight each chromosome's Gram matrix by its number of retained haplotype features
        K_acc = K_c * n_f if K_acc is None else K_acc + K_c * n_f
        total_feat += n_f
    if K_acc is None or total_feat == 0:
        raise ValueError("No valid haplotype windows across provided chromosomes.")
    return K_acc / total_feat, total_feat


def multiscale_haplotype_grm_multichrom(
    hap_list: list[np.ndarray],
    window_sizes: tuple[int, ...] = (1, 10, 30),
    weights: tuple[float, ...] | None = None,
    standardize: bool = True,
    min_hap_count: int = 2,
) -> np.ndarray:
    """Multi-scale PSD HSK across multiple chromosomes."""
    if weights is None:
        weights = tuple(1.0 / len(window_sizes) for _ in window_sizes)
    K_multi = None
    for k, w in zip(window_sizes, weights):
        stride = max(1, k // 2) if k > 1 else 1
        K_k, _ = haplotype_spectrum_grm_multichrom(
            hap_list,
            window_size=k,
            stride=stride,
            standardize=standardize,
            min_hap_count=min_hap_count if k > 1 else 1,
        )
        K_c = center_kernel(K_k)
        norm = float(np.linalg.norm(K_c, ord="fro")) + 1e-12
        K_norm = K_c / norm
        K_multi = w * K_norm if K_multi is None else K_multi + w * K_norm
    return K_multi


def windowed_mismatch_kernel(
    haplotypes: np.ndarray,
    window_size: int,
    alpha: float = 2.0,
    stride: int | None = None,
) -> np.ndarray:
    """Strictly PSD Haussler R-convolution mismatch set kernel across local windows (WMK-k).

    K(i, j) = (1 / (4W)) * sum_w sum_{a,b in {0,1}} exp(-(alpha / k) * d_H(h_{i,w}^a, h_{j,w}^b))
    """
    n_ind, _, n_snps = haplotypes.shape
    if stride is None:
        stride = window_size

    starts = list(range(0, n_snps - window_size + 1, stride))
    H_flat = haplotypes.reshape(2 * n_ind, n_snps).astype(np.float32)

    K = np.zeros((n_ind, n_ind), dtype=np.float64)
    scale = -float(alpha) / float(window_size)

    for st in starts:
        X = H_flat[:, st : st + window_size]  # (2N, k)
        # Pairwise Hamming distance via BLAS GEMM: d_H(u,v) = |u| + |v| - 2 u.v
        row_sum = X.sum(axis=1)
        D = row_sum[:, None] + row_sum[None, :] - 2.0 * (X @ X.T)
        np.maximum(D, 0.0, out=D)
        S = np.exp(scale * D)
        S4 = S.reshape(n_ind, 2, n_ind, 2)
        K += S4.sum(axis=(1, 3))

    K /= 4.0 * len(starts)
    return K


def windowed_generalised_hamming_similarity(
    haplotypes: np.ndarray,
    window_size: int,
    gamma: float = 2.0,
    stride: int | None = None,
) -> np.ndarray:
    """Windowed Generalised Hamming similarity (WGH-k), adapting Landwehr & Mielikainen (2008).

    For each window w, finds the minimum-distance pairing of the two individuals'
    unordered haplotype pairs {h_i^0, h_i^1} and {h_j^0, h_j^1}.
    """
    n_ind, _, n_snps = haplotypes.shape
    if stride is None:
        stride = window_size

    starts = list(range(0, n_snps - window_size + 1, stride))
    H_flat = haplotypes.reshape(2 * n_ind, n_snps).astype(np.float32)

    S_total = np.zeros((n_ind, n_ind), dtype=np.float64)
    scale = -float(gamma) / (2.0 * float(window_size))

    for st in starts:
        X = H_flat[:, st : st + window_size]
        row_sum = X.sum(axis=1)
        D = row_sum[:, None] + row_sum[None, :] - 2.0 * (X @ X.T)
        np.maximum(D, 0.0, out=D)
        D4 = D.reshape(n_ind, 2, n_ind, 2)
        d_same = D4[:, 0, :, 0] + D4[:, 1, :, 1]
        d_cross = D4[:, 0, :, 1] + D4[:, 1, :, 0]
        d_min = np.minimum(d_same, d_cross)
        S_total += np.exp(scale * d_min)

    S_total /= len(starts)
    return S_total


def multiscale_haplotype_grm(
    haplotypes: np.ndarray,
    window_sizes: tuple[int, ...] = (1, 10, 30),
    weights: tuple[float, ...] | None = None,
    standardize: bool = True,
    min_hap_count: int = 2,
) -> np.ndarray:
    """Strictly PSD Multi-Scale Haplotype GRM (MS-HSK) combining ancient and recent timescales.

    Each scale's centered HSK-k Gram matrix is Frobenius-normalized (equal spectral energy)
    before taking a positive linear combination, allowing a single kernel to capture both
    deep continental splits (k=1) and fine-scale recent IBD structure (k=10, 30).
    """
    if weights is None:
        weights = tuple(1.0 / len(window_sizes) for _ in window_sizes)
    if len(weights) != len(window_sizes):
        raise ValueError("weights and window_sizes must have equal length.")

    K_multi = None
    for k, w in zip(window_sizes, weights):
        stride = max(1, k // 2) if k > 1 else 1
        K_k, _ = haplotype_spectrum_grm(
            haplotypes,
            window_size=k,
            stride=stride,
            standardize=standardize,
            min_hap_count=min_hap_count if k > 1 else 1,
        )
        K_c = center_kernel(K_k)
        # Normalize by Frobenius norm of off-diagonal + diagonal (or total Frobenius norm)
        norm = float(np.linalg.norm(K_c, ord="fro")) + 1e-12
        K_norm = K_c / norm
        K_multi = w * K_norm if K_multi is None else K_multi + w * K_norm

    return K_multi


def gram_rv_coefficient(K1: np.ndarray, K2: np.ndarray, exclude_diag: bool = True) -> float:
    """Compute RV coefficient (cosine similarity) between two centered Gram matrices.

    Setting `exclude_diag=True` measures pure pairwise relatedness alignment between distinct
    individuals (preventing self-similarity / inbreeding diagonal terms from dominating).
    """
    A = center_kernel(0.5 * (K1 + K1.T))
    B = center_kernel(0.5 * (K2 + K2.T))
    if exclude_diag:
        A = A.copy()
        B = B.copy()
        np.fill_diagonal(A, 0.0)
        np.fill_diagonal(B, 0.0)
    num = float(np.sum(A * B))
    den = float(np.linalg.norm(A, ord="fro") * np.linalg.norm(B, ord="fro")) + 1e-12
    return num / den

