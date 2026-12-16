"""Exact Durbin (2014) Positional Burrows-Wheeler Transform (PBWT) IBD sharing matrix.

Numba-accelerated implementation of PBWT Algorithm 3 (reporting all haplotype matches
exceeding a minimum physical/SNP/genetic length) to construct a pairwise diploid
haplotype-sharing (IBD) kernel matrix for population structure PCA.
"""

from __future__ import annotations

import numpy as np
from numba import njit


@njit(cache=True)
def _pbwt_ibd_chrom_numba(
    H_flat: np.ndarray,
    pos_cm: np.ndarray,
    min_cm: float,
    min_snps: int,
    K_out: np.ndarray,
) -> int:
    """Run Durbin (2014) PBWT Algorithm 3 on (2N, M) binary haplotypes and accumulate IBD lengths.

    Parameters
    ----------
    H_flat : uint8 array, shape (2N, M)
        Phased haplotypes; individual i owns haplotypes 2*i and 2*i+1.
    pos_cm : float64 array, shape (M,)
        Monotonic genetic positions in cM (or scaled proxy positions).
    min_cm : float
        Minimum segment length in cM to count as an IBD/shared haplotype match.
    min_snps : int
        Minimum number of SNPs in a matching segment.
    K_out : float64 array, shape (N, N)
        In-place accumulator for diploid pairwise shared segment lengths.

    Returns
    -------
    n_matches : int
        Total number of haplotype match blocks detected.
    """
    n_haps, n_snps = H_flat.shape
    ppa = np.arange(n_haps, dtype=np.int32)
    div = np.zeros(n_haps, dtype=np.int32)

    a = np.empty(n_haps, dtype=np.int32)
    b = np.empty(n_haps, dtype=np.int32)
    d_arr = np.empty(n_haps, dtype=np.int32)
    e_arr = np.empty(n_haps, dtype=np.int32)

    n_matches = 0
    end_cm_last = pos_cm[n_snps - 1]

    for k in range(n_snps):
        # 1. Report matches terminating at site k (matches starting at <= k_limit)
        # Find earliest start index s_max such that pos_cm[k] - pos_cm[s_max] >= min_cm
        cur_cm = pos_cm[k]
        # Walk blocks separated by divergence where match length < threshold
        block_start = 0
        has_zero = False
        has_one = False

        for i in range(n_haps):
            # A divergence > k_cut splits the current long-match block
            d_i = div[i]
            is_long = (k - d_i >= min_snps) and (cur_cm - pos_cm[d_i] >= min_cm)
            if not is_long:
                if i - block_start > 1 and has_zero and has_one:
                    # Emit cross-allele pairs (terminating matches at site k)
                    for idx1 in range(block_start, i):
                        h1 = ppa[idx1]
                        al1 = H_flat[h1, k]
                        max_d = 0
                        for idx2 in range(idx1 + 1, i):
                            if div[idx2] > max_d:
                                max_d = div[idx2]
                            h2 = ppa[idx2]
                            if H_flat[h2, k] != al1:
                                seg_snps = k - max_d
                                seg_cm = cur_cm - pos_cm[max_d]
                                if seg_snps >= min_snps and seg_cm >= min_cm:
                                    ind1 = h1 >> 1
                                    ind2 = h2 >> 1
                                    K_out[ind1, ind2] += seg_cm
                                    if ind1 != ind2:
                                        K_out[ind2, ind1] += seg_cm
                                    n_matches += 1
                block_start = i
                has_zero = False
                has_one = False

            if H_flat[ppa[i], k] == 0:
                has_zero = True
            else:
                has_one = True

        # Flush final block at site k
        if n_haps - block_start > 1 and has_zero and has_one:
            for idx1 in range(block_start, n_haps):
                h1 = ppa[idx1]
                al1 = H_flat[h1, k]
                max_d = 0
                for idx2 in range(idx1 + 1, n_haps):
                    if div[idx2] > max_d:
                        max_d = div[idx2]
                    h2 = ppa[idx2]
                    if H_flat[h2, k] != al1:
                        seg_snps = k - max_d
                        seg_cm = cur_cm - pos_cm[max_d]
                        if seg_snps >= min_snps and seg_cm >= min_cm:
                            ind1 = h1 >> 1
                            ind2 = h2 >> 1
                            K_out[ind1, ind2] += seg_cm
                            if ind1 != ind2:
                                K_out[ind2, ind1] += seg_cm
                            n_matches += 1

        # 2. Standard PBWT radix update for site k
        u = 0
        v = 0
        p = k + 1
        q = k + 1
        for i in range(n_haps):
            if div[i] > p:
                p = div[i]
            if div[i] > q:
                q = div[i]
            hi = ppa[i]
            if H_flat[hi, k] == 0:
                a[u] = hi
                d_arr[u] = p
                u += 1
                p = 0
            else:
                b[v] = hi
                e_arr[v] = q
                v += 1
                q = 0

        for i in range(u):
            ppa[i] = a[i]
            div[i] = d_arr[i]
        for i in range(v):
            ppa[u + i] = b[i]
            div[u + i] = e_arr[i]

    # 3. Flush matches reaching the right end of the chromosome
    block_start = 0
    for i in range(n_haps):
        d_i = div[i]
        is_long = (n_snps - d_i >= min_snps) and (end_cm_last - pos_cm[d_i] >= min_cm)
        if not is_long:
            if i - block_start > 1:
                for idx1 in range(block_start, i):
                    h1 = ppa[idx1]
                    max_d = 0
                    for idx2 in range(idx1 + 1, i):
                        if div[idx2] > max_d:
                            max_d = div[idx2]
                        h2 = ppa[idx2]
                        seg_snps = n_snps - max_d
                        seg_cm = end_cm_last - pos_cm[max_d]
                        if seg_snps >= min_snps and seg_cm >= min_cm:
                            ind1 = h1 >> 1
                            ind2 = h2 >> 1
                            K_out[ind1, ind2] += seg_cm
                            if ind1 != ind2:
                                K_out[ind2, ind1] += seg_cm
                            n_matches += 1
            block_start = i

    if n_haps - block_start > 1:
        for idx1 in range(block_start, n_haps):
            h1 = ppa[idx1]
            max_d = 0
            for idx2 in range(idx1 + 1, n_haps):
                if div[idx2] > max_d:
                    max_d = div[idx2]
                h2 = ppa[idx2]
                seg_snps = n_snps - max_d
                seg_cm = end_cm_last - pos_cm[max_d]
                if seg_snps >= min_snps and seg_cm >= min_cm:
                    ind1 = h1 >> 1
                    ind2 = h2 >> 1
                    K_out[ind1, ind2] += seg_cm
                    if ind1 != ind2:
                        K_out[ind2, ind1] += seg_cm
                    n_matches += 1

    return n_matches


def pbwt_ibd_sharing_matrix(
    hap_list: list[np.ndarray],
    cm_pos_list: list[np.ndarray],
    min_cm: float = 0.5,
    min_snps: int = 30,
    log_transform: bool = True,
) -> tuple[np.ndarray, int]:
    """Compute diploid pairwise PBWT-IBD haplotype-sharing matrix across chromosomes.

    Parameters
    ----------
    hap_list : list of uint8 arrays, each shape (N, 2, M_c)
    cm_pos_list : list of float64 arrays, each shape (M_c,) in centiMorgans
    min_cm : float
        Minimum IBD segment length in cM (e.g., 0.25–1.0 cM for fine-scale structure).
    min_snps : int
        Minimum SNP count per shared segment.
    log_transform : bool
        Apply log1p stabilization (standard in IBD spectral/PCA pipelines to prevent
        close relatives/extreme pairs from dominating top PCs).
    """
    n_ind = hap_list[0].shape[0]
    K = np.zeros((n_ind, n_ind), dtype=np.float64)
    total_matches = 0
    total_cm = 0.0

    for H_chr, cm_pos in zip(hap_list, cm_pos_list):
        if H_chr.shape[2] < min_snps:
            continue
        H_flat = np.ascontiguousarray(H_chr.reshape(2 * n_ind, H_chr.shape[2]), dtype=np.uint8)
        cm_arr = np.ascontiguousarray(cm_pos, dtype=np.float64)
        total_cm += float(cm_arr[-1] - cm_arr[0])
        total_matches += int(_pbwt_ibd_chrom_numba(H_flat, cm_arr, float(min_cm), int(min_snps), K))

    # Set diagonal to row max (self-sharing) and optionally log1p-stabilize
    if total_cm > 0:
        K /= total_cm
    np.fill_diagonal(K, 0.0)
    diag_fill = np.maximum(K.max(axis=1), 1e-6)
    np.fill_diagonal(K, diag_fill)
    if log_transform:
        K = np.log1p(K * 100.0)
    return K, total_matches
