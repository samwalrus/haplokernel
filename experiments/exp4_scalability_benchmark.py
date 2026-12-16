"""Experiment 4: Matrix-Free Sparse HSK-SVD Exactness & Biobank Scalability Benchmark.

1. Verifies mathematical exactness of matrix-free HSK-40 (Lanczos & Randomized SVD)
   against dense Gram HSK-40 on real 1000 Genomes chr22 (N=2,504).
2. Benchmarks wall-clock runtime, CSR matrix storage, AND whole-process peak RSS
   (measured via isolated child processes using resource.getrusage) from N=500 to N=50,000
   diploids using mosaic haplotypes generated from real 1000G chr22 donors.
"""

from __future__ import annotations

import argparse
import json
import os
import resource
import subprocess
import sys
import time
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", "/tmp/mplconfig")

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold
from sklearn.neighbors import KNeighborsClassifier

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from haplokernel.kernels import (
    build_haplotype_spectrum_sparse,
    haplotype_spectrum_grm,
    haplotype_spectrum_svd_matrix_free,
    kernel_pca_from_gram,
)
from haplokernel.realdata import load_1kg_cache


def subspace_canonical_corr(U1: np.ndarray, U2: np.ndarray) -> float:
    Q1, _ = np.linalg.qr(U1 - U1.mean(axis=0, keepdims=True), mode="reduced")
    Q2, _ = np.linalg.qr(U2 - U2.mean(axis=0, keepdims=True), mode="reduced")
    svals = np.linalg.svd(Q1.T @ Q2, compute_uv=False)
    return float(np.mean(np.clip(svals, 0.0, 1.0)))


def make_mosaic_cohort(
    donor_haps: np.ndarray, n_target: int, n_snps: int = 20000, block_snps: int = 800, seed: int = 42
) -> np.ndarray:
    rng = np.random.default_rng(seed)
    n_donor = donor_haps.shape[0]
    H_src = donor_haps[:, :, :n_snps].reshape(2 * n_donor, n_snps)
    n_src = H_src.shape[0]
    out = np.empty((2 * n_target, n_snps), dtype=np.uint8)
    for st in range(0, n_snps, block_snps):
        en = min(st + block_snps, n_snps)
        picks = rng.integers(0, n_src, size=2 * n_target)
        out[:, st:en] = H_src[picks, st:en]
    return out.reshape(n_target, 2, n_snps)


def _worker_measure(mode: str, N: int, n_snps: int = 20000) -> None:
    """Isolated subprocess worker reporting exact wall-clock runtime and whole-process peak RSS."""
    cache_path = ROOT / "data" / "1kg" / "chr21_22_cache.npz"
    ds = load_1kg_cache(cache_path)
    H_chr22 = ds.common_haps[1]
    H_syn = make_mosaic_cohort(H_chr22, n_target=N, n_snps=n_snps, block_snps=800, seed=42 + N)
    input_mb = H_syn.nbytes / (1024 ** 2)

    t0 = time.time()
    n_f = 0
    csr_mb = np.nan
    if mode == "randomized":
        pcs, n_f = haplotype_spectrum_svd_matrix_free(
            H_syn, window_size=40, stride=40, n_components=10, solver="randomized", n_iter=3, seed=42
        )
        dt = time.time() - t0
        Phi_tmp, _ = build_haplotype_spectrum_sparse(H_syn, window_size=40, stride=40)
        csr_mb = (Phi_tmp.data.nbytes + Phi_tmp.indices.nbytes + Phi_tmp.indptr.nbytes) / (1024 ** 2)
    elif mode == "lanczos":
        pcs, n_f = haplotype_spectrum_svd_matrix_free(
            H_syn, window_size=40, stride=40, n_components=10, solver="lanczos"
        )
        dt = time.time() - t0
    elif mode == "dense":
        K_d, n_f = haplotype_spectrum_grm(H_syn, window_size=40, stride=40, standardize=True)
        pcs, _ = kernel_pca_from_gram(K_d, n_components=10)
        dt = time.time() - t0
    else:
        raise ValueError(mode)

    # On macOS ru_maxrss is in bytes; on Linux it is in KiB
    rss_raw = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    peak_rss_mb = rss_raw / (1024 ** 2) if sys.platform == "darwin" else rss_raw / 1024.0
    print(json.dumps({
        "mode": mode,
        "N": N,
        "n_features": int(n_f),
        "runtime_s": dt,
        "input_mb": input_mb,
        "csr_mb": None if np.isnan(csr_mb) else csr_mb,
        "peak_rss_mb": peak_rss_mb,
    }))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--worker", choices=["randomized", "lanczos", "dense"], default=None)
    parser.add_argument("--N", type=int, default=500)
    args = parser.parse_args()

    if args.worker is not None:
        _worker_measure(args.worker, args.N)
        return

    out_dir = ROOT / "results"
    out_dir.mkdir(parents=True, exist_ok=True)
    cache_path = ROOT / "data" / "1kg" / "chr21_22_cache.npz"
    ds = load_1kg_cache(cache_path)

    print("=== 4A. Exactness Verification on Real 1000G chr22 (N=2,504, 32,406 SNPs) ===", flush=True)
    H_chr22 = ds.common_haps[1]
    n_comp = 10

    t0 = time.time()
    K_dense, _ = haplotype_spectrum_grm(H_chr22, window_size=40, stride=40, standardize=True)
    pcs_dense, _ = kernel_pca_from_gram(K_dense, n_components=n_comp)
    t_dense = time.time() - t0

    t0 = time.time()
    pcs_rand, _ = haplotype_spectrum_svd_matrix_free(
        H_chr22, window_size=40, stride=40, n_components=n_comp, solver="randomized", n_iter=6, seed=42
    )
    t_rand = time.time() - t0

    t0 = time.time()
    pcs_lanc, _ = haplotype_spectrum_svd_matrix_free(
        H_chr22, window_size=40, stride=40, n_components=n_comp, solver="lanczos"
    )
    t_lanc = time.time() - t0

    cc_rand = subspace_canonical_corr(pcs_dense, pcs_rand)
    cc_lanc = subspace_canonical_corr(pcs_dense, pcs_lanc)

    def knn_acc(emb):
        skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
        preds = np.empty_like(ds.pops)
        for tr, te in skf.split(emb, ds.pops):
            preds[te] = KNeighborsClassifier(n_neighbors=7).fit(emb[tr], ds.pops[tr]).predict(emb[te])
        return float(np.mean(preds == ds.pops))

    print(f"  Dense Gram HSK-40  : {t_dense:6.2f}s | 26-pop acc={knn_acc(pcs_dense):.4f} | ref=1.000000", flush=True)
    print(f"  Matrix-Free Lanczos: {t_lanc:6.2f}s | 26-pop acc={knn_acc(pcs_lanc):.4f} | subspace_corr={cc_lanc:.6f} ({t_dense/t_lanc:.1f}x faster)", flush=True)
    print(f"  Matrix-Free rSVD(6): {t_rand:6.2f}s | 26-pop acc={knn_acc(pcs_rand):.4f} | subspace_corr={cc_rand:.6f} ({t_dense/t_rand:.1f}x faster)", flush=True)

    print("\n=== 4B. Whole-Process Peak RSS & Runtime Scaling (N=500 -> 50,000, 20k SNPs, k=40) ===", flush=True)
    sample_sizes = [500, 1000, 2500, 5000, 10000, 25000, 50000]
    rows = []

    def run_child(mode: str, N: int) -> dict:
        out = subprocess.check_output(
            [sys.executable, str(Path(__file__).resolve()), "--worker", mode, "--N", str(N)],
            text=True,
        ).strip().splitlines()[-1]
        return json.loads(out)

    for N in sample_sizes:
        r_res = run_child("randomized", N)
        l_res = run_child("lanczos", N) if N <= 25000 else None
        d_res = run_child("dense", N) if N <= 5000 else None

        dense_gram_mb = (N * N * 8) / (1024 ** 2)
        row = {
            "N": N,
            "n_haplotype_features": r_res["n_features"],
            "time_rand_svd_s": r_res["runtime_s"],
            "time_lanczos_s": l_res["runtime_s"] if l_res else np.nan,
            "time_dense_gram_s": d_res["runtime_s"] if d_res else np.nan,
            "input_hap_mb": r_res["input_mb"],
            "csr_mem_mb": r_res["csr_mb"],
            "peak_rss_rand_mb": r_res["peak_rss_mb"],
            "peak_rss_lanczos_mb": l_res["peak_rss_mb"] if l_res else np.nan,
            "peak_rss_dense_mb": d_res["peak_rss_mb"] if d_res else np.nan,
            "dense_gram_mem_mb": dense_gram_mb,
        }
        rows.append(row)
        print(
            f"  N={N:6d} | rSVD={row['time_rand_svd_s']:5.2f}s (RSS={row['peak_rss_rand_mb']:6.0f} MB) "
            f"| Lanczos={row['time_lanczos_s']:5.2f}s | Dense={row['time_dense_gram_s']:5.2f}s "
            f"| CSR={row['csr_mem_mb']:5.1f} MB vs DenseGram={dense_gram_mb:7.1f} MB",
            flush=True,
        )

    df_sc = pd.DataFrame(rows)
    df_sc.to_csv(out_dir / "exp4_scalability.csv", index=False)
    slope = float(np.polyfit(np.log10(df_sc["N"]), np.log10(df_sc["time_rand_svd_s"]), 1)[0])
    print(f"\nEmpirical runtime scaling exponent (fixed 20k SNPs, 3 iters): O(N^{slope:.2f})", flush=True)

    make_scalability_figure(df_sc, slope, cc_lanc, cc_rand, out_dir / "exp4_scalability.png")
    print(f"Saved Experiment 4 outputs to {out_dir}", flush=True)


def make_scalability_figure(
    df_sc: pd.DataFrame, slope: float, cc_lanc: float, cc_rand: float, out_path: Path
) -> None:
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.5, 5.4), dpi=150)

    N = df_sc["N"].to_numpy()
    ax1.plot(N, df_sc["time_rand_svd_s"], "o-", color="#1f77b4", lw=2.3, label=f"Matrix-Free rSVD (empirical O(N^{slope:.2f}))")
    m_l = df_sc["time_lanczos_s"].notna()
    ax1.plot(N[m_l], df_sc.loc[m_l, "time_lanczos_s"], "s--", color="#2ca02c", lw=2.0, label="Matrix-Free Lanczos (exact)")
    m_d = df_sc["time_dense_gram_s"].notna()
    ax1.plot(N[m_d], df_sc.loc[m_d, "time_dense_gram_s"], "^-", color="#d62728", lw=2.2, label="Dense Gram + eigh (O(N³))")
    t_5k = df_sc.loc[df_sc["N"] == 5000, "time_dense_gram_s"].values[0]
    N_ext = np.array([5000, 10000, 25000, 50000], dtype=float)
    ax1.plot(N_ext, t_5k * (N_ext / 5000.0) ** 3, ":", color="#d62728", lw=1.6, label="Dense O(N³) Extrapolation")
    ax1.set_xscale("log")
    ax1.set_yscale("log")
    ax1.set_xlabel("Sample Size N (Synthetic Mosaic Diploids, 20k SNPs)", fontsize=9.5)
    ax1.set_ylabel("Wall-Clock Runtime (seconds)", fontsize=9.5)
    ax1.set_title(f"A. Runtime Scaling (k=40, 10 PCs)\n1000G Fidelity: Lanczos={cc_lanc:.6f} | rSVD={cc_rand:.4f}", fontsize=10, fontweight="bold")
    ax1.legend(fontsize=8, loc="upper left")
    ax1.grid(True, which="both", alpha=0.25)

    ax2.plot(N, df_sc["csr_mem_mb"], "o-", color="#1f77b4", lw=2.3, label="Sparse Matrix Φ Storage (CSR only)")
    ax2.plot(N, df_sc["peak_rss_rand_mb"], "s--", color="#0d9488", lw=2.1, label="Whole-Process Peak RSS (incl. 1.9 GB input)")
    ax2.plot(N, df_sc["dense_gram_mem_mb"], "^-", color="#d62728", lw=2.2, label="Dense N×N Gram Matrix Storage (O(N²))")
    ax2.axhline(1024.0, color="gray", ls="--", lw=1.0, alpha=0.7)
    ax2.text(550, 1300, "1 GB", fontsize=8, color="gray")
    ax2.axhline(16384.0, color="gray", ls="--", lw=1.0, alpha=0.7)
    ax2.text(550, 20000, "16 GB", fontsize=8, color="gray")
    ax2.set_xscale("log")
    ax2.set_yscale("log")
    ax2.set_xlabel("Sample Size N (Synthetic Mosaic Diploids, 20k SNPs)", fontsize=9.5)
    ax2.set_ylabel("Memory (MB)", fontsize=9.5)
    rss_50k = df_sc.loc[df_sc["N"] == 50000, "peak_rss_rand_mb"].values[0] / 1024.0
    csr_50k = df_sc.loc[df_sc["N"] == 50000, "csr_mem_mb"].values[0]
    ax2.set_title(f"B. Matrix Storage vs. Whole-Process Peak RSS\n(N=50k: CSR {csr_50k:.0f} MB, Peak RSS {rss_50k:.1f} GB vs 19.1 GB Gram)", fontsize=10, fontweight="bold")
    ax2.legend(fontsize=8, loc="upper left")
    ax2.grid(True, which="both", alpha=0.25)

    fig.suptitle(
        "Experiment 4: Matrix-Free Sparse HSK-SVD Exactness, Runtime & Whole-Process Memory",
        fontsize=12,
        fontweight="bold",
        y=1.00,
    )
    plt.tight_layout()
    plt.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    main()
