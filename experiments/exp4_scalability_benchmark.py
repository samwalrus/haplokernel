"""Experiment 4: Matrix-Free Sparse HSK-SVD Exactness, Paired Fidelity & Biobank Scalability.

1. Verifies exactness of matrix-free HSK-40 (Lanczos, rSVD 6-iter, and rSVD 3-iter) against
   dense Gram HSK-40 on real 1000 Genomes chr22 (N=2,504, 32,406 SNPs), reporting BOTH mean
   and minimum canonical subspace correlation plus 26-population accuracy.
2. Verifies mosaic fidelity directly on the synthetic mosaic cohort (N=5,000, 20k SNPs) for
   both rSVD (3-iter) and rSVD (6-iter) vs dense Gram reference.
3. Benchmarks wall-clock runtime, CSR matrix storage (MiB), AND whole-process peak RSS (MiB/GiB)
   via isolated child subprocesses across N=500 to N=50,000 diploids for BOTH rSVD(3) and rSVD(6).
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


def subspace_canonical_corrs(U1: np.ndarray, U2: np.ndarray) -> tuple[float, float]:
    """Return (mean, min) canonical correlations between two k-dimensional subspaces."""
    Q1, _ = np.linalg.qr(U1 - U1.mean(axis=0, keepdims=True), mode="reduced")
    Q2, _ = np.linalg.qr(U2 - U2.mean(axis=0, keepdims=True), mode="reduced")
    svals = np.clip(np.linalg.svd(Q1.T @ Q2, compute_uv=False), 0.0, 1.0)
    return float(np.mean(svals)), float(np.min(svals))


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
    """Isolated subprocess worker reporting exact wall-clock runtime and whole-process peak RSS (MiB)."""
    cache_path = ROOT / "data" / "1kg" / "chr21_22_cache.npz"
    ds = load_1kg_cache(cache_path)
    H_chr22 = ds.common_haps[1]
    H_syn = make_mosaic_cohort(H_chr22, n_target=N, n_snps=n_snps, block_snps=800, seed=42 + N)
    input_mib = H_syn.nbytes / (1024 ** 2)

    t0 = time.time()
    n_f = 0
    csr_mib = np.nan
    if mode in ("rsvd3", "rsvd6"):
        iters = 3 if mode == "rsvd3" else 6
        pcs, n_f = haplotype_spectrum_svd_matrix_free(
            H_syn, window_size=40, stride=40, n_components=10, solver="randomized", n_iter=iters, seed=42
        )
        dt = time.time() - t0
        Phi_tmp, _ = build_haplotype_spectrum_sparse(H_syn, window_size=40, stride=40)
        csr_mib = (Phi_tmp.data.nbytes + Phi_tmp.indices.nbytes + Phi_tmp.indptr.nbytes) / (1024 ** 2)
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

    rss_raw = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    peak_rss_mib = rss_raw / (1024 ** 2) if sys.platform == "darwin" else rss_raw / 1024.0
    print(json.dumps({
        "mode": mode,
        "N": N,
        "n_features": int(n_f),
        "runtime_s": dt,
        "input_mib": input_mib,
        "csr_mib": None if np.isnan(csr_mib) else csr_mib,
        "peak_rss_mib": peak_rss_mib,
    }))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--worker", choices=["rsvd3", "rsvd6", "lanczos", "dense"], default=None)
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

    def knn_acc(emb):
        skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
        preds = np.empty_like(ds.pops)
        for tr, te in skf.split(emb, ds.pops):
            preds[te] = KNeighborsClassifier(n_neighbors=7).fit(emb[tr], ds.pops[tr]).predict(emb[te])
        return float(np.mean(preds == ds.pops))

    t0 = time.time()
    K_dense, _ = haplotype_spectrum_grm(H_chr22, window_size=40, stride=40, standardize=True)
    pcs_dense, _ = kernel_pca_from_gram(K_dense, n_components=n_comp)
    t_dense = time.time() - t0

    t0 = time.time()
    pcs_lanc, _ = haplotype_spectrum_svd_matrix_free(H_chr22, window_size=40, stride=40, n_components=n_comp, solver="lanczos")
    t_lanc = time.time() - t0

    t0 = time.time()
    pcs_r6, _ = haplotype_spectrum_svd_matrix_free(H_chr22, window_size=40, stride=40, n_components=n_comp, solver="randomized", n_iter=6, seed=42)
    t_r6 = time.time() - t0

    t0 = time.time()
    pcs_r3, _ = haplotype_spectrum_svd_matrix_free(H_chr22, window_size=40, stride=40, n_components=n_comp, solver="randomized", n_iter=3, seed=42)
    t_r3 = time.time() - t0

    fid_rows = []
    for label, emb, dt in [
        ("Dense reference", pcs_dense, t_dense),
        ("Lanczos", pcs_lanc, t_lanc),
        ("rSVD (6 iters)", pcs_r6, t_r6),
        ("rSVD (3 iters)", pcs_r3, t_r3),
    ]:
        mean_c, min_c = subspace_canonical_corrs(pcs_dense, emb)
        acc = knn_acc(emb)
        fid_rows.append({"dataset": "1000G_chr22_N2504", "method": label, "runtime_s": dt, "mean_corr": mean_c, "min_corr": min_c, "pop26_acc": acc})
        print(f"  {label:16s}: {dt:5.2f}s | mean_corr={mean_c:.6f} | min_corr={min_c:.4f} | 26-pop acc={acc:.4f}", flush=True)

    # Also check mosaic fidelity directly at N=5,000 (20k SNPs) against dense reference!
    print("\n=== 4A-bis. Mosaic Subspace Fidelity Check (N=5,000, 20k SNPs, k=40) ===", flush=True)
    H_m5k = make_mosaic_cohort(H_chr22, n_target=5000, n_snps=20000, block_snps=800, seed=42 + 5000)
    K_m5k, _ = haplotype_spectrum_grm(H_m5k, window_size=40, stride=40, standardize=True)
    pcs_m5k_dense, _ = kernel_pca_from_gram(K_m5k, n_components=n_comp)
    for iters in (6, 3):
        pcs_m5k_r, _ = haplotype_spectrum_svd_matrix_free(H_m5k, window_size=40, stride=40, n_components=n_comp, solver="randomized", n_iter=iters, seed=42)
        mc, lc = subspace_canonical_corrs(pcs_m5k_dense, pcs_m5k_r)
        fid_rows.append({"dataset": "Mosaic_N5000_20kSNPs", "method": f"rSVD ({iters} iters)", "runtime_s": np.nan, "mean_corr": mc, "min_corr": lc, "pop26_acc": np.nan})
        print(f"  Mosaic N=5,000 rSVD({iters} iters): mean_corr={mc:.6f} | min_corr={lc:.4f}", flush=True)

    df_fid = pd.DataFrame(fid_rows)
    df_fid.to_csv(out_dir / "exp4_fidelity.csv", index=False)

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
        r3 = run_child("rsvd3", N)
        r6 = run_child("rsvd6", N)
        l_res = run_child("lanczos", N) if N <= 25000 else None
        d_res = run_child("dense", N) if N <= 5000 else None

        dense_gram_mib = (N * N * 8) / (1024 ** 2)
        row = {
            "N": N,
            "n_haplotype_features": r3["n_features"],
            "time_rand_svd_s": r3["runtime_s"],
            "time_rsvd6_s": r6["runtime_s"],
            "time_lanczos_s": l_res["runtime_s"] if l_res else np.nan,
            "time_dense_gram_s": d_res["runtime_s"] if d_res else np.nan,
            "input_hap_mib": r3["input_mib"],
            "csr_mem_mb": r3["csr_mib"],
            "peak_rss_rand_mb": r3["peak_rss_mib"],
            "peak_rss_rsvd6_mb": r6["peak_rss_mib"],
            "peak_rss_lanczos_mb": l_res["peak_rss_mib"] if l_res else np.nan,
            "peak_rss_dense_mb": d_res["peak_rss_mib"] if d_res else np.nan,
            "dense_gram_mem_mb": dense_gram_mib,
        }
        rows.append(row)
        print(
            f"  N={N:6d} | rSVD3={row['time_rand_svd_s']:5.2f}s | rSVD6={row['time_rsvd6_s']:5.2f}s (RSS={row['peak_rss_rsvd6_mb']:5.0f} MiB) "
            f"| Lanczos={row['time_lanczos_s']:5.2f}s | Dense={row['time_dense_gram_s']:5.2f}s "
            f"| CSR={row['csr_mem_mb']:5.1f} MiB vs Dense={dense_gram_mib:7.1f} MiB",
            flush=True,
        )

    df_sc = pd.DataFrame(rows)
    df_sc.to_csv(out_dir / "exp4_scalability.csv", index=False)
    slope3 = float(np.polyfit(np.log10(df_sc["N"]), np.log10(df_sc["time_rand_svd_s"]), 1)[0])
    slope6 = float(np.polyfit(np.log10(df_sc["N"]), np.log10(df_sc["time_rsvd6_s"]), 1)[0])
    print(f"\nNear-linear empirical scaling exponent: rSVD(3) O(N^{slope3:.2f}) | rSVD(6) O(N^{slope6:.2f})", flush=True)

    make_scalability_figure(df_sc, df_fid, slope3, slope6, out_dir / "exp4_scalability.png")
    print(f"Saved Experiment 4 outputs to {out_dir}", flush=True)


def make_scalability_figure(
    df_sc: pd.DataFrame, df_fid: pd.DataFrame, slope3: float, slope6: float, out_path: Path
) -> None:
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14.0, 5.5), dpi=150)

    chr22 = df_fid[df_fid["dataset"] == "1000G_chr22_N2504"].set_index("method")
    c_l = chr22.loc["Lanczos", "mean_corr"]
    c_r6, m_r6 = chr22.loc["rSVD (6 iters)", "mean_corr"], chr22.loc["rSVD (6 iters)", "min_corr"]
    c_r3, m_r3 = chr22.loc["rSVD (3 iters)", "mean_corr"], chr22.loc["rSVD (3 iters)", "min_corr"]

    N = df_sc["N"].to_numpy()
    ax1.plot(N, df_sc["time_rand_svd_s"], "o-", color="#0ea5e9", lw=2.1,
             label=f"rSVD (3 iters, O(N^{slope3:.2f}); chr22 mean={c_r3:.3f}, min={m_r3:.2f})")
    ax1.plot(N, df_sc["time_rsvd6_s"], "D-", color="#1d4ed8", lw=2.2,
             label=f"rSVD (6 iters, O(N^{slope6:.2f}); chr22 mean={c_r6:.4f}, min={m_r6:.2f})")
    m_l = df_sc["time_lanczos_s"].notna()
    ax1.plot(N[m_l], df_sc.loc[m_l, "time_lanczos_s"], "s--", color="#16a34a", lw=2.0,
             label=f"Lanczos (exact; chr22 corr={c_l:.6f})")
    m_d = df_sc["time_dense_gram_s"].notna()
    ax1.plot(N[m_d], df_sc.loc[m_d, "time_dense_gram_s"], "^-", color="#dc2626", lw=2.2, label="Dense Gram + eigh (O(N³))")
    t_5k = df_sc.loc[df_sc["N"] == 5000, "time_dense_gram_s"].values[0]
    N_ext = np.array([5000, 10000, 25000, 50000], dtype=float)
    ax1.plot(N_ext, t_5k * (N_ext / 5000.0) ** 3, ":", color="#dc2626", lw=1.5, label="Dense O(N³) Extrapolation")
    ax1.set_xscale("log")
    ax1.set_yscale("log")
    ax1.set_xlabel("Sample Size N (Synthetic Mosaic Diploids, 20k SNPs)", fontsize=9.5)
    ax1.set_ylabel("Wall-Clock Runtime (seconds)", fontsize=9.5)
    ax1.set_title("A. Near-Linear Runtime Scaling Paired with 1000G chr22 Fidelity\n(Both 3-iter and 6-iter rSVD Benchmarked Directly)", fontsize=9.8, fontweight="bold")
    ax1.legend(fontsize=7.3, loc="upper left")
    ax1.grid(True, which="both", alpha=0.25)

    ax2.plot(N, df_sc["csr_mem_mb"], "o-", color="#1d4ed8", lw=2.3, label="Sparse Matrix Φ Storage (CSR only)")
    ax2.plot(N, df_sc["peak_rss_rsvd6_mb"], "s--", color="#0f766e", lw=2.1, label="Whole-Process Peak RSS (rSVD-6, incl. 1.86 GiB input)")
    ax2.plot(N, df_sc["dense_gram_mem_mb"], "^-", color="#dc2626", lw=2.2, label="Dense N×N Gram Matrix Storage (O(N²))")
    ax2.axhline(1024.0, color="gray", ls="--", lw=1.0, alpha=0.7)
    ax2.text(550, 1300, "1 GiB", fontsize=8, color="gray")
    ax2.axhline(16384.0, color="gray", ls="--", lw=1.0, alpha=0.7)
    ax2.text(550, 19800, "16 GiB", fontsize=8, color="gray")
    ax2.set_xscale("log")
    ax2.set_yscale("log")
    ax2.set_xlabel("Sample Size N (Synthetic Mosaic Diploids, 20k SNPs)", fontsize=9.5)
    ax2.set_ylabel("Memory (MiB)", fontsize=9.5)
    rss_50k = df_sc.loc[df_sc["N"] == 50000, "peak_rss_rsvd6_mb"].values[0] / 1024.0
    csr_50k = df_sc.loc[df_sc["N"] == 50000, "csr_mem_mb"].values[0]
    ax2.set_title(f"B. CSR Storage vs. Whole-Process Peak RSS (MiB / GiB)\n(N=50k: CSR {csr_50k:.0f} MiB, Peak RSS {rss_50k:.2f} GiB vs 18.63 GiB Gram)", fontsize=9.8, fontweight="bold")
    ax2.legend(fontsize=7.6, loc="upper left")
    ax2.grid(True, which="both", alpha=0.25)

    fig.suptitle(
        "Experiment 4: Matrix-Free Sparse HSK-SVD Paired Fidelity, Runtime & Whole-Process Memory",
        fontsize=11.8,
        fontweight="bold",
        y=1.00,
    )
    plt.tight_layout()
    plt.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    main()
