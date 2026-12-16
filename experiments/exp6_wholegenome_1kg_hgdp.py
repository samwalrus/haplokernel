"""Experiment 6: Whole-Genome (All 22 Autosomes) 1000 Genomes + HGDP Benchmark.

Direct head-to-head comparison across ALL 22 autosomes (GRCh38 SHAPEIT5-phased 30x WGS) of:
  - Common-SNP PCA (array-density common SNPs)
  - Rare-SNP PCA (30x WGS rare SNPs)
  - HSK-k (fixed SNP windows, matrix-free SVD)
  - HSK-cM (GRCh38 genetic-map cM windows, matrix-free SVD)
  - hapla-PCA (Meisner et al. 2024, fixed & adaptive cM clustering)
  - hapla-HSM (hapla haplotype-sharing kernel SVD, ChromoPainter-family baseline)
  - PBWT-IBD (Durbin 2014 exact PBWT long-segment IBD-sharing PCA)

Evaluated on:
  1. Whole-genome 1000 Genomes (EUR, EAS, AFR, GLOBAL-26; N=2,500 unrelated)
  2. Whole-genome HGDP (GLOBAL 47 pops N=780 + EURASIA continuous cline; exact spherical km error)
  3. Whole-genome spatially confounded GWAS & two-sample MR on real EUR, EAS, and HGDP-EURASIA
"""

from __future__ import annotations

import gc
import os
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", "/tmp/mplconfig")

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.linalg import eigh
from sklearn.linear_model import RidgeCV
from sklearn.metrics import f1_score
from sklearn.model_selection import KFold, StratifiedKFold
from sklearn.neighbors import KNeighborsClassifier

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from haplokernel.gwas_mr import (
    evaluate_confounded_gwas,
    evaluate_confounded_mr,
)
from haplokernel.kernels import (
    haplotype_spectrum_svd_multichrom,
    kernel_pca_from_gram,
)
from haplokernel.pbwt import pbwt_ibd_sharing_matrix

DATA_DIR = ROOT / "data" / "hgdp_1kg"
CACHE_DIR = DATA_DIR / "cache"
BCF_DIR = DATA_DIR / "bcf_common"
MAP_DIR = ROOT / "data" / "maps" / "grch38" / "no_chr_in_chrom_field"
HAPLA_BIN = str(ROOT / ".venv_hapla" / "bin" / "hapla")


def load_22_autosomes(sample_mask: np.ndarray):
    """Load unpacked common phased haplotypes, cM positions, and rare dosages for selected samples."""
    hap_list: list[np.ndarray] = []
    cm_list: list[np.ndarray] = []
    rare_list: list[np.ndarray] = []

    for c in range(1, 23):
        z = np.load(CACHE_DIR / f"chr{c}.npz")
        n_c = int(z["n_common"])
        H_packed = z["common_haps_packed"][sample_mask]
        H_chr = np.unpackbits(H_packed, axis=2)[:, :, :n_c]
        cm_chr = z["common_cm"]

        # Filter SNPs polymorphic with MAF >= 0.05 within this panel
        d_c = H_chr[:, 0, :] + H_chr[:, 1, :]
        af = d_c.mean(axis=0) / 2.0
        maf = np.minimum(af, 1.0 - af)
        keep = maf >= 0.05
        hap_list.append(H_chr[:, :, keep])
        cm_list.append(cm_chr[keep])

        R_chr = z["rare_dosages"][sample_mask]
        if R_chr.shape[1] > 0:
            af_r = R_chr.mean(axis=0) / 2.0
            maf_r = np.minimum(af_r, 1.0 - af_r)
            r_keep = (maf_r >= 0.002) & (maf_r < 0.05)
            rare_list.append(R_chr[:, r_keep])

    R_all = np.concatenate(rare_list, axis=1) if rare_list else np.zeros((int(sample_mask.sum()), 0), dtype=np.uint8)
    return hap_list, cm_list, R_all


def fast_dosage_pca_multichrom(
    hap_list: list[np.ndarray] | None = None,
    dosage_mat: np.ndarray | None = None,
    n_components: int = 10,
) -> np.ndarray:
    """Exact Gram PCA summed across chromosomes without concatenating huge float64 matrices."""
    if dosage_mat is not None:
        G = dosage_mat.astype(np.float32)
        p = G.mean(axis=0) / 2.0
        sd = np.sqrt(np.maximum(2.0 * p * (1.0 - p), 1e-8))
        valid = sd > 1e-4
        Z = (G[:, valid] - 2.0 * p[valid][None, :]) / sd[valid][None, :]
        K = (Z @ Z.T).astype(np.float64) / Z.shape[1]
        return kernel_pca_from_gram(K, n_components=n_components)[0]

    assert hap_list is not None
    n_ind = hap_list[0].shape[0]
    K = np.zeros((n_ind, n_ind), dtype=np.float64)
    total_snps = 0
    for H_chr in hap_list:
        G = (H_chr[:, 0, :] + H_chr[:, 1, :]).astype(np.float32)
        p = G.mean(axis=0) / 2.0
        sd = np.sqrt(np.maximum(2.0 * p * (1.0 - p), 1e-8))
        valid = sd > 1e-4
        Z = (G[:, valid] - 2.0 * p[valid][None, :]) / sd[valid][None, :]
        K += (Z @ Z.T).astype(np.float64)
        total_snps += int(valid.sum())
    K /= max(total_snps, 1)
    return kernel_pca_from_gram(K, n_components=n_components)[0]


def run_hapla_on_panel(
    panel_name: str,
    sample_ids: list[str],
    n_components: int = 10,
    threads: int = 6,
) -> dict[str, tuple[np.ndarray, float]]:
    """Run official `hapla 1.1.0` (fixed-window PCA, adaptive-cM PCA, and HSM sharing SVD)
    on the exact same 22-autosome common-SNP BCFs for `sample_ids`.
    """
    results: dict[str, tuple[np.ndarray, float]] = {}
    work_dir = Path(tempfile.mkdtemp(prefix=f"hapla_{panel_name}_"))

    try:
        samp_file = work_dir / "samples.txt"
        samp_file.write_text("\n".join(sample_ids) + "\n")

        # Subset compact common-SNP BCFs to this panel's samples & dedup positions
        sub_bcfs = []
        for c in range(1, 23):
            out_bcf = work_dir / f"chr{c}.bcf"
            p1 = subprocess.Popen(
                [
                    "bcftools", "view",
                    "--threads", "2",
                    "-S", str(samp_file),
                    "-q", "0.05:minor",
                    "-Ou",
                    str(BCF_DIR / f"chr{c}.bcf"),
                ],
                stdout=subprocess.PIPE,
                stderr=subprocess.DEVNULL,
            )
            p2 = subprocess.Popen(
                ["bcftools", "norm", "-d", "any", "-Ob", "-o", str(out_bcf)],
                stdin=p1.stdout,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
            )
            assert p1.stdout is not None
            p1.stdout.close()
            p2.wait()
            p1.wait()
            if p2.returncode != 0:
                raise RuntimeError(f"bcftools subset/norm failed for chr{c}")
            sub_bcfs.append(str(out_bcf))

        # Build combined GRCh38 genetic map file for hapla --map (chrom, bp, cM)
        hapla_map = work_dir / "grch38_hapla.map"
        chrom_ex = subprocess.check_output(
            ["bcftools", "query", "-f", "%CHROM\n", sub_bcfs[-1]], text=True
        ).splitlines()[0].strip()
        chr_prefix = "chr" if chrom_ex.startswith("chr") else ""
        with open(hapla_map, "w") as mf:
            for c in range(1, 23):
                mp = MAP_DIR / f"plink.chr{c}.GRCh38.map"
                df_m = pd.read_csv(mp, sep=r"\s+", header=None, names=["chrom", "id", "cm", "bp"])
                df_m = df_m.sort_values("bp").drop_duplicates(subset="bp", keep="first")
                bps = df_m["bp"].to_numpy(dtype=np.int64)
                cms = np.maximum.accumulate(df_m["cm"].to_numpy(dtype=np.float64))
                # Pad telomeric bounds so all GRCh38 BCF coordinates lie inside map coverage
                if bps[0] > 1:
                    mf.write(f"{chr_prefix}{c}\t1\t0.0\n")
                for b_v, c_v in zip(bps, cms):
                    mf.write(f"{chr_prefix}{c}\t{b_v}\t{c_v:.6f}\n")
                if bps[-1] < 300_000_000:
                    mf.write(f"{chr_prefix}{c}\t300000000\t{cms[-1] + 0.001:.6f}\n")

        def _load_hapla_pcs(vec_path: Path, val_path: Path) -> np.ndarray:
            V = np.loadtxt(vec_path, dtype=np.float64)
            if V.ndim == 1:
                V = V[:, None]
            V = V[:, :n_components]
            if val_path.exists():
                s = np.loadtxt(val_path, dtype=np.float64).ravel()[: V.shape[1]]
                # Weight unit eigenvectors by singular values (sqrt(eigenvalue) / s)
                s = np.maximum(s, 1e-12)
                V = V * s[None, :]
            return V - V.mean(axis=0, keepdims=True)

        # 1. hapla fixed-size window (size=20) -> PCA + HSM (haplotype sharing kernel SVD)
        fix_dir = work_dir / "fix20"
        fix_dir.mkdir()
        t0 = time.time()
        fix_outs = [str(fix_dir / f"chr{c}") for c in range(1, 23)]
        subprocess.run(
            [
                HAPLA_BIN, "cluster",
                "--bcf", *sub_bcfs,
                "--size", "20",
                "--tail", "drop",
                "--threads", str(threads),
                "--out", *fix_outs,
            ],
            check=True,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
        t_clust_fix = time.time() - t0

        t1 = time.time()
        pca_fix_out = work_dir / "hapla_fix_pca"
        subprocess.run(
            [
                HAPLA_BIN, "struct",
                "--clusters", *fix_outs,
                "--pca", str(n_components),
                "--raw",
                "--threads", str(threads),
                "--out", str(pca_fix_out),
            ],
            check=True,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
        t_pca_fix = t_clust_fix + (time.time() - t1)
        results["hapla-PCA (k=20)"] = (
            _load_hapla_pcs(work_dir / "hapla_fix_pca.vec", work_dir / "hapla_fix_pca.val"),
            t_pca_fix,
        )

        # hapla HSM (ChromoPainter-style haplotype sharing kernel SVD with GRCh38 cM map!)
        t2 = time.time()
        hsm_out = work_dir / "hapla_hsm"
        subprocess.run(
            [
                HAPLA_BIN, "struct",
                "--clusters", *fix_outs,
                "--hsm-svd", str(n_components),
                "--map", str(hapla_map),
                "--raw",
                "--threads", str(threads),
                "--out", str(hsm_out),
            ],
            check=True,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
        t_hsm = t_clust_fix + (time.time() - t2)
        results["hapla-HSM (Sharing)"] = (
            _load_hapla_pcs(work_dir / "hapla_hsm.hsm.vec", work_dir / "hapla_hsm.hsm.val"),
            t_hsm,
        )

        # 2. hapla adaptive cM window (--adaptive --max-cm 0.1 --map) -> PCA
        adp_dir = work_dir / "adp_cm"
        adp_dir.mkdir()
        t0 = time.time()
        adp_outs = [str(adp_dir / f"chr{c}") for c in range(1, 23)]
        subprocess.run(
            [
                HAPLA_BIN, "cluster",
                "--bcf", *sub_bcfs,
                "--adaptive",
                "--max-cm", "0.1",
                "--map", str(hapla_map),
                "--threads", str(threads),
                "--out", *adp_outs,
            ],
            check=True,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
        pca_adp_out = work_dir / "hapla_adp_pca"
        subprocess.run(
            [
                HAPLA_BIN, "struct",
                "--clusters", *adp_outs,
                "--pca", str(n_components),
                "--raw",
                "--threads", str(threads),
                "--out", str(pca_adp_out),
            ],
            check=True,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
        t_adp = time.time() - t0
        results["hapla-PCA (Adaptive cM)"] = (
            _load_hapla_pcs(work_dir / "hapla_adp_pca.vec", work_dir / "hapla_adp_pca.val"),
            t_adp,
        )

    finally:
        shutil.rmtree(work_dir, ignore_errors=True)

    return results


def eval_spherical_geography(
    emb: np.ndarray, lat_deg: np.ndarray, lon_deg: np.ndarray, seed: int = 42
) -> dict[str, float]:
    """5-fold CV continuous geographic prediction on the Earth sphere (exact Haversine km error)."""
    lat_r = np.deg2rad(lat_deg)
    lon_r = np.deg2rad(lon_deg)
    xyz = np.column_stack([
        np.cos(lat_r) * np.cos(lon_r),
        np.cos(lat_r) * np.sin(lon_r),
        np.sin(lat_r),
    ])

    kf = KFold(n_splits=5, shuffle=True, random_state=seed)
    pred_xyz = np.zeros_like(xyz)
    for tr, te in kf.split(emb):
        reg = RidgeCV(alphas=np.logspace(-3, 3, 13))
        reg.fit(emb[tr], xyz[tr])
        p = reg.predict(emb[te])
        norms = np.linalg.norm(p, axis=1, keepdims=True) + 1e-12
        pred_xyz[te] = p / norms

    # Great-circle angular distance -> km (Earth radius = 6371 km)
    cos_ang = np.clip(np.sum(xyz * pred_xyz, axis=1), -1.0, 1.0)
    dist_km = 6371.0 * np.arccos(cos_ang)

    # Also standard 2D lat/lon R^2
    coords = np.column_stack([lat_deg, lon_deg])
    pred_2d = np.zeros_like(coords)
    for tr, te in kf.split(emb):
        reg2 = RidgeCV(alphas=np.logspace(-3, 3, 13))
        reg2.fit(emb[tr], coords[tr])
        pred_2d[te] = reg2.predict(emb[te])
    ss_res = np.sum((coords - pred_2d) ** 2, axis=0)
    ss_tot = np.sum((coords - coords.mean(axis=0, keepdims=True)) ** 2, axis=0)
    geo_r2 = float(np.mean(1.0 - ss_res / (ss_tot + 1e-12)))

    return {
        "geo_r2": geo_r2,
        "median_km": float(np.median(dist_km)),
        "mean_km": float(np.mean(dist_km)),
    }


def eval_pop_cv(emb: np.ndarray, labels: np.ndarray, seed: int = 42) -> tuple[float, float]:
    """5-fold CV k-NN classification accuracy & macro-F1 (handles small HGDP populations gracefully)."""
    vals, counts = np.unique(labels, return_counts=True)
    # Use StratifiedKFold if all classes have >=5 samples, else KFold
    if counts.min() >= 5:
        splitter = StratifiedKFold(n_splits=5, shuffle=True, random_state=seed)
        splits = list(splitter.split(emb, labels))
    else:
        splitter = KFold(n_splits=5, shuffle=True, random_state=seed)
        splits = list(splitter.split(emb))

    preds = np.empty_like(labels)
    for tr, te in splits:
        knn = KNeighborsClassifier(n_neighbors=5)
        knn.fit(emb[tr], labels[tr])
        preds[te] = knn.predict(emb[te])
    return float(np.mean(preds == labels)), float(f1_score(labels, preds, average="macro"))


def run_panel(
    panel_name: str,
    df_meta: pd.DataFrame,
    mask: np.ndarray,
    n_comp: int = 10,
    run_gwas_mr: bool = False,
    seed: int = 42,
) -> tuple[pd.DataFrame, dict[str, np.ndarray]]:
    t_panel = time.time()
    sub_meta = df_meta[mask].reset_index(drop=True)
    sample_ids = sub_meta["sample"].tolist()
    pops = sub_meta["population"].to_numpy(dtype=str)
    regions = sub_meta["region"].to_numpy(dtype=str)
    lats = sub_meta["latitude"].to_numpy(dtype=np.float64)
    lons = sub_meta["longitude"].to_numpy(dtype=np.float64)

    hap_list, cm_list, R_all = load_22_autosomes(mask)
    n_common_tot = sum(H.shape[2] for H in hap_list)
    print(
        f"\n=== Panel {panel_name}: N={len(sample_ids)}, {len(np.unique(pops))} pops, "
        f"{n_common_tot:,} common SNPs + {R_all.shape[1]:,} 30x rare SNPs (22 autosomes) ===",
        flush=True,
    )

    embeddings: dict[str, np.ndarray] = {}
    runtimes: dict[str, float] = {}

    def rec(name: str, emb: np.ndarray, dt: float) -> None:
        embeddings[name] = emb
        runtimes[name] = dt
        print(f"  [{name:26s}] {dt:6.2f}s", flush=True)

    # 1. Common-SNP PCA & 30x WGS Rare-SNP PCA
    t = time.time()
    rec("Common-SNP PCA", fast_dosage_pca_multichrom(hap_list=hap_list, n_components=n_comp), time.time() - t)

    t = time.time()
    rec("Rare-SNP PCA (30x WGS)", fast_dosage_pca_multichrom(dosage_mat=R_all, n_components=n_comp), time.time() - t)

    # 2. Matrix-Free HSK-k (fixed SNP windows across all 22 autosomes)
    solver = "lanczos" if len(sample_ids) <= 1000 else "randomized"
    for k in [10, 20, 40]:
        t = time.time()
        pcs, n_f = haplotype_spectrum_svd_multichrom(
            hap_list, n_components=n_comp, window_size=k, stride=k, solver=solver, seed=seed
        )
        rec(f"HSK-k={k} (Common)", pcs, time.time() - t)

    # 3. Matrix-Free HSK-cM (GRCh38 genetic-map windows across all 22 autosomes)
    for w_cm in [0.05, 0.10, 0.20]:
        t = time.time()
        pcs, n_f = haplotype_spectrum_svd_multichrom(
            hap_list,
            n_components=n_comp,
            cm_pos_list=cm_list,
            window_cm=w_cm,
            step_cm=w_cm,
            solver=solver,
            seed=seed,
        )
        rec(f"HSK-{w_cm:.2f}cM (Common)", pcs, time.time() - t)

    # 4. Durbin (2014) PBWT-IBD haplotype-sharing PCA across all 22 autosomes
    t = time.time()
    K_ibd, n_matches = pbwt_ibd_sharing_matrix(hap_list, cm_list, min_cm=0.50, min_snps=20, log_transform=True)
    pcs_ibd, _ = kernel_pca_from_gram(K_ibd, n_components=n_comp)
    rec("PBWT-IBD (>=0.5cM)", pcs_ibd, time.time() - t)

    # 5. Official hapla 1.1.0 competitors (fixed-k PCA, adaptive-cM PCA, HSM sharing kernel)
    hapla_res = run_hapla_on_panel(panel_name, sample_ids, n_components=n_comp, threads=6)
    for h_name, (h_emb, h_dt) in hapla_res.items():
        rec(h_name, h_emb, h_dt)

    # Prepare balanced genome-wide GWAS/MR evaluation panel if requested (~20,000 SNPs across 22 chr)
    if run_gwas_mr:
        d_common_sub = []
        for H_chr in hap_list:
            step = max(1, H_chr.shape[2] // 500)
            d_common_sub.append(H_chr[:, 0, ::step] + H_chr[:, 1, ::step])
        D_c_eval = np.concatenate(d_common_sub, axis=1)
        r_step = max(1, R_all.shape[1] // 10000)
        D_r_eval = R_all[:, ::r_step]
        D_eval = np.concatenate([D_c_eval, D_r_eval], axis=1)
        af_e = D_eval.mean(axis=0) / 2.0
        mafs_eval = np.minimum(af_e, 1.0 - af_e)
        env_lat = (lats - lats.mean()) / (lats.std() + 1e-8)

    _, pop_int = np.unique(pops, return_inverse=True)

    eval_items: list[tuple[str, np.ndarray | None]] = [("Unadjusted", None)] + list(embeddings.items())
    if run_gwas_mr:
        eval_items.append(("Oracle Coords", np.column_stack([lats, lons])))

    rows = []
    for name, cov in eval_items:
        row: dict[str, float | str] = {
            "panel": panel_name,
            "method": name,
            "runtime_s": runtimes.get(name, 0.0),
        }
        if cov is not None:
            acc, mf1 = eval_pop_cv(cov, pops, seed=seed)
            row["pop_acc"] = acc
            row["pop_macro_f1"] = mf1
            if len(np.unique(regions)) > 1:
                r_acc, _ = eval_pop_cv(cov, regions, seed=seed)
                row["region_acc"] = r_acc
            else:
                row["region_acc"] = np.nan
            g_sph = eval_spherical_geography(cov, lats, lons, seed=seed)
            row.update(g_sph)
        else:
            row["pop_acc"] = 1.0 / len(np.unique(pops))
            row["pop_macro_f1"] = 0.0
            row["region_acc"] = np.nan
            row["geo_r2"] = 0.0
            row["median_km"] = np.nan
            row["mean_km"] = np.nan

        if run_gwas_mr:
            g_res = evaluate_confounded_gwas(D_eval, mafs_eval, env_lat, cov, n_causal=20, seed=seed)
            row["lat_lambda_all"] = g_res["lambda_gc_all"]
            row["lat_lambda_rare"] = g_res["lambda_gc_rare"]
            row["lat_causal_power"] = g_res["causal_power_001"]

            mr_res = evaluate_confounded_mr(
                D_eval, mafs_eval, pop_int, env_lat, cov,
                true_beta_xy=0.0, n_instruments=15, n_replicates=25, seed=seed + 50
            )
            row["mr_null_abs_bias"] = mr_res["mr_gwas_abs_bias"]
            row["mr_null_fpr05"] = mr_res["mr_gwas_fpr05"]

        rows.append(row)

    df_res = pd.DataFrame(rows)
    show_cols = [c for c in ["method", "pop_acc", "pop_macro_f1", "region_acc", "geo_r2", "median_km", "lat_lambda_all", "mr_null_abs_bias", "mr_null_fpr05", "runtime_s"] if c in df_res.columns]
    print(f"\n--- {panel_name} WHOLE-GENOME RESULTS ({time.time() - t_panel:.1f}s) ---", flush=True)
    print(df_res[show_cols].to_string(index=False, float_format=lambda x: f"{x:.3f}"), flush=True)

    del hap_list, R_all
    gc.collect()
    return df_res, embeddings


def main() -> None:
    out_dir = ROOT / "results"
    out_dir.mkdir(parents=True, exist_ok=True)
    df_meta = pd.read_csv(DATA_DIR / "hq_unrelated_metadata.csv")
    print(f"Loaded whole-genome HGDP+1KG metadata: N={len(df_meta)}", flush=True)

    is_1kg = (df_meta["project"] == "1000 Genomes").to_numpy()
    is_hgdp = (df_meta["project"] == "HGDP").to_numpy()
    region_arr = df_meta["region"].to_numpy(dtype=str)

    panel_specs = [
        ("1KG_EUR", is_1kg & (region_arr == "EUR"), 10, True),
        ("1KG_EAS", is_1kg & (region_arr == "EAS"), 10, True),
        ("1KG_AFR", is_1kg & (region_arr == "AFR"), 10, False),
        ("1KG_GLOBAL_26", is_1kg, 20, False),
        ("HGDP_EURASIA", is_hgdp & np.isin(region_arr, ["EUR", "MID", "CSA", "EAS"]), 15, True),
        ("HGDP_GLOBAL", is_hgdp, 20, False),
    ]

    dfs = []
    emb_store = {}
    meta_store = {}
    for pname, pmask, n_c, do_gwas in panel_specs:
        df_p, embs_p = run_panel(pname, df_meta, pmask, n_comp=n_c, run_gwas_mr=do_gwas, seed=42)
        dfs.append(df_p)
        if pname in ("HGDP_EURASIA", "1KG_EUR"):
            emb_store[pname] = embs_p
            meta_store[pname] = df_meta[pmask].reset_index(drop=True)

    df_all = pd.concat(dfs, ignore_index=True)
    df_all.to_csv(out_dir / "exp6_wholegenome_1kg_hgdp.csv", index=False)

    make_exp6_figure(df_all, emb_store, meta_store, out_dir / "exp6_wholegenome_1kg_hgdp.png")
    print(f"\nSaved Experiment 6 whole-genome results and figure to {out_dir}", flush=True)


def make_exp6_figure(
    df_all: pd.DataFrame,
    emb_store: dict,
    meta_store: dict,
    out_path: Path,
) -> None:
    fig = plt.figure(figsize=(17.5, 11.5), dpi=150)
    gs = fig.add_gridspec(2, 3, hspace=0.38, wspace=0.28)

    methods_bar = [
        ("Common-SNP PCA", "#ff7f0e"),
        ("Rare-SNP PCA (30x WGS)", "#2ca02c"),
        ("HSK-k=20 (Common)", "#6baed6"),
        ("HSK-0.10cM (Common)", "#08519c"),
        ("hapla-PCA (k=20)", "#d62728"),
        ("hapla-HSM (Sharing)", "#9467bd"),
        ("PBWT-IBD (>=0.5cM)", "#8c564b"),
    ]

    # Panel A: Whole-genome 1000G fine-scale accuracy
    ax0 = fig.add_subplot(gs[0, 0])
    p_1kg = ["1KG_EUR", "1KG_EAS", "1KG_AFR", "1KG_GLOBAL_26"]
    x0 = np.arange(len(p_1kg))
    w = 0.82 / len(methods_bar)
    for i, (m, c) in enumerate(methods_bar):
        vals = [df_all[(df_all["panel"] == p) & (df_all["method"] == m)]["pop_acc"].values[0] for p in p_1kg]
        ax0.bar(x0 + (i - (len(methods_bar) - 1) / 2.0) * w, vals, width=w * 0.9, color=c, label=m, alpha=0.92)
    ax0.set_xticks(x0)
    ax0.set_xticklabels(["EUR\n(5)", "EAS\n(5)", "AFR\n(7)", "Global\n(26)"], fontsize=8.5, fontweight="bold")
    ax0.set_ylabel("5-Fold Population Accuracy ↑")
    ax0.set_title("A. Whole-Genome 1000G (22 Autosomes)\nHSK vs. hapla vs. PBWT-IBD vs. 30x Rare-PCA", fontsize=9.8, fontweight="bold")
    ax0.legend(fontsize=6.8, loc="lower left", ncol=2)
    ax0.grid(axis="y", alpha=0.25)

    # Panel B: HGDP Continuous Geography (Median Great-Circle Error in km)
    ax1 = fig.add_subplot(gs[0, 1])
    p_hgdp = ["HGDP_EURASIA", "HGDP_GLOBAL"]
    x1 = np.arange(len(p_hgdp))
    for i, (m, c) in enumerate(methods_bar):
        vals = [df_all[(df_all["panel"] == p) & (df_all["method"] == m)]["median_km"].values[0] for p in p_hgdp]
        ax1.bar(x1 + (i - (len(methods_bar) - 1) / 2.0) * w, vals, width=w * 0.9, color=c, label=m, alpha=0.92)
    ax1.set_xticks(x1)
    ax1.set_xticklabels(["HGDP Eurasia\n(Continuous Cline)", "HGDP Global\n(47 Populations)"], fontsize=9, fontweight="bold")
    ax1.set_ylabel("Median Great-Circle Error (km) ↓")
    ax1.set_title("B. Whole-Genome HGDP Continuous Geography\n(Out-of-Sample Spherical Prediction Error)", fontsize=9.8, fontweight="bold")
    ax1.grid(axis="y", alpha=0.25)

    # Panel C: HGDP Eurasia 2D Embedding (HSK-0.10cM colored by real longitude)
    ax2 = fig.add_subplot(gs[0, 2])
    m_eu = meta_store["HGDP_EURASIA"]
    emb_eu = emb_store["HGDP_EURASIA"]["HSK-0.10cM (Common)"]
    sc = ax2.scatter(emb_eu[:, 0], emb_eu[:, 1], c=m_eu["longitude"], cmap="viridis", s=16, alpha=0.85, edgecolors="none")
    km_val = df_all[(df_all["panel"] == "HGDP_EURASIA") & (df_all["method"] == "HSK-0.10cM (Common)")]["median_km"].values[0]
    acc_val = df_all[(df_all["panel"] == "HGDP_EURASIA") & (df_all["method"] == "HSK-0.10cM (Common)")]["pop_acc"].values[0]
    ax2.set_title(f"C. HGDP Eurasia — HSK-0.10cM (22 Autosomes)\nMedian Error = {km_val:.0f} km | Pop Acc = {acc_val:.1%}", fontsize=9.8, fontweight="bold")
    ax2.set_xlabel("PC 1")
    ax2.set_ylabel("PC 2")
    cbar = plt.colorbar(sc, ax=ax2, fraction=0.046, pad=0.04)
    cbar.set_label("True Longitude (°E)", fontsize=8)
    ax2.grid(alpha=0.2)

    # Panel D: Fixed-k vs Genetic-Map (cM) Windowing Across All 6 Panels
    ax3 = fig.add_subplot(gs[1, 0])
    all_panels = ["1KG_EUR", "1KG_EAS", "1KG_AFR", "1KG_GLOBAL_26", "HGDP_EURASIA", "HGDP_GLOBAL"]
    short_p = ["EUR", "EAS", "AFR", "1KG-26", "HGDP-Eu", "HGDP-All"]
    xp = np.arange(len(all_panels))
    for m, ls, col in [
        ("Common-SNP PCA", ":", "#ff7f0e"),
        ("HSK-k=20 (Common)", "--", "#6baed6"),
        ("HSK-k=40 (Common)", "--", "#3182bd"),
        ("HSK-0.10cM (Common)", "-", "#006d2c"),
        ("HSK-0.20cM (Common)", "-", "#00441b"),
    ]:
        vals = [df_all[(df_all["panel"] == p) & (df_all["method"] == m)]["pop_acc"].values[0] for p in all_panels]
        ax3.plot(xp, vals, "o" + ls, color=col, lw=2.0, label=m)
    ax3.set_xticks(xp)
    ax3.set_xticklabels(short_p, fontsize=8.5, fontweight="bold")
    ax3.set_ylabel("5-Fold Population Accuracy ↑")
    ax3.set_title("D. Fixed SNP-Count (k) vs. Genetic-Map (cM)\nAcross All 6 Whole-Genome Panels", fontsize=9.8, fontweight="bold")
    ax3.legend(fontsize=7.5, loc="lower left")
    ax3.grid(alpha=0.25)

    # Panel E: Whole-Genome Confounded Null MR FPR (1KG-EUR, 1KG-EAS, HGDP-EURASIA)
    ax4 = fig.add_subplot(gs[1, 1])
    mr_panels = ["1KG_EUR", "1KG_EAS", "HGDP_EURASIA"]
    xm = np.arange(len(mr_panels))
    for i, (m, c) in enumerate(methods_bar):
        vals = [df_all[(df_all["panel"] == p) & (df_all["method"] == m)]["mr_null_fpr05"].values[0] for p in mr_panels]
        ax4.bar(xm + (i - (len(methods_bar) - 1) / 2.0) * w, vals, width=w * 0.9, color=c, label=m, alpha=0.92)
    ax4.axhline(0.05, color="black", ls="--", lw=1.2)
    ax4.set_xticks(xm)
    ax4.set_xticklabels(["1KG EUR\n(Latitude MR)", "1KG EAS\n(Latitude MR)", "HGDP Eurasia\n(Latitude MR)"], fontsize=8.5, fontweight="bold")
    ax4.set_ylabel("Null MR False-Positive Rate (α = 0.05) ↓")
    ax4.set_title("E. Whole-Genome Confounded Null MR FPR\n(25 Replicates per Panel)", fontsize=9.8, fontweight="bold")
    ax4.grid(axis="y", alpha=0.25)

    # Panel F: Whole-Genome Wall-Clock Runtime (1KG Global N=2,500, 22 Autosomes)
    ax5 = fig.add_subplot(gs[1, 2])
    sub_rt = df_all[df_all["panel"] == "1KG_GLOBAL_26"].set_index("method")
    rt_methods = [m for m, _ in methods_bar]
    rt_cols = [c for _, c in methods_bar]
    rt_vals = [sub_rt.loc[m, "runtime_s"] for m in rt_methods]
    y_rt = np.arange(len(rt_methods))
    ax5.barh(y_rt, rt_vals, color=rt_cols, alpha=0.92)
    ax5.set_yticks(y_rt)
    ax5.set_yticklabels(rt_methods, fontsize=8)
    ax5.invert_yaxis()
    ax5.set_xlabel("Wall-Clock Runtime (seconds, 22 Autosomes) ↓")
    ax5.set_title("F. Whole-Genome Runtime (1KG N=2,500)\nMatrix-Free HSK vs. hapla vs. PBWT-IBD", fontsize=9.8, fontweight="bold")
    ax5.grid(axis="x", alpha=0.25)

    fig.suptitle(
        "Experiment 6: Whole-Genome (22 Autosomes) 1000 Genomes + HGDP Benchmark vs. Modern Haplotype Competitors",
        fontsize=12.5,
        fontweight="bold",
        y=0.98,
    )
    plt.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    main()
