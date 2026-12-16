"""Experiment 6 (Revised): Single-Source-of-Truth Whole-Genome (All 22 Autosomes)
1000 Genomes + HGDP Benchmark, Out-of-Sample Projection Transfer, Equal-Window Weighting,
and Calibrated 100-Replicate Two-Sample MR.

Generates all tables (`exp6_wholegenome_1kg_hgdp.csv`, `exp6_global_mincount_ablation.csv`,
`exp6_oos_transfer.csv`) and Figure 4 (`exp6_wholegenome_1kg_hgdp.png`) directly from fixed,
unmixed parameter settings.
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
from sklearn.linear_model import RidgeCV
from sklearn.metrics import f1_score
from sklearn.model_selection import GroupKFold, KFold, LeaveOneGroupOut, StratifiedKFold
from sklearn.neighbors import KNeighborsClassifier

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from haplokernel.gwas_mr import (
    evaluate_confounded_gwas,
    evaluate_confounded_mr,
)
from haplokernel.kernels import (
    HSKProjector,
    haplotype_spectrum_svd_multichrom,
    kernel_pca_from_gram,
)
from haplokernel.pbwt import pbwt_ibd_sharing_matrix

DATA_DIR = ROOT / "data" / "hgdp_1kg"
CACHE_DIR = DATA_DIR / "cache"
BCF_DIR = DATA_DIR / "bcf_common"
MAP_DIR = ROOT / "data" / "maps" / "grch38" / "no_chr_in_chrom_field"
HAPLA_BIN = str(ROOT / ".venv_hapla" / "bin" / "hapla")


def load_22_autosomes_unfiltered(sample_mask: np.ndarray):
    """Load all cached common SNPs (before panel-specific MAF filtering) for zero-leakage OOS CV."""
    hap_list: list[np.ndarray] = []
    cm_list: list[np.ndarray] = []
    for c in range(1, 23):
        z = np.load(CACHE_DIR / f"chr{c}.npz")
        n_c = int(z["n_common"])
        H_packed = z["common_haps_packed"][sample_mask]
        H_chr = np.unpackbits(H_packed, axis=2)[:, :, :n_c]
        hap_list.append(H_chr)
        cm_list.append(z["common_cm"])
    return hap_list, cm_list


def load_22_autosomes(sample_mask: np.ndarray):
    hap_list: list[np.ndarray] = []
    cm_list: list[np.ndarray] = []
    rare_list: list[np.ndarray] = []

    for c in range(1, 23):
        z = np.load(CACHE_DIR / f"chr{c}.npz")
        n_c = int(z["n_common"])
        H_packed = z["common_haps_packed"][sample_mask]
        H_chr = np.unpackbits(H_packed, axis=2)[:, :, :n_c]
        cm_chr = z["common_cm"]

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
    results: dict[str, tuple[np.ndarray, float]] = {}
    work_dir = Path(tempfile.mkdtemp(prefix=f"hapla_{panel_name}_"))

    try:
        samp_file = work_dir / "samples.txt"
        samp_file.write_text("\n".join(sample_ids) + "\n")

        sub_bcfs = []
        for c in range(1, 23):
            out_bcf = work_dir / f"chr{c}.bcf"
            p1 = subprocess.Popen(
                [
                    "bcftools", "view", "--threads", "2",
                    "-S", str(samp_file), "-q", "0.05:minor", "-Ou",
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
                if bps[0] > 1:
                    mf.write(f"{chr_prefix}{c}\t1\t0.0\n")
                for b_v, c_v in zip(bps, cms):
                    mf.write(f"{chr_prefix}{c}\t{b_v}\t{c_v:.6f}\n")
                if bps[-1] < 300_000_000:
                    mf.write(f"{chr_prefix}{c}\t300000000\t{cms[-1] + 0.001:.6f}\n")

        def _load_hapla_pcs(vec_path: Path, val_path: Path) -> np.ndarray:
            """Load hapla eigenvectors weighted by sqrt(eigenvalue) to match HSK & SNP PCA (U * S)."""
            V = np.loadtxt(vec_path, dtype=np.float64)
            if V.ndim == 1:
                V = V[:, None]
            V = V[:, :n_components]
            if val_path.exists():
                eig = np.loadtxt(val_path, dtype=np.float64).ravel()[: V.shape[1]]
                V = V * np.sqrt(np.maximum(eig, 1e-12))[None, :]
            return V - V.mean(axis=0, keepdims=True)

        fix_dir = work_dir / "fix20"
        fix_dir.mkdir()
        t0 = time.time()
        fix_outs = [str(fix_dir / f"chr{c}") for c in range(1, 23)]
        subprocess.run(
            [HAPLA_BIN, "cluster", "--bcf", *sub_bcfs, "--size", "20", "--tail", "drop",
             "--threads", str(threads), "--out", *fix_outs],
            check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
        )
        t_clust_fix = time.time() - t0

        t1 = time.time()
        pca_fix_out = work_dir / "hapla_fix_pca"
        subprocess.run(
            [HAPLA_BIN, "struct", "--clusters", *fix_outs, "--pca", str(n_components),
             "--raw", "--threads", str(threads), "--out", str(pca_fix_out)],
            check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
        )
        results["hapla-PCA (k=20)"] = (
            _load_hapla_pcs(work_dir / "hapla_fix_pca.vec", work_dir / "hapla_fix_pca.val"),
            t_clust_fix + (time.time() - t1),
        )

        t2 = time.time()
        hsm_out = work_dir / "hapla_hsm"
        subprocess.run(
            [HAPLA_BIN, "struct", "--clusters", *fix_outs, "--hsm-svd", str(n_components),
             "--map", str(hapla_map), "--raw", "--threads", str(threads), "--out", str(hsm_out)],
            check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
        )
        results["hapla-HSM (Sharing)"] = (
            _load_hapla_pcs(work_dir / "hapla_hsm.hsm.vec", work_dir / "hapla_hsm.hsm.val"),
            t_clust_fix + (time.time() - t2),
        )

        adp_dir = work_dir / "adp_cm"
        adp_dir.mkdir()
        t0 = time.time()
        adp_outs = [str(adp_dir / f"chr{c}") for c in range(1, 23)]
        subprocess.run(
            [HAPLA_BIN, "cluster", "--bcf", *sub_bcfs, "--adaptive", "--max-cm", "0.1",
             "--map", str(hapla_map), "--threads", str(threads), "--out", *adp_outs],
            check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
        )
        pca_adp_out = work_dir / "hapla_adp_pca"
        subprocess.run(
            [HAPLA_BIN, "struct", "--clusters", *adp_outs, "--pca", str(n_components),
             "--raw", "--threads", str(threads), "--out", str(pca_adp_out)],
            check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
        )
        results["hapla-PCA (Adaptive cM)"] = (
            _load_hapla_pcs(work_dir / "hapla_adp_pca.vec", work_dir / "hapla_adp_pca.val"),
            time.time() - t0,
        )
    finally:
        shutil.rmtree(work_dir, ignore_errors=True)

    return results


def eval_spherical_geography(
    emb: np.ndarray,
    lat_deg: np.ndarray,
    lon_deg: np.ndarray,
    groups: np.ndarray | None = None,
    leave_one_group_out: bool = False,
    seed: int = 42,
) -> dict[str, float]:
    """Cross-validated continuous geographic prediction on the Earth sphere (exact Haversine km).
    When `groups` is provided, holds out entire unique sampling sites (5-fold GroupKFold or
    LeaveOneGroupOut when `leave_one_group_out=True`).
    """
    lat_r = np.deg2rad(lat_deg)
    lon_r = np.deg2rad(lon_deg)
    xyz = np.column_stack([
        np.cos(lat_r) * np.cos(lon_r),
        np.cos(lat_r) * np.sin(lon_r),
        np.sin(lat_r),
    ])

    if groups is not None:
        if leave_one_group_out:
            splits = list(LeaveOneGroupOut().split(emb, groups=groups))
        else:
            splits = list(GroupKFold(n_splits=5).split(emb, groups=groups))
    else:
        splits = list(KFold(n_splits=5, shuffle=True, random_state=seed).split(emb))

    pred_xyz = np.zeros_like(xyz)
    coords = np.column_stack([lat_deg, lon_deg])
    pred_2d = np.zeros_like(coords)

    for tr, te in splits:
        reg = RidgeCV(alphas=np.logspace(-3, 3, 13)).fit(emb[tr], xyz[tr])
        p = reg.predict(emb[te])
        pred_xyz[te] = p / (np.linalg.norm(p, axis=1, keepdims=True) + 1e-12)
        reg2 = RidgeCV(alphas=np.logspace(-3, 3, 13)).fit(emb[tr], coords[tr])
        pred_2d[te] = reg2.predict(emb[te])

    cos_ang = np.clip(np.sum(xyz * pred_xyz, axis=1), -1.0, 1.0)
    dist_km = 6371.0 * np.arccos(cos_ang)
    ss_res = np.sum((coords - pred_2d) ** 2, axis=0)
    ss_tot = np.sum((coords - coords.mean(axis=0, keepdims=True)) ** 2, axis=0)
    geo_r2 = float(np.mean(1.0 - ss_res / (ss_tot + 1e-12)))

    return {
        "geo_r2": geo_r2,
        "median_km": float(np.median(dist_km)),
        "mean_km": float(np.mean(dist_km)),
    }


def eval_pop_cv(emb: np.ndarray, labels: np.ndarray, seed: int = 42) -> tuple[float, float]:
    _, counts = np.unique(labels, return_counts=True)
    if counts.min() >= 5:
        splits = list(StratifiedKFold(n_splits=5, shuffle=True, random_state=seed).split(emb, labels))
    else:
        splits = list(KFold(n_splits=5, shuffle=True, random_state=seed).split(emb))
    preds = np.empty_like(labels)
    for tr, te in splits:
        preds[te] = KNeighborsClassifier(n_neighbors=5).fit(emb[tr], labels[tr]).predict(emb[te])
    return float(np.mean(preds == labels)), float(f1_score(labels, preds, average="macro"))


def eval_true_oos_projection(
    panel_name: str,
    hap_list_raw: list[np.ndarray],
    cm_list_raw: list[np.ndarray],
    pops: np.ndarray,
    lats: np.ndarray,
    lons: np.ndarray,
    n_comp: int = 10,
    seed: int = 42,
) -> list[dict]:
    """Strict 5-fold out-of-sample transfer with ZERO test leakage:
    - Applies the MAF >= 0.05 filter strictly inside each 80% training fold.
    - Fits SNP PCA & HSK dictionaries/loadings ONLY on training individuals.
    - Separately logs OOV haplotype rate, test/train score shrinkage ratio, and variance-rescaled
      OOS performance to disentangle shrinkage from unrecognised haplotypes.
    """
    n_ind = len(pops)
    _, counts = np.unique(pops, return_counts=True)
    if counts.min() >= 5:
        splits = list(StratifiedKFold(n_splits=5, shuffle=True, random_state=seed).split(np.zeros(n_ind), pops))
    else:
        splits = list(KFold(n_splits=5, shuffle=True, random_state=seed).split(np.zeros(n_ind)))

    lat_r, lon_r = np.deg2rad(lats), np.deg2rad(lons)
    xyz = np.column_stack([np.cos(lat_r) * np.cos(lon_r), np.cos(lat_r) * np.sin(lon_r), np.sin(lat_r)])

    class _SNPPCAProjector:
        def __init__(self, n_components: int) -> None:
            self.n_components = n_components
            self.p_: list[np.ndarray] = []
            self.sd_: list[np.ndarray] = []
            self.valid_: list[np.ndarray] = []
            self.V_: list[np.ndarray] = []
            self.scale_: float = 1.0
            self.last_oov_rate_: float = 0.0

        def fit_transform(self, H_tr: list[np.ndarray], cm_pos_list=None) -> np.ndarray:
            n_tr = H_tr[0].shape[0]
            K = np.zeros((n_tr, n_tr), dtype=np.float64)
            self.p_, self.sd_, self.valid_, self.V_ = [], [], [], []
            total_snps = 0
            Z_chunks = []
            for H_c in H_tr:
                G = (H_c[:, 0, :] + H_c[:, 1, :]).astype(np.float32)
                p = G.mean(axis=0) / 2.0
                sd = np.sqrt(np.maximum(2.0 * p * (1.0 - p), 1e-8))
                valid = sd > 1e-4
                Z = (G[:, valid] - 2.0 * p[valid][None, :]) / sd[valid][None, :]
                K += (Z @ Z.T).astype(np.float64)
                total_snps += int(valid.sum())
                self.p_.append(p[valid])
                self.sd_.append(sd[valid])
                self.valid_.append(valid)
                Z_chunks.append(Z)
            self.scale_ = 1.0 / np.sqrt(max(total_snps, 1))
            K *= (self.scale_ ** 2)
            eigvals, eigvecs = np.linalg.eigh(0.5 * (K + K.T))
            order = np.argsort(eigvals)[::-1][: self.n_components]
            svals = np.sqrt(np.maximum(eigvals[order], 1e-12))
            U = eigvecs[:, order]
            for Z in Z_chunks:
                self.V_.append(((Z.T @ U.astype(np.float32)).astype(np.float64) * self.scale_) / svals[None, :])
            return U * svals[None, :]

        def transform(self, H_te: list[np.ndarray]) -> np.ndarray:
            n_te = H_te[0].shape[0]
            out = np.zeros((n_te, self.n_components), dtype=np.float64)
            for H_c, p, sd, valid, V_c in zip(H_te, self.p_, self.sd_, self.valid_, self.V_):
                G = (H_c[:, 0, :] + H_c[:, 1, :]).astype(np.float32)[:, valid]
                Z = (G - 2.0 * p[None, :]) / sd[None, :]
                out += (Z @ V_c.astype(np.float32)).astype(np.float64) * self.scale_
            return out

    specs = [
        ("Common-SNP PCA (OOS)", lambda: _SNPPCAProjector(n_components=n_comp)),
        ("HSK-k=20 (p>=0.5%, OOS)", lambda: HSKProjector(n_components=n_comp, window_size=20, stride=20, min_hap_freq=0.005, n_iter=6, seed=seed)),
        ("HSK-0.10cM (p>=0.5%, OOS)", lambda: HSKProjector(n_components=n_comp, window_cm=0.10, step_cm=0.10, min_hap_freq=0.005, n_iter=6, seed=seed)),
    ]

    # Pre-compute strictly training-only MAF >= 0.05 masks per fold
    fold_keeps = []
    for tr, _ in splits:
        keeps = []
        for H_c in hap_list_raw:
            d_tr = H_c[tr, 0, :] + H_c[tr, 1, :]
            af = d_tr.mean(axis=0) / 2.0
            maf = np.minimum(af, 1.0 - af)
            keeps.append(maf >= 0.05)
        fold_keeps.append(keeps)

    oos_rows = []
    for m_name, ctor in specs:
        t0 = time.time()
        preds_pop = np.empty_like(pops)
        preds_pop_resc = np.empty_like(pops)
        pred_xyz = np.zeros_like(xyz)
        pred_xyz_resc = np.zeros_like(xyz)
        oov_rates = []
        shrink_ratios = []

        for (tr, te), keeps in zip(splits, fold_keeps):
            H_tr = [H_c[tr][:, :, kp] for H_c, kp in zip(hap_list_raw, keeps)]
            H_te = [H_c[te][:, :, kp] for H_c, kp in zip(hap_list_raw, keeps)]
            cm_tr = [cm_c[kp] for cm_c, kp in zip(cm_list_raw, keeps)]
            proj = ctor()
            Z_tr = proj.fit_transform(H_tr, cm_pos_list=cm_tr)
            Z_te = proj.transform(H_te)
            oov_rates.append(float(getattr(proj, "last_oov_rate_", 0.0)))

            tr_std = np.std(Z_tr, axis=0)
            te_std = np.std(Z_te, axis=0)
            shrink_ratios.append(float(np.mean(te_std / (tr_std + 1e-12))))

            # Unadjusted test projection
            knn = KNeighborsClassifier(n_neighbors=5).fit(Z_tr, pops[tr])
            preds_pop[te] = knn.predict(Z_te)
            reg = RidgeCV(alphas=np.logspace(-3, 3, 13)).fit(Z_tr, xyz[tr])
            p_xyz = reg.predict(Z_te)
            pred_xyz[te] = p_xyz / (np.linalg.norm(p_xyz, axis=1, keepdims=True) + 1e-12)

            # Variance-rescaled test projection (isolates shrinkage vs OOV/direction loss!)
            Z_te_resc = (Z_te - Z_te.mean(axis=0, keepdims=True)) * (tr_std / (te_std + 1e-12))[None, :] + Z_tr.mean(axis=0, keepdims=True)
            preds_pop_resc[te] = knn.predict(Z_te_resc)
            p_xyz_r = reg.predict(Z_te_resc)
            pred_xyz_resc[te] = p_xyz_r / (np.linalg.norm(p_xyz_r, axis=1, keepdims=True) + 1e-12)

        acc = float(np.mean(preds_pop == pops))
        mf1 = float(f1_score(pops, preds_pop, average="macro"))
        dist_km = 6371.0 * np.arccos(np.clip(np.sum(xyz * pred_xyz, axis=1), -1.0, 1.0))
        acc_r = float(np.mean(preds_pop_resc == pops))
        dist_km_r = 6371.0 * np.arccos(np.clip(np.sum(xyz * pred_xyz_resc, axis=1), -1.0, 1.0))
        oos_rows.append({
            "panel": panel_name,
            "method": m_name,
            "oos_pop_acc": acc,
            "oos_macro_f1": mf1,
            "oos_median_km": float(np.median(dist_km)),
            "oos_oov_rate": float(np.mean(oov_rates)),
            "oos_shrinkage_ratio": float(np.mean(shrink_ratios)),
            "oos_rescaled_acc": acc_r,
            "oos_rescaled_km": float(np.median(dist_km_r)),
            "oos_runtime_s": time.time() - t0,
        })
        print(
            f"    [OOS {m_name:26s}] acc={acc:.3f} (resc={acc_r:.3f}), km={np.median(dist_km):.0f} (resc={np.median(dist_km_r):.0f}), "
            f"OOV={100*np.mean(oov_rates):.1f}%, shrink={np.mean(shrink_ratios):.3f}",
            flush=True,
        )

    return oos_rows


def run_panel(
    panel_name: str,
    df_meta: pd.DataFrame,
    mask: np.ndarray,
    n_comp: int = 10,
    run_gwas_mr: bool = False,
    run_oos: bool = False,
    seed: int = 42,
) -> tuple[pd.DataFrame, list[dict], list[dict]]:
    t_panel = time.time()
    sub_meta = df_meta[mask].reset_index(drop=True)
    sample_ids = sub_meta["sample"].tolist()
    pops = sub_meta["population"].to_numpy(dtype=str)
    regions = sub_meta["region"].to_numpy(dtype=str)
    lats = sub_meta["latitude"].to_numpy(dtype=np.float64)
    lons = sub_meta["longitude"].to_numpy(dtype=np.float64)
    n_unique_coords = len(set(zip(np.round(lats, 4), np.round(lons, 4))))

    hap_list, cm_list, R_all = load_22_autosomes(mask)
    n_common_tot = sum(H.shape[2] for H in hap_list)
    print(
        f"\n=== Panel {panel_name}: N={len(sample_ids)}, {len(np.unique(pops))} pops "
        f"({n_unique_coords} unique lat/lon sites), {n_common_tot:,} common SNPs + {R_all.shape[1]:,} thinned 30x rare SNPs ===",
        flush=True,
    )

    embeddings: dict[str, np.ndarray] = {}
    runtimes: dict[str, float] = {}
    feat_counts: dict[str, int] = {}

    def rec(name: str, emb: np.ndarray, dt: float, nf: int = 0) -> None:
        embeddings[name] = emb
        runtimes[name] = dt
        feat_counts[name] = nf
        print(f"  [{name:30s}] {dt:6.2f}s (feats={nf:,})", flush=True)

    # 1. Common-SNP PCA & Thinned 30x Rare-SNP PCA
    t = time.time()
    rec("Common-SNP PCA", fast_dosage_pca_multichrom(hap_list=hap_list, n_components=n_comp), time.time() - t, n_common_tot)
    t = time.time()
    rec("Thinned Rare-SNP PCA (30x)", fast_dosage_pca_multichrom(dosage_mat=R_all, n_components=n_comp), time.time() - t, R_all.shape[1])

    # 2. Fixed, unmixed HSK settings (consistent non-overlapping windows; both exact p>=0.5% AND mc=2!)
    solver = "lanczos" if len(sample_ids) <= 1000 else "randomized"
    n_it = 8
    hsk_specs = [
        ("HSK-k=20 (mc=2)", dict(window_size=20, stride=20, min_hap_count=2, min_hap_freq=None, window_weighting="allele_count")),
        ("HSK-k=20 (p>=0.5%)", dict(window_size=20, stride=20, min_hap_count=2, min_hap_freq=0.005, window_weighting="allele_count")),
        ("HSK-k=40 (p>=0.5%)", dict(window_size=40, stride=40, min_hap_count=2, min_hap_freq=0.005, window_weighting="allele_count")),
        ("HSK-0.10cM (mc=2)", dict(cm_pos_list=cm_list, window_cm=0.10, step_cm=0.10, min_hap_count=2, min_hap_freq=None, window_weighting="allele_count")),
        ("HSK-0.10cM (p>=0.5%)", dict(cm_pos_list=cm_list, window_cm=0.10, step_cm=0.10, min_hap_count=2, min_hap_freq=0.005, window_weighting="allele_count")),
        ("HSK-0.20cM (p>=0.5%)", dict(cm_pos_list=cm_list, window_cm=0.20, step_cm=0.20, min_hap_count=2, min_hap_freq=0.005, window_weighting="allele_count")),
        ("HSK-0.10cM (equal-wt, p>=0.5%)", dict(cm_pos_list=cm_list, window_cm=0.10, step_cm=0.10, min_hap_count=2, min_hap_freq=0.005, window_weighting="equal")),
    ]
    for label, kw in hsk_specs:
        t = time.time()
        pcs, nf = haplotype_spectrum_svd_multichrom(
            hap_list, n_components=n_comp, solver=solver, n_iter=n_it, seed=seed, **kw
        )
        rec(label, pcs, time.time() - t, nf)

    # 3. Durbin (2014) PBWT-IBD
    t = time.time()
    K_ibd, _ = pbwt_ibd_sharing_matrix(hap_list, cm_list, min_cm=0.50, min_snps=20, log_transform=True)
    rec("PBWT-IBD (>=0.5cM)", kernel_pca_from_gram(K_ibd, n_components=n_comp)[0], time.time() - t, 0)

    # 4. Official hapla 1.1.0
    hapla_res = run_hapla_on_panel(panel_name, sample_ids, n_components=n_comp, threads=6)
    for h_name, (h_emb, h_dt) in hapla_res.items():
        rec(h_name, h_emb, h_dt, 0)

    # 5. Built-in reproducible min_hap_count sweep on global panels
    abl_rows: list[dict] = []
    if panel_name in ("1KG_GLOBAL_26", "HGDP_GLOBAL"):
        print(f"  Running reproducible min_hap_count sweep on {panel_name}...", flush=True)
        for mhc in [2, 5, 10, 25]:
            eff_freq = mhc / (2.0 * len(sample_ids))
            for m_lab, kw in [
                ("HSK-k=20", dict(window_size=20, stride=20)),
                ("HSK-0.10cM", dict(cm_pos_list=cm_list, window_cm=0.10, step_cm=0.10)),
            ]:
                t = time.time()
                pcs_a, nf_a = haplotype_spectrum_svd_multichrom(
                    hap_list, n_components=n_comp, min_hap_count=mhc, solver=solver, n_iter=n_it, seed=seed, **kw
                )
                acc_a, f1_a = eval_pop_cv(pcs_a, pops, seed=seed)
                g_a = eval_spherical_geography(pcs_a, lats, lons, seed=seed)
                abl_rows.append({
                    "panel": panel_name,
                    "method": m_lab,
                    "min_hap_count": mhc,
                    "eff_min_freq": eff_freq,
                    "n_features": nf_a,
                    "pop_acc": acc_a,
                    "pop_macro_f1": f1_a,
                    "geo_r2": g_a["geo_r2"],
                    "median_km": g_a["median_km"],
                    "runtime_s": time.time() - t,
                })

    # 6. Strict Out-of-Sample Projection Transfer test (training-only MAF filter + OOV/shrinkage diagnostics!)
    oos_rows: list[dict] = []
    if run_oos:
        print(f"  Running strict training-only-MAF 5-fold out-of-sample projection on {panel_name}...", flush=True)
        hap_raw, cm_raw = load_22_autosomes_unfiltered(mask)
        oos_rows = eval_true_oos_projection(panel_name, hap_raw, cm_raw, pops, lats, lons, n_comp=n_comp, seed=seed)
        del hap_raw, cm_raw

    # 7. Balanced genome-wide GWAS & Calibrated 100-Replicate MR evaluation panel
    if run_gwas_mr:
        d_common_sub = [H_chr[:, 0, :: max(1, H_chr.shape[2] // 500)] + H_chr[:, 1, :: max(1, H_chr.shape[2] // 500)] for H_chr in hap_list]
        D_c_eval = np.concatenate(d_common_sub, axis=1)
        D_r_eval = R_all[:, :: max(1, R_all.shape[1] // 10000)]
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
        row: dict[str, float | str | int] = {
            "panel": panel_name,
            "method": name,
            "n_samples": len(sample_ids),
            "n_pops": len(np.unique(pops)),
            "n_unique_sites": n_unique_coords,
            "n_components": n_comp if cov is not None and name != "Oracle Coords" else (2 if name == "Oracle Coords" else 0),
            "n_features": feat_counts.get(name, 0),
            "runtime_s": runtimes.get(name, 0.0),
        }
        if cov is not None:
            acc, mf1 = eval_pop_cv(cov, pops, seed=seed)
            row["pop_acc"] = acc
            row["pop_macro_f1"] = mf1
            row["region_acc"] = eval_pop_cv(cov, regions, seed=seed)[0] if len(np.unique(regions)) > 1 else np.nan
            g_sph = eval_spherical_geography(cov, lats, lons, seed=seed)
            row.update(g_sph)
            # Held-out-site geography grouped strictly by UNIQUE (lat, lon) coordinate pairs!
            site_ids = np.array([f"{la:.4f}_{lo:.4f}" for la, lo in zip(lats, lons)])
            if n_unique_coords >= 10:
                g_site = eval_spherical_geography(cov, lats, lons, groups=site_ids, seed=seed)
                row["site_heldout_median_km"] = g_site["median_km"]
                g_logo = eval_spherical_geography(cov, lats, lons, groups=site_ids, leave_one_group_out=True, seed=seed)
                row["one_site_out_median_km"] = g_logo["median_km"]
            else:
                row["site_heldout_median_km"] = np.nan
                row["one_site_out_median_km"] = np.nan
        else:
            row["pop_acc"] = 1.0 / len(np.unique(pops))
            row["pop_macro_f1"] = 0.0
            row["region_acc"] = np.nan
            row["geo_r2"] = 0.0
            row["median_km"] = np.nan
            row["mean_km"] = np.nan
            row["site_heldout_median_km"] = np.nan
            row["one_site_out_median_km"] = np.nan

        if run_gwas_mr:
            g_res = evaluate_confounded_gwas(D_eval, mafs_eval, env_lat, cov, n_causal=20, seed=seed)
            row["lat_lambda_all"] = g_res["lambda_gc_all"]
            row["lat_lambda_rare"] = g_res["lambda_gc_rare"]
            row["lat_null_fpr_001"] = g_res["null_fpr_001"]
            row["lat_causal_power"] = g_res["causal_power_001"]

            # Calibrated 100-replicate Allele-Score + LD-pruned IVW MR!
            mr_res = evaluate_confounded_mr(
                D_eval, mafs_eval, pop_int, env_lat, cov,
                true_beta_xy=0.0, n_instruments=15, n_replicates=100, seed=seed + 50
            )
            row["mr_n_valid"] = mr_res["mr_n_valid"]
            row["mr_n_attempted"] = mr_res["mr_n_attempted"]
            row["mr_score_mae"] = mr_res["mr_score_mae"]
            row["mr_score_signed_bias"] = mr_res["mr_score_signed_bias"]
            row["mr_score_fpr05"] = mr_res["mr_score_fpr05"]
            row["mr_ivw_fpr05"] = mr_res["mr_ivw_fpr05"]

        rows.append(row)

    df_res = pd.DataFrame(rows)
    show_cols = [c for c in ["method", "pop_acc", "pop_macro_f1", "geo_r2", "median_km", "site_heldout_median_km", "lat_lambda_all", "mr_score_fpr05", "mr_n_valid", "runtime_s"] if c in df_res.columns]
    print(f"\n--- {panel_name} UNIFIED RESULTS ({time.time() - t_panel:.1f}s) ---", flush=True)
    print(df_res[show_cols].to_string(index=False, float_format=lambda x: f"{x:.3f}"), flush=True)

    del hap_list, R_all
    gc.collect()
    return df_res, abl_rows, oos_rows


def main() -> None:
    out_dir = ROOT / "results"
    out_dir.mkdir(parents=True, exist_ok=True)
    df_meta = pd.read_csv(DATA_DIR / "hq_unrelated_metadata.csv")

    is_1kg = (df_meta["project"] == "1000 Genomes").to_numpy()
    is_hgdp = (df_meta["project"] == "HGDP").to_numpy()
    region_arr = df_meta["region"].to_numpy(dtype=str)

    pop_arr = df_meta["population"].to_numpy(dtype=str)
    panel_specs = [
        ("1KG_EUR", is_1kg & (region_arr == "EUR"), 10, True, True),
        ("1KG_EUR_NO_CEU", is_1kg & (region_arr == "EUR") & (pop_arr != "CEU"), 10, False, False),
        ("1KG_EAS", is_1kg & (region_arr == "EAS"), 10, True, True),
        ("1KG_AFR", is_1kg & (region_arr == "AFR"), 10, False, True),
        ("1KG_GLOBAL_26", is_1kg, 20, False, True),
        ("HGDP_EURASIA", is_hgdp & np.isin(region_arr, ["EUR", "MID", "CSA", "EAS"]), 15, True, True),
        ("HGDP_GLOBAL", is_hgdp, 20, False, True),
    ]

    dfs, all_abl, all_oos = [], [], []
    for pname, pmask, n_c, do_gwas, do_oos in panel_specs:
        df_p, abl_p, oos_p = run_panel(pname, df_meta, pmask, n_comp=n_c, run_gwas_mr=do_gwas, run_oos=do_oos, seed=42)
        dfs.append(df_p)
        all_abl.extend(abl_p)
        all_oos.extend(oos_p)

    df_all = pd.concat(dfs, ignore_index=True)
    df_abl = pd.DataFrame(all_abl)
    df_oos = pd.DataFrame(all_oos)

    df_all.to_csv(out_dir / "exp6_wholegenome_1kg_hgdp.csv", index=False)
    df_abl.to_csv(out_dir / "exp6_global_mincount_ablation.csv", index=False)
    df_oos.to_csv(out_dir / "exp6_oos_transfer.csv", index=False)

    make_exp6_figure(df_all, df_abl, out_dir / "exp6_wholegenome_1kg_hgdp.png")
    print(f"\nSaved unified Experiment 6 CSVs and Figure 4 to {out_dir}", flush=True)


def make_exp6_figure(df_all: pd.DataFrame, df_abl: pd.DataFrame, out_path: Path) -> None:
    """Generate Figure 4 directly from fixed, unmixed rows in exp6_wholegenome_1kg_hgdp.csv."""
    fig = plt.figure(figsize=(18.0, 11.2), dpi=150)
    gs = fig.add_gridspec(2, 3, hspace=0.40, wspace=0.38)

    methods_bar = [
        ("Common-SNP PCA", "#ff7f0e", "Common PCA"),
        ("Thinned Rare-SNP PCA (30x)", "#2ca02c", "Thinned 30x Rare"),
        ("HSK-k=20 (p>=0.5%)", "#6baed6", "HSK-k=20 (0.5%)"),
        ("HSK-0.10cM (p>=0.5%)", "#08519c", "HSK-0.10cM (0.5%)"),
        ("hapla-PCA (k=20)", "#d62728", "hapla-PCA"),
        ("hapla-HSM (Sharing)", "#9467bd", "hapla-HSM"),
        ("PBWT-IBD (>=0.5cM)", "#8c564b", "PBWT-IBD"),
    ]
    w = 0.82 / len(methods_bar)

    ax0 = fig.add_subplot(gs[0, 0])
    p_1kg = ["1KG_EUR", "1KG_EAS", "1KG_AFR", "1KG_GLOBAL_26"]
    x0 = np.arange(len(p_1kg))
    for i, (m, c, lab) in enumerate(methods_bar):
        vals = [df_all[(df_all["panel"] == p) & (df_all["method"] == m)]["pop_acc"].values[0] for p in p_1kg]
        ax0.bar(x0 + (i - (len(methods_bar) - 1) / 2.0) * w, vals, width=w * 0.9, color=c, label=lab, alpha=0.92)
    ax0.set_xticks(x0)
    ax0.set_xticklabels(["EUR\n(5)", "EAS\n(5)", "AFR\n(7)", "Global\n(26)"], fontsize=8.5, fontweight="bold")
    ax0.set_ylim(0.60, 1.02)
    ax0.set_ylabel("5-Fold Population Accuracy ↑")
    ax0.set_title("A. Whole-Genome 1000G (Fixed Setting: p≥0.5%)\nHSK vs. hapla vs. PBWT-IBD vs. Thinned Rare PCA", fontsize=9.6, fontweight="bold")
    ax0.legend(fontsize=6.8, loc="lower left", ncol=2)
    ax0.grid(axis="y", alpha=0.25)

    ax1 = fig.add_subplot(gs[0, 1])
    p_hgdp = ["HGDP_EURASIA", "HGDP_GLOBAL"]
    x1 = np.arange(len(p_hgdp))
    for i, (m, c, lab) in enumerate(methods_bar):
        vals = [df_all[(df_all["panel"] == p) & (df_all["method"] == m)]["pop_acc"].values[0] for p in p_hgdp]
        ax1.bar(x1 + (i - (len(methods_bar) - 1) / 2.0) * w, vals, width=w * 0.9, color=c, alpha=0.92)
    ax1.set_xticks(x1)
    ax1.set_xticklabels(["HGDP Eurasia\n(38 Pops, N=685)", "HGDP Global\n(47 Pops, N=768)"], fontsize=9, fontweight="bold")
    ax1.set_ylim(0.40, 0.95)
    ax1.set_ylabel("5-Fold Population Accuracy ↑")
    ax1.set_title("B. Whole-Genome HGDP Accuracy (Fixed Setting)\n(22 Autosomes, 30x SHAPEIT5 Phased)", fontsize=9.6, fontweight="bold")
    ax1.grid(axis="y", alpha=0.25)

    ax2 = fig.add_subplot(gs[0, 2])
    p_geo = ["1KG_EUR", "1KG_EAS", "1KG_GLOBAL_26", "HGDP_GLOBAL"]
    x2 = np.arange(len(p_geo))
    for i, (m, c, lab) in enumerate(methods_bar):
        vals = [df_all[(df_all["panel"] == p) & (df_all["method"] == m)]["median_km"].values[0] for p in p_geo]
        ax2.bar(x2 + (i - (len(methods_bar) - 1) / 2.0) * w, vals, width=w * 0.9, color=c, alpha=0.92)
    ax2.set_xticks(x2)
    ax2.set_xticklabels(["1KG EUR", "1KG EAS", "1KG-26", "HGDP-47"], fontsize=8.5, fontweight="bold")
    ax2.set_ylabel("Median Great-Circle Error (km) ↓")
    ax2.set_title("C. Continuous Geographic Error (Fixed Setting)\n(HSK Preserves Geography vs. Sharing Kernels)", fontsize=9.6, fontweight="bold")
    ax2.grid(axis="y", alpha=0.25)

    ax3 = fig.add_subplot(gs[1, 0])
    for (pan, meth), ls, col, lab in [
        (("1KG_GLOBAL_26", "HSK-k=20"), "-", "#08519c", "1KG-26 HSK-k=20"),
        (("1KG_GLOBAL_26", "HSK-0.10cM"), "--", "#6baed6", "1KG-26 HSK-0.10cM"),
        (("HGDP_GLOBAL", "HSK-0.10cM"), "-", "#006d2c", "HGDP-47 HSK-0.10cM"),
        (("HGDP_GLOBAL", "HSK-k=20"), "--", "#74c476", "HGDP-47 HSK-k=20"),
    ]:
        s = df_abl[(df_abl["panel"] == pan) & (df_abl["method"] == meth)]
        ax3.plot(s["min_hap_count"], s["pop_acc"], "o" + ls, color=col, lw=2.0, label=lab)
    hapla_1kg = df_all[(df_all["panel"] == "1KG_GLOBAL_26") & (df_all["method"] == "hapla-PCA (k=20)")]["pop_acc"].values[0]
    hapla_hgdp = df_all[(df_all["panel"] == "HGDP_GLOBAL") & (df_all["method"] == "hapla-PCA (k=20)")]["pop_acc"].values[0]
    ax3.axhline(hapla_1kg, color="#d62728", ls=":", lw=1.5, label=f"1KG-26 hapla-PCA ({hapla_1kg:.3f})")
    ax3.axhline(hapla_hgdp, color="#9467bd", ls=":", lw=1.5, label=f"HGDP-47 hapla-PCA ({hapla_hgdp:.3f})")
    ax3.set_xscale("log")
    ax3.set_xticks([2, 5, 10, 25])
    ax3.set_xticklabels(["2", "5", "10", "25"])
    ax3.set_xlabel("Minimum Haplotype Allele Count (min_hap_count)")
    ax3.set_ylabel("5-Fold Global Population Accuracy ↑")
    ax3.set_title("D. Global Haplotype Allele-Count Regularization\n(Exact Reproducible Sweep Across Copy Thresholds)", fontsize=9.6, fontweight="bold")
    ax3.legend(fontsize=7.2, loc="lower right")
    ax3.grid(alpha=0.25)

    ax4 = fig.add_subplot(gs[1, 1])
    mr_panels = ["1KG_EUR", "1KG_EAS", "HGDP_EURASIA"]
    xm = np.arange(len(mr_panels))
    mr_bar = methods_bar + [("Oracle Coords", "#333333", "Oracle Coords")]
    wm = 0.84 / len(mr_bar)
    for i, (m, c, lab) in enumerate(mr_bar):
        vals = [df_all[(df_all["panel"] == p) & (df_all["method"] == m)]["mr_score_fpr05"].values[0] for p in mr_panels]
        ax4.bar(xm + (i - (len(mr_bar) - 1) / 2.0) * wm, vals, width=wm * 0.9, color=c, alpha=0.92)
    ax4.axhline(0.05, color="black", ls="--", lw=1.2)
    ax4.set_xticks(xm)
    ax4.set_xticklabels(["1KG EUR\n(100 MR reps)", "1KG EAS\n(100 MR reps)", "HGDP Eurasia\n(100 MR reps)"], fontsize=8.5, fontweight="bold")
    ax4.set_ylabel("Calibrated Null MR Score-Test FPR ↓")
    ax4.set_title("E. Calibrated Null MR FPR (100 Reps/Panel)\n(Black Bar = Oracle Coords Control ~5%)", fontsize=9.6, fontweight="bold")
    ax4.grid(axis="y", alpha=0.25)

    ax5 = fig.add_subplot(gs[1, 2])
    sub_rt = df_all[df_all["panel"] == "1KG_GLOBAL_26"].set_index("method")
    rt_m = [m for m, _, _ in methods_bar]
    rt_c = [c for _, c, _ in methods_bar]
    rt_l = [lab for _, _, lab in methods_bar]
    rt_v = [sub_rt.loc[m, "runtime_s"] for m in rt_m]
    y_rt = np.arange(len(rt_m))
    ax5.barh(y_rt, rt_v, color=rt_c, alpha=0.92)
    ax5.set_yticks(y_rt)
    ax5.set_yticklabels(rt_l, fontsize=8.5)
    ax5.invert_yaxis()
    ax5.set_xlabel("Wall-Clock Runtime (seconds, 22 Autosomes) ↓")
    ax5.set_title("F. Whole-Genome Runtime (1KG N=2,496)\nPython HSK vs. Cython hapla vs. Numba PBWT", fontsize=9.6, fontweight="bold")
    ax5.grid(axis="x", alpha=0.25)

    fig.suptitle(
        "Experiment 6: Unified Fixed-Setting Whole-Genome (22 Autosomes) 1000 Genomes + HGDP Benchmark",
        fontsize=12.5,
        fontweight="bold",
        y=0.98,
    )
    plt.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    main()
