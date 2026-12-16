"""Fast bcftools-backed loader and caching for 1000 Genomes 30x phased VCF panels."""

from __future__ import annotations

import subprocess
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd


# Approximate geographic coordinates (lat, lon) of 1000 Genomes population sampling regions
POP_COORDS: Dict[str, Tuple[float, float]] = {
    # EUR
    "FIN": (60.17, 24.94),
    "GBR": (52.48, -1.89),
    "CEU": (51.00, 1.00),
    "IBS": (40.42, -3.70),
    "TSI": (43.77, 11.25),
    # EAS
    "CHB": (39.90, 116.40),
    "JPT": (35.68, 139.69),
    "CHS": (23.13, 113.26),
    "CDX": (22.01, 100.80),
    "KHV": (10.82, 106.63),
    # AFR
    "GWD": (13.45, -16.58),
    "MSL": (8.48, -13.23),
    "YRI": (7.38, 3.95),
    "ESN": (6.34, 5.62),
    "LWK": (-0.60, 34.77),
    "ACB": (13.19, -59.54),
    "ASW": (35.47, -97.52),
    # SAS
    "PJL": (31.55, 74.35),
    "GIH": (23.02, 72.57),
    "BEB": (23.81, 90.41),
    "ITU": (17.39, 78.49),
    "STU": (7.87, 80.77),
    # AMR
    "MXL": (19.43, -99.13),
    "PUR": (18.47, -66.11),
    "CLM": (6.24, -75.58),
    "PEL": (-12.05, -77.04),
}


@dataclass
class RealGenotypeDataset:
    """Cached multi-chromosome phased genotype dataset for 1000 Genomes."""

    samples: np.ndarray        # (N,) str
    pops: np.ndarray           # (N,) str (26 populations)
    super_pops: np.ndarray     # (N,) str (5 superpopulations)
    coords: np.ndarray         # (N, 2) float64 (lat, lon)
    common_haps: List[np.ndarray]   # list of (N, 2, M_c) uint8 per chromosome
    common_dosages: np.ndarray      # (N, M_common_total) uint8
    common_mafs: np.ndarray         # (M_common_total,) float64
    rare_dosages: np.ndarray        # (N, M_rare_total) uint8
    rare_mafs: np.ndarray           # (M_rare_total,) float64


def parse_1kg_vcfs_to_cache(
    vcf_paths: List[Path],
    panel_path: Path,
    cache_path: Path,
    common_thin: int = 4,
    rare_thin: int = 8,
    min_rare_maf: float = 0.002,
    common_maf: float = 0.05,
) -> Path:
    """Stream phased biallelic SNPs from 1000G 30x VCFs via bcftools into a compact .npz cache.

    Filters strictly to unrelated samples present in `panel_path` (2,504 individuals)
    and splits variants into array-density common phased haplotypes (MAF >= 0.05) and
    WGS rare variant dosages (0.002 <= MAF < 0.05).
    """
    panel = pd.read_csv(panel_path, sep="\t")
    panel = panel.set_index("sample")

    # Determine intersection of panel samples and VCF samples (preserving VCF order)
    hdr = subprocess.check_output(
        ["bcftools", "query", "-l", str(vcf_paths[0])], text=True
    ).splitlines()
    keep_samples = [s for s in hdr if s in panel.index]
    n_samples = len(keep_samples)
    print(f"Found {n_samples} unrelated panel samples in VCF.", flush=True)

    pops = panel.loc[keep_samples, "pop"].to_numpy(dtype=str)
    super_pops = panel.loc[keep_samples, "super_pop"].to_numpy(dtype=str)
    coords = np.array([POP_COORDS[p] for p in pops], dtype=np.float64)

    common_haps_per_chr: List[np.ndarray] = []
    rare_dosages_list: List[np.ndarray] = []

    with tempfile.NamedTemporaryFile("w", suffix=".txt", delete=False) as tf:
        for s in keep_samples:
            tf.write(s + "\n")
        sample_file = tf.name

    try:
        expected_gt_len = 3 * n_samples
        for chr_idx, vcf_path in enumerate(vcf_paths):
            print(f"Streaming {vcf_path.name} with bcftools...", flush=True)
            cmd = [
                "bcftools",
                "view",
                "--threads", "4",
                "-S", sample_file,
                "-v", "snps",
                "-m2", "-M2",
                "-q", f"{min_rare_maf}:minor",
                "-Ou",
                str(vcf_path),
            ]
            p_view = subprocess.Popen(cmd, stdout=subprocess.PIPE)
            p_query = subprocess.Popen(
                ["bcftools", "query", "-f", "[%GT]\n"],
                stdin=p_view.stdout,
                stdout=subprocess.PIPE,
                bufsize=1024 * 1024,
            )
            assert p_view.stdout is not None
            p_view.stdout.close()

            common_h0_rows = []
            common_h1_rows = []
            rare_d_rows = []
            c_seen = 0
            r_seen = 0
            skipped = 0

            assert p_query.stdout is not None
            for raw_line in p_query.stdout:
                line = raw_line.rstrip(b"\r\n")
                if len(line) != expected_gt_len:
                    skipped += 1
                    continue
                buf = np.frombuffer(line, dtype=np.uint8)
                # Verify all phased '|' (ASCII 124) and alleles in {'0','1'} (48, 49)
                sep = buf[1::3]
                if not np.all(sep == 124):
                    skipped += 1
                    continue
                a0 = buf[0::3]
                a1 = buf[2::3]
                if np.any((a0 < 48) | (a0 > 49) | (a1 < 48) | (a1 > 49)):
                    skipped += 1
                    continue
                h0 = a0 - 48
                h1 = a1 - 48
                ac = int(h0.sum()) + int(h1.sum())
                af = ac / (2.0 * n_samples)
                maf = min(af, 1.0 - af)

                if maf >= common_maf:
                    if c_seen % common_thin == 0:
                        common_h0_rows.append(h0.copy())
                        common_h1_rows.append(h1.copy())
                    c_seen += 1
                elif maf >= min_rare_maf:
                    if r_seen % rare_thin == 0:
                        rare_d_rows.append((h0 + h1).astype(np.uint8))
                    r_seen += 1

            p_query.wait()
            p_view.wait()

            # Stack into (N, 2, M_c)
            H0 = np.stack(common_h0_rows, axis=1)  # (N, M_c)
            H1 = np.stack(common_h1_rows, axis=1)  # (N, M_c)
            H_chr = np.stack([H0, H1], axis=1).astype(np.uint8)  # (N, 2, M_c)
            common_haps_per_chr.append(H_chr)

            R_chr = np.stack(rare_d_rows, axis=1).astype(np.uint8)  # (N, M_r)
            rare_dosages_list.append(R_chr)
            print(
                f"  {vcf_path.name}: retained {H_chr.shape[2]} common phased SNPs "
                f"(out of {c_seen}), {R_chr.shape[1]} rare SNPs (out of {r_seen}), skipped={skipped}",
                flush=True,
            )
    finally:
        Path(sample_file).unlink(missing_ok=True)

    save_dict = {
        "samples": np.array(keep_samples),
        "pops": pops,
        "super_pops": super_pops,
        "coords": coords,
        "n_chroms": np.array(len(common_haps_per_chr)),
        "rare_dosages": np.concatenate(rare_dosages_list, axis=1),
    }
    for i, H_chr in enumerate(common_haps_per_chr):
        save_dict[f"common_haps_{i}"] = H_chr

    np.savez_compressed(cache_path, **save_dict)
    print(f"Saved parsed 1000G cache to {cache_path}", flush=True)
    return cache_path


def load_1kg_cache(cache_path: Path) -> RealGenotypeDataset:
    """Load pre-parsed 1000 Genomes multi-chromosome cache."""
    z = np.load(cache_path, allow_pickle=False)
    n_chroms = int(z["n_chroms"])
    common_haps = [z[f"common_haps_{i}"] for i in range(n_chroms)]
    common_dosages = np.concatenate([H[:, 0, :] + H[:, 1, :] for H in common_haps], axis=1)
    af_c = common_dosages.mean(axis=0) / 2.0
    common_mafs = np.minimum(af_c, 1.0 - af_c)

    rare_dosages = z["rare_dosages"]
    af_r = rare_dosages.mean(axis=0) / 2.0
    rare_mafs = np.minimum(af_r, 1.0 - af_r)

    return RealGenotypeDataset(
        samples=z["samples"],
        pops=z["pops"],
        super_pops=z["super_pops"],
        coords=z["coords"],
        common_haps=common_haps,
        common_dosages=common_dosages,
        common_mafs=common_mafs,
        rare_dosages=rare_dosages,
        rare_mafs=rare_mafs,
    )
