"""Stream and cache all 22 autosomes of the harmonized gnomAD HGDP + 1000 Genomes GRCh38
SHAPEIT5-phased high-coverage WGS panel into:
  1. Compact per-chromosome .npz caches (array-density common phased haplotypes + exact bp/cM
     positions + 30x WGS rare SNP dosages).
  2. Compact per-chromosome filtered common-SNP .bcf files (exact same SNPs & samples)
     so `hapla` runs head-to-head on identical inputs.
"""

from __future__ import annotations

import os
import subprocess
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data" / "hgdp_1kg"
RAW_DIR = DATA_DIR / "raw_bcf"
BCF_OUT_DIR = DATA_DIR / "bcf_common"
CACHE_DIR = DATA_DIR / "cache"
MAP_DIR = ROOT / "data" / "maps" / "grch38" / "no_chr_in_chrom_field"


def prepare_metadata() -> tuple[pd.DataFrame, Path]:
    """Filter gnomad_meta_updated.tsv to high-quality unrelated HGDP + 1KG samples present in BCF."""
    meta_path = DATA_DIR / "gnomad_meta_updated.tsv"
    m = pd.read_csv(meta_path, sep="\t", low_memory=False)
    q = m[(m["high_quality"] == True) & (m["sample_filters.release_related"] == False)].copy()
    q = q.set_index("s")

    # Intersect with actual BCF sample order (using chr22 as reference)
    ref_bcf = RAW_DIR / "chr22.bcf"
    bcf_samples = subprocess.check_output(["bcftools", "query", "-l", str(ref_bcf)], text=True).splitlines()
    keep = [s for s in bcf_samples if s in q.index]

    df_keep = q.loc[keep, [
        "hgdp_tgp_meta.Project",
        "hgdp_tgp_meta.Population",
        "hgdp_tgp_meta.Genetic.region",
        "hgdp_tgp_meta.Latitude",
        "hgdp_tgp_meta.Longitude",
    ]].reset_index()
    df_keep.columns = ["sample", "project", "population", "region", "latitude", "longitude"]

    sample_file = DATA_DIR / "hq_unrelated_samples.txt"
    sample_file.write_text("\n".join(keep) + "\n")
    df_keep.to_csv(DATA_DIR / "hq_unrelated_metadata.csv", index=False)
    return df_keep, sample_file


def load_cm_map(chrom: int) -> tuple[np.ndarray, np.ndarray]:
    mp = MAP_DIR / f"plink.chr{chrom}.GRCh38.map"
    df = pd.read_csv(mp, sep=r"\s+", header=None, names=["chrom", "id", "cm", "bp"])
    df = df.sort_values("bp").drop_duplicates(subset="bp", keep="first")
    bp = df["bp"].to_numpy(dtype=np.float64)
    cm = np.maximum.accumulate(df["cm"].to_numpy(dtype=np.float64))
    return bp, cm


def process_chromosome(
    chrom: int,
    sample_file: str,
    n_samples: int,
    common_thin: int = 20,
    rare_thin: int = 120,
    common_maf: float = 0.05,
    min_rare_maf: float = 0.002,
    remove_raw_after: bool = True,
) -> dict:
    """Process one chromosome: extract thinned common haplotypes + rare dosages + filtered common BCF."""
    t0 = time.time()
    raw_bcf = RAW_DIR / f"chr{chrom}.bcf"
    npz_out = CACHE_DIR / f"chr{chrom}.npz"
    bcf_out = BCF_OUT_DIR / f"chr{chrom}.bcf"
    pos_file = CACHE_DIR / f"chr{chrom}_common_pos.tsv"

    if npz_out.exists() and bcf_out.exists():
        z = np.load(npz_out)
        return {
            "chrom": chrom,
            "n_common": int(z["common_bp"].size),
            "n_rare": int(z["rare_dosages"].shape[1]),
            "elapsed_s": 0.0,
            "cached": True,
        }

    bp_map, cm_map = load_cm_map(chrom)

    # Stream biallelic SNPs with MAF >= min_rare_maf for our exact unrelated sample subset
    p_view = subprocess.Popen(
        [
            "bcftools", "view",
            "--threads", "2",
            "-S", sample_file,
            "-v", "snps",
            "-m2", "-M2",
            "-q", f"{min_rare_maf}:minor",
            "-Ou",
            str(raw_bcf),
        ],
        stdout=subprocess.PIPE,
    )
    p_query = subprocess.Popen(
        ["bcftools", "query", "-f", "%CHROM\t%POS\t[%GT]\n"],
        stdin=p_view.stdout,
        stdout=subprocess.PIPE,
        bufsize=2 * 1024 * 1024,
    )
    assert p_view.stdout is not None
    p_view.stdout.close()

    expected_gt_len = 3 * n_samples
    common_h0 = []
    common_h1 = []
    common_bp = []
    common_chrom_str = None
    rare_d = []
    rare_bp = []

    c_seen = 0
    r_seen = 0
    assert p_query.stdout is not None
    for raw_line in p_query.stdout:
        parts = raw_line.rstrip(b"\r\n").split(b"\t")
        if len(parts) != 3:
            continue
        gt_bytes = parts[2]
        if len(gt_bytes) != expected_gt_len:
            continue
        buf = np.frombuffer(gt_bytes, dtype=np.uint8)
        if not np.all(buf[1::3] == 124):  # strictly phased '|'
            continue
        a0 = buf[0::3]
        a1 = buf[2::3]
        if np.any((a0 < 48) | (a0 > 49) | (a1 < 48) | (a1 > 49)):
            continue
        h0 = a0 - 48
        h1 = a1 - 48
        ac = int(h0.sum()) + int(h1.sum())
        af = ac / (2.0 * n_samples)
        maf = min(af, 1.0 - af)

        if maf >= common_maf:
            if c_seen % common_thin == 0:
                if common_chrom_str is None:
                    common_chrom_str = parts[0].decode("ascii")
                common_bp.append(int(parts[1]))
                common_h0.append(h0.copy())
                common_h1.append(h1.copy())
            c_seen += 1
        elif maf >= min_rare_maf:
            if r_seen % rare_thin == 0:
                rare_bp.append(int(parts[1]))
                rare_d.append((h0 + h1).astype(np.uint8))
            r_seen += 1

    p_query.wait()
    p_view.wait()

    H0 = np.stack(common_h0, axis=1)  # (N, M_c)
    H1 = np.stack(common_h1, axis=1)
    H_chr = np.stack([H0, H1], axis=1).astype(np.uint8)  # (N, 2, M_c)
    bp_arr = np.array(common_bp, dtype=np.int64)
    cm_arr = np.interp(bp_arr.astype(np.float64), bp_map, cm_map)

    R_chr = np.stack(rare_d, axis=1).astype(np.uint8) if rare_d else np.zeros((n_samples, 0), dtype=np.uint8)
    R_bp = np.array(rare_bp, dtype=np.int64)

    # Save bit-packed common haplotypes + rare dosages + exact bp/cM
    np.savez_compressed(
        npz_out,
        common_haps_packed=np.packbits(H_chr, axis=2),
        n_common=np.array(H_chr.shape[2], dtype=np.int64),
        common_bp=bp_arr,
        common_cm=cm_arr,
        rare_dosages=R_chr,
        rare_bp=R_bp,
    )

    # Write exact kept common SNP positions and build compact filtered BCF for hapla!
    assert common_chrom_str is not None
    with open(pos_file, "w") as pf:
        for bp_val in common_bp:
            pf.write(f"{common_chrom_str}\t{bp_val}\n")

    # Index raw_bcf if needed? No, -T (targets-file) streams without requiring an index!
    subprocess.run(
        [
            "bcftools", "view",
            "--threads", "2",
            "-S", sample_file,
            "-v", "snps",
            "-m2", "-M2",
            "-T", str(pos_file),
            "-Ob",
            "-o", str(bcf_out),
            str(raw_bcf),
        ],
        check=True,
    )
    subprocess.run(["bcftools", "index", "-f", str(bcf_out)], check=True)
    pos_file.unlink(missing_ok=True)

    if remove_raw_after:
        raw_bcf.unlink(missing_ok=True)

    return {
        "chrom": chrom,
        "n_common": int(bp_arr.size),
        "n_rare": int(R_chr.shape[1]),
        "c_total_seen": c_seen,
        "r_total_seen": r_seen,
        "elapsed_s": time.time() - t0,
        "cached": False,
    }


def main() -> None:
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    BCF_OUT_DIR.mkdir(parents=True, exist_ok=True)

    df_meta, sample_file = prepare_metadata()
    n_samples = len(df_meta)
    print(
        f"Metadata ready: N={n_samples} HQ unrelated "
        f"(1KG={(df_meta['project']=='1000 Genomes').sum()}, HGDP={(df_meta['project']=='HGDP').sum()})",
        flush=True,
    )

    # Process 4 chromosomes in parallel (keeping memory and CPU sweet-spotted)
    chroms = list(range(1, 23))
    t_all = time.time()
    results = []
    with ProcessPoolExecutor(max_workers=4) as ex:
        futs = {
            ex.submit(
                process_chromosome,
                c,
                str(sample_file),
                n_samples,
                20,   # ~1-in-20 common SNPs -> ~320,000 common SNPs across 22 autosomes (~110 SNPs/Mb)
                150,  # ~1-in-150 rare SNPs -> ~110,000 30x WGS rare SNPs across 22 autosomes
                0.05,
                0.002,
                True,  # free raw 1 GB BCF right after creating compact cache & filtered BCF
            ): c
            for c in chroms
        }
        for fut in as_completed(futs):
            res = fut.result()
            results.append(res)
            print(
                f"  chr{res['chrom']:2d}: {res['n_common']:6d} common SNPs, {res['n_rare']:5d} rare SNPs "
                f"({res['elapsed_s']:.1f}s)",
                flush=True,
            )

    tot_c = sum(r["n_common"] for r in results)
    tot_r = sum(r["n_rare"] for r in results)
    print(
        f"\nAll 22 autosomes cached in {time.time() - t_all:.1f}s: "
        f"total common phased SNPs = {tot_c:,}, total 30x rare SNPs = {tot_r:,}",
        flush=True,
    )


if __name__ == "__main__":
    main()
