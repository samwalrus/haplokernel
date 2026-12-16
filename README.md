# `haplokernel`

**Structured Haplotype Spectrum Kernels (`HSK`) for Fine-Scale Population Structure and Confounding Control in GWAS and Mendelian Randomization**

[![Manuscript PDF](https://img.shields.io/badge/Manuscript-PDF-b31b1b.svg)](paper/manuscript.pdf)
[![Interactive Explorer](https://img.shields.io/badge/Website-Interactive%20Explorer-0f766e.svg)](https://samwalrus.github.io/haplokernel/)

`haplokernel` is the research codebase, reproducible benchmark suite, and reference Python implementation for:

> **Structured Haplotype Spectrum Kernels as Tunable Timescale Filters for Fine-Scale Population Structure and Confounding Control in GWAS and Mendelian Randomization**  
> Sam Neaves (2026) — [Interactive Project Website](https://samwalrus.github.io/haplokernel/) | [Manuscript PDF](https://samwalrus.github.io/haplokernel/manuscript.pdf) | [Markdown Draft](paper/manuscript.md) | [LaTeX Source](paper/manuscript.tex)

*(To serve the interactive website on GitHub Pages, enable **Settings → Pages → Source: Deploy from a branch → Branch: `main`, Folder: `/docs`**.)*

---

## Core Idea in 30 Seconds

Standard GWAS and Mendelian Randomization (MR) adjust for population stratification using PCA on unphased common SNP dosages (`0/1/2`). Because common-SNP allele frequencies reflect **deep, ancient genetic drift**, common-SNP PCA misses **recent, fine-scale geographic structure**—leaving residual bias in GWAS, polygenic scores, and MR.

`haplokernel` treats each diploid individual as a **structured object**—an unordered pair of phased haplotypes $\{h_i^1, h_i^2\}$—and computes a strictly positive semi-definite (PSD) **Haplotype-Allele Spectrum Kernel (`HSK`)** across local genomic windows (defined either by fixed SNP count $k$ or by genetic-map distance $\Delta\text{cM}$):

1. **Exact reduction at $k=1$:** At window size $k = 1$, standardized `HSK-1` is mathematically identical to the standard VanRaden/Patterson SNP GRM ($r = 1.000000$).
2. **Tunable coalescent-timescale filter:** Expanding windows to $k = 20$ common SNPs or $\Delta\text{cM} = 0.10\text{--}0.20\,\text{cM}$ isolates recent recombination-clock shared ancestry—recovering **98% of the optimal time-truncated true ARG oracle** without ARG inference or whole-genome sequencing (WGS) rare variants.
3. **Biobank-scale linear time & memory:** Matrix-free implicit-centering sparse `HSK-SVD` never forms the $O(N^2)$ Gram matrix, scaling at **$O(N^{1.03})$** ($N = 50{,}000$ diploids in `23.4s` and `369 MB` RAM, 52× less memory than a dense Gram matrix).

---

## Key Benchmark Highlights

* **Coalescent timescale theory (`msprime`/`tskit`):** `HSK-40` on common array SNPs ($\text{MAF} \ge 0.05$) achieves $R^2 = 0.737$ ($\lambda_{\text{GC}} = 1.144$) vs. `0.462` (`1.356`) for Common-SNP PCA, matching 98% of the optimal time-truncated true ARG oracle (`T <= 200`: $R^2 = 0.751$).
* **Variable human recombination map (`chr22` hotspots & coldspots):** Genetic-map windowing (`HSK-0.20cM`, $R^2 = 0.837$, deme accuracy `66.2%`, $\lambda_{\text{GC}} = 1.031$) outperforms fixed-$k$ (`0.817`), Durbin's `PBWT-IBD` (`0.778`), WGS `Rare-SNP PCA` (`0.727`), and even the unweighted `True ARG (T<=200)` oracle (`0.821`).
* **Whole-genome (all 22 autosomes) 1000 Genomes + HGDP ($N = 3{,}264$ unrelated, 292,898 common phased SNPs) vs. `hapla 1.1.0` & `PBWT-IBD`:**
  * Within continents: `1KG-EUR` `91.1%` / lowest error **`899 km`** (`HSK-0.20cM`); `1KG-EAS` **`93.4%`** / lowest error **`284 km`**; `1KG-AFR` **`97.9%`** (beating `hapla-PCA` `94.6%` and `PBWT-IBD` `92.1%`); `HGDP-Eurasia` (38 pops) **`87.3%` accuracy / `83.3%` Macro-F1** (highest of all methods).
  * Multi-continental global (with $\ge 0.5\%$ haplotype allele-frequency floor): **`88.7%` accuracy & `915 km` median error on `1KG-Global-26`** (lowest global error of any method) and **`86.7%` accuracy (`492 km`; `459 km` at `mc=25`) on 47-pop `HGDP-Global`** (highest accuracy of any method).
  * GWAS & MR calibration: Near-nominal $\lambda_{\text{GC}} \approx 1.00$ and MR FPR `0–4.5%` across `1KG-EUR`, `1KG-EAS`, and `HGDP-Eurasia`, whereas non-linear embeddings of flat SNPs (`UMAP`, `Autoencoder`, `Isomap`), `30× Rare-SNP PCA`, and haplotype sharing profiles (`hapla-HSM`) frequently inflate GWAS/MR (`21–100%` MR FPR).

---

## Installation

Requires Python 3.9+ (Python 3.11+ if also running `hapla` competitor benchmarks) and `bcftools` for VCF/BCF ingestion.

```bash
git clone https://github.com/samwalrus/haplokernel.git
cd haplokernel

python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

To also run the `hapla v1.1.0` competitor benchmark in Experiment 6 (requires Python $\ge 3.11$):

```bash
python3.12 -m venv .venv_hapla
.venv_hapla/bin/pip install hapla
```

---

## How to Use `haplokernel`

### 1. Recommended: Genetic-Map (`cM`) Matrix-Free `HSK-SVD`

Pass a list of per-chromosome phased common-SNP arrays (each `uint8` of shape `(N, 2, M_chr)` in `{0, 1}`, filtered to $\text{MAF} \ge 0.05$) together with interpolated centiMorgan (`cM`) coordinates for each chromosome:

```python
import sys
sys.path.insert(0, "src")

import numpy as np
from haplokernel.kernels import haplotype_spectrum_svd_multichrom

# hap_list: list of per-chromosome uint8 arrays, each shape (N_individuals, 2, M_chr)
# cm_list:  list of per-chromosome float64 arrays, each shape (M_chr,) in centiMorgans
n_ind = hap_list[0].shape[0]

# Universal >=0.5% haplotype frequency floor (essential on multi-continental cohorts)
min_hap_count = max(2, int(round(0.01 * n_ind)))  # 0.005 * 2N

pcs, n_features = haplotype_spectrum_svd_multichrom(
    hap_list,
    n_components=10,
    cm_pos_list=cm_list,
    window_cm=0.10,          # 0.10–0.20 cM recommended
    step_cm=0.10,            # non-overlapping windows (fast); use 0.05 for 50% overlap
    standardize=True,        # inverse-frequency 1/sqrt(2p(1-p)) weighting (crucial!)
    min_hap_count=min_hap_count,
    solver="randomized",     # "lanczos" for machine-precision exactness (N <= ~5k)
    n_iter=6,
    seed=42,
)
# Drop `pcs` directly into standard OLS/LMM GWAS or MR regressions as ancestry covariates!
```

### 2. Without a Recombination Map: Fixed SNP-Count `HSK-k`

At standard genotyping-array density (~100–500 common SNPs/Mb), `window_size=20` is a strong default:

```python
pcs, n_features = haplotype_spectrum_svd_multichrom(
    hap_list,
    n_components=10,
    window_size=20,
    stride=20,
    standardize=True,
    min_hap_count=max(2, int(round(0.01 * n_ind))),
    solver="randomized",
    n_iter=6,
    seed=42,
)
```

### 3. Single-Chromosome Matrix-Free Helper

```python
from haplokernel.kernels import haplotype_spectrum_svd_matrix_free

# H_chr: uint8 array of shape (N, 2, M_common)
pcs, n_features = haplotype_spectrum_svd_matrix_free(
    H_chr,
    window_size=20,
    stride=20,
    n_components=10,
    standardize=True,
    min_hap_count=max(2, int(round(0.01 * H_chr.shape[0]))),
    solver="randomized",
)
```

### 4. Extracting Phased Common SNPs from VCF/BCF Files

Filter to unrelated individuals, biallelic phased SNPs ($\text{MAF} \ge 0.05$), and convert with `bcftools` (see [scripts/cache_hgdp1kg_22autosomes.py](scripts/cache_hgdp1kg_22autosomes.py) and [src/haplokernel/realdata.py](src/haplokernel/realdata.py) for complete streaming parsers with GRCh38 Beagle map interpolation):

```bash
bcftools view -S unrelated_samples.txt -v snps -m2 -M2 -q 0.05:minor -Ou chr22.bcf \
  | bcftools query -f '%POS\t[%GT]\n'
```

---

## Important Caveats & Practical Guidelines

Please keep these empirically validated caveats in mind before using `HSK` on a new cohort:

1. **Phased haplotypes are required — watch the phasing switch-error ceiling:**
   `HSK` relies on local phase (`0|1` vs `1|0`). Modern imputation/phasing pipelines (SHAPEIT5, Eagle2, TOPMed, UK Biobank) typically have switch-error rates (SER) of `0.5%–1.0%` per heterozygous site, where `HSK-10`, `HSK-20`, and `HSK-0.10/0.20cM` show virtually zero degradation. If your cohort has poor phasing (`SER >= 5%`), avoid long windows (`k >= 40`)—prefer `k = 10–20` or `0.05–0.10 cM`.
2. **Always apply a haplotype allele-frequency floor on multi-continental cohorts:**
   With `min_hap_count = 2` (retaining rare doubleton haplotypes), inverse-frequency standardization $1/\sqrt{2p(1-p)}$ assigns extreme leverage to cryptic pairs and bottlenecked isolates in diverse global datasets (dropping `1KG-Global-26` accuracy from `88.7%` to `75.7%`). Setting a **$\ge 0.5\%$ haplotype allele-frequency floor** (`min_hap_count = max(2, int(0.01 * N))`) resolves this cleanly across both 1000 Genomes and HGDP.
3. **Prefer genetic-map (`cM`) windowing over long fixed-$k$ windows when a recombination map is available:**
   Across recombination hotspots (especially in high-diversity African cohorts), long fixed SNP windows (`HSK-k=40`) span erratic genetic lengths and can distort continuous geography (`1,960 km` in `1KG-AFR`, vs. `669 km` for `HSK-0.20cM`). Always interpolate a genetic map (e.g., GRCh38/GRCh37 Beagle maps) and never allow windows to cross chromosome boundaries.
4. **Filter close relatives before computing PCs:**
   Just like standard SNP PCA and IBD methods, first-/second-degree relatives share long haplotypes and will hijack top `HSK` PCs. Run `HSK` on unrelated individuals first and project relatives onto the resulting loadings if needed.
5. **Use linear spectral PCs of `HSK`—not UMAP, autoencoders, or raw sharing profiles—as GWAS/MR covariates:**
   Non-linear embeddings (`UMAP`, `Isomap`, `Autoencoder`) and heavy-tailed sharing matrices (`hapla-HSM`) often produce visually sharp clusters yet distort linear environmental gradients and inflate null MR false-positive rates (`21%–100%`). Use `UMAP(HSK)` for **visualization**, and linear spectral PCs of `HSK` (or `hapla-PCA`) for **regression adjustment**.
6. **Implementation performance note:**
   The current window encoder in `src/haplokernel/kernels.py` is pure Python/NumPy (`~5–10s` per continental 22-autosome cohort; `23.4s` for $N=50{,}000$ on 20k SNPs). For multi-hundred-thousand-sample whole-genome biobanks, use `solver="randomized"` (`n_iter=6–8`), non-overlapping windows (`step_cm=window_cm`), and consider compiling the window bit-packer to Cython/C (which gives C-speed runtimes comparable to `hapla`).

---

## Reproducing the Paper Experiments

```bash
# Phase 1: Coalescent Simulations (msprime / tskit)
.venv/bin/python experiments/mvp_benchmark.py                        # MVP + phasing switch-error ablation
.venv/bin/python experiments/exp1_timescale_and_bandwidth.py         # Figure 1: ARG timescale RV & WMK/WGH sweep
.venv/bin/python experiments/exp2_full_suite.py --wmk-alpha 15.0 --wgh-gamma 8.0 --seeds 42 101 202  # Figure 2
.venv/bin/python experiments/exp5_cm_vs_k_variable_recomb.py         # Figure 3: Real chr22 map cM vs k vs PBWT-IBD

# Phase 2: Real Human Genomes & Scalability
.venv/bin/python experiments/exp3_1000g_real_data.py                 # 1000G Phase 3 chr21+22 proof of concept
.venv/bin/python experiments/exp4_scalability_benchmark.py           # Figure 5: Matrix-free scaling to N=50,000

# Whole-Genome 22-Autosome HGDP + 1000 Genomes (requires downloading gnomAD GRCh38 BCFs + Beagle maps)
.venv/bin/python scripts/cache_hgdp1kg_22autosomes.py
.venv/bin/python experiments/exp6_wholegenome_1kg_hgdp.py            # Figure 4: 22-autosome vs hapla & PBWT-IBD
```

---

## Repository Layout

```text
haplokernel/
├── docs/
│   ├── index.html                           # Self-contained interactive website (GitHub Pages /docs)
│   ├── manuscript.pdf                       # Compiled PDF copy for direct web viewing
│   ├── research_plan.md                     # Initial research specification
│   └── assets/                              # Publication figures served by the website
├── paper/
│   ├── manuscript.pdf                       # Publication-grade compiled LaTeX PDF
│   ├── manuscript.tex                       # LaTeX source
│   └── manuscript.md                        # Markdown manuscript
├── src/haplokernel/
│   ├── kernels.py                           # HSK-k, HSK-cM, MS-HSK, WMK-k, WGH-k & matrix-free HSK-SVD
│   ├── pbwt.py                              # Numba-accelerated Durbin (2014) PBWT-IBD sharing matrix
│   ├── simulate.py                          # 4-regime msprime models & time-truncated tskit ARG eGRM
│   ├── embeddings.py                        # RBF-KPCA, Isomap, UMAP, bottleneck autoencoder baselines
│   ├── gwas_mr.py                           # Vectorized GWAS & two-sample MR confounding framework
│   └── realdata.py                          # Fast bcftools VCF streaming loader
├── scripts/
│   └── cache_hgdp1kg_22autosomes.py         # 22-autosome gnomAD HGDP+1KG streaming cache & BCF builder
├── experiments/                             # Scripts reproducing all 6 paper experiments
└── results/                                 # Complete benchmark CSVs and high-DPI figures
```
