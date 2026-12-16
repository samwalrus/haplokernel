# `haplokernel`

**Structured Haplotype Spectrum Kernels (`HSK`) for Fine-Scale Population Structure and Confounding Control in GWAS and Mendelian Randomization**

[![Manuscript PDF](https://img.shields.io/badge/Manuscript-PDF-b31b1b.svg)](paper/manuscript.pdf)
[![Interactive Explorer](https://img.shields.io/badge/Website-Interactive%20Explorer-0f766e.svg)](https://samwalrus.github.io/haplokernel/)

`haplokernel` is the research codebase, reproducible benchmark suite, and reference Python implementation for:

> **Structured Haplotype Spectrum Kernels as Tunable Timescale Filters for Fine-Scale Population Structure and Confounding Control in GWAS and Mendelian Randomization**  
> Sam Neaves (2026, Second-Round Revision) — [Interactive Project Website](https://samwalrus.github.io/haplokernel/) | [Manuscript PDF](https://samwalrus.github.io/haplokernel/manuscript.pdf) | [Markdown Draft](paper/manuscript.md) | [LaTeX Source](paper/manuscript.tex)

---

## Core Idea in 30 Seconds

Standard GWAS and Mendelian Randomization (MR) adjust for population stratification using PCA on unphased common SNP dosages (`0/1/2`). Because common-SNP allele frequencies reflect **deep, ancient genetic drift**, common-SNP PCA misses **recent, fine-scale geographic structure**—leaving residual bias in GWAS, polygenic scores, and MR.

`haplokernel` treats each diploid individual as an unordered pair of phased haplotypes $\{h_i^1, h_i^2\}$ and computes a positive semidefinite (PSD) **Haplotype-Allele Spectrum Kernel (`HSK`)** across non-overlapping local windows (defined either by fixed SNP count $k$ or by genetic-map distance $\Delta\text{cM}$), generalizing regional haplotype GRMs (`SNHap-RHM`; Oppong et al., 2022) to scalable genome-wide spectral stratification:

1. **Exact reduction at $k=1$:** At window size $k = 1$, standardized `HSK-1` reduces identically to the standard VanRaden/Patterson SNP GRM for the same polymorphic biallelic markers with both alleles retained (max entrywise difference $2.18 \times 10^{-13}$).
2. **Tunable coalescent-timescale filter:** Expanding windows to $k = 20$ common SNPs or $\Delta\text{cM} = 0.10\text{--}0.20\,\text{cM}$ isolates recent recombination-clock shared ancestry—recovering **`97.7%` of the optimal time-truncated true ARG oracle** without ARG inference or whole-genome sequencing (WGS) rare variants.
3. **Biobank-scale near-linear time & memory:** Matrix-free implicit-centering sparse `HSK-SVD` never forms the $O(N^2)$ Gram matrix, scaling near-linearly at **$O(N^{1.04})$** (`N = 50,000` diploids in `18.8 s` for `rSVD(3)` and `26.4 s` for `rSVD(6)`, using `368.6 MiB` sparse CSR storage and `4.77 GiB` whole-process peak RSS including the `1.86 GiB` input array—nearly 4× below an `18.63 GiB` / `20.00 GB` dense Gram matrix alone).

---

## Key Benchmark Highlights (Uniform $\sqrt{\lambda}$ Scoring & Calibrated Null MR)

* **Coalescent timescale theory (`msprime`/`tskit`):** Non-overlapping `HSK-40` on common array SNPs ($\text{MAF} \ge 0.05$) achieves $R^2 = 0.733$ allele-weighted / `0.729` Oppong equal-window weighted ($\lambda_{\text{GC}} = 1.142$ / `1.137`) vs. `0.462` (`1.354`) for Common-SNP PCA, recovering **`97.7%`** of the optimal time-truncated true ARG oracle (`T <= 200`: $R^2 = 0.751$). At uniform 20-SNP stride under 5% switch error, `HSK-20` retains $R^2 = 0.686$ (vs. `0.515` `WMK-20`, `0.514` `WGH-20`).
* **Variable human recombination map (10 seeds, GRCh38 `chr22` hotspots & coldspots):** Genetic-map `HSK-0.20cM` ($R^2 = 0.826$, deme accuracy `66.5%`, $\lambda_{\text{GC}} = 1.038$, `29/500` = `5.8%` null MR FPR; `HSK-0.50cM` peaks at `67.7%` deme accuracy) significantly outperforms fixed `HSK-k=40` ($\Delta R^2 = +0.0128$, 95% CI $[+0.0026, +0.0230]$, 9/10 seeds) and equal-window `HSK-0.20cM` ($\Delta R^2 = +0.0083$, 95% CI $[+0.0046, +0.0120]$, 9/10 seeds), while slashing null MR FPR from `57.2%` (`Common-SNP PCA`) to `5.8%` (matching `Oracle Coords` `5.8%`). Comparison vs. `True ARG (T<=200)` ($\Delta R^2 = +0.0058$, 95% CI $[-0.0107, +0.0223]$, 5/10 seeds) remains open.
* **Multi-regime calibrated null MR (4 regimes × 3 seeds × 100 null MR reps, 100% valid):** Framed explicitly as a calibrated allele-score test of the causal null (`Oracle Coords` negative control mean FPR = `3.8%` across 1,200 tests; nonzero $\beta=0.30$ diagnostic documents expected Winner's-Curse attenuation in modest samples), `HSK-40` is competitive with WGS `Rare-SNP PCA` (within 0.8 pp on deme accuracy in all 4 regimes) and cuts null MR FPR from `35.0% -> 7.7%` (SteppingStone) and `20.0% -> 7.7%` (Islands), whereas tested non-linear embeddings of flat SNPs (`RBF-KPCA`, `Isomap`, `UMAP`, `Autoencoder`) fail to improve GWAS/MR calibration.
* **Whole-genome (all 22 autosomes) 1000 Genomes + HGDP ($N = 3{,}264$ unrelated; 292,898 common phased SNPs + 91,834 thinned 30× rare SNPs) vs. `hapla v1.1.0` & `PBWT-IBD` under uniform square-root eigenvalue scoring ($U\sqrt{\Lambda}$):**
  * **Task-dependent trade-offs (no single overall winner):** Pre-specified `HSK-0.10cM` and `HSK-0.20cM` ($p_{\min} \ge 0.5\%$) deliver large classification gains over `Common-SNP PCA`, `Thinned Rare-SNP PCA`, and `PBWT-IBD`, and match or exceed `hapla-PCA` (`1KG-EUR` `89.5%` / `932 km`; **`1KG-EUR excl. CEU`** `100.0%` / **`183 km`** vs. `237 km` SNP PCA and `392 km` `hapla-HSM`; `1KG-AFR` `97.6%` / `569 km`; **`HGDP-Eurasia`** **`88.3%` acc / `83.8%` Macro-F1** vs. `70.2%` SNP PCA). Conversely, `Common-SNP PCA` has lower person-out geographic error on `HGDP-Eurasia` (`395 km` vs. `443 km` `HSK-0.10cM`), adaptive `hapla-PCA` leads unique-coordinate whole-site holdouts on `HGDP-Eurasia` (`728 km` 5-fold / `739 km` LOGO), `HSK-0.10cM (equal-wt)` leads unique-coordinate whole-site holdouts on `HGDP-Global` (`859 km` / `800 km` LOGO), and `hapla-HSM` leads discrete accuracy on several panels (`91.4%` EUR, `94.4%` 1KG Global, `87.0%` HGDP Global vs. `86.5%` `HSK-0.20cM`) while distorting continuous geography (`2,092 km` EUR; `1,809 km` AFR; `1,833 km` site-out HGDP Global).
  * **Simulated latitude-confounded traits on real genotypes (100/100 valid per panel):** `Common-SNP PCA` (`5%–8%`) and displayed `HSK` settings (`2%–7%`) both match `Oracle Coords` (`3%–7%`), whereas `hapla-HSM` inflates GWAS/MR (`λ_GC = 1.247` / `18%` FPR in `1KG-EAS`; `λ_GC = 1.135` / `18%` FPR in `HGDP-Eurasia`) and `Thinned Rare-SNP PCA (30x)` collapses on `HGDP-Eurasia` (`82%` FPR).
  * **Strict training-only-MAF out-of-sample projection (`HSKProjector`):** Raw OOS projection favors `Common-SNP PCA` across all 6 panels primarily due to high-dimensional PCA shrinkage (`SD_te / SD_tr = 0.13–0.45` vs. `0.25–0.59` for SNP PCA) alongside `5.3%–10.0%` OOV dropout for `HSK-0.10cM` (vs. `25.3%–43.7%` for `HSK-k=20`), with variance rescaling recovering most of the gap (`80.5% / 1,013 km` EUR, `87.0% / 592 km` AFR, `81.6%` HGDP Eurasia).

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

### 1. Recommended: Genetic-Map (`cM`) Matrix-Free `HSK-SVD` (Joint Cohort Adjustment)

Pass a list of per-chromosome phased common-SNP arrays (each `uint8` of shape `(N, 2, M_chr)` in `{0, 1}`, filtered to $\text{MAF} \ge 0.05$) together with interpolated centiMorgan (`cM`) coordinates for each chromosome:

```python
import sys
sys.path.insert(0, "src")

from haplokernel.kernels import haplotype_spectrum_svd_multichrom

# hap_list: list of per-chromosome uint8 arrays, each shape (N_unrelated, 2, M_chr)
# cm_list:  list of per-chromosome float64 arrays, each shape (M_chr,) in centiMorgans
pcs, n_features = haplotype_spectrum_svd_multichrom(
    hap_list,
    n_components=10,
    cm_pos_list=cm_list,
    window_cm=0.10,               # 0.10–0.20 cM recommended
    step_cm=0.10,                 # non-overlapping windows
    standardize=True,             # inverse-frequency 1/sqrt(2p(1-p)) weighting (essential)
    min_hap_freq=0.005,           # universal >= 0.5% haplotype allele-frequency floor
    window_weighting="allele_count",  # or "equal" (Oppong et al. 2022 block weighting)
    solver="randomized",          # "lanczos" for machine-precision exactness (N <= ~5k)
    n_iter=6,                     # 6 power iterations recommended for high subspace fidelity
    seed=42,
)
# Drop `pcs` directly into standard OLS/LMM GWAS or MR regressions as ancestry covariates!
```

### 2. Without a Recombination Map: Fixed SNP-Count `HSK-k`

At standard genotyping-array density (~100–500 common SNPs/Mb), `window_size=20` with `min_hap_freq=0.005` is a strong default:

```python
pcs, n_features = haplotype_spectrum_svd_multichrom(
    hap_list,
    n_components=10,
    window_size=20,
    stride=20,
    standardize=True,
    min_hap_freq=0.005,
    solver="randomized",
    n_iter=6,
    seed=42,
)
```

### 3. Out-of-Sample Projection (`HSKProjector`)

For projecting new samples onto frozen training haplotype dictionaries and loadings with zero test leakage (inspecting `proj.last_oov_rate_` and applying shrinkage/variance correction when training $N$ is modest — see Caveat #4 below):

```python
from haplokernel.kernels import HSKProjector

proj = HSKProjector(
    n_components=10,
    window_cm=0.10,
    step_cm=0.10,
    min_hap_freq=0.005,
    n_iter=6,
    seed=42,
)
Z_train = proj.fit_transform(hap_list_train, cm_pos_list=cm_list)
Z_test = proj.transform(hap_list_test)
print(f"Test OOV haplotype rate: {proj.last_oov_rate_:.1%}")
```

### 4. Extracting Phased Common SNPs from VCF/BCF Files

Filter to unrelated individuals and biallelic phased common SNPs ($\text{MAF} \ge 0.05$) with `bcftools` (see [scripts/cache_hgdp1kg_22autosomes.py](scripts/cache_hgdp1kg_22autosomes.py) and [src/haplokernel/realdata.py](src/haplokernel/realdata.py)):

```bash
bcftools view -S unrelated_samples.txt -v snps -m2 -M2 -q 0.05:minor -Ou chr22.bcf \
  | bcftools query -f '%POS\t[%GT]\n'
```

---

## Important Caveats & Practical Guidelines

1. **Always apply a $\ge 0.5\%$ haplotype allele-frequency floor (`min_hap_freq=0.005`):**
   Retaining raw doubletons (`min_hap_count=2`) across diverse multi-continental cohorts gives extreme leverage to cryptic pairs and bottlenecked isolates under $1/\sqrt{2p(1-p)}$ scaling (degrading `1KG-Global` median error from `915 km` to `1,724 km` and `HGDP-Global` `HSK-0.10cM` from `84.9%`/`478 km` to `78.6%`/`1,271 km`).
2. **Phased haplotypes are required — watch the switch-error ceiling:**
   `HSK` relies on local phase (`0|1` vs `1|0`). Modern pipelines (SHAPEIT5, Eagle2, TOPMed, UK Biobank) have switch-error rates of `0.5%–1.0%`, where `HSK-10/20/40` show negligible loss. Under noisy phasing (`SER >= 5%`), avoid long windows (`k >= 40`) and prefer `k = 10–20` or `0.05–0.10 cM` (`HSK-20` retains $R^2 = 0.686$ at 5% SER).
3. **Prefer genetic-map (`cM`) windows over long fixed-$k$ windows when a recombination map is available:**
   Genetic-map `HSK-0.10/0.20cM` equalizes the recombination clock across hotspots and coldspots (`+0.0128` $R^2$ over `HSK-k=40` across 10 seeds; avoids `HSK-k=40` distortion in high-diversity African cohorts). `window_weighting="equal"` (Oppong et al., 2022) is promising for multi-continental unseen-site interpolation (`859 km` 5-fold / `800 km` LOGO on `HGDP-Global`), while adaptive `hapla-PCA` leads unseen-site interpolation on `HGDP-Eurasia` (`728 km`).
4. **Joint transductive cohort adjustment vs. small-reference out-of-sample projection:**
   `HSK` excels when computing ancestry PCs **jointly across a GWAS/MR cohort**. In strict training-only-MAF out-of-sample projection onto frozen small-reference loadings (`HSKProjector`), high-dimensional PCA spike shrinkage (`SD_te / SD_tr = 0.13–0.45`; Lee et al., 2010) and OOV dropout (`5.3%–10.0%` at `0.10 cM`, `25.3%–43.7%` at `k=20`) cause raw `HSK` projection to trail `Common-SNP PCA (OOS)` across all six panels (variance rescaling recovers most of the gap). For small external reference panels without refitting, apply shrinkage correction or prefer `Common-SNP PCA`.
5. **Filter close relatives and use linear spectral PCs (not UMAP/AE/HSM) as GWAS/MR covariates:**
   Remove first-/second-degree relatives before fitting PCs. Use linear spectral PCs of `HSK` (or `hapla-PCA`) in GWAS/MR regressions—not tested non-linear SNP embeddings (`UMAP`, `Autoencoder`, `Isomap`) or heavy-tailed sharing profiles (`hapla-HSM`, which inflated null MR FPR to `18%` on simulated latitude traits in `1KG-EAS` and `HGDP-Eurasia`).
6. **Implementation performance & solver choice:**
   Matrix-free SVD scales near-linearly at $O(N^{1.04})$ (`18.8 s` for `rSVD(3)` and `26.4 s` for `rSVD(6)`, `368.6 MiB` CSR, `4.77 GiB` whole-process peak RSS at $N=50{,}000$ on 20k SNPs). Use `solver="lanczos"` for machine-precision exactness on moderate cohorts ($N \le 5{,}000$ or weak spectral gaps) and `solver="randomized", n_iter=6` (`chr22` mean corr `0.9891`, min `0.946`) for large biobanks. Because the window bit-packer is pure Python/NumPy (`54–88 s` across all 22 autosomes at $N=2{,}496$ vs. `8–10 s` for Cython `hapla`), porting the encoder to C/Cython is recommended for 500k-sample whole-genome biobanks.

---

## Reproducing the Paper Experiments

```bash
# Phase 1: Coalescent Simulations (msprime / tskit)
.venv/bin/python experiments/exp1_timescale_and_bandwidth.py         # Figure 1: ARG timescale RV, equal-wt & WMK/WGH sweep
.venv/bin/python experiments/exp2_full_suite.py --wmk-alpha 15.0 --wgh-gamma 8.0 --seeds 42 101 202  # Figure 2
.venv/bin/python experiments/exp2_mr_nonzero_diagnostic.py           # Nonzero beta=0.30 Winner's-Curse MR diagnostic
.venv/bin/python experiments/exp5_cm_vs_k_variable_recomb.py         # Figure 3: 10-seed real chr22 map cM vs k vs PBWT-IBD

# Phase 2: Real Human Genomes & Scalability
.venv/bin/python experiments/exp4_scalability_benchmark.py           # Figure 6: Paired fidelity, O(N^1.04) & peak RSS

# Whole-Genome 22-Autosome HGDP + 1000 Genomes (gnomAD GRCh38 BCFs + Beagle maps)
.venv/bin/python scripts/cache_hgdp1kg_22autosomes.py
.venv/bin/python experiments/exp6_wholegenome_1kg_hgdp.py            # Figure 4 + Tables 2-5 (uniform sqrt(eig) + unique-site holdouts)
.venv/bin/python experiments/plot_geo_pc_maps.py                     # Figure 5 (Eurasia) + Supplementary Figure S1 (Europe + RGB)

# Rebuild interactive website data directly from results/*.csv
.venv/bin/python scripts/build_docs_data.py
```

---

## Repository Layout

```text
haplokernel/
├── docs/
│   ├── index.html                           # Self-contained interactive website (GitHub Pages /docs)
│   ├── data.js                              # Auto-generated JSON payload from results/*.csv
│   ├── manuscript.pdf                       # Compiled PDF copy for direct web viewing
│   └── assets/                              # Publication figures (including Fig 5 & Fig S1)
├── paper/
│   ├── manuscript.pdf                       # Publication-grade compiled LaTeX PDF (16 pages, incl. Fig S1)
│   ├── manuscript.tex                       # LaTeX source
│   └── manuscript.md                        # Markdown manuscript
├── src/haplokernel/
│   ├── kernels.py                           # HSK-k, HSK-cM, equal-wt, HSKProjector (with OOV tracking), WMK-k, WGH-k & matrix-free SVD
│   ├── pbwt.py                              # Numba-accelerated Durbin (2014) PBWT-IBD sharing matrix
│   ├── simulate.py                          # 4-regime msprime models & time-truncated tskit ARG eGRM
│   ├── embeddings.py                        # RBF-KPCA, Isomap, UMAP, bottleneck autoencoder baselines
│   ├── gwas_mr.py                           # Vectorized GWAS & calibrated Allele-Score / LD-pruned IVW MR
│   └── realdata.py                          # Fast bcftools VCF streaming loader
├── scripts/
│   ├── cache_hgdp1kg_22autosomes.py         # 22-autosome gnomAD HGDP+1KG streaming cache & BCF builder
│   └── build_docs_data.py                   # Generates docs/data.js directly from canonical results/*.csv
├── experiments/                             # Scripts reproducing all paper experiments
└── results/                                 # Canonical benchmark CSVs and high-DPI figures
```
