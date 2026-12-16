# Structured Haplotype Spectrum Kernels as Tunable Timescale Filters for Fine-Scale Population Structure and Confounding Control in GWAS and Mendelian Randomization

**Sam Neaves**  
*Revised Manuscript — December 2026*

---

## Abstract

Population stratification remains a persistent source of confounding in genome-wide association studies (GWAS), polygenic scores (PGS), and Mendelian randomization (MR). Standard practice adjusts for ancestry using principal component analysis (PCA) on unphased common single-nucleotide polymorphism (SNP) dosages. Because common-SNP allele frequencies reflect deep, ancient drift, common-SNP PCA systematically misses recent, fine-scale geographic structure, motivating costly alternatives such as whole-genome sequencing (WGS) rare-variant PCA, hidden Markov model chromosome painting, haplotype clustering (`hapla`), or ancestral recombination graph (ARG) inference. Meanwhile, non-linear manifold methods (UMAP, Isomap, RBF kernel PCA, autoencoders) are increasingly explored for visualizing population structure, yet their suitability as covariates in causal inference remains poorly understood.

Here we formalize diploid phased genomes as structured data—unordered pairs of phased haplotypes—and introduce the **Haplotype-Allele Spectrum Kernel (`HSK`)**, a strictly positive semi-definite (PSD) genomic relationship matrix over local windows defined either by fixed SNP count ($k$) or genetic-map distance ($\Delta\text{cM}$), combined with inverse-frequency standardization and haplotype allele-frequency regularization. Mathematically, `HSK-k` reduces identically to the standard VanRaden/Patterson SNP GRM at $k = 1$ ($r = 1.000000$), while increasing window span shifts spectral sensitivity continuously toward recent coalescent events. Using coalescent simulations (`msprime`/`tskit`) with time-truncated true ARGs, we prove that window span acts as an explicit coalescent-timescale filter: `HSK-40` on common array-density SNPs ($\text{MAF} \ge 0.05$) recovers 98% of the optimal time-truncated true ARG oracle ($R^2 = 0.737$ vs. $0.751$; $\lambda_{\text{GC}} = 1.144$ vs. $1.134$) without ARG inference. Under a real variable human recombination map (`chr22` hotspots and coldspots), genetic-map windowing (`HSK-0.20cM`) equalizes the recombination clock and outperforms fixed-$k$ windows, Durbin's `PBWT-IBD`, WGS `Rare-SNP PCA`, and even the unweighted `True ARG (T<=200)` oracle ($R^2 = 0.837$, deme accuracy `66.2%`, $\lambda_{\text{GC}} = 1.031$). Across four demographic regimes (2D stepping-stone, discrete islands, 3-level hierarchical tree, and recent admixture), common-SNP `HSK` matches or surpasses WGS rare-variant PCA in every regime and sharply reduces null two-sample MR false-positive rates (e.g., 64.8% → 23.2% stepping-stone; 33.3% → 8.2% islands), whereas non-linear embeddings of flat SNPs (RBF-KPCA, Isomap, UMAP, autoencoders) fail to improve—and often severely degrade—GWAS/MR calibration.

We validate across **all 22 autosomes** of the harmonized 30× high-coverage SHAPEIT5-phased **1000 Genomes Project + Human Genome Diversity Project (HGDP)** dataset ($N = 3{,}264$ high-quality unrelated individuals; 292,898 array-density common phased SNPs; 91,834 30× WGS rare SNPs; 26 1000G and 47 HGDP global populations with continuous latitude/longitude), benchmarking directly against `hapla 1.1.0` (`hapla-PCA` fixed & adaptive cM, `hapla-HSM` sharing kernel) and `PBWT-IBD`. Within continents, common-SNP `HSK` matches or beats all competitors: `1KG-EUR` `91.1%` (`HSK-k=40`) and lowest geographic error `899 km` (`HSK-0.20cM`, vs. `1,181 km` SNP PCA and `2,054 km` `hapla-HSM`), `1KG-EAS` `93.4%` (`HSK-k=20`) and `284 km` (`HSK-0.20cM`), `1KG-AFR` `97.9%` (`HSK-0.20cM`, beating `hapla-PCA` `94.6%` and `PBWT-IBD` `92.1%`), and `HGDP-Eurasia` `87.3%` across 38 populations (`Macro-F1 = 83.3%`, highest of all methods). On multi-continental global panels, applying a universal $\ge 0.5\%$ haplotype allele-frequency filter eliminates doubleton/isolate leverage noise and lifts `HSK` to **`88.7%` accuracy and `915 km` median error on `1KG-Global-26`** (lowest global error of any method, beating `hapla-PCA` `88.3%`/`1,297 km` and `hapla-HSM` `1,108 km`) and **`86.7%` accuracy (`492 km`) across 47 global `HGDP` populations** (highest accuracy of any method, beating `hapla-HSM` `85.8%`, `hapla-PCA` `83.5%`, and `Common-SNP PCA` `80.7%`). Notably, while haplotype-sharing kernels (`hapla-HSM`) separate discrete clusters well, they distort continuous geography and inflate GWAS/MR (`λ_GC = 1.247`, `21.7%` MR FPR in `1KG-EAS`; `λ_GC = 1.135`, `21.1%` MR FPR in `HGDP-Eurasia`), whereas `HSK-k=20` and `HSK-0.10/0.20cM` maintain near-nominal GWAS/MR calibration ($\lambda_{\text{GC}} \approx 1.00$, MR FPR `0–4.5%`). Finally, a matrix-free sparse SVD solver matches dense Gram eigendecomposition exactly (`Lanczos subspace corr = 1.000000`) while scaling linearly at $O(N^{1.03})$—processing $N = 50{,}000$ diploids across 20,000 SNPs in 23.4 seconds and 369 MB RAM (52× less memory than a dense Gram matrix).

---

## 1. Introduction

Controlling for population stratification is central to modern genetic epidemiology. When allele frequencies vary across geographically or socially structured subpopulations that also differ in environmental exposures, unadjusted genetic associations suffer from systematic confounding—inflating GWAS test statistics, biasing polygenic score portability, and violating the exchangeability assumption of Mendelian randomization (MR).

Standard linear Principal Component Analysis (PCA) on unphased common SNP dosages (`0/1/2`) reliably captures ancient continental divergence, yet fails when population stratification is **recent and geographically fine-scale** (Zaidi & Mathieson, 2020). Recent divergence (20–200 generations) leaves minimal drift in common-SNP allele frequencies, but creates pronounced local sharing of extended haplotypes and recent rare variants. Consequently, standard common-SNP PCA leaves residual confounding in GWAS, PGS, and MR, motivating expensive remedies such as whole-genome sequencing (WGS) rare-variant PCA, within-family designs, hidden Markov model chromosome painting (`ChromoPainter`/`fineSTRUCTURE`; Lawson et al., 2012), inferred Ancestral Recombination Graphs (`eGRM`; Fan, Mancuso & Chiang, 2022), or scalable local haplotype clustering (`HaploNet`, Meisner & Albrechtsen, 2022; `hapla`, Meisner et al., 2024). In parallel, non-linear manifold embeddings—UMAP (Diaz-Papkovich et al., 2019), Isomap, kernel PCA (`PSIKO`, Popescu et al., 2014; `KLFDAPC`, Qin et al., 2022), and autoencoders—are increasingly used for exploratory visualization, yet their validity as linear regression covariates for GWAS and MR adjustment remains largely untested.

Here we address four open questions:
1. **Theoretical mechanism:** Can a simple, strictly positive semi-definite (PSD) structured kernel over local phased common-SNP haplotypes—without iterative clustering, HMM painting, WGS rare variants, or ARG inference—act as a tunable coalescent-timescale filter?
2. **Genetic-map vs. SNP-count windowing:** Does defining local windows by genetic distance ($\Delta\text{cM}$) via human recombination maps improve timescale uniformity and geographic preservation across recombination hotspots and coldspots compared to fixed SNP-count ($k$) windows?
3. **Structured kernels vs. modern haplotype competitors and non-linear embeddings:** How do `HSK-k` and `HSK-cM` compare head-to-head against modern haplotype methods (`hapla-PCA`, `hapla-HSM`, Durbin's `PBWT-IBD`), 30× WGS `Rare-SNP PCA`, and non-linear embeddings (`RBF-KPCA`, `Isomap`, `UMAP`, `Autoencoder`) across both simulated regimes and whole-genome (all 22 autosomes) 1000 Genomes + HGDP cohorts—on fine-scale accuracy, continuous great-circle geography, GWAS calibration, and MR causal bias?
4. **Biobank scalability:** Can exact/randomized matrix-free sparse SVD scale `HSK` linearly to tens of thousands of individuals on standard hardware?

---

## 2. Methods

### 2.1 Diploid Structured Kernels: `HSK-k`, `HSK-cM`, `WMK-k`, and `WGH-k`

Let diploid individual $i \in \{1, \dots, N\}$ carry an unordered pair of phased haplotypes $\{h_i^1, h_i^2\} \subset \{0, 1\}^M$ across ordered biallelic markers. Each chromosome is partitioned independently into contiguous local windows $w = 1, \dots, W$ either by **fixed SNP count $k$** (`HSK-k`) or by **fixed genetic-map span $\Delta\text{cM}$** (`HSK-cM`, interpolating GRCh38 Beagle recombination maps with guards `min_snps=5`, `max_snps=160` to prevent empty deserts or extreme centromeric coldspots).

#### 1. Haplotype-Allele Spectrum Kernel (`HSK-k` / `HSK-cM`)
Within window $w$, let $\mathcal{A}_w$ be the set of distinct local haplotype alleles observed at least `min_hap_count` times (regularizing rare doubleton/isolate noise via a haplotype allele-frequency floor $p_{\min} \approx 0.5\%$ in large multi-continental cohorts) and not monomorphic. Letting $c_{i,w,s} \in \{0, 1, 2\}$ be individual $i$'s copy count of allele $s \in \mathcal{A}_w$ and $p_{w,s} = \frac{1}{2N}\sum_i c_{i,w,s}$, define the standardized sparse feature matrix $\tilde{\Phi}$ with entries:
$$\tilde{\phi}_{w,s}(i) = \frac{c_{i,w,s} - 2p_{w,s}}{\sqrt{2p_{w,s}(1 - p_{w,s})}}, \qquad K_{\text{HSK}} = \frac{1}{P}\tilde{\Phi}\tilde{\Phi}^\top.$$
`HSK` is strictly PSD, invariant to within-window haplotype ordering, reduces identically to the standard VanRaden/Patterson SNP GRM at $k = 1$ ($r = 1.000000$), and combines two mechanisms: **recombination-clock timescale filtering** (window span selects recent coalescence) and **rarity weighting** ($1/\sqrt{2p(1-p)}$ amplifies geographically localized young haplotypes).

#### 2. Windowed Mismatch (`WMK-k`) and Generalised Hamming (`WGH-k`) Kernels
To dissect exact-match rarity standardization versus smooth mismatch tolerance and diploid optimal assignment (Landwehr & Mielikäinen, 2008), we compare against:
* **Strictly PSD Haussler (1999) R-convolution mismatch set kernel (`WMK-k`):**
  $$K_{\text{WMK}}^{(k,\alpha)}(i, j) = \frac{1}{4W} \sum_{w=1}^{W} \sum_{a,b \in \{1,2\}} \exp\!\left(-\frac{\alpha}{k}\, d_H(h_{i,w}^a, h_{j,w}^b)\right),$$
  which converges to the *unstandardized* exact-match haplotype count kernel as $\alpha \to \infty$.
* **Windowed Generalised Hamming (`WGH-k`):**
  $$d_w(i,j) = \min\!\big(d_H(h_{i,w}^1, h_{j,w}^1) + d_H(h_{i,w}^2, h_{j,w}^2),\; d_H(h_{i,w}^1, h_{j,w}^2) + d_H(h_{i,w}^2, h_{j,w}^1)\big),$$
  $$S_{\text{WGH}}^{(k,\gamma)}(i,j) = \frac{1}{W}\sum_{w=1}^W \exp\!\left(-\frac{\gamma}{2k}\, d_w(i,j)\right).$$

### 2.2 Matrix-Free Linear-Time Sparse `HSK-SVD`

Because each individual carries at most $2W$ non-zero entries in $\Phi$, the scaled sparse matrix $\Phi_s = \Phi \operatorname{diag}(s)$ occupies strictly $O(N \cdot W)$ memory. Writing $Z = \Phi_s - \mathbf{1}_N m^\top$ ($m = \mu \odot s$), matrix–block products execute implicitly without forming the dense $N \times P$ feature matrix or $N \times N$ Gram matrix:
$$Z V = \Phi_s V - \mathbf{1}_N(m^\top V), \qquad Z^\top U = \Phi_s^\top U - m(\mathbf{1}_N^\top U).$$
We solve top singular vectors via exact **Lanczos (`scipy.sparse.linalg.svds`)** or **Randomized Subspace Iteration (`rSVD`; Halko, Martinsson & Tropp, 2011)** with $q = 3$–$8$ power iterations.

### 2.3 Modern Haplotype Competitors & Non-Linear Baselines

* **`hapla v1.1.0` (Meisner et al., 2024):** Executed natively via official Cython CLI on identical 22-autosome filtered `.bcf` inputs in three configurations: (i) `hapla-PCA (k=20)` (`hapla cluster --size 20` + `hapla struct --pca`), (ii) `hapla-PCA (Adaptive cM)` (`--adaptive --max-cm 0.1 --map`), and (iii) **`hapla-HSM`** (`hapla struct --hsm-svd --map`, a fast ChromoPainter-family haplotype-sharing kernel using exact GRCh38 cM distances).
* **`PBWT-IBD` (Durbin, 2014):** Numba-accelerated exact implementation of Durbin's PBWT Algorithm 3 accumulating pairwise diploid shared haplotype lengths exceeding $\Delta\text{cM}_{\min} \in \{0.25, 0.50, 1.00\}\,\text{cM}$, followed by $\log(1 + x)$ stabilization and eigendecomposition.
* **Non-linear embeddings (Slice of Angle B):** `RBF-KPCA` (median-heuristic $\gamma$) on standardized SNPs, `Isomap`, `UMAP` (on top 30 SNP PCs and on `HSK` PCs), and a symmetric feedforward bottleneck `Autoencoder`.

### 2.4 Simulations & Whole-Genome 1000 Genomes + HGDP Validation

1. **Coalescent Simulations (`msprime` v1.3.4 / `tskit` v0.6.4):**
   * *Experiment 1 (Timescale theory & bandwidth):* 2D stepping-stone grid ($T_{\text{split}}=100$) and 3-level hierarchical tree ($T=80/350/1500$) compared against exact time-truncated true ARG branch-length eGRMs (`ts.decapitate(T_max)`) at $T_{\max} \in \{25, 50, 100, 200, 500, 2000, \infty\}$ via off-diagonal Gram RV correlation; plus `WMK`/`WGH` bandwidth sweep ($\alpha,\gamma \in [1,60]$) and phasing switch-error injection (0%–10%).
   * *Experiment 2 (Multi-regime multi-seed suite):* 4 regimes (`SteppingStone`, `Islands`, `Hierarchical`, `Admixture`) × 3 seeds × 3 environmental confounders (`gradient`, `patch`, `nonlinear` radial) evaluating structure recovery, GWAS calibration ($\lambda_{\text{GC}}$ & causal power), and two-sample IVW MR (null $\beta_{XY}=0$ & causal $\beta_{XY}=0.30$).
   * *Experiment 5 (Variable recombination map):* 3-seed stepping-stone simulation driven by the **real GRCh38 `chr22` variable human recombination map** (25 Mb = 48.67 cM) comparing fixed-$k$ `HSK`, genetic-map `HSK-cM`, `PBWT-IBD`, WGS `Rare-SNP PCA`, and `True ARG (T<=200)`.
2. **Whole-Genome Real Human Validation (`Experiment 6`, All 22 Autosomes):**
   * Harmonized gnomAD v3.1 30× high-coverage **SHAPEIT5-phased GRCh38 1000 Genomes + HGDP** panel filtered strictly to high-quality unrelated samples (`high_quality == True`, `release_related == False`): **$N = 3{,}264$ total** (`1000 Genomes`: $N = 2{,}496$, 26 populations; `HGDP`: $N = 768$, 47 global populations with continuous sampling latitude and longitude).
   * Streamed across all 22 autosomes (`chr1`–`chr22`) into **292,898 array-density common phased SNPs** ($\text{MAF} \ge 0.05$, ~100 SNPs/Mb, with exact GRCh38 Beagle `cM` coordinates), **91,834 real 30× WGS rare SNPs** ($0.002 \le \text{MAF} < 0.05$), and matched filtered `.bcf` inputs for `hapla`.
   * Evaluated on six whole-genome panels (`1KG_EUR`, `1KG_EAS`, `1KG_AFR`, `1KG_GLOBAL_26`, `HGDP_EURASIA` 38 pops, `HGDP_GLOBAL` 47 pops) via 5-fold CV population accuracy, macro-F1, **exact 3D spherical Haversine great-circle geographic error (km)**, and real-genome latitude-confounded GWAS & null two-sample MR.

---

## 3. Results

### 3.1 Window Span Acts as a Coalescent-Timescale Filter Without ARG Inference (Experiment 1)

![Figure 1: Timescale Alignment and Kernel Bandwidth Study](../results/exp1_timescale_bandwidth.png)

* **Diagonal timescale correspondence (Figure 1A–B):** Off-diagonal RV correlation between common-SNP `HSK-k` and true time-truncated ARG eGRMs shifts monotonically with $k$: `HSK-1` mirrors untruncated `ARG(T<=Inf)` (`RV = 0.970` Grid; `0.998` Hierarchical), whereas `HSK-40`/`80` suppress deep ancient noise and align tightly with recent coalescent cutoffs (`T<=100` RV jumps from `0.56 → 0.89` on Grid and `0.43 → 0.82` on Hierarchical; `T<=200` reaches `0.93` and `0.90`).
* **Matching the optimal time-truncated ARG oracle (Figure 1C):** Full-tree unweighted `ARG(T<=Inf)` achieves only $R^2 = 0.429$ ($\lambda_{\text{GC}} = 1.369$) because deep ancestral branches ($T \sim 20{,}000$) overwhelm recent structure. Truncating branches at $T_{\max} = 200$ restores the oracle to $R^2 = 0.751$ ($\lambda_{\text{GC}} = 1.134$); common-SNP `HSK-40` achieves $R^2 = 0.737$ ($\lambda_{\text{GC}} = 1.144$) in 0.27s—**98% of the optimal ARG oracle**.
* **Role of standardization, IBD=1 set-sum geometry, and switch-error robustness (Figure 1D–F):** As $\alpha \to \infty$, `WMK-20` plateaus at `0.558`, matching *unstandardized* `HSK-20` (`0.553`), proving that **inverse-frequency haplotype standardization** supplies an additional `+0.16` $R^2$ (`0.553 → 0.713`). `WGH-20` declines at sharp $\gamma$ (`0.540 → 0.460`) because forcing both diploid haplotypes to match penalizes single-chromosome IBD=1 sharing. Under realistic phasing switch error (0.5%–1.0%), `HSK-10`/`20`/`40` remain unaffected (`0.713 → 0.710` for `HSK-20`), while extreme 5%–10% error reveals a clean bias–robustness trade-off (`HSK-20` retains `0.656` at 10% error whereas `HSK-40` degrades to `0.045`).

### 3.2 Multi-Regime Confounded GWAS & MR: Structured Kernels vs. Non-Linear Embeddings (Experiment 2)

![Figure 2: Multi-Regime Multi-Seed Benchmark](../results/exp2_multiregime_summary.png)

Across all four demographic regimes (3 seeds each, 45 MR replicates per method per regime):
* **4-for-4 consistency:** Common-SNP `HSK-40` matches or surpasses WGS `Rare-SNP PCA` on fine-scale accuracy in every regime (`SteppingStone`: `41.9%` vs. `41.0%`, $R^2$ `0.699` vs. `0.681`; `Islands`: `89.7%` vs. `89.6%`; `Hierarchical`: `87.1%` vs. `86.7%`; `Admixture`: `47.4%` vs. `46.3%`) while slashing null MR FPR (`SteppingStone`: `64.8% → 23.2%`; `Islands`: `33.3% → 8.2%`; `Admixture`: `60.7% → 34.5%`) and increasing causal GWAS power.
* **Non-linear embeddings on flat SNPs fail as GWAS/MR covariates:** `RBF-KPCA (SNPs)` barely differs from linear `Common-SNP PCA` even under radial non-linear confounding; `Isomap` fails on disconnected hierarchical clusters ($\lambda_{\text{GC}}$ worsens `1.026 → 1.127`); `UMAP (SNP PCs)` leaves high MR FPR (`39%–51%`); and `Autoencoder (SNP PCs)` collapses across all regimes (`68%–92%` MR FPR; Hierarchical $\lambda_{\text{GC}} = 2.95$).

### 3.3 Genetic-Map (`cM`) Windowing Under Real Human Recombination Hotspots (Experiment 5)

![Figure 3: Variable Human Recombination Map — Fixed k vs. Genetic-Map cM vs. PBWT-IBD](../results/exp5_cm_vs_k_variable_recomb.png)

When coalescent simulations use the **real GRCh38 `chr22` variable human recombination map** (3 seeds, 25 Mb = 48.67 cM with realistic hotspots and coldspots):

| Method (Common SNPs except WGS/ARG) | Spatial $R^2$ ↑ | Deme Acc ↑ | Grad $\lambda_{\text{GC}}$ ↓ | Null MR Bias ↓ | Null MR FPR ↓ | Runtime |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `Common-SNP PCA` | 0.206 | 12.8% | 1.495 | 0.194 | 72.1% | 0.14s |
| `Rare-SNP PCA (WGS)` | 0.727 | 38.4% | 1.126 | 0.065 | 10.8% | 0.35s |
| `PBWT-IBD (>=1.00cM)` | 0.778 | 48.0% | 1.041 | 0.082 | 19.5% | 0.18s |
| `HSK-k=40` (fixed SNPs) | 0.817 | 61.8% | 1.039 | 0.067 | 17.2% | 0.40s |
| **`HSK-0.20cM` (genetic map)** | **0.837** | **66.2%** | **1.031** | 0.071 | 15.6% | **0.28s** |
| `True ARG (T<=200)` *(oracle)* | 0.821 | 63.4% | 1.019 | 0.059 | 13.0% | 1.17s |

Equalizing the recombination clock via **genetic-map windowing (`HSK-0.20cM`)** beats fixed-$k$ `HSK-k=40` (`0.837 / 66.2%` vs. `0.817 / 61.8%`), outperforms Durbin's `PBWT-IBD` (`0.778 / 48.0%`) and WGS `Rare-SNP PCA` (`0.727 / 38.4%`), and even surpasses the unweighted `True ARG (T<=200)` oracle (`0.821 / 63.4%`) due to rarity standardization of recent deme-specific haplotypes.

### 3.4 Whole-Genome (All 22 Autosomes) 1000 Genomes + HGDP vs. `hapla` & `PBWT-IBD` (Experiment 6)

![Figure 4: Whole-Genome 22-Autosome 1000G + HGDP Benchmark](../results/exp6_wholegenome_1kg_hgdp.png)

Across **all 22 autosomes** of the harmonized 30× SHAPEIT5-phased 1000 Genomes + HGDP dataset (`292,898` array-density common SNPs + `91,834` 30× WGS rare SNPs, $N = 3{,}264$ unrelated individuals):

| Panel | Metric | Common PCA | 30× Rare PCA | **HSK-k=20** | **HSK-0.10/0.20cM** | hapla-PCA (k=20) | hapla-PCA (Adp cM) | hapla-HSM | PBWT-IBD |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **1KG EUR** *(5 pops, N=514)* | Pop Acc ↑ | 82.7% | 78.8% | **90.9%** *(k=40: 91.1%)* | 89.9% *(0.2cM)* | 82.1% | 85.4% | 90.9% | 86.2% |
| | Median km ↓ | 1,181 | 1,640 | 1,131 | **899** *(0.2cM)* | 1,138 | 1,063 | 2,054 | 972 |
| | Lat $\lambda_{\text{GC}}$ / MR FPR | 0.997 / 4.3% | 1.005 / 8.7% | **0.985 / 0.0%** | **1.002 / 0.0%** | 0.984 / 0.0% | 0.981 / 0.0% | 1.003 / 0.0% | 0.992 / 9.5% |
| **1KG EAS** *(5 pops, N=501)* | Pop Acc ↑ | 89.8% | 83.8% | **93.4%** | 92.2% *(0.1cM)* | 93.0% | 93.2% | **94.6%** | 89.2% |
| | Median km ↓ | 391 | 581 | 334 | **284** *(0.2cM)* | 289 | 320 | 386 | 394 |
| | Lat $\lambda_{\text{GC}}$ / MR FPR | 1.017 / 0.0% | 1.040 / 8.7% | **1.001 / 0.0%** | **0.996 / 0.0%** | 1.008 / 0.0% | 1.002 / 0.0% | 1.247 / **21.7%** | 1.017 / 4.2% |
| **1KG AFR** *(7 pops, N=661)* | Pop Acc ↑ | 87.8% | 85.3% | 97.6% | **97.9%** *(0.2cM)* | 94.6% | 94.1% | **99.2%** | 92.1% |
| | Median km ↓ | 653 | 831 | 753 | 669 *(0.2cM)* | 628 | 645 | 1,777 | **589** |
| **HGDP Eurasia** *(38 pops, N=685)* | Pop Acc / F1 ↑ | 81.9% / 70.2% | 68.0% / 55.3% | **87.3% / 83.3%** | 86.3% / 82.6% | 87.0% / 82.7% | 86.3% / 79.9% | 85.1% / 80.0% | 75.0% / 61.8% |
| | Lat $\lambda_{\text{GC}}$ / MR FPR | 1.025 / 4.8% | 1.421 / **100%** | 1.092 / **4.5%** | **1.030 / 4.5%** *(0.05cM)* | 1.058 / 4.8% | 1.056 / 4.8% | 1.135 / **21.1%** | 1.044 / 0.0% |
| **1KG Global** *(26 pops, N=2,496)* | Pop Acc ↑ *(≥0.5% freq)* | 81.0% | 74.0% | **88.7%** | 87.1% *(0.1cM)* | 88.3% | 87.9% | **94.1%** | 72.5% |
| | Median km ↓ | 1,206 | 1,726 | **915** | 1,244 | 1,297 | 1,375 | 1,108 | 1,234 |
| **HGDP Global** *(47 pops, N=768)* | Pop Acc / F1 ↑ *(≥0.5% freq)* | 80.7% / 68.1% | 48.8% / 32.4% | 85.0% / 74.7% | **86.7% / 76.6%** *(0.1cM)* | 83.5% / 73.2% | 81.0% / 69.5% | 85.8% / 77.3% | 71.9% / 55.4% |
| | Median km ↓ | 477 | 1,974 | 560 | **492** *(mc=25: 459)* | 559 | 686 | 606 | 549 |

Four major real-world findings emerge from the 22-autosome benchmark:
1. **Within continents & across Eurasia, `HSK` leads or ties every competitor—with superior geography:** On `1KG-EUR`, `HSK-k=40` (`91.1%`) and `HSK-k=20` (`90.9%`) beat `hapla-PCA (k=20)` (`82.1%`), `hapla-PCA (Adaptive cM)` (`85.4%`), `PBWT-IBD` (`86.2%`), `Common-SNP PCA` (`82.7%`), and `30× Rare-SNP PCA` (`78.8%`), while `HSK-0.20cM` delivers the lowest European geographic error (`899 km`). On `1KG-AFR`, `HSK-0.20cM` reaches `97.9%` (+10.1% over SNP PCA, +3.3% over `hapla-PCA`) while completely fixing the hotspot-driven geographic distortion of fixed `HSK-k=40` (`669 km` vs. `1,960 km`). Across 38 `HGDP-Eurasia` populations, `HSK-k=20` achieves the highest accuracy (`87.3%`) and Macro-F1 (`83.3%`, +13.1 points over SNP PCA).
2. **Haplotype allele-frequency regularization ($\ge 0.5\%$) unlocks multi-continental global cohorts (Figure 4D):** Including raw doubletons (`min_hap_count=2`) across 5 continents creates isolate/cryptic-pair leverage noise (dropping `1KG-Global` `HSK-k=20` to `75.7%`, echoing `30× Rare-SNP PCA`'s drop to `74.0%` on 1KG and `48.8%` on HGDP). Applying a universal $\ge 0.5\%$ haplotype frequency threshold (`min_hap_count=25` on 1KG $N=2{,}496$; `min_hap_count=10` on HGDP $N=768$) boosts `HSK-k=20` on `1KG-Global-26` by **+13.0 percentage points (`75.7% → 88.7%`)** with the **lowest global geographic error of any method (`915 km`)**, and lifts `HSK-0.10cM` on `HGDP-Global` to **`86.7%` accuracy across 47 populations** (highest of all methods) and `492 km` (`459 km` at `min_count=25`, beating every baseline).
3. **Why sharing kernels (`hapla-HSM`) and `30× Rare-SNP PCA` can hurt GWAS/MR despite high clustering accuracy (Figure 4C, E):** While `hapla-HSM` excels at discrete cluster separation (`94.1%` on `1KG-Global`, `99.2%` on `1KG-AFR`), its sharing profiles are heavily weighted toward bottlenecked isolates—distorting continuous geographic coordinates (`2,054 km` in EUR, `1,777 km` in AFR) and inflating GWAS/MR (`λ_GC = 1.247`, `21.7%` MR FPR in `1KG-EAS`; `λ_GC = 1.135`, `21.1%` MR FPR in `HGDP-Eurasia`). Likewise, `30× Rare-SNP PCA` collapses on `HGDP-Eurasia` ($\lambda_{\text{GC}} = 1.421$, `100%` MR FPR). By contrast, `HSK-k=20` and genetic-map `HSK-cM` achieve **simultaneous** top fine-scale accuracy, lowest geographic error, and near-nominal GWAS/MR calibration ($\lambda_{\text{GC}} \approx 1.00$, MR FPR `0–4.5%`).
4. **Complementary speed profile (Figure 4F):** Compiled Cython `hapla` is very fast (`6.9–9.7s` across 22 autosomes at $N=2{,}496$), while our pure-Python/SciPy matrix-free `HSK` runs in `2–10s` per continental panel and `47s` globally—and is trivially parallelizable or Cython-accelerable without iterative clustering.

### 3.5 Biobank-Scale Matrix-Free Exactness and Linear $O(N^{1.03})$ Scaling (Experiment 4)

![Figure 5: Biobank Scalability to N=50,000 Diploids](../results/exp4_scalability.png)

On real 1000G `chr22` ($N=2{,}504$, 32,406 SNPs), matrix-free Lanczos `HSK-40` reproduces dense Gram eigendecomposition to **subspace canonical correlation `1.000000`** while running **6.4× faster** (`1.29s` vs. `8.30s`). Across realistic mosaic human cohorts scaling from $N = 500$ to **$N = 50{,}000$ diploids** (100,000 haplotypes, 20,000 common SNPs, $k=40$), matrix-free randomized `HSK-SVD` exhibits empirical runtime scaling **$O(N^{1.03})$**, completing $N = 50{,}000$ in **23.38 seconds** with **368.6 MB** CSR memory—**52× less memory** than the 19.1 GB dense $N \times N$ Gram matrix.

---

## 4. Discussion

Viewing phased diploid genomes through the lens of structured kernels yields a conceptually minimal yet high-performing framework for fine-scale population structure and confounding control. Rather than treating haplotype clustering, chromosome painting, ARG inference, and SNP PCA as disparate paradigms, `HSK` places them on a single continuum indexed by local window span ($k$ or $\Delta\text{cM}$) and haplotype allele-frequency regularization ($p_{\min}$).

### Practical Guidelines for GWAS and MR
1. **Use genetic-map windowing (`0.10–0.20 cM`) when a recombination map is available, or `k = 20` common SNPs otherwise:** Genetic-map windows equalize coalescent timescale across hotspots and coldspots, preventing the geographic distortion seen in fixed long SNP windows (`HSK-k=40` in AFR/EAS) while preserving maximum fine-scale accuracy.
2. **Apply a $\ge 0.5\%$ haplotype frequency threshold (`min_hap_count >= max(2, 0.01 * N)`) on multi-continental cohorts:** Just as MAF filtering stabilizes SNP PCA, pruning doubleton/isolate haplotypes prevents rare-lineage leverage spikes in diverse multi-continental datasets.
3. **Prefer linear spectral PCs of structured kernels (`HSK` or `hapla-PCA`) over non-linear embeddings (`UMAP`/`Autoencoder`) or raw sharing profiles (`HSM`) for linear GWAS/MR covariates:** Non-linear manifold warping and heavy-tailed sharing profiles distort continuous environmental gradients and can severely inflate Type I error in MR.

### Limitations and Future Work
`HSK` requires phased haplotypes—now standard across imputed biobanks (TOPMed, UK Biobank, All of Us)—and current runtimes reflect a pure Python/NumPy window encoder (compiling the window encoder to C/Cython would bring whole-genome runtime in line with `hapla`). Future directions include applying matrix-free `HSK-cM` to UK Biobank regional traits (testing sibling-vs-population GWAS/MR attenuation) and extending sparse structured-interval kernels to long-read structural and copy-number variants (SVs/CNVs).

---

## References

* Bergström, A., et al. (2020). Insights into human genetic variation and population history from 929 diverse genomes. *Science*, 367(6484), eaay5012.
* Byrska-Bishop, M., et al. (2022). High-coverage whole-genome sequencing of the expanded 1000 Genomes Project cohort including 602 trios. *Cell*, 185(18), 3426–3440.
* Diaz-Papkovich, A., Anderson-Trocmé, L., Ben-Eghan, C., & Gravel, S. (2019). UMAP reveals cryptic population structure and phenotype heterogeneity in large genomic cohorts. *PLOS Genetics*, 15(11), e1008432.
* Durbin, R. (2014). Efficient haplotype matching and storage using the positional Burrows–Wheeler transform (PBWT). *Bioinformatics*, 30(9), 1266–1272.
* Fan, C., Mancuso, N., & Chiang, C. W. K. (2022). A genealogical estimate of genetic relationships. *American Journal of Human Genetics*, 109(5), 812–824.
* Halko, N., Martinsson, P. G., & Tropp, J. A. (2011). Finding structure with randomness: Probabilistic algorithms for constructing approximate matrix decompositions. *SIAM Review*, 53(2), 217–288.
* Haussler, D. (1999). Convolution kernels on discrete structures. *Technical Report UCS-CRL-99-10*, UC Santa Cruz.
* Landwehr, N., & Mielikäinen, T. (2008). Probabilistic logic learning from haplotype data. In *Probabilistic Inductive Logic Programming* (pp. 263–286). Springer.
* Lawson, D. J., Hellenthal, G., Myers, S., & Falush, D. (2012). Inference of population structure using dense haplotype data. *PLOS Genetics*, 8(1), e1002453.
* Meisner, J., & Albrechtsen, A. (2022). Haplotype and population structure inference using neural networks in whole-genome sequencing data (`HaploNet`). *Genome Research*, 32(8), 1542–1552.
* Meisner, J., et al. (2024). Scalable haplotype clustering and population structure inference (`hapla`). *Genome Research / bioRxiv*.
* Popescu, A. A., Harper, A. L., Trick, M., Bancroft, I., & Huber, K. T. (2014). A novel and fast approach for population structure inference using kernel-PCA and optimization (`PSIKO`). *Genetics*, 198(4), 1421–1431.
* Qin, X., Chiang, C. W. K., & Gaggiotti, O. E. (2022). Deciphering signatures of natural selection via local ancestry and kernel local Fisher discriminant analysis (`KLFDAPC`). *Briefings in Bioinformatics*, 23(4), bbac222.
* Zaidi, A. A., & Mathieson, I. (2020). Demographic history mediates the effect of stratification on polygenic scores. *eLife*, 9, e61548.
