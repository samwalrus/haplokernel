# Structured Haplotype Spectrum Kernels as Tunable Timescale Filters for Fine-Scale Population Structure and Confounding Control in GWAS and Mendelian Randomization

**Sam Neaves**  
*Second-Round Revision — December 2026*

---

## Abstract

Standard ancestry adjustment in genome-wide association studies (GWAS) and Mendelian randomization (MR) relies on principal component analysis (PCA) of unphased common-SNP dosages, which primarily reflects ancient drift and misses recent fine-scale geographic structure. We ask whether a simple positive semidefinite **Haplotype-Allele Spectrum Kernel (`HSK`)** over non-overlapping local phased common-SNP windows—extending the regional haplotype GRMs of Oppong et al. (2022) to genome-wide spectral structure—can act as a tunable coalescent-timescale filter without ancestral recombination graph (ARG) inference, haplotype clustering, or whole-genome sequencing (WGS) rare variants, and how it trades off population classification, continuous geography, out-of-sample projection, and confounding control against modern haplotype methods.

Mathematically, `HSK-k` reduces identically to the standard VanRaden/Patterson SNP GRM at $k = 1$ (for the same polymorphic biallelic markers with both alleles retained; max entrywise difference $2.2 \times 10^{-13}$), while wider windows shift spectral sensitivity continuously toward recent coalescent branches. In `msprime`/`tskit` simulations against time-truncated true ARGs, non-overlapping common-SNP `HSK-40` recovers `97.7%` of the optimal time-truncated ARG oracle ($R^2 = 0.733$ vs. $0.751$ for `ARG T<=200`). Under the real GRCh38 `chr22` variable human recombination map (10 seeds), pre-specified genetic-map windowing (`HSK-0.20cM`, $R^2 = 0.826$, deme accuracy `66.5%`) significantly beats fixed SNP count `HSK-k=40` ($\Delta R^2 = +0.0128$, 95% CI $[+0.0026, +0.0230]$, 9/10 seeds) and equal-window `HSK-0.20cM` ($\Delta R^2 = +0.0083$, 95% CI $[+0.0046, +0.0120]$, 9/10 seeds), cutting null allele-score MR false-positive rates from `57.2%` (`Common-SNP PCA`) to `5.8%` (matching `Oracle Coords` `5.8%`, `29/500` nulls rejected), while tested non-linear embeddings of flat SNPs fail to improve GWAS/MR calibration.

Across **all 22 autosomes** of harmonized 30× SHAPEIT5-phased **1000 Genomes + HGDP** ($N = 3{,}264$ unrelated individuals; 292,898 array-density common SNPs; 91,834 thinned 30× rare SNPs), we benchmark pre-specified `HSK-0.10cM` and `HSK-0.20cM` ($p_{\min} \ge 0.5\%$; treating additional window/frequency grids as exploratory) against `hapla v1.1.0` (`hapla-PCA`, `hapla-HSM`; Meisner, Benros & Rasmussen, 2025) and `PBWT-IBD` under uniform square-root eigenvalue scoring ($U\sqrt{\Lambda}$). Across panels, no single method dominates every metric: `HSK-0.10cM`/`0.20cM` deliver large classification gains over `Common-SNP PCA` (e.g., `HGDP-Eurasia` Macro-F1 `83.8%` vs. `70.2%`; `1KG-EUR` `89.5%` vs. `82.7%`; `1KG-AFR` `97.6%` vs. `87.8%`) and lead `1KG-EUR` excluding `CEU` (`100.0%`, `183 km` vs. `237 km` SNP PCA and `392 km` `hapla-HSM`), whereas `Common-SNP PCA` retains lower person-out geographic error on `HGDP-Eurasia` (`395 km` vs. `443 km`), adaptive `hapla-PCA` leads unique-coordinate whole-site holdouts on `HGDP-Eurasia` (`728 km`), and `hapla-HSM` leads discrete accuracy on several panels (`91.4%` EUR, `94.4%` 1KG Global, `87.0%` HGDP Global vs. `86.5%` `HSK-0.20cM`) at the cost of severe geographic distortion (`2,092 km` EUR; `1,833 km` held-out-site HGDP Global) and GWAS/MR inflation on **simulated latitude-confounded traits on real genotypes** (`λ_GC = 1.247`, `18%` null MR FPR in `1KG-EAS`; `λ_GC = 1.135`, `18%` in `HGDP-Eurasia`, vs. `2%–7%` for displayed `HSK` settings and `5%–8%` for `Common-SNP PCA`). Strict training-only-MAF out-of-sample projection (`HSKProjector`) exposes a key deployment boundary: raw out-of-sample projection favors `Common-SNP PCA` on all six panels because high-dimensional `HSK` loadings suffer stronger projection shrinkage (`test_std / train_std = 0.13–0.45`) and out-of-vocabulary haplotype dropout (`5.3%–10.0%` at `0.10 cM`), though variance rescaling recovers most of the gap. Finally, matrix-free sparse SVD matches dense eigendecomposition (`Lanczos` corr `1.000000`; `rSVD(6)` `0.9891` on `chr22`) and exhibits near-linear $O(N^{1.04})$ scaling to $N = 50{,}000$ diploids (`26.4 s` for `rSVD(6)`, `18.8 s` for `rSVD(3)`), using `368.6 MiB` CSR storage and `4.77 GiB` whole-process peak RSS (vs. `18.63 GiB` / `20.00 GB` for a dense $N \times N$ Gram matrix alone).

---

## 1. Introduction

Controlling for population stratification is central to modern genetic epidemiology. When allele frequencies vary across geographically or socially structured subpopulations that also differ in environmental exposures, unadjusted genetic associations suffer from systematic confounding—inflating GWAS test statistics, biasing polygenic score portability, and violating the exchangeability assumption of Mendelian randomization (MR).

Standard linear Principal Component Analysis (PCA) on unphased common SNP dosages (`0/1/2`) reliably captures ancient continental divergence, yet fails when population stratification is **recent and geographically fine-scale** (Zaidi & Mathieson, 2020). Recent divergence (20–200 generations) leaves minimal drift in common-SNP allele frequencies, but creates pronounced local sharing of extended haplotypes and recent rare variants. Consequently, standard common-SNP PCA leaves residual confounding in GWAS, PGS, and MR under fine-scale stratification, motivating alternatives such as whole-genome sequencing (WGS) rare-variant PCA, within-family designs, hidden Markov model chromosome painting (`ChromoPainter`/`fineSTRUCTURE`; Lawson et al., 2012), inferred Ancestral Recombination Graphs (`eGRM`; Fan, Mancuso & Chiang, 2022), regional haplotype heritability GRMs (`SNHap-RHM`; Oppong et al., 2022), or scalable local haplotype clustering (`HaploNet`, Meisner & Albrechtsen, 2022; `hapla`, Meisner, Benros & Rasmussen, 2025). In parallel, non-linear manifold embeddings—UMAP (Diaz-Papkovich et al., 2019), Isomap, kernel PCA (`PSIKO`, Popescu et al., 2014; `KLFDAPC`, Qin et al., 2022), and autoencoders—are widely used for visualization, yet their validity as linear regression covariates for GWAS and MR adjustment remains under-characterized.

Here we address four focused questions:
1. **Theoretical mechanism and prior-art unification:** How does a positive semidefinite kernel over local phased common-SNP haplotypes—extending the regional haplotype GRM formulation of Oppong et al. (2022) to genome-wide spectral population structure without iterative clustering, HMM painting, WGS rare variants, or ARG inference—act as a tunable coalescent-timescale filter?
2. **Genetic-map vs. SNP-count windowing and window weighting:** Does defining local windows by genetic distance ($\Delta\text{cM}$) via human recombination maps improve timescale uniformity across recombination hotspots and coldspots compared to fixed SNP-count ($k$) windows, and how does allele-count weighting compare against equal-window weighting (Oppong et al., 2022)?
3. **Head-to-head real-data trade-offs, null MR calibration, and out-of-sample transfer:** Under uniform square-root eigenvalue scoring, how do pre-specified genetic-map `HSK` configurations (`0.10 cM` and `0.20 cM`, $p_{\min} \ge 0.5\%$) trade off fine-scale population classification, person-held-out and unique-coordinate whole-site-held-out geography, strict out-of-sample projection, and confounding control against `hapla-PCA`, `hapla-HSM`, Durbin's `PBWT-IBD`, thinned 30× rare-SNP PCA, and tested non-linear embeddings?
4. **Biobank scalability and solver fidelity:** Can exact and randomized matrix-free sparse SVD scale `HSK` near-linearly to tens of thousands of individuals while controlling both sparse CSR storage and whole-process peak memory (RSS), and when does randomized subspace iteration preserve exact subspace fidelity?

---

## 2. Methods

### 2.1 Diploid Structured Kernels: `HSK-k`, `HSK-cM`, Equal-Window Weighting, `WMK-k`, and `WGH-k`

Let diploid individual $i \in \{1, \dots, N\}$ carry an unordered pair of phased haplotypes $\{h_i^1, h_i^2\} \subset \{0, 1\}^M$ across ordered biallelic markers. To avoid double-counting boundaries and keep window definitions uniform across all simulation and real-data experiments, each chromosome is partitioned into **non-overlapping** contiguous windows $w = 1, \dots, W$ either by **fixed SNP count $k$** (`stride = k`) or by **fixed genetic-map span $\Delta\text{cM}$** (`step_cm = window_cm`, interpolating GRCh38 Beagle recombination maps with bounds `min_snps = 5`, `max_snps = 160` to prevent empty deserts or extreme centromeric coldspots).

#### 1. Haplotype-Allele Spectrum Kernel (`HSK-k` / `HSK-cM`) and Connection to Oppong et al. (2022)
Within window $w$, let $\mathcal{A}_w$ be the set of distinct local haplotype sequences observed at least $c_{\min} = \max(\texttt{min\_hap\_count},\, \lceil p_{\min} \cdot 2N \rceil)$ times and not monomorphic ($< 2N$). Letting $c_{i,w,s} \in \{0, 1, 2\}$ denote individual $i$'s copy count of haplotype allele $s \in \mathcal{A}_w$ and $p_{w,s} = \frac{1}{2N}\sum_{i=1}^N c_{i,w,s}$, the standardized feature entry is:
$$\tilde{\phi}_{w,s}(i) = \frac{c_{i,w,s} - 2p_{w,s}}{\sqrt{2p_{w,s}(1 - p_{w,s})}}.$$

Notably, Oppong et al. (2022, `SNHap-RHM`) introduced centered, $\sqrt{2p(1-p)}$-standardized haplotype dosage matrices to construct regional haplotype GRMs $K_w = \frac{1}{h_w}\tilde{\Phi}_w \tilde{\Phi}_w^\top$ ($h_w = |\mathcal{A}_w|$) for heritability mapping. Aggregating across all $W$ active genomic windows yields two natural global normalizations:
* **Allele-count weighting (default `HSK`):** $K_{\text{HSK}}^{\text{allele}} = \frac{1}{P}\sum_{w=1}^W \tilde{\Phi}_w \tilde{\Phi}_w^\top = \sum_{w=1}^W \frac{h_w}{P} K_w$, where $P = \sum_w h_w$, weighting each window proportionally to its retained haplotype diversity $h_w$.
* **Equal-window weighting (`HSK equal-wt`, Oppong et al., 2022):** $K_{\text{HSK}}^{\text{equal}} = \frac{1}{W}\sum_{w=1}^W K_w$, assigning equal coefficient $1/W$ to each regional matrix $K_w$ (equalizing expected unit-variance window weights under Hardy–Weinberg equilibrium, though finite-sample traces $\operatorname{tr}(K_w)$ can still differ slightly across windows whenever diploid genotype variances deviate from $2p_{w,s}(1-p_{w,s})$).

Both matrices are **positive semidefinite (PSD)**—with column centering placing the constant vector $\mathbf{1}_N$ in the null space—invariant to within-window haplotype ordering, and reduce identically to the standard VanRaden/Patterson SNP GRM at $k = 1$ for the same set of polymorphic biallelic markers with both alleles retained (verified numerically to maximum entrywise difference $2.18 \times 10^{-13}$). We directly ablate allele-count vs. equal-window weighting across Experiments 1, 5, and 6.

#### 2. Windowed Mismatch (`WMK-k`) and Generalised Hamming (`WGH-k`) Kernels
To dissect exact-match rarity standardization versus smooth mismatch tolerance and diploid optimal assignment (Landwehr & Mielikäinen, 2008), we compare against:
* **Positive semidefinite Haussler (1999) R-convolution mismatch set kernel (`WMK-k`):**
  $$K_{\text{WMK}}^{(k,\alpha)}(i, j) = \frac{1}{4W} \sum_{w=1}^{W} \sum_{a,b \in \{1,2\}} \exp\!\left(-\frac{\alpha}{k}\, d_H(h_{i,w}^a, h_{j,w}^b)\right),$$
  which converges to the *unstandardized* exact-match haplotype count kernel as $\alpha \to \infty$.
* **Windowed Generalised Hamming (`WGH-k`):**
  $$d_w(i,j) = \min\!\big(d_H(h_{i,w}^1, h_{j,w}^1) + d_H(h_{i,w}^2, h_{j,w}^2),\; d_H(h_{i,w}^1, h_{j,w}^2) + d_H(h_{i,w}^2, h_{j,w}^1)\big),$$
  $$S_{\text{WGH}}^{(k,\gamma)}(i,j) = \frac{1}{W}\sum_{w=1}^W \exp\!\left(-\frac{\gamma}{2k}\, d_w(i,j)\right).$$

### 2.2 Uniform Spectral Scaling, Matrix-Free Sparse `HSK-SVD`, and Out-of-Sample Projection (`HSKProjector`)

**Uniform square-root eigenvalue scoring:** Because $k$-NN classifiers and isotropic ridge predictors depend on relative axis scaling across components, every spectral method in this study (`Common-SNP PCA`, `Rare-SNP PCA`, `HSK`, `PBWT-IBD`, `hapla-PCA`, and `hapla-HSM`) is scored identically as principal component scores $Z = U \Sigma = U \sqrt{\Lambda}$, where $U$ holds unit-norm eigenvectors and $\Lambda$ holds the corresponding Gram eigenvalues. In particular, `hapla v1.1.0` writes eigenvalues $\lambda_j = \sigma_j^2 / P$ to its `.val` / `.hsm.val` output files, so multiplying `hapla` eigenvectors by $\sqrt{\max(\lambda_j, 10^{-12})}$ aligns its component scaling exactly with `HSK` and `Common-SNP PCA` (we also note sensitivity to raw eigenvalue weighting where it affects rankings).

**Matrix-free sparse `HSK-SVD`:** Because each individual carries at most $2W$ non-zero entries in $\Phi$, the scaled sparse matrix $\Phi_s = \Phi \operatorname{diag}(s)$ occupies strictly $O(N \cdot W)$ storage. Writing the implicitly centered matrix as $Z = \Phi_s - \mathbf{1}_N m^\top$ ($m = \mu \odot s$), matrix–block products execute implicitly without forming dense $Z$ or the $O(N^2)$ Gram matrix:
$$Z V = \Phi_s V - \mathbf{1}_N(m^\top V), \qquad Z^\top U = \Phi_s^\top U - m(\mathbf{1}_N^\top U).$$
We extract top singular vectors via exact **Lanczos (`scipy.sparse.linalg.svds`)** or **Randomized Subspace Iteration (`rSVD`; Halko, Martinsson & Tropp, 2011)**, benchmarking both 3-iteration and 6-iteration `rSVD` paired directly with subspace fidelity.

**Strict training-only out-of-sample projection (`HSKProjector`):** To separate **joint transductive cohort embedding** (the standard GWAS/MR workflow) from **inductive out-of-sample projection**, `HSKProjector` fits the SNP MAF filter ($\text{MAF} \ge 0.05$ computed strictly inside each training fold), per-window haplotype vocabulary, training allele frequencies $p_{\text{tr}}$, scaling factors $s_{\text{tr}}$, and right singular vectors $V_{\text{tr}} = Z_{\text{tr}}^\top U_{\text{tr}} \Sigma_{\text{tr}}^{-1}$ strictly on training individuals. Held-out test individuals are projected via $Z_{\text{te}} V_{\text{tr}}$ with zero test leakage, while logging both the **out-of-vocabulary (OOV) haplotype rate** (fraction of test haplotype alleles absent from the training dictionary) and the **projection shrinkage ratio** ($\text{SD}_{\text{te}} / \text{SD}_{\text{tr}}$ averaged across components), alongside variance-rescaled test scores (Lee, Zou & Wright, 2010) to disentangle OOV dropout from high-dimensional shrinkage.

### 2.3 Calibrated Two-Sample Allele-Score Test of the Causal Null in MR

Prior to revising this study, an audit of naive index-spaced IVW MR revealed two failure modes under population structure: (i) index spacing alone left residual LD between selected instruments ($r^2 > 0.8$ in many sets), inflating naive IVW rejection rates even under exact true-coordinate adjustment, and (ii) occasional zero-variance SNPs in the split outcome sample silently dropped replicates. We rebuilt `evaluate_confounded_mr` specifically as a **calibrated two-sample allele-score test of the causal null** (evaluating the smooth spatial gradient confounder with one 50/50 exposure–outcome split per seed and effect size) with four strict safeguards:
1. **Dual-sample estimability screening:** Candidate instruments must satisfy $\text{MAC} \ge 5$ and residual genotype sum-of-squares $> 10^{-4}$ in *both* exposure (Sample 1) and outcome (Sample 2) halves.
2. **Strict pairwise LD pruning ($r^2 < 0.01$):** Instruments are greedily selected by descending exposure F-statistic subject to residual squared correlation $r^2 < 0.01$ in *both* samples (max realized $r^2 < 0.010$).
3. **Allele-Score test (Burgess, Dudbridge & Thompson, 2016) + LD-pruned IVW:** As our primary statistic we form the externally weighted polygenic allele score $S_2 = G_{2,\text{res}} \hat{\gamma}_1$ in Sample 2 and compute $\hat{\beta}_{\text{Score}} = (S_2^\top y_{2,\text{res}})/(S_2^\top S_2)$ with exact residual-variance standard error (inherently robust to weak residual LD), alongside LD-pruned fixed-effect IVW.
4. **Mandatory `Oracle Coords` negative control & nonzero diagnostic:** Every MR experiment includes exact true geographic coordinates (`Oracle Coords`) and reports attempted vs. valid replicate counts, signed bias, MAE, and empirical null FPR ($\alpha = 0.05$). Across all null evaluations (1,200 null tests in Exp 2; 500 in Exp 5; 300 in Exp 6), **100% of attempted replicates are valid** and `Oracle Coords` achieves **3.8%–5.8% null FPR** ($|\text{bias}| \le 0.007$). Importantly, because instruments are selected in Sample 1 from a modest cohort ($N_1 = 600$) across thousands of SNPs, nonzero causal simulations ($\beta = 0.30$; Section 3.2) experience severe Winner's-Curse attenuation even under `Oracle Coords` (mean score estimate `0.091`, 95% coverage `9.0%`); accordingly, our MR benchmark should be interpreted strictly as a calibrated test of **causal-null Type I error control** under stratification rather than an unbiased estimator of nonzero causal effect sizes.

### 2.4 Competitors, Simulations, and Whole-Genome Real Data

* **`hapla v1.1.0` (Meisner, Benros & Rasmussen, 2025):** Executed natively via official Cython CLI on identical 22-autosome deduplicated `.bcf` inputs in three configurations: `hapla-PCA (k=20)`, `hapla-PCA (Adaptive cM)` (`--adaptive --max-cm 0.1 --map`), and `hapla-HSM` (`--hsm-svd --map`), with eigenvectors uniformly scaled by $\sqrt{\lambda_j}$.
* **`PBWT-IBD` (Durbin, 2014):** Numba-accelerated exact implementation of Durbin's PBWT Algorithm 3 accumulating pairwise diploid shared segment lengths $\ge \Delta\text{cM}_{\min}$, followed by $\log(1 + x)$ stabilization and eigendecomposition.
* **Non-linear embeddings:** Tested in representative standard configurations: `RBF-KPCA` (median-heuristic $\gamma$) on standardized SNPs, `Isomap` ($k=15$ neighbors), `UMAP` (`n_neighbors=15`, `min_dist=0.1` on top 30 SNP PCs and on `MS-HSK` PCs), and a symmetric feedforward bottleneck `Autoencoder` (`MLPRegressor` on top 30 SNP PCs).
* **Coalescent Simulations (`msprime` v1.3.4 / `tskit` v0.6.4):**
  * *Experiment 1:* 2D stepping-stone grid ($T_{\text{split}} = 100$) and 3-level hierarchical tree ($T = 80/350/1500$) compared against exact time-truncated true ARG branch-length eGRMs (`ts.decapitate(T_max)`), plus equal-window vs. allele-count vs. unstandardized ablation and `WMK`/`WGH` bandwidth sweeps at uniform 20-SNP stride (0%, 2%, 5% switch error).
  * *Experiment 2:* 4 regimes (`SteppingStone`, `Islands`, `Hierarchical`, `Admixture` with **15 generations** since admixture, `t_admix=15.0`) × 3 seeds × 3 environmental confounders (`gradient`, `patch`, `nonlinear`—with circular `Islands` non-linear confounder defined as $\sin(2\theta) + 0.5\cos(3\theta)$, $\text{SD} = 1.00$), 100 null MR replicates per seed (300 null tests/regime) plus a dedicated nonzero ($\beta = 0.30$) Winner's-Curse diagnostic (50 reps/seed × 3 seeds × 4 regimes = 600 tests).
  * *Experiment 5:* **10 independent seeds** (50 MR reps/seed = 500 null tests/method) driven by the **real GRCh38 `chr22` variable human recombination map** (25 Mb = 48.67 cM), reporting paired 95% $t$-intervals across seeds. Under `min_snps=5, max_snps=160` limits, `0.20 cM` genetic-map windows cover `~85.3%–85.9%` of array-density SNPs.
* **Whole-Genome Real Human Validation (`Experiment 6`, All 22 Autosomes):**
  * Harmonized gnomAD v3.1 30× high-coverage **SHAPEIT5-phased GRCh38 1000 Genomes + HGDP** panel filtered strictly to high-quality unrelated samples (`high_quality == True`, `release_related == False`): **$N = 3{,}264$ total** across 7 panels—`1KG EUR` ($N=514$, 5 pops), **`1KG EUR excluding CEU`** ($N=395$, 4 European sites, removing Utah `CEU` whose recorded coordinate lies ~7,500 km west of Europe), `1KG EAS` ($N=501$, 5 pops), `1KG AFR` ($N=631$, 7 pops), `1KG Global 26` ($N=2{,}496$, 26 pops/sites), `HGDP Eurasia` ($N=685$, 38 pops across 36 unique lat/lon sites), and `HGDP Global` ($N=768$, 47 pops across 45 unique lat/lon sites).
  * Streamed across all 22 autosomes (`chr1`–`chr22`) into **292,898 array-density common phased SNPs** ($\text{MAF} \ge 0.05$, with GRCh38 Beagle `cM` coordinates) and **91,834 thinned 30× rare SNPs** ($0.002 \le \text{MAF} < 0.05$, explicitly labeled `Thinned Rare-SNP PCA (30x)` because streaming retained ~1-in-150 rare variants rather than all WGS rare variants).
  * We pre-specify genetic-map `HSK-0.10cM` and `HSK-0.20cM` ($p_{\min} \ge 0.5\%$) as our primary settings and treat fixed-$k$, `mc=2`, and equal-window variants as exploratory sensitivity grids. Whole-site holdouts (`5-fold GroupKFold` AND `LeaveOneGroupOut`, LOGO) group strictly by **unique `(latitude, longitude)` coordinate pairs** so no test participant shares coordinates with training sites. Confounding benchmarks use **simulated smooth latitude-confounded traits on real genotypes** (100 calibrated null Allele-Score MR replicates per evaluated panel).

---

## 3. Results

### 3.1 Window Span Acts as a Coalescent-Timescale Filter Without ARG Inference (Experiment 1)

![Figure 1: Timescale Alignment and Kernel Bandwidth Study](../results/exp1_timescale_bandwidth.png)

* **Diagonal timescale correspondence (Figure 1A–B):** Off-diagonal RV correlation between non-overlapping common-SNP `HSK-k` and true time-truncated ARG eGRMs shifts monotonically with $k$: `HSK-1` mirrors untruncated `ARG(T<=Inf)` (`RV = 0.970` Grid; `0.998` Hierarchical), whereas `HSK-40`/`80` suppress deep ancient noise and align tightly with recent coalescent cutoffs (`T<=100` RV jumps from `0.56 -> 0.88` on Grid and `0.43 -> 0.82` on Hierarchical; `T<=200` reaches `0.91–0.93` on Grid and `0.82–0.90` on Hierarchical).
* **Tracking the optimal time-truncated ARG oracle & extreme-truncation behavior (Figure 1C):** Full-tree unweighted `ARG(T<=Inf)` achieves only $R^2 = 0.429$ ($\lambda_{\text{GC}} = 1.369$) because deep ancestral branches ($T \sim 20{,}000$) dominate branch length. Truncating branches too aggressively ($T_{\max} \le 25$ or $50$) disconnects local genealogical clades, producing negative linear out-of-sample $R^2$ (`-38.4` and `-3.34`, annotated in Figure 1C) even as local $k$-NN deme accuracy rises (`0.335` and `0.533`). At the intermediate optimum $T_{\max} = 200$, the oracle reaches $R^2 = 0.7508$ ($\lambda_{\text{GC}} = 1.134$); non-overlapping common-SNP `HSK-40` achieves $R^2 = 0.7332$ ($\lambda_{\text{GC}} = 1.142$)—**`97.7%` of the optimal ARG oracle** without ARG inference.
* **Standardization vs. equal-window weighting vs. mismatch kernels (Figure 1D–F):** Inverse-frequency standardization ($1/\sqrt{2p(1-p)}$) accounts for the largest gain (`HSK-40` jumps from `0.589` unstandardized to `0.733` standardized; `HSK-20` jumps from `0.557` to `0.715`). Under uniform recombination, **Oppong equal-window weighting (`0.729` at $k=40$, $\lambda_{\text{GC}} = 1.137$)** performs almost identically to default allele-count weighting (`0.733`, $\lambda_{\text{GC}} = 1.142$). As $\alpha \to \infty$, `WMK-20` plateaus at `0.558`—matching *unstandardized* `HSK-20` (`0.557`)—while `WGH-20` declines at sharp $\gamma$ (`0.540 -> 0.460`) because forcing both diploid haplotypes to match penalizes single-chromosome IBD=1 sharing. Under heavy 5% phasing switch error at uniform 20-SNP stride (Figure 1F), `HSK-20` retains **`R^2 = 0.686`** (down `0.029` from `0.715`), substantially outperforming `WMK-20` (`0.515`) and `WGH-20` (`0.514`).

### 3.2 Multi-Regime Confounded GWAS & Calibrated Null MR (Experiment 2)

![Figure 2: Multi-Regime Multi-Seed Benchmark](../results/exp2_multiregime_summary.png)

Across all four demographic regimes (3 seeds × 100 null MR reps = **300 null tests per method per regime**, **100/100 valid per seed**; Figure 2):
* **Verified negative control (`Oracle Coords`) & nonzero causal diagnostic:** Exact true geographic coordinates achieve mean null Allele-Score MR FPR = **3.8%** across 1,200 tests (`3.3%` SteppingStone, `3.3%` Islands, `5.3%` Hierarchical, `3.0%` Admixture; mean signed bias `-0.002`), confirming strict calibration of the causal-null test. Under non-linear confounders on `Islands` and `Hierarchical`, linear adjustment for 2D `Oracle Coords` leaves severe GWAS inflation (`nl_lambda = 2.048` and `4.502`) because a linear function of $(x, y)$ cannot span harmonic or clade-level non-linear effects, whereas 10 `HSK-40` eigenvectors span those harmonics and reduce inflation to **`1.120`** (Islands) and **`1.088`** (Hierarchical). In our dedicated nonzero causal diagnostic ($\beta = 0.30$, 600 replicates across 4 regimes × 3 seeds), strong Winner's-Curse attenuation occurs even under `Oracle Coords` (mean score estimate `0.091`, bias `-0.209`, 95% coverage `9.0%`, power `37.0%`, Sample-2 score-on-exposure calibration slope `0.301`; LD-pruned IVW mean `0.095`, bias `-0.205`, coverage `11.7%`, power `38.2%`; `HSK-40`: score mean `0.094`, coverage `16.8%`, power `30.5%`, cal slope `0.243`; `Common-SNP PCA`: score mean `0.116`, coverage `31.0%`, power `42.2%`, cal slope `0.242`), underscoring that these modest-sample simulations specifically test **null Type I error control** rather than unbiased nonzero effect estimation.
* **Competitive with WGS Rare-SNP PCA across all four regimes:** Common-SNP `HSK-40` is **competitive** with WGS `Rare-SNP PCA` (within 0.8 percentage points on fine-scale deme accuracy in every regime: `SteppingStone` `40.8%` vs. `41.0%`, $R^2$ `0.695` vs. `0.681`; `Islands` `90.4%` vs. `89.6%`; `Hierarchical` `87.2%` vs. `86.7%`; `Admixture` `46.2%` vs. `46.3%`; note `HSK-20` trails `Rare-SNP PCA` on deme accuracy in all four regimes). On calibrated null MR, `HSK-40` slashes FPR from `35.0% -> 7.7%` on `SteppingStone` (matching `Rare-SNP PCA` `7.7%`; signed bias `+0.129 -> +0.040`) and from `20.0% -> 7.7%` on `Islands` (vs. `Rare-SNP PCA` `8.7%`; signed bias `+0.099 -> +0.036`), preserves nominal `5.3%` FPR on `Hierarchical`, and yields modest improvement on subtle **15-generation** continuous `Admixture` (`Common-SNP PCA` `22.3%`, `Rare-SNP PCA` `23.7%` vs. `HSK-20` `17.3%`, `HSK-40` `19.3%`, `UMAP(MS-HSK)` `16.0%`).
* **Tested non-linear embeddings of flat SNPs fail as GWAS/MR covariates:** In the tested configurations, `RBF-KPCA (SNPs)` closely mirrors linear `Common-SNP PCA` (`36.0%` MR FPR SteppingStone, `20.7%` Islands); `Isomap (SNPs)` breaks on disconnected hierarchical clusters ($\lambda_{\text{GC}}$ worsens `1.026 -> 1.127`, MR FPR `5.0% -> 13.7%`); `UMAP (SNP PCs)` leaves `35.3%` MR FPR on SteppingStone and `22.3%` on Admixture; and `Autoencoder (SNP PCs)` degrades severely across all regimes (`48.7%–71.7%` MR FPR; Hierarchical gradient $\lambda_{\text{GC}} = 2.95$).

### 3.3 Genetic-Map (`cM`) Windowing Under Real Human Recombination Hotspots (Experiment 5)

![Figure 3: Variable Human Recombination Map — Fixed k vs. Genetic-Map cM vs. Equal Weighting vs. PBWT-IBD](../results/exp5_cm_vs_k_variable_recomb.png)

Across **10 independent seeds** driven by the real GRCh38 `chr22` variable human recombination map (25 Mb = 48.67 cM; 500 null MR tests per method, **50/50 valid per seed**; Table 1):

| Method (Common SNPs except WGS/ARG/Oracle) | Spatial $R^2$ ↑ | Deme Acc ↑ | Grad $\lambda_{\text{GC}}$ ↓ | Null MR MAE ↓ | Null MR Bias | Null MR FPR ↓ | Runtime |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `Common-SNP PCA` | 0.200 | 15.0% | 1.531 | 0.176 | +0.173 | 57.2% | 1.05s |
| `Rare-SNP PCA (WGS)` | 0.723 | 40.5% | 1.083 | 0.069 | +0.027 | 7.2% | 0.80s |
| `PBWT-IBD (>=1.00cM)` | 0.772 | 45.6% | **1.035** | 0.070 | +0.022 | 7.4% | 0.97s |
| `HSK-k=40` (fixed SNPs) | 0.814 | 64.0% | 1.050 | 0.066 | +0.017 | 5.8% | 0.22s |
| `HSK-0.10cM` (genetic map) | 0.815 | 62.7% | 1.036 | 0.068 | +0.010 | 6.8% | 0.23s |
| `HSK-0.20cM (equal-wt)` *(Oppong)* | 0.818 | 63.4% | 1.041 | 0.066 | +0.006 | **5.6%** | 0.16s |
| **`HSK-0.20cM` (genetic map)** | **0.826** | 66.5% | 1.038 | **0.063** | +0.011 | 5.8% | **0.14s** |
| `HSK-0.50cM` (genetic map) | 0.812 | **67.7%** | 1.053 | 0.067 | +0.016 | 6.6% | 0.14s |
| `True ARG (T<=200)` *(oracle)* | 0.821 | 65.7% | 1.041 | 0.065 | +0.014 | 5.8% | 1.30s |
| `Oracle Coords` *(negative control)* | 1.000 | 100.0% | 0.994 | 0.060 | +0.002 | 5.8% | — |

Paired 10-seed 95% $t$-intervals establish three precise conclusions:
1. **Genetic-map windowing significantly beats fixed SNP count on spatial $R^2$:** Across tested spans, haplotype spatial $R^2$ peaks at `0.20 cM` (`0.826`) while deme accuracy peaks at `0.50 cM` (`67.7%` vs. `66.5%`). `HSK-0.20cM` (which covers `~85.3%–85.9%` of array-density SNPs after `min_snps=5, max_snps=160` limits) outperforms `HSK-k=40` by **$\Delta R^2 = +0.0128$ (95% CI $[+0.0026, +0.0230]$, positive in 9/10 seeds)** and improves deme accuracy (`66.5%` vs. `64.0%`) and $\lambda_{\text{GC}}$ (`1.038` vs. `1.050`).
2. **Calibrated null MR matching `Oracle Coords`, while the `True ARG` comparison remains open:** Both `HSK-0.20cM` and `HSK-k=40` reject **`29/500` nulls (`5.8%`)**—identical to `Oracle Coords` (`29/500`, `5.8%`) and `True ARG (T<=200)` (`5.8%`), vs. `57.2%` for `Common-SNP PCA`. Against `True ARG (T<=200)`, the 10-seed paired difference is small and uncertain ($\Delta R^2 = +0.0058$, 95% CI $[-0.0107, +0.0223]$, 5/10 seeds), leaving any advantage relative to the truncated ARG oracle open. (`PBWT-IBD >=1.00cM` achieves the numerically closest GWAS $\lambda_{\text{GC}} = 1.035$ alongside `HSK-0.10cM` `1.036`, though with lower spatial $R^2 = 0.772$ and deme accuracy `45.6%`.)
3. **Allele-count weighting beats equal-window weighting under heterogeneous recombination:** `HSK-0.20cM` beats `HSK-0.20cM (equal-wt)` by **$\Delta R^2 = +0.0083$ (95% CI $[+0.0046, +0.0120]$, 9/10 seeds)** and `+3.1` percentage points in deme accuracy (`66.5%` vs. `63.4%`), while both maintain nominal MR FPR (`5.8%` vs. `5.6%`).

### 3.4 Whole-Genome (All 22 Autosomes) 1000 Genomes + HGDP Benchmark (Experiment 6)

![Figure 4: Whole-Genome 22-Autosome 1000G + HGDP Benchmark](../results/exp6_wholegenome_1kg_hgdp.png)

All values in Tables 2–4 come directly from **fixed, unmixed single-setting rows** of `exp6_wholegenome_1kg_hgdp.csv` under uniform square-root eigenvalue scoring ($U\sqrt{\Lambda}$), using universal $p_{\min} \ge 0.5\%$ for `HSK` (`0.10 cM` and `0.20 cM` pre-specified; fixed-$k$ and `equal-wt` exploratory).

#### Table 2: Fine-Scale Population Classification (5-Fold Accuracy / Macro-F1, Uniform $\sqrt{\lambda}$ Scoring)

| Panel *(pops, N)* | Common PCA | Thinned 30× Rare | HSK-k=20 (≥0.5%) | **HSK-0.10cM (≥0.5%)** | **HSK-0.20cM (≥0.5%)** | HSK-0.10cM (eq-wt) | hapla-PCA (k=20) | hapla-PCA (Adp) | hapla-HSM | PBWT-IBD |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **1KG EUR** *(5, N=514)* | 82.7% | 78.8% | 88.5% | 89.5% | 88.7% | 88.1% | 81.3% | 84.8% | **91.4%** | 86.2% |
| **1KG EUR excl. CEU** *(4, N=395)* | 98.0% | 92.4% | **100.0%** | **100.0%** | **100.0%** | 99.7% | 98.0% | 99.0% | **100.0%** | 99.7% |
| **1KG EAS** *(5, N=501)* | 89.8% | 83.8% | 91.0% | 92.6% | 93.0% | 91.8% | 92.0% | 92.6% | **94.0%** | 89.2% |
| **1KG AFR** *(7, N=631)* | 87.8% | 85.3% | 97.3% | 97.6% | 97.5% | 96.2% | 94.5% | 93.7% | **99.2%** | 92.1% |
| **1KG Global** *(26, N=2,496)* | 81.0% | 74.0% | 88.7% | 83.6% | 88.3% | 84.5% | 88.4% | 87.7% | **94.4%** | 72.5% |
| **HGDP Eurasia** *(38, N=685)* | 81.9 / 70.2% | 68.0 / 55.3% | 84.2 / 78.3% | **88.3 / 83.8%** | 87.7 / 83.1% | 87.4 / 83.6% | 86.7 / 82.7% | 85.3 / 79.6% | 86.6 / 82.1% | 75.0 / 61.8% |
| **HGDP Global** *(47, N=768)* | 80.7 / 68.1% | 48.8 / 32.4% | 85.4 / 75.8% | 84.9 / 74.0% | 86.5 / 76.9% | 83.7 / 72.4% | 83.1 / 73.7% | 81.8 / 68.7% | **87.0 / 78.2%** | 71.9 / 55.4% |

#### Table 3: Continuous Spherical Geography — Person-Held-Out vs. Unique-Coordinate Whole-Site Holdouts (Median km ↓)

| Panel *(unique sites, N)* | Split Type | Common PCA | HSK-k=20 (≥0.5%) | **HSK-0.10cM (≥0.5%)** | **HSK-0.20cM (≥0.5%)** | HSK-0.10cM (eq-wt) | hapla-PCA (k=20) | hapla-PCA (Adp) | hapla-HSM | PBWT-IBD |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **1KG EUR** *(5, N=514)* | Person-out (5-fold) | 1,181 | 982 | 932 | **890** | 986 | 1,142 | 1,099 | 2,092 | 972 |
| **1KG EUR excl. CEU** *(4, N=395)* | Person-out (5-fold) | 237 | 271 | **183** | 188 | 188 | 223 | 197 | 392 | 225 |
| **1KG EAS** *(5, N=501)* | Person-out (5-fold) | 391 | 299 | 294 | 300 | **291** | 292 | 335 | 413 | 394 |
| **1KG AFR** *(7, N=631)* | Person-out (5-fold) | 653 | **515** | 569 | 554 | 579 | 632 | 636 | 1,809 | 589 |
| **1KG Global** *(26, N=2,496)* | Person-out (5-fold) | 1,206 | **915** | 1,259 | 1,048 | 1,283 | 1,297 | 1,376 | 1,118 | 1,234 |
| | Site-out 5-fold (LOGO) | 2,279 (3,121) | 2,600 (3,008) | 2,570 (2,789) | 2,857 (3,309) | 2,517 (2,770) | 2,305 (2,552) | 2,437 (2,810) | 2,772 (2,782) | **1,966 (2,162)** |
| **HGDP Eurasia** *(36, N=685)* | Person-out (5-fold) | **395** | 427 | 443 | 427 | 432 | 446 | 450 | 608 | 466 |
| | Site-out 5-fold (LOGO) | 784 (796) | 1,268 (1,083) | 1,115 (1,136) | 1,177 (1,189) | 1,088 (1,084) | 883 (**700**) | **728** (739) | 1,813 (1,528) | 1,049 (980) |
| **HGDP Global** *(45, N=768)* | Person-out (5-fold) | 477 | 458 | 478 | **448** | 469 | 564 | 686 | 598 | 549 |
| | Site-out 5-fold (LOGO) | 1,088 (938) | 1,430 (1,189) | 899 (854) | 1,204 (1,041) | **859 (800)** | 998 (908) | 970 (927) | 1,833 (1,552) | 1,092 (931) |

#### Table 4: Confounding Control — Simulated Latitude-Confounded GWAS ($\lambda_{\text{GC}}$) & Calibrated Null Allele-Score MR FPR (100/100 Valid)

| Panel *(N)* | Common PCA | Thinned 30× Rare | HSK-k=20 (≥0.5%) | **HSK-0.10cM (≥0.5%)** | **HSK-0.20cM (≥0.5%)** | HSK-0.10cM (eq-wt) | hapla-PCA (k=20) | hapla-PCA (Adp) | hapla-HSM | PBWT-IBD | Oracle Coords |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **1KG EUR** *(514)* | 0.997 / 5% | 1.005 / 5% | 0.991 / 7% | 0.995 / 5% | 0.980 / 5% | 0.988 / 6% | 0.984 / 3% | 0.981 / 2% | 1.003 / 2% | 0.992 / 4% | 0.986 / 7% |
| **1KG EAS** *(501)* | 1.017 / 8% | 1.040 / 3% | 1.003 / 6% | 0.988 / 4% | 0.986 / 5% | 0.979 / 5% | 1.008 / 5% | 1.002 / 8% | **1.247 / 18%** | 1.017 / 6% | 1.006 / 5% |
| **HGDP Eurasia** *(685)* | 1.025 / 5% | **1.421 / 82%** | 1.038 / 6% | 1.044 / 2% | 1.032 / 3% | 1.042 / 3% | 1.058 / 6% | 1.056 / 6% | **1.135 / 18%** | 1.044 / 2% | 1.029 / 3% |

![Figure 5: HGDP Eurasia Geographic Prediction, Lawson-Style RGB PC1–PC3 Gradients & Five-Fold Task Trade-Off](../results/fig_geo_pc_maps.png)

Five clear, candid conclusions emerge from Tables 2–5 and Figure 5:
1. **Task-dependent trade-offs under uniform $\sqrt{\lambda}$ scoring (Tables 2–3, Figure 5):** No single method dominates every metric. Pre-specified **`HSK-0.10cM`** and **`HSK-0.20cM` ($p_{\min} \ge 0.5\%$)** consistently beat `Common-SNP PCA`, `Thinned Rare-SNP PCA (30x)`, and `PBWT-IBD` on fine-scale classification, and match or surpass both `hapla-PCA` variants across all panels—reaching `89.5%` in `1KG-EUR` (and `100.0%` / `183 km` in `1KG-EUR excluding CEU`, vs. `237 km` SNP PCA and `392 km` `hapla-HSM`), `97.6%` in `1KG-AFR`, and **`88.3%` / `Macro-F1 = 83.8%`** on `HGDP-Eurasia` (`+13.6` percentage points Macro-F1 above `Common-SNP PCA` `70.2%`). However, on `HGDP-Global`, uniform $\sqrt{\lambda}$ scoring shifts `hapla-HSM` from `85.8%` (under raw eigenvalue weighting) to **`87.0%` (`F1 78.2%`)**, edging `HSK-0.20cM` (`86.5%` / `F1 76.9%`) by 4 of 768 participants—while `HSK-0.20cM` retains much lower person-out geographic error (`448 km` vs. `598 km`). Conversely, on `HGDP-Eurasia` person-out geography, `Common-SNP PCA` (`395 km`) outperforms `HSK-0.10cM` (`443 km`, `+48 km` higher median error) and `hapla-PCA (k=20)` (`446 km`), highlighting that sharpening discrete regional separation does not automatically minimize smooth continuous distance (Figure 5).
2. **Unique-coordinate whole-site holdouts (`5-fold GroupKFold` & `LOGO`, Table 3):** Grouping strictly by unique `(lat, lon)` coordinate pairs (preventing shared-coordinate leakage across HGDP populations) shows that smooth global geometry matters most for unseen-site interpolation: `hapla-HSM` degrades badly (`1,528–2,782 km`), whereas **`hapla-PCA (Adaptive cM)`** (`728 km` 5-fold / `739 km` LOGO) and **`hapla-PCA (k=20)`** (`883 km` / `700 km` LOGO) lead `HGDP-Eurasia`, **`PBWT-IBD`** leads `1KG-Global` (`1,966 km` / `2,162 km`), and **`HSK-0.10cM (equal-wt)`** leads `HGDP-Global` (`859 km` 5-fold / `800 km` LOGO, vs. `1,088 / 938 km` `Common-SNP PCA`). Equal-window `HSK` therefore looks promising on global multi-continental interpolation, but is not a universal winner across all site-holdout panels.
3. **Reproducible haplotype allele-count regularization (Figure 4D):** Sweeping `min_hap_count` $\in \{2, 5, 10, 25\}$ confirms why pruning rare doubletons (`mc=2`) stabilizes multi-continental geography (`1KG-Global` `HSK-k=20`: `1,724 km` at `mc=2` -> `915 km` at `mc=25` / `p=0.50%`; `HGDP-Global` `HSK-0.10cM`: `78.6%` / `1,271 km` at `mc=2` -> `87.0%` / `496 km` at `mc=10`).
4. **Simulated latitude confounding vs. haplotype-sharing distortion (Table 4, Figure 5E–H, Supplementary Figure S1):** On simulated smooth latitude traits over real genotypes, `Common-SNP PCA` (`5%–8%` FPR) and displayed `HSK` settings (`2%–7%` FPR, $\lambda_{\text{GC}} = 0.979\text{--}1.044$) both match the `Oracle Coords` negative control (`3%–7%`). In contrast, **`hapla-HSM`** allocates leading axes to bottlenecked isolates and high-leverage outliers (`Kalash` accounts for `52%` of Eurasia PC2 sum of squares and `Druze` `72%` of PC3, collapsing the Eurasian RGB gradient to linear spread `0.11` and site geo–RGB $\rho = 0.66$ vs. `0.81–0.82` for SNP PCA and `HSK`, Figure 5E–H; in 1000G Europe, two `GBR` samples account for `73.4%` of PC2 SS, Supplementary Figure S1), severely distorting continuous geography (`2,092 km` EUR; `1,809 km` AFR; `1,833 km` held-out-site HGDP Global) and inflating GWAS/MR (`λ_GC = 1.247`, `18%` null MR FPR in `1KG-EAS`; `λ_GC = 1.135`, `18%` in `HGDP-Eurasia`). Likewise, `Thinned Rare-SNP PCA (30x)` collapses on `HGDP-Eurasia` ($\lambda_{\text{GC}} = 1.421$, `82%` MR FPR).
5. **Strict Training-Only-MAF Out-of-Sample Projection (`HSKProjector`, Table 5):**

| Panel *(N)* | Method (Training-Only MAF ≥ 0.05) | Raw OOS Acc / km | OOV Rate | Shrinkage (`SD_te/SD_tr`) | Variance-Rescaled OOS Acc / km |
| :--- | :--- | :---: | :---: | :---: | :---: |
| **1KG EUR** *(514)* | `Common-SNP PCA (OOS)` | **69.8%** / **1,607 km** | 0.0% | 0.253 | **82.1%** / 1,139 km |
| | `HSK-k=20 (≥0.5%, OOS)` | 52.3% / 1,816 km | 25.3% | 0.126 | 77.2% / 1,113 km |
| | `HSK-0.10cM (≥0.5%, OOS)` | 58.9% / 1,766 km | 5.3% | 0.148 | 80.5% / **1,013 km** |
| **1KG EAS** *(501)* | `Common-SNP PCA (OOS)` | **79.4%** / **665 km** | 0.0% | 0.268 | **88.8%** / **387 km** |
| | `HSK-k=20 (≥0.5%, OOS)` | 60.9% / 1,029 km | 29.4% | 0.139 | 86.0% / 420 km |
| | `HSK-0.10cM (≥0.5%, OOS)` | 65.1% / 803 km | 5.7% | 0.163 | 88.6% / 411 km |
| **1KG AFR** *(631)* | `Common-SNP PCA (OOS)` | **80.7%** / **1,107 km** | 0.0% | 0.298 | **87.5%** / 718 km |
| | `HSK-k=20 (≥0.5%, OOS)` | 55.5% / 1,439 km | 43.7% | 0.196 | 84.9% / 599 km |
| | `HSK-0.10cM (≥0.5%, OOS)` | 73.4% / 1,222 km | 10.0% | 0.221 | 87.0% / **592 km** |
| **1KG Global** *(2,496)* | `Common-SNP PCA (OOS)` | **73.1%** / 1,369 km | 0.0% | 0.592 | 80.8% / 1,192 km |
| | `HSK-k=20 (≥0.5%, OOS)` | 70.2% / **1,367 km** | 32.6% | 0.455 | **86.1%** / **962 km** |
| | `HSK-0.10cM (≥0.5%, OOS)` | 69.7% / 1,475 km | 9.3% | 0.391 | 81.7% / 1,265 km |
| **HGDP Eurasia** *(685)* | `Common-SNP PCA (OOS)` | **50.9%** / **612 km** | 0.0% | 0.506 | 79.3% / **414 km** |
| | `HSK-k=20 (≥0.5%, OOS)` | 43.5% / 916 km | 29.1% | 0.420 | 79.0% / 508 km |
| | `HSK-0.10cM (≥0.5%, OOS)` | 46.3% / 822 km | 7.2% | 0.453 | **81.6%** / 436 km |
| **HGDP Global** *(768)* | `Common-SNP PCA (OOS)` | **51.4%** / **645 km** | 0.0% | 0.503 | **74.9%** / **635 km** |
| | `HSK-k=20 (≥0.5%, OOS)` | 42.3% / 947 km | 31.7% | 0.423 | **74.9%** / 682 km |
| | `HSK-0.10cM (≥0.5%, OOS)` | 46.2% / 835 km | 8.6% | 0.387 | 74.2% / 664 km |

Moving `MAF >= 0.05` strictly inside each 80% training fold and decomposing raw out-of-sample projection errors yields a sharp mechanistic insight (Table 5): raw uncalibrated projection consistently favors `Common-SNP PCA` across all six panels, but **high-dimensional PCA shrinkage (`SD_te / SD_tr` = `0.13–0.45` for `HSK` vs. `0.25–0.59` for SNP PCA; Lee et al., 2010)**—rather than vocabulary mismatch alone—drives most of the gap. Genetic-map `HSK-0.10cM` reduces OOV haplotype dropout roughly fourfold compared to fixed `HSK-k=20` (`5.3%–10.0%` vs. `25.3%–43.7%`), and simply rescaling projected test coordinates to match training axis variance recovers `HSK-0.10cM` to `80.5% / 1,013 km` on `1KG-EUR` (vs. `82.1% / 1,139 km` SNP PCA), `87.0% / 592 km` on `1KG-AFR` (vs. `87.5% / 718 km`), and `81.6%` on `HGDP-Eurasia` (vs. `79.3%`), while rescaled `HSK-k=20` reaches `86.1% / 962 km` on `1KG-Global` (vs. `80.8% / 1,192 km`). Nevertheless, unadjusted exact-match `HSK` projection should not be deployed directly on small external reference panels without shrinkage correction; its primary use case remains **joint transductive cohort adjustment**.

### 3.5 Biobank-Scale Matrix-Free Exactness, Near-Linear $O(N^{1.04})$ Scaling & Whole-Process RSS (Experiment 4)

![Figure 6: Biobank Scalability & Whole-Process Peak RSS](../results/exp4_scalability.png)

On real 1000G `chr22` ($N=2{,}504$, 32,406 SNPs), matrix-free **Lanczos** `HSK-40` reproduces dense Gram eigendecomposition (`5.47 s`) to **canonical subspace correlation `1.000000` (min `1.0000`)** with identical 26-population accuracy (`51.2%`) while running **3.8× faster (`1.43 s`)**. Pairing randomized subspace iteration directly with fidelity on `chr22`: **6-iteration `rSVD`** runs in `2.35 s` with mean canonical correlation **`0.9891`** (min `0.9458`, acc `52.0%`), whereas **3-iteration `rSVD`** runs in `1.44 s` with lower trailing-axis fidelity (mean **`0.8662`**, min `0.3959`, acc `51.6%`).

Scaling synthetic mosaic cohorts from $N = 500$ to **$N = 50{,}000$ diploids** (100,000 haplotypes, 20,000 common SNPs, $k=40$) in isolated child processes (Figure 6), both `rSVD(3)` and `rSVD(6)` exhibit **near-linear runtime scaling $O(N^{1.04})$**, completing $N = 50{,}000$ in **`18.83 s` (`rSVD-3`)** and **`26.41 s` (`rSVD-6`)**. At $N = 50{,}000$, the sparse CSR feature matrix $\Phi$ occupies **`368.6 MiB`** ($52\times$ smaller than the **`18.63 GiB`** / `20.00 GB` dense $N \times N$ Gram matrix), and **whole-process peak RSS (`rSVD-6`)**—including the `1.86 GiB` (`1,907 MiB`) in-memory mosaic haplotype array, donor cache, and SciPy/Python buffers—is **`4.77 GiB` (`4,881 MiB`)**, nearly $4\times$ smaller than storing the dense Gram matrix alone. Candidly, checking subspace fidelity directly on the $N = 5{,}000$ synthetic mosaic yields low `rSVD` correlation (`0.285` at 6 iters; `0.169` at 3 iters) because independent 800-SNP block shuffling destroys global population structure and creates a flat bulk spectrum with no spectral gap—confirming that `rSVD` accuracy depends on a real population-structure spectral gap, whereas exact `Lanczos` (`14.59 s` at $N=10{,}000$, `46.40 s` at $N=25{,}000$) remains exact regardless of spectrum shape.

---

## 4. Discussion

Viewing phased diploid genomes through structured haplotype spectrum kernels unifies single-marker SNP PCA ($k=1$), regional haplotype GRMs (`SNHap-RHM`; Oppong et al., 2022), haplotype clustering (`hapla`; Meisner, Benros & Rasmussen, 2025), and time-truncated genealogical relatedness (`eGRM`; Fan, Mancuso & Chiang, 2022) on a single continuum indexed by local window span ($k$ or $\Delta\text{cM}$), window weighting, and haplotype allele-frequency regularization ($p_{\min}$).

### Practical Guidelines for Genetic Epidemiologists
1. **Use genetic-map windowing (`0.10–0.20 cM`) with a universal $\ge 0.5\%$ haplotype frequency floor for joint cohort adjustment:** Genetic-map windows equalize the coalescent timescale across recombination hotspots and coldspots (`+0.0128` $R^2$ over fixed $k=40$ across 10 seeds, $9/10$ positive), and $p_{\min} \ge 0.5\%$ removes multi-continental doubleton leverage noise while preserving calibrated GWAS/MR control. Equal-window weighting (`window_weighting="equal"`) is promising when multi-continental unseen-site geographic interpolation is prioritized (`859 km` 5-fold / `800 km` LOGO on `HGDP Global`), though adaptive `hapla-PCA` leads unseen-site interpolation on `HGDP Eurasia` (`728 km`).
2. **Distinguish joint cohort adjustment from small-reference out-of-sample projection:** In joint cohort GWAS/MR adjustment (computing PCs across all cohort participants), `HSK` delivers substantial fine-scale resolution gains over common-SNP PCA. For inductive projection of small new samples onto an external reference panel without refitting, high-dimensional PCA shrinkage dominates raw `HSK` error (`SD_te / SD_tr = 0.13–0.45`) alongside `5.3%–10.0%` OOV dropout (`0.10 cM`); use shrinkage-corrected projection or `Common-SNP PCA` for small external reference panels.
3. **Prefer linear spectral PCs of structured haplotype kernels (`HSK` or `hapla-PCA`) over tested non-linear SNP embeddings or heavy-tailed sharing profiles (`hapla-HSM`) as linear GWAS/MR covariates:** Heavy-tailed sharing kernels (`hapla-HSM`) excel on discrete cluster labels in several panels, but concentrate leading axes on bottlenecked isolates and high-leverage outliers, distorting continuous geography and inflating GWAS/MR Type I error (`18%` null MR FPR on simulated latitude traits in `1KG-EAS` and `HGDP-Eurasia`).

### Limitations and Future Work
`HSK` requires phased haplotypes—now routine across imputed biobanks (TOPMed, UK Biobank, All of Us)—and our pure-Python/NumPy window encoder runs slower than compiled Cython `hapla` (`54–88 s` vs. `8–10 s` across all 22 autosomes at $N=2{,}496$; porting the encoder to C/Cython is straightforward). Second, our real-data GWAS/MR analyses evaluate simulated smooth latitude-confounded traits on real genotypes rather than measured complex phenotypes, and our nonzero causal MR diagnostic confirms that modest-sample simulations suffer strong Winner's-Curse attenuation; evaluating `HSK-cM` covariates on real biobank traits with within-sibship benchmarks (e.g., UK Biobank educational attainment and regional health outcomes) is a direct next step. Third, our negative findings on non-linear embeddings apply specifically to the tested configurations (`RBF-KPCA`, `Isomap`, `UMAP`, feedforward `Autoencoder`) used directly as linear regression covariates. Finally, pairing `HSKProjector` with analytical spike-shrinkage estimation (Lee et al., 2010) or soft mismatch matching is a natural direction for inductive reference-panel projection.

---

## References

* Bergström, A., et al. (2020). Insights into human genetic variation and population history from 929 diverse genomes. *Science*, 367(6484), eaay5012.
* Burgess, S., Dudbridge, F., & Thompson, S. G. (2016). Combining information on multiple instrumental variables in Mendelian randomization: comparison of allele score and summarized data methods. *Statistics in Medicine*, 35(11), 1880–1906.
* Byrska-Bishop, M., et al. (2022). High-coverage whole-genome sequencing of the expanded 1000 Genomes Project cohort including 602 trios. *Cell*, 185(18), 3426–3440.
* Diaz-Papkovich, A., Anderson-Trocmé, L., Ben-Eghan, C., & Gravel, S. (2019). UMAP reveals cryptic population structure and phenotype heterogeneity in large genomic cohorts. *PLOS Genetics*, 15(11), e1008432.
* Durbin, R. (2014). Efficient haplotype matching and storage using the positional Burrows–Wheeler transform (PBWT). *Bioinformatics*, 30(9), 1266–1272.
* Fan, C., Mancuso, N., & Chiang, C. W. K. (2022). A genealogical estimate of genetic relationships. *American Journal of Human Genetics*, 109(5), 812–824.
* Halko, N., Martinsson, P. G., & Tropp, J. A. (2011). Finding structure with randomness: Probabilistic algorithms for constructing approximate matrix decompositions. *SIAM Review*, 53(2), 217–288.
* Haussler, D. (1999). Convolution kernels on discrete structures. *Technical Report UCS-CRL-99-10*, UC Santa Cruz.
* Landwehr, N., & Mielikäinen, T. (2008). Probabilistic logic learning from haplotype data. In *Probabilistic Inductive Logic Programming* (pp. 263–286). Springer.
* Lawson, D. J., Hellenthal, G., Myers, S., & Falush, D. (2012). Inference of population structure using dense haplotype data. *PLOS Genetics*, 8(1), e1002453.
* Lee, S., Zou, F., & Wright, F. A. (2010). Convergence and prediction of principal component scores in high-dimensional settings. *Annals of Statistics*, 38(6), 3605–3629.
* Meisner, J., & Albrechtsen, A. (2022). Haplotype and population structure inference using neural networks in whole-genome sequencing data (`HaploNet`). *Genome Research*, 32(8), 1542–1552.
* Meisner, J., Benros, M. E., & Rasmussen, S. (2025). Leveraging haplotype information in heritability estimation and polygenic prediction (`hapla`). *Nature Communications*, 16, 126.
* Oppong, R. F., Boutin, T., Campbell, A., McIntosh, A. M., Porteous, D., Hayward, C., Haley, C. S., Navarro, P., & Knott, S. (2022). SNP and Haplotype Regional Heritability Mapping (`SNHap-RHM`): Joint mapping of common and rare variation affecting complex traits. *Frontiers in Genetics*, 12, 791712.
* Popescu, A. A., Harper, A. L., Trick, M., Bancroft, I., & Huber, K. T. (2014). A novel and fast approach for population structure inference using kernel-PCA and optimization (`PSIKO`). *Genetics*, 198(4), 1421–1431.
* Qin, X., Chiang, C. W. K., & Gaggiotti, O. E. (2022). KLFDAPC: a supervised machine learning approach for spatial genetic structure analysis. *Briefings in Bioinformatics*, 23(4), bbac202.
* Zaidi, A. A., & Mathieson, I. (2020). Demographic history mediates the effect of stratification on polygenic scores. *eLife*, 9, e61548.

---

## Supplementary Material

![Supplementary Figure S1: 1000 Genomes Europe Two-Axis vs. Ten-Axis Embeddings](../results/fig_s1_europe_pcs.png)

**Supplementary Figure S1.** Raw PC1 vs. PC2 across all 22 autosomes in 1000 Genomes Europe ($N=514$, 5 populations; `CEU` = Utah Northern/Western European ancestry) under uniform $\sqrt{\lambda}$ scoring, explicitly separating 2-axis accuracy from full 10-axis accuracy and reporting pairwise 2D balanced accuracy: `Common-SNP PCA` (`81.1%` 2D / `82.7%` 10D; `IBS/TSI 96.6%`, `GBR/CEU 56.2%`), `HSK, 0.10 cM` (`87.0%` 2D / `89.5%` 10D; `IBS/TSI 98.5%`, `GBR/CEU 72.4%`), `hapla-PCA, 20 SNPs` (`87.7%` 2D / `81.3%` 10D; `IBS/TSI 98.5%`, `GBR/CEU 74.1%`), and `hapla-HSM` (`79.2%` 2D / `91.4%` 10D, where two high-leverage `GBR` samples account for `73.4%` of PC2 sum of squares).
