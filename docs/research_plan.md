# Structured Haplotype Kernels for Fine-Scale Population Structure and Confounding Control in GWAS & Mendelian Randomization

## 1. Motivation & Core Hypothesis

Standard Genome-Wide Association Studies (GWAS) and Mendelian Randomization (MR) control for population stratification using Principal Component Analysis (PCA) on unphased, LD-pruned common SNP dosages (`0/1/2`). While effective for ancient, continental-scale drift, common-SNP PCA systematically misses **recent, fine-scale geographic structure** (Zaidi & Mathieson, 2020), leaving residual confounding in GWAS, polygenic scores (PGS), and MR causal estimates.

Biological genetic data are **structured objects**: each diploid individual carries an unordered pair of phased sequences (haplotypes) $\{h_i^1, h_i^2\}$. Existing haplotype-aware alternatives either incur heavy computational costs (e.g., ChromoPainter/fineSTRUCTURE HMMs, full ARG inference) or rely on opaque non-linear embeddings (UMAP, autoencoders) whose behavior as *confounding covariates* in linear causal models is poorly understood.

### Central Hypotheses
1. **Window size $k$ acts as a tunable timescale filter:** Defining structured kernels over local genomic windows of $k$ phased markers continuously interpolates between ancient allele-frequency drift ($k=1$, mathematically equivalent to the standard SNP GRM) and recent shared-haplotype / IBD structure (larger $k$).
2. **Common-SNP haplotypes recover recent structure without WGS:** Because recent demographic splits create distinctive local haplotype combinations even among common SNPs, structured haplotype kernels computed *only from common array-density SNPs* ($\text{MAF} \ge 0.05$) can recover fine-scale stratification comparable to rare-variant PCA or genealogical GRMs.
3. **Structured representation vs. non-linear embedding (Angle A + B):** Better confounding control comes primarily from *structured sequence representation* (phased haplotype kernels) combined with spectral/linear adjustment, whereas generic non-linear embeddings of flat genotypes (UMAP, Isomap, autoencoders, RBF-KPCA on dosages) can improve visual separation while distorting geometry or over-adjusting true causal signals in GWAS/MR.
4. **Robustness to realistic phasing errors:** Unlike whole-chromosome haplotype distances (which break under a single switch error), *windowed* haplotype kernels degrade gracefully under realistic phasing switch-error rates.

---

## 2. Mathematical Definitions of Structured Kernels

For individual $i$, let $\{h_i^1, h_i^2\} \subset \{0, 1\}^M$ denote the unordered pair of phased haplotypes across $M$ biallelic markers. Partition (or slide across) the genome into $W$ local windows $w = 1, \dots, W$, each of length $k$ markers, yielding local haplotype pairs $\{h_{i,w}^1, h_{i,w}^2\} \subset \{0, 1\}^k$.

### 2.1 Haplotype-Allele Spectrum Kernel / Haplotype GRM (`HSK-k`) — *Provably PSD & Scalable*
Treat each unique local haplotype sequence $s \in \{0, 1\}^k$ observed in window $w$ as a multi-allelic haplotype feature with count $c_{i,w,s} \in \{0, 1, 2\}$ for individual $i$ and frequency $p_{w,s} = \frac{1}{2N}\sum_i c_{i,w,s}$.

- **Unstandardized exact-match kernel:**
  $$K_{\text{exact}}^{(k)}(i, j) = \frac{1}{W} \sum_{w=1}^{W} \sum_{a \in \{1,2\}} \sum_{b \in \{1,2\}} \mathbb{I}\!\left[h_{i,w}^a = h_{j,w}^b\right]$$
- **Standardized Haplotype GRM (explicit sparse feature map $\Phi^{(k)}$):**
  $$\tilde{\phi}_{w,s}(i) = \frac{c_{i,w,s} - 2p_{w,s}}{\sqrt{2 p_{w,s}(1 - p_{w,s})}}, \qquad K_{\text{GRM}}^{(k)} = \frac{1}{Z} \Phi^{(k)} (\Phi^{(k)})^\top$$
- **Key properties:**
  - Strictly positive semi-definite (PSD).
  - At **$k = 1$**, $K_{\text{GRM}}^{(1)}$ is **mathematically identical** to the standard VanRaden/Patterson SNP GRM (so linear PCA on $\Phi^{(1)}$ = standard SNP PCA).
  - Explicit sparse representation $\Phi^{(k)}$ enables $O(N \cdot W)$ truncated SVD—scaling to biobank sizes without forming the $N \times N$ kernel matrix.

### 2.2 Windowed Mismatch / Smooth Set-Convolution Kernel (`WMK-k`) — *Provably PSD & Error-Tolerant*
To retain similarity between haplotypes differing by recent point mutations or genotyping errors, apply a Haussler (1999) R-convolution set kernel over each window's unordered pair:
$$K_{\text{mismatch}}^{(k, \alpha)}(i, j) = \frac{1}{4W} \sum_{w=1}^{W} \sum_{a \in \{1,2\}} \sum_{b \in \{1,2\}} \exp\!\left(-\frac{\alpha}{k}\, d_H(h_{i,w}^a, h_{j,w}^b)\right)$$
where $d_H$ is Hamming distance. Because $\exp(-\frac{\alpha}{k} d_H(u, v)) = \prod_{r=1}^k \exp(-\frac{\alpha}{k}(u_r - v_r)^2)$ is a Schur product of 1D RBF kernels, $K_{\text{mismatch}}^{(k,\alpha)}$ is **strictly PSD** and invariant to haplotype ordering.

### 2.3 Windowed Generalised Hamming Similarity (`WGH-k`) — *Direct Extension of Landwehr & Mielikäinen (2008)*
Adapting the diploid optimal-assignment Hamming distance to cross-individual local windows:
$$d_w(i, j) = \min\!\Big( d_H(h_{i,w}^1, h_{j,w}^1) + d_H(h_{i,w}^2, h_{j,w}^2),\; d_H(h_{i,w}^1, h_{j,w}^2) + d_H(h_{i,w}^2, h_{j,w}^1) \Big)$$
$$S_{\text{WGH}}^{(k, \gamma)}(i, j) = \frac{1}{W} \sum_{w=1}^{W} \exp\!\left(-\frac{\gamma}{2k}\, d_w(i, j)\right)$$
Note: Unlike `HSK-k` and `WMK-k`, optimal-assignment `min` pairing is not guaranteed strictly PSD in general; we evaluate it via classical MDS / PSD-projected KPCA and compare against the strictly PSD convolution kernel `WMK-k`.

### 2.4 Benchmark Baselines & Non-Linear Embeddings (Slice of Angle B)
| Category | Method | Purpose |
| :--- | :--- | :--- |
| **Linear SNP Baselines** | Common-SNP PCA ($\text{MAF} \ge 0.05$) | Standard GWAS/MR baseline |
| | Rare-SNP PCA ($\text{MAF} < 0.05$) | Zaidi & Mathieson (2020) WGS benchmark |
| **Genealogical Oracle** | True tree-sequence eGRM (`tskit` branch relatedness) | Theoretical upper bound in simulations |
| **Structured Kernels** | `HSK-k`, `WMK-k`, `WGH-k` ($k \in \{1, 5, 10, 25, 50\}$) | Proposed structured representations |
| **Non-Linear Embeddings** | RBF Kernel PCA on flat SNP dosages | Ablation: non-linearity *without* haplotype structure |
| | UMAP (on SNP PCs & haplotype PCs) | Manifold method: visualization vs. GWAS adjustment |
| | Isomap / MDS | Geodesic/distance-based manifold learning |
| | Feedforward Autoencoder (on SNP dosages) | Neural non-linear compression baseline |

---

## 3. Experimental Design

### Phase 1: Controlled Coalescent Simulations (`msprime` + `tskit`)
Simulate recombining diploid genomes across four demographic regimes:
1. **Recent 2D Stepping-Stone Grid** (e.g., $4 \times 4$ or $6 \times 6$ demes with recent split / localized migration — *fine-scale continuum*, hardest case for common-SNP PCA).
2. **Discrete Island Model** (varying migration rate $m$ and split time $T$).
3. **Hierarchical Split Tree** (2 continental groups → 4 regional → 8 local sub-demes).
4. **Recent Admixture** (two diverged sources mixing with a geographic ancestry gradient).

#### Phenotype & Causal Inference Stress Tests
- **Confouded GWAS (Null + Causal):**
  - Environmental confounder $E_i$ correlated with true spatial coordinates (smooth linear gradient *and* sharp regional "patch" — the "more nuts on one island" scenario).
  - Trait $Y_i = \sum_{j \in \mathcal{C}} \beta_j G_{ij} + \gamma E_i + \epsilon_i$, evaluated for both **null** ($\mathcal{C} = \emptyset$) and **causal** ($\mathcal{C} \neq \emptyset$) architectures.
- **Confounded Mendelian Randomization (MR):**
  - Exposure $X_i = \sum_{j \in \mathcal{I}} \alpha_j G_{ij} + \gamma_X E_i + \epsilon_{Xi}$
  - Outcome $Y_i = \beta_{XY} X_i + \gamma_Y E_i + \epsilon_{Yi}$ (both $\beta_{XY} = 0$ null and $\beta_{XY} = 0.3$ causal).
  - Instrument selection via GWAS on $X$ (adjusted by each candidate method's covariates) followed by two-sample / split-sample IVW MR on $Y$ (adjusted by the same method).

#### Evaluation Metrics
1. **Structure Recovery:** Cross-validated $R^2$ predicting true $(x, y)$ coordinates from top $d$ components; deme classification macro-F1; $k$-NN spatial purity.
2. **GWAS Calibration & Power:** Genomic inflation factor $\lambda_{\text{GC}}$ on null variants (stratified by common vs. rare MAF), empirical FPR at $\alpha = 0.05 / 10^{-3}$, and true-positive power (to detect **over-adjustment**).
3. **MR Robustness:** Absolute bias $|\hat{\beta}_{XY} - \beta_{XY}|$, RMSE, and false-positive rejection rate under $\beta_{XY} = 0$.
4. **Robustness & Scalability Ablations:**
   - Phasing switch error injection (0%, 0.5%, 1%, 2%, 5% per het site).
   - Common-SNP array thinning ($\text{MAF} \ge 0.05$) vs. full WGS.
   - Runtime and Nyström approximation accuracy as $N$ scales.

### Phase 2: Open Real-Data Validation (No Restricted Cohort Required)
1. **1000 Genomes Project (30× high-coverage phased VCFs):** Hierarchical structure (26 populations, 5 superpopulations) + within-continent fine-scale structure (e.g., EUR: GBR/CEU/FIN/IBS/TSI; EAS: CHB/CHS/CDX/JPT/KHV) + semi-synthetic geographically confounded GWAS/MR traits.
2. **HGDP (Human Genome Diversity Project phased genotypes):** Real latitude/longitude coordinates for testing continuous geographic recovery and spatial confounding control.

---

## 4. Milestones

- **M1 (MVP Prototype — Now):** End-to-end `msprime` recent 2D stepping-stone simulation comparing Common-SNP PCA, Rare-SNP PCA, True Tree-Sequence eGRM, `HSK-k`, `WMK-k`, `WGH-k`, RBF-KPCA, and UMAP on (a) spatial $R^2$, (b) confounded GWAS $\lambda_{\text{GC}}$ & causal power, and (c) MR bias, plus switch-error sensitivity.
- **M2 (Full Simulation Suite):** Multi-seed runs across all 4 demographic regimes, full non-linear comparison (Isomap + Autoencoder), Nyström scaling benchmarks, publication-quality figures.
- **M3 (Open Real-Data Validation):** Apply top methods to 1000 Genomes (within-continent & global) and HGDP.
- **M4 (Manuscript / Preprint & Open-Source Package):** Clean Python package (`haplokernel`) + reproducible benchmark repo + bioRxiv preprint.
