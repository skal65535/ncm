# Research & Experimentation Plan: Integrating ITD/ITAD & Cholesky-OMP into Next-Concept Modeling (NCM)

## 1. Objective & Hypothesis
**Core Hypothesis:** Replacing the 1-sparse nearest-neighbor Vector Quantization (VQ) in NCM's Stage 1 multiscale tokenizer (`tokenization/`) with **Iteration-Tuned & Aligned Dictionaries (ITAD)** and **$s$-sparse Cholesky Orthogonal Matching Pursuit (OMP)** will:
1. Reduce residual approximation error per scale via optimal orthogonal subspace projection, allowing shallower hierarchies ($K' < K$) and fewer inference steps (NFE).
2. Increase effective codebook utilization and perplexity on high-entropy tasks (e.g., WMT14 De–En, where NCM utilization drops to 61.89%).
3. Mitigate coarse-to-fine transition artifacts via ITAD-style residual alignment across levels.

---

## 2. Repository Setup & Baseline Reproduction
1. **Fork & Clone:** Fork `https://github.com/HazyResearch/ncm` (MIT License) and create feature branch `exp/itad-omp-tokenizer`.
2. **Environment & Checkpoints:**
   ```bash
   git clone https://github.com/<your-username>/ncm.git && cd ncm
   pip install -r requirements.txt
   hf download hazyresearch/ncm-checkpoints --local-dir artifacts
   hf download hazyresearch/ncm-datasets --repo-type dataset --local-dir data
   ```
3. **Establish Fast-Iteration Sandbox (TinyStories & WMT14):**
   - Use **TinyStories** ($L=128, K=12$, 36.4M tokenizer / 88.6M generator) as the rapid ablation testbed (matching Appendix F of the NCM paper).
   - Use **WMT14 De–En** ($L=64, K=11$) as the stress-test benchmark for tokenizer reconstruction accuracy (currently 98.79%) and codebook utilization (currently 61.89%).
   - Run `evaluate.py` and `benchmark.py` on existing checkpoints to record exact local baselines (Gen. PPL, unigram entropy $H$, BLEU, and H100/GPU wall-clock latency).

---

## 3. Architectural Modifications (`tokenization/` & `models/`)

### Track A: ITAD-Style Residual Alignment Layer (`tokenization/`)
*Goal: Address residual orientation mismatch across scales without changing Stage 2 discrete token interfaces.*
- **Mechanism:** Before level-$k$ quantization, apply a conditioning-dependent orthogonal transformation $Q_k(\hat{z}^{(k-1)})$ (parameterized via Cayley transform or Householder reflections) to align the residual $u_k = \text{Down}_k(z^{(k-1)})$ with the learned dictionary $D_k$.
- **Advantage:** Keeps Stage 2 (`models/`) 100% compatible with existing discrete code prediction ($r_k \in \{1, \dots, |V_k|\}^{\ell_k}$) and `soft_decisions` inference.

### Track B: Differentiable $s$-Sparse Cholesky-OMP Quantizer (`tokenization/` & `kernels/`)
*Goal: Replace 1-nearest-neighbor lookup with optimal $s$-atom orthogonal projection ($s \in \{2, 4\}$).*
- **Forward Pass (Batch Cholesky-OMP):**
  1. Normalize dictionary atoms $D_k \in \mathbb{R}^{|V_k| \times d}$ to unit $\ell_2$ norm.
  2. For each downsampled residual vector $u_k^i \in \mathbb{R}^d$, iteratively select $s$ atoms greedily via maximum inner product $|\langle r, d_j \rangle|$.
  3. Maintain the Cholesky factor $L$ of the Gram matrix $G_{S} = D_{S}^\top D_{S}$ via rank-1 updates to solve for exact orthogonal projection weights $\alpha_S = G_S^{-1} D_S^\top u_k^i$ in $O(s^2 d)$ time.
  4. Reconstruct $\hat{u}_k^i = D_S \alpha_S$.
- **Backward Pass (Straight-Through + Subspace Gradient):**
  - Hold the discrete support set $S$ fixed during backprop and pass exact analytical gradients through the closed-form ridge-stabilized projection $(D_S^\top D_S + \lambda I)^{-1} D_S^\top u_k^i$ to both the encoder $E_\phi$ and dictionary $D_k$.
- **Custom Kernel (`kernels/`):** Implement a batched PyTorch/Triton kernel for small-matrix ($s \le 8$) Cholesky updates so Stage 1 training and Stage 2 decoding remain fast.

### Track C: Stage 2 Generator Adaptation (`models/`)
*Required only for Track B when $s > 1$.*
- **Support Prediction:** Modify the generator output head to predict $s$ atom indices per position (either via $s$ parallel classification heads with non-overlapping masking, or top-$s$ multi-label binary cross-entropy).
- **Coefficient Handling (Two Sub-variants):**
  - *B1 (Unweighted / Binary Support):* Predictor outputs $s$ indices; decoder recomputes optimal projection weights via a lightweight learned MLP or fixed dictionary pseudoinverse $(D_S^\top D_S)^{-1} D_S^\top \hat{z}^{(k-1)}$.
  - *B2 (Product-Quantized Coefficients):* Jointly quantize the $s$-dimensional weight vector $\alpha_S$ using a small secondary codebook.

---

## 4. Phased Experimental Schedule

### Phase 1: Stage 1 Tokenizer Isolation (Weeks 1–2)
*Evaluate tokenizer quality independently before training Stage 2 generators.*
- **Metrics:** Exact token reconstruction accuracy (%), codebook utilization (%), codebook perplexity (Figure 16), and cumulative reconstruction accuracy per level $k$.
- **Ablations on TinyStories & WMT14:**
  1. Baseline NCM RVQ ($K=12, s=1$).
  2. Track A: RVQ + Orthogonal Residual Alignment ($K=12, s=1$).
  3. Track B: Cholesky-OMP ($s \in \{2, 4\}$) with reduced depth $K \in \{4, 6, 8\}$.
- **Success Gate:** Achieve $\ge 99.9\%$ reconstruction accuracy on WMT14 (up from 98.79%) or match TinyStories reconstruction at $K=6$ instead of $K=12$ ($2\times$ fewer levels).

### Phase 2: Stage 2 Generator Training & Conditioning Corruption (Weeks 3–4)
- Freeze the winning Stage 1 tokenizers and train the Stage 2 NCM Transformer (`models/`) on TinyStories and WMT14.
- Adapt **Conditioning Corruption** (Section 3.4) to randomly swap 1 of the $s$ support atoms during training so finer levels learn to correct multi-atom errors.
- Sweep level loss weighting $\alpha \in \{0.0, 0.5, 1.0\}$.

### Phase 3: End-to-End Evaluation & Speed Benchmarking (Week 5)
- Run `evaluate.py` across TinyStories (Gen. PPL & Entropy $H$) and WMT14 De–En (BLEU, with and without CFG/MBR).
- Run `benchmark.py` (BF16, batch sizes $B \in \{1, 16, 32\}$) to verify whether reducing $K$ (e.g., $12 \to 6$) translates into net wall-clock speedup after accounting for Cholesky-OMP decoding overhead.

---

## 5. Key Risks & Mitigations

| Risk | Mitigation |
| :--- | :--- |
| **Codebook collapse** under $s$-sparse OMP | Initialize atoms via K-means++ on initial encoder residuals (mirroring Guillemot's ITD initialization) + EMA dictionary updates + dead-code restarts. |
| **Cholesky numerical instability** when two correlated atoms are picked | Add diagonal Tikhonov regularization ($\lambda = 10^{-4} I$) to $D_S^\top D_S$ and enforce mutual coherence threshold $|\langle d_i, d_j \rangle| < 0.95$ during greedy selection. |
| **Stage 2 branching factor explosion** when predicting $s$ codes per slot | Start with Track A ($s=1$ + ITAD alignment) and Track B1 ($s=2$ with pseudoinverse weight recovery) before attempting full $s=4$ factorization. |
