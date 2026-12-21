# Track C Design Notes: Stage 2 Generator for s-Sparse Cholesky-OMP

*A design document from another agent working on Track C in parallel with the work in
[`RESULT.md`](../results/RESULT.md); kept here for reference, streamlined. §1.1's diagnostic has
since been run — see `RESULT.md` §3.3. §§2-3's pseudocode assumes tokenizer/generator
APIs (`encode_omp`, `forward_backbone`, etc.) that don't exist in this repo — the same
training-infra gap `RESULT.md` §6 describes throughout.*

Companion to [`plan.md`](plan.md) and [`RESULT.md`](../results/RESULT.md). Defines the Stage 2
generator adaptation (Track C) to pair with `MultiscaleCholeskyOMPQuantizer`, plus
pre-Stage-2 diagnostics meant to close open confounds from Phase 1.

---

## 1. Pre-Stage-2 diagnostics

### 1.1 Close the EMA-vs-gradient confound (`s=1` control) — **done, see `RESULT.md` §3.3**

Train `MultiscaleCholeskyOMPQuantizer` at `sparsity=1, K=12` — the same gradient-trained
dictionary mechanism as Track B, with sparsity and depth both equal to baseline.
`baseline` vs. this isolates EMA-vs-gradient; this vs. `track_b` (`s=4, K=6`) isolates the
real OMP-plus-depth effect. Result: ~60% of Track B's accuracy margin and ~90% of its
utilization margin turned out to be the confound; a smaller real effect (+3.7pp
accuracy, +1.3pp utilization) survives.

### 1.2 Projection-weight sensitivity (zero-training eval) — not yet run

On the existing Track B checkpoint, with ground-truth support fixed, compare decoding
with (a) exact Cholesky weights, (b) per-rank mean weights (averaged per level/rank
across the training set), (c) uniform weights (`1/s`). If (b) preserves ≥94% accuracy,
Stage 2 doesn't need to predict continuous weights at all — eliminating the weight head
and simplifying inference to pure discrete sampling. (`RESULT.md` §5's `track_c_gen`
instead used a learned alpha-regression head without first checking this.)

### 1.3 Stage 1 decoding latency micro-benchmark — not yet run

Compare baseline (`K=12, s=1` embedding lookup) vs. Track B (`K=6, s=4` gather + Cholesky
solve) decoding latency at `B ∈ {1, 16, 32}`, to verify halving `K` actually nets a
wall-clock win once OMP's own overhead is included.

---

## 2. Generator head: `MultiAtomSupportHead` (Track C-B1)

Standard NCM predicts one code per position per level. Track C-B1 predicts an ordered
$s$-tuple of atom indices plus continuous weights. **Why ordering needs no Hungarian
matching:** greedy OMP selects atoms in descending residual-energy order, imposing a
canonical slot ordering — so $s$ independent per-slot classification heads, each trained
with ordinary cross-entropy against OMP's own greedy order, just work.

Sketch: $s$ parallel `Linear(hidden_dim, V)` heads for atom indices, plus either a small
MLP head predicting continuous weights $\alpha$, or `predict_weights=False` to use fixed
per-rank weights if §1.2 supports it. At generation time, atoms are sampled slot-by-slot
with already-chosen atoms masked out, so slots stay distinct — a correctness detail
`RESULT.md` §5's `track_c_gen` does *not* enforce (its two heads are independent and
could in principle pick a duplicate atom during free-running generation; this doesn't
affect its reported teacher-forced numbers).

---

## 3. Training: joint loss, conditioning corruption, level weighting

$$\mathcal{L} = \sum_k w_k \left[ \frac{1}{s\,\ell_k}\sum_{i,j} -\log p_\theta(r_{k,j}^{*i}\mid \tilde z^{(k-1)}) + \lambda_\alpha \frac{1}{\ell_k}\sum_i \|\hat\alpha_k^i - \alpha_k^{*i}\|_2^2 \right]$$

- **Conditioning corruption:** randomly replace individual atoms in the ground-truth
  support (level-dependent rate) when building the *next* level's conditioning input, so
  finer levels learn to repair earlier multi-atom mistakes — plan.md §3.4's mechanism,
  adapted for multi-atom supports. Not implemented in `RESULT.md` §5's generator.
- **Level weighting** $w_k = \ell_k^{-\alpha} / \sum_j \ell_j^{1-\alpha}$, sweeping
  $\alpha \in \{0, 0.5, 1\}$ per plan.md Phase 2. `RESULT.md` §5 used unweighted per-level
  loss — the $\alpha = 0$ case.

---

## 4. Inference

Per level $k$: resize $\hat z^{(k-1)}$ to $\ell_k$ positions → one generator forward pass
→ sample $s$ distinct atoms + weights via the head above → reconstruct
$\hat u_k = \sum_j \hat\alpha_{k,j} D_{k,S_{k,j}}$ → accumulate $\hat z^{(k)}$. After
level $K$, decode through the frozen VQ-VAE decoder.

**Soft decisions** (used on XSum/WMT14/Sudoku) generalize per slot:
$\hat u_{k,\text{soft}}^i = \sum_j \hat\alpha_{k,j}^i \sum_v p_\theta(r_{k,j}^i = v)\, d_{k,v}$.

---

## 5. Experiment matrix & success gate

| Run | Tokenizer | Generator head | NFE | Metrics |
| :--- | :--- | :--- | --: | :--- |
| G0 (baseline) | 1-NN RVQ, $K=12$ | standard 1-code head | 12 | Gen. PPL, entropy, latency |
| G1 (Track A) | RVQ + ITAD, $K=12$ | unchanged | 12 | does the tokenizer edge move Gen. PPL? |
| G2 (Track C-B1, fixed weights) | Cholesky-OMP, $K=6, s=4$ | `MultiAtomSupportHead(predict_weights=False)` | 6 | Gen. PPL, entropy, 2× fewer NFE |
| G3 (Track C-B1, learned weights) | Cholesky-OMP, $K=6, s=4$ | `MultiAtomSupportHead(predict_weights=True)` | 6 | Gen. PPL, entropy, latency vs. G0 |

**Success gate:** G2 or G3 matches or beats G0's published TinyStories Gen. PPL and
entropy at $K=6$ NFE (half the sequential steps), with a net wall-clock win on
`benchmark.py`. (Verified directly against the NCM paper, arXiv:2610.14162 — Table 8 and
the Table 9 block-diagonal-attention row both report TinyStories NCM at **Gen. PPL 15.41,
H=3.98**, matching this document's original numbers exactly. An earlier edit here
"corrected" these to 15.54/3.9733 based only on this repo's README, which lists a
different, secondary "15k EMA" measurement — that edit was wrong and is reverted.)
