# Results: ITAD Alignment & s-Sparse Cholesky-OMP in the NCM Stage 1 Tokenizer

Companion to [`plan.md`](../history/plan.md), [`TRACK_C.md`](../history/TRACK_C.md), and [`plan2.md`](../history/plan2.md).
Tracks what was actually built and measured on branch `exp/itad-omp-tokenizer`, against
plan.md's Phase 1 (Stage 1 Tokenizer Isolation) goals and the start of Track C (Stage 2
generator adaptation).

---

## 1. What was implemented

| Component | File | Status |
| :--- | :--- | :--- |
| Track A: `HouseholderAligner` | `models/quant.py` | Implemented, wired into every embedding-table path of `MultiscaleResidualVectorQuantizer`, incl. the fast-inference monkey-patch in `utils/fast_generation.py` |
| Track B: `BatchedCholeskyOMP` | `tokenization/cholesky_omp.py` | Implemented |
| Track B wiring: `MultiscaleCholeskyOMPQuantizer` | `models/quant.py`, `utils/registry.py` | Implemented (`multiscale_cholesky_omp_quantizer`) |
| Track C: generator adaptation for $s>1$ | `phase2_train.py` (scratchpad), `cholesky_omp.py`, `models/quant.py` | Implemented at small scale ($s=2$); first pass mixed (§5), improved once depth was decoupled from sparsity (`RESULT2.md`) |

58/58 tests pass (`uv run python -m pytest tests/ -q`), 19 of them new, across
`test_cholesky_omp.py`, `test_cholesky_omp_quantizer.py`, `test_itad_alignment.py` —
covering mechanism correctness (orthogonality, gradient flow, roundtrips), not
end-to-end training quality.

---

## 2. Tier 1: does $s$-sparse OMP beat 1-NN on a real, frozen dictionary?

**Method.** Load a released, pretrained checkpoint unmodified, feed it real held-out
text, spy on the exact residuals/codebook its own 1-NN quantizer sees per level
(non-invasive monkeypatch on `vq._distances`), and compare 1-NN vs. $s$-sparse OMP
reconstruction on those *same* residuals. Metric: relative MSE (`mse/signal_power`,
scale-invariant across levels) and utilization (`unique codes / V`). This isolates "is
OMP a better rule for an already-trained codebook" from "does OMP training find a better
codebook" (§3).

### 2.1 Sample-size sanity check (TinyStories)

| N | source | 1-NN rel_mse | OMP s=4 | reduction | 1-NN util | OMP s=4 util | ratio |
| --: | :--- | --: | --: | --: | --: | --: | --: |
| 4 | hand-written | 0.649 | 0.314 | 51.6% | 0.041 | 0.102 | 2.50× |
| 1 | 1 real story | 0.620 | 0.213 | 65.6% | 0.008 | 0.031 | 4.07× |
| 20 | 20 real stories | 0.589 | 0.243 | 58.7% | 0.130 | 0.246 | 1.89× |
| 300 | 300 real stories | 0.603 | 0.261 | 56.8% | 0.517 | 0.723 | 1.40× |

Utilization is mechanically capped at `n_residuals/V` (`s·n_residuals/V` for OMP) — at
N=4, level 0 has 4 residuals against a 4096-slot codebook, so the early 2.5–4× ratios are
sample-size artifacts. By N=300 (levels 3+: `n ≥ 4200 > V`) the cap is gone and the ratio
settles to ~1.4×. Relative-MSE reduction stays stable across N (52–66%) — it's the
trustworthy number at small N.

**Takeaway:** 4-sparse OMP cuts mean relative MSE by **56.8%** and improves utilization
**1.4×** vs. the model's own 1-NN, on the same frozen codebook.

### 2.2 TinyStories vs. WMT14 (N=300 each)

WMT14 is plan.md's high-entropy stress case. Text: 300 of 3003 real English reference
translations (the side the VQVAE tokenizer actually encodes).

| Method | TinyStories rel_mse | WMT14 rel_mse | TinyStories util | WMT14 util |
| :--- | --: | --: | --: | --: |
| 1-NN | 0.603 | 0.788 | 0.517 | 0.232 |
| OMP s=4 | 0.261 | 0.530 | 0.723 | 0.604 |
| **Δ** | **−56.8%** | **−32.8%** | **1.40×** | **2.60×** |

Mixed, worth stating precisely: OMP's utilization gain is much larger on WMT14 (2.60×
vs. 1.40×) where the 1-NN baseline is far lower (23% vs. 52%) — consistent with
hypothesis #2. But its reconstruction-error gain is *smaller* on WMT14 (33% vs. 57%) — the
two benefits trade off across tasks, which plan.md's framing doesn't anticipate. (Levels
0–2 in both tasks are still partly sample-size-limited; levels 3+ aren't.)

**Not shown by Tier 1:** Track A has no empirical result here — its aligner is untrained
in every released checkpoint (§3 covers it trained). Nor does Tier 1 say whether
gradient-training the OMP dictionary itself, rather than just applying OMP to a
1-NN-trained one, changes the picture (§3 covers that too).

---

## 3. Phase 1 trained ablation: does each track help once actually trained?

A **minimal trainer** (`phase1_train.py`, scratchpad — this repo ships no training code
at all, §6) trains small VQVAE tokenizers from scratch, mirroring plan.md §4 Phase 1's
three ablations:

| Variant | Quantizer | K | Codebook dynamics |
| :--- | :--- | --: | :--- |
| `baseline` | RVQ, 1-NN | 12 | EMA-updated, no dead-code restart |
| `track_a` | RVQ + `HouseholderAligner` | 12 | same EMA dynamics |
| `track_b` | Cholesky-OMP, $s=4$ | 6 | `nn.Parameter` dictionary, gradient-trained |

Deliberately minimal: embed_dim 64 (vs. 384), codebook V=512 (vs. 4096), 2000 real
TinyStories stories, 3000 steps, batch 32, AdamW. Evaluated on 2000 held-out real
stories (widened from an initial 300-story check that gave the same ranking — not a
small-sample artifact). Checkpoints saved for reuse.

| Variant | Accuracy | Utilization | Perplexity |
| :--- | --: | --: | --: |
| `baseline` (K=12) | 87.4% | 75.9% | 280 |
| `track_a` (K=12) | 88.0% | 77.0% | 284 |
| `track_b` (K=6, s=4) | **96.3%** | **86.7%** | 347 |

**Track A vs. baseline:** +0.7pp accuracy, +1.1pp utilization — small, same-K,
matched-budget, directionally consistent with the hypothesis.

**Track B vs. baseline:** beats full-depth baseline at half the levels — matches or
exceeds plan.md's success-gate alternative. But see §3.3: a large share of this turned
out to be a training-dynamics confound, not the OMP mechanism.

### 3.1 3-seed check: is Track A's edge real?

| Seed | baseline acc | track_a acc | Δ | baseline util | track_a util | Δ |
| --: | --: | --: | --: | --: | --: | --: |
| 0 | 87.4% | 88.0% | +0.7pp | 75.9% | 77.0% | +1.1pp |
| 1 | 87.6% | 88.4% | +0.8pp | 76.3% | 76.4% | +0.1pp |
| 2 | 87.5% | 88.4% | +0.9pp | 75.2% | 76.5% | +1.3pp |

Accuracy edge is consistently positive across all 3 seeds (+0.7–0.9pp) — real, if
modest. Utilization edge is noisier (+0.1–1.3pp).

### 3.2 Dead-code restart to de-confound Track B: backfired

Hypothesis: Track B's gradient-trained dictionary populates in ~300 steps; baseline/
Track A's EMA codebook (both released configs use `restart_threshold=0`) only passes 50%
utilization by step ~1200 — maybe that gap, not OMP itself, explains Track B's edge.
Tried giving `baseline` dead-code restart:

| `restart_threshold` | Accuracy | Utilization |
| :--- | --: | --: |
| 0.0 (default) | 87.4% | 75.9% |
| 0.1 | 81.9% | 15.6% |
| 0.01 | 72.6% | 7.0% (loss diverged) |

Both settings made things worse, not better. `_restart_dead_codes` (`models/quant.py`)
resets a revived code's EMA count to exactly `restart_threshold` — the same value used
to detect "dead" — so a revived code that isn't immediately reused decays straight back
below threshold and gets re-randomized again, thrashing instead of converging. Looks
like a pre-existing bug, not fixed here. The confound stayed open after this attempt.

### 3.3 Closing the confound: a clean `s=1, K=12` Track B control

(Idea from [`TRACK_C.md`](../history/TRACK_C.md) §1.1, a parallel design document.) Instead of
forcing baseline's EMA codebook to populate faster, train the OMP quantizer itself at
**s=1, K=12** — the same gradient-trained-dictionary mechanism as `track_b`, with the
same sparsity and depth as `baseline`:

| Variant | Mechanism | K | s | Accuracy | Utilization |
| :--- | :--- | --: | --: | --: | --: |
| `baseline` | EMA | 12 | 1 | 87.4% | 75.9% |
| `track_b_s1_k12` | gradient-trained dict | 12 | 1 | 92.6% | 85.4% |
| `track_b` | gradient-trained dict | 6 | 4 | 96.3% | 86.7% |

This cleanly decomposes the original margin:
- **EMA → gradient-trained dictionary** (nothing else changes): **+5.2pp accuracy, +9.5pp
  utilization** — the confound, and the majority of the original margin (~90% of the
  utilization gain).
- **s=1,K=12 → s=4,K=6** (same mechanism throughout): **+3.7pp accuracy, +1.3pp
  utilization** — the real, isolated OMP-plus-halved-depth effect. Smaller than the
  headline implied, but real and positive.

Sparsity and depth weren't separated from each other here, only from the EMA confound —
a full sparsity×depth factorial wasn't run.

---

## 4. Benchmark / speed-impact results

Not run. Phase 3 of plan.md (wall-clock speedup from reduced depth, net of OMP decoding
overhead) is unaddressed — see [`TRACK_C.md`](../history/TRACK_C.md) §1.3 for the proposed check.

---

## 5. Track C: does Track B's win survive into generation?

§3 only tested Stage 1 reconstruction. It says nothing about *generation* — the Stage 2
generator (`models/next_concept.py`) predicts one index per level; Track B's quantizer
produces $s$ indices+weights per level, which no generator can consume (its own
docstring says so). This is plan.md's actual Track C, and the real point of the
hypothesis. See [`TRACK_C.md`](../history/TRACK_C.md) for a fuller design spec, partly executed
here and partly not.

**Built:** a new Track B tokenizer at s=2, K=6 (93.6% accuracy / 83.6% utilization —
between s=1 and s=4, as expected). Two small additive methods — `BatchedCholeskyOMP.
project_given_support` (factored out of `forward()`, regression-tested) and
`MultiscaleCholeskyOMPQuantizer.support_alpha_to_ncm_input` (mirrors the RVQ class's
`idx_to_ncm_input`). On top of those, a **new, separate, minimal generator**
(`phase2_train.py`, scratchpad — reuses only generic `Block`/`LayerNorm`/RoPE primitives,
doesn't touch `models/next_concept.py`), two variants:
- `baseline_gen`: s=1, single index/level, on the `baseline` K=12 checkpoint.
- `track_c_gen`: s=2, parallel support heads (canonical OMP order) + an alpha-regression
  head — plan.md's "lightweight learned MLP" B1 sub-variant (not the pseudoinverse one,
  which needs the true per-level residual that isn't exposed) — on the `track_b_s2`
  checkpoint.

Both unconditional (one constant-token prefix, no real conditioning) — tests only
whether the generator can learn Track B's multi-atom structure, not story generation.

**Result (3000 steps, same text as §3):**

| Variant | Code accuracy | Mean rel-MSE (teacher-forced) |
| :--- | --: | --: |
| `baseline_gen` (s=1, K=12) | **36.8%** | **0.674** |
| `track_c_gen` (s=2, K=6) | 20.9% | 0.694 |

**Honest result, not rounded up:** Track C underperforms the simpler baseline at matched
budget (rel-MSE gap small, ~3% relative; the accuracy gap looks bigger but isn't
apples-to-apples — two independent 512-way classifications vs. one). §3's reconstruction
win does **not** carry over here. `baseline_gen` produces a recognizable opening before
degrading ("Once upon a time, there was a little boy named Tim."); `track_c_gen` breaks
down faster.

**Best-guess explanation, now with corroborating evidence:** Stage 1 reconstruction has
the true residual to optimally encode, so fewer/coarser levels help; Stage 2 generation
must *predict* that structure from context alone, so fewer levels may force bigger
per-step guesses — intrinsically harder regardless of codebook quality. This isn't just
speculation: the NCM paper's own level-count ablation (arXiv:2610.14162, Appendix F.1.1,
on TinyStories) shows Gen. PPL getting monotonically *worse* as K shrinks (K=32→4:
~80→~300) while tokenizer reconstruction stays ≥99.95% regardless of K — the same
reconstruction-tolerates-fewer-levels / generation-doesn't asymmetry this section
observed. Track C's loss also has more terms (2 cross-entropies + 1 MSE per level vs. 1
cross-entropy) at the same step count — untested. This makes decoupling sparsity from
depth (training Track B at s=2, K=12, not K=6) the clearest next experiment: the paper's
own data says K=6 alone would be expected to hurt generation, independent of s=2.

**Not done:** s=4, the pseudoinverse B1 sub-variant, conditioning corruption (verified
recipe: mean rate 0.50, linearly decreasing across levels — Appendix F.3) and
level-weighting (Appendix F.2.3 shows this barely matters on TinyStories: Gen. PPL is
flat 18.9–19.0 for α∈[0,1]) — both named in `TRACK_C.md`, part of plan.md Phase 2 — WMT14,
`models/next_concept.py`'s production generation path, seed replication.

---

## 6. What's intentionally not done, and why

- **No training code ships in this repo** (only `evaluate.py`/`benchmark.py`/
  `generate.py`/`scripts/eval_*.py`) — §3 and §5's trainers are from-scratch, small-scale
  stand-ins, not reproductions of the released recipe. Enough for trained-vs-untrained
  signal on Tracks A/B/C, not for plan.md's actual target numbers (≥99.9% WMT14
  reconstruction, published-checkpoint PPL/BLEU).
- **Phases 2–3 of plan.md** (end-to-end BLEU/PPL at scale, wall-clock benchmarking)
  remain unaddressed — WMT14 was only used for Tier 1 (§2.2); §3/§5's trained work is
  TinyStories-only.

## 7. Honest bottom line

Track B's s-sparse OMP beats 1-NN on two real frozen checkpoints (§2), and — trained —
beats baseline/Track A at half the levels (§3), matching plan.md's success-gate
alternative. But a clean control (§3.3) showed most of that margin (~60% accuracy, ~90%
utilization) was a gradient-vs-EMA training-dynamics confound, not the OMP mechanism
itself — a smaller real effect survives (+3.7pp accuracy, +1.3pp utilization). Track A
has 3-seed evidence of a small, real, same-budget edge (+0.7–0.9pp). Neither is at
plan.md's target scale.

**Track C (§5) is the one result not to round up:** the s=2 generator underperformed the
s=1 baseline at matched budget. §3's reconstruction win does not straightforwardly carry
into generation here. Plausible explanations exist (§5, `TRACK_C.md`) but are untested —
this is "Track C's first implementation didn't show a win yet," not "Track C doesn't
work." **Update:** `RESULT2.md` follows up directly on this. The teacher-forced picture
improves (K=6 depth reduction, not s=2 itself, explains most of the original gap) — but a
free-running generation-quality check (`RESULT2.md` §3) shows that teacher-forced
reconstruction does not reliably predict real generation quality here: on that metric,
the plain s=1 baseline is still clearly the best of everything tried.
