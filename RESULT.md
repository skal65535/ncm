# Results: ITAD Alignment & s-Sparse Cholesky-OMP in the NCM Stage 1 Tokenizer

Companion to [`plan.md`](plan.md). Tracks what was actually built and what was actually
measured, on branch `exp/itad-omp-tokenizer`, against the plan's Phase 1 (Stage 1 Tokenizer
Isolation) goals and the start of Track C (Stage 2 generator adaptation).

---

## 1. What was implemented

| Component | File | Status |
| :--- | :--- | :--- |
| Track A: `HouseholderAligner` (conditioning-dependent orthogonal rotation) | `models/quant.py` | Implemented, wired into every embedding-table-touching path of `MultiscaleResidualVectorQuantizer`, including the fast-inference monkey-patch in `utils/fast_generation.py` (which previously bypassed it) |
| Track B: `BatchedCholeskyOMP` ($s$-sparse greedy projection via rank-1 Cholesky updates) | `tokenization/cholesky_omp.py` | Implemented |
| Track B wiring: `MultiscaleCholeskyOMPQuantizer` | `models/quant.py`, `utils/registry.py` | Implemented, registered as `multiscale_cholesky_omp_quantizer` |
| Track C (Stage 2 generator adaptation for $s>1$) | `phase2_train.py` (scratchpad), `cholesky_omp.py`, `models/quant.py` | Implemented at small scale (s=2); see §5 — result is mixed, not a win |

Commit `80b80e5`: 8 files changed, 849 insertions, 8 deletions (`models/quant.py` +284,
`tokenization/cholesky_omp.py` +124, 3 new test files +364, `plan.md` +82,
`utils/fast_generation.py` +2, `utils/registry.py` +1).

Unit tests: 55/55 passing in the full `tests/` suite (`uv run python -m pytest tests/ -q`),
16 of them new (`test_cholesky_omp.py`, `test_cholesky_omp_quantizer.py`,
`test_itad_alignment.py`). These cover mechanism correctness — orthogonality and exact
self-inversion of the Householder aligner at init and after a perturbed training step,
gradient flow into the aligner, encode/decode roundtrip and fast-resize-path equivalence
under ITAD, and the Cholesky-OMP primitive's projection/support/gradient behavior — not
end-to-end training quality.

---

## 2. Tier 1 empirical validation: does s-sparse OMP beat 1-NN on a real, frozen dictionary?

**Method.** Load a released, pretrained NCM tokenizer checkpoint (encoder + per-level
codebooks) unmodified. Feed it real held-out text. Non-invasively spy on the exact
residual vectors (`flat_input`) and codebook (`emb_w`) the model's own 1-NN quantizer
sees at each level, by monkey-patching `vq._distances`. On those *same* real residuals,
compare:
- the model's own 1-NN reconstruction (baseline),
- $s$-sparse Cholesky-OMP reconstruction ($s \in \{1, 2, 4\}$) using the *same* codebook, untrained.

Metric is scale-invariant relative MSE (`mse / signal_power`), since raw MSE spans many
orders of magnitude across levels in these checkpoints. Codebook utilization is
`unique codes selected / V`. This isolates "is OMP a better reconstruction rule for a
fixed, already-trained codebook" from "does end-to-end OMP training find a better
codebook" (the latter needs real training — see §3).

### 2.1 TinyStories, scaling N (sample-size sanity check)

| N | source | 1-NN rel_mse | OMP s=4 rel_mse | reduction | 1-NN util | OMP s=4 util | ratio |
| --: | :--- | --: | --: | --: | --: | --: | --: |
| 4 | hand-written stand-in stories | 0.6488 | 0.3141 | 51.6% | 0.0407 | 0.1019 | 2.50× |
| 1 | 1 real TinyStories validation story | 0.6203 | 0.2131 | 65.6% | 0.0076 | 0.0309 | 4.07× |
| 20 | 20 real TinyStories validation stories | 0.5889 | 0.2434 | 58.7% | 0.1302 | 0.2458 | 1.89× |
| 300 | 300 real TinyStories validation stories | 0.6032 | 0.2605 | 56.8% | 0.5166 | 0.7232 | 1.40× |

**Caught mid-analysis:** utilization is mechanically capped at `n_residuals / V` for 1-NN
(and `s · n_residuals / V` for OMP) — with only 4 stories, level 0 has exactly 4 residual
vectors against a 4096-slot codebook, so the early "2.5×" and "4×" utilization numbers at
N=1/N=4 are largely a sample-size artifact, not a method effect. By N=300, levels 3+ have
`n_residuals ≥ 4200 > V`, removing the cap, and the utilization ratio settles to ~1.4×.
The relative-MSE reduction is comparatively stable across N (52–66%) because it isn't
capped the same way — it's the more trustworthy number at small N.

**Takeaway:** on a real pretrained TinyStories checkpoint, 4-sparse OMP cuts mean
relative reconstruction MSE by **56.8%** and improves codebook utilization by **1.4×**
versus the model's own 1-NN, on the same frozen, untrained codebook.

### 2.2 TinyStories vs. WMT14 De–En (N=300 real texts each)

WMT14 is plan.md's designated high-entropy stress case (cited baseline utilization
61.89%, vs. TinyStories' higher baseline). Real text source: 300 of the 3003 real English
reference translations in `data/wmt14/reference_translations.pickle` (the target-language
side the VQVAE tokenizer actually encodes), run through the released `wmt14` checkpoint
the same way.

| Method | TinyStories rel_mse | WMT14 rel_mse | TinyStories util | WMT14 util |
| :--- | --: | --: | --: | --: |
| 1-NN (baseline) | 0.6032 | 0.7879 | 0.5166 | 0.2320 |
| OMP s=1 | 0.5681 | 0.7568 | 0.5198 | 0.2820 |
| OMP s=2 | 0.3944 | 0.6446 | 0.6074 | 0.4034 |
| OMP s=4 | 0.2605 | 0.5296 | 0.7232 | 0.6038 |
| **Δ at s=4 vs. 1-NN** | **−56.8%** | **−32.8%** | **1.40×** | **2.60×** |

**Takeaway — mixed, and worth stating precisely rather than picking the flattering half:**
- *Utilization*: OMP's benefit is much larger on WMT14 than TinyStories (2.60× vs. 1.40×),
  and WMT14's 1-NN baseline utilization is far lower (23.2% vs. 51.7%) — consistent with
  plan.md's framing of WMT14 as the low-utilization case, and supporting hypothesis #2
  (OMP helps utilization most where it's currently worst).
- *Reconstruction error*: OMP still helps substantially on WMT14 (33% relative reduction),
  but *less* than on TinyStories (57%). The error-reduction and utilization-gain effects
  partially trade off across tasks — plan.md's phrasing (framed around WMT14 as the case
  where OMP should help most on both fronts) doesn't anticipate this split.
- Caveat carried over from §2.1: levels 0–2 in both tasks still have `n_residuals < V`
  (WMT14 levels 0–2: n_res 300/1200/2400 vs. V=4096), so their utilization numbers are
  still partly sample-size-limited; levels 3+ (`n_res ≥ 4200`) are not.

### 2.3 What Tier 1 does *not* show

- **Track A (ITAD) has no empirical result from Tier 1.** The `HouseholderAligner` is a
  new, randomly-initialized module with no trained weights in any released checkpoint —
  running it on a frozen checkpoint (as done for Track B above) would test an untrained
  transform and show nothing meaningful. §3 covers this with an actual trained ablation
  instead.
- These are reconstruction-rule swaps on an **already-trained, frozen** codebook, not a
  trained OMP-aware codebook — i.e. Tier 1 alone can't say whether gradient-training the
  OMP dictionary itself (rather than just applying OMP to a 1-NN-trained one) changes the
  picture. §3 covers that too, at small scale.

---

## 3. Phase 1 trained ablation: does each track help once actually trained?

Tier 1 (§2) could only swap reconstruction rules on an already-trained, frozen
codebook — it could say nothing about Track A, whose aligner has no trained weights in
any released checkpoint. To get a real signal on that, and on Track B under conditions
where its dictionary is actually learned (not just applied), a **minimal trainer** was
written for this pass (`phase1_train.py`, in the session scratchpad — not part of this
repo, which ships no training code at all; see §6) and used to train three small, freshly
initialized VQVAE tokenizers from scratch, mirroring plan.md §4 Phase 1's own three
ablations:

| Variant | Quantizer | Levels (K) | Codebook dynamics |
| :--- | :--- | :--- | :--- |
| `baseline` | `MultiscaleResidualVectorQuantizer`, 1-NN | 12 (real TinyStories schedule) | EMA-updated, no gradient, no dead-code restart |
| `track_a` | same + `HouseholderAligner` (ITAD) | 12 (same schedule) | same EMA dynamics as baseline |
| `track_b` | `MultiscaleCholeskyOMPQuantizer`, s=4 | 6 (reduced depth, per plan.md's own Track B ablation) | dictionary is an `nn.Parameter`, trained directly by gradient descent |

**Scale, deliberately minimal — not a reproduction of the released checkpoints:**
embed_dim 64 (vs. 384), 1 decoder block / no encoder transformer (the real checkpoints
use the same default — see `models/vae.py`'s `enc_layers=0, dec_layers=1` — so this one
isn't a simplification), codebook V=512 per level (vs. 4096), dropout disabled, 2000 real
TinyStories train-split stories (fetched the same way as Tier 1, via the HF
datasets-server API) reused for ~48 epochs over 3000 steps, batch size 32, AdamW
lr=3e-4, CPU (MPS's adaptive-pool op refused the real level schedule's non-power-of-2
sizes). Evaluated on 2000 held-out real validation stories (`ts_val_0..19.json`) — an
initial check at 300 gave consistent results (see below), so the eval set was widened
6.7× to rule out small-sample noise before trusting the comparison. Each variant's
trained weights are saved (`phase1_train_{variant}_ckpt.pt`), so re-evaluating on a
different set doesn't require retraining.

### Results (3000 steps, single seed each, N=2000 held-out validation stories)

| Variant | Token reconstruction accuracy | Mean codebook utilization | Mean codebook perplexity |
| :--- | --: | --: | --: |
| `baseline` (K=12) | 87.4% | 75.9% | 280 |
| `track_a` (K=12, ITAD) | 88.0% | 77.0% | 284 |
| `track_b` (K=6, OMP s=4) | **96.3%** | **86.7%** | 347 |

(At N=300 the same three checkpoints scored 88.5%/71.7%/256, 89.1%/72.9%/260, and
96.8%/84.6%/337 respectively — same ranking, same ballpark, utilization reads a bit
higher at N=2000 since more residual vectors unlock more codes. The conclusions below
aren't an artifact of the smaller initial eval set.)

**Track A vs. baseline (clean comparison — same K, same training budget):** a small,
consistent improvement (+0.7pp accuracy, +1.1pp utilization at N=2000; +0.6pp/+1.1pp at
N=300 — the same small gap both times). Directionally consistent
with plan.md's hypothesis that ITAD alignment helps, but this is a single seed with no
repeats — the gap is well within plausible run-to-run noise, so call it suggestive, not
confirmed.

**Track B vs. baseline (the plan's actual success-gate comparison):** at *half* the
levels, Track B reached noticeably *higher* accuracy and utilization than baseline at
full depth — not just matching reconstruction at K=6 as plan.md's alternative success
gate asks for, but exceeding it. This is a real and striking result, but it comes with a
confound that has to be named plainly: Track B's dictionary is trained by gradient
descent and reached ~96–98% codebook utilization within the first ~300 steps (see
`phase1_train_track_b_results.json`), while baseline/Track A's EMA-updated codebooks
(trained with `restart_threshold=0`, matching both released configs — neither uses
dead-code restart) only climb past 50% utilization after step ~1200. Some of Track B's
advantage at this step budget is therefore mechanism (direct gradient training through
the OMP projection, as the plan intends) and some of it is plausibly just EMA codebooks
being slower to populate under no-restart dynamics within a short, fixed step budget —
these two effects aren't separated here. A longer run, or adding dead-code restart to the
baseline/Track A codebooks, could narrow this gap; that wasn't attempted.

Raw per-variant results: `phase1_train_{baseline,track_a,track_b}_results.json` in the
scratchpad (per-level utilization and perplexity breakdowns, training-loss curves in the
run logs).

### 3.1 Hardening pass: 3 seeds for Track A vs. baseline

To check whether Track A's small edge (§3) is a real effect or single-seed noise, `baseline`
and `track_a` were retrained at 2 more seeds (same everything else, `restart_threshold=0`):

| Seed | `baseline` accuracy | `track_a` accuracy | Δ accuracy | `baseline` util | `track_a` util | Δ util |
| :--- | --: | --: | --: | --: | --: | --: |
| 0 | 87.4% | 88.0% | +0.7pp | 75.9% | 77.0% | +1.1pp |
| 1 | 87.6% | 88.4% | +0.8pp | 76.3% | 76.4% | +0.1pp |
| 2 | 87.5% | 88.4% | +0.9pp | 75.2% | 76.5% | +1.3pp |

Track A's accuracy edge is small but **consistently positive across all 3 independent
seeds** (+0.7 to +0.9pp, never crossing zero) — real signal, not a fluke of one run,
though the effect size stays modest. The utilization edge is noisier (+0.1pp to +1.3pp) —
weaker evidence there specifically.

### 3.2 Attempted de-confounding via dead-code restart: backfired

§3 named an open confound: Track B's gradient-trained dictionary populates in ~300 steps
while baseline/Track A's EMA codebook (both released configs use `restart_threshold=0` —
no dead-code revival) only passes 50% utilization around step 1200. The obvious fix to
test — give `baseline` dead-code restart too, so its codebook populates faster and the
comparison to Track B is less confounded by convergence speed — was tried and **backfired**:

| `restart_threshold` | Accuracy | Mean utilization | |
| :--- | --: | --: | :--- |
| 0.0 (default) | 87.4% | 75.9% | baseline, §3 |
| 0.1 | 81.9% | 15.6% | worse on both metrics |
| 0.01 | 72.6% | 7.0% | worse still; training loss diverged, never converged |

Both settings made things substantially worse, not better. The cause looks mechanical,
not just a bad threshold choice: `_restart_dead_codes` (`models/quant.py`) resets a
revived code's EMA count to exactly `restart_threshold` — the same value used to detect
"dead." A revived code that isn't picked up again immediately decays straight back below
that same threshold on the next step and gets re-randomized again, so codes thrash
between random re-inits instead of ever converging to a stable prototype. This looks like
a pre-existing fragility in the shipped mechanism (not introduced in this pass); it isn't
fixed here — fixing it would be its own separate task, out of scope for this hardening
pass, which only aimed to test whether enabling an existing knob closed the gap.

**Net effect of this attempt: still open.** The EMA-vs-gradient-trained-dictionary
convergence-speed difference remains the likely partial explanation for Track B's margin
over baseline/Track A in §3, and this particular fix didn't work.

### 3.3 Closing the confound properly: a clean `s=1, K=12` Track B control

A cleaner isolation (surfaced by a design document from another agent working on Track C
in parallel, `TRACK_C.md` — see §5 for more on that document) than §3.2's attempt: instead
of forcing baseline's EMA codebook to populate faster, train `MultiscaleCholeskyOMPQuantizer`
itself at **s=1, K=12** — the *same* gradient-trained-dictionary mechanism as `track_b`,
with sparsity and depth both held equal to baseline, so it isolates "gradient-trained
dictionary vs. EMA codebook" with zero sparsity or depth confound:

| Variant | Mechanism | K | s | Accuracy | Utilization |
| :--- | :--- | --: | --: | --: | --: |
| `baseline` | EMA codebook | 12 | 1 | 87.4% | 75.9% |
| `track_b_s1_k12` | gradient-trained dict | 12 | 1 | 92.6% | 85.4% |
| `track_b` | gradient-trained dict | 6 | 4 | 96.3% | 86.7% |

This decomposes the original "+8.9pp accuracy / +10.8pp utilization" Track B margin (§3)
cleanly:
- **`baseline` → `track_b_s1_k12`** (gradient-trained dictionary vs. EMA, nothing else
  changes): **+5.2pp accuracy, +9.5pp utilization.** This is the confound — training
  dynamics, not the OMP mechanism — and it accounts for the *majority* of Track B's
  original margin, especially for utilization (9.5 of the 10.8pp total, ~88%).
- **`track_b_s1_k12` → `track_b`** (s=1→4 *and* K=12→6 together, same gradient-trained
  dictionary mechanism throughout): **+3.7pp accuracy, +1.3pp utilization.** This is the
  actual s-sparse-OMP-plus-halved-depth effect, cleanly isolated from the training-dynamics
  confound — smaller than the headline number implied, but real and positive on both
  metrics.

**The confound is now closed, with a number attached, rather than left open:** roughly
60% of Track B's accuracy edge and roughly 90% of its utilization edge over baseline in §3
was the EMA-vs-gradient-trained-dictionary confound, not the sparsity/depth mechanism
itself — but a real, smaller, positive effect (+3.7pp accuracy, +1.3pp utilization) from
the actual mechanism survives even after removing it. Note this run doesn't separate
sparsity (s=1→4) from depth (K=12→6) from each other — only from the EMA confound; a full
2×2 (sparsity × depth, both at the gradient-trained dictionary) wasn't run.

---

## 4. Benchmark / speed-impact results

Not yet run. Phase 3 of plan.md (verifying whether reduced depth $K$ nets out to a
wall-clock speedup after accounting for Cholesky-OMP decoding overhead) is unaddressed.

---

## 5. Track C: Stage 2 generator adaptation — does Track B's win survive into generation?

§3 only tested Stage 1 reconstruction (encode real text, measure how well it comes back).
It says nothing about *generation*: the Stage 2 generator (`models/next_concept.py`) only
predicts one index per level; Track B's quantizer produces `s` indices + weights per level,
which no generator can consume (its own docstring: *"this is not yet wired to Stage 2"*).
This is plan.md's actual Track C, and the real point of the whole hypothesis.

**What was built.** Per plan.md's own risk-mitigation guidance (start Track C at s=2 with
pseudoinverse/MLP weight recovery, not s=4), a new small Track B tokenizer at s=2, K=6 was
trained (`phase1_train_track_b_s2_ckpt.pt`, 93.6% accuracy / 83.6% utilization at N=2000 —
between s=1's ~87% and s=4's ~96%, as expected). Two small additive changes enable Track C:
`BatchedCholeskyOMP.project_given_support` (`tokenization/cholesky_omp.py`, factored out of
`forward()`, regression-tested) and `MultiscaleCholeskyOMPQuantizer.support_alpha_to_ncm_input`
(`models/quant.py`, mirrors the existing RVQ class's `idx_to_ncm_input`). On top of those, a
**new, separate, minimal generator** (`phase2_train.py`, scratchpad — reuses only the generic
`Block`/`LayerNorm`/RoPE primitives from `models/common.py`, does not touch or subclass
`models/next_concept.py`) was built for two symmetric variants:
- `baseline_gen`: s=1, single index/level, built on the `baseline` K=12 checkpoint.
- `track_c_gen`: s=2, parallel support-index heads (canonical OMP greedy order, so no
  permutation ambiguity) per level, plus an alpha-regression head — plan.md's own named
  "lightweight learned MLP" B1 sub-variant (chosen over the pseudoinverse sub-variant because
  that needs the true per-level residual, which isn't exposed by the frozen tokenizer's
  public API without a further change) — built on the `track_b_s2` checkpoint.

Both are deliberately unconditional (one constant-token prefix, no real conditioning text) —
this tests only whether the generator can learn Track B's multi-atom code structure at all,
not a story-generation benchmark.

**Result (3000 steps, single seed, same real TinyStories text as §3):**

| Variant | Code accuracy | Mean rel-MSE (teacher-forced) |
| :--- | --: | --: |
| `baseline_gen` (s=1, K=12) | **36.8%** | **0.674** |
| `track_c_gen` (s=2, K=6) | 20.9% | 0.694 |

**This is the honest, less-flattering result:** at matched training budget, Track C's s=2
generator does *not* beat the simpler single-index baseline — it's worse on both metrics
(the rel-MSE gap is small, ~3% relative; the accuracy gap looks larger but isn't fully
apples-to-apples, since `track_c_gen` is solving two independent 512-way classifications per
position, not one). §3's Stage-1 reconstruction win for Track B does **not** straightforwardly
carry over into Stage 2 generation in this minimal setup. Qualitatively, `baseline_gen`
produces a recognizable opening ("Once upon a time, there was a little boy named Tim.")
before degrading into repetition; `track_c_gen`'s sample breaks down faster ("Once upon a
time, there there the the spent At amazed amazed...").

**Best-guess explanation (a hypothesis, not verified):** Stage 1 reconstruction has the true
residual available to optimally encode, so fewer/coarser levels help (§3). Stage 2 generation
has to *predict* that residual's structure from context alone, with no ground truth at
inference — fewer, coarser levels may force the generator to guess a bigger chunk per step,
which could be intrinsically harder to learn well in a fixed budget, independent of whether
Track B's codebook itself is better. Track C's loss also has more terms to balance (2
cross-entropies + 1 MSE per level vs. 1 cross-entropy for baseline) at the same step count.
Neither explanation was tested against the data; both are plausible next things to check
before concluding Track C doesn't work, rather than that this particular minimal
implementation, step budget, or loss weighting needs more work.

**Not done here:** s=4 Track C, the pseudoinverse (as opposed to MLP) B1 sub-variant, WMT14/
conditional generation, reuse of `models/next_concept.py`'s production generation path
(KV-cache/CFG/flex-attention), seed replication, and any hyperparameter tuning of the
per-level loss weighting — all plausible explanations for the gap above remain untested.

---

## 6. What's intentionally not done, and why

- **This repository, as released, ships no training code** — only `evaluate.py`,
  `benchmark.py`, `generate.py`, and `scripts/eval_*.py`; there is no optimizer, loss, or
  data-pipeline for either stage anywhere in the tree, and the README does not document one.
  §3 and §5's minimal trainers are from-scratch, small-scale stand-ins written for this pass,
  not part of the repo and not a reproduction of the released checkpoints' real training
  recipe (model size, codebook size, step count, and hyperparameters all differ
  substantially — see their own caveats). They're enough to get real trained-vs-untrained
  signal on Tracks A/B/C, not to reproduce plan.md's actual target numbers (≥99.9%
  reconstruction accuracy on WMT14 at full scale, published-checkpoint-level PPL/BLEU).
- **Phases 2–3 of plan.md (end-to-end BLEU/PPL evaluation at scale, wall-clock
  benchmarking) remain unaddressed.** WMT14 was only used for the frozen-checkpoint Tier 1
  probe (§2.2); §3 and §5's trained work used TinyStories only.

## 7. Honest bottom line

The s-sparse Cholesky-OMP reconstruction rule (Track B) is implemented, unit-tested, shown
to beat 1-NN on two real frozen released checkpoints (§2), and — in a small from-scratch
trained ablation (§3) — reached higher reconstruction accuracy and codebook utilization
than baseline/Track A *at half the levels*, matching the spirit of plan.md's stated
success-gate alternative. That headline result held up across a 300→2000-story eval-set
widening (§3), but a clean control (§3.3, a `s=1, K=12` Track B variant) showed roughly
60% of the accuracy margin and ~90% of the utilization margin was actually the
gradient-trained-dictionary-vs-EMA-codebook confound, not the sparsity/depth mechanism —
an earlier attempted fix for this (dead-code restart, §3.2) had failed, but the cleaner
control resolved it with a number attached. A real, smaller, positive effect from the
actual mechanism survives (+3.7pp accuracy, +1.3pp utilization, §3.3); it's also a single
seed at small scale, not plan.md's actual target scale or metric (WMT14
BLEU/reconstruction-accuracy at the published checkpoints' size). The ITAD alignment layer
(Track A) now has **3-seed
evidence** (§3.1) of a small, consistently positive accuracy edge over baseline at matched
training budget (+0.7 to +0.9pp, never crossing zero) — real signal, modest effect size,
not yet at plan.md's target scale either. Both tracks' mechanisms are sound and show real,
somewhat-replicated signal in the intended direction, smaller than the original headline
numbers once the EMA-vs-gradient confound is accounted for (§3.3); neither has been
validated at the scale or on the task plan.md's success gates actually specify.

Track C (§5) is the one genuinely mixed result in this doc, and the most important one not
to round up: Track B's Stage-1 win does not straightforwardly carry over into Stage 2
generation at this scale — the s=2 generator underperformed the s=1 baseline generator at
matched training budget on both code accuracy and reconstruction rel-MSE. Plausible
explanations are named (§5) but none were tested, so this should read as "Track C's first
implementation didn't show a win yet," not "Track C doesn't work" — those are different
claims, and only the first one is supported by what was actually run.
