# plan3.md: Conditioning Corruption — Closing the Teacher-Forced vs. Free-Running Gap

Companion to [`plan2.md`](plan2.md) and [`RESULT2.md`](../results/RESULT2.md).

## Context

`RESULT2.md` §3 found that none of plan2.md's teacher-forced rel-MSE improvements (P1/P2)
translated into better free-running generation quality — `baseline_gen` is dramatically
better than every OMP-based variant on reference Gen. PPL (3.3–4.4× lower), including
`track_d0_gen`, which had the *best* teacher-forced rel-MSE of all five. Teacher-forced
rel-MSE is not a reliable proxy for free-running generation quality here.

The likely cause, named throughout this work (`RESULT.md` §5, `TRACK_C.md` §3, confirmed
independently by another agent's review) but never tested until now: none of these
generators were trained with conditioning corruption. During training, every level sees
the *true* previous codes as context; during free-running generation it only ever sees
its own, possibly-wrong ones. The OMP-based variants' higher Stage 1 utilization
(`RESULT.md` §3.3) means more plausible-looking wrong codes for errors to compound
through — exactly the train/inference mismatch Appendix F.3 of the NCM paper names as the
reason NCM uses corruption at all.

## Goal

Test whether the verified conditioning-corruption recipe (Appendix F.3: mean rate 0.50,
linearly decreasing across levels) closes or narrows the free-running generation-quality
gap — evaluated via the same Gen. PPL / entropy metric from `RESULT2.md` §3, not
teacher-forced rel-MSE, which §3 showed is not trustworthy for this question.

## Implementation

### Corruption mechanism (new code in `phase2_train.py`)

- `corrupt_codes(idx, rate_per_level, V)` — for `baseline_gen` (RVQ): per level,
  independently replace each position's true index with a uniform-random index from that
  level's codebook at the given probability, used only to build the *conditioning input*
  fed to later levels. Loss labels stay the uncorrupted true codes — exactly Algorithm 1
  step 2 of the NCM paper ("uniformly replace codes to obtain r̃, keeping ground-truth
  codes intact as labels").
- `corrupt_support(support, alpha, rate_per_level, V, alpha_noise_scale=0.2)` — analogous
  for the OMP variants: replace support atoms with random ones at the given rate.
  Recomputing the exact alpha for a swapped atom would need the true per-level residual,
  which isn't exposed by the frozen tokenizer's public API without a further `quant.py`
  change, same limitation already noted for the B1 pseudoinverse sub-variant in
  `RESULT.md` §5 — so instead, at corrupted positions only, perturb `alpha` with
  multiplicative noise (`alpha * (1 + N(0, alpha_noise_scale))`). Point raised by another
  agent's review of this plan: leaving `alpha` exactly matched to the true (now-discarded)
  atom would let the model over-learn the exact norm of `alpha*` even where the support
  itself is deliberately wrong, which doesn't match what happens at generation time (both
  the index and weight head's own predictions are uncertain together). Uncorrupted
  positions keep `alpha` untouched.
- Per-level rate: `torch.linspace(1.0, 0.0, K)` — has mean exactly 0.5 for any K by
  construction, matching Appendix F.3's verified recipe with no extra hyperparameters to
  guess.
- Applies only when building the training-time conditioning input. `evaluate()` (teacher-forced,
  for continuity with §1/§2) and the free-running generator (already non-teacher-forced by
  construction) are both unaffected — matches the paper's own train-only use of corruption.

### Variants to retrain

New, separate checkpoints — existing uncorrupted ones stay untouched, so every comparison
already in `RESULT2.md` remains valid:

| New variant | Base (unchanged architecture/Stage 1 ckpt of) | Why |
| :--- | :--- | :--- |
| `baseline_gen_corr` | `baseline_gen` | Control: does corruption help the simplest variant too, or mainly close the gap for OMP variants specifically? |
| `track_d0_gen_corr` | `track_d0_gen` | Best teacher-forced rel-MSE, worst free-running PPL — the single most informative test of whether corruption explains that gap. |
| `track_c1_gen_corr` | `track_c1_gen` | The s=2, K=12 architecture. |
| `track_c3_gen_corr` | `track_c3_gen` | Coupled-heads architecture on top of it — also the one case where §3 already saw coupling help free-running quality despite a teacher-forced wash. |

Same step budget (3000), same real text, same architecture/sparsity/coupling settings as
each variant's existing counterpart — corruption is the only difference, isolating its
effect cleanly.

## Evaluation

Re-run `phase2_eval_genppl.py` (N=256, `gpt2` reference, unchanged methodology) on all 4
new checkpoints, reported alongside the existing 5 in one table. Teacher-forced code
accuracy/rel-MSE also reported for continuity, but Gen. PPL is what decides whether this
worked.

## Success criteria

- **Primary:** does `track_d0_gen_corr` and/or `track_c1_gen_corr`/`track_c3_gen_corr`'s
  Gen. PPL close substantially toward, or beat, `baseline_gen`'s 1,119?
- **Secondary, for correct interpretation either way:** does corruption change
  `baseline_gen_corr`'s own Gen. PPL by a similar margin? If so, corruption is a generically
  useful training technique here, not something that specifically rescues the OMP path —
  an important distinction the primary comparison alone can't make.

## If the gap narrows but doesn't close: index error vs. weight error

Contingency diagnostic (also from the same review), ready to run immediately rather than
re-derive later, if `track_d0_gen_corr` (or the s=2 variants) still trails `baseline_gen_corr`
after corruption: re-evaluate that checkpoint's free-running generation with its predicted
`alpha` replaced by the per-level mean weight `ᾱ_k` (TRACK_C.md §1.2's projection-weight
sensitivity test, reused here as a diagnostic rather than an architecture choice). If Gen.
PPL barely changes, the remaining gap is the discrete index predictions; if it changes a
lot, the continuous weight head is the bottleneck, not the support head — a 5-minute check
that tells us which half of B1 to focus on next, before designing anything new.

## Out of scope for this pass

- Tuning the corruption rate/schedule beyond the verified recipe (no sweep).
  `alpha_noise_scale=0.2` is an unverified, reasonable-default choice (unlike the rate/schedule,
  the paper doesn't describe corrupting continuous weights at all — this is this plan's own
  adaptation) — not swept either.
- Combining corruption with conditioning on the model's own actual errors (the paper's
  Appendix F.3 explicitly leaves this to future work too).
- WMT14, s=4, any production-architecture (`models/next_concept.py`) integration — same
  scope boundaries as `plan2.md`.
