# plan2.md: Next-Phase Experimentation Plan

Companion to [`plan.md`](plan.md), [`TRACK_C.md`](TRACK_C.md), and [`RESULT.md`](../results/RESULT.md).
Synthesizes `TRACK_NEXT.md` — a parallel agent's next-phase proposal — with
direct verification against the NCM paper (arXiv:2610.14162), and reprioritizes accordingly.

## Context

`RESULT.md` §3 trained three small Stage 1 tokenizers from scratch: Track B (s=4, K=6) beat
full-depth baseline/Track A at half the levels. §3.3 decomposed that margin cleanly: ~60% of
the accuracy edge and ~90% of the utilization edge was a gradient-trained-dictionary-vs-EMA
training-dynamics confound, not the OMP mechanism — a smaller real effect survives (+3.7pp
accuracy, +1.3pp utilization). §5 then built the actual Track C generator adaptation (s=2,
K=6) and found it underperforms a plain s=1, K=12 generator at matched training budget —
the Stage 1 reconstruction win did not carry over into generation.

Checking the NCM paper directly (not available when `RESULT.md` §5 was written) corroborates
the leading hypothesis for why: Appendix F.1.1's own level-count ablation on TinyStories shows
generation quality (Gen. PPL) degrading monotonically as K shrinks (K=32→4: ~80→~300), while
tokenizer reconstruction stays ≥99.95% regardless of K. That's the same asymmetry — fewer
levels barely hurts reconstruction but does hurt generation — that plausibly explains Track
C's result, independent of whether s=2 itself is a problem. This plan's top priority is
testing that directly.

## Priorities, highest first

### P1 — C-1: decouple sparsity from depth

Train Track B at **s=2, K=12** (the baseline/Track A schedule, not the reduced K=6 schedule)
and pair it with a `track_c_gen`-style generator (support heads + alpha regression), same
training budget as everything in `RESULT.md` §3/§5. Compares against `baseline_gen` (s=1,
K=12) and the original `track_c_gen` (s=2, K=6).

**What it isolates:** whether §5's negative result was driven by predicting 2 atoms per
position (s=2), by halving the depth (K=6), or both — with the paper's own F.1.1 ablation
suggesting depth is the more likely culprit.

### P2 — D0: does the gradient-trained dictionary alone help generation?

Pair the already-trained `track_b_s1_k12` checkpoint (s=1, K=12, gradient-trained dictionary,
92.6% Stage 1 accuracy vs. baseline's 87.4% — `RESULT.md` §3.3) with a generator at sparsity=1,
reusing the same support/alpha-generalized architecture as `track_c_gen` (this checkpoint is
still a `MultiscaleCholeskyOMPQuantizer`, so it needs that interface even at s=1 — not literally
the unmodified `baseline_gen` architecture, contra `TRACK_NEXT.md`'s framing, though cheap
either way since the checkpoint already exists).

**What it isolates:** whether Stage 1's gradient-dict accuracy gain alone, with zero
multi-atom complexity and zero depth change, already improves generation over `baseline_gen`.

### P3 — C-3: `CoupledMultiAtomHead` (sequential slot conditioning) — done, null result, see `RESULT2.md` §2

`phase2_train.py`'s two support heads currently read the same hidden state independently —
head 2 never sees what head 1 picked, even though greedy OMP's 2nd atom is chosen specifically
to explain the residual *after* the 1st is subtracted, i.e. the two are strongly coupled.
Fix: `logits_2 = W_2(h + Proj(e_1))`, conditioning head 2 on head 1's (teacher-forced or
sampled) atom embedding. Retrain `track_c_gen` with this change and compare against the
original independent-heads version. Run after P1/P2 since it's a real architecture change,
not just a training-config run — worth doing once P1/P2 show whether depth or head-coupling
is the bigger lever.

If pursued, also adopt the now-precisely-verified conditioning-corruption recipe (Appendix
F.3: mean rate 0.50, linearly decreasing across levels) rather than guessing hyperparameters.

### P4 — free-running generation quality check — done, see `RESULT2.md` §3

Added after P1-P3: all teacher-forced comparisons above can't show whether any of these
differences produce better real text under free-running (not teacher-forced) generation.
Result: `baseline_gen` is dramatically better than every OMP-based variant on reference
Gen. PPL — including `track_d0_gen`, which had the best teacher-forced rel-MSE of all
five. Teacher-forced rel-MSE is not a reliable proxy for generation quality here. This
promotes conditioning corruption (previously folded into P3's "if pursued" list) to the
clear next priority — see `RESULT2.md` §3 for the full reasoning.

### Deprioritized for now

- **C-2's level-weighting half**: the paper's own ablation (Appendix F.2.3) shows Gen. PPL on
  TinyStories is flat (18.9–19.0) for α∈[0,1] — low expected payoff on this dataset specifically.
- **D1** (wire `HouseholderAligner` into `MultiscaleCholeskyOMPQuantizer`): real new code, not
  just a training run — worth it only once P1-P3 show the OMP-generator path is worth investing
  in further.
- **D2** (WMT14 stress test): needs a real WMT14 *train* split — what's downloaded
  (`data/wmt14/`) is the 3003-doc *test* set used for Tier 1's eval, so training on it risks
  leakage. Needs a new data pipeline, bigger scope than P1-P3.
- **Priority 3 latency benchmark**: both `TRACK_C.md` and `TRACK_NEXT.md` gate this on a
  generation-quality win existing first — sequence it after, not before.

## Execution

Results get recorded in [`RESULT2.md`](../results/RESULT2.md) as they're run, not duplicated here —
this file is the plan, not the log.
