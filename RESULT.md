# Results: ITAD Alignment & s-Sparse Cholesky-OMP in the NCM Stage 1 Tokenizer

Companion to [`plan.md`](plan.md). Tracks what was actually built and what was actually
measured, on branch `exp/itad-omp-tokenizer` (commit `80b80e5`), against the plan's
Phase 1 (Stage 1 Tokenizer Isolation) goals.

---

## 1. What was implemented

| Component | File | Status |
| :--- | :--- | :--- |
| Track A: `HouseholderAligner` (conditioning-dependent orthogonal rotation) | `models/quant.py` | Implemented, wired into every embedding-table-touching path of `MultiscaleResidualVectorQuantizer`, including the fast-inference monkey-patch in `utils/fast_generation.py` (which previously bypassed it) |
| Track B: `BatchedCholeskyOMP` ($s$-sparse greedy projection via rank-1 Cholesky updates) | `tokenization/cholesky_omp.py` | Implemented |
| Track B wiring: `MultiscaleCholeskyOMPQuantizer` | `models/quant.py`, `utils/registry.py` | Implemented, registered as `multiscale_cholesky_omp_quantizer` |
| Track C (Stage 2 generator adaptation for $s>1$) | — | **Not started** (see §4) |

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
codebook" (the latter needs real training — out of scope here, see §4).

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

- **Track A (ITAD) has no empirical result yet.** The `HouseholderAligner` is a new,
  randomly-initialized module with no trained weights in any released checkpoint —
  running it on a frozen checkpoint (as done for Track B above) would test an untrained
  transform and show nothing meaningful. It is currently validated only by the unit tests
  in §1 (orthogonality, exact self-inversion, gradient flow, fast-path equivalence) — not
  by any measurement of whether it actually improves reconstruction or utilization once
  trained.
- These are reconstruction-rule swaps on an **already-trained, frozen** codebook, not a
  trained OMP-aware codebook. Plan.md's actual Phase 1 ablation — training new tokenizers
  end-to-end under each of (baseline / Track A / Track B) and comparing reconstruction
  accuracy, utilization, and perplexity — has not been run (see §4).

---

## 3. Benchmark / speed-impact results

Not yet run. Phase 3 of plan.md (verifying whether reduced depth $K$ nets out to a
wall-clock speedup after accounting for Cholesky-OMP decoding overhead) is unaddressed.

---

## 4. What's intentionally not done, and why

- **No real training was run.** This repository, as released, ships no training code —
  only `evaluate.py`, `benchmark.py`, `generate.py`, and `scripts/eval_*.py`; there is no
  optimizer, loss, or data-pipeline for Stage 1 anywhere in the tree, and the README does
  not document one. Plan.md's Phase 1 as literally written (train baseline vs. Track A vs.
  Track B tokenizers from scratch and compare) is therefore not executable without first
  writing a full training loop — a materially larger undertaking than everything above,
  and not attempted in this pass.
- **Track C (Stage 2 generator adaptation for $s>1$ support prediction) was not started** —
  it depends on Track B actually being trained first.
- **Phases 2–3 of plan.md (generator training, end-to-end BLEU/PPL evaluation, wall-clock
  benchmarking) are consequently all unaddressed.**

## 5. Honest bottom line

The s-sparse Cholesky-OMP reconstruction rule (Track B) is implemented, unit-tested, and
empirically shown — on two real, independently-released, frozen checkpoints (TinyStories
and WMT14) — to substantially reduce reconstruction error and improve codebook
utilization versus the existing 1-NN rule, *for a codebook that was never trained with it
in mind*. That is meaningful evidence the mechanism is sound, but it is not the same claim
as plan.md's success gate (≥99.9% reconstruction accuracy on WMT14, or matching
TinyStories reconstruction at half the levels) — that gate is about a *trained* system and
cannot be evaluated without the missing training infrastructure. The ITAD alignment layer
(Track A) is implemented and unit-tested for correctness but has no empirical signal
either way yet, for the same reason.
