# Classical Sparse Coding for Coarse-to-Fine Tokenization: An Empirical Study of ITAD Alignment and $s$-Sparse Cholesky-OMP in Next-Concept Modeling

**Branch:** `exp/itad-omp-tokenizer`. Consolidates [`plan.md`](plan.md), [`plan2.md`](plan2.md),
[`plan3.md`](plan3.md), [`TRACK_C.md`](TRACK_C.md), [`RESULT.md`](RESULT.md),
[`RESULT2.md`](RESULT2.md), and [`RESULT3.md`](RESULT3.md) into a single narrative. Every
number below is reproduced from one of those documents (not re-derived); see them for raw
logs, example generations, and file-level detail.

## Abstract

Next-Concept Modeling (NCM) tokenizes text with a multiscale residual vector quantizer — at
each of $K$ hierarchy levels, a residual is matched to its single nearest neighbor (1-NN) in a
level-specific codebook, exactly like RVQ-VAE. We ask whether two classical sparse-coding
techniques from image/video compression — **conditioning-dependent orthogonal dictionary
alignment** (ITAD-style) and **$s$-sparse greedy Orthogonal Matching Pursuit (OMP)** in place
of 1-NN — improve this tokenizer, and whether any such improvement survives into the Stage 2
autoregressive generator that consumes it. We find both techniques **genuinely and robustly
improve Stage 1 reconstruction and codebook utilization**, on frozen pretrained checkpoints and
on tokenizers trained from scratch, confirmed across seeds and explicitly decomposed against a
training-dynamics confound (EMA vs. gradient-trained codebooks). However, across ten controlled
Stage 2 generator variants, **none of these Stage 1 gains reliably produce better free-running
(non-teacher-forced) generation** — several attempts to adapt the generator for OMP's
multi-atom representation make free-running quality markedly worse, one specific fix
(conditioning corruption) induces a repetition-collapse failure mode that superficially scores
*better* on raw perplexity and is only caught by also checking entropy and n-gram repetition,
and the one zero-architecture-change control (ITAD alone) turns out neutral rather than harmful
only after a real measurement bug in our own evaluation code was found and fixed. The central,
repeated finding is that **teacher-forced reconstruction quality and free-running generation
quality are answering different questions** at the scale tested here, and nothing tried in this
study closes that gap.

---

## a. Introduction: Origin and Problem

[NCM](https://arxiv.org/abs/2610.14162) generates text (and other sequences) by first
tokenizing it with a **multiscale residual quantizer**: a sequence of $K$ hierarchy levels,
coarsest first, each level quantizing the residual left over from all coarser levels against a
level-specific codebook via plain 1-nearest-neighbor lookup, then handing the resulting $K$
discrete indices to an autoregressive "next-concept" Transformer (Stage 2) that predicts them
coarse-to-fine, block-diagonal-attention per level. This is architecturally identical to RVQ-VAE
residual quantization — and 1-NN residual quantization is a decades-old baseline in the image
and video compression literature, long since superseded there by two classical refinements:

1. **Iteration-Tuned and Aligned Dictionaries (ITAD)**, which rotate the per-level dictionary
   (or, equivalently, rotate the residual before lookup) by a transform conditioned on the
   already-decoded coarser signal, correcting for the fact that a fixed, context-independent
   codebook is a worse fit once earlier decisions are known.
2. **$s$-sparse Orthogonal Matching Pursuit (OMP)**, which represents each residual as a
   weighted combination of $s > 1$ dictionary atoms chosen greedily, instead of collapsing it to
   the single nearest atom — strictly more expressive for the same codebook, at the cost of a
   support (which atoms) and weight (how much of each) to predict instead of one index.

**The problem this project asks:** do these two off-the-shelf, well-understood improvements to
classical sparse coding transfer to NCM's tokenizer, and — the harder, more interesting
question, since Stage 2's generator architecture is built around predicting exactly one index
per level — does any such gain actually survive into better generated text, not just better
reconstruction?

This matters because NCM's own published ablations (Appendix F.1.1) already hint at an
asymmetry worth stress-testing directly: shrinking the number of hierarchy levels $K$ on
TinyStories barely moves tokenizer reconstruction (≥99.95% regardless of $K$) while generation
quality (Gen. PPL) degrades monotonically and substantially as $K$ shrinks. If reconstruction
and generation can already diverge along one axis ($K$) in the paper's own numbers, it is a
live question whether a tokenizer-side win along a *different* axis (dictionary geometry) would
transfer any better — rather than assuming it does, as `plan.md`'s original framing implicitly
did.

---

## b. Hypothesis and Proposal

**Core hypothesis** (`plan.md` §1): replacing NCM's 1-sparse 1-NN quantization with ITAD-style
alignment and/or $s$-sparse Cholesky-OMP will (1) reduce residual approximation error per scale,
potentially allowing shallower hierarchies; (2) increase codebook utilization, especially on
high-entropy data where the baseline under-uses its vocabulary (WMT14 De–En: 61.89% published
utilization); and (3) do so without necessarily requiring new Stage 2 machinery, if the ITAD
path is used alone.

**Proposed tracks** (`plan.md` §3):

- **Track A — ITAD residual alignment.** Before level-$k$ 1-NN lookup, apply a
  conditioning-dependent orthogonal transform $Q_k(\hat z^{(k-1)})$ to the residual, parameterized
  as a product of Householder reflections whose reflection vectors are produced by a small MLP
  conditioned on the coarser reconstruction so far. Crucially, this keeps Stage 2's interface
  **unchanged** — still exactly one discrete index per level — since alignment only changes
  *which* code 1-NN picks, not the fact that it picks one.
- **Track B — $s$-sparse Cholesky-OMP.** Replace 1-NN with greedy OMP: iteratively pick the atom
  of maximum inner product with the current residual, maintain the Cholesky factor of the
  selected atoms' Gram matrix via rank-1 updates, and solve for the exact least-squares weights
  over the chosen support in $O(s^2 d)$ time. Backward pass holds the discrete support fixed
  (straight-through) and back-propagates the exact analytical gradient of the closed-form,
  ridge-stabilized projection to both encoder and dictionary.
- **Track C — Stage 2 generator adaptation.** Required only when Track B's $s > 1$: the
  generator must now predict $s$ atom indices *and* $s$ continuous weights per position instead
  of one index, with the $B1$ sub-variant (parallel per-slot classification heads in OMP's own
  canonical greedy order, so no permutation-matching problem) proposed as the lower-risk way to
  start before attempting $s=4$.

**Proposed schedule** (`plan.md` §4): Phase 1 isolates Stage 1 tokenizer quality in isolation
(reconstruction accuracy, utilization) before touching generation at all; Phase 2 trains Stage 2
generators with NCM's own train/inference-mismatch mitigation ("conditioning corruption",
Appendix F.3) and a level-loss-weighting sweep; Phase 3 benchmarks end-to-end generation quality
and wall-clock cost. In practice (documented below) Phase 1 produced a clean, confirmed
positive result; Phase 2/3 is where the central complication of this whole study — Stage 1 gains
not transferring — was discovered, and `plan2.md`/`plan3.md` were written mid-stream to
de-confound and chase that complication rather than to execute the original schedule unchanged.

This repository ships no training code at all (only `evaluate.py`/`benchmark.py`/`generate.py`),
so every experiment below runs through small, explicitly-labeled, from-scratch trainers kept in
the session scratchpad (`phase1_train.py`, `phase2_train.py`, `phase2_eval_genppl.py`,
`phase2_diag_mean_alpha.py`) — never by modifying `models/next_concept.py` or `models/vqvae.py`
in place. Production code changes are limited to new, additive classes/methods
(`HouseholderAligner`, `MultiscaleCholeskyOMPQuantizer`, `BatchedCholeskyOMP`,
`support_alpha_to_ncm_input`) plus their registry wiring, covered by 58 passing unit tests
(19 new) that check mechanism correctness (orthogonality, gradient flow, roundtrips) — not
end-to-end generation quality, which only the experiments below can speak to.

---

## c. Experimental Setup and Description of Trials

### c.1 Tier 1 — does OMP beat 1-NN on an already-trained, frozen dictionary? (`RESULT.md` §2)

Before training anything, the cheapest possible test: load a released, pretrained NCM
checkpoint unmodified, feed it real held-out text, non-invasively spy on the exact residuals and
codebook its own 1-NN quantizer sees per level, and compare 1-NN against 4-sparse OMP applied
*post hoc* to those same residuals. This isolates "is OMP a better decision rule for a codebook
someone else already trained" from "does training with OMP find a better codebook in the first
place" (the latter is c.2).

Metric: relative MSE (`mse / signal_power`, scale-invariant across levels) and utilization
(unique codes used / codebook size $V$). Run at $N \in \{4, 1, 20, 300\}$ residual-source stories
on TinyStories to rule out small-sample artifacts in the utilization ratio (utilization is
mechanically capped at `n_residuals / V`, so early small-$N$ ratios were confirmed to be a
sampling artifact, not signal, before trusting the $N{=}300$ numbers), then repeated at $N=300$
on WMT14 De–En (`plan.md`'s designated high-entropy stress case).

### c.2 Phase 1 — trained Stage 1 ablation (`RESULT.md` §3)

A minimal from-scratch VQ-VAE trainer (`phase1_train.py`) trains three small tokenizers on 2,000
real TinyStories stories for 3,000 steps (batch 32, AdamW), evaluated on a held-out 2,000-story
set — deliberately scaled down from the paper's own configuration (embed_dim 64 vs. 384,
codebook $V{=}512$ vs. 4096) for fast iteration, not to match published numbers:

| Variant | Quantizer | $K$ | Codebook dynamics |
| :--- | :--- | --: | :--- |
| `baseline` | RVQ, 1-NN | 12 | EMA-updated, no dead-code restart |
| `track_a` | RVQ + `HouseholderAligner` | 12 | same EMA dynamics as `baseline` |
| `track_b` | Cholesky-OMP, $s=4$ | 6 | `nn.Parameter` dictionary, gradient-trained |

Three follow-up checks were run to close obvious confounds before trusting the headline numbers:

- **3-seed replication of Track A** (seeds 0/1/2), to check the accuracy edge wasn't a
  single-seed fluke.
- **Dead-code restart on `baseline`**, testing the hypothesis that Track B's edge was really
  just "gradient-trained dictionaries populate codebooks faster than EMA" rather than OMP
  itself — by trying to give `baseline`'s EMA codebook the same fast-populate property via
  forced dead-code restarts at two threshold settings.
- **A clean `s=1, K=12` Track B control** (`track_b_s1_k12`, idea from `TRACK_C.md` §1.1): train
  the OMP quantizer itself at the *same* sparsity and depth as `baseline`, isolating
  "EMA → gradient-trained dictionary" (nothing else differs) from "$s{=}1,K{=}12$ →
  $s{=}4,K{=}6$" (OMP mechanism plus halved depth, same dictionary-training mechanism
  throughout) as two separate, additive steps.

### c.3 Track C v1 — first Stage 2 generator adaptation (`RESULT.md` §5, `TRACK_C.md`)

No generator in this repo can consume Track B's $(s$-atom support, $s$-atom weight$)$ output —
`models/next_concept.py` and `MultiscaleCholeskyOMPQuantizer`'s own docstring both say so
explicitly. A new, separate, minimal sequence model (`phase2_train.py`) was built reusing only
the generic `Block`/`LayerNorm`/RoPE primitives from `models/common.py` — a decoder-only
Transformer (3 layers, 128-dim, 4 heads) over `[prefix(1); level_0; …; level_{K-1}]` with
block-diagonal attention per level (mirroring NCM's own key structural property) and RoPE reset
to zero at each level boundary — with two variants:

- `baseline_gen`: one classification head per level (size $V$), consuming the frozen `baseline`
  Stage 1 checkpoint's true codes as teacher-forced conditioning input.
- `track_c_gen`: $s{=}2$ parallel per-slot classification heads (canonical OMP greedy order, so
  no Hungarian-matching problem) plus a small MLP head regressing continuous weights directly —
  plan.md's "B1, lightweight learned MLP" sub-variant, not the pseudoinverse-recovery sub-variant
  (which needs the true per-level residual, not exposed by the frozen tokenizer's public API) —
  consuming a new `track_b_s2` (K=6, s=2) Stage 1 checkpoint.

Both variants are deliberately **unconditional** (one learned constant-token prefix, no real
conditioning text) — this specific trial tests only whether the generator can learn to predict
Track B's multi-atom code structure at all, via teacher-forced code accuracy and relative-MSE
between predicted and true $\hat z$, not story-generation quality yet.

### c.4 Plan2 — de-confounding Track C (`plan2.md`, `RESULT2.md` §1–§2)

The first Track C result (c.3) was negative, with two confounds left untangled: $s{=}2$ itself
vs. the fact that `track_c_gen`'s tokenizer also halved the depth ($K{=}6$ vs. baseline's
$K{=}12$) — and whether the gradient-trained-dictionary advantage already isolated in c.2 helps
generation on its own, with zero multi-atom complexity. Three targeted follow-up trainer runs,
same 3,000-step budget, same real text, same `evaluate()` methodology throughout:

- **P2 / `track_d0_gen`**: pair the already-trained `track_b_s1_k12` checkpoint (gradient-trained
  dictionary, $s{=}1, K{=}12$) with a generator at sparsity 1 — note this still needs the
  support/alpha-style architecture even at $s{=}1$, since `track_b_s1_k12` is still a
  `MultiscaleCholeskyOMPQuantizer`, not literally `baseline_gen`'s single-index interface.
- **P1 / `track_c1_gen`**: train a *new* Track B tokenizer at $s{=}2, K{=}12$ (`track_c1`, same
  depth as `baseline`, not c.3's reduced $K{=}6$) and pair it with a `track_c_gen`-style
  generator — isolating whether c.3's negative result was driven by $s{=}2$, by the $K{=}6$ depth
  cut, or both.
- **P3 / `track_c3_gen`**: a `CoupledMultiAtomHead` architecture change on the exact same
  `track_c1` Stage 1 checkpoint as `track_c1_gen` — head $k{+}1$ now reads
  $h + \mathrm{Proj}(e_k)$, the embedding of head $k$'s (teacher-forced) chosen atom, mirroring
  greedy OMP's own sequential residual-update structure, instead of two heads reading the same
  hidden state independently. Isolates the architecture change alone, holding the Stage 1
  checkpoint and everything else fixed. Verified not to be a silent no-op: `coupling_proj`'s
  gradients are nonzero and well-formed at every level, and it adds only ~4.6% more parameters
  (99,840 of 2,293,272) over the independent-heads version.

### c.5 Free-running generation-quality evaluation (`RESULT2.md` §3, `phase2_eval_genppl.py`)

Every comparison through c.4 is **teacher-forced**: the generator always sees the *true* previous
codes as conditioning context, which structurally cannot reveal whether any rel-MSE difference
survives once the generator must condition on its own, possibly-wrong predictions instead. A
second evaluation script closes this gap the same way NCM's own paper evaluates generation
quality (its Section 4.2): sample **unconditionally, free-running, temperature 1.0, no teacher
forcing** (256 samples, one seed), decode through the frozen Stage 1 decoder, score the resulting
text with a reference LM (`gpt2`, 124M — the paper uses GPT-2-large; this is sized for CPU
feasibility and is only used to compare these variants *against each other*, not to reproduce
the paper's absolute published numbers) for Gen. PPL, and compute mean per-sample unigram
entropy $H$ — the paper's own practice of reporting $H$ *alongside* raw PPL, specifically because
a reference LM scores highly repetitive, low-surprise, degenerate text as artificially
low-perplexity regardless of whether a human would call it good text. This methodological
choice — not an afterthought — turns out to be decisive in c.7 below.

### c.6 Plan3 — conditioning corruption (`plan3.md`, `RESULT2.md` §5)

c.5's result (d.4 below) pointed at none of these generators having been trained with NCM's own
train/inference-mismatch mitigation: during training every level sees the *true* previous codes
as context; during free-running generation it only ever sees its own. `plan3.md` implements and
tests NCM Appendix F.3's verified recipe directly:

- `corrupt_codes(idx, rate_per_level, V)` for `baseline_gen`'s single-index conditioning input:
  per level, independently replace each position's true index with a uniform-random index from
  that level's codebook, at a rate that only affects the conditioning input fed to later levels —
  loss labels stay the true, uncorrupted codes, exactly Appendix F.3's Algorithm 1 step 2.
- `corrupt_support(support, alpha, rate_per_level, V, alpha_noise_scale=0.2)`, the OMP analogue:
  replace support atoms with random ones at the given rate, and — a refinement added after
  independent review of this plan — additionally perturb `alpha` with multiplicative noise
  (`alpha * (1 + N(0, alpha_noise_scale))`) *only* at corrupted slots, rather than leaving `alpha`
  exactly matched to the now-discarded true atom (which would let the model over-learn an exact
  weight that doesn't match what happens at real generation time, when both heads are uncertain
  together).
- Per-level corruption rate: `torch.linspace(1.0, 0.0, K)` — mean exactly 0.5 for any $K$ by
  construction, matching Appendix F.3's verified recipe with no hyperparameter guessing.

Four new checkpoints were retrained with this mechanism, same 3,000-step budget, real text, and
architecture/sparsity/coupling settings as each one's existing uncorrupted counterpart, so every
earlier comparison remains valid untouched: `baseline_gen_corr`, `track_d0_gen_corr`,
`track_c1_gen_corr`, `track_c3_gen_corr`. All nine checkpoints (five uncorrupted + four
corrupted) were then re-scored with c.5's exact free-running methodology.

A **contingency diagnostic** (`phase2_diag_mean_alpha.py`), specified in `plan3.md` in advance
rather than improvised after the fact, was prepared for the case where a corrupted OMP variant
still trailed `baseline_gen_corr`: substitute the model's own predicted `alpha` at generation
time with the true per-level, per-slot mean weight $\bar\alpha_k$ computed over the held-out
validation set (support/index predictions left as the model's own), and re-score. The intent:
if Gen. PPL barely moves, the discrete support head is the bottleneck; if it moves a lot, the
continuous weight head is.

### c.7 Track A, zero-architecture control, and a self-discovered measurement bug (`RESULT2.md` §6)

One clean test remained unexplored: `track_a`'s Stage 1 checkpoint uses the **same** single-index
RVQ interface as `baseline`'s — only the frozen checkpoint differs (ITAD-aligned vs. not) — so it
drops straight into `baseline_gen`'s *unmodified* architecture as a new variant, `track_a_gen`
($K{=}12$, $s{=}1$, no corruption, 3,000 steps, same real text). Unlike every other variant tested
(c.3–c.6), this changes *nothing* structural — no new sparsity, no new coupling, no corruption —
so it isolates whether Track A's already-replicated (c.2, 3 seeds), modest, purely-positive
Stage 1 accuracy edge buys anything in free-running generation, independent of every other
confound examined.

The first run of this test reported `track_a_gen` as mildly *worse* than `baseline_gen` on
free-running Gen. PPL (1,231 vs. 1,119). Before accepting that as a genuine third example of
"Stage 1 gains don't transfer," the free-running sampling code itself was audited line by line —
and a real implementation bug was found: `generate_sample`/`generate_batch`'s custom
autoregressive sampling loop decoded each sampled index via a raw `vq.embeddings[level](idx)`
lookup, silently skipping the conditioning-dependent `HouseholderAligner` inverse-rotation
(`_align_cond` + `_itad_inverse`) that the teacher-forced decode path (`idx_to_z_q`/
`idx_to_ncm_input`, used by every `evaluate()` call in c.3–c.6) correctly applies. This is a
true no-op for every other variant in this study — confirmed by inspecting each checkpoint's
`vq_cfg`, none of which has `itad.enabled=True` except `track_a`'s — but `track_a`'s checkpoint
has real, non-trivial learned rotations (Householder reflection-vector `v0` magnitude ~0.7–0.8,
not near-zero), and decoding the identical random index sequence through the buggy raw-embedding
path versus the correct `idx_to_z_q` path was measured to differ by **7.8% relative MSE**. The
bug was fixed by applying the same `_align_cond`/`_itad_inverse` call, in the same order
`idx_to_z_q` uses, inside both free-running sampling loops, and the fix was regression-checked by
re-running `baseline_gen` afterward: bit-identical to its pre-fix number (1,118.67/4.109),
confirming no other result in this study needed revisiting.

---

## d. Results

### d.1 Stage 1: both ITAD and OMP genuinely improve tokenization

**Frozen-dictionary swap (c.1), $N=300$:**

| Method | TinyStories rel-MSE | WMT14 rel-MSE | TinyStories util. | WMT14 util. |
| :--- | --: | --: | --: | --: |
| 1-NN (original) | 0.603 | 0.788 | 0.517 | 0.232 |
| OMP, $s=4$ | 0.261 | 0.530 | 0.723 | 0.604 |
| **Δ** | **−56.8%** | **−32.8%** | **1.40×** | **2.60×** |

OMP's utilization gain is largest where the 1-NN baseline is most under-using its vocabulary
(WMT14, 23%), consistent with the original hypothesis; its reconstruction-error gain is largest
where the baseline already had more headroom (TinyStories) — the two benefits trade off across
tasks, a nuance `plan.md`'s original framing didn't anticipate.

**Trained-from-scratch ablation (c.2), 2,000 held-out TinyStories stories:**

| Variant | Accuracy | Utilization | Perplexity |
| :--- | --: | --: | --: |
| `baseline` ($K{=}12$) | 87.4% | 75.9% | 280 |
| `track_a` ($K{=}12$, ITAD) | 88.0% | 77.0% | 284 |
| `track_b` ($K{=}6, s{=}4$, OMP) | **96.3%** | **86.7%** | 347 |

Track A's edge replicates across 3 seeds (+0.7, +0.8, +0.9 pp accuracy; noisier +0.1 to +1.3 pp
utilization) — small but real. Track B beats the full-depth baseline at half the hierarchy depth,
matching `plan.md`'s stated success-gate alternative — **but decomposing it cleanly**
(`track_b_s1_k12` control, same mechanism at matched sparsity/depth) shows most of that headline
margin is a training-dynamics confound, not OMP itself:

| Variant | Mechanism | $K$ | $s$ | Accuracy | Utilization |
| :--- | :--- | --: | --: | --: | --: |
| `baseline` | EMA | 12 | 1 | 87.4% | 75.9% |
| `track_b_s1_k12` | gradient-trained dict | 12 | 1 | 92.6% | 85.4% |
| `track_b` | gradient-trained dict | 6 | 4 | 96.3% | 86.7% |

EMA→gradient-trained-dictionary alone: **+5.2pp accuracy, +9.5pp utilization** — the confound,
and the majority of the original margin. $s{=}1,K{=}12 \to s{=}4,K{=}6$ (same mechanism
throughout): **+3.7pp accuracy, +1.3pp utilization** — the real, isolated OMP-plus-halved-depth
effect, smaller than the headline number implied but genuine. (An attempt to instead give
`baseline`'s EMA codebook the same fast-populate property via dead-code restart backfired at
both thresholds tried — 75.9%→15.6%→7.0% utilization, worse not better — a pre-existing bug in
`_restart_dead_codes`'s revival-threshold logic, not pursued further.)

### d.2 Stage 2 teacher-forced: Track C's picture improves once depth is decoupled from sparsity

| Variant | Stage 1 tokenizer | $K$ | $s$ | Code accuracy | Mean rel-MSE |
| :--- | :--- | --: | --: | --: | --: |
| `baseline_gen` | `baseline`, EMA | 12 | 1 | **36.8%** | 0.674 |
| `track_c_gen` | `track_b_s2`, grad-dict | 6 | 2 | 20.9% | 0.694 |
| `track_d0_gen` | `track_b_s1_k12`, grad-dict | 12 | 1 | 21.4% | **0.661** |
| `track_c1_gen` | `track_c1`, grad-dict | 12 | 2 | 13.8% | 0.668 |
| `track_c3_gen` (coupled) | `track_c1`, grad-dict | 12 | 2 | 14.2% | 0.674 |

Once sparsity is decoupled from depth (`track_c1_gen`, $K{=}12$), Track C's $s{=}2$ generator
*does* beat the $s{=}1$ baseline on rel-MSE (0.668 vs. 0.674) — confirming the original negative
result (c.3) was driven by the $K{=}6$ depth cut, not $s{=}2$ itself, as NCM's own level-count
ablation predicted. `track_d0_gen` has the best rel-MSE of all five: the gradient-trained
dictionary alone, with zero multi-atom complexity, already helps. Code accuracy moves in the
*opposite* direction from rel-MSE for the grad-dict variants (13.8–21.4% vs. 36.8%) — these
checkpoints' much higher Stage 1 codebook utilization makes exact-match classification
intrinsically harder even as continuous reconstruction improves, which is why rel-MSE, not raw
accuracy, is treated as the metric comparable across checkpoints with different vocabulary
utilization. Coupling the two OMP heads sequentially (`track_c3_gen`) is a wash-to-slight-regression
on this same metric (+0.35pp accuracy, worse rel-MSE by 0.006) — not a bug (gradients checked
directly, parameter overhead only 4.6%) — but teacher-forced evaluation also teacher-forces the
coupling input itself, so this specifically tests "does access to the *true* previous atom help,"
not "does coupling make free-running generation more robust to its own mistakes."

### d.3 Free-running generation: the central finding

| Variant | $K$ | $s$ | Teacher-forced rel-MSE | **Gen. PPL** (gpt2 ref) | Entropy $H$ |
| :--- | --: | --: | --: | --: | --: |
| `baseline_gen` | 12 | 1 | 0.674 | **1,119** | 4.11 |
| `track_c_gen` | 6 | 2 | 0.694 | 4,168 | 4.08 |
| `track_d0_gen` | 12 | 1 | **0.661** | 4,960 | 4.06 |
| `track_c1_gen` | 12 | 2 | 0.668 | 3,940 | 3.72 |
| `track_c3_gen` (coupled) | 12 | 2 | 0.674 | 3,750 | 3.72 |

On the metric that reflects actual generated text, `baseline_gen` is dramatically better than
every OMP-based variant (3.3–4.4× lower Gen. PPL) — **including `track_d0_gen`, which had the
best teacher-forced rel-MSE of all five.** Teacher-forced rel-MSE does not predict free-running
generation quality here; the ranking partially inverts. One result does hold up in the direction
d.2 would not have predicted: `track_c3_gen` (coupled) beats `track_c1_gen` (independent) here
(3,750 vs. 3,940 PPL) despite being a teacher-forced wash — consistent with coupling helping
specifically with graceful recovery from the model's own earlier mistakes, the one thing
teacher-forced evaluation structurally cannot measure. Modest, single-seed, not decisive alone.

### d.4 Conditioning corruption: closes the gap for one variant, induces repetition collapse for two others

| Variant | Corrupted? | Teacher-forced rel-MSE | **Gen. PPL** | Entropy $H$ | Word-repeat rate |
| :--- | :--- | --: | --: | --: | --: |
| `baseline_gen` | no | 0.674 | 1,119 | 4.11 | 15–17% |
| `baseline_gen_corr` | yes | 0.776 | 1,776 | **4.32** | 4% |
| `track_d0_gen` | no | 0.661 | 4,960 | 4.06 | 10–11% |
| `track_d0_gen_corr` | yes | 0.678 | *228 (artifact)* | *2.54* | **43–52%** |
| `track_c1_gen` | no | 0.668 | 3,940 | 3.72 | 15–20% |
| `track_c1_gen_corr` | yes | 0.678 | 2,575 | 3.33 | 18–26% |
| `track_c3_gen` (coupled) | no | 0.674 | 3,750 | 3.72 | 18–20% |
| `track_c3_gen_corr` | yes | 0.681 | *455 (artifact)* | *2.74* | **50–51%** |

Taken at face value, `track_d0_gen_corr` (228) and `track_c3_gen_corr` (455) both beat
`baseline_gen`'s 1,119 by a wide margin — the primary success criterion, read literally. It does
**not** survive the entropy/repetition check this study's methodology (c.5) specifically exists
to apply: both "wins" come with entropy collapsing in lockstep and a word-repeat rate of
43–52%, versus 4% for the one corrupted variant that didn't collapse and 10–20% for every
uncorrupted counterpart. The generations confirm it directly — e.g.
*"...continued continued continued continued continued folder continued continued stood caught
caught..."* A reference LM scores highly repetitive text as artificially low-perplexity
regardless of quality, so these two raw numbers are not measuring what Gen. PPL was chosen to
measure: **conditioning corruption, at this rate/noise-scale, pushed the richest-decision-surface
OMP variants (s=1 grad-dict and coupled s=2) into repetition collapse, not graceful error
recovery.**

`track_c1_gen_corr` is the one variant whose improvement looks genuinely at least partly real —
substantial PPL improvement (3,940→2,575) without the extreme entropy collapse, repeat rate only
rising mildly — but it still clearly trails `baseline_gen`. And corruption is not generically
useful nor cleanly OMP-specific: `baseline_gen`'s own corrupted variant got *worse* on raw PPL
(+59%) but in a non-degenerate way (entropy rose, repeat rate fell) — it has less decision
complexity to begin with, so corruption mostly just adds training noise for it.

The contingency diagnostic (substituting the true mean weight $\bar\alpha_k$ for `track_c1_gen_corr`'s
predicted `alpha`) collapsed Gen. PPL to 9.92 and entropy to 0.94 — the most degenerate result in
the whole study (*"...inside inside inside inside...perfect perfect perfect..."*). Read
literally against `plan3.md`'s stated decision rule, a swing this large says "the weight head is
the bottleneck." The more defensible reading, given the repetition-collapse pattern already
established above, is different: flattening `alpha` to a position-independent constant destroys
real, necessary, position-varying information, producing an even worse version of the *same*
degenerate mode — the diagnostic shows the weight head is load-bearing, not that it cleanly
isolates index error from weight error the way it was designed to.

### d.5 Track A control, and the measurement bug it uncovered

| Variant | Teacher-forced accuracy | Teacher-forced rel-MSE | **Gen. PPL** | Entropy $H$ |
| :--- | --: | --: | --: | --: |
| `baseline_gen` | 36.8% | 0.674 | 1,119 | 4.109 |
| `track_a_gen` (as first measured, **bug-affected**) | 36.7% | 0.611 | ~~1,231~~ | ~~4.089~~ |
| `track_a_gen` (corrected) | 36.7% | **0.611** | **1,153** | 4.111 |

As described in c.7, the first measurement was wrong — the free-running sampling loop silently
skipped `track_a`'s active ITAD inverse-rotation, a bug that does not affect any other result in
this document (verified: no other tested Stage 1 checkpoint has ITAD enabled, and `baseline_gen`
re-scored identically after the fix). Corrected, `track_a_gen` is **essentially tied** with
`baseline_gen` on free-running generation (1,153 vs. 1,119, within sampling noise at $N{=}256$;
entropy and word-repeat rate both unremarkable, no collapse) while clearly ahead on
teacher-forced rel-MSE (0.611 vs. 0.674 — the best of any variant in this study besides
`track_d0_gen`'s 0.661). This is the cleanest data point in the study precisely because it
changes nothing structural (no new sparsity, coupling, or corruption) — and the corrected
verdict is **neutral transfer**, not the regression originally (and incorrectly) reported: a
real Stage 1 improvement that, once correctly measured, neither helps nor hurts free-running
generation, reinforcing — now for the right reason — that teacher-forced rel-MSE still isn't a
reliable *predictor* of free-running quality, in either direction.

---

## e. Conclusion and Future Work

**What is established, with high confidence:** both ITAD-style conditioning-dependent dictionary
alignment and $s$-sparse Cholesky-OMP genuinely improve Stage 1 tokenization — lower
reconstruction error, higher codebook utilization — on real frozen pretrained checkpoints (d.1,
two datasets) and when trained from scratch (d.1, 3-seed replication for Track A; an explicit,
clean decomposition for Track B separating the real OMP-plus-depth effect, +3.7pp accuracy, from
a larger EMA-vs-gradient-dictionary training-dynamics confound that the original headline number
conflated with it).

**What is also established, with equal confidence, and is the more important result of this
study:** none of that reliably transfers into better free-running generation at the scale
tested. Across ten controlled Stage 2 variants, the plain, unmodified single-index EMA-codebook
baseline remains the best free-running generator found. Three specific, qualitatively different
failure modes were documented along the way, not just one: (1) richer multi-atom decision
surfaces (more sparsity, different codebook dynamics) make free-running generation *worse*, even
when teacher-forced reconstruction is simultaneously *better* (d.3); (2) a targeted, by-the-book
fix for exactly this kind of train/inference mismatch (conditioning corruption, following NCM's
own Appendix F.3 recipe precisely) can induce a repetition-collapse mode that *looks* like a
dramatic win on raw perplexity alone and is only caught by also checking entropy and n-gram
repetition (d.4) — a direct, concrete demonstration of why the paper reports both metrics
together; (3) a zero-architecture-change control that should have been the cleanest possible
test of "does a real Stage 1 gain transfer" instead first surfaced a genuine measurement bug in
this study's own evaluation code, which, once fixed, revealed the honest answer is "neutral,"
not "harmful" (d.5) — a reminder that an apparently clean negative result still warrants auditing
the measurement itself before trusting it.

**What remains open.** Why Stage 1 reconstruction fidelity does not transfer to generation
quality here is not causally isolated by anything in this study — several plausible,
non-exclusive contributors were named along the way (denser Voronoi partitioning and continuous
projection weights widening the exposure-bias surface for a small Transformer; the generator
backbone and training budget being very small — 3,000 steps, 2,000 training stories, 1.4–2.3M
parameters — relative to NCM's own published configuration) but none was isolated as *the*
explanation, as opposed to a contributing factor among several.

**Future work**, roughly in order of expected informativeness per unit of additional compute:

1. **Scale check.** Repeat the sharpest single comparison (`baseline_gen` vs. `track_a_gen`,
   or `baseline_gen` vs. `track_d0_gen`) at a materially larger step count/model size/data
   volume, to test whether the teacher-forced/free-running divergence is a toy-scale artifact of
   this study's deliberately minimal trainers, or a property of the mechanism itself. This is the
   single highest-leverage open question, since every result above was produced at one small,
   fixed scale.
2. **Repetition-collapse mitigation independent of tokenizer choice.** d.4's collapse was induced
   by training-time corruption, but the failure mode (highly repetitive free-running sampling)
   may be addressable at sampling time instead — nucleus sampling, a repetition penalty, or a
   lower/scheduled corruption rate (e.g. `linspace(0.25, 0.0, K)`, mean 0.125, as proposed in
   `TRACK_NEXT.md` §2's Track C-2) — worth a small, cheap sweep before concluding corruption is a
   dead end for the richer OMP variants.
3. **Discrete weight quantization.** d.4's contingency diagnostic showed `alpha` cannot be
   trivially flattened to a constant; a middle ground — quantizing `alpha` to a small number of
   discrete gain bins (4–8), as speculated in `RESULT3.md` §3.2 — was never actually tried and
   would test whether *some* simplification of the continuous weight head is possible without
   the full collapse seen here.
4. **WMT14 / cross-domain stress test.** Everything past c.1 is TinyStories-only. Tier 1 (d.1)
   showed OMP's benefit profile differs by dataset (bigger utilization gain, smaller
   reconstruction gain on WMT14) — untested whether that same trade-off reappears once a tokenizer
   is actually *trained* on WMT14, or in the free-running generation results. Needs a genuine
   WMT14 training split (what's downloaded in this repo is the 3,003-document test set already
   used for Tier 1's own evaluation — training on it risks leakage).
5. **Latency/throughput accounting.** `plan.md` Phase 3 and `TRACK_C.md` §1.3's proposed
   micro-benchmark (baseline embedding lookup vs. Track B's gather-plus-Cholesky-solve decode at
   $B \in \{1, 16, 32\}$) was never run. Moot until a variant actually wins on generation quality,
   per `TRACK_NEXT.md` §4's own decision rule — but is the natural last gate before treating any
   depth-reduction result as a genuine systems win, not just a modeling one.
6. **More seeds, more samples.** Every free-running number in d.3–d.5 is one seed, 256 samples,
   against a 124M reference LM — adequate for ranking variants against each other, as repeatedly
   noted throughout, but not for tight confidence intervals (several comparisons, notably d.5's
   corrected result, are close enough that seed noise is a live concern) or for reproducing the
   paper's own published absolute numbers (GPT-2-large, 5 seeds).
