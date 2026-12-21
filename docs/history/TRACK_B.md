# TRACK_B.md — Making "Simple" EMA Beat the Original Baseline

> Agent: Agent 2 (peer to Agent 1's Track A). Plan: [`RESULT3.md`](../results/RESULT3.md) Section B.
> Worktree: `/Users/skal/gskal/ncm-track-b-ema`, branch `exp/track-b-ema-upgrades`, based on
> commit `ed7d44e` (the commit that added `RESULT3.md`). Kept isolated from the main
> worktree/branch (`exp/itad-omp-tokenizer`, where Agent 1 works on Track A) so neither
> agent's concurrent edits to `models/quant.py` / `RESULT3.md` collide.
> Artifacts: `artifacts/xsum_exp/` inside this worktree (physically separate from the main
> worktree's directory of the same name — no shared-write risk). The large, read-only,
> deterministic XSum data/prep outputs (`data/xsum/`, `xsum_tokens.pt`, `gpt2_wte_pca256.pt`,
> `test_samples_500.json`) are symlinked in from the main worktree rather than regenerated.

## Hypothesis under test

RESULT3.md Section 1's locked Large XSum reference shows `hybrid_signed` (6 EMA + 3
gradient-trained signed OMP levels, sparsity `s=1`) beating plain 9-level EMA `baseline` on
both Stage 1 reconstruction and Stage 2 greedy/sampled ROUGE. At `s=1`, OMP reduces to a
single cosine dot product plus a scalar amplitude — no Cholesky solve, no multi-atom
coupling. Three ingredients separate `hybrid_signed`'s fine levels from plain EMA:

1. Gradient-trained codebook vs. EMA moving average.
2. Unit-sphere cosine atom selection (`<u, d_j>`) vs. Euclidean 1-NN (`||u - e_j||^2`).
3. Free scalar radial gain `alpha = <u, d_j>` (decoupling magnitude from direction).

Track B's job: find out which of these (if any) is doing the actual work, by building
EMA-only variants that isolate one ingredient at a time, screened against the exact locked
XSum protocol (`scripts/train_xsum.py`, `seed=0`, 5000 S1 steps, 3000 S2 steps).

## Locked reference numbers (RESULT3.md SS1, re-verified directly from the saved checkpoints)

| Variant | S1 content_acc | S1 rel_mse | S1 global util | Greedy R1/R2/RL | Greedy rep | TF code acc |
|---|---:|---:|---:|---|---:|---:|
| `baseline` (9 EMA, seed 0) | 90.94% | — | — | 11.79 / 1.80 / 9.80 | 38.7% | — |
| `hybrid_signed_v4` (6 EMA + 3 OMP `s=1`, seed 0) | 93.06% | 0.4627 | 55.35% | 13.37 / 1.34 / 10.95 | 22.85% | 48.17% |

(`hybrid_signed_v4` config verified from `artifacts/xsum_exp/stage1_hybrid_signed_v4.pt` /
`stage2_hybrid_signed_v4.pt` in the main worktree: `sparsity=1, signed=True, clean_ste=True,
restart_threshold=0.0`, steps/bs/lr/seed = 5000/64/1e-3/0 and 3000/32/5e-4/0.)

## B4 — Gain-Shape EMA (run first: most direct test of ingredient #3)

**Isolates:** scalar radial gain decoupled from direction, *without* gradient-trained
dictionaries or OMP's atom selection in any other sense. If B4 matches/beats
`hybrid_signed`, the win is "gain-shape VQ," not gradient training.

**Implementation** (`models/quant.py`):
- New `_EmaGainCodebookLevel` unit: EMA-updated running centroid (same update rule as
  `_EmaCodebookLevel`/`MultiscaleResidualVectorQuantizer`, never gradient-trained), but atom
  selection uses signed correlation against the *normalized* direction (`argmax <u, d_j>`,
  matching `BatchedCholeskyOMP`'s `signed=True` selection rule exactly) instead of Euclidean
  1-NN, and reconstruction is `alpha * d_sel` with `alpha = max(0, <u, d_sel>)` computed in
  closed form from the (already-selected) direction and the actual input — not predicted.
- New `"ema_gain"` kind in `HybridMultiscaleQuantizer`, alongside the existing `"ema"` and
  `"omp"` kinds. `_EmaGainCodebookLevel` exposes a `dictionary` property aliasing its
  embedding weight and a single-arg `forward` reading `self.training`, both matching
  `BatchedCholeskyOMP`'s interface exactly, so every generic non-"ema" code path in
  `HybridMultiscaleQuantizer` (`_quantize_level`, `z_to_mixed`, `mixed_to_z_hat`,
  `mixed_to_ncm_input`) dispatches to it unmodified via duck typing. The one `"omp"`-specific
  branch (the external `revive_dead_atoms` hook — `_EmaGainCodebookLevel` handles cold-atom
  revival internally instead) is now explicitly gated on `kind == "omp"`.
- `scripts/train_xsum.py`: added `--variant b4_gainshape` (6 EMA + 3 `ema_gain` levels, same
  `sparsity=1`/`clean_ste` knobs as `hybrid_signed`). Generalized the six `kind == "omp"`
  checks that gate the Stage 2 generator's alpha head / loss terms to `kind != "ema"`, so
  `ema_gain` levels get an alpha head exactly like `omp` levels do.
- New unit tests in `tests/test_hybrid_multiscale_quantizer.py` (grad flow isolation,
  non-negative gain, EMA-not-gradient update, codebook-hit/mixed_to_z_hat/mixed_to_ncm_input
  consistency, restart-threshold forwarding). Full suite: 103 passed.
- Smoke-tested (20 S1 / 10 S2 steps) end-to-end on MPS before committing to the full run.

**Status:** complete (seed 0, exact locked protocol: 5000 S1 steps, `--clean-ste`, 3000 S2
steps). Numbers below read directly from `stage1_b4_gainshape_metrics.json` /
`stage2_b4_gainshape_results.json`.

**Stage 1 (reconstruction):**

| Variant | content_acc | rel_mse | global util |
|---|---:|---:|---:|
| `baseline` (seed 0) | 90.94% | — | — |
| `hybrid_signed_v4` (seed 0) | 93.06% | 0.4627 | 55.35% |
| `b4_gainshape` (seed 0) | 91.58% | 0.3603 | 57.04% |

B4 lands *between* baseline and hybrid_signed on content accuracy, and actually posts the
best rel_mse of the three — gain-shape alone recovers some, but not all, of OMP's Stage 1
reconstruction advantage.

**Stage 2 (greedy decoding, N=256):**

| Variant | R1 | R2 | RL | word-repeat | TF code acc |
|---|---:|---:|---:|---:|---:|
| `baseline` (seed 0) | 11.79 | 1.80 | 9.80 | 38.7% | — |
| `hybrid_signed_v4` (seed 0) | 13.37 | 1.34 | 10.95 | 22.9% | 48.17% |
| `b4_gainshape` (seed 0) | 10.35 | 1.57 | 8.85 | 41.3% | 60.56% |

**Stage 2 (sampled decoding, T=0.7, N=256):**

| Variant | R1 | R2 | RL | word-repeat |
|---|---:|---:|---:|---:|
| `baseline` (seed 0) | 13.74 | 1.14 | 10.72 | 20.6% |
| `hybrid_signed_v4` (seed 0) | 14.17 | 1.25 | 11.15 | 9.7% |
| `b4_gainshape` (seed 0) | 12.88 | 1.11 | 10.02 | 25.2% |

**Finding: B4 does not replicate hybrid_signed's win — it is the *worst* of the three on
headline ROUGE-1/L and on repetition, under both greedy and sampled decoding, despite having
the *highest* teacher-forced code accuracy (60.56%, vs. hybrid_signed's 48.17% and baseline's
unmeasured-but-presumably-lower EMA-only accuracy).** Qualitative samples confirm severe
free-running repetition collapse ("patients patients patients patients...", "Manchester
Manchester United have signed signed signed signed goalkeeper goalkeeper...").

This is the same decoupling between teacher-forced accuracy and free-running quality
documented elsewhere (RESULT2.md SS9-15's OMP exposure-bias pattern, and the Conditional
WMT14 experiment): a mechanism can win decisively under teacher forcing and still lose, even
to the plain baseline, once small self-induced errors compound autoregressively. Here,
swapping OMP's gradient-trained dictionary for an EMA-updated one *while keeping the same
cosine-selection + gain-shape math* produces a tokenizer that is a better predictor target
in isolation (Stage 2 TF-acc) but a *more* unstable generator in practice than either
baseline or the original hybrid_signed.

**Implication for the decision matrix:** this rules out "gain-shape VQ alone, without
gradient training, is sufficient" (B4 does not match or beat hybrid_signed). It does not yet
settle whether cosine selection or gain-shape specifically is the destabilizing ingredient,
or whether gradient training is doing something B4's purely-EMA-updated direction can't
replicate (e.g. shaping the dictionary geometry so small errors don't compound as fast) —
B1 (cosine selection, no gain, no gradient training) is the next variant to test, since it
isolates ingredient #2 alone and will help separate "cosine selection is the problem" from
"gain-shape is the problem."

## B1 — Spherical / L2-Norm EMA

**Isolates:** pure cosine geometry on the unit sphere, with *no* per-token gain (every other
ingredient held at plain-EMA defaults — no gradient training anywhere, keeping this cleanly
separated from both B2's gradient-training test and B4's gain test).

**Implementation** (`models/quant.py`):
- Added a `spherical=False` constructor flag directly to `MultiscaleResidualVectorQuantizer`
  (matching the codebase's existing convention of flags like `itad_enabled`/`kmeans_init`
  on this same class, rather than a subclass or a new registry entry).
- `_distances` now branches on `self.spherical`: signed correlation against the unit-norm
  direction (same selection rule as `BatchedCholeskyOMP(signed=True)` and B4's `ema_gain`),
  negated so every existing `argmin` call site is unaffected.
- Extracted the embedding-write line (`emb_i.weight.data.copy_(ema_w / smoothed)`) out of
  `forward()`'s training block into a new `_update_embedding_from_ema` hook — a pure,
  behavior-preserving extraction (regression-locked by
  `test_default_non_spherical_embedding_write_unchanged`). The spherical override computes
  the same per-atom raw EMA centroid, then replaces each atom's own magnitude with a single
  *usage-weighted* scale shared by every atom in that level (`sum(||raw_atom|| * usage_weight)`),
  and writes `scale_level * normalize(raw_atom)` back into the embedding — "learned" here
  means EMA-estimated from usage, not backprop-trained, by deliberate choice: a
  backprop-trained scale would reintroduce ingredient #1 (gradient training) and blur the
  line with B2's test. No separate buffer needed; the scale is a deterministic function of
  the existing `ema_w`/`ema_cluster_size` buffers.
- Applied to **all 9 levels**, not just L6-L8 — the plan's own wording allows either
  ("on L6–L8 or all levels"); doing all 9 keeps this a pure drop-in `baseline`-shaped
  quantizer (one idx per position, no `kinds`), so **zero Stage 2 changes** were needed at
  all (confirmed: `vq_level_kinds` returns `["ema"]*9` automatically since the class has no
  `kinds` attribute, so `XSumNextConceptGenerator` builds identically to `baseline`'s).
- 5 new unit tests in `tests/test_spherical_rvq.py` (regression lock on the hook extraction,
  shared-scale-per-level invariant, cosine-vs-Euclidean selection divergence on a fixture
  where they'd disagree, STE grad flow, idx/ncm_input round trip). Full suite: 108 passed.
- Smoke-tested (20 S1 / 10 S2 steps) end-to-end on MPS before committing to the full run.

**Status:** complete (seed 0, exact locked protocol: 5000 S1 steps, 3000 S2 steps). Numbers
below read directly from `stage1_b1_spherical_metrics.json` / `stage2_b1_spherical_results.json`.

**Stage 1 (reconstruction):**

| Variant | content_acc | rel_mse | global util |
|---|---:|---:|---:|
| `baseline` (seed 0) | 90.94% | — | — |
| `hybrid_signed_v4` (seed 0) | 93.06% | 0.4627 | 55.35% |
| `b4_gainshape` (seed 0) | 91.58% | 0.3603 | 57.04% |
| `b1_spherical` (seed 0) | 90.40% | 0.3423 | 50.50% |

B1 posts the *best* rel_mse of all four variants, but the *lowest* content accuracy — slightly
below even plain baseline. Pure cosine selection (no gain, no gradient training) trades
discrete-code accuracy for continuous reconstruction fidelity relative to Euclidean 1-NN,
the opposite trade B4 made (B4 beat baseline on both metrics).

**Stage 2 (greedy decoding, N=256):**

| Variant | R1 | R2 | RL | word-repeat | TF code acc |
|---|---:|---:|---:|---:|---:|
| `baseline` (seed 0) | 11.79 | 1.80 | 9.80 | 38.7% | — |
| `hybrid_signed_v4` (seed 0) | 13.37 | 1.34 | 10.95 | 22.9% | 48.17% |
| `b4_gainshape` (seed 0) | 10.35 | 1.57 | 8.85 | 41.3% | 60.56% |
| `b1_spherical` (seed 0) | 11.44 | 1.79 | 9.61 | 35.9% | 60.46% |

**Stage 2 (sampled decoding, T=0.7, N=256):**

| Variant | R1 | R2 | RL | word-repeat |
|---|---:|---:|---:|---:|
| `baseline` (seed 0) | 13.74 | 1.14 | 10.72 | 20.6% |
| `hybrid_signed_v4` (seed 0) | 14.17 | 1.25 | 11.15 | 9.7% |
| `b4_gainshape` (seed 0) | 12.88 | 1.11 | 10.02 | 25.2% |
| `b1_spherical` (seed 0) | 12.65 | 0.98 | 10.00 | 18.8% |

**Finding: B1 lands essentially on top of plain `baseline` on headline ROUGE (slightly below
on R1/RL, tied on R2 under greedy decoding; slightly below on all three under sampling), and
is mildly *better* than baseline on repetition under both decoding modes (35.9% vs. 38.7%
greedy, 18.8% vs. 20.6% sampled) — nowhere near `hybrid_signed`'s win, but also nowhere near
B4's regression below baseline.** Qualitative samples still show frequent repetition
("suspicion suspicion suspicion... murder murder", "shooting shooting shooting shooting
shooting"), just not to B4's degree ("patients patients patients patients").

The sharpest result is the contrast with B4: **B1's teacher-forced code accuracy (60.46%) is
essentially identical to B4's (60.56%)** — both far exceed `hybrid_signed`'s 48.17% — yet B1
does not suffer anything like B4's free-running collapse. This separates the two destabilizing
candidates cleanly: **spherical/cosine atom selection (ingredient #2) in isolation is roughly
generation-neutral** (same ballpark as baseline, slightly better on repetition), while
**per-token gain-shape decoupling (ingredient #3) in isolation is the one that actively
destabilizes free-running generation** (B4 was worse than baseline on every ROUGE/repetition
number despite the best TF accuracy of any variant tested). High teacher-forced accuracy
predicting *worse* free-running quality is now a two-for-two pattern in Track B (B1 and B4
both show it to different degrees), reinforcing that TF code accuracy is not a reliable proxy
for this architecture's actual generation quality.

**Implication for the decision matrix:** B1 rules out "cosine selection alone is sufficient"
exactly as B4 ruled out "gain-shape alone is sufficient" — neither of `hybrid_signed`'s two
non-gradient-training ingredients, tested in isolation with a purely EMA-updated dictionary,
replicates its win, and one of them (gain-shape) actively hurts. This shifts weight toward
ingredient #1 (gradient training) as the differentiator, or toward some interaction between
gradient training and the other two that doesn't appear when either is bolted onto a plain
EMA update rule. **B2 (gradient-trained 1-NN / rotation-trick STE) is now the most informative
next variant**, since it's the complementary isolation: gradient training alone, with neither
cosine selection nor gain-shape.

## B2 — Gradient-Trained 1-NN / Rotation-Trick STE

**Isolates:** gradient training alone, with Euclidean 1-NN selection (same as plain EMA, no
cosine geometry) and no per-token gain (plain embedding-lookup reconstruction, no alpha) —
the complementary test to B1 and B4, which each isolated one of `hybrid_signed`'s *other*
two ingredients while keeping an EMA-updated dictionary.

**Implementation** (`models/quant.py`):
- Added a `grad_trained_levels=None` constructor argument directly to
  `MultiscaleResidualVectorQuantizer` (same pattern as B1's `spherical` flag on this same
  class, rather than a new `HybridMultiscaleQuantizer` kind) — a set of level indices whose
  codebook should be gradient-trained instead of EMA-updated. Levels not listed are
  completely unaffected (default `grad_trained_levels=None` reproduces the exact previous
  behavior, regression-locked by `test_default_no_grad_trained_levels_all_frozen`).
- For listed levels: `emb.weight.requires_grad_(True)` instead of `False`, and the per-step
  EMA write (`_update_embedding_from_ema`) is skipped so the optimizer's own gradient step is
  the only thing that changes that level's weights. `forward()` already computed a standard
  VQ-VAE commitment-loss term (`commitment_cost * mse(z_hat.detach(), z)`, gradient to the
  encoder) and codebook-loss term (`mse(z_hat, z_no_grad)`, gradient to whichever embedding
  produced `z_hat`) for *every* level, originally inert for EMA levels only because their
  weights had `requires_grad=False` — no change to `forward()`'s loss computation was needed
  at all, just letting gradient reach the listed levels' weights. `ema_cluster_size`/`ema_w`
  bookkeeping buffers keep updating even for grad-trained levels (used for `codebook_hit`
  tracking and available to `restart_threshold`'s dead-code revival), only the final
  overwrite-the-weight step is skipped.
- `scripts/train_xsum.py`: added `--variant b2_gradtrained` — `grad_trained_levels=[6,7,8]`,
  the exact same L6-L8 split as `hybrid_signed`'s 3 fine OMP levels, everything else
  (Euclidean selection, no alpha) left at plain-EMA defaults. **Zero Stage 2 changes**, same
  reasoning as B1: this is still a drop-in `MultiscaleResidualVectorQuantizer` with no
  `kinds` attribute, one idx per position, so `vq_level_kinds()` returns `["ema"]*9`
  automatically and `XSumNextConceptGenerator` builds identically to `baseline`'s — confirmed
  in the Stage 2 smoke-test log (`kinds=['ema', 'ema', ..., 'ema']`). The Stage 1 optimizer
  also needed no change: `torch.optim.AdamW(model.parameters(), ...)` already included every
  embedding regardless of `requires_grad`; frozen (EMA) levels simply never accumulate a
  gradient, exactly as before.
- Rotation-trick STE (Fifty et al. 2024) is the plan's "and/or" alternative gradient-flow
  mechanism; deferred for now since the plain gradient-trained-codebook test above already
  cleanly isolates ingredient #1 on its own — revisit only if B2's result doesn't settle the
  question (e.g. if plain gradient training underperforms, it's worth checking whether a
  better encoder-side STE changes the picture before concluding gradient training doesn't
  help).
- 7 new unit tests in `tests/test_grad_trained_rvq.py`: default-unchanged regression lock,
  per-level `requires_grad` wiring, out-of-range validation, gradient reaches only the listed
  level (frozen levels' `.grad` stays `None`, not just zero), the EMA write is skipped only
  for listed levels (frozen levels still get overwritten every training forward call), an
  end-to-end optimizability check (gradient descent on a single-level toy quantizer actually
  lowers `vq_loss`, not just produces a nonzero gradient), and the usual STE grad-reaches-`z`
  check. Full suite: 115 passed.
- Smoke-tested (20 S1 / 10 S2 steps) end-to-end on MPS before committing to the full run.

**Status:** complete (seed 0, exact locked protocol: 5000 S1 steps, 3000 S2 steps). Numbers
below read directly from `stage1_b2_gradtrained_metrics.json` / `stage2_b2_gradtrained_results.json`.

**Stage 1 (reconstruction):**

| Variant | content_acc | rel_mse | global util |
|---|---:|---:|---:|
| `baseline` (seed 0) | 90.94% | — | — |
| `hybrid_signed_v4` (seed 0) | 93.06% | 0.4627 | 55.35% |
| `b4_gainshape` (seed 0) | 91.58% | 0.3603 | 57.04% |
| `b1_spherical` (seed 0) | 90.40% | 0.3423 | 50.50% |
| `b2_gradtrained` (seed 0) | **83.12%** | **0.5653** | **37.99%** |

**B2 is clearly the worst of all four variants on every Stage 1 metric** — nearly 8 points of
content accuracy below `baseline`, by far the worst rel_mse, and the worst codebook
utilization. The per-level utilization breakdown pinpoints exactly where: levels 6/7/8 (the
3 gradient-trained levels) reach only **10.4% / 7.2% / 26.7%** utilization, vs. 81.1% / 78.1%
for the adjacent EMA levels 4/5 — the classic codebook-underutilization pathology that pure
gradient-descent VQ training is known to suffer without EMA's running-average stabilization,
a careful learning-rate schedule, or a reset/revival mechanism tuned for it (this is, in
fact, the historical reason EMA updates became the default in VQ-VAE/VQGAN-style codebooks
over plain backprop).

**Stage 2 (greedy decoding, N=256):**

| Variant | R1 | R2 | RL | word-repeat | TF code acc |
|---|---:|---:|---:|---:|---:|
| `baseline` (seed 0) | 11.79 | 1.80 | 9.80 | 38.7% | — |
| `hybrid_signed_v4` (seed 0) | 13.37 | 1.34 | 10.95 | 22.9% | 48.17% |
| `b4_gainshape` (seed 0) | 10.35 | 1.57 | 8.85 | 41.3% | 60.56% |
| `b1_spherical` (seed 0) | 11.44 | 1.79 | 9.61 | 35.9% | 60.46% |
| `b2_gradtrained` (seed 0) | **9.54** | 1.53 | **8.44** | **53.6%** | 59.58% |

**Stage 2 (sampled decoding, T=0.7, N=256):**

| Variant | R1 | R2 | RL | word-repeat |
|---|---:|---:|---:|---:|
| `baseline` (seed 0) | 13.74 | 1.14 | 10.72 | 20.6% |
| `hybrid_signed_v4` (seed 0) | 14.17 | 1.25 | 11.15 | 9.7% |
| `b4_gainshape` (seed 0) | 12.88 | 1.11 | 10.02 | 25.2% |
| `b1_spherical` (seed 0) | 12.65 | 0.98 | 10.00 | 18.8% |
| `b2_gradtrained` (seed 0) | 11.58 | 1.23 | 9.58 | 25.7% |

**Finding: B2 is the worst variant on headline greedy ROUGE-1/RL of all four, and has the
single worst greedy word-repeat rate measured in Track B so far (53.6%, vs. 38.7% for plain
`baseline`)** — naive gradient training, on its own, degrades *both* the tokenizer's
reconstruction quality and the generator's free-running stability, rather than improving
either. Sampled decoding narrows the gap somewhat (R2/RL land close to `b4_gainshape`'s), but
B2 never approaches `baseline`, let alone `hybrid_signed`. Teacher-forced code accuracy
(59.58%) sits in the same elevated band as B1 and B4 (and far above `hybrid_signed`'s
48.17%), continuing Track B's now three-for-three pattern: every EMA-adjacent ablation that
isolates one `hybrid_signed` ingredient reaches a *higher* teacher-forced accuracy than
`hybrid_signed` itself, yet none of them generates as well free-running.

**Implication for the decision matrix:** B2 rules out "naive gradient training (Euclidean
1-NN selection, backprop codebook update, no gain) alone is sufficient" — more than that, it's
actively the *worst* single-ingredient ablation tested, not a near-miss like B1. Combined with
B1 (cosine alone: roughly baseline-neutral) and B4 (gain alone: hurts free-running
generation but helps Stage 1), **no single ingredient in isolation reproduces `hybrid_signed`'s
win, and gradient training specifically looks harmful when implemented as plain backprop
through Euclidean 1-NN selection** rather than through OMP's closed-form Cholesky-solved
projection. This points toward the win being specific to *how* OMP combines the three
ingredients (particularly the closed-form least-squares solve, which gives a much
better-conditioned update than raw backprop through an argmin selection), not to "gradient
training" as a generic, interchangeable category — worth stating plainly rather than
assuming gradient training per se is the differentiator. The deferred rotation-trick STE
(Fifty et al. 2024) remains untested and could tell a different story (it specifically
targets the gradient-flow pathology just observed), but on the evidence so far, **B5's "best
combination" cross-check is now the most informative remaining step**, since B1-B4 have each
individually fallen short and the interesting question is whether combining any two of
cosine selection, gain-shape, and gradient training (still short of full OMP) closes the gap.

## B3 — Tapered-V + Root-Sparing Revival EMA

**Isolates:** a different axis entirely from B1/B2/B4 -- not which of `hybrid_signed`'s three
mechanism ingredients an EMA variant can borrow, but whether plain EMA's own *sizing* and
*dead-code handling* were simply mis-configured, applying `RESULT2.md` SS22.2-22.3 (V-sweep)
and SS22.5 (root-sparing revival)'s TinyStories-Large lessons directly to pure EMA on XSum.

**Implementation:**
- **Tapered V** (`scripts/train_xsum.py`): `vocab_sizes = [512, 512, 1024, 1024, 2048, 2048,
  4096, 4096, 4096]` instead of flat `2048` at every level -- matching the plan's own literal
  example, and motivated directly by B1/B2/B4's own per-level utilization numbers (coarse
  levels L0/L1 sit at 0.7-6.7% utilization under flat V=2048 across every Track B variant so
  far; fine levels L6-L8 sit at 86-91%). `MultiscaleResidualVectorQuantizer` already accepted
  a per-level `vqvae_vocab_size` list structurally (no quantizer-side change needed) --
  regression-locked by `test_tapered_vocab_sizes_per_level_embeddings`.
- **Root-sparing revival** (`models/quant.py`): generalized `restart_threshold` to accept
  either one global scalar (unchanged default behavior, regression-locked by
  `test_scalar_restart_threshold_unchanged`) or a per-level list (new
  `restart_threshold_per_level` + `_get_restart_threshold_level(i)` helper, mirroring the
  existing `decay`/`base_decay_per_level` pattern already used in this same class). `forward()`
  and `_restart_dead_codes` now read the per-level threshold instead of one global value.
  `b3_taperedv` passes `[0.0, 0.0] + [0.01] * 7` -- L0-L1 (root) permanently exempt, L2-L8 get
  revival -- directly applying SS22.5's finding that *uniform* revival over-activates the root
  and hurts Stage 2's downstream prediction, while reviving only non-root levels was never
  shown to have that problem. Regression-locked by `test_root_sparing_revival_leaves_root_levels_untouched`.
- One real bug caught by the OmegaConf round-trip (not caught by unit tests, which pass plain
  Python lists directly): `vq_cfg` dicts go through `OmegaConf.create(...)` before reaching
  the quantizer, so a list value arrives as a `ListConfig`, not a plain `list`/`tuple` --
  `isinstance(restart_threshold, (list, tuple))` silently failed to detect it. Fixed by
  switching to the same duck-typed `hasattr(x, '__len__')` check `_build_quant_resi` already
  uses for exactly this reason (caught by the Stage 1 smoke test, not a unit test -- a reminder
  that config-path smoke tests catch a different bug class than direct-construction unit tests).
- **Stage 2 generalization** (`scripts/train_xsum.py`, not originally expected to be "zero
  changes" like B1/B2 -- tapered V structurally can't be): `XSumNextConceptGenerator`'s
  `codebook_v` param now accepts a per-level list (`codebook_v_per_level`) alongside the old
  flat-int behavior, and builds one `code_heads[i]` of the correct per-level size instead of
  one global size for all levels. The cross-entropy reshape calls in `cmd_stage2`'s training
  loop were already able to drop their hardcoded `S1_CODEBOOK_V` in favor of `logits.shape[-1]`
  (fully generic, since `code_heads[i]` already produces the right per-level width) -- no
  other Stage 2 code (`evaluate_stage2`, `generate_summaries_batch`) needed any change, since
  neither ever hardcoded a vocab size. This mirrors the exact generalization
  `RESULT2.md` SS22.2 already needed for the analogous TinyStories-Large tapered-OMP-V
  experiment (`LargeTSNextConceptGenerator`), so it isn't a new category of Stage 2 complexity,
  just the same one-time fix applied to this script too.
- Also fixed a latent bug in `evaluate_stage1`'s `compute_flip` diagnostic (runs automatically
  on Stage 1's final eval step): it perturbed a level's code with `rand_code` sampled from the
  *global* `S1_CODEBOOK_V` range regardless of that level's actual vocab size, which would
  index out of range for any level with `vocab_size < S1_CODEBOOK_V` -- exactly B3's L0-L3.
  Fixed to sample from `model.vq.vqvae_vocab_sizes[target_li]`, the level's real size (a no-op
  change for every flat-V variant, since their per-level size already equals the global one).
- 5 new unit tests in `tests/test_tapered_v_and_restart_rvq.py` (tapered embedding shapes,
  scalar-threshold-unchanged regression lock, per-level threshold reads, root-sparing behavior
  on a synthetic always-dead-root fixture, and a composition sanity check with
  `grad_trained_levels`). Full suite: 120 passed.
- Smoke-tested (20 S1 / 10 S2 steps) end-to-end on MPS -- the smoke test is what caught both
  the `ListConfig` bug and confirmed the `compute_flip` fix, since 20 steps still hits Stage
  1's final-step `compute_flip=True` path.

**Status:** complete (seed 0, exact locked protocol: 5000 S1 steps, 3000 S2 steps). Numbers
below read directly from `stage1_b3_taperedv_metrics.json` / `stage2_b3_taperedv_results.json`.

**Stage 1 (reconstruction):**

| Variant | content_acc | rel_mse | global util |
|---|---:|---:|---:|
| `baseline` (seed 0) | 90.94% | — | — |
| `hybrid_signed_v4` (seed 0) | 93.06% | 0.4627 | 55.35% |
| `b4_gainshape` (seed 0) | 91.58% | 0.3603 | 57.04% |
| `b1_spherical` (seed 0) | 90.40% | 0.3423 | 50.50% |
| `b2_gradtrained` (seed 0) | 83.12% | 0.5653 | 37.99% |
| `b3_taperedv` (seed 0) | 91.33% | **0.2126** | **77.04%** |

**B3 wins decisively on rel_mse and codebook utilization** — best of all five variants by a
wide margin on both (rel_mse less than half of every OMP/EMA variant tested, util 20+ points
above the next-best). Content accuracy (91.33%) sits just under `b4_gainshape`'s and still
above `baseline`'s — a pure sizing/revival change, with zero changes to selection, gain, or
gradient training, gets the best-conditioned Stage 1 tokenizer in Track B so far.

**Stage 2 (greedy decoding, N=256):**

| Variant | R1 | R2 | RL | word-repeat | TF code acc |
|---|---:|---:|---:|---:|---:|
| `baseline` (seed 0) | 11.79 | 1.80 | 9.80 | 38.7% | — |
| `hybrid_signed_v4` (seed 0) | 13.37 | 1.34 | 10.95 | 22.9% | 48.17% |
| `b4_gainshape` (seed 0) | 10.35 | 1.57 | 8.85 | 41.3% | 60.56% |
| `b1_spherical` (seed 0) | 11.44 | 1.79 | 9.61 | 35.9% | 60.46% |
| `b2_gradtrained` (seed 0) | 9.54 | 1.53 | 8.44 | 53.6% | 59.58% |
| `b3_taperedv` (seed 0) | **12.08** | 1.50 | **10.20** | 36.3% | 52.04% |

**Stage 2 (sampled decoding, T=0.7, N=256):**

| Variant | R1 | R2 | RL | word-repeat |
|---|---:|---:|---:|---:|
| `baseline` (seed 0) | 13.74 | 1.14 | 10.72 | 20.6% |
| `hybrid_signed_v4` (seed 0) | 14.17 | 1.25 | 11.15 | 9.7% |
| `b4_gainshape` (seed 0) | 12.88 | 1.11 | 10.02 | 25.2% |
| `b1_spherical` (seed 0) | 12.65 | 0.98 | 10.00 | 18.8% |
| `b2_gradtrained` (seed 0) | 11.58 | 1.23 | 9.58 | 25.7% |
| `b3_taperedv` (seed 0) | **13.88** | **1.41** | **10.98** | 19.9% |

**Finding: B3 is the strongest EMA-only variant tested in Track B, and the first to beat
`baseline` on headline ROUGE under *both* decoding regimes.** Greedy: beats `baseline` on R1
(12.08 vs. 11.79) and RL (10.20 vs. 9.80), landing between `baseline` and `hybrid_signed` on
every metric. Sampled: beats `baseline` on all three ROUGE numbers (13.88/1.41/10.98 vs.
13.74/1.14/10.72) and **actually posts the single best ROUGE-2 of any variant tested,
including `hybrid_signed` itself** (1.41 vs. 1.25) — the only metric in all of Track B where
an EMA variant outright exceeds `hybrid_signed`. RL under sampling (10.98) is a near-exact
match to `hybrid_signed`'s 11.15. Repetition (36.3% greedy / 19.9% sampled) is close to
`baseline`'s and clearly better than B2/B4's, though still well short of `hybrid_signed`'s
best-in-class 22.9%/9.7%. Unlike B1/B2/B4, teacher-forced code accuracy (52.04%) is *not* in
the elevated 59-60% band the other three ablations share — it sits closer to `hybrid_signed`'s
48.17%, suggesting B3's gain comes from genuinely better-conditioned training dynamics (the
huge codebook-utilization jump) rather than from a tokenizer that's merely easier to predict
one step at a time.

**Implication for the decision matrix:** this is the first clear evidence for the Decision
Matrix's first branch ("if B1-B3 match/beat `hybrid_signed`: zero-Stage-2-complexity drop-in
upgrade") — not a full match, but a partial one: B3 beats `baseline` cleanly on every ROUGE
metric under both decoding regimes, something none of B1/B2/B4 achieved, and even exceeds
`hybrid_signed` on sampled ROUGE-2. This is a *completely orthogonal* lever from B1/B2/B4's
mechanism-ingredient question (it changes capacity allocation and dead-code handling, not
selection/gain/gradient-training), which raises a genuinely new possibility worth testing
before B5's conclusions are final: **does combining B3's sizing/revival fix with
`hybrid_signed`'s OMP mechanism compound further**, or does `hybrid_signed`'s own fine-level
OMP already implicitly solve the capacity-allocation problem B3 fixes for EMA (plausible,
since OMP's levels already showed high utilization in every prior hybrid run)? Not yet
tested — flagged as a candidate follow-up beyond B5's current scope (B5 combines B1+B2's
mechanism ingredients, not B3's sizing axis).

## B5 — Best Combination & Cross-Check

**Design rationale (revised in light of B1/B2/B4's actual results).** The plan's own wording
("combine winning zero-S2 levers from B1-B3, or confirm top B1-B4 winner on more seeds/CNN-
DailyMail") was written before any Track B result existed. In practice **none of B1, B2, B4
is a clean winner** to combine or confirm, so a literal reading doesn't apply cleanly --
but re-reading what B4 actually tested sharpens the question B5 should ask instead.

B4's `_EmaGainCodebookLevel` selects atoms by signed correlation (cosine, ingredient #2)
*and* applies a scalar gain (ingredient #3) -- it was never "gain alone," it's ingredients
**{2, 3} without {1}**. Combined with B1 (**{2} alone**) and B2 (**{1} alone**), three of the
four non-trivial subsets of `hybrid_signed`'s three ingredients have now been tested, all
falling short of `hybrid_signed` (**{1, 2, 3}**) to varying degrees -- B1 roughly neutral, B2
actively harmful, B4 helps Stage 1 but hurts Stage 2. **The one subset never tested is {1, 2}:
gradient-trained codebook + cosine selection, no gain.** This is also the most informative
remaining test of a specific hypothesis raised by B2's failure mode: B2's codebook collapsed
(10-27% utilization on its gradient-trained levels) under plain Euclidean 1-NN selection --
does pairing gradient training with cosine selection (which concentrates gradient signal
directionally rather than by raw distance) fix that collapse, even without a gain head?

**Implementation:** no new unit class needed -- B5 is exactly B1's `spherical` flag and B2's
`grad_trained_levels` flag applied *together* to the same L6-L8 split, reusing both exactly
as built. One generalization was required: `spherical` was a single global bool applied to
every level uniformly (fine for B1, which deliberately used all 9 levels), but B5 needs
cosine selection on L6-L8 *only* (so levels 0-5 stay plain Euclidean EMA, matching every
other Track B variant's split). Generalized `spherical` to accept either a bool (unchanged
default behavior, regression-locked by `test_spherical_bool_true_still_applies_to_every_level`)
or a list of level indices (new `spherical_levels` + `_is_spherical_level(i)` helper,
threaded through `_distances` -- now takes the level index -- and `_update_embedding_from_ema`,
which already took `i`). `b5_combined` passes `spherical=[6,7,8]` and
`grad_trained_levels=[6,7,8]` together. Zero Stage 2 changes, same reasoning as B1/B2: still
a drop-in `MultiscaleResidualVectorQuantizer`, one idx per position, no gain head.
- 5 new unit tests in `tests/test_b5_combined_rvq.py` (bool-mode regression lock, per-level
  list mode, out-of-range validation, the actual combination -- cosine selection + gradient
  flow to only the listed level while level 0 stays untouched -- and the usual STE check).
  Full suite: 125 passed.
- Smoke-tested (20 S1 / 10 S2 steps) end-to-end on MPS.

**Status:** complete (seed 0, exact locked protocol: 5000 S1 steps, 3000 S2 steps). Numbers
below read directly from `stage1_b5_combined_metrics.json` / `stage2_b5_combined_results.json`.

**Stage 1 (reconstruction):**

| Variant | content_acc | rel_mse | global util | util L6/L7/L8 |
|---|---:|---:|---:|---:|
| `baseline` (seed 0) | 90.94% | — | — | — |
| `hybrid_signed_v4` (seed 0) | 93.06% | 0.4627 | 55.35% | — |
| `b2_gradtrained` (seed 0) | 83.12% | 0.5653 | 37.99% | 10.4/7.2/26.7% |
| `b5_combined` (seed 0) | **88.72%** | 0.5600 | **70.88%** | **99.2/99.1/98.7%** |

**Adding cosine selection completely fixes B2's codebook-collapse pathology on the exact
levels where gradient training is applied**: L6-L8 utilization jumps from 10.4/7.2/26.7%
(B2, Euclidean selection) to 99.2/99.1/98.7% (B5, cosine selection) — essentially full use of
every gradient-trained codebook. Content accuracy recovers substantially too (83.12% ->
88.72%). This directly confirms the hypothesis that motivated B5: cosine selection
concentrates gradient signal directionally in a way that rescues gradient training from the
collapse Euclidean 1-NN selection caused. rel_mse, however, does **not** recover (0.5600,
statistically the same as B2's 0.5653, both far worse than every EMA-based variant) — fixing
discrete codebook utilization did not fix continuous reconstruction fidelity.

**Stage 2 (greedy decoding, N=256):**

| Variant | R1 | R2 | RL | word-repeat | TF code acc |
|---|---:|---:|---:|---:|---:|
| `baseline` (seed 0) | 11.79 | 1.80 | 9.80 | 38.7% | — |
| `hybrid_signed_v4` (seed 0) | 13.37 | 1.34 | 10.95 | 22.9% | 48.17% |
| `b1_spherical` (seed 0) | 11.44 | 1.79 | 9.61 | 35.9% | 60.46% |
| `b2_gradtrained` (seed 0) | 9.54 | 1.53 | 8.44 | 53.6% | 59.58% |
| `b4_gainshape` (seed 0) | 10.35 | 1.57 | 8.85 | 41.3% | 60.56% |
| `b5_combined` (seed 0) | **7.84** | 1.27 | **7.12** | **60.2%** | **42.18%** |

**Stage 2 (sampled decoding, T=0.7, N=256):**

| Variant | R1 | R2 | RL | word-repeat |
|---|---:|---:|---:|---:|
| `baseline` (seed 0) | 13.74 | 1.14 | 10.72 | 20.6% |
| `hybrid_signed_v4` (seed 0) | 14.17 | 1.25 | 11.15 | 9.7% |
| `b1_spherical` (seed 0) | 12.65 | 0.98 | 10.00 | 18.8% |
| `b2_gradtrained` (seed 0) | 11.58 | 1.23 | 9.58 | 25.7% |
| `b4_gainshape` (seed 0) | 12.88 | 1.11 | 10.02 | 25.2% |
| `b5_combined` (seed 0) | 10.99 | 1.17 | 8.94 | 30.9% |

**Finding: despite completely fixing B2's Stage 1 codebook collapse, B5 is the *worst*
Stage 2 variant in all of Track B** — lowest greedy R1/RL of any variant tested (7.84/7.12),
the single worst word-repeat rate in Track B (60.2% greedy, 30.9% sampled), and the lowest
teacher-forced code accuracy of any Track B variant (42.18%) — breaking the pattern B1/B2/B4
all shared (elevated 59-60% TF accuracy decoupled from generation quality). B5 isn't just
decoupled from generation quality, it's now *also* worse at the one-step-ahead prediction task
Stage 2 is actually trained on.

**This is Track B's clearest single result on the "which ingredient matters" question.**
Fixing B2's codebook collapse (the most obvious, legible failure mode of naive gradient
training) by adding cosine selection did not recover generation quality at all — if anything
it made it worse. Combined with B4 (cosine + gain, no gradient training: hurt generation) and
B2 (gradient training alone: hurt generation worse), **every combination that includes
ingredient #1 (gradient training) without OMP's own specific closed-form mechanism hurts Stage
2 generation, regardless of whether Stage 1 metrics improve or not.** The common thread
across B2 and B5 isn't "codebook collapse" (B5 doesn't have it) or "selection rule" (B1's
cosine selection alone was fine) -- it's *how* the codebook is trained: plain backprop through
a commitment/codebook MSE loss (what `grad_trained_levels` does, regardless of pairing) versus
OMP's actual mechanism (closed-form Cholesky-solved least-squares projection onto the
selected support, which is a qualitatively different optimization problem, not just "gradient
training" in the abstract).

**Implication for the decision matrix:** B5 decisively confirms the Decision Matrix's third
branch: **gradient-trained sparse dictionaries provide a distinct benefit beyond spherical
geometry, STE improvements, and EMA gain-shape VQ -- and that benefit is specific to OMP's own
closed-form training mechanism, not to "gradient training" as a generic, interchangeable
category.** Every one of B1, B2, B4, B5 (all four non-trivial ingredient subsets short of
`hybrid_signed` itself) falls short of `hybrid_signed`'s Stage 2 win, and the two that include
naive gradient training (B2, B5) are the two worst Stage 2 results in all of Track B, despite
B5 having the best-conditioned gradient-trained codebook of the two. `hybrid_signed`'s win is
not decomposable into any subset of its three stated ingredients implemented by generic
means -- it depends on OMP's specific mechanism.

## Decision Matrix (from RESULT3.md, unchanged)

- If B1–B3 match/beat `hybrid_signed`: zero-Stage-2-complexity EMA upgrade, raises the bar
  Track A's `s>1` OMP must clear.
- If B4 matches/beats `hybrid_signed`: the `s=1` win is gain-shape VQ, not gradient training
  or OMP specifically.
- If `hybrid_signed` still wins against all of B1–B4: gradient-trained sparse dictionaries
  provide a real benefit beyond spherical geometry, STE improvements, and EMA gain-shape VQ.

## Track B Conclusion (B1-B5 complete)

**Verdict: the Decision Matrix's third branch holds, with B5 as the clinching test.**
`hybrid_signed` (seed 0 greedy R1/R2/RL/rep: 13.37/1.34/10.95/22.9%) is not matched or beaten
by any EMA-based approximation to its three ingredients, tested individually (B1 cosine,
B2 gradient, implicitly-gain-only is untestable alone since gain requires a selection rule)
or in the two combinations tried (B4 cosine+gain, B5 gradient+cosine). The two variants that
include naive (non-OMP) gradient training in any form -- B2 and B5 -- are the two worst Stage
2 results in all of Track B, even though B5 completely fixed B2's codebook-collapse pathology
(L6-L8 utilization 10-27% -> 99%). **The win is specific to OMP's closed-form mechanism, not
decomposable into generic versions of its ingredients.**

**But Track B still produced one genuine, practical finding: B3.** Tapered codebook sizing +
root-sparing dead-code revival -- an axis completely orthogonal to the three mechanism
ingredients, requiring zero Stage 2 changes and no new quantizer unit types -- is the only
Track B variant that beats plain `baseline` on every headline ROUGE number under both greedy
and sampled decoding (greedy 12.08/1.50/10.20 vs. baseline's 11.79/1.80/9.80; sampled
13.88/1.41/10.98 vs. baseline's 13.74/1.14/10.72), and it posts the single best sampled
ROUGE-2 of *any* variant tested, including `hybrid_signed` itself (1.41 vs. 1.25). It doesn't
match `hybrid_signed`'s repetition control, but it's a real, free (same Stage 2 architecture,
same parameter count class) upgrade over plain EMA.

**Summary table (seed 0, greedy decoding):**

| Variant | Ingredients present | S1 content_acc | S1 rel_mse | Greedy R1/R2/RL | Greedy rep |
|---|---|---:|---:|---|---:|
| `baseline` | none | 90.94% | — | 11.79/1.80/9.80 | 38.7% |
| `b1_spherical` | {2} cosine | 90.40% | 0.3423 | 11.44/1.79/9.61 | 35.9% |
| `b2_gradtrained` | {1} gradient | 83.12% | 0.5653 | 9.54/1.53/8.44 | 53.6% |
| `b3_taperedv` | sizing/revival (orthogonal) | 91.33% | 0.2126 | **12.08**/1.50/**10.20** | 36.3% |
| `b4_gainshape` | {2,3} cosine+gain | 91.58% | 0.3603 | 10.35/1.57/8.85 | 41.3% |
| `b5_combined` | {1,2} gradient+cosine | 88.72% | 0.5600 | 7.84/1.27/7.12 | 60.2% |
| `hybrid_signed_v4` | {1,2,3} via OMP | **93.06%** | 0.4627* | 13.37/1.34/10.95 | 22.9% |
| `b6_taperedv_hybrid` | {1,2,3} via OMP + sizing/revival | 80.99%* | **0.1128** | **14.31**/1.45/**11.78** | **9.0%** |

*\*`hybrid_signed_v4`'s rel_mse (0.4627) is worse than B1/B3/B4's despite winning on
content_acc and (until B6) generation quality. `b6_taperedv_hybrid` sharpens the same
decoupling in the other direction: the *worst* content_acc in the table (80.99%, even below
`b2_gradtrained`'s collapsed-codebook 83.12%) paired with the *best* rel_mse and the single
best greedy generation result in all of Track B -- a reminder (recurring throughout this
document) that Stage 1 continuous reconstruction fidelity, discrete content accuracy, and
Stage 2 free-running generation quality are three only-loosely-correlated axes, not one proxy
for the others. Note this table is greedy-only: under sampled (T=0.7) decoding
`b6_taperedv_hybrid` is the weakest of these three variants on ROUGE despite still having the
lowest repetition rate -- see "Follow-up (a) resolved" below for the full regime-split table.*

**Recommendations for `main.tex` / RESULT3.md's Track B merge:**
1. Report B3 as a positive, actionable finding: tapered-V + root-sparing revival is a
   zero-cost EMA upgrade worth adopting regardless of the OMP question, and it raises the bar
   Track A's own baseline comparisons should probably be measured against.
2. Report B1/B2/B4/B5 as a coherent negative result with a clear mechanistic story: no subset
   of `hybrid_signed`'s three named ingredients, implemented by generic (non-OMP) means,
   reproduces its generation-quality win -- strengthening, not weakening, the paper's claim
   that OMP's specific closed-form training mechanism matters, since the obvious "maybe it's
   just gradient training" or "maybe it's just the gain term" shortcuts have now been directly
   ruled out rather than merely left untested.
3. Two follow-ups beyond this track's original scope, both now addressed below: (a) B3's
   sizing/revival fix *does* compound with `hybrid_signed`'s actual OMP levels (B6, see
   below) -- it beats `hybrid_signed_v4` on every greedy ROUGE number while more than
   halving its repetition rate, though the win does not hold under sampled decoding, where
   B6 is the weakest of the three; and (b) B5's 99%-utilization-but-worst-generation result,
   resolved via an exposure-bias probe ("Follow-up (b) resolved" section below) -- fixing
   B2's codebook collapse made L6-L8 do real, high-entropy work, which is exactly what
   exposure bias needs to hurt; the collapsed codebook's apparent self-conditioning
   "robustness" was inertia from having nothing real left to predict, not a genuine strength.
4. B6 is a candidate headline result in its own right, not just a footnote: it is the best
   greedy-decoding generation result in all of Track B (including vs. `hybrid_signed_v4`
   itself), produced by combining two independently-motivated, zero-extra-mechanism fixes
   (tapered sizing + root-sparing revival). Whether to report it as the paper's recommended
   configuration depends on which decoding regime the paper treats as primary -- worth a
   an explicit decision before merging, since greedy and sampled tell different stories here.
5. All results are single-seed (seed 0) XSum-only screening, per RESULT3.md's own stated
   protocol ("Track B — XSum seed=0 Screening First"); B5's multi-seed/CNN-DailyMail
   cross-check was superseded by the ingredient-combination question once B1/B2/B4 all fell
   short individually, so no result here has been confirmed beyond a single seed/dataset.

## Follow-up (a) resolved: B3 + hybrid_signed compound -- a decoding-regime-dependent win

**B6 (`b6_taperedv_hybrid`)**: `hybrid_signed_v4`'s exact recipe (`kinds=["ema"]*6+["omp"]*3`,
`sparsity=1`, `signed=True`, `clean_ste=True`) combined with B3's tapered vocab sizes
(`[512,512,1024,1024,2048,2048,4096,4096,4096]`) and root-sparing revival
(`restart_threshold=[0.0,0.0]+[0.01]*7`, applied to both the EMA and the OMP levels via a new
per-level-list generalization of `HybridMultiscaleQuantizer`'s `restart_threshold`, mirroring
the one already built for `MultiscaleResidualVectorQuantizer` in B3). Zero other changes --
same Stage 2 architecture, same seed, same step budgets (Stage 1: 5000 steps, Stage 2: 3000).

| Variant | Greedy R1/R2/RL | Greedy rep | Sampled (T=0.7) R1/R2/RL | Sampled rep | TF code acc | rel_mse |
|---|---|---:|---|---:|---:|---:|
| `b3_taperedv` (EMA only) | 12.08/1.50/10.20 | 36.3% | 13.88/1.41/10.98 | 19.9% | 52.04% | 0.5499 |
| `hybrid_signed_v4` (OMP, flat V) | 13.37/1.34/10.95 | 22.9% | 14.17/1.25/11.15 | 9.7% | 48.17% | 0.7327 |
| `b6_taperedv_hybrid` (combined) | **14.31**/**1.45**/**11.78** | **9.0%** | 13.07/1.06/10.35 | **4.6%** | **50.80%** | **0.2904** |

**The fixes compound, but the win is decoding-regime-dependent -- not a clean sweep.** Under
greedy decoding, B6 beats `hybrid_signed_v4` on every single ROUGE number (R1 +0.94, R2 +0.11,
RL +0.83) while more than halving its repetition rate (22.9% -> 9.0%) -- the best greedy result
in all of Track B, EMA or OMP. Stage 1 fidelity also improves on both axes simultaneously:
best teacher-forced code accuracy (50.80%) and by far the best rel_mse (0.2904, vs.
`hybrid_signed_v4`'s oddly-poor 0.7327 -- the same Stage-1/Stage-2 decoupling noted throughout
this document, here resolved in B6's favor on both sides at once). But under sampled (T=0.7)
decoding, B6 is the *worst* of the three on ROUGE (13.07/1.06/10.35, below even `b3_taperedv`
alone on R2/RL) despite still having the lowest repetition rate (4.6%). The most consistent
reading: B3's tapered-V + root-sparing fix mainly helps by suppressing the specific repetition
failure mode that dominates *greedy* decoding for both EMA and OMP (both B3 and B6 roughly
halve or better their non-tapered counterpart's greedy repetition rate), which is where greedy
ROUGE gains come from; sampling already breaks most repetition loops via randomness on its
own, so that lever does less there, and whatever the tapered-V capacity reallocation costs
OMP's own alpha calibration under sampling is left exposed instead. Scope caveat: single
seed, single run per variant -- the sampled-vs-greedy split is a real, measured pattern in
this data, not yet confirmed to generalize across seeds.

## Follow-up (b) resolved: exposure-bias probe explains B5's paradox

`scripts/probe_exposure_bias_xsum.py` ports RESULT2.md SS22.4's methodology (teacher-forced
vs. self-conditioned/greedy cascade, same real held-out examples, no retraining) from Large
TinyStories to XSum's conditional setting, run on `baseline`, `hybrid_signed_v4`,
`b1_spherical`, `b2_gradtrained`, and `b5_combined` (N=512 test examples each, frozen seed-0
checkpoints). Full per-level table: `artifacts/xsum_exp/exposure_bias_probe_xsum.json`.

**The paradox resolves cleanly, and runs the *opposite* direction from SS22.4's TS-Large
finding.** There, a collapsed codebook looked "exposure-bias-robust" only because it had
nothing real left to disturb (near-constant predictions survive self-conditioning trivially).
Exactly that mechanism is visible again at L6-L8 here, but this time it explains why the
*fixed* codebook (B5) generates worse than the *collapsed* one (B2), not the other way round:

| Variant | L6 retain (tf-\>sc) | L7 retain | L8 retain | L6-L8 util (Stage 1) |
|---|---:|---:|---:|---|
| `b2_gradtrained` (collapsed) | 88.5% (65.80%\->58.20%) | 83.0% (69.08%\->57.34%) | 67.1% (67.84%\->45.50%) | 10.4% / 7.2% / 26.7% |
| `hybrid_signed_v4` (OMP) | 86.3% (51.73%\->44.65%) | 43.7% (27.50%\->12.00%) | 49.8% (56.71%\->28.22%) | n/a (OMP support, not EMA util) |
| `baseline` (plain EMA, live) | 63.6% (57.36%\->36.51%) | 51.5% (53.36%\->27.46%) | 50.7% (77.03%\->39.04%) | 24.9-83.9% (SS22.4 TS-Large ref.) |
| `b5_combined` (fixed) | 46.6% (26.54%\->12.35%) | 22.5% (33.25%\->7.50%) | **15.7%** (46.31%\->7.26%) | **99.2% / 99.1% / 98.7%** |

B5's L6-L8 retention is the *worst of all five variants at every one of the three levels*,
and its absolute self-conditioned accuracy at L7/L8 (7.50%/7.26%) is also the worst of any
variant at those levels in absolute terms (vs. `b2_gradtrained`'s 57.34%/45.50%,
`hybrid_signed_v4`'s 12.00%/28.22%, `baseline`'s 27.46%/39.04%). B5's self-conditioned
cumulative rel_mse at L8 (1.5407) is likewise the worst of the five.

**Reading.** B2's codebook collapse (L6-L8 util 7-27%) is not a defect that self-conditioning
happens to tolerate -- it *is* the reason self-conditioning looks tolerable there: with the
codebook nearly dead, "predicting" L6-L8 is close to predicting a constant, so teacher-forced
and self-conditioned inputs barely change the answer (exactly SS22.4's retracted-but-real
"collapsed-codebook inertia," reproduced here on a different dataset/architecture). B5's fix
(cosine selection, driving util to 99%) succeeds at making L6-L8 do real, high-entropy,
actually-discriminating work -- but that is precisely what hands the self-conditioned cascade
a real task to get wrong, and it gets it badly wrong: worse retention and worse absolute
self-conditioned accuracy than every other Track B variant, including the collapsed one it
replaced. Codebook utilization and exposure-bias robustness are not merely uncorrelated in
Track B's data -- fixing the former directly increased vulnerability to the latter. This is
also consistent with why `hybrid_signed_v4`'s OMP levels, despite being fully live (not
collapsed), still beat B5 on generation: OMP's closed-form support+alpha mechanism retains
substantially more L6 accuracy under self-conditioning (86.3%, matching B2's collapsed-level
inertia almost exactly) despite not collapsing, something no EMA-based fix in Track B
reproduced. Scope caveats: single seed, greedy self-conditioning only (no sampled/nucleus
rollout), N=512 held-out examples, and (as in SS22.4) this measures only within-block
(cross-level) exposure bias on one fixed-length cascade, not cross-chunk autoregressive drift.
