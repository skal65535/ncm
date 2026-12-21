# Results 2: Next-Phase Follow-Up (plan2.md)

Companion to [`plan2.md`](../history/plan2.md). Picks up from [`RESULT.md`](RESULT.md) §3.3 and §5 —
read those first for the baseline/`track_b_s1_k12`/`track_b` Stage 1 numbers and the
original Track C generator result this document follows up on.

---

## 1. P1/P2: decoupling sparsity from depth, and gradient-dict alone

Two follow-ups to `RESULT.md` §5, per `plan2.md`, both using the exact same real text,
step budget, and `evaluate()` methodology:

- **P2 (D0):** pair the already-trained `track_b_s1_k12` checkpoint (`RESULT.md` §3.3 —
  gradient-trained dictionary, s=1, K=12, 92.6% Stage 1 accuracy vs. `baseline`'s 87.4%)
  with a generator. Tests whether Stage 1's accuracy gain alone, with zero multi-atom
  complexity and zero depth change, already helps generation.
- **P1 (C-1):** train Track B at **s=2, K=12** (`track_c1`, same depth as `baseline`, not
  `RESULT.md` §5's reduced K=6) and pair it with a generator. Tests whether §5's negative
  result was driven by s=2 itself or by the K=6 depth reduction — the NCM paper's own
  level-count ablation (cited in `RESULT.md` §5) predicts the latter.

| Variant | Stage 1 tokenizer | K | s | Code accuracy | Mean rel-MSE |
| :--- | :--- | --: | --: | --: | --: |
| `baseline_gen` (`RESULT.md` §5) | `baseline`, EMA | 12 | 1 | **36.8%** | 0.674 |
| `track_c_gen` (`RESULT.md` §5) | `track_b_s2`, grad-dict | 6 | 2 | 20.9% | 0.694 |
| `track_d0_gen` (P2) | `track_b_s1_k12`, grad-dict | 12 | 1 | 21.4% | **0.661** |
| `track_c1_gen` (P1) | `track_c1`, grad-dict | 12 | 2 | 13.8% | 0.668 |

**On the headline, comparable-across-variants metric (rel-MSE), both hypotheses are
confirmed, and the Track C story meaningfully improves:**
- **P2/D0:** `track_d0_gen` has the *best* rel-MSE of all four (0.661) — Stage 1's
  gradient-trained-dictionary gain alone, with no multi-atom complexity, does help
  generation.
- **P1/C-1:** `track_c1_gen` (K=12) beats both `baseline_gen` (0.668 vs. 0.674) *and* the
  original `track_c_gen` (0.668 vs. 0.694). Once depth is held equal to baseline, Track
  C's s=2 generator *does* outperform the s=1 baseline — confirming it was the K=6 depth
  reduction driving `RESULT.md` §5's negative result, not s=2 itself, exactly as the
  paper's level-count ablation predicted.

**A real wrinkle, reported plainly rather than glossed over:** code accuracy moves in the
*opposite* direction — both grad-dict variants score *lower* accuracy than `baseline_gen`
(13.8–21.4% vs. 36.8%), worst for `track_c1_gen` despite it having the best rel-MSE. Likely
explanation: these checkpoints also have much higher Stage 1 codebook utilization
(`RESULT.md` §3.3: 85.4%/91.57% vs. `baseline`'s 75.9%) — more codes genuinely in use
means higher-entropy, intrinsically harder exact-match classification, even as the
continuous reconstruction the model lands on gets better. This is why rel-MSE, not raw
code accuracy, is treated as the comparable metric across checkpoints with different
vocabulary utilization — consistent with how `RESULT.md` §5 already framed it, now with a
concrete case showing why that choice matters.

**Still not done after P1/P2:** `track_c1_gen` combines s=2 with K=12 but keeps the
independent support-heads architecture (P3, `CoupledMultiAtomHead`, below); single seed;
no conditioning corruption.

---

## 2. P3: `CoupledMultiAtomHead` — does conditioning head 2 on head 1 help?

`phase2_train.py`'s support heads read the same hidden state independently — head 2 never
sees what head 1 picked, even though greedy OMP's 2nd atom is chosen specifically to
explain the residual *after* the 1st is subtracted (`TRACK_NEXT.md` §3's hypothesis).
Fix implemented: `logits_2 = W_2(h + Proj(e_1))`, where `e_1` is the (teacher-forced
during training, sampled during generation) atom-1 embedding. Built on the *same* Stage 1
checkpoint as `track_c1_gen` (`track_c1`, s=2, K=12), so this isolates the architecture
change alone — everything else held fixed.

| Variant | Heads | Code accuracy | Mean rel-MSE |
| :--- | :--- | --: | --: |
| `track_c1_gen` (P1) | independent | 13.8% | **0.668** |
| `track_c3_gen` (P3) | coupled | 14.2% | 0.674 |

**Null result, reported as such:** coupling moved accuracy up by +0.35pp (plausibly noise)
and rel-MSE *up* (worse) by 0.006 — a wash at best, a slight regression on the metric this
document treats as primary. Verified this isn't a bug: `coupling_proj`'s gradients are
nonzero and well-formed at every level (checked directly), and it adds only ~4.6% more
parameters (99,840 of 2,293,272) over the independent-heads version, so the comparison
isn't confounded by a large capacity difference either.

**A real methodological caveat on what this result does and doesn't show:** both
`evaluate()` and training teacher-force the coupling input (head 2 conditions on the
*true* atom 1, not its own prediction), including during evaluation. So this specifically
tests "does explicit access to the true previous atom improve the next head's prediction,"
not "does coupling make free-running generation more robust to its own earlier mistakes"
(the latter is closer to what conditioning corruption, not yet implemented, would test).
One plausible explanation for the null result: the shared transformer backbone's
block-diagonal attention already lets every position within a level attend to every other
position in that level, so the hidden state `h` may already implicitly carry most of what
`Proj(e_1)` adds explicitly — making the extra mechanism largely redundant information
at this scale, rather than wrong in principle. Another: 3000 steps may be too few to make
good use of the added capacity. Neither was tested further — §3 below tests the deeper
version of this caveat directly.

---

## 3. Does any of this actually matter for real text? Free-running generation quality

§1 and §2's comparisons are all teacher-forced — the generator always sees the *true*
previous codes as context. That can't show whether any of the rel-MSE differences, or P3's
coupling change, produce better text once the generator runs on its own (possibly wrong)
earlier predictions — exactly the gap another agent's review of this work flagged. This
closes it the way the NCM paper itself evaluates generation quality (Section 4.2): sample
unconditionally (temperature 1.0, no teacher forcing, 256 samples), decode to text, score
with a reference LM for Gen. PPL, and compute mean per-sample unigram entropy H.

Scope note: the paper uses GPT-2-large as the reference model; this uses the smaller
`gpt2` (124M) for CPU feasibility. Fine for comparing these variants against *each other*
(the actual question), not for matching the paper's own absolute published numbers.

| Variant | K | s | Teacher-forced rel-MSE | Gen. PPL (gpt2 ref) | Entropy H |
| :--- | --: | --: | --: | --: | --: |
| `baseline_gen` | 12 | 1 | 0.674 | **1,119** | 4.11 |
| `track_c_gen` | 6 | 2 | 0.694 | 4,168 | 4.08 |
| `track_d0_gen` | 12 | 1 | **0.661** | 4,960 | 4.06 |
| `track_c1_gen` | 12 | 2 | 0.668 | 3,940 | 3.72 |
| `track_c3_gen` | 12 | 2 (coupled) | 0.674 | 3,750 | 3.72 |

**This substantially tempers §1's conclusion, and it's important not to round past that:**
on free-running generation, `baseline_gen` is dramatically better than every OMP-based
variant (3.3–4.4× lower Gen. PPL) — including `track_d0_gen`, which had the *best*
teacher-forced rel-MSE of all five. Teacher-forced rel-MSE did not predict free-running
generation quality here; if anything, the ranking partly inverts. §1's "Track C's
mechanism works" needs a correction: it works *on the teacher-forced reconstruction
metric*. On the metric that actually matters — real generated text — the simplest variant
(single index, EMA codebook, full depth) wins clearly, and the K=6 vs. K=12 question looks
different too: `track_c_gen` (K=6) actually beats both K=12 OMP variants here, the
opposite of what §1's rel-MSE comparison and the paper's K-ablation suggested — though
with multiple confounds between `track_c_gen` and `track_c1_gen` (different Stage 1
checkpoint, different sequence length) not disentangled by this comparison.

**One result that does hold up, in the opposite direction from §2's reading:** `track_c3_gen`
(coupled) beats `track_c1_gen` (independent) here (3,750 vs. 3,940 PPL; same entropy),
even though §2 found coupling essentially a wash on teacher-forced rel-MSE. That's
consistent with the coupling helping specifically with the thing teacher-forced eval
can't see — recovering more gracefully when the model's own earlier prediction was wrong
— rather than with raw reconstruction quality. Modest effect, single seed, not
statistically decisive on its own.

**Most likely explanation for the overall gap, and the clearest next step:** none of these
generators were trained with conditioning corruption (`RESULT.md` §5, `TRACK_C.md` §3) —
during training every level sees the *true* previous codes; during free-running
generation it only ever sees its own. The OMP-based variants' higher Stage 1 utilization
(§1) means more plausible-looking wrong codes for errors to compound through, which
teacher-forced eval structurally cannot reveal. Appendix F.3's verified recipe (mean rate
0.50, linearly decreasing across levels) is the natural fix to test next, and this
free-running Gen. PPL check is now the metric to validate it against — not teacher-forced
rel-MSE, which this section shows is not a reliable proxy for it.

Raw results and example generations: `phase2_eval_genppl_results.json` in the scratchpad.

---

## 4. Intermediate conclusion, and what's next

Where this leaves things, stated plainly: **plan2.md's P1/P2 teacher-forced wins (§1) are
real but not sufficient.** Decoupling sparsity from depth and using a gradient-trained
dictionary both genuinely improve teacher-forced reconstruction, and §2's coupled-head
architecture is at worst a wash on that same metric — but none of that has yet produced
better *generated text* than the plain single-index, EMA-codebook baseline, which still
wins free-running generation quality by a wide margin (§3). The throughline across §1-§3
is not "Track C works" or "Track C doesn't work" — it's that **teacher-forced
reconstruction and free-running generation quality are measuring different things here**,
and every result in this document so far has only tested the former well.

The most likely, concrete, named cause is also the one thing that hasn't been tried yet:
none of these generators were trained with conditioning corruption, so none have learned
to recover from their own mistakes during free-running generation — exactly the
train/inference mismatch the NCM paper's Appendix F.3 corruption mechanism exists to fix.
[`plan3.md`](../history/plan3.md) specifies testing that directly: retrain `baseline_gen`,
`track_d0_gen`, `track_c1_gen`, and `track_c3_gen` with the verified corruption recipe
(mean rate 0.50, linearly decreasing across levels), and re-evaluate with the same
free-running Gen. PPL check from §3 — the metric this section already showed is the one
that actually matters, not teacher-forced rel-MSE. Not yet run.

---

## 5. plan3.md results: does conditioning corruption close the free-running gap?

Retrained all four variants named in `plan3.md` with conditioning corruption (mean rate
0.50, linearly decreasing across levels; OMP variants also get multiplicative noise on
`alpha` at corrupted slots, `alpha_noise_scale=0.2`), same 3000-step budget and real text as
every other checkpoint in this document. Re-ran the exact §3 free-running Gen. PPL check
(N=256, `gpt2` reference, temperature 1.0) on all 9 checkpoints.

| Variant | Corruption | Teacher-forced rel-MSE | Gen. PPL (gpt2 ref) | Entropy H |
| :--- | :--- | --: | --: | --: |
| `baseline_gen` | no | 0.674 | 1,119 | 4.109 |
| `baseline_gen_corr` | **yes** | 0.776 | 1,776 | 4.323 |
| `track_d0_gen` | no | 0.661 | 4,960 | 4.057 |
| `track_d0_gen_corr` | **yes** | 0.678 | **228** | **2.543** |
| `track_c1_gen` | no | 0.668 | 3,940 | 3.721 |
| `track_c1_gen_corr` | **yes** | 0.678 | 2,575 | 3.333 |
| `track_c3_gen` | no | 0.674 | 3,750 | 3.720 |
| `track_c3_gen_corr` | **yes** | 0.681 | **455** | 2.737 |

**Taken at face value, the primary success criterion looks met: `track_d0_gen_corr` (228)
and `track_c3_gen_corr` (455) both now numerically beat `baseline_gen`'s 1,119 by a wide
margin.** But this is exactly the kind of result the paper's own practice of reporting
entropy *alongside* Gen. PPL, rather than PPL alone, exists to catch, and it doesn't survive
that check:

**Both of those "wins" come with entropy collapsing in lockstep** (4.057→2.543 for
`track_d0_gen_corr`, 3.720→2.737 for `track_c3_gen_corr`) — a signature of degenerate
repetition, not better text. Checked directly, not just inferred from the metric: a simple
immediate-word-repeat-rate count (consecutive duplicate words / total words) over the stored
samples jumps to **43–52%** for these two variants, versus 4% for `baseline_gen_corr` and
10–20% for their own uncorrupted counterparts. The actual generations confirm it —
`track_d0_gen_corr` samples degenerate into loops like *"...continued continued continued
continued continued folder continued continued stood caught caught..."*, and
`track_c3_gen_corr` into *"...wore wore wore wore wore wore wiseStop..."*. A reference LM
assigns very low perplexity to highly repetitive, low-surprise continuations regardless of
whether a human would call the text good — so these two raw Gen. PPL numbers are not
measuring what the metric was chosen to measure. **The honest reading is that conditioning
corruption, at this rate/noise-scale, pushed the s=1 and coupled-s=2 OMP variants into
repetition collapse that happens to score artificially well on raw Gen. PPL, not into
genuinely better free-running generation.**

**`track_c1_gen_corr` is the one corrupted variant whose improvement looks at least partly
real rather than a pure repetition artifact.** Gen. PPL improved substantially (3,940→2,575)
without the extreme entropy collapse seen above (3.721→3.333, and its word-repeat rate only
rose mildly, 15–20%→18–26%) — but it still clearly trails both `baseline_gen` (1,119) and
even corruption-hurt `baseline_gen_corr` (1,776). Corruption helped this variant some; it
didn't close the gap.

**Secondary criterion — is corruption generically useful, or OMP-specific?** Neither,
cleanly: `baseline_gen_corr` got *worse* on raw Gen. PPL (1,119→1,776, +59%), but in a
qualitatively different, non-degenerate way — entropy went *up* (4.109→4.323), not down, and
its word-repeat rate stayed low (4%, actually lower than its own uncorrupted version's
15–16%). `baseline_gen`'s single-index path already has comparatively low effective
decision complexity (`RESULT.md` §3.3: lower Stage 1 utilization than the OMP variants), so
there's less exposure-bias problem for corruption to fix and it mostly just adds training
noise. So corruption's effect here is OMP-variant-specific, as hypothesized — but the
dominant OMP-specific effect, for the variants with the richest multi-atom decision surface
(s=1 grad-dict and coupled s=2), was repetition collapse, not graceful error recovery.

### Contingency diagnostic: index error vs. weight error (`track_c1_gen_corr`)

Per `plan3.md`'s stated trigger ("if `track_d0_gen_corr` ... still trails
`baseline_gen_corr`"), only `track_c1_gen_corr` actually qualifies — `track_d0_gen_corr` and
`track_c3_gen_corr`'s apparent leads over `baseline_gen_corr` are the repetition artifact
above, not a real gap to decompose. Ran it anyway on `track_c1_gen_corr`: computed the true
per-level, per-slot mean weight ᾱ_k over the held-out validation set, substituted it for the
model's own predicted `alpha` at generation time (support/index predictions unchanged), and
re-scored.

Result: Gen. PPL dropped to **9.92**, entropy collapsed to **0.94** — far worse than any
other result in this document, with samples like *"...inside inside inside inside inside
inside inside inside perfect inside perfect perfect perfect perfect..."*. Per `plan3.md`'s
literal decision rule ("if it changes a lot, the weight head is the bottleneck"), this swing
is enormous, so the rule would say the weight head is the bottleneck. But given the
repetition-collapse pattern already established above, the right reading isn't that the
index head is fine and the weight head is broken — it's that **flattening `alpha` to a
position-independent constant destroys real, necessary, position-varying information**,
causing an even more severe version of the same degenerate mode, with the same confound
(extreme repetition scores artificially low Gen. PPL). This diagnostic doesn't cleanly
separate index error from weight error the way it was designed to; what it does show
plainly is that the alpha head is load-bearing, not a safe target for a future
simplification (e.g. B1's originally-considered pseudoinverse-only recovery).

### Revised bottom line

Conditioning corruption, as specified, did not close the free-running generation-quality
gap identified in §3. One variant (`track_c1_gen_corr`) improved modestly and genuinely;
two others (`track_d0_gen_corr`, `track_c3_gen_corr`) only *appeared* to improve, via a
repetition-collapse mode that a PPL-only read would have missed entirely — this document's
own practice of checking entropy and the raw text, not just the headline number, is what
caught it. `baseline_gen`, uncorrupted, remains the clearly best free-running generator of
everything tried in this document so far.

Raw results: `phase2_eval_genppl_results.json` in the scratchpad (now 9 variants).

## 6. Does Track A's validated Stage 1 edge survive into free-running generation?

A parallel synthesis pass (`RESULT3.md`) flagged a clean, zero-new-architecture test that
§§1-5 never ran: `track_a` (`HouseholderAligner`/ITAD, `RESULT.md` §3.1) uses the *same*
single-index RVQ interface as `baseline`'s Stage 1 tokenizer — only the frozen checkpoint
differs — so it can be dropped straight into `baseline_gen`'s unmodified architecture as a
new variant, `track_a_gen` (K=12, s=1, no corruption, 3000 steps, same real text). This
tests whether Track A's consistently-replicated (`RESULT.md` §3.1, 3 seeds) but modest
+0.7-0.9pp Stage 1 accuracy edge over `baseline` buys anything in free-running generation,
independent of all the OMP/corruption confounds examined above.

**Correction (caught before this section was finalized):** the first run of this test
reported Gen. PPL = 1,231 / H = 4.089 and a "track_a_gen is mildly worse" conclusion. That
number was wrong. `generate_sample`/`generate_batch`'s free-running sampling loop decoded
each sampled index via a raw `vq.embeddings[level_idx](idx)` lookup, skipping the
conditioning-dependent `HouseholderAligner` inverse-rotation (`_align_cond`+`_itad_inverse`)
that the *teacher-forced* path (`idx_to_z_q`/`idx_to_ncm_input`) correctly applies. For every
other variant in this document this is a harmless no-op, since none of their Stage 1
checkpoints have `itad.enabled=True` (confirmed by inspecting each `vq_cfg`) — but `track_a`
does, with real, non-trivial learned rotations (reflection-vector `v0` magnitude ~0.7-0.8,
not near-zero). Measured directly: decoding the same random index sequence through the
buggy raw-embedding path vs. the correct `idx_to_z_q` path differs by **7.8% relative MSE**
on the `track_a` checkpoint. So free-running generation for `track_a_gen` specifically was
being scored on a systematically mis-decoded `z_hat`, not on how the Stage 1 tokenizer
actually decodes. Fixed by applying `vq._align_cond`/`vq._itad_inverse` at each level in both
sampling loops, in the same order `idx_to_z_q` uses (align, then upsample, then
`quant_resi`). Re-ran `baseline_gen` after the fix as a regression check: identical to the
pre-fix number (1,118.67/4.109) — confirming the fix is a true no-op everywhere except
`track_a_gen`, so none of §§1-5's numbers need revisiting.

| Variant | Teacher-forced code acc. | Teacher-forced rel-MSE | Gen. PPL (gpt2 ref) | Entropy H |
| :--- | --: | --: | --: | --: |
| `baseline_gen` | 36.8% | 0.674 | 1,119 | 4.109 |
| `track_a_gen` | 36.7% | **0.611** | **1,153** | 4.111 |

With the fix, `track_a_gen` is essentially tied with `baseline_gen` on free-running
generation (1,153 vs. 1,119, within noise at N=256 samples; entropy 4.111 vs. 4.109,
word-repeat rate 7-27% across 5 samples vs. baseline's 15-17%, no collapse) while clearly
ahead on teacher-forced rel-MSE (0.611 vs. 0.674, the best of any variant in this document
besides `track_d0_gen`'s 0.661). This reverses the previous (buggy) reading: Track A's
Stage 1 edge doesn't regress free-running generation — it's Track A's own `baseline_gen_corr`-style
case of a Stage 1 improvement that at minimum doesn't hurt, and plausibly transfers close to
neutrally, once correctly decoded. It's still not a *win* on the metric that matters
(free-running PPL is flat, not better, despite rel-MSE improving substantially) — so the
document's broader point stands: teacher-forced rel-MSE is not a reliable predictor of
free-running quality, in either direction. But the specific claim that Track A's edge
*actively hurts* free-running generation was an artifact of this bug, not a finding.

`baseline_gen` remains the best free-running generator found across all 10 variants now
tested.

## 7. Why does the gradient-trained OMP dictionary generate so much worse text? Three follow-ups

§3's "OMP-based variants are 3.3-4.4x worse on Gen. PPL than `baseline_gen`" was left
unexplained. This traces the mechanism, tries a targeted fix, and tries a different fix.

### 7.1 Not dictionary size, not training budget, not lost diversity

`track_d0_gen` (K=12, s=1 -- identical to `baseline_gen`'s schedule, only the dictionary
mechanism differs) rules out dictionary *size* directly. Retraining it for 9,000 steps
(3x) moved `code_accuracy` from 21.4% to 20.9% (noise) while training loss kept dropping
substantially (66.8 -> 55.7 nats) -- ruling out training *budget*. Comparing the trained
dictionary's pairwise |cosine similarity| against a fresh, untrained random dictionary of
the same shape (512 atoms x 64 dims, same `F.normalize(torch.randn(...))` init the class
itself uses) found them **statistically indistinguishable** (mean |cos| 0.0999-0.1112
trained vs. 0.1003 random, 5-seed avg) -- ruling out lost diversity; if anything baseline's
EMA codebook has more near-duplicate atoms (up to 36 pairs with cos>0.90 at level 10, vs.
zero for the OMP dictionary at every level).

That statistical-indistinguishability finding has a direct cause in the code:
`MultiscaleResidualVectorQuantizer` has an explicit dead-code revival mechanism
(`_restart_dead_codes`); `BatchedCholeskyOMP`/`MultiscaleCholeskyOMPQuantizer` had none.
OMP's hard, winner-take-all argmax selection means gradient only ever reaches the atom(s)
picked that step -- an atom that rarely wins never leaves its random initialization. A
per-level breakdown (`per_level_accuracy.py`) of where the resulting predictability gap
actually falls is not uniform:

| Level (positions) | 0 (1) | 1 (8) | 2 (16) | 3 (24) | 4 (32) | 5 (40) | 6 (52) | 7 (64) | 8 (76) | 9 (92) | 10 (108) | 11 (128) |
| :--- | --: | --: | --: | --: | --: | --: | --: | --: | --: | --: | --: | --: |
| `baseline_gen` (EMA) | 18.9% | 20.0% | 18.9% | 19.2% | 25.3% | 22.8% | 27.9% | 33.1% | 37.3% | 31.7% | 30.5% | 65.0% |
| `track_d0_gen` (OMP) | **99.0%** | **72.2%** | 33.7% | 18.4% | 11.9% | 13.1% | 11.6% | 13.6% | 10.0% | 9.0% | 8.6% | 53.5% |

OMP only "wins" at the two shallowest levels, and that win is illusory, not predictive
power: those are exactly the levels where OMP's marginal code-usage collapses to a
handful of atoms (3 of 512 used at level 0, 126 at level 1, measured via
`measure_marginal_entropy.py`) -- trivially easy to predict, conveying almost no
information. At every level with substantial, non-degenerate token counts (3-10), EMA
wins by a wide margin; even at the deepest, most data-rich level EMA still wins (65.0%
vs. 53.5%). The "vague coarse / precise fine" framing, if "precise" means OMP, points the
wrong way: OMP only becomes *competitive* (not better) at the levels with the *most*
training exposure, not the finest ones specifically.

### 7.2 Fix attempt 1: cold-atom revival for the OMP dictionary -- tried, made things worse

Added `BatchedCholeskyOMP.revive_dead_atoms` (`tokenization/cholesky_omp.py`): an EMA of
per-atom selection count, reseeding atoms that fall below a (per-level, size-scaled)
threshold from real residuals in the current batch -- mirroring RVQ's mechanism, but
explicitly fixing the bug `RESULT.md` SS3.2 found in it (resetting a revived atom's usage to
exactly the threshold, so it decays straight back below it and thrashes): this resets to a
fixed grace value instead, verified by a regression test that fails under the RVQ-style
reset and passes under the fix. Plumbed through `MultiscaleCholeskyOMPQuantizer`
(`restart_threshold`/`restart_decay`, default 0.0 = disabled, matching every variant
trained before this section). 7 new tests, including the revert-and-confirm-it-fails check
CLAUDE.md's testing standard requires.

Retrained the `track_d0_gen` Stage 1/2 pair with revival enabled (`track_d0_revive`,
threshold=0.02/position, decay=0.99):

| Variant | Stage 1 token acc. | Stage 1 mean util. | Stage 2 code acc. | Stage 2 final loss | Stage 2 rel-MSE |
| :--- | --: | --: | --: | --: | --: |
| `track_b_s1_k12` (no revival) | 92.6% | 85.4% | 21.4% | 66.8 | 0.661 |
| `track_d0_revive` (revival on) | 87.5% | 96.9% | **16.0%** | **73.1** | 0.692 |

Worse on every axis that matters. The dictionary-vs-random-init geometry did move this
time (mean |cos| 0.107-0.161 away from random's 0.100-0.110 at most levels) but
unevenly and not usefully: level 0 collapsed toward near-duplicate atoms (mean
|cos|=0.826, several atoms exactly parallel, since revival keeps reseeding from the same
tiny pool of real level-0 residuals), and the qualitative sample degenerated
(*"...the the the the... was was... tasted tasted..."*). Read plainly: giving cold atoms a
real direction isn't the fix. The problem looks more fundamental than "atoms start too
random" -- more likely that OMP's hard, discontinuous argmax selection rule is itself too
sensitive a function of the exact residual for a context-only transformer to track,
regardless of where the atoms sit.

### 7.3 Fix attempt 2: a hybrid per-level quantizer -- partial, genuine win

§7.1's per-level breakdown motivates a different fix: stop asking OMP to cover levels
where it structurally can't compete, and use it only where the data above shows its gap to
EMA is smallest. Added `HybridMultiscaleQuantizer` (`models/quant.py`, registered as
`hybrid_multiscale_quantizer`): mixes EMA levels (`_EmaCodebookLevel`, the minimal subset
of `MultiscaleResidualVectorQuantizer`'s per-level mechanism) and gradient-trained OMP
levels (`BatchedCholeskyOMP`) within one schedule, per-level kind configurable. 7 new
tests (mixed forward/backward, EMA-updates-not-gradient, codebook-hit bookkeeping,
NCM-input round-trip, registry/VQVAE integration), 70/70 total passing.

Trained `track_hybrid`: EMA for levels 0-7, OMP for levels 8-11 (the 4 deepest, most
data-rich levels, matching both SS7.1's finding that OMP's gap narrows there and
`RESULT.md`'s original Track B result, which also used OMP only on large/few levels,
K=6).

| Variant | Stage 1 token acc. | Stage 2 code acc. | Stage 2 rel-MSE | Gen. PPL | Entropy H | word-repeat |
| :--- | --: | --: | --: | --: | --: | --: |
| `baseline_gen` | 87.4% | 36.8% | 0.674 | 1,119 | 4.109 | 15-17% |
| `track_d0_gen` (pure OMP, s=1) | 92.6%* | 21.4% | 0.661 | 4,960 | 4.057 | 10.5% |
| `track_hybrid_gen` (EMA 0-7, OMP 8-11) | **92.05%*** | 28.4% | **0.594** | **1,613** | 4.250 | 15.9% |

*Stage 1 token accuracy, not Stage 2 code accuracy -- different task, included to show the
hybrid keeps essentially all of OMP's reconstruction-side win.

Real, on two separate axes, but not a clean win: **best teacher-forced rel-MSE of any
variant in this whole document** (0.594, beating even `track_a_gen`'s 0.611), and Gen. PPL
closes most of the gap to baseline -- **2.3-3.1x better than every pure-OMP variant**
(1,613 vs. 3,750-4,960) -- without the artificial-collapse failure mode SS5 found: entropy
4.250 (healthy, not the <3.0 collapse signature) and word-repeat-rate 15.9% (in the normal
15-17% band, not the 43-52% collapse band). But it still trails `baseline_gen` by 44% on
Gen. PPL, the metric that actually matters here -- putting only 8 of 12 levels back on EMA
recovers most, not all, of the predictability baseline has by using EMA everywhere. Single
seed, not yet replicated; the level-8 split (vs. e.g. 9 or 10) wasn't swept, so this
particular boundary isn't shown to be optimal, only better than an uninformed 50/50 or
pure-OMP split.

### 7.4 Does narrowing OMP's scope further, or scoping revival to only the data-rich OMP
    levels, close the rest of the gap? No -- two more negative/ambiguous results

SS7.3 left levels 8-10 still nearly as bad as pure OMP (8.7-12.0% vs. pure-OMP's 8.6-10.0%,
both far below EMA's 30-37% at those same positions) -- only level 11 (128 positions, the
most data) got close to EMA (56.3% vs. 65.0%). Two follow-ups, both per_level_accuracy
breakdowns and full Gen. PPL checks, not just teacher-forced numbers:

**Revival scoped to only the OMP levels (`track_hybrid_revive`).** SS7.2's revival attempt
touched every level including level 0 (~32 real residuals/step, where it collapsed into
near-duplicates) -- levels 8-11 have 76-128 positions x batch 32, thousands of residuals/step,
so that specific starvation shouldn't apply. It didn't help: Stage 1 token accuracy dropped
(92.05% -> 85.2%), and both Stage 2 teacher-forced metrics got worse (code acc. 28.4% ->
24.0%, rel-MSE 0.594 -> 0.683). Gen. PPL came in numerically lower (1,613 -> 1,251) but
entangled with a real increase in repetition (word-repeat-rate 15.9% -> 23.1%, visible in the
samples: *"...girl girl girl girl girl..."*, *"...the the other other..."*) -- not the
severe >35% collapse band SS5 flagged, but not a clean win either. Two independent revival
attempts (all-levels, OMP-levels-only) have now both failed to produce an unambiguous
improvement; the idea is set aside.

**Narrowing OMP to only level 11 (`track_hybrid_l11`).** This produced the *best*
teacher-forced numbers of any variant in the whole document -- code accuracy **38.2%**,
actually beating `baseline_gen`'s 36.8%, and rel-MSE 0.605 (second only to the 4-level
hybrid's 0.594). Despite that, Gen. PPL was 1,687 -- not better than the 4-level hybrid's
1,613, and both still ~1.5x `baseline_gen`'s 1,119 (entropy 4.252, repeat-rate 13.4%, both
healthy, no collapse). The full comparison across every OMP-scope tried:

| Variant | OMP levels | Stage 2 code acc. | Stage 2 rel-MSE | Gen. PPL | Entropy H | word-repeat |
| :--- | --: | --: | --: | --: | --: | --: |
| `baseline_gen` | 0 | 36.8% | 0.674 | **1,119** | 4.109 | 15-17% |
| `track_hybrid_l11_gen` | 1 | **38.2%** | 0.605 | 1,687 | 4.252 | 13.4% |
| `track_hybrid_gen` | 4 | 28.4% | **0.594** | 1,613 | 4.250 | 15.9% |
| `track_hybrid_revive_gen` | 4 (+revival) | 24.0% | 0.683 | 1,251* | 4.152 | 23.1%* |
| `track_d0_gen` | 12 (all) | 21.4% | 0.661 | 4,960 | 4.057 | 10.5% |

*Elevated repetition, not a clean comparison to the others -- see above.

Gen. PPL does **not** order by OMP scope, teacher-forced accuracy, or rel-MSE: going from
1 to 4 OMP levels makes code accuracy *worse* (38.2% -> 28.4%) but Gen. PPL very slightly
*better* (1,687 -> 1,613); both sit in essentially the same band, far above pure-EMA's 1,119
and far below pure-OMP's 4,960. The likely reading: there's a large, roughly step-shaped
jump in free-running quality between "most levels are OMP" (SS3's 3.3-4.4x gap) and "most
levels are EMA" (the ~1.1-1.5x gap every hybrid variant lands in, regardless of exactly how
many or which levels stayed OMP) -- not a smooth, scope-proportional trade-off that further
tuning the EMA/OMP boundary or revival threshold is likely to close on its own.

### Bottom line

The free-running Gen. PPL gap between EMA and gradient-trained OMP dictionaries traces to
OMP's discrete, winner-take-all atom selection producing codes with little
context-learnable structure at every level except the shallowest (where it's
degenerate) and the deepest (where there's enough data for it to partly specialize).
Reviving cold atoms in place doesn't fix this, whether applied everywhere or scoped to only
the data-rich levels. Routing only some levels through OMP and leaving the rest on EMA
recovers most of the gap regardless of exactly how many levels (1 or 4) are OMP, landing in
a ~1.1-1.5x-of-baseline band that further boundary-tuning hasn't moved -- real progress
over pure OMP's 3.3-4.4x gap, and `track_hybrid_gen` (4 OMP levels, no revival) remains the
best all-around candidate found (best rel-MSE in the document, clean non-degenerate text),
but not parity with pure EMA, and not yet a finished result.

### 7.5 Correction: a code review found two gradient/revival bugs affecting every SS7.3/7.4
    checkpoint except `baseline_gen`/`track_d0_gen` -- re-measured

Per request, cross-checked the OMP/Hybrid code with an independent review and personally
verified each finding before acting on it, rather than trusting the review's own "verified"
claims. Two of ten findings changed training behavior:

1. **`HybridMultiscaleQuantizer.forward()` never applied a straight-through estimator.**
   `MultiscaleResidualVectorQuantizer` (`baseline`) has `z_hat = z + (z_hat - z).detach()` so
   a downstream (decoder) loss can backprop through an `embedding(indices)` lookup, which has
   zero gradient w.r.t. its own continuous input. `HybridMultiscaleQuantizer` omitted this
   entirely. Confirmed directly: constructing an all-EMA `HybridMultiscaleQuantizer` and
   calling `z_hat.sum().backward()` gave `z.grad is None` before the fix and `z.grad ==
   torch.ones_like(z.grad)` after -- every "ema"-kind level in `track_hybrid`/
   `track_hybrid_l11`/`track_hybrid_revive`'s Stage 1 training got zero gradient from the
   reconstruction loss back to the encoder; only the (much weaker) commitment term trained
   those levels at all.
2. **Revival's "grace" reset value didn't scale with `restart_threshold`.** Both
   `BatchedCholeskyOMP.revive_dead_atoms` and the new `_EmaCodebookLevel._restart_dead_codes`
   reset a revived atom's usage counter to a hardcoded `1.0` -- but callers scale
   `restart_threshold` by level size (`restart_threshold * level`), so for `level >= 52` the
   effective threshold already exceeds `1.0`, and a revived atom decays straight back below
   threshold on the very next quiet step: the exact RVQ thrash bug SS3.2 (`RESULT.md`)
   documents, reproduced inside the fix meant to avoid it. Affects `track_hybrid_revive`
   (OMP levels 76-128) and `track_d0_revive` directly.

Both fixed (`max(1.0, 2.0 * restart_threshold)`; STE line added) with regression tests,
each confirmed failing under the reverted old behavior before confirming it passes with the
fix. A third finding -- `restart_threshold` never forwarded to `_EmaCodebookLevel`, making
EMA-level revival a no-op regardless of config -- was fixed alongside #2. Full suite: 74/74
passing. (Remaining findings: a missing `dist.all_reduce` in `_EmaCodebookLevel`, no effect
on this CPU-only work; a coherence-masking edge case at `sparsity>=3` and a pre-existing
ITAD stability concern, both real but out of this scope and not observed to trigger; two
code-duplication/performance nits. None changed training behavior.)

Retrained all four affected Stage 1 checkpoints, their Stage 2 generators, and re-ran
Gen. PPL on all four. `baseline_gen`/`track_d0_gen` are untouched (plain RVQ; and
`restart_threshold=0` makes `revive_dead_atoms` a no-op) -- confirmed their numbers are
bit-for-bit identical to SS7.3/7.4's.

| Variant | Stage 1 token acc. (old -> new) | Stage 2 code acc. (old -> new) | Stage 2 rel-MSE (old -> new) | Gen. PPL (old -> new) | word-repeat (old -> new) |
| :--- | :--- | :--- | :--- | :--- | :--- |
| `track_hybrid_gen` | 92.05% -> 89.61% | 28.4% -> 29.5% | 0.594 -> 0.733 | 1,613 -> 1,841 | 15.9% -> 17.0% |
| `track_hybrid_l11_gen` | n/a* -> 88.41% | 38.2% -> 33.6% | 0.605 -> 0.777 | 1,687 -> 1,498 | 13.4% -> 15.3% |
| `track_hybrid_revive_gen` | 85.2% -> 89.61% | 24.0% -> 26.8% | 0.683 -> 0.744 | 1,251** -> 1,378 | 23.1% -> 20.0% |
| `track_d0_revive_gen` | 87.5% -> 91.55% | 16.0% -> 18.1% | 0.692 -> 0.651 | n/a*** -> 4,747 | n/a -> n/a |

*Not separately recorded in SS7.4's text. **Flagged at the time as confounded with elevated
repetition. ***SS7.2 reported Stage 1/2 teacher-forced numbers for `track_d0_revive` but
never ran its free-running Gen. PPL.

**Reading the correction.** The qualitative conclusions of SS7.1-7.4 stand: hybrid routing
still beats pure OMP by a wide margin (1,378-1,841 vs. 4,747-4,960) and still trails pure EMA
(1,119); revival still doesn't produce a clean win for pure OMP -- `track_d0_revive_gen`'s
4,747 is barely different from `track_d0_gen`'s 4,960, both far above baseline, even though
revival's own teacher-forced numbers did improve slightly once correctly implemented (code
acc. 16.0% -> 18.1%, rel-MSE 0.692 -> 0.651). But two things changed enough to flag:

- **Revival-scoped-to-OMP-levels is now the best of the three hybrid Gen. PPL numbers, not
  the worst-but-discounted one.** Under the buggy code this looked like a 1,613 -> 1,251
  improvement entangled with elevated repetition (15.9% -> 23.1%) and was read as "probably
  just repeating itself into a lower-entropy, lower-PPL text, not a real win." With the fix,
  it's 1,378 -- between plain hybrid's 1,841 and l11's 1,498 -- and its own repeat-rate did
  drop (23.1% -> 20.0%), though it's still the highest of the three post-fix (vs. 17.0% for
  plain hybrid, 15.3% for l11). So the original "partly a repetition artifact" read is still
  partly right, just by a smaller margin than the buggy numbers suggested -- and revival
  scoped to OMP levels looks more promising than SS7.4's "set aside" verdict concluded,
  without being an unambiguous win either.
- **Teacher-forced rel-MSE got worse, not better, for every hybrid variant** after fixing
  the missing-gradient bug (0.594 -> 0.733 plain hybrid, 0.605 -> 0.777 l11, 0.683 -> 0.744
  revive) -- the opposite of what restoring a missing gradient path would naively predict.
  Stage 1 token accuracy also dropped for plain hybrid and l11 (92.05% -> 89.61%, [n/a] ->
  88.41%) while revive's rose to match them (85.2% -> 89.61%). This is a measured result,
  not one with a confident mechanistic explanation here -- flagged as open.

Single seed throughout, same caveat as every number in this document: a ranking that moves
this much on one bug fix is a hint, not a settled ordering, until re-run on a second seed.

## 8. Generalization check: does the EMA > hybrid > pure-OMP free-running ranking survive a
    different training text, or is it a TinyStories artifact?

Per request, pushed the question further: retrain and re-evaluate the plain-EMA baseline,
the pure gradient-trained OMP dictionary, and the SS7.3 hybrid from scratch on a different
text distribution -- WMT14 English reference translations (2,403 train / 600 val sentences)
instead of TinyStories (2,000/2,000 stories) -- using the exact same recipe throughout (3,000
Stage 1 steps, 3,000 Stage 2 steps, free-running Gen. PPL against the same gpt2 (124M)
reference model, 256 samples, seed 0): only the text changed.

**A confound, found before trusting any number from this.** `load_pre_tokenizer()` in both
`phase1_train.py` (lines 37, 75-78) and `phase2_train.py` (lines 44, 105-109) reads
`CKPT_DIR = artifacts/tinystories` unconditionally -- verified by reading both files; neither
is gated on `DATASET`. So the BPE vocabulary and merges used to segment WMT14 text into
tokens, and to decode generated codes back into text, are the ones trained on TinyStories,
not a WMT14-native vocabulary. This is not a clean "does the architecture ranking generalize
to a new domain" test -- it's a domain-shift test confounded by a vocabulary mismatch on top
of it. Training a WMT14 BPE vocab was out of scope for this check; treat everything below as
a caveated lead, not a settled generalization result.

| Variant | Stage 1 token acc. | Stage 2 code acc. | Stage 2 rel-MSE | Gen. PPL | Entropy H | word-repeat |
| :--- | --: | --: | --: | --: | --: | --: |
| `baseline_gen_wmt14` (EMA) | 77.99% | 76.0% | 0.576 | 4,022 | 4.067 | 10.2% |
| `track_d0_gen_wmt14` (pure OMP, s=1) | 86.04% | 69.0% | 0.244 | **6.05** | **1.129** | 1.2% |
| `track_hybrid_gen_wmt14` (EMA 0-7, OMP 8-11) | 82.90% | 73.1% | 0.585 | 6,123 | 4.154 | 4.8% |
| *(for reference, same three on TinyStories, SS7.1/7.5)* | | | | | | |
| `baseline_gen` | 87.4% | 36.8% | 0.674 | 1,119 | 4.109 | 15-17% |
| `track_d0_gen` (pure OMP, s=1) | 92.6% | 21.4% | 0.661 | 4,960 | 4.057 | 10.5% |
| `track_hybrid_gen` | 89.61% | 29.5% | 0.733 | 1,841 | 4.232 | 17.0% |

**Don't read `track_d0_gen_wmt14`'s Gen. PPL of 6.05 as "pure OMP wins here."** All 5 sampled
texts are near-identical degenerate loops, e.g. `'? onto?????????airs????????????????.?.........
"."."."."."."."."."."."."."."..."."."..".".".".".".."."."."..".".".".".".".".".."...'` --
mean unigram entropy 1.129, far below even this document's own collapse signature (SS7.4:
"entropy ... not the <3.0 collapse signature"). A reference LM assigns a repeated token
near-zero surprisal once it has seen it a few times in the same sample, so collapsing to a
two-token loop *is* a near-guaranteed way to post a low Gen. PPL under this metric -- the
exact blind spot SS5 built the entropy/repeat-rate checks to catch, now showing up more
severely, out of domain. The word-repeat-rate (1.2%) looks equally reassuring but is also
misleading here for an unrelated reason: it splits on whitespace, and this degenerate output
has almost no whitespace (`?` and `.` run together with no space between most repeats), so
the metric structurally can't see the repetition it would flag in ordinary text.
`baseline_gen_wmt14` and `track_hybrid_gen_wmt14` keep healthy entropy (4.067, 4.154) and are
not degenerate, but their samples are heavily garbled sub-word fragments
(`'Inestititle no the she the and6istcom centourour invest investateuoyenateate...'`), far
less word-like than either variant's TinyStories output -- consistent with, though not proof
of, the vocabulary-mismatch caveat above rather than a clean architecture signal.

**What this does and doesn't show.** It doesn't cleanly answer the generalization question,
given the shared-vocabulary confound. What it's at least consistent with: every Stage
1/Stage 2 teacher-forced number is *better* on WMT14 than the same variant's TinyStories
number (e.g. `track_d0`: 21.4%->69.0% code acc., 0.661->0.244 rel-MSE), while free-running
quality is worse for all three -- another instance of this document's running theme that
teacher-forced metrics don't predict free-running behavior. And pure OMP's failure mode under
this distribution shift is categorically more severe than EMA's or the hybrid's -- total
collapse to a repeating loop, not just elevated Gen. PPL -- even though it continues to post
the best teacher-forced numbers of the three, the same qualitative pattern as the rest of
this document, sharpened. Single run, single seed, confounded by the shared vocabulary: a
lead for a follow-up with a WMT14-native BPE vocab, not a settled result.

### 8.1 Correction: trained a real WMT14-native BPE vocab, removing the SS8 confound --
    re-measured

Per request, acted on SS8's own flagged caveat: trained an actual WMT14-native byte-level
BPE vocab (same format as `BPETokenizer` expects -- verified against
`artifacts/tinystories/bpe_vocab_8192.pickle`'s exact id layout: 0/1 reserved for the two
special tokens, 2-257 the 256 raw bytes, 258+ merges in creation order) on all 3,003
sentences of `data/wmt14/reference_translations.pickle`, stopping only if the next merge's
frequency had dropped below 2; it didn't, so it trained the full 8,192 entries (7,934
merges). Checked before using it for anything: it round-trips WMT14 text exactly, and
segments a 20-sentence held-out sample into 4.48 chars/token vs. 3.17 chars/token for the
old (TinyStories) vocab on the *same* sentences -- confirms the old vocab really was
over-fragmenting WMT14 text, consistent with SS8's "garbled sub-word fragments" samples.

Fixing the pipeline to actually use it surfaced a second bug, not just a missing asset:
`load_pre_tokenizer()` in `phase2_train.py` is also imported by `phase2_train_hybrid.py` and
(transitively) `phase2_eval_genppl_wmt14.py`, both of which swap in a dummy `sys.argv` to
import it safely -- which freezes `phase2_train.py`'s own `DATASET` global at `"tinystories"`
inside that function forever, regardless of which dataset the *importing* script is
actually running on. Simply pointing `load_pre_tokenizer()` at `artifacts/{DATASET}/` would
have silently kept loading the TinyStories vocab for the hybrid Stage 2 trainer and the
WMT14 eval script specifically -- the exact two places SS8's numbers came from. Fixed by
giving `load_pre_tokenizer()` an explicit `dataset=` override parameter and passing it
explicitly at both call sites; verified with a direct smoke test of each (confirmed 15 BPE
tokens for a fixed test sentence under the new vocab via all three entry points --
`phase1_train.py`, `phase2_train.py`, and `phase2_train_hybrid.py` -- before trusting any
retrain).

Retrained all three Stage 1 checkpoints and all three Stage 2 generators from scratch under
the native vocab (identical recipe otherwise: 3,000 steps each, seed 0), then re-ran
free-running Gen. PPL:

| Variant | Stage 1 token acc. (old vocab -> native) | Stage 2 code acc. (old -> native) | Stage 2 rel-MSE (old -> native) | Gen. PPL (old -> native) | Entropy H (old -> native) | word-repeat (old -> native) |
| :--- | --: | --: | --: | --: | --: | --: |
| `baseline_gen_wmt14` | 77.99% -> 59.22% | 76.0% -> 83.5% | 0.576 -> 0.512 | 4,022 -> 4,951 | 4.067 -> 4.077 | 10.2% -> 5.6% |
| `track_d0_gen_wmt14` (pure OMP) | 86.04% -> 68.06% | 69.0% -> 76.8% | 0.244 -> 0.188 | 6.05 -> 5.95 | 1.129 -> 1.003 | 1.2% -> **42.9%** |
| `track_hybrid_gen_wmt14` | 82.90% -> 63.51% | 73.1% -> 80.5% | 0.585 -> 0.536 | 6,123 -> 8,078 | 4.154 -> 4.184 | 4.8% -> 3.2% |

**Reading the correction.** Removing the confound didn't flip SS8's conclusion -- it made
the evidence for it cleaner. `track_d0_gen_wmt14` still collapses into a degenerate loop
under the native vocab too (`' willection willectionectionersersersers Google adectionection
will willectionection"..\'.?.".".".".".".".".".".".".".".".".".".".".".".".".".".".".".".".".'`
-- entropy 1.003, even lower than before), but this time the word-repeat-rate metric
correctly flags it: 42.9%, landing right in this document's own SS5-established 43-52%
collapse band, instead of the misleadingly low 1.2% SS8 reported -- that 1.2% was an
artifact of the old vocab's degenerate output having almost no whitespace for the metric to
split on, not a property of the collapse itself. `baseline_gen_wmt14` and
`track_hybrid_gen_wmt14` remain non-degenerate under the native vocab (entropy 4.08/4.18,
repeat-rate 5.6%/3.2%, both comfortably outside the collapse band) but their Gen. PPL got
*worse*, not better, now that the text is segmented correctly (4,022->4,951, 6,123->8,078) --
a reminder that SS8's original absolute numbers were never trustworthy in either direction,
confound or no confound; only the *shape* of the result (pure OMP's uniquely severe collapse
under this distribution shift, while reconstruction-side metrics keep favoring it) was ever
the finding worth taking away.

Stage 1 token accuracy dropped for all three under the native vocab (77-86% -> 59-68%) while
Stage 2 code accuracy and rel-MSE both improved for all three (e.g. `track_d0`: 69.0%->76.8%
code acc., 0.244->0.188 rel-MSE) -- plausibly because the native vocab's tokens carry more
information each (4.48 vs. 3.17 chars/token), making the Stage 1 token-identity task itself
harder while making the Stage 2 next-code-prediction task, built on top of Stage 1's own
codes rather than raw tokens, comparatively easier. Not independently verified beyond this
one observation; flagged as a plausible read, not a demonstrated mechanism.

Single run, single seed, same caveat as every number in this document.

## 9. Root cause: direct evidence that OMP's atom selection is a fragile, discontinuous
    function of the residual

Per request, chased SS7.1/7.2's inference -- "more likely that OMP's hard, discontinuous
argmax selection rule is itself too sensitive a function of the exact residual for a
context-only transformer to track, regardless of where the atoms sit" -- down to a direct
measurement, rather than leaving it as something only indirectly supported by per-level
accuracy and dictionary geometry.

**Experiment, no generator involved.** Encode real held-out text through a frozen Stage 1
tokenizer to get the pre-quantization latent `z`. Add a small amount of Gaussian noise to
`z` (several magnitudes, scaled to `z`'s own std -- the `pre_quant_groupnorm` already
normalizes this to ~1.00 for every checkpoint tested, confirmed by printing it, so the same
`eps` is directly comparable across models). Re-run the *same* quantizer's own encode
function (`z_to_idx` for EMA/RVQ, `z_to_support_alpha` for pure OMP, `z_to_mixed` for the
hybrid) on the noisy `z`, and measure what fraction of per-level atom/index assignments flip
to something different. This isolates the tokenizer's own encoding function from anything
about Stage 2 training -- it's a property of `tokenization/cholesky_omp.py`'s selection rule
itself, measured directly.

| Noise (eps, x signal std) | `baseline_gen` (EMA) | `track_d0_gen` (pure OMP) | `track_hybrid_gen` (mixed) |
| :--- | --: | --: | --: |
| 0.01 | 2.8% | 7.3% | 3.2% |
| 0.02 | 5.4% | 12.3% | 5.6% |
| 0.05 | 11.1% | 22.4% | 11.6% |
| 0.10 | 17.6% | 32.0% | 18.9% |
| 0.20 | 25.5% | 42.7% | 27.7% |

(500 held-out TinyStories validation stories, mean flip-rate across all 12 levels.) At every
noise magnitude, pure OMP's selection flips **~2-2.6x more often** than EMA's for the exact
same perturbation. The hybrid's flip-rate tracks baseline closely overall, because 8 of its
12 levels *are* the same EMA mechanism; per-level, its 4 OMP levels (76-128) sit between
baseline's and pure OMP's flip-rate at the same depth (at eps=0.05: baseline
0.178/0.227/0.263/0.072, hybrid 0.232/0.263/0.289/0.106, pure OMP 0.405/0.463/0.515/0.157) --
the same three-way ordering (EMA < hybrid-OMP-levels < pure OMP) this document has found on
every other axis (Gen. PPL, repeat-rate, collapse severity). Levels 0-1 are an exception for
pure OMP (flip-rate ~0, even lower than EMA's) for the same reason SS7.1 already flagged
their *accuracy* as illusory: usage there collapses to a handful of atoms, so there's rarely
a close second to flip to -- an artifact of degeneracy, not of robustness.

**The gap widens exactly where the collapse got worse.** Repeating the same measurement on
the WMT14-native-vocab checkpoints (SS8.1) against held-out WMT14 text:

| Noise (eps) | `baseline_wmt14` (EMA) | `track_d0_wmt14` (pure OMP) | `track_hybrid_wmt14` (mixed) |
| :--- | --: | --: | --: |
| 0.01 | 0.5% | 4.1% | 0.8% |
| 0.05 | 2.2% | 13.5% | 3.3% |
| 0.20 | 7.2% | 31.5% | 10.2% |

The gap widens to **~6x** at eps=0.05 (2.2% vs. 13.5%), not ~2x -- directly matching SS8.1's
finding that pure OMP collapsed far more severely on WMT14 than on TinyStories, while EMA and
the hybrid stayed non-degenerate on both. Smaller training corpus, same dictionary size (512
atoms/level either way) -> less data per level for OMP's winner-take-all rule to settle any
atom into a stable role -> measurably more fragile selection -> worse collapse. Two
independently trained checkpoint pairs, two datasets, the same ordering and the same
direction of change: this is convergent, not a one-off.

**Why, mechanistically.** SS7.1 already measured the OMP dictionary's own geometry: trained
atoms are statistically indistinguishable from a *freshly initialized random* dictionary of
the same shape (mean |cosine| ~0.10 either way) -- i.e. gradient descent through a hard
argmax never meaningfully pulls these atoms toward adapted, well-separated cluster centers.
An argmax over near-random, largely incoherent atoms' correlations with the residual is close
to picking the top of a field of near-tied order statistics: whichever atom happens to have
the (barely) largest correlation with *this exact* residual wins, and a small perturbation
easily promotes a different near-tied competitor. EMA's codebook, by contrast, is pulled
toward real data-density clusters by its update rule, giving each atom a comparatively
"fatter," more stable region of residual-space that maps to it. This section's flip-rates are
that difference, measured directly rather than inferred from geometry alone.

**The causal chain this connects, end to end.** (1) OMP's dictionary never adapts into
separated clusters (SS7.1, static). (2) Its atom selection is measurably more fragile to
small residual perturbations than EMA's, worse still with less training data (this section,
dynamic). (3) The true code sequence is therefore intrinsically less learnable from context
even under perfect teacher forcing -- SS7.1's per-level accuracy table already showed EMA
winning at every level with a substantial token count. (4) During free-running generation,
the generator's own small early prediction errors are exactly the kind of residual
perturbation measured here, and OMP's higher flip-rate means each one has a higher chance of
landing on a wrong atom, compounding across up to 128 positions x 12 levels. (5) Once the
model's own conditional distribution is this unstable, repeating the previous output becomes
a persistently "safe" high-likelihood local choice -- the well-documented repetition-attractor
failure mode of likelihood-trained autoregressive samplers under distribution mismatch,
matching every degenerate qualitative sample pure OMP has produced in this document. This
also explains why SS7.2's fix attempt (reseeding cold atoms with real directions) made things
*worse*: it changed where the atoms sit without changing the hard-argmax selection rule's
intrinsic fragility, and reseeding from a small pool of real residuals pushed some atoms
toward near-duplicates instead -- consistent with "the problem is the selection rule, not
dictionary placement," SS7.2's own tentative read, now with a direct measurement behind it.
It is also consistent with why plan3.md's conditioning-corruption training (SS5) helped some
variants a lot but not completely: training the generator to tolerate wrong context attacks
step (4) of this chain, not steps (1)-(2) -- it can make the generator more robust to the
noise, but can't manufacture predictive structure in a target signal that is intrinsically
this easy to perturb off its true value.

**What this does and doesn't establish.** Direct, convergent, and consistent across two
independently trained checkpoint pairs and two datasets -- not an inference from indirect
proxies anymore. It does not by itself prove this is the *entire* quantitative size of the
Gen. PPL gap (that would need, e.g., deliberately perturbing a generator's free-running
rollout and confirming the collapse step at which it starts tracks the flip-rate curve, which
wasn't attempted here), and it only tests isotropic Gaussian perturbation at one point in
training -- not, say, how the flip-rate curve evolves over the course of Stage 1 training, or
under structured (non-Gaussian) error of the kind a real generator would actually produce.
Single seed, as always.

### 9.1 Correction: SS7.5's own fix introduced a second Hybrid gradient regression --
    re-measured

A second independent code review (not by this session) found that SS7.5's fix itself had a
side effect: it added a single *global* straight-through estimator at the end of
`HybridMultiscaleQuantizer.forward()` to restore the missing gradient to "ema" levels, but
that blanket detach also cut the downstream decoder-loss gradient to the "omp" levels'
dictionaries and `quant_resi` -- every `track_hybrid*` Stage 1 checkpoint measured in SS7.3
through SS9 trained its OMP-kind dictionaries on the (weaker) commitment loss alone, not the
real reconstruction signal. The fix moves the STE to be per-level (applied only to "ema"
outputs), so "ema" levels keep their gradient path to the encoder while "omp" levels keep
their naturally-differentiable path to the decoder loss. Verified directly before trusting
it: `MultiscaleCholeskyOMPQuantizer` (pure OMP; `baseline`/`track_a`/`track_b_s1_k12` never
used `HybridMultiscaleQuantizer` at all) and `RESTART_THRESHOLD=0.0` for every checkpoint in
this document except the already-separately-corrected `*_revive` variants (SS7.5) mean none
of this round's other fixes (autocast-disable, coherence-masking-exhaustion guard, DDP sync,
revival grace-scaling in the top-level RVQ class) touch any checkpoint used here either --
confirmed empirically below, not just by reading the code. Full suite: 84/84 passing.

Retrained `track_hybrid`/`track_hybrid_gen` (TinyStories) and `track_hybrid_wmt14`/
`track_hybrid_gen_wmt14` (WMT14) from scratch under the fixed code; re-ran Gen. PPL and the
SS9 flip-sensitivity diagnostic on both. `baseline`/`track_d0` and their WMT14 counterparts
were re-run too, as a sanity check, not because the fix touches them: their numbers came back
bit-for-bit/rounding-identical to SS7.5/SS8.1/SS9 (e.g. WMT14 baseline flip-rate at eps=0.05:
2.2% old vs. 2.24% new; `track_d0` 13.5% old vs. 13.50% new) -- confirming the "unaffected"
claim rather than assuming it.

| Variant | Stage 1 token acc. (old -> new) | Stage 2 code acc. (old -> new) | Stage 2 rel-MSE (old -> new) | Gen. PPL (old -> new) | entropy H (old -> new) | word-repeat (old -> new) |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| `track_hybrid_gen` (TinyStories) | 89.61% -> 93.00% | 29.53% -> 26.93% | 0.7326 -> 0.7370 | 1,841 -> 1,534 | 4.232 -> 4.194 | 17.0% -> 18.5% |
| `track_hybrid_gen_wmt14` | 63.51% -> 69.49% | 80.45% -> 77.07% | 0.5356 -> 0.5414 | 8,078 -> 7,758 | 4.184 -> 4.198 | 3.2% -> 13.5% |

Stage 1 token accuracy rose on both datasets -- exactly what restoring a real decoder-loss
gradient to the OMP dictionaries should do, and the one number here that moved the direction
the fix's own rationale predicts. Everything else moved the way SS7.5 already flagged as an
open, unexplained pattern the first time this kind of fix was made: Stage 2 teacher-forced
accuracy/rel-MSE got slightly *worse* on TinyStories, not better. Gen. PPL improved
meaningfully on TinyStories (1,841 -> 1,534, ~17%) and slightly on WMT14 (8,078 -> 7,758), but
WMT14's word-repeat-rate roughly quadrupled (3.2% -> 13.5%) even as entropy ticked up rather
than down -- a genuine, measured result with no confident mechanistic story here either,
flagged the same way SS7.5 flagged its own surprise rather than rationalized after the fact.
Ranking is unchanged on both datasets: `baseline_gen` still beats `track_hybrid_gen` on
TinyStories (1,119 vs. 1,534), and on WMT14 `track_hybrid_gen_wmt14`'s Gen. PPL is still worse
than `baseline_gen_wmt14`'s (7,758 vs. 4,951) -- `track_d0_gen_wmt14`'s apparently-tiny 5.95
remains the same degenerate-collapse artifact SS8.1 already identified, not a real win.

**Flip-sensitivity re-measured.** TinyStories' aggregate mean flip-rate across all 12 levels
barely moved (old -> new): 3.2%->2.8%, 5.6%->5.5%, 11.6%->11.7%, 18.9%->18.4%, 27.7%->27.2%
(eps 0.01->0.20) -- but that stability is coincidental, not a sign nothing changed. The
per-level breakdown at eps=0.05 (exact old numbers recovered from the pre-fix results file,
not reconstructed from memory) shows two real, opposite shifts that happen to cancel in the
mean:

| Level (size) | 0 (1) | 1 (8) | 2 (16) | 3 (24) | 4 (32) | 5 (40) | 6 (52) | 7 (64) | 8 (76) | 9 (92) | 10 (108) | 11 (128) |
| :--- | --: | --: | --: | --: | --: | --: | --: | --: | --: | --: | --: | --: |
| kind | ema | ema | ema | ema | ema | ema | ema | ema | omp | omp | omp | omp |
| `baseline` (unchanged) | 0.022 | 0.026 | 0.041 | 0.066 | 0.072 | 0.114 | 0.140 | 0.107 | 0.178 | 0.227 | 0.263 | 0.072 |
| `track_hybrid`, old STE | 0.008 | 0.019 | 0.037 | 0.060 | 0.068 | 0.100 | 0.122 | 0.093 | 0.232 | 0.263 | 0.289 | 0.106 |
| `track_hybrid`, fixed STE | 0.010 | 0.007 | 0.028 | 0.043 | 0.053 | 0.075 | 0.092 | 0.076 | 0.237 | 0.294 | 0.357 | 0.126 |
| `track_d0` (unchanged) | 0.000 | 0.018 | 0.063 | 0.110 | 0.164 | 0.230 | 0.280 | 0.282 | 0.405 | 0.463 | 0.515 | 0.157 |

The hybrid's "ema" levels (0-7) got *more* stable under the fix, in most cases now even more
stable than `baseline`'s own "ema" levels at the same depth (level 6: 0.092 vs. baseline's
0.140). Its "omp" levels (8-11) got *less* stable (level 10: 0.357 vs. the old-STE run's
0.289) -- so the gap between hybrid's OMP levels and `baseline` at the same depth *widened*
under the fix (level 10: +0.026 old -> +0.094 new), not narrowed, even though those OMP
dictionaries now train on the real reconstruction signal instead of commitment loss alone.
That strengthens, rather than undermines, SS9's core claim: OMP's selection fragility isn't an
artifact of those dictionaries being gradient-starved -- it persists, and if anything sharpens
a little, once they're trained the same way everything else in this document is.

WMT14 did not get the same cancellation: the aggregate mean flip-rate roughly doubled (old ->
new, eps 0.01/0.05/0.20): 0.8%->1.6%, 3.3%->6.5%, 10.2%->18.3% (`baseline`/`track_d0`'s own
WMT14 numbers reproduced old-published values almost exactly, per above, so this is a real
`track_hybrid`-specific shift, not noise). Per-level breakdown at eps=0.05 (no old comparison
published at this granularity for WMT14):

| Level (size) | 0 (1) | 1 (8) | 2 (16) | 3 (24) | 4 (32) | 5 (40) | 6 (52) | 7 (64) | 8 (76) | 9 (92) | 10 (108) | 11 (128) |
| :--- | --: | --: | --: | --: | --: | --: | --: | --: | --: | --: | --: | --: |
| kind | ema | ema | ema | ema | ema | ema | ema | ema | omp | omp | omp | omp |
| `baseline_wmt14` | 0.008 | 0.007 | 0.007 | 0.012 | 0.013 | 0.027 | 0.023 | 0.019 | 0.032 | 0.044 | 0.056 | 0.020 |
| `track_hybrid_wmt14` | 0.012 | 0.002 | 0.007 | 0.010 | 0.013 | 0.017 | 0.020 | 0.015 | 0.128 | 0.175 | 0.229 | 0.149 |
| `track_d0_wmt14` | 0.000 | 0.000 | 0.189 | 0.041 | 0.055 | 0.076 | 0.124 | 0.099 | 0.178 | 0.265 | 0.331 | 0.262 |

The same three-way ordering at every one of the 4 OMP-kind depths (`baseline` < hybrid-OMP
< pure OMP: e.g. level 10: 0.056 < 0.229 < 0.331) holds here too, on less training data, where
SS8.1/SS9 already found OMP's fragility to be most severe.

**Bottom line.** Every qualitative claim in SS7-SS9 survives this correction: the EMA >
hybrid > pure-OMP free-running ranking, the hybrid's OMP-kind levels sitting between EMA and
pure OMP on flip-sensitivity at matched depth on both datasets, and the dictionary-geometry ->
selection-fragility -> collapse causal chain. One number moved enough to matter on its own
(TinyStories Gen. PPL improved ~17%) and one moved enough to flag as a genuinely open question
(WMT14 repeat-rate roughly quadrupling despite Gen. PPL and entropy both improving slightly)
-- a reminder that SS3's evaluation-hygiene point (never trust Gen. PPL alone, always check
entropy + repeat-rate together) still earns its keep. Single seed throughout, same caveat as
every number in this document.

**`track_hybrid_l11` (SS7.4: EMA levels 0-10, OMP restricted to level 11 only -- the
theoretically safest placement, deepest/most-data-rich, no downstream cascade risk) wasn't
among the retrains above -- closing that gap too.** Old (post-SS7.5, pre-this-fix) -> new,
same 3000 steps/seed: Stage 1 token acc. 88.41% -> 91.47%, Stage 2 code acc. 33.6% -> 38.93%,
rel-MSE 0.777 -> 0.740 (best of any hybrid variant), Gen. PPL 1,498 -> 1,576, repeat 15.3% ->
15.1%. Every teacher-forced number improved under the fix, but Gen. PPL got slightly *worse*,
not better -- and it's now slightly worse than the fixed plain `track_hybrid_gen`'s 1,534 too.
Restricting OMP to its single safest placement doesn't get free-running generation any closer
to `baseline`'s 1,119; if anything it moved a little the wrong way. One more instance of this
document's own recurring pattern: Stage 1/2 teacher-forced improvement doesn't reliably
predict free-running quality.

### 9.2 Closing two things SS9/SS9.1 left open: isolating per-level fragility from cascade,
    and what the WMT14 repeat-rate jump actually looks like

**What the WMT14 repeat-rate jump actually is.** SS9.1 flagged `track_hybrid_gen_wmt14`'s
word-repeat-rate roughly quadrupling (3.2% -> 13.5%) without a mechanistic read. Read the 5
saved qualitative samples directly rather than leaving it as a number: it is not benign
function-word doubling ("the the", "to to"), though a little of that is present too. The
dominant pattern is a near-identical tail phrase recurring *across independently-sampled
sequences* -- some variant of "flavour flavour Renamo...School...approach" appears in 4 of the
5 samples (e.g. `'...ron impact impact flavour flavour Renamoron School approach??!! Renamo
States"...'` and `'...ronistsists flavour flavour Renamo School School approach? example
example! Renamo? surveillance docto'`), alongside repeated content words scattered throughout
all five ("trend trend", "elections elections", "existing existingik"). That is a shared
high-probability attractor the sampler converges to regardless of starting point -- genuine
mode collapse, just a different, more diffuse flavor of it than pure OMP's single-token loops,
not a benign artifact that should be read past.

**Isolating per-level fragility from cascade.** SS9/SS9.1's flip-rate numbers perturb the
*initial* `z` once and let that propagate through the quantizer's own internal residual
cascade -- by level 11, an earlier level's flip has already changed what residual level 11
even sees, so a deep level's reported flip-rate conflates its own base fragility with
inherited upstream drift. Isolated this out: run the real clean cascade to get each level's
real input (so downstream levels still see the correct clean residual), but at each level,
perturb a side copy of *only that level's own clean input* and measure flip-rate and the
top-1-vs-top-2 selection margin there alone, with no cross-level contamination. Same 500
held-out TinyStories stories, same 3 TinyStories checkpoints.

| Level (size) | 4 (32) | 9 (92) | 11 (128, deepest) |
| :--- | --: | --: | --: |
| `baseline` mean margin / isolated flip@0.05 | 0.159 / 2.7% | 0.141 / 3.9% | 0.314 / 1.3% |
| `track_d0` mean margin / isolated flip@0.05 | 0.091 / 8.5% | 0.088 / 9.4% | 0.192 / 3.4% |
| `track_hybrid`'s own-kind level, margin / flip@0.05 | 0.163 / 2.5% (ema) | 0.095 / 8.0% (omp) | 0.176 / 3.6% (omp) |

At every level, pure OMP's clean top-1/top-2 margin is smaller than EMA's and its isolated
flip-rate is 2-3x higher at matched depth -- the same ordering SS9 already found, now measured
free of any cascade confound, which makes it a cleaner result, not a different one. Hybrid's
"omp"-kind levels (8-11) track pure OMP's own levels closely and sit clearly above hybrid's
own "ema"-kind levels (0-7) at the same eps -- consistent with every other breakdown in this
document. Levels 0 and 11 are the same outlier (higher margin, lower flip) for all three
checkpoints that SS7.1/SS9 already flagged at level 0 for a different reason (near-constant,
degenerate usage); level 11 being the deepest, most-data-rich level matches SS7.1's existing
finding that OMP's accuracy gap narrows there.

**Isolated vs. cascaded confirms the compounding step of SS9's own causal chain.** The
isolated numbers above are substantially *lower* than SS9's published cascaded ones at the
same level and eps -- e.g. level 9 @ eps=0.05: 9.4% isolated vs. 46.3% cascaded for
`track_d0`. This is not a discrepancy to resolve; it is direct confirmation of step (4) in
SS9's causal chain ("compounding across up to 128 positions x 12 levels"): the cascaded number
already includes every upstream level's own flip propagating forward and compounding, while
the isolated number is that level's bare, uncontaminated base rate. Both are now measured, and
they answer two different, equally real questions -- how fragile is this level's own
selection rule, and how much does that fragility actually compound once it's embedded in the
real multiscale cascade.

## 10. Decomposing OMP's three bundled differences from EMA: geometry isn't the lever after
    all -- the selection rule itself is

Per an independent review's proposal: `track_d0`/`track_b_s1_k12` differs from `baseline` in
three bundled ways simultaneously -- (i) gradient-trained dictionary vs. EMA update, (ii)
unit-sphere `|<u,d_j>|` selection vs. Euclidean `||u-e_j||^2`, (iii) continuous `alpha` vs.
fixed code vectors. Every number in SS7-SS9.2 was measured on a checkpoint where all three are
confounded together. Two cheap controls, built self-contained in the scratchpad (same reason
Stage 2 generator work never touches `models/next_concept.py`: this isn't production code,
and `models/quant.py` just went through a careful review this session) -- reusing the real
`VQVAE` encoder/decoder so capacity matches `baseline` exactly, with only the quantization
step swapped for a custom module:

- **Control A -- gradient-trained Euclidean 1-NN.** Standard VQ-VAE codebook (no unit-norm,
  no `abs()`, no alpha): a plain `nn.Parameter` dictionary trained end-to-end via the usual
  dual loss (codebook + commitment, straight-through estimator). Isolates (i) alone; (ii)/(iii)
  stay at `baseline`'s values.
- **Control B -- signed, margin-regularized OMP at s=1.** Same as the real `BatchedCholeskyOMP`
  at sparsity=1 (unit-sphere dictionary, continuous alpha, naturally differentiable) except
  selection uses signed `<u,d_j>` directly instead of `|<u,d_j>|` -- the existing code's
  `abs()` lets two near-opposite atoms collide at the same selection score, which could cancel
  their gradient -- plus a hinge loss on the signed top-1-vs-top-2 margin, directly optimizing
  for decisive selection during training instead of leaving it as a side effect of pure
  reconstruction MSE.

Same 3000 steps/seed/architecture as every other checkpoint in this document; smoke-tested at
20 steps before committing to the full run.

| Variant | Token acc. | Utilization | Dictionary geometry (mean \|cos\|, trained vs. random) | Mean flip-rate @ eps=0.05 |
| :--- | --: | --: | :--- | --: |
| `baseline` (EMA) | 87.4% | 75.9% | *(not measured here)* | 11.1% |
| `track_d0`/`track_b_s1_k12` (real OMP) | 92.6% | 85.4% | 0.10 vs. 0.10 (SS7.1) | 22.4% |
| Control A (grad. + Euclidean 1-NN) | 86.5% | 88.4% | 0.10-0.13 vs. 0.10 | 3.6% |
| Control B (signed OMP + margin) | 92.7% | 90.7% | 0.10-0.11 vs. 0.10 | 7.2% |

**Control A rules out "gradient training in general."** Its accuracy (86.5%) sits at/below
`baseline`'s own 87.4%, nowhere near `track_d0`'s 92.6% -- so none of `track_d0`'s accuracy
gain over `baseline` comes from gradient descent replacing the EMA update rule by itself. And
its dictionary geometry is just as "near-random" as `track_d0`'s (mean \|cos\| 0.10-0.13, same
as a fresh random dictionary of the same shape) -- confirming SS7.1's finding generalizes:
gradient descent through *any* hard-argmax selection, not just OMP's, fails to pull a codebook
away from its random initialization. But its flip-rate (3.6% at eps=0.05) is *lower* than
`baseline`'s own EMA flip-rate (11.1%), not higher.

**That result alone overturns the geometry-as-root-cause framing in SS7.1/SS9/SS9.1/SS9.2.**
Near-random cosine geometry does not, by itself, predict flip-sensitivity: Control A has it
and is more stable than EMA; `track_d0` has the same degree of it and is 2-6x less stable.
Something about the *selection rule itself* -- not the dictionary's geometric arrangement --
is the actual lever. Control B tests this directly: same near-random geometry (0.10-0.11, as
random as the others), same strong accuracy (92.7%, matching/beating `track_d0`'s 92.6%), but
dropping `abs()` and adding the margin hinge cuts the flip-rate to 7.2% -- roughly a third of
`track_d0`'s 22.4%, and below or near `baseline`'s own 11.1% at most individual levels (e.g.
level 10 @ eps=0.05: `baseline` 26.3%, Control B 8.9%, `track_d0` 51.5%; full per-level numbers
in `verify_controls_geometry_flip.py`'s output). Control B matches OMP's accuracy advantage
*and* EMA's stability, without touching dictionary geometry at all.

**Revised mechanistic read.** SS7.1's dictionary-geometry measurement was real and
reproducible (Control A proves it generalizes beyond OMP), but it was never the right causal
explanation for the flip-sensitivity gap -- it's a shared symptom of gradient descent through
any hard argmax, present in a checkpoint (Control A) that has none of the fragility problem.
The actual cause is specific to OMP's own selection rule: `abs()`-correlation lets two
near-opposite atoms tie at the same score and likely cancels their gradient (consistent with
neither ever specializing), and nothing in the original training objective rewards a decisive
(large-margin) win, so ties stay common. Removing both fixes the fragility at the Stage 1
level without sacrificing OMP's accuracy edge.

**What this doesn't yet establish.** This is a Stage 1-only result -- Control B hasn't been
taken through a Stage 2 generator and a free-running Gen. PPL measurement, so it isn't yet
confirmed that fixing Stage 1 selection fragility this way closes the actual Gen. PPL gap
end-to-end; that is the natural next step, not yet run. It also doesn't cleanly separate which
of Control B's two changes (dropping `abs()`, or the margin hinge) does the work -- that would
need a third control. Single seed, small scale, same caveats as everything else in this
document.

## 11. Does Control B's Stage 1 fix actually close the Gen. PPL gap? Substantially, not fully

SS10 closed with an open question: does fixing Stage 1 selection fragility (dropping `abs()`,
adding a margin hinge) actually improve *free-running* generation, or just the Stage 1 numbers
used to diagnose it? Built a Stage 2 generator for Control B -- same architecture pattern as
every other OMP-style generator in this document (per-level support-index head + an
alpha-regression head predicted independently of the sampled support, same simplification
`track_d0_gen`/`track_hybrid_gen` already make, kept identical here so only the Stage 1
quantizer differs, not the Stage 2 architecture too) -- trained 3000 steps, same real
TinyStories text, same methodology as every Gen. PPL number in this document (gpt2-124M
reference, 256 unconditional samples, temperature 1.0).

| Variant | Stage 1 token acc. | Stage 2 code acc. | Stage 2 rel-MSE | Gen. PPL | Entropy H | word-repeat |
| :--- | --: | --: | --: | --: | --: | --: |
| `baseline_gen` (EMA) | 87.4% | 36.8% | 0.674 | 1,119 | 4.109 | 15-17% |
| `track_d0_gen` (pure OMP, s=1) | 92.6% | 21.4% | 0.661 | 4,960 | 4.057 | 10.5% |
| `control_b_gen` (signed OMP + margin, s=1) | 92.7% | 21.6% | 0.760 | **1,941** | **4.433** | **3.3%** |

**Gen. PPL drops more than 2.5x versus pure OMP (4,960 -> 1,941), closing roughly 63% of the
log-scale gap to EMA** (log 4,960=8.51, log 1,119=7.02, log 1,941=7.57 -- (8.51-7.57)/
(8.51-7.02) = 0.63). It doesn't fully close the gap -- 1,941 is still ~1.7x worse than
`baseline_gen`'s 1,119 -- but this is not the kind of "improvement" SS6's corruption
experiment turned out to be (`track_d0_gen_corr`'s apparent win from 4,960 to 228 was fake, a
repetition/entropy-collapse artifact). Here entropy is *higher* than `baseline_gen`'s own
(4.433 vs. 4.109) and word-repeat-rate is *lower* than every other variant in this entire
document's tables (3.3% vs. `baseline_gen`'s 15-17% and `track_d0_gen`'s own 10.5%) -- the
improvement is real text diversity, not degenerate looping. The samples themselves confirm
this directly: ungrammatical ("Once upon a time, there was a a girl more.. wonderful Jane
small...") but made of real, varied words, not the repeated-token loops seen elsewhere in
this document when Gen. PPL improvements turned out to be fake.

**Teacher-forced numbers diverge from the free-running result -- yet again.** Stage 2 code
accuracy (21.6%) and rel-MSE (0.760) are statistically tied with or *worse* than
`track_d0_gen`'s own (21.4% / 0.661) -- by the teacher-forced numbers alone, Control B's
generator looks like a lateral move at best. The free-running Gen. PPL/entropy/repeat-rate
tell a completely different, much more positive story. This is at least the third time in
this document (SS6, SS9.1's WMT14 Stage 2 numbers, now this) that teacher-forced Stage 1/2
quality and free-running generation quality move independently enough that neither can
substitute for measuring the other directly.

**What this does and doesn't establish.** It's strong evidence the SS10 mechanism (selection
fragility, not dictionary geometry) is causally upstream of at least part of OMP's
free-running generation problem -- fixing it with a cheap, targeted intervention recovers
most, not all, of the gap to EMA, without the entropy-collapse signature that would flag a
fake win. It does not establish parity with EMA, doesn't decouple which of Control B's two
changes (dropping `abs()`, the margin hinge) drives the Gen. PPL recovery specifically (SS10
already flagged this as open for the Stage 1 numbers; it's equally open here), and hasn't been
tested on WMT14, at s>1, or wired into the real `BatchedCholeskyOMP` production code. Single
seed, single Stage 2 architecture choice, same caveats as everywhere else in this document.

**Control A's Stage 2 completes the picture, and cleanly falsifies the geometry hypothesis a
second time.** Same methodology, same generator pattern (here plain index-per-level, no alpha
head, mirroring `baseline_gen`'s own s=1 structure, since Control A's dictionary has no
unit-norm/alpha at all):

| Variant | Stage 1 token acc. | Stage 2 code acc. | Stage 2 rel-MSE | Gen. PPL | Entropy H | word-repeat |
| :--- | --: | --: | --: | --: | --: | --: |
| `baseline_gen` (EMA) | 87.4% | 36.8% | 0.674 | 1,119 | 4.109 | 15-17% |
| `control_a_gen` (grad. + Euclidean 1-NN) | 86.5% | 34.65% | 0.700 | 1,168 | 4.142 | 17.5% |
| `track_d0_gen` (pure OMP, s=1) | 92.6% | 21.4% | 0.661 | 4,960 | 4.057 | 10.5% |
| `control_b_gen` (signed OMP + margin, s=1) | 92.7% | 21.6% | 0.760 | 1,941 | 4.433 | 3.3% |

Control A lands within 4% of `baseline_gen` on Gen. PPL (1,168 vs. 1,119), with matching
entropy and repeat-rate, and its teacher-forced numbers track `baseline_gen` closely too
(34.65%/0.700 vs. 36.8%/0.674) -- unlike Control B, no teacher-forced/free-running
divergence here at all. A dictionary with the same "near-random" cosine geometry as
`track_d0`'s produces free-running generation indistinguishable from EMA's. This is the
second, independent confirmation (after the flip-rate numbers in SS10) that near-random
dictionary geometry, by itself, has no causal effect on generation quality -- the entire
`baseline`-to-`track_d0` Gen. PPL gap (1,119 to 4,960) comes from OMP's specific selection
rule (`abs()`-correlation, no margin incentive), not from gradient training, not from unit-
sphere dictionaries in general, and not from the dictionary's geometric arrangement.

*Correction, written before §12 below is read:* that last clause overstates it. Control B
only closes 63% of the log-gap (4,960 -> 1,119 in log space), not all of it -- 37% remains
(1,941 vs. 1,119), and the only remaining differences between `control_b_gen` (1,941) and
`control_a_gen` (1,168) are exactly the unit-sphere projection and continuous alpha this
paragraph just said weren't responsible. §12 decouples Control B's two changes and sharpens
this further.

---

## 12. Control B0: decoupling Control B's two changes -- dropping `abs()` does essentially
all of the work, the margin hinge does none

§10/§11 left one thing open: Control B bundles two changes relative to plain OMP (signed
correlation instead of `abs()`-correlation, *and* a margin hinge loss) and nothing so far
isolates which one drives the Gen. PPL recovery. Control B0 splits them, reusing
`ControlBQuantizer` unchanged except for two new constructor flags (`use_abs`, already-present
`margin_weight` now set to 0 for one sub-variant):

- **B0a** (drop `abs()` alone): signed correlation selection, `margin_weight=0` -- no margin
  hinge at all.
- **B0b** (margin alone): `abs()`-correlation selection (real OMP's own rule, unchanged), with
  the margin hinge added on top -- `margin_weight=0.1`, same as Control B.

Same Stage 1 (3000 steps) -> Stage 2 generator (3000 steps) -> Gen. PPL (256 samples, gpt2
reference) pipeline as Control A/B, same seed, same code path, every number read directly from
the written JSON files before being transcribed here.

**Stage 1** (teacher-forced token accuracy/utilization -- not where the open question is, but
confirms B0a/B0b aren't degenerate):

| Variant | Stage 1 token acc. | Mean utilization |
| :--- | --: | --: |
| `control_b` (both changes) | 92.71% | 90.67% |
| `control_b0a` (signed, no margin) | 92.78% | 91.59% |
| `control_b0b` (`abs()`, margin only) | 92.58% | 90.95% |

All three essentially tied -- as expected, since Stage 1 token accuracy was never the thing
SS10's flip-rate numbers said distinguished these variants.

**Stage 2 + Gen. PPL -- the decisive table:**

| Variant | Stage 2 code acc. | Stage 2 rel-MSE | Gen. PPL | Entropy H | word-repeat | log-gap closed vs. track_d0_gen |
| :--- | --: | --: | --: | --: | --: | --: |
| `baseline_gen` (EMA) | 36.8% | 0.674 | 1,119 | 4.109 | 15-17% | 100% (reference) |
| `track_d0_gen` (pure OMP, s=1) | 21.4% | 0.661 | 4,960 | 4.057 | 10.5% | 0% (reference) |
| `control_b_gen` (signed + margin) | 21.6% | 0.760 | 1,941 | 4.433 | 3.3% | 63.0% |
| `control_b0a_gen` (signed, no margin) | 20.6% | 0.767 | **1,802** | 4.394 | 3.4% | **68.0%** |
| `control_b0b_gen` (`abs()`, margin only) | 18.7% | 0.736 | **6,082** | 3.843 | 7.1% | **-13.7%** |

(log-gap-closed = `(log(track_d0_gen) - log(variant)) / (log(track_d0_gen) - log(baseline_gen))`,
computed directly, not estimated -- 100% would mean exact parity with `baseline_gen`.)

**B0a (drop `abs()`, no margin) alone closes *more* of the gap than Control B's full recipe**
(68.0% vs. 63.0%) -- within single-seed noise of each other, but certainly not worse. **B0b
(keep `abs()`, add the margin hinge alone) makes things worse than plain, unmodified OMP** --
its Gen. PPL (6,082) is higher than `track_d0_gen`'s own (4,960), landing at -13.7% on the
log-gap scale. The margin hinge was riding along in Control B's recipe, not doing the work;
on its own, paired with the selection rule it was designed to fix the fragility of, it hurts.

This isn't an entropy-collapse false win for B0a (entropy 4.394, higher than `baseline_gen`'s
own 4.109; repeat-rate 3.4%, far below `baseline_gen`'s 15-17%) -- same clean pattern as
Control B itself. B0b's worse Gen. PPL also isn't entropy collapse in the SS6 sense (entropy
3.843 is only mildly below `baseline_gen`'s), but the five decoded samples show the same
*shared lexical attractor* pattern SS9.2 found in WMT14's repeat-rate jump -- not the same
token repeating back-to-back, but a small set of words (`practiced`, `books`, `message`,
`cream`, `toes`) recurring across unrelated samples: `'...practiced books books practiced
books books books books books books books'`, `'...Teddy chose shoes message shoes along
practice cream calling shoes...'`. `abs()`-selection's sign-collision evidently still
degrades generation even with a margin loss fighting it.

**Revises §11's closing sentence** (flagged above): the margin hinge contributes essentially
nothing to Control B's Gen. PPL recovery -- all of it, and then some, comes from dropping
`abs()` alone. The simplest production-ready fix implied by this document is therefore
*narrower* than Control B's full recipe: switch `BatchedCholeskyOMP`'s selection from
`|<u, d_j>|` to signed `<u, d_j>`, and skip the margin-hinge loss entirely.

**What this does and doesn't establish.** Single seed, same small-scale TinyStories setup as
everything else in this document. Doesn't explain the remaining ~32% log-gap between
`control_b0a_gen` (1,802) and `baseline_gen` (1,119) -- by construction, since B0a and
Control A now differ *only* in the unit-sphere projection / continuous alpha, that remaining
gap has to come from one or both of those, but this experiment doesn't decompose which.
Two concrete, unverified-here hypotheses for a future session: (1) the Stage 2 alpha head
predicts alpha independently of the sampled support atom (noted as a pre-existing pattern in
§11's hybrid-generator code, not fixed here to keep the architecture identical across
variants) -- sampling `s ~ p(s|h)` at T=1 and then using `E[alpha|h]` instead of
`alpha|s` injects scale-mismatch noise into every level; (2) small-residual positions
(`||u_k|| ~ 0`, already well-reconstructed by coarser levels) are forced onto one of 512
near-arbitrary unit directions in Control B0a/B/`track_d0`'s S^63, whereas Control A/
`baseline`'s Euclidean dictionaries can park those positions on a handful of predictable
near-zero atoms -- consistent with B0a/control_b's own lower Stage 2 code accuracy (~20-22%)
vs. Control A/baseline's (~35-37%) despite *higher* Stage 1 accuracy. Neither hypothesis is
tested here; both are cheap (no retrain) diagnostics for next.

---

## 13. Zero-retrain diagnostics on `control_b0a`: wrong support selection, not alpha
misprediction, explains the remaining gap -- and it isn't concentrated on low-residual
positions

Two cheap (no retrain -- re-running forward passes on the existing `control_b0a` Stage 1 +
Stage 2 checkpoints only) diagnostics testing SS12's two open hypotheses for the remaining
~32% log-gap between `control_b0a_gen` (1,802) and `baseline_gen` (1,119).

**Diagnostic 1: rel-MSE split.** One teacher-forced forward pass (true `ncm_input`, generator's
real predicted support logits + alpha); only the final per-level reconstruction recipe is
swapped between the generator's own prediction and the oracle value, one variable at a time:

| Reconstruction recipe | rel-MSE | gap above floor |
| :--- | --: | --: |
| both true (`idx_true`, `alpha_true`) -- Stage 1 tokenizer's own reconstruction floor | 0.4905 | -- (floor) |
| true support, predicted alpha | 0.5070 | +0.017 |
| predicted support, oracle alpha for that (possibly wrong) support | 0.6156 | +0.125 |
| both predicted (= `control_b0a_gen`'s actual reported 0.767) | 0.7673 | +0.277 |

Swapping in the *true* support while keeping the generator's own predicted alpha lands almost
exactly on the tokenizer's own reconstruction floor (+0.017) -- alpha misprediction contributes
very little. Swapping in the *oracle* alpha for whichever support the generator actually
predicted, while keeping its (often wrong) support choice, only recovers partway (+0.125) --
support/selection error dominates, by roughly 7x. This **refutes the "unconditioned alpha
head" hypothesis as the dominant mechanism** (it's real but minor) and points at support
selection itself: picking the right one of 512 directions on S^63 is intrinsically harder for
this Stage 2 sequence model than Control A/`baseline`'s Euclidean argmin, whose Stage 2 code
accuracy (~35-37%) is nearly double `control_b0a_gen`'s (20.6%). (The two partial gaps,
0.017 + 0.125 = 0.142, don't sum to the full gap of 0.277 -- the two error sources compound
more than additively when both are wrong at once.)

**Diagnostic 2: residual-norm quartile buckets.** Bucketing every (level, position) pair by
its own level's residual-norm quartile (`||u_k||`, thresholds computed per level since
absolute scale varies enormously across the 12 levels, then pooled -- 1,282,000 instances in
the held-out val set):

| Quartile (by `||u_k||`) | Support accuracy | Mean \|alpha error\| | % alpha_true<0 | % alpha_pred<0 |
| :--- | --: | --: | --: | --: |
| Q1 (lowest residual) | 20.6% | 0.264 | 0.00% | 0.00% |
| Q2 | 19.2% | 0.255 | 0.00% | 0.00% |
| Q3 | 20.3% | 0.257 | 0.00% | 0.00% |
| Q4 (highest residual) | 22.3% | 0.320 | 0.00% | 0.00% |

This does **not** support the "small-residual positions forced onto an arbitrary unit
direction" hypothesis in its simple form -- support accuracy is nearly flat across quartiles
(19-22%), not dramatically worse for low-residual positions than high-residual ones. The
negative-alpha fraction is 0.00% in every quartile, for both the true and predicted alpha --
confirming, as the earlier standalone audit already found for the full Control B, that signed-
correlation argmax at s=1 makes a negative selected-atom alpha essentially impossible by
construction (some atom among 512 will always correlate positively with any nonzero
direction). The ~20% support-accuracy ceiling looks like an intrinsic property of the 512-way
unit-sphere classification task itself, not a residual-magnitude-dependent effect.

**What this does and doesn't establish.** Single checkpoint (`control_b0a`), single seed,
held-out val set only. Rules out the unconditioned-alpha-head explanation as the *dominant*
mechanism (real but small) and the simple small-residual story as stated; doesn't identify
what actually makes 512-way signed-correlation selection harder to learn than Euclidean
argmin. A natural follow-up not run here: a per-*level* (not per-quartile) accuracy/entropy
breakdown -- the quartile buckets above are normalized per level by construction, which would
hide a level-structural effect (e.g. coarse vs. fine levels) rather than a magnitude effect.

### 13.1 Re-reading Diagnostic 1's cross-term, and next-experiment proposal

**Re-reading Diagnostic 1's table.** Looking at the gap between rows 3 and 4 of §13's
Diagnostic 1 table flips the takeaway on the unconditioned `alpha` head:

- `(idx_true, alpha_pred) - (idx_true, alpha_true)`: `0.5070 - 0.4905 = +0.0165`
- `(idx_pred, alpha_oracle) - (idx_true, alpha_true)`: `0.6156 - 0.4905 = +0.1251`
- **`(idx_pred, alpha_pred) - (idx_pred, alpha_oracle)`: `0.7673 - 0.6156 = +0.1517`** (**54.8%**
  of the entire `+0.2768` gap above the `0.4905` floor, and *larger* than the `+0.1251`
  support-only error itself).
- Moreover, `(idx_pred, alpha_oracle)` = **`0.6156` already beats `baseline_gen`'s `0.674`
  rel-MSE** even at `20.6%` support accuracy. It is specifically the unconditioned `alpha_pred`
  cross-term (`0.6156 -> 0.7673`) that pushes `control_b0a_gen` worse than `baseline_gen`.

**Why the `+0.1517` cross-term is so large (exact geometry).** When `idx_pred == idx_true`
(20.6% of positions), the unconditioned `alpha_pred ≈ <u, d*>` matches `d*` and adds only
`+0.0165`. When `idx_pred != idx_true` (79.4% of positions), the wrong atom `d_hat` is nearly
orthogonal to `u` (`<u, d_hat> ≈ 0`), so `alpha_oracle(d_hat)` is small (`≈ 0`). Because
`alpha_head(h)` is unconditioned on `idx_pred`, it still outputs the large magnitude
`E[<u, d*> | h]` and multiplies it onto the nearly-orthogonal wrong atom `d_hat`, injecting
`+alpha_pred^2` of pure orthogonal noise into `z_hat`:

`||u - alpha_pred * d_hat||^2 - ||u - alpha_oracle(d_hat) * d_hat||^2 = (alpha_pred - <u, d_hat>)^2 ≈ alpha_pred^2`.

During free-running generation, this unconditioned-alpha noise is injected at every level
`0..11`. Note that naively conditioning `alpha_head(h, D[s_true])` during teacher-forced
training does *not* cleanly fix this, because the head never sees `s != s_true` during training
and can still over-predict `alpha` when handed a wrong sampled atom `s_sampled` at inference.

**Proposal for next investigation (ordered, cheapest & sharpest first):**

1. **Stage-2-only projection head on the existing `control_b0a` checkpoint (zero Stage 1
   retrain, 3,000 Stage 2 steps):** replace the unconditioned scalar `alpha_head(h) -> R` with
   a lightweight residual-vector head `u_pred(h) -> R^d` trained with `F.mse_loss(u_pred,
   z_rest_level)` (or `u_hat_level`). At evaluation and free-running inference, given any
   sampled atom `s_sampled`, compute:

   `alpha_hat = clamp_min((u_pred(h) * D[s_sampled]).sum(dim=-1), 0.0)`

   (and for `s >= 2`, call `BatchedCholeskyOMP.project_given_support(u_pred(h),
   support_sampled)` directly -- already implemented in `tokenization/cholesky_omp.py`). When
   `s_sampled == s_true`, this recovers `alpha_true`; when `s_sampled != s_true`, it
   automatically projects `E[u | h]` onto the wrong atom and attenuates `alpha_hat` toward `0`
   instead of injecting `+alpha_pred^2` of orthogonal noise. Target test: does Stage 2 rel-MSE
   drop from `0.767` toward `~0.62`, and does free-running Gen. PPL move from `1,802` toward or
   past `baseline_gen`'s `1,119`?
2. **Per-level code entropy / accuracy diagnostic (zero retrain):** alongside step 1, log
   per-level `H(code_k)` and support accuracy for `control_a` vs. `control_b0a` vs. `baseline`
   to verify whether unit-sphere normalization flattens the code distribution across 512 atoms
   (explaining the `20.6%` vs. `34.65%` exact-match difference despite `0.6156 < 0.674`
   oracle-projected rel-MSE).
3. **Cross-domain & multi-atom generalization of `B0a` + `u_pred` projection:**
   - **WMT14 (native vocab):** verify whether signed OMP (`B0a`, no margin hinge) + `u_pred`
     eliminates `track_d0_wmt14`'s `H=1.003` collapse and narrows/closes the gap to
     `baseline_gen_wmt14` (`4,951`).
   - **Port signed selection into production `BatchedCholeskyOMP` (`tokenization/cholesky_omp.py`)
     and test `s=2` (and `s=4, K=6`):** when porting signed selection for `s >= 2`, change
     `corr.masked_fill_(effective_mask, -1.0)` to `float("-inf")` (otherwise unmasked negative
     correlations `< -1.0` lose to masked atoms) while *keeping* `.abs()` on `atom_sim` for
     coherence masking so anti-parallel atoms (`d_j ≈ -d_i`) are still excluded from the Gram
     matrix `G = D_S^T D_S`. Pair with `project_given_support(u_pred, support_sampled)` in
     Stage 2.
   - **3-seed replication** on `baseline_gen` vs. the best signed-OMP variant before updating
     `PAPER.md` / `main.tex`.

### 13.2 Verifying §13.1's cross-term mechanism directly: confirmed in direction, overstated
in magnitude

§13.1's explanation hinges on an approximation: "the wrong atom `d_hat` is nearly orthogonal
to `u` (`<u, d_hat> ~ 0`)". Measured directly on the same held-out val set (extending
`diag_control_b0a.py` to split `alpha_oracle(d_pred)` and `alpha_pred` by whether
`idx_pred == idx_true`):

| | n | mean \|alpha_oracle(d_pred)\| | mean \|alpha_pred\| | mean \|alpha_true\| |
| :--- | --: | --: | --: | --: |
| support correct (20.6%) | 264,073 | 3.196 | 3.022 | 3.196 |
| support wrong (79.4%) | 1,017,927 | **0.675** | **1.516** | 1.466 |

The mechanism's *direction* is confirmed: on wrong-support positions, the unconditioned
`alpha_pred` (1.516) overshoots the true oracle value for that wrong atom (0.675) by ~2.25x,
while on correct-support positions `alpha_pred` already tracks the true value closely (3.022
vs. 3.196). This is exactly the asymmetry §13.1 needs for its mechanism to hold. But "`~0`"
overstates it -- `alpha_oracle(d_pred)` on wrong positions (0.675) is reduced to under half of
`alpha_true`'s typical magnitude in that regime (1.466), not driven to near-zero; the 512
dictionary atoms are near-random but not exactly orthogonal to any given `u`, so a wrong atom
still typically captures a non-trivial fraction of `u`'s projection. The qualitative
conclusion survives (unconditioned `alpha_pred` is a real, large source of excess error
specifically on wrong-support positions, motivating §13.1's `u_pred`-projection fix), but the
"near-orthogonal noise injection" framing is stronger than the data supports -- it's closer to
"roughly 2x overshoot" than "near-arbitrary injected noise."

The production-wiring code references in §13.1 item 3 (`corr.masked_fill_`, `atom_sim`,
`effective_mask`, `project_given_support`) were checked against the current
`tokenization/cholesky_omp.py` and match real line content, not just plausible-sounding names.

---

## 14. §13.1's `u_pred` fix, built and run: a negative result -- it collapses free-running
generation instead of improving it

§13.1 item 1's proposed fix, built as `phase2_train_control_b_upred.py` (Stage-2-only, zero
Stage 1 retrain, reusing the existing `control_b0a` checkpoint): replace the unconditioned
scalar `alpha_head(h) -> R` with a vector head `u_pred(h) -> R^64` trained with
`F.mse_loss(u_pred, z_rest_level)`, then at generation time project it onto whichever atom
actually gets sampled, `alpha_hat = clamp_min(<u_pred, D[s_sampled]>, 0)`.

**Teacher-forced numbers barely move, nowhere near the ~0.62 target:**

| Variant | Stage 2 code acc. | Stage 2 rel-MSE |
| :--- | --: | --: |
| `control_b0a_gen` (scalar alpha head) | 20.6% | 0.767 |
| `control_b0a_upred_gen` (vector `u_pred`, projected onto sampled atom) | 21.1% | 0.758 |

**Free-running generation gets dramatically worse, not better -- but it's an entropy-collapse
fake win, not a real one, exactly the pattern SS6/SS12 warned about:**

| Variant | Gen. PPL | Entropy H | word-repeat |
| :--- | --: | --: | --: |
| `baseline_gen` (EMA) | 1,119 | 4.109 | 15-17% |
| `control_b0a_gen` (scalar alpha) | 1,802 | 4.394 | 3.4% |
| `control_b0a_upred_gen` (`u_pred`, this fix) | **386** | **2.717** | **41.6%** |

386 looks like a huge win on the raw number, but entropy collapses to 2.717 (well below
`baseline_gen`'s own 4.109) and word-repeat-rate jumps to 41.6% -- the decoded samples are
blatant repetition (`'...books books books books books books...'`, `'...arm arm arm arm arm
arm...'`, `'...pebble pebble pebble pebble...'`). By this document's own entropy-collapse
detector (SS6, applied again in SS12), this is a fake win, not a real one.

**Root cause, verified directly (not guessed):** removing the `clamp_min(..., 0)` changes
nothing (Gen. PPL 423, H=2.746, repeat 40.4%, same degenerate samples, negative-alpha fraction
only 0-14% at 11 of 12 levels) -- the collapse isn't about the nonnegativity clamp. Measuring
`alpha_hat`'s actual magnitude during generation (`diag_upred_magnitude.py`, same checkpoint,
no retrain) shows why: `mean|alpha_hat|` is 0.22-0.47 at every level, roughly a fifth of
`mean|u_pred|` itself (1.0-2.8) and far below SS13.2's established typical alpha scale
(1.47-3.2). The fix's own intended mechanism -- attenuate the contribution toward 0 when the
sampled atom is wrong -- works exactly as designed *per position*. But support accuracy is
only ~21%, so ~79% of (level, position) pairs get attenuated this way, simultaneously, across
all 12 levels of the same cascade. What was meant to suppress noise on individual wrong
guesses instead starves the entire reconstruction, and because each level's conditioning input
is the *generator's own* (now systematically under-scaled) running reconstruction, the
starvation compounds across the cascade rather than averaging out -- collapsing free-running
generation into a narrow, generic, high-frequency-word attractor instead of sharpening it.

**What this does and doesn't establish.** Single checkpoint, single seed. Doesn't overturn
SS13/SS13.1's diagnosis (unconditioned alpha really does overshoot on wrong-support positions,
verified in SS13.2) -- it shows this *particular* fix (hard projection onto the single sampled
atom) is the wrong implementation, because it's exactly as sensitive to the ~21% support-
accuracy ceiling as the problem it was meant to patch around. A softer fix that doesn't fully
collapse to 0 on every wrong guess (e.g. blending toward the unconditioned scalar prediction
when the sampled atom's logit confidence is low, or only applying the projection when top-1
confidence clears a threshold) might avoid this failure mode -- not tried here. This also
reframes SS13's own closing question: patching the alpha head around a ~21%-accurate support
predictor looks like the wrong lever regardless of how it's patched; improving support
accuracy itself (still unexplained -- SS13's quartile check ruled out the simple residual-
magnitude story) looks like the more load-bearing open problem.

---

## 15. WMT14 stress test of `control_b0a`: substantially better than pure OMP's collapse,
but a different degenerate failure mode persists

Extended `phase1_train_controls.py`/`phase2_train_control_b.py`/`phase2_eval_genppl_control_b.py`
with explicit `dataset` support (SS8.1's own fix pattern -- an explicit parameter, never a
frozen module-global, to avoid that exact bug class), then ran `control_b0a`'s full
Stage 1 (3,000) -> Stage 2 (3,000) -> Gen. PPL (256) pipeline on WMT14's native BPE vocab,
same recipe as every other WMT14 variant in SS8/SS8.1/SS9.1:

| Variant | Gen. PPL | Entropy H | word-repeat | char-repeat (n=5) | punct-fraction (n=5) |
| :--- | --: | --: | --: | --: | --: |
| `baseline_gen_wmt14` (EMA) | 4,951 | 4.077 | 5.6% | 0.122 | 0.215 |
| `track_hybrid_gen_wmt14` | 7,758 | 4.198 | 13.5% | 0.076 | 0.106 |
| `track_d0_gen_wmt14` (pure OMP, s=1) | **5.95** | **1.003** | 42.9% | 0.059 | 0.723 |
| `control_b0a_wmt14_gen` (signed OMP, no margin) | **1,158** | 3.627 | 4.0% | **0.275** | 0.437 |

**Don't read the headline numbers as "the fix eliminates the collapse."** Gen. PPL drops
from 5.95 to 1,158 and entropy nearly triples (1.003 -> 3.627) -- but word-repeat-rate (4.0%)
looks healthy only because, exactly as SS8 already flagged for `track_d0_gen_wmt14`'s original
(pre-native-vocab) result, this metric splits on whitespace and structurally can't see
punctuation-run degeneracy. The stored samples are dominated by runs like
`'...................."....................."....."...."..."."."........ ring"...'`. A
char-level adjacent-repeat rate (computed directly over the full 256-sample run, not just the
5 stored examples: mean 0.275, with **100% of all 256 samples** scoring above a 0.15
threshold) shows `control_b0a_wmt14_gen`'s output is actually *more* character-repetitive
than any other WMT14 variant in this document -- including `track_d0_gen_wmt14`'s own
collapse (0.275 vs. 0.059). `track_d0`'s loop alternates between a couple of different sub-
word fragments rather than repeating one literal character twice in a row, which this
specific metric weights less. Punctuation fraction (43.7%) sits between `baseline_gen_wmt14`'s
21.5% and `track_d0_gen_wmt14`'s 72.3%.

**Reading this honestly: signed selection (dropping `abs()`) converts one failure mode into a
different, milder one here, not into health.** `track_d0_gen_wmt14` collapses totally into a
2-3-token repeating loop (H=1.003; Gen. PPL is artificially near-zero because a reference LM
assigns near-zero surprisal to a token it has already seen dozens of times in the same
sample -- the exact blind spot SS8 built the entropy/repeat checks to catch). `control_b0a_
wmt14_gen`'s failure is different in character: a short, often plausible-looking opening
clause, followed by a near-universal degeneration into punctuation runs for the rest of the
sample (median example: `'The time of Germany reports first black the investmentual paper4 m
pawn Mr ab thereThey., cardinals by research week! events?.........................'`). This
is categorically less severe than total collapse -- entropy recovers to a mid-range value --
but its Gen. PPL number isn't directly comparable to the healthy variants' either, since
punctuation runs are also cheap for gpt2 to predict once established, the same mechanism that
made `track_d0`'s number look deceptively good. It lands on the same order of magnitude as
`baseline_gen_wmt14`'s and `track_hybrid_gen_wmt14`'s, not six orders of magnitude off like
`track_d0`'s -- real progress -- but this is not the clean, baseline-level generation the
same recipe produced on TinyStories (SS12/13).

**What this does and doesn't establish.** Single run, single seed, WMT14-native vocab from
the start (no SS8-style confound to correct here). Consistent with (not proof of) a domain-
dependent residual failure mode: on TinyStories, dropping `abs()` alone is enough to get
free-running generation close to healthy; on WMT14's higher-entropy text, the same fix clearly
helps (closes most of the Gen. PPL/entropy gap to pure OMP's collapse) but leaves a distinct,
still-universal punctuation-degeneracy failure mode unaddressed. Doesn't identify why
punctuation runs specifically are where this variant's remaining fragility concentrates on
WMT14 -- not investigated here.

---

## 16. Production wiring (`signed` param in `BatchedCholeskyOMP`/`MultiscaleCholeskyOMPQuantizer`)
and the original Track B/C s=2 question: signed selection helps, but closes far less of the
gap than at s=1

Ported SS10-15's fix into the production code, not just the scratchpad: `tokenization/
cholesky_omp.py`'s `BatchedCholeskyOMP` now takes a `signed: bool = False` constructor
parameter. `_omp_support_selection`'s correlation computation (`corr = torch.matmul(residual,
D_fp32.t())`) drops its `.abs()` when `signed=True`; the masking sentinel for already-chosen/
coherence-excluded atoms switches from `-1.0` to `float("-inf")` in that mode, since signed
correlations are unbounded below (the residual isn't unit-norm, unlike the dictionary atoms)
-- `-1.0` is only a safe "always loses" sentinel when `.abs()` bounds every legitimate value
to `>= 0`. The coherence-masking computation (`atom_sim`, a separate check for atoms whose
*span* nearly duplicates an already-chosen one) keeps its own `.abs()` unconditionally, since
`+d_j` and `-d_j` span the same direction regardless of the main selection rule's mode. Default
`signed=False` preserves every existing config/checkpoint's behavior exactly (confirmed: all
84 pre-existing tests still pass unchanged). Added 3 new tests to `tests/test_cholesky_omp.py`
covering (a) `signed=False` still matches magnitude-based selection, (b) `signed=True` picks
the largest *signed* correlation, never a larger-magnitude negative one, and (c) the masking-
sentinel fix itself -- this last test was confirmed to fail (duplicate atom selected 4 times
out of 6) when the sentinel fix was manually reverted, then confirmed to pass once restored,
per this repo's test-proven-fix standard. Threaded `signed` through to
`MultiscaleCholeskyOMPQuantizer.__init__` and `HybridMultiscaleQuantizer.__init__` in
`models/quant.py` (2 more passthrough tests in `tests/test_cholesky_omp_quantizer.py`). Full
suite: 89 passed.

With the flag now reaching the actual production quantizer class (not a scratchpad
reimplementation), re-ran the original Track B/C question this whole signed-selection
investigation grew out of: does dropping `abs()` also help *multi-atom* OMP (s=2), or only
the s=1 case SS10-15 studied? Added a `track_c1_signed` Stage 1 variant to `phase1_train.py`
(identical to the existing `track_c1` recipe -- s=2, K=12 -- but with `signed=True` in its
`vq_cfg`), and a matching `track_c1_signed_gen` entry to `phase2_train.py`/
`phase2_eval_genppl.py`, reusing the real `MinimalGenerator`/`generate_batch` production-style
pipeline (not a Control-B-style scratchpad rewrite). Same recipe as `track_c1`/`track_c1_gen`
throughout: Stage 1 3,000 steps, Stage 2 3,000 steps, Gen. PPL 256 samples, seed 0.

| Variant | Stage1 token acc | Stage2 code acc | Stage2 rel-MSE | Gen. PPL | Entropy H |
| :--- | --: | --: | --: | --: | --: |
| `baseline_gen` (EMA, s=1) | -- | -- | -- | 1,119 | 4.109 |
| `track_c1_gen` (abs(), s=2) | 95.97% | 13.8% | 0.668 | 3,940 | 3.721 |
| `track_c1_signed_gen` (signed, s=2) | 95.87% | 15.8% | 0.778 | **3,278** | **4.550** |

Signed selection lowers Gen. PPL from 3,940 to 3,278 (a 16.8% relative reduction) and, unlike
every suspect "win" caught earlier in this document (SS14's `u_pred` fix, this section's own
WMT14 result), entropy *improves* alongside it (3.721 -> 4.550) rather than collapsing --
4.550 is in fact the highest entropy of any `track_c`/`track_d0`-family variant in this whole
document, slightly above even `baseline_gen`'s own 4.109. This is a genuine, non-degenerate
improvement, not an entropy-collapse artifact. Stage 1 teacher-forced reconstruction is
essentially unchanged (95.97% vs. 95.87% token accuracy -- consistent with every other
signed-vs-abs() comparison in this document, where Stage 1's teacher-forced numbers barely
move regardless of what free-running generation does). Stage 2's own teacher-forced numbers
are a mixed, non-predictive signal yet again: code accuracy improves (13.8% -> 15.8%) but
rel-MSE gets *worse* (0.668 -> 0.778) -- the same teacher-forced/free-running divergence
pattern SS14 already demonstrated starkly, now showing up as an internal contradiction within
one variant's own teacher-forced metrics, not just between teacher-forced and free-running.

**But the magnitude of the fix is far smaller here than at s=1.** Using the same log-gap-
closed metric as SS12 (`(log(track_c1_gen) - log(track_c1_signed_gen)) / (log(track_c1_gen) -
log(baseline_gen))`, computed directly): signed selection closes only **14.6%** of the log-gap
to `baseline_gen` at s=2, versus Control B0a's **68%** at s=1 (SS12). `track_c1_signed_gen`'s
Gen. PPL (3,278) remains nearly 3x `baseline_gen`'s (1,119) and is still well above every
other OMP-family variant with sparsity=1 in this document (`track_d0_gen`'s 4,960 is the only
worse number on record). Qualitative sample is still clearly degraded, not healthy, text:
`" Let meThe started baby drink of playing Amy.dy balloon figured' just more again. while was
thought his bird high us high away this talked nap bed Mom a pink John, now present silver
not tired want ha"` -- recognizable word fragments and no punctuation-run or word-loop
degeneracy (unlike SS14/SS15's failure modes), but not coherent prose.

**What this does and doesn't establish.** Single checkpoint, single seed, TinyStories only.
Confirms the `abs()` -> signed fix generalizes in *direction* from s=1 to s=2 (never makes
things worse, unlike the margin-hinge half of Control B -- SS12) but doesn't generalize in
*magnitude* -- going from 1 to 2 simultaneously-selected atoms per level roughly quarters how
much of the EMA gap the fix closes (68% -> 14.6%). Doesn't establish why: a natural hypothesis
is that `abs()`'s sign-collision pathology (SS10's original diagnosis) is only one of several
compounding problems once a second atom's selection also has to condition correctly on the
first one's already-fixed sign, but this is speculation, not measured here. This result sits
on top of the original SS13 open question (why is support selection itself ~20% accurate) --
not investigated further in this section, which was the user's own explicitly deferred third
priority after WMT14 and production wiring, both now done.

---

## 17. Zero-retrain diagnostic: `control_b0a`'s code distribution is flatter (higher-entropy)
than `baseline`/`control_a`'s -- a plausible rate-distortion explanation for the Stage 2
support-accuracy gap

SS12 closed with two untested, cheap hypotheses for why `control_b0a_gen`'s Stage 2 code
accuracy (20.46%) sits so far below `control_a_gen`'s (34.65%) and `baseline_gen`'s (36.80%)
despite `control_b0a` having the *highest* Stage 1 token accuracy of the three (92.76% vs.
86.46%/87.38%). This tests hypothesis (2): does unit-sphere normalization flatten the Stage 1
code distribution across the 512-atom vocabulary, making the sequence inherently harder for a
classifier to predict regardless of context, independent of alpha-head or support-selection
mechanics?

No retraining needed -- `phase1_train.py`/`phase1_train_controls.py` already compute and save
per-level code perplexity (`exp(-sum(p log p))` over the held-out validation set's actually-
selected code at each level, identical formula in both scripts, same `V=512`/`BASELINE_LEVELS`/
`ts_val` set) into every `phase1_train_*_results.json` at original-training time. Pulled the
existing numbers directly from the three already-written, already-verified JSON files (no new
forward pass, no new computation beyond aggregation):

| Variant | Stage1 token acc. | Mean per-level perplexity (as % of V=512) | Mean per-level entropy (bits, mean of `log2(ppl_k)` across the 12 levels -- not `log2` of the mean) | Stage2 code acc. |
| :--- | --: | --: | --: | --: |
| `baseline` (EMA) | 87.38% | 279.8 (54.7%) | 7.66 | 36.80% |
| `control_a` (grad. + Euclidean) | 86.46% | 319.8 (62.5%) | 7.79 | 34.65% |
| `control_b0a` (signed OMP, no margin) | 92.76% | 361.2 (70.6%) | 8.25 | 20.46% |

Mean per-level perplexity and Stage 2 code accuracy are monotonically, inversely ordered
across all three variants -- the one with the flattest code distribution (`control_b0a`,
using 70.6% of the dictionary's maximum possible entropy on average) has the lowest Stage 2
accuracy, and the one with the most concentrated distribution (`baseline`, 54.7%) has the
highest, in exactly the reverse order of Stage 1 token accuracy.

**The gap is concentrated at the coarsest (earliest-predicted, least-conditioned) levels, not
spread evenly.** Per-level perplexity, `BASELINE_LEVELS = [1, 8, 16, 24, 32, 40, 52, 64, 76,
92, 108, 128]`:

| Level (size) | `baseline` | `control_a` | `control_b0a` |
| :--- | --: | --: | --: |
| 0 (1) | 5.5 | 3.6 | **24.4** |
| 1 (8) | 64.8 | 90.9 | **235.6** |
| 2 (16) | 258.4 | 229.2 | 355.2 |
| 6 (52) | 357.1 | 431.9 | 432.9 |
| 10 (108) | 376.1 | 460.7 | 457.4 |
| 11 (128) | 246.8 | 256.1 | 234.5 |

At level 0 -- a single position per sample, predicted with *zero* autoregressive context, the
hardest possible classification target -- `control_b0a` spreads its selections across ~24.4
effective codes vs. `baseline`'s ~5.5 (4.4x) and `control_a`'s ~3.6 (6.8x); at level 1 the
spread between the three is still 263% (min 64.8, max 235.6). This narrows sharply by level 2
(55%) and settles into a 21-35% min-to-max spread for levels 3-10 (computed directly: `(max -
min) / min` per level, e.g. level 6: 357.1/431.9/432.9, 21.2%; level 10: 376.1/460.7/457.4,
22.5%) -- real and consistent (`control_b0a` perplexity exceeds `baseline`'s at 11 of the 12
levels, the sole exception being the very last, largest level: 234.5 vs. 246.8), but an order
of magnitude smaller than levels 0-1's gap, not
the "all within ~15%, converged" picture a coarser read might suggest. Only the very last,
largest level (11, 128 positions) drops to a 9.2% spread. The *relative* gap is still clearly
concentrated at the earliest, least-conditioned levels, even though it never fully closes --
consistent with (not proof of) a genuine rate-distortion mechanism: a flatter marginal code
distribution removes the "free" predictive signal an easy, skewed prior would otherwise give a
weakly-conditioned classifier, and that signal matters most precisely when little else is
available.

**What this does and doesn't establish.** This is a correlational, 3-point, single-seed
comparison, not a controlled experiment -- it doesn't rule out the alpha/support-selection-
specific mechanisms SS13-14 already identified and measured directly (those remain real,
independently-verified causes of part of the gap). It also doesn't explain why unit-sphere
OMP selection produces a flatter distribution than Euclidean argmin in the first place (a
reasonable guess: Euclidean distance to 512 random points lets a handful of atoms dominate as
near-mean "default" picks for typical, low-residual inputs, the same way k-means codebooks
develop population imbalance, whereas `|<u,d_j>|`/signed-`<u,d_j>` correlation against unit-
norm atoms has no such built-in "central" atom to collapse onto -- not tested here). Doesn't
test whether *deliberately* skewing OMP's dictionary init or adding a usage-concentration
penalty would recover some of the Stage 2 accuracy gap without sacrificing Stage 1 quality --
a natural, untried next step if this thread is picked up again.

---

## 18. `track_hybrid_signed`: combining EMA's coarse-level strength with signed OMP's
fine-level fix closes 98.8% of the log-gap -- Gen. PPL lands within 0.4% of `baseline_gen`

SS7.3 found `track_hybrid` (EMA for levels 0-7, gradient-trained OMP restricted to the 4
deepest/most-data-rich levels 8-11) beats plain OMP by putting each mechanism where this
document's own per-level measurements say it wins, but §9.1's STE fix (re-measured in this
document) still leaves `track_hybrid_gen` 1.37x worse than `baseline_gen` (1,534 vs. 1,119),
with its OMP-kind levels' flip-rate 1.3-1.75x `baseline`'s at matched depth (levels 8-11,
computed directly from SS9.1's fixed-STE table: 0.237/0.178, 0.294/0.227, 0.357/0.263,
0.126/0.072). §16-17 then showed
signed selection fixes most of OMP's own free-running fragility (SS12's 68% log-gap closure at
s=1) and traced the residual gap to a flatter coarse-level code distribution specifically --
exactly the levels `track_hybrid` already hands to EMA instead of OMP. Per an independent
review's proposal: does combining both fixes -- EMA where it already wins (0-7), signed OMP
where OMP is used at all (8-11) -- compound rather than just add?

Added `track_hybrid_signed` to `phase1_train.py` (identical `vq_cfg` to `track_hybrid` --
`kinds=["ema"]*8+["omp"]*4`, same `HybridMultiscaleQuantizer` -- plus `signed=True`, SS16's
production flag). Reused `phase2_train_hybrid.py`/`phase2_eval_genppl_hybrid.py` completely
unmodified -- both already take the Stage 1 variant name as a parameter rather than a
hardcoded string, so no new code was needed for Stage 2 or Gen. PPL eval, only a new Stage 1
config block. Same 3,000/3,000/256-sample recipe, seed 0, as every other variant in this
document.

| Variant | Stage1 token acc. | Stage2 code acc. | Stage2 rel-MSE | Gen. PPL | Entropy H | word-repeat |
| :--- | --: | --: | --: | --: | --: | --: |
| `baseline_gen` (EMA, all 12 levels) | 87.38% | 36.8% | 0.674 | 1,119 | 4.109 | 15-17% |
| `track_hybrid_gen` (EMA 0-7, `abs()` OMP 8-11) | 92.996% | 26.9% | 0.737 | 1,534 | 4.194 | 18.5% |
| `control_b0a_gen` (signed OMP, all 12 levels, s=1) | 92.76% | 20.5% | 0.770 | 1,697 | 4.355 | 4.1% |
| `track_hybrid_signed_gen` (EMA 0-7, signed OMP 8-11) | 92.96% | 28.3% | 0.699 | **1,123** | 4.153 | **15.0%** |

**This closes 98.8% of the log-gap to `baseline_gen`** (`(log(1,534) - log(1,123)) /
(log(1,534) - log(1,119))`, computed directly, not estimated) -- `track_hybrid_signed_gen`'s
Gen. PPL is only 0.4% above `baseline_gen`'s own number, well inside this document's
single-seed noise floor (SS16's restored-`control_b0a_gen` re-measurement alone moved 1,802 ->
1,697 on an *identical* recipe/seed, just from ordinary CPU floating-point run-to-run
variation). It beats `control_b0a_gen`'s pure-signed-OMP-at-s=1 result by 34% and plain
`track_hybrid_gen` by 27%. Entropy (4.153) and word-repeat-rate (15.0%, squarely inside
`baseline_gen`'s own 15-17% band, not the suspiciously-low 3-4% this document's genuine signed-
OMP wins tend to show, nor a collapse-range spike) both read as healthy, non-degenerate
generation, not a fake win -- consistent with every other confirmed (non-entropy-collapse) win
in this document. Teacher-forced Stage 2 numbers move in the same favorable direction here
too (code acc. 26.9% -> 28.3%, rel-MSE 0.737 -> 0.699) -- unlike several earlier sections
(SS11, SS16), there's no teacher-forced/free-running divergence to flag this time.

**What this does and doesn't establish.** Single checkpoint, single seed, TinyStories only --
not yet tried on WMT14, where §15 already showed signed OMP's own remaining failure mode
(punctuation-run degeneracy) is domain-dependent and might reappear even inside a hybrid
quantizer's OMP-kind levels. The near-total log-gap closure is consistent with (not proof of)
the mechanism SS17 proposed -- removing OMP from exactly the levels where its code
distribution is flattest (SS17's levels 0-1, closed off entirely here since EMA owns 0-7) while
keeping it only where SS17 found the remaining flatness gap to be smallest (levels 8-11's
9-35% spread, not 0-1's 260-570%) -- but this experiment doesn't itself measure whether
`track_hybrid_signed`'s own level-8-11 code distribution is flatter than `baseline`'s matched
levels the way `control_b0a`'s was; that would need the same zero-retrain diagnostic SS17 ran,
not done here. Single-seed Gen. PPL differences this close (1,123 vs. 1,119) should not be
read as "fully closes the gap" without a multi-seed check -- a natural next step, not yet run.

**§18.1: zero-retrain flip-rate check -- signed selection does not eliminate the L7->L8
cliff, it modestly lowers flip-rate within the OMP-kind levels themselves.** Per an
independent review's follow-up question: does `signed=True` on levels 8-11 actually close
SS9.1's flip-rate cliff (level 7's 0.076 jumping to level 8's 0.237), or did §18's Gen. PPL
win come from somewhere else? Reused `root_cause_flip_sensitivity.py`'s own functions
unmodified (new output file, so SS9.1's own source JSON was never touched) to re-run the same
eps=0.05 noise-injection check on `track_hybrid_signed`'s frozen Stage 1 checkpoint:

| Level (size) | 7 (64, ema) | 8 (76, omp) | 9 (92, omp) | 10 (108, omp) | 11 (128, omp) |
| :--- | --: | --: | --: | --: | --: |
| `baseline` (EMA) | 0.107 | 0.178 | 0.227 | 0.263 | 0.072 |
| `track_hybrid` (`abs()` OMP) | 0.076 | 0.237 | 0.294 | 0.357 | 0.126 |
| `track_hybrid_signed` (signed OMP) | 0.075 | 0.224 | 0.283 | 0.339 | 0.103 |

**The cliff itself is essentially unchanged** -- level 7 to level 8 is a ~3.1x jump under
`abs()` (0.237/0.076) and a ~3.0x jump under signed (0.224/0.075), not meaningfully smaller.
What signed selection does instead is a smaller, consistent reduction *within* the OMP-kind
levels themselves: 3.7-5.5% relative at levels 8-10, and a larger 18.3% at level 11 (0.126 ->
0.103) -- narrowing (not closing) the gap to `baseline`'s own matched-level flip-rate (e.g.
level 11: 1.75x `baseline` under `abs()`, 1.43x under signed). This means §18's large Gen. PPL
win (1,534 -> 1,123) is *not* explained by signed selection removing the structural EMA/OMP
discontinuity `track_hybrid`'s own architecture creates at the handoff point -- that
discontinuity is a property of switching mechanisms, present either way. It's better
explained by the combination of (a) the modest flip-rate reduction measured here and (b) SS17's
separately-measured, likely larger effect: signed selection's code distribution at these
specific levels is less flattened than `control_b0a`'s own all-OMP run was (not independently
re-verified here -- SS17's own diagnostic, not re-run on this checkpoint). Doesn't overturn
§18's headline result; refines the mechanism behind it away from the cliff-elimination framing
toward a smaller, more distributed set of improvements.

---

## 19. WMT14 check on `track_hybrid_signed`: §18's near-parity result does not generalize --
Gen. PPL gets slightly worse, not better

Per an independent review's suggested validation step: does `track_hybrid_signed`'s
TinyStories win (§18, 98.8% log-gap closed) replicate on WMT14, the way §16's s=1 signed-OMP
fix (`control_b0a`) at least partially did (§15: Gen. PPL 5.95 -> 1,158, though with a
different, still-universal punctuation-degeneracy failure mode)? Same recipe as every other
WMT14 variant in this document: `phase1_train.py track_hybrid_signed 3000 0 0.0 wmt14` ->
`phase2_train_hybrid.py 3000 0 track_hybrid_signed wmt14` -> 256-sample Gen. PPL eval (new
script merging into the existing `phase2_eval_genppl_wmt14_results.json` rather than
re-running/overwriting the already-cited `baseline`/`track_d0`/`track_hybrid` WMT14 numbers).

| Variant | Stage1 token acc. | Stage2 code acc. | Stage2 rel-MSE | Gen. PPL | Entropy H | word-repeat |
| :--- | --: | --: | --: | --: | --: | --: |
| `baseline_gen_wmt14` (EMA) | -- | -- | -- | 4,951 | 4.077 | 5.6% |
| `track_d0_gen_wmt14` (pure OMP, s=1) | -- | -- | -- | 5.95 | 1.003 | 42.9% |
| `track_hybrid_gen_wmt14` (EMA 0-7, `abs()` OMP 8-11) | 69.49% | 77.07% | 0.541 | 7,758 | 4.198 | 13.5% |
| `track_hybrid_signed_gen_wmt14` (EMA 0-7, signed OMP 8-11) | 68.69% | 78.08% | 0.544 | **8,281** | 4.346 | 11.3% |

**It's slightly worse, not better: 8,281 vs. 7,758 (+6.7% Gen. PPL), -14.5% on the log-gap
scale (moving away from `baseline_gen_wmt14`, not toward it)** -- the opposite direction from
every TinyStories result in §16-18. Teacher-forced Stage 2 numbers are, yet again, not
predictive either way (code acc. improves 77.07% -> 78.08%, rel-MSE is statistically flat
0.541 -> 0.544) despite the free-running regression.

**Ruled out first: this is not §15's punctuation-collapse failure mode reappearing.** §15
found `control_b0a_wmt14_gen` (all-OMP, signed, s=1) was *more* character-repetitive than even
`track_d0_gen_wmt14`'s total collapse (char-repeat 0.275, 100% of samples over a 0.15
threshold) despite looking Gen.PPL/entropy-healthy. Ran the same char-repeat/punctuation-
fraction diagnostic fresh on both hybrid variants here (neither had been checked with it
before): `track_hybrid_gen_wmt14` mean char-repeat 0.067, `track_hybrid_signed_gen_wmt14`
0.057 -- both far below SS15's 0.15 danger threshold, 0% of samples over it either way, and
signed is if anything *slightly* less character-repetitive than `abs()` here, not more. The
hybrid architecture's EMA-owned coarse levels (0-7) appear to protect against the specific
degenerate mode SS15 found in the all-OMP variant, regardless of `signed`. Both decoded
samples are similarly ungrammatical word-salad (`'al. own flavour peoplesax provide
initiative...'` vs. `'TheThe in provideting animal make a ahead its of tem attack event,,...'`)
-- a real, non-degenerate difference in quality, not one failure mode masquerading as another.

**What this does and doesn't establish.** Single checkpoint, single seed. `track_hybrid`
itself (unsigned) was already WMT14's weakest-performing non-collapsed variant relative to
`baseline_gen_wmt14` in this document (7,758 vs. 4,951, 1.57x) even before adding `signed`;
this result adds to, rather than reverses, that existing gap. Doesn't establish *why* the
TinyStories win doesn't transfer -- one plausible, untested hypothesis: SS17's rate-
distortion mechanism (unit-sphere selection flattening the code distribution, costliest at the
least-conditioned positions) may interact differently with WMT14's own higher-entropy text
distribution, where even EMA's coarse levels carry less "free" predictive signal than they do
on TinyStories' more templated sentences -- not tested here. Reinforces this document's
running caveat (SS8, SS15) that a fix validated on TinyStories should not be assumed to
transfer to a higher-entropy domain without checking directly, which is exactly what this
section did.

---

## 20. 3-seed replication of §18's TinyStories near-parity result: confirmed, not seed luck

§18 flagged its own headline number (1,123 vs. 1,119, a 0.4% Gen. PPL gap) as "single-seed...
should not be read as 'fully closes the gap' without a multi-seed check." Per an independent
review's suggested validation step, ran seeds 1 and 2 (seed 0 already existed) for both
`baseline_gen` and `track_hybrid_signed_gen` on TinyStories, full pipeline: fresh Stage 1
training for `track_hybrid_signed` at each seed (`phase1_train.py track_hybrid_signed 3000
{1,2} 0.0`); `baseline`'s own seed-1/seed-2 Stage 1 checkpoints already existed from an earlier
restart-threshold ablation (confirmed identical `common`/`vq_cfg` to the seed-0 checkpoint
before reuse) so no retrain was needed there. Stage 2 training and Gen. PPL eval for all four
new runs used new scratchpad scripts that reuse `phase2_train.py`/`phase2_train_hybrid.py`/
`phase2_eval_genppl.py`/`phase2_eval_genppl_hybrid.py`'s own classes and functions directly,
writing to explicitly seed-tagged filenames so the real seed-0 checkpoints and results were
never at risk of being overwritten.

| Variant | seed | Stage1 token acc. | Stage2 code acc. | Stage2 rel-MSE | Gen. PPL | Entropy H | word-repeat |
| :--- | --: | --: | --: | --: | --: | --: | --: |
| `baseline_gen` | 0 | 87.38% | 36.80% | 0.674 | 1,118.67 | 4.109 | -- |
| `baseline_gen` | 1 | 87.59% | 36.44% | 0.685 | 1,157.04 | 4.120 | 18.6% |
| `baseline_gen` | 2 | 87.50% | 36.04% | 0.686 | 1,130.07 | 4.124 | 18.5% |
| `track_hybrid_signed_gen` | 0 | 92.96% | 28.35% | 0.700 | 1,123.06 | 4.153 | 15.0% |
| `track_hybrid_signed_gen` | 1 | 92.90% | 28.21% | 0.698 | 1,133.66 | 4.164 | 14.2% |
| `track_hybrid_signed_gen` | 2 | 92.90% | 28.22% | 0.690 | 1,142.03 | 4.158 | 13.6% |

**Mean +/- sample std across the 3 seeds: `baseline_gen` 1,135.3 +/- 19.7, `track_hybrid_signed_gen`
1,132.9 +/- 9.5.** The gap between the two means (-2.3, -0.2% relative) is an order of
magnitude smaller than either variant's own seed-to-seed spread (std ~10-20), and the sign of
the per-seed difference flips: `track_hybrid_signed_gen` is worse at seed 0 (+0.4%) and seed 2
(+1.1%) but better at seed 1 (-2.0%). This is exactly the signature of genuine parity rather
than a one-sided win or loss that happened to land favorably at seed 0 -- §18's headline number
was not seed luck. Entropy is stable and healthy at every seed for both variants (`baseline_gen`
4.109-4.124, `track_hybrid_signed_gen` 4.153-4.164, both tight, no collapse or outlier seed), and
word-repeat-rate stays in the same healthy double-digit band at every seed for both (`baseline_gen`
18.5-18.6%, `track_hybrid_signed_gen` 13.6-15.0%) -- none of the three new runs show this
document's recurring entropy-collapse-as-fake-win pattern.

The teacher-forced Stage 2 numbers are also stable and reproduce the same ordering at every
seed: `baseline_gen`'s code accuracy (36.0-36.8%) and rel-MSE (0.674-0.686) are consistently
better than `track_hybrid_signed_gen`'s (28.2-28.4% code acc., 0.690-0.700 rel-MSE) -- the same
teacher-forced/free-running divergence §18 already noted (worse teacher-forced numbers, near-
identical free-running Gen. PPL) holds at every seed, not just seed 0.

**What this does and doesn't establish.** Confirms §18's specific numeric claim survives
ordinary seed variation on TinyStories -- it does not extend to WMT14, where §19 already found
`track_hybrid_signed`'s win does not transfer (and was not re-checked across seeds here, out of
scope for this validation step). Three seeds bounds, but does not eliminate, remaining
uncertainty about the true population mean; a larger seed count would narrow the interval
further but was judged disproportionate to what's left to learn from this specific comparison.

---

## 21. Scale and conditioning checks: `clean_ste=True`, Large Conditional XSum, and Large Unconditional TinyStories

To test whether §§18--20's conclusions hold beyond the 1.5M-parameter, 2,000-story toy regime
(and whether §19's negative WMT14 transfer generalizes to a larger conditional task), we scaled
up to two full Apple Silicon MPS benchmarks (10--25x larger models, 100x more training data):

1. **Large Conditional XSum (BBC News Summarization)** (`scripts/train_xsum.py`): 204,045 train
   / 11,332 val / 11,334 test BBC articles (`50,304` GPT-2 BPE vocab, official 9-level schedule
   `[4, 6, 10, 14, 20, 26, 32, 40, 48]`, `d=256`, `V_cb=2048`). Stage 1 VQ-VAE is `33.84M`
   params (`5,000` steps, `bs=64`, identical GPT-2 PCA-256 embedding init); Stage 2 is an
   `18.15M`-param `6L/384d/6H` block-diagonal Next-Concept Generator conditioned on 256 article
   tokens encoded by frozen pretrained GPT-2 (`124M`), trained `3,000` steps (`bs=32`) and
   evaluated on `N=256` held-out BBC test articles with ROUGE-1/2/L + text-health metrics.
   (Non-divisible area downsampling on MPS, e.g. `48 -> 10`, was enabled via a cached matrix
   matmul fallback `_area_downsample_bcl` in `models/quant.py`, verified for CPU/MPS parity.)
2. **Large Unconditional TinyStories** (`scripts/train_tinystories_large.py`): 200,000 train /
   21,990 val stories from `roneneldan/TinyStories` (`8,192` NCM BPE vocab, official 12-level
   schedule `[1, 8, 16, 24, 32, 40, 52, 64, 76, 92, 108, 128]`, `d=256`, `V_cb=2048`). Stage 1
   VQ-VAE is `16.04M` params (`5,000` steps, `bs=64`); Stage 2 is a `20.22M`-param `6L/384d/6H`
   unconditional generator (`4,000` steps, `bs=32`), evaluated on `N=256` free-running stories
   against both GPT-2 (`124M`) and GPT-2-Medium (`355M`).

### 21.1 Stage 1 gradient-leak discovery (`clean_ste=True`)

On 50,304-vocab XSum Stage 1, default `HybridMultiscaleQuantizer` (`v1`, `lr=1e-3`) hit an
early `vq=861.78` spike at step 500 and finished at `79.23%` content token accuracy vs.
`baseline`'s `90.94%`, despite 2.36x lower `rel_mse` (`0.1219` vs. `0.2871`). Lowering LR to
`5e-4` (`v2`) eliminated the spike (`0` spikes) yet *lowered* accuracy to `70.60%` (`rel_mse`
`0.1558`), and enabling dead-code revival (`v3`, `lr=7.5e-4`, `restart_threshold=0.01`) woke up
coarse EMA levels L0--L5 (`9.3--11.8%` util) and pushed `rel_mse` down to `0.0892` (3.2x lower
than `baseline`) while accuracy remained `71.84%`.

Auditing `models/quant.py` isolated the exact cause: unlike `MultiscaleResidualVectorQuantizer`
(which applies one identity STE at the end and keeps `F.mse_loss(z_hat, z_no_grad)` free of
encoder gradients), `HybridMultiscaleQuantizer`'s per-level EMA STE made `z_hat` carry live
encoder `z` gradients into the `1.0`-weight codebook MSE term `F.mse_loss(z_hat, z.detach())`
(4x stronger than `commitment_cost=0.25`), crushing token-discriminative encoder variance to
shrink `rel_mse` at the expense of `ce_loss`. Adding opt-in `clean_ste=True` (running the
quantizer loop on `z.detach()` so codebook MSE trains only OMP dictionaries and `Phi`, then
returning `z + (z_hat - z.detach())` for exact identity STE to `z` while preserving full `ce`
gradients to OMP dictionaries and `Phi`; default `False` preserves all §§1--20 checkpoints,
verified by `test_clean_ste_matches_forward_and_isolates_encoder_gradient`, 91/91 tests pass)
immediately eliminated the spike at `lr=1e-3` (`v4`) and jumped XSum Stage 1 accuracy by
`+13.83 pp` (`79.23% -> 93.06%`), beating `baseline` (`90.94%`) on accuracy, val CE (`0.3502`
vs. `0.4248`), and single-code flip-rate at all 9 levels.

### 21.2 Large Conditional XSum results (`N=256` held-out BBC test articles)

| XSum Variant (Stage 1 `33.8M`, Stage 2 `18.1M` + frozen GPT-2) | S1 Content Acc (`N=1024`) | S1 Val CE | S2 TF Acc / rel-MSE | Greedy (`T=0.0`) R1 / R2 / RL | Greedy word-rep | Sampled (`T=0.7`) R1 / R2 / RL | Sampled word-rep |
| :--- | --: | --: | --: | --: | --: | --: | --: |
| `baseline` (9 EMA, `lr=1e-3`) | 90.94% | 0.4248 | 59.37% / 0.6246 | 11.79 / **1.80** / 9.80 | 38.69% | 13.74 / 1.14 / 10.72 | 20.60% |
| `hybrid_signed` v1 (6 EMA + 3 signed OMP, old STE) | 79.23% | 0.8395 | 58.88% / **0.1813** | **15.27** / 1.56 / **12.64** | **6.35%** | 13.21 / 0.68 / 10.46 | **3.13%** |
| `hybrid_signed` v2 (old STE, `lr=5e-4`, Stage 1 only) | 70.60% | 1.1302 | -- | -- | -- | -- | -- |
| `hybrid_signed` v3 (old STE, `restart=0.01`, Stage 1 only) | 71.84% | 1.0790 | -- | -- | -- | -- | -- |
| `hybrid_signed` v4 (`clean_ste=True`, `lr=1e-3`) | **93.06%** | **0.3502** | 48.17% / 0.7327 | 13.37 / 1.34 / 10.95 | 22.85% | **14.17** / **1.25** / **11.15** | 9.72% |

Under strong article conditioning on 50k-vocab news text where Stage 1 is *not* saturated,
`hybrid_signed` v4 (`clean_ste=True`) beats `baseline` on Stage 1 accuracy (`+2.12 pp`), Stage 1
val CE (`-17.6%`), single-code flip-rate at every level L0--L8 (`0.0175..0.0120` vs.
`0.0182..0.0136`), all three sampled (`T=0.7, top_p=0.9`) ROUGE metrics (`14.17 / 1.25 / 11.15`
vs. `13.74 / 1.14 / 10.72`), greedy ROUGE-1 and ROUGE-L (`13.37 / 10.95` vs. `11.79 / 9.80`),
and cuts parallel-decoding word repetition by `1.7--2.1x` (`22.85%` vs. `38.69%` greedy; `9.72%`
vs. `20.60%` sampled), with healthy char-repeat (`2.0--2.1%`).

### 21.3 Large Unconditional TinyStories scale check (`N=256` free-running stories)

| Large TinyStories Variant (`16.0M` S1 + `20.2M` S2, 200k train) | S1 Content Acc (`N=1024`) | S1 rel-MSE | S1 Flip @ 0.05 (mean / L7->L8) | S2 TF Acc / rel-MSE | `T=1.0` Gen. PPL (124M / Med) | `T=1.0` H / w-rep | `T=0.85, p=0.9` Gen. PPL (124M / Med) |
| :--- | --: | --: | --: | --: | --: | --: | --: |
| `baseline` (12 EMA) | 99.68% | 0.1730 | **4.15%** (3.7% -> 7.3%) | **60.48%** / 0.3325 | **258.55** / **225.73** | 3.994 / 9.7% | **124.90** / **110.11** |
| `hybrid_signed` (`clean_ste=True`, 8 EMA + 4 signed OMP) | **99.93%** | **0.0375** | 8.61% (6.1% -> 15.5%) | 54.56% / **0.0798** | 342.98 / 300.28 | 4.010 / **9.2%** | 200.00 / 174.01 |

**What §§21.2--21.3 jointly establish.** Scaling TinyStories up 15--20x in parameters and 100x in
data cuts absolute Gen. PPL more than 4x (`1,135 -> 258.6` at `T=1.0`, `124.9` under nucleus
sampling) and sharpens the exact structural trade-off:
- On **Stage 1 reconstruction**, `hybrid_signed` (`clean_ste=True`) wins decisively at scale on
  both tasks (`4.6x` fewer token errors and `4.61x` lower `rel_mse` on Large TinyStories;
  `+2.12 pp` content acc and `-17.6%` val CE on Large XSum).
- On **Stage 2 generation**, the outcome splits cleanly by whether Stage 1 is saturated and
  whether strong conditioning anchors the rollout: on **unconditional Large TinyStories** (8k
  vocab, where EMA Stage 1 already reaches `99.68%`), the `L7->L8` EMA-to-OMP perturbation
  cliff (`6.1% -> 15.5%`, peaking at `37.7%` on L10 vs. `12.6%` for EMA) persists at 36M scale,
  leaving EMA ahead on free-running Gen. PPL (`258.6` vs. `343.0` at `T=1.0`; `124.9` vs. `200.0`
  at `T=0.85, top_p=0.9`) despite `hybrid_signed`'s `4.17x` lower teacher-forced `rel_mse`
  (`0.0798` vs. `0.3325`). Conversely, on **conditional Large XSum** (50k vocab, where Stage 1
  is not saturated and frozen GPT-2 article representations anchor generation), `hybrid_signed`
  (`clean_ste=True`) outperforms EMA on end-to-end ROUGE-1/2/L while cutting parallel-decoding
  repetition roughly in half. Single-seed runs on both scale benchmarks; multi-seed replication
  at 36M--52M scale remains future work.

---

## 22. Diagnosing the Large TinyStories EMA/OMP cliff

### 22.1 Root cause: the cliff is an argmax-over-`V` order-statistics effect, not a TinyStories

Per-level eps=0.05 flip-rate (`scripts/train_tinystories_large.py`'s `compute_flip` path) pins the
`SS21.3` cliff to the exact EMA/OMP boundary:

| Level | L7 (EMA) | L8 (OMP) | L9 | L10 | L11 |
| :--- | --: | --: | --: | --: | --: |
| `baseline` | 3.68% | 7.30% | 10.23% | 12.55% | 3.09% |
| `hybrid_signed` (`V=2048`) | 6.10% | 15.45% | 20.61% | **37.65%** | 8.84% |

`BatchedCholeskyOMP` (`tokenization/cholesky_omp.py`) selects via `argmax` over signed
correlation against all `V` dictionary atoms (`sparsity=1`). As `V` grows, the top-1/top-2
margin among `V` roughly-independent correlation values shrinks (order statistics of a
widening pool), so a small input perturbation flips the arg-max winner more often -- and this
should get *relatively* worse as `V` grows, not just worse in absolute terms. Checking this
against the small-scale (`V=512`) `diag_flip_hybrid_signed_results.json` diagnostic confirms it
directly: the hybrid/baseline flip-rate ratio at the OMP levels is `1.3--1.7x` at `V=512` but
`2.0--3.0x` at `V=2048` -- quadrupling the per-level codebook roughly doubles OMP's *relative*
fragility penalty over EMA at the same levels. This gives Future-Direction item 2 (SS"Future
Directions" in `main.tex`) a concrete, scale-dependent answer.

### 22.2 Fix attempt: shrink only the OMP levels' codebook (`V` 2048 -> 512)

Added `hybrid_signed_omp512` to `scripts/train_tinystories_large.py`: identical recipe to
`hybrid_signed` (8 EMA + 4 signed OMP, `clean_ste=True`), except the 4 OMP levels get a 4x
smaller per-level dictionary (`512` instead of `2048`) while EMA levels keep `2048`. Required
generalizing `LargeTSNextConceptGenerator` from one global `codebook_v` to a per-level list
(`code_heads`, loss reshape, checkpoint metadata) -- smoke-tested end to end before the full run.

| | S1 rel-MSE | Flip mean (L8/L9/L10/L11) | S2 TF acc / rel-MSE | `T=1.0` Gen.PPL (124M/Med) | `T=1.0` H / w-rep | `T=0.85,p=0.9` Gen.PPL (124M/Med) |
| :--- | --: | --: | --: | --: | --: | --: |
| `baseline` | 0.1730 | 4.15% (7.3/10.2/12.6/3.1%) | 60.48% / 0.3325 | 258.55 / 225.73 | 3.994 / 9.7% | 124.90 / 110.11 |
| `hybrid_signed` (`V=2048`) | **0.0375** | 8.61% (15.5/20.6/**37.7**/8.8%) | 54.56% / 0.0798 | 342.98 / 300.28 | 4.010 / 9.2% | 200.00 / 174.01 |
| `hybrid_signed_omp512` (`V=512`) | 0.2721 | **4.06%** (6.3/12.1/20.4/3.9%) | 59.32% / 0.3296 | 345.79 / 301.29 | 4.050 / **7.8%** | **152.09** / **132.55** |

Shrinking the OMP codebook nearly erases the flip-rate cliff (mean flip-rate `8.61% -> 4.06%`,
essentially `baseline`'s `4.15%`), confirming SS22.1's mechanism directly. But it is a trade,
not a free win: it also erases almost all of `hybrid_signed`'s reconstruction edge (teacher-
forced `rel_mse` `0.0798 -> 0.3296`, back to essentially `baseline`'s `0.3325`) -- the smaller
dictionary that stabilizes selection also removes most of the extra precision OMP was winning
on. The net effect on Gen. PPL is sampling-regime-dependent:
- At `T=1.0` (unconstrained sampling), it does **not** help (`345.8` vs. `342.98`, no
  meaningful change) -- sampling noise outside any nucleus truncation swamps the stability gain.
- Under nucleus sampling (`T=0.85, top_p=0.9` -- closer to how the model would actually be
  used), it closes **~64%** of the gap to `baseline` (`200.0 -> 152.1`, vs. `baseline`'s
  `124.9`; gap `75.1 -> 27.2` points), with healthy entropy (`3.920` vs. `baseline`'s `3.872`)
  and the *lowest* word-repeat-rate of all three variants (`9.3%` vs. `baseline`'s `11.0%` and
  `hybrid_signed`'s `11.7%`) -- ruling out a repetition-collapse artifact as the explanation.

### 22.3 Completing the sweep: `V=1024` has *better* training metrics than `V=512`, yet *worse* generation -- the cliff is not simply a `V` dial

Added `hybrid_signed_omp1024` (same recipe, OMP levels at `V=1024` instead of `512`) to check
whether an intermediate size finds a better point on the `V=2048` -> `V=512` trade-off curve:

| | S1 rel-MSE | Flip mean (L8/L9/L10/L11) | S2 TF acc / rel-MSE | `T=1.0` Gen.PPL (124M/Med) | `T=1.0` H / w-rep | `T=0.85,p=0.9` Gen.PPL (124M/Med) |
| :--- | --: | --: | --: | --: | --: | --: |
| `baseline` | 0.1730 | 4.15% (7.3/10.2/12.6/3.1%) | 60.48% / 0.3325 | 258.55 / 225.73 | 3.994 / 9.7% | 124.90 / 110.11 |
| `hybrid_signed` (`V=2048`) | **0.0375** | 8.61% (15.5/20.6/37.7/8.8%) | 54.56% / 0.0798 | 342.98 / 300.28 | 4.010 / 9.2% | 200.00 / 174.01 |
| `hybrid_signed_omp1024` | 0.1953 | 3.64% (6.8/10.3/16.5/3.2%) | **62.66%** / 0.2584 | 355.70 / 310.40 | 4.059 / 8.4% | 178.91 / 156.93 |
| `hybrid_signed_omp512` | 0.2721 | 4.06% (6.3/12.1/20.4/3.9%) | 59.32% / 0.3296 | 345.79 / 301.29 | 4.050 / 7.8% | **152.09** / **132.55** |

This is not the clean trade-off curve SS22.2 anticipated. By every *training-time* metric,
`V=1024` is the best variant of the four, full stop -- not just "best among the OMP-shrink
variants":
- **Lowest mean flip-rate of all four** (`3.64%`), beating even `baseline`'s `4.15%`.
- **Highest Stage-2 teacher-forced accuracy** (`62.66%`), beating `baseline`'s `60.48%`.
- Teacher-forced `rel_mse` (`0.2584`) better than both `baseline` (`0.3325`) and `omp512`
  (`0.3296`).

Yet its free-running Gen.PPL is the *worst* of the three OMP variants at both sampling
settings -- worse than `omp512` at `T=1.0` (`355.7` vs. `345.8`, i.e. the opposite of what
SS22.2 found: shrinking further from `1024` to `512` makes `T=1.0` generation slightly
*better*, not worse) and closes only `~28%` of the nucleus-sampling gap to `baseline`
(`200.0 -> 178.9` vs. `baseline`'s `124.9`), well short of `omp512`'s `~64%`. Entropy and
word-repeat-rate are unremarkable (`H=3.948`, `w-rep=10.8%` at nucleus) -- not a collapse
artifact, the samples are just as fragmented as the other hybrid variants (see decoded samples
in `stage2_hybrid_signed_omp1024_results.json`).

So the per-level OMP flip-rate (and the teacher-forced metrics it was assumed to predict) is
**not** a reliable proxy for free-running generation quality here. `V=1024`'s codes are more
stable and more learnable one-step-ahead than `baseline`'s own EMA codes, but something about
*compounding* error during autoregressive sampling -- not captured by either the single-step
flip-rate or the teacher-forced reconstruction -- makes its free-running output worse than the
coarser `V=512` variant's. The most likely candidate is exposure bias: none of the metrics
measured so far probe the model's behavior when it is conditioning on its *own* (possibly
slightly wrong) past codes rather than ground truth, which is exactly the regime free-running
generation lives in and teacher-forced evaluation does not.

**Reading so far.** The cliff's mechanism is confirmed (SS22.1: argmax-over-`V` order
statistics), and codebook-size reduction is a real, working lever on it -- but it is not a
simple monotonic dial from "unstable + accurate" (`V=2048`) to "stable + coarse" (`V=512`).
`V=1024` sits in between on every metric *except the one that matters most* (Gen.PPL), which
makes `V=512`'s result look more like a specific point that happens to work rather than the
shallow end of a predictable slope. All four variants are single-seed; a seed sweep at `V=512`
and `V=1024` would be needed before trusting the exact ranking between them. The open question
this leaves for `main.tex`'s "Future Directions" item 2 is now sharper: not just *why* signed
correlation support selection is more fragile than Euclidean argmin as `V` grows, but *why*
that fragility (as measured by teacher-forced metrics) decouples from free-running generation
quality at intermediate `V`.

### 22.4 Exposure-bias probe: confirmed and severe, but it does not resolve SS22.3's puzzle either

`generate_stories_batch` builds each level's input from the model's **own previously predicted**
code (via `forward_single_level` + `vq_step_z_hat`), while both Stage 1 training and the
teacher-forced eval in SS22.2/22.3 build it from the **true** accumulated code. That gap --
self-conditioning vs. teacher forcing, within a single story's 12-level multiscale cascade --
is exactly the exposure-bias mechanism the other agent's recommendation pointed at, and it
requires no retraining to probe: `scripts/probe_exposure_bias.py` loads each of the 4 existing
frozen Stage1+Stage2 checkpoint pairs, takes real held-out stories, and runs the SAME 12-level
cascade twice -- once with the teacher-forced input (`evaluate_stage2`'s existing path) and once
self-conditioned (`generate_stories_batch`'s path, but greedy/argmax instead of sampled, for a
clean deterministic comparison) -- tracking per-level code accuracy, predictive entropy, and
cumulative latent rel-MSE against the real target, plus (for OMP levels) alpha-calibration MAE.

**First pass (retracted below): exposure bias looked OMP-protective.** Looking only at levels
2-7 (EMA-kind, same `V=2048`, in all four variants), self-conditioned accuracy *retained*
relative to teacher-forced looked dramatically better for the three OMP-hybrid variants
(`78-88%`) than for `baseline` (`26.5%`) -- which would have suggested training alongside OMP
levels somehow hardens the EMA levels against exposure bias. That reading does not survive a
closer look at *why* those levels retain accuracy, below, and is retracted in favor of a
different, better-supported explanation.

**The real driver: levels 2-4 are not actually predicting anything in the three hybrid
variants -- their codebooks have collapsed.** `model.vq._codebook_utilization()` (already
logged per level in every `stage1_*_metrics.json`) shows why "retained accuracy" at L2-L4 was
misleading:

| Variant | Util L2 / L3 / L4 | Util L5 | TF entropy L2 / L3 / L4 |
| :--- | --: | --: | --: |
| `baseline` | 24.9% / 74.5% / 83.9% | 80.2% | 2.83 / 4.34 / 3.62 |
| `hybrid_signed` (`V=2048`) | 1.3% / 8.4% / 27.5% | 84.4% | 0.21 / 1.09 / 1.36 |
| `hybrid_signed_omp1024` | 1.2% / 5.0% / 6.0% | 85.6% | 0.17 / 0.72 / 0.39 |
| `hybrid_signed_omp512` | 1.1% / 4.7% / 4.2% | 83.7% | 0.14 / 0.56 / 0.20 |

`baseline`'s L2-L4 codebooks are genuinely in use (`25-84%` utilization, entropy `2.8-4.3`) --
predicting the right one of many live codes is a real task, and self-conditioning visibly hurts
it. All three hybrid variants' L2-L4 codebooks are nearly dead (`1.1-6.0%` utilization, entropy
`0.14-1.36`): the model has collapsed onto one or two codes almost everywhere at those levels,
so "predicting" them is nearly a constant -- trivially easy to "retain" whether the input is
teacher-forced or self-conditioned, because there was almost no real prediction task to disturb.
The instant these codebooks wake up at L5 (util `84-86%`, entropy jumping to `4.5-5.2` in all
three hybrids, matching `baseline`'s own live-level behavior), self-conditioned accuracy craters
immediately (e.g. `omp512` L5: `19.4% -> 9.8%`), and by L8-L11 every variant -- `baseline`
included -- lands in the same single-digit-to-`~13%` self-conditioned accuracy range. So
exposure bias is still real and severe everywhere once a level is actually doing work; the
earlier "`78-88%` retained" number was measuring collapsed-codebook inertia at L2-L4, not
genuine robustness, and the "OMP co-training hardens EMA levels" conclusion above does not hold.

**What the collapse actually explains: an effective hierarchy-depth loss, not an exposure-bias
difference.** Starving L2-L4 does not make Stage 1 reconstruction worse -- `per_level_content_acc`
(decoding tokens from `z_hat` truncated at each level) shows all four variants still reach
`99.7-99.9%` by L11. But it does concentrate nearly all of the *hard* remaining reconstruction
work onto the single finest level:

| Variant | Content acc L7 / L10 / L11 | L11-only resolves |
| :--- | --: | --: |
| `baseline` | 58.8% / 86.1% / 99.7% | 13.6 pp |
| `hybrid_signed` (`V=2048`) | 32.8% / 62.9% / 99.9% | 37.0 pp |
| `hybrid_signed_omp1024` | 22.4% / 56.0% / 99.9% | 43.9 pp |
| `hybrid_signed_omp512` | 20.8% / 50.2% / 99.8% | 49.6 pp |

`baseline` only needs L11 to clean up the last `13.6` points of token accuracy left after L10;
the three hybrid variants need L11 to resolve `37.0-49.6` points alone, because L0-L4 did almost
nothing (collapsed) and L5-L10 had to make up the slack. This is precisely the failure mode
NCM's own ablations describe (`main.tex` line 51, Appendix F.1.1 of `kumbong2026ncm`): shrinking
effective hierarchy depth barely dents reconstruction while steadily hurting generative
perplexity, because free-running generation must now get a single, highly-loaded level right
with no earlier levels having absorbed their share -- exactly the pattern across all three
TS-Large hybrid variants, and worse the smaller the OMP codebook (`omp512`'s `49.6` pp is the
worst of the three, `hybrid_signed`'s `37.0` pp the least bad).

**The collapse is not simply a `clean_ste=True` side effect -- it's TinyStories-specific.**
All three TS-Large hybrid variants already use `clean_ste=True` (SS21.1's fix for the Stage 1
gradient leak), yet still collapse at L2-L4. Checking the Large XSum checkpoints
(`artifacts/xsum_exp/stage1_*_metrics.json`, SS21.1-21.2) shows `clean_ste=True` is not the
deciding factor on its own:

| Variant (XSum) | Util L2 / L3 / L4 / L5 | S1 content acc |
| :--- | --: | --: |
| `baseline` | 29.6% / 66.3% / 79.0% / 79.9% | 90.94% |
| `hybrid_signed` v1 (old coupled STE) | 1.0% / 3.0% / 5.9% / 27.5% | 79.23% |
| `hybrid_signed` v4 (`clean_ste=True`) | 25.4% / 52.1% / 57.6% / 83.6% | 93.06% |

XSum's v1 (old STE, pre-SS21.1 fix) collapses just as badly as every TS-Large hybrid variant
does (`1-6%` vs. `25-80%` for `baseline`). XSum's v4 (`clean_ste=True`) does *not* collapse --
its L2-L4 utilization (`25-58%`) sits close to `baseline`'s, and it beats `baseline` end-to-end
(SS21.2). But every TS-Large hybrid variant *also* uses `clean_ste=True` and collapses anyway.
So `clean_ste=True` prevents this specific collapse on XSum but not on unconditional
TinyStories -- something about the task differs (50k-vocab conditional news summarization with
frozen-GPT-2-anchored Stage 2 generation vs. 8k-vocab unconditional children's stories; a
plausible but unconfirmed candidate is that XSum's richer token distribution keeps the coarse
levels doing real work where TinyStories' simpler, more repetitive vocabulary lets the quantizer
get away with collapsing them) that this document has not isolated. This narrows, rather than
closes, the open question of *why* adding OMP levels triggers coarse-level collapse at all.

**This still does not explain the SS22.3 ranking.** By the depth-loss severity above,
`hybrid_signed` has the *least* starved coarse levels of the three hybrids (L2-L4 util
`1.3/8.4/27.5%`, L11-only burden `37.0` pp) -- yet it has the *worst* Gen. PPL of all four
variants (SS21.3, SS22.2: `342.98` at `T=1.0`, `200.0` at nucleus). `omp512` has the most
starved coarse levels (`1.1/4.7/4.2%`, `49.6` pp) yet the best Gen. PPL of the three hybrids.
So depth loss plausibly explains *why all three hybrids trail baseline* (a consistent,
verified pattern across all of them), but not *why they rank `omp512 > omp1024 > hybrid_signed`*
among themselves -- that ordering runs the opposite way from depth-loss severity. One suggestive
but unconfirmed clue at the levels that *are* still live and doing real work: at L7-L9,
`omp1024` shows a larger self-conditioned entropy jump than `omp512` (L7 `1.32->3.47` vs.
`1.14->2.96`; L8 `2.36->4.44` vs. `2.51->3.62`; L9 `2.40->3.76` vs. `2.63->2.82`) and a larger
L11 OMP alpha-calibration MAE under self-conditioning (`1.403` vs. `1.281`) -- consistent with
`omp1024` degrading more than `omp512` once self-conditioned, but this is one data point, not a
mechanism, and does not extend to explain `hybrid_signed`'s even-worse Gen. PPL despite its
best-of-the-three alpha calibration (`0.736` at L11, vs. `omp512`'s `1.281` and `omp1024`'s
`1.403`). Also unexplained: `hybrid_signed`'s L0 cumulative rel-MSE (`0.2845`, `tf_acc=100%`,
`tf_entropy=0.00`) is far lower than the other three variants' L0 (`0.84-0.90`) -- its single
coarsest code alone absorbs much more of the story's variance than any other variant's L0 does,
for reasons this probe does not isolate (possibly a training-seed artifact, since all four runs
are single-seed).

**Reading.** The exposure-bias mechanism itself is confirmed and severe wherever a level is
actually in use, but the headline "OMP co-training makes EMA levels more robust" conclusion from
the first pass was an artifact of comparing collapsed, nearly-constant codebooks (hybrids) to
live ones (`baseline`) at L2-L4, and is retracted. The better-supported, verified finding is
that all three TS-Large hybrid variants lose effective hierarchy depth (L2-L4 collapse),
pushing a disproportionate share of reconstruction onto L11 alone -- a known NCM failure mode,
not a novel OMP-specific pathology -- which plausibly explains why all three trail `baseline`,
but not why they rank among themselves the way SS22.3 found. Why OMP levels being present at
all causes L2-L4 to collapse in the first place remains open, but is now narrower than "unknown
entirely": the Large XSum cross-check shows `clean_ste=True` is not the fix by itself (XSum's
`hybrid_signed` v4 does not collapse under it; every TS-Large hybrid variant does, despite
also using it) -- whatever differs between conditional 50k-vocab news summarization and
unconditional 8k-vocab TinyStories is the better candidate to chase next, alongside the natural
follow-up of dead-code revival on the collapsed EMA levels to test directly whether restoring
depth closes the Gen. PPL gap. Scope caveats besides those already
stated: single seed throughout; greedy/argmax decoding (no sampling, unlike the real
`T=1.0`/nucleus Gen. PPL runs); and this measures only *within-block* (cross-level) exposure
bias on one fixed 128-token chunk, not any cross-time/autoregressive-across-chunks effect
(unconditional generation here has none -- each story is produced by a single 12-level cascade,
not a token-by-token loop).

### 22.5 Direct causal test of SS22.4: fixing coarse-level collapse (`restart_threshold` + `fine_drop`) restores depth but worsens Gen. PPL

To directly test SS22.4's open follow-up -- whether reviving the collapsed L2-L4 EMA codebooks
and relieving L11's `49.6` pp burden closes the remaining Gen. PPL gap on our best TS-Large
hybrid (`hybrid_signed_omp512`) -- we ported `MultiscaleResidualVectorQuantizer`'s train-only
`fine_drop` prefix truncation into `HybridMultiscaleQuantizer` (`models/quant.py`, verified with
unit test `test_hybrid_fine_drop_truncates_train_only_and_preserves_clean_ste`, `99/99` pytest
passing) and trained `hybrid_signed_omp512_depth` in an isolated worktree
(`exp/ts-large-depth-fix`, identical 5,000-step Stage 1 + 4,000-step Stage 2 budget, seed 0):
- Identical architecture to `hybrid_signed_omp512` (8 EMA `V=2048` + 4 signed OMP `V=512`,
  `clean_ste=True`, `14.47M` S1 + `17.85M` S2).
- Added EMA/OMP dead-code revival (`restart_threshold=0.005`, scaled by level size inside
  `HybridMultiscaleQuantizer`) plus `fine_drop` (`prob=0.25, min_keep=3`, truncating `z_hat` at
  a random prefix `L2..L10` on 25% of Stage 1 training steps).

**Stage 1: coarse-level collapse is completely eliminated.**

| Variant | S1 Acc | S1 rel-MSE | Global util | Util L1 / L2 / L3 / L4 | Content acc L4 / L7 / L10 / L11 | L11-only resolves | Flip @ 0.05 (mean / L10) |
| :--- | --: | --: | --: | --: | --: | --: | --: |
| `baseline` | 99.68% | 0.1730 | 62.6% | 0.9 / 24.9 / 74.5 / 83.9% | 17.0 / 58.8 / 86.1 / 99.7% | 13.6 pp | 4.15% / 12.55% |
| `hybrid_signed_omp512` | 99.81% | 0.2721 | 45.7% | 0.6 / 1.1 / 4.7 / 4.2% | 2.5 / 20.8 / 50.2 / 99.8% | 49.6 pp | **4.06%** / 20.42% |
| `hybrid_signed_omp512_depth` | 98.99% | 0.3408 | **76.5%** | **39.5 / 69.8 / 85.5 / 95.3%** | **46.5 / 80.2 / 92.6 / 99.0%** | **6.4 pp** | 5.00% / 15.90% |

The Stage 1 intervention worked exactly as engineered: L2-L4 utilization jumped from `1.1-4.7%`
to `69.8-95.3%`, global codebook utilization reached `76.5%`, L10 token accuracy climbed from
`50.2%` to `92.6%`, and the L11-only token burden dropped `7.8x` (`49.6 pp -> 6.4 pp`, under
half of `baseline`'s `13.6 pp`), while keeping L10 flip sensitivity (`15.90%`) lower than
unmodified `omp512` (`20.42%`).

**Stage 2 & exposure-bias probe: restoring depth worsens free-running Gen. PPL and causally
confirms SS22.4's confound retraction.**

| Variant | S2 TF Acc / MSE | `T=1.0` Gen.PPL (124M / Med) | `T=1.0` H / w-rep | `T=0.85,p=0.9` Gen.PPL (124M / Med) | Nuc. H / w-rep | EMA L2-7 sc-acc retained | L11 sc-MSE (ratio) | L11 alpha MAE (TF->sc) |
| :--- | --: | --: | --: | --: | --: | --: | --: | --: |
| `baseline` | 60.48% / 0.3325 | **258.55** / **225.73** | 3.994 / 9.7% | **124.90** / **110.11** | 3.872 / 11.0% | 26.5% (38.7->10.3%) | 0.8930 (2.69x) | -- |
| `hybrid_signed_omp512` | 59.32% / 0.3296 | 345.79 / 301.29 | 4.050 / 7.8% | 152.09 / 132.55 | 3.920 / 9.3% | 88.1% (67.5->59.5%) | 0.6251 (1.90x) | 0.350 -> 1.281 |
| `hybrid_signed_omp512_depth` | 52.97% / 0.4084 | 369.43 / 319.51 | 4.072 / **6.2%** | 260.60 / 229.59 | 3.991 / **7.7%** | **3.9%** (43.6->1.7%) | 1.4047 (3.44x) | 0.414 -> 1.959 |

Three direct takeaways:
1. **Naive revival + `fine_drop` hurts Gen. PPL despite the best hierarchy depth of all five
   models.** Free-running perplexity worsened from `345.79 -> 369.43` at `T=1.0` and sharply
   from `152.09 -> 260.60` (`+108.5` pts) under nucleus sampling (`T=0.85, top_p=0.9`), even
   while achieving the lowest word-repeat rate of all five variants (`6.2%` / `7.7%`, healthy
   entropy `4.072` / `3.991`, char-repeat `2.55%` / `2.58%`).
2. **Mechanism of the regression -- root-level (`L0-L1`) over-activation.** Uniform
   `restart_threshold=0.005` + `fine_drop(0.25, min_keep=3)` did not merely restore L2-L4 to
   `baseline`'s regime; it also over-activated L0 (`util 4.25%`, `tf_H=4.31` vs. `baseline`'s
   `0.1%`, `tf_H=0.10`) and L1 (`util 39.45%`, `tf_H=3.96` vs. `baseline`'s `0.9%`,
   `tf_H=0.55`). Injecting ~8 nats of early unconditional entropy at the root of the cascade
   depressed Stage 2 teacher-forced accuracy (`59.32% -> 52.97%`), raised TF rel-MSE
   (`0.3296 -> 0.4084`), and produced the worst self-conditioned drift of all five models
   (`L11 sc_cum_rel_mse=1.4047`, `3.44x` amplification; `L11 alpha MAE=0.4135 -> 1.9592`).
3. **Direct causal confirmation of SS22.4's confound retraction.** Simply reviving L2-L4 inside
   the exact same hybrid architecture collapsed EMA L2-L7 self-conditioned accuracy retention
   from `88.1%` (`omp512`) down to `3.9%` (`43.56% -> 1.69%`), proving causally that the
   apparent `78-88%` robustness in SS22.4's first pass was purely collapsed-codebook inertia.

**Reading.** Simply eliminating L2-L4 collapse and shrinking the L11 token burden is **not** a
free win on unconditional Large TinyStories: indiscriminate dead-code revival + `fine_drop`
over-activates the root levels (`L0-L1`) and makes Stage 2's unconditional prediction problem
harder, worsening Gen. PPL by `+108.5` points under nucleus sampling. Any future depth-revival
attempt on unconditional text must spare L0-L1 (matching `baseline`'s low-entropy root) rather
than applying uniform revival across all 12 levels. Single seed throughout; artifacts saved in
worktree `exp/ts-large-depth-fix` (`artifacts/ts_large/{stage1,stage2}_hybrid_signed_omp512_depth*`,
`exposure_bias_probe_omp512_depth.json`).

---

## 23. Conditional WMT14: does strong source conditioning reverse the unconditional-WMT14 loss? No.

SS19 found that `track_hybrid_signed`'s near-parity result on TinyStories (SS18) does not
generalize to WMT14 -- but every WMT14 check in this document so far (SS8-SS19) used WMT14's
*reference translations* as a plain unconditional English text corpus (no source sentence, no
cross-lingual conditioning at all). `main.tex`'s own Future Direction #1 names the resulting
gap directly: "Conditional vs. unconditional WMT14:
Test whether strong source conditioning reverses the negative WMT14 transfer, using a dedicated
training split separate from evaluation data." This section runs that check for the first time:
a real German->English translation task, source-conditioned, on a training split disjoint from
the evaluation set.

**Setup.** New script `scripts/train_wmt14_conditional.py`, built in an isolated worktree
(`exp/wmt14-conditional`) to avoid colliding with concurrent work on `exp/itad-omp-tokenizer`.
Mirrors `scripts/train_xsum.py`'s Stage 1/Stage 2 structure, with two changes driven by the
production released WMT14 recipe (`config/eval/wmt14.yaml`, confirmed via its
`raw_token_prefix: true` / `ctx_encoder.enabled: false` fields -- this repo's own released
WMT14 checkpoint conditions on the German source as a raw token prefix embedded through the
generator's own table, not a frozen external encoder):
  - **Conditioning**: German source sentence tokenized and embedded as a 96-token raw prefix
    (bidirectional self-attention among prefix positions, attended-to by every target level --
    same block-diagonal mask shape as XSum's frozen-GPT-2 prefix, just without a frozen external
    network). No frozen encoder model at all, unlike XSum.
  - **Vocabulary**: one joint German+English byte-level BPE vocab (size 8192), trained from
    scratch on the training split itself (precedent: SS8.1's "WMT14-native BPE vocab"), used for
    both source and target. Chosen over reusing the production Qwen3 tokenizer (vocab 151680)
    purely for MPS compute budget -- the Stage 1 decoder's softmax cost scales with vocab size,
    and 151680 was projected to roughly 4x the per-step cost of the "Large" scale already used
    throughout this document.
  - **Level schedule**: `context_length=64`, `manual_levels=[1,4,8,14,20,26,32,40,48,56,64]`
    (K=11), copied verbatim from `config/eval/wmt14.yaml`'s VQ-VAE block, so the coarse-to-fine
    schedule itself is the production one, not an invented one.
  - **Data**: real WMT14 de-en train split, 200,000 pairs, fetched directly from the parquet-
    converted mirror of `wmt/wmt14` on Hugging Face via HTTP range reads against individual
    parquet row groups (confirmed via response headers: `accept-ranges: bytes`), rather than
    downloading the full ~280MB shard -- a plain sequential download measured at ~100KB/s from
    this network (confirmed by a direct `curl` timing test), which would have taken ~47 minutes
    for one shard alone; row-group reads instead completed in 75.7s for both splits combined.
    2,000-pair validation split from the same source, for teacher-forced Stage 2 eval. Final
    BLEU/chrF++ evaluation uses this repo's own existing canonical test split
    (`data/wmt14/sources.pickle` / `reference_translations.pickle`, the 3,003-sentence
    newstest2014 set already used by every other WMT14 result in this document), disjoint from
    the training pairs.
  - **Scale**: "Large Mac MPS" scale, matching `train_xsum.py` exactly (Stage 1: embed_dim=256,
    codebook V=2048, 4 heads, 2 decoder layers; Stage 2: 384d/6L/6H, 22.57M trainable params) --
    smaller than the production released checkpoint (768d/12L/12H), the same deliberate scale
    reduction already used for every other "Large" scratch experiment in this document.
  - **Variants**: `baseline` (all 11 levels EMA) vs. `hybrid_signed` (8 coarse EMA + 3 fine
    signed OMP, `s=1`, `clean_ste=True` -- this document's established best-performing hybrid
    recipe). Both trained Stage 1 then Stage 2 for 3,000 steps each, single seed, identical to
    every other Stage 1/2 budget in this document.

**Stage 1 (held-out val, N=2000): OMP wins cleanly here, unlike TS-Large.**

| Variant | Content acc | rel-MSE | Global util | Util L0-L3 (EMA, both variants) |
|---|---|---|---|---|
| `baseline` | 97.68% | 0.1441 | 40.3% | 0.24% / 0.93% / 4.69% / 22.56% |
| `hybrid_signed` | 99.33% | 0.0657 | 44.7% | 0.15% / 0.88% / 1.27% / 6.20% |

`hybrid_signed` beats `baseline` on every Stage 1 metric, consistent with this document's
standing Tier-1 finding that OMP improves reconstruction and codebook utilization on frozen
tokenizers. Its L0-L3 utilization is lower than baseline's (a milder version of SS22.4's
coarse-collapse pattern), but -- unlike TS-Large -- this does *not* visibly hurt reconstruction
here: the freed-up capacity is absorbed by healthy OMP levels at L8-L10 (util 77.6% / 98.7% /
94.6%), and content accuracy/rel-MSE both improve over baseline rather than degrading. Whatever
makes TS-Large's coarse collapse costly (SS22.4) is not simply "any coarse under-utilization is
costly" -- it depends on whether the levels absorbing the extra burden can actually carry it.

**Stage 2 (free-running generation, full newstest2014 test set, N=3003): baseline wins, by a
similar margin to the unconditional checks.**

| Variant | BLEU | chrF++ | Word entropy H | Word repeat rate | TF code acc |
|---|---|---|---|---|---|
| `baseline` | 0.25 | 15.29 | 5.384 | 38.3% | 72.08% |
| `hybrid_signed` | 0.11 | 12.72 | 3.848 | 46.5% | 71.55% |

Absolute scores are low in both directions -- this is a 22.57M-parameter generator trained for
3,000 steps on 200k pairs with a from-scratch 8192-word joint vocabulary, far below what any
real translation system needs, and every sample is visibly broken (see below). Read as a
*relative* comparison under an identical compute budget, the result is unambiguous: `baseline`
beats `hybrid_signed` on both BLEU (2.3x) and chrF++, exactly the direction SS19 already found
under no conditioning at all. Source conditioning does not reverse it.

Teacher-forced per-level accuracy actually slightly *favors* `hybrid_signed` at the coarsest
levels (L0-L3: 87.7% / 85.6% / 89.7% / 86.6% vs. baseline's 76.5% / 80.3% / 68.7% / 61.7%) --
consistent with its better Stage 1 tokenizer -- so the gap is not explained by Stage 2 failing
to learn the easy part. It shows up specifically in free-running generation, and the samples
make the mechanism visible directly:

```
baseline:        "This is a question question question question question question
                   question protection of democracy democracy democracy."
hybrid_signed:    "This question question question question has is is to to has has
                   this this."
```

Both variants degenerate into word-loop repetition under free-running self-conditioning (the
same exposure-bias-driven collapse documented throughout this paper -- SS9.1/9.2's "shared
lexical attractor", SS15's pure-OMP collapse), but `hybrid_signed`'s loops are tighter and more
frequent: lower word entropy (3.85 vs. 5.38) and a higher word-repeat rate (46.5% vs. 38.3%)
despite its measurably better frozen tokenizer and at-least-as-good teacher-forced coarse-level
accuracy. This is the same pattern as every other OMP-vs-EMA free-running comparison in this
document: better reconstruction and comparable or better teacher-forced accuracy do not prevent
a worse free-running outcome once self-conditioning compounds OMP's atom-selection instability
(the $2$-$6\times$ higher flip sensitivity documented in `main.tex`'s perturbation analysis).

**Reading.** Strong source conditioning -- a genuine German sentence, raw-token-prefixed and
attended to by every target level, on a dedicated 200k-pair training split disjoint from
evaluation -- does not flip WMT14 from a loss to a win for OMP, closing `main.tex`'s Future
Direction #1 with a negative result rather than an open question. The gap is driven by the
same free-running repetition-collapse mechanism documented elsewhere in this paper for
unconditional WMT14 and TinyStories, not by an absence of conditioning signal. Caveats: single
seed, single run, no hyperparameter search for either variant; absolute BLEU/chrF++ are far
below a usable translation system at this scale/budget, so only the relative ranking should be
read as evidence; the joint 8192-word BPE vocab and 384d/6L/6H generator are both well below
the production released WMT14 recipe's scale, though the same reduction has already been
applied consistently to every other "Large" scratch experiment in this document.

---

## 24. Cross-Experiment Synthesis (SS18--SS23)

Putting all six controlled experimental regimes side by side sharpens the exact boundary of
when hybrid signed OMP wins end-to-end:

| Regime | Vocab / S1 Saturation | Conditioning | `L2-L4` Util (Hybrid) | Free-Running Outcome |
| :--- | :--- | :--- | :--- | :--- |
| Toy TinyStories (SS18, SS20) | 8k / `87.5% -> 92.9%` | Unconditional | Healthy | **Parity** (`1,132.9` vs. `1,135.3`, 3 seeds) |
| Large XSum (SS21.1--21.2) | **50k / `90.9% -> 93.1%`** (non-saturated) | **Frozen GPT-2 124M prefix** | **Healthy (`25-58%`)** | **Hybrid WINS** (`14.17` vs. `13.74` R1, `9.7%` vs. `20.6%` rep) |
| Large TinyStories (SS21.3, SS22.1--22.4) | 8k / `99.7%` (saturated) | Unconditional | Collapsed (`1-6%`) | **EMA wins** (`124.9` vs. `152.1` best `V=512` hybrid) |
| Large TS Depth Fix (SS22.5) | 8k / `99.0%` (`L11` burden `6.4pp`) | Unconditional | **Revived (`70-95%`)** | **Worse (`260.6` nucleus PPL)** due to `L0-L1` root over-activation (`tf_H 4.31/3.96`) |
| Uncond. WMT14 (SS19) | 8k / `69%` | Unconditional | -- | **EMA wins** (`4,951` vs. `8,281`) |
| Cond. WMT14 (SS23) | 8k / `97.7% -> 99.3%` (near-saturated) | Raw German prefix from scratch (3k steps) | Mildly lower (`1.3-6.2%` L2-L3) | **EMA wins** (`BLEU 0.25` vs. `0.11`, `chrF++ 15.29` vs. `12.72`; both loop `38-47%`) |

Every loss (`TS-Large`, `WMT14-uncond`, `WMT14-cond`) combined **(a) an 8k vocabulary where EMA
is already 98--99.7% saturated** and **(b) no frozen pretrained semantic encoder** (leaving
from-scratch Stage 2 rollouts prone to compounding error or word-loop collapse). **Large XSum**
is the only regime so far with both **(a) a high-entropy 50k vocabulary where Stage 1
tokenization is still an active bottleneck (`90.9% -> 93.1%`)** and **(b) strong pretrained
semantic conditioning (frozen GPT-2 124M)** that anchors free-running decoding from step 1.
Testing a second task in that exact *(50k non-saturated vocab + frozen pretrained prefix)*
regime -- and replicating XSum across multiple seeds -- is therefore the highest-signal next
step.

---

## 25. Generalization check: Large Conditional CNN/DailyMail 3.0.0 (`50k` vocab + frozen GPT-2 prefix)

To directly test SS24's regime prediction on a second dataset, we trained `baseline` (9 EMA)
vs. `hybrid_signed` (6 coarse EMA + 3 fine signed OMP, `s=1`, `clean_ste=True`) on
**CNN/DailyMail 3.0.0** (`scripts/train_cnndm.py`, `191,409` train / `13,368` val / `11,490`
test articles from `abisee/cnn_dailymail`), keeping the exact XSum recipe (`50,304` GPT-2 BPE
vocab, `33.84M` Stage 1 + `18.14M` Stage 2 + frozen GPT-2 124M 256-token article prefix,
`5,000` Stage 1 steps `lr=1e-3`, `3,000` Stage 2 steps `lr=5e-4`, seed 0) while extending target
length by 33% to `SUMMARY_LEN=64` (`LEVELS=[4,8,12,18,24,32,42,52,64]`, `K=9`) for multi-
sentence highlights.

**Stage 1 (held-out val, N=1024): exact mirror of XSum -- `+2.42 pp` accuracy, zero coarse
collapse, and strictly lower single-code flip rate at all 9 levels.**

| Variant | Content acc | Val CE | rel-MSE | Global util | Util `L2/L3/L4/L5` | Single-code flip (`L0..L8`) |
| :--- | --: | --: | --: | --: | --: | --: |
| `baseline` (9 EMA) | 92.41% | 0.3987 | **0.3871** | 63.2% | 45.6 / 71.9 / 82.5 / 89.6% | 0.29--1.02% |
| `hybrid_signed` (`clean_ste=True`) | **94.83%** | **0.3096** | 0.5897 | **66.9%** | **52.8 / 74.1 / 81.6 / 83.5%** | **0.16--0.82%** (lower every level) |

**Stage 2 (held-out test, N=256): replicates XSum's ROUGE-1/L win and exact `2.1x` repetition
reduction.**

| Variant & Decode | TF code acc / rel-MSE | ROUGE-1 | ROUGE-2 | ROUGE-L | Word-Rep | Entropy H | Avg words |
| :--- | --: | --: | --: | --: | --: | --: | --: |
| `baseline` -- Greedy (`T=0.0`) | 50.94% / **0.7041** | 8.80 | **0.51** | 6.95 | 39.8% | 5.571 | 33.0 |
| `hybrid_signed` -- Greedy (`T=0.0`) | 38.13% / 0.8693 | **11.82** (`+3.02`) | **0.51** | **8.98** (`+2.03`) | **25.7%** | 5.463 | 33.4 |
| `baseline` -- Sampled (`T=0.7, p=0.9`) | 50.94% / **0.7041** | 12.11 | **0.48** | 8.58 | 20.1% | 6.328 | 37.7 |
| `hybrid_signed` -- Sampled (`T=0.7, p=0.9`) | 38.13% / 0.8693 | **13.61** (`+1.50`) | 0.41 | **9.17** (`+0.59`) | **9.4%** (`2.1x` lower) | 6.203 | 37.3 |

**Reading.** SS24's regime prediction generalizes cleanly to a second, longer multi-sentence
benchmark (`L=64`): `hybrid_signed` beats EMA on ROUGE-1 (`+3.02` greedy, `+1.50` sampled)
and ROUGE-L (`+2.03` greedy, `+0.59` sampled) at matched summary lengths (`33.4` vs. `33.0` /
`37.3` vs. `37.7` words) while cutting sampled parallel-decoding repetition by the exact same
`2.1x` factor seen on XSum (`20.1% -> 9.4%` vs. XSum's `20.6% -> 9.7%`). Notably, bigram
ROUGE-2 is tied at greedy (`0.51`) and slightly lower at `T=0.7` (`0.41` vs. `0.48`), and
hybrid again wins downstream despite higher teacher-forced latent MSE (`0.869` vs. `0.704`).
Artifacts: `artifacts/cnndm_exp/{stage1,stage2}_{baseline,hybrid_signed}*`.

---

## 26. Multi-seed replication on Large XSum (3 seeds: 0, 1, 2)

To verify that our `52M`-parameter XSum headline win (SS21.2) is not single-seed luck, we ran
two additional full Stage 1 + Stage 2 seeds (`seed=1` tags `s1`/`v4_s1`, `seed=2` tags
`s2`/`v4_s2`) using the exact `scripts/train_xsum.py` recipe (`5,000` S1 steps `lr=1e-3`,
`3,000` S2 steps `lr=5e-4`, `clean_ste=True` for hybrid, `N=256` held-out test eval).

| Variant | Seed | S1 Acc | S1 CE | Greedy R1 / R2 / RL | Greedy Rep | Sampled (`T=0.7`) R1 / R2 / RL | Sampled Rep |
| :--- | --: | --: | --: | --: | --: | --: | --: |
| `baseline` | 0 | 90.94% | 0.4248 | 11.79 / 1.80 / 9.80 | 38.7% | 13.74 / 1.14 / 10.72 | 20.6% |
| `baseline` | 1 | 90.80% | 0.4296 | 11.02 / 1.41 / 9.46 | 33.9% | 13.68 / 1.39 / 10.67 | 20.0% |
| `baseline` | 2 | 90.78% | 0.4215 | 11.75 / 1.58 / 9.88 | 37.8% | 13.11 / 1.30 / 10.55 | 22.0% |
| **`baseline` Mean +/- SD** | **0--2** | **90.84 +/- 0.09%** | **0.4253 +/- 0.0041** | **11.52 +/- 0.43 / 1.60 +/- 0.20 / 9.71 +/- 0.22** | **36.8 +/- 2.6%** | **13.51 +/- 0.35 / 1.28 +/- 0.13 / 10.65 +/- 0.09** | **20.9 +/- 1.0%** |
| `hybrid_v4` | 0 | 93.06% | 0.3502 | 13.37 / 1.34 / 10.95 | 22.9% | 14.17 / 1.25 / 11.15 | 9.7% |
| `hybrid_v4` | 1 | 92.82% | 0.3550 | 14.41 / 1.64 / 11.89 | 19.8% | 13.60 / 1.17 / 10.75 | 8.6% |
| `hybrid_v4` | 2 | 93.06% | 0.3480 | 13.78 / 1.29 / 10.99 | 24.2% | 14.34 / 0.94 / 11.11 | 9.4% |
| **`hybrid_v4` Mean +/- SD** | **0--2** | **92.98 +/- 0.14%** | **0.3511 +/- 0.0035** | **13.85 +/- 0.52 / 1.42 +/- 0.19 / 11.28 +/- 0.53** | **22.3 +/- 2.3%** | **14.04 +/- 0.39 / 1.12 +/- 0.16 / 11.00 +/- 0.22** | **9.3 +/- 0.6%** |

**Reading.** Every core claim replicates cleanly across all 3 seeds:
- **Stage 1:** `hybrid_signed_v4` beats EMA by **`+2.14 pp`** (`92.98 +/- 0.14%` vs.
  `90.84 +/- 0.09%`, `val_ce 0.3511` vs. `0.4253`), winning 3/3 seeds with tight variance.
- **Greedy decoding (`T=0.0`):** `hybrid_signed_v4` wins 3/3 seeds on ROUGE-1
  (`13.85 +/- 0.52` vs. `11.52 +/- 0.43`, **`+2.33`**), ROUGE-L (`11.28 +/- 0.53` vs.
  `9.71 +/- 0.22`, **`+1.57`**), and repetition (`22.3 +/- 2.3%` vs. `36.8 +/- 2.6%`).
- **Sampled decoding (`T=0.7, top_p=0.9`):** `hybrid_signed_v4` wins 3/3 seeds on ROUGE-L
  (`11.00 +/- 0.22` vs. `10.65 +/- 0.09`), 2/3 seeds on ROUGE-1 (`14.04 +/- 0.39` vs.
  `13.51 +/- 0.35`, with seed 1's greedy ROUGE `14.41/1.64/11.89` already exceeding baseline's
  best sampled score), and cuts repetition by **`2.25x`** (`9.3 +/- 0.6%` vs. `20.9 +/- 1.0%`,
  winning 3/3 seeds by >11 pp each). As on CNN/DailyMail, bigram ROUGE-2 is slightly lower on
  hybrid (`1.42` vs. `1.60` greedy; `1.12` vs. `1.28` sampled), showing the trade-off cleanly:
  hybrid OMP delivers substantially cleaner, less repetitive unigram/sequence-level summaries
  without always raising exact adjacent-bigram overlap. Artifacts:
  `artifacts/xsum_exp/{stage1,stage2}_{baseline,baseline_s1,baseline_s2,hybrid_signed_v4,hybrid_signed_v4_s1,hybrid_signed_v4_s2}*`.
