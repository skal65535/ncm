# BIBLIOGRAPHY.md — Literature Scan: Recent Work Adjacent to This Paper's Tracks

> Quick-scan pass (standard web search, not a deep read of every paper) checking whether
> the mechanisms this repo is testing (Track A's multi-atom OMP, Track B's EMA/gain-shape/
> spherical ablations, and the paper's own teacher-forced-vs-free-running finding) have
> already been explored elsewhere. `main.tex` currently has **no Related Work section** —
> it cites only the base NCM paper (`kumbong2026ncm`) plus classical references (RVQ/
> SoundStream, ITAD, OMP, and the eval datasets). This file is a first pass toward filling
> that gap, not a final bibliography — citations below should be verified against the full
> paper text before going into `main.tex`.

## 1. Modern alternatives to EMA/gradient-trained codebooks

- **Finite Scalar Quantization (FSQ)** — Mentzer et al., 2023, [arXiv:2309.15505](https://arxiv.org/pdf/2309.15505). Replaces the codebook entirely: projects to a handful of dimensions, bounds and rounds each one. No lookup table, no EMA, no commitment loss, no codebook collapse by construction.
- **Lookup-Free Quantization (LFQ)** — Yu et al., 2024 (used in MAGVIT-v2). Codebook-free; each latent dimension is quantized independently to `{-1, 1}`. A late-2025 analysis ([arXiv:2512.14697](https://arxiv.org/html/2512.14697v1)) ties lattice-code geometry to why LFQ variants like BSQ need auxiliary loss terms to train stably.
- **Rotation-trick STE** — Fifty et al., ICLR 2025, [arXiv:2410.06424](https://arxiv.org/pdf/2410.06424). Already referenced by name in `RESULT3.md`'s B2 plan ("Rotation-Trick STE (Fifty et al. 2024)") — this confirms the citation is real and gives the mechanism precisely: instead of the standard STE (which applies the *same* gradient update to every point in a codebook region), it rotates+rescales the gradient so the angle between `q` and its gradient matches the angle between `e` and its gradient. Reports codebook usage rising from 2% to 9% and large FID gains on VQGAN/ImageNet.
- **SimVQ** — Zhu et al., 2024, [arXiv:2411.02038](https://arxiv.org/html/2411.02038v1). Attributes codebook collapse to the *disjoint optimization* problem (only the nearest code gets gradient each step) and fixes it by reparameterizing the whole codebook through one learnable linear basis, so every code gets gradient on every step.

**Implication:** none of these are what Track B is testing (we're deliberately staying inside the EMA/gradient-trained-dictionary dichotomy to isolate *which* of OMP's three ingredients matters), but FSQ/LFQ are relevant as "a third option neither EMA nor OMP" worth a sentence in Related Work, and the rotation trick is a concrete, well-specified alternative to the `clean_ste`/per-level-STE machinery already in `models/quant.py` — worth trying as a literal B2 variant (gradient-trained + Euclidean selection, no gain) if Track B gets there, since it's designed for exactly the STE-stability problem this paper's own §9-15 diagnoses independently in a different quantizer family.

## 2. Gain-shape vector quantization (directly maps onto Track B's B1/B4)

Gain-shape VQ (decompose a vector into a scalar gain and a unit-norm shape, quantize each separately) is a **classical speech-coding technique** (Sabin & Gray, 1984-era CELP literature) that several 2025-2026 papers have independently revived for neural models:

- **"The Equalizer: Introducing Shape-Gain Decomposition in Neural Audio Codecs"**, [arXiv:2602.15491](https://arxiv.org/html/2602.15491v1). Splits the signal into gain + normalized shape *before* the encoder; shape goes through the neural codec, gain is scalar-quantized separately. Explicitly notes that SoundStream, EnCodec, and DAC have *not* used this decomposition — i.e. as of this paper, it's a novel-ish contribution even in audio codecs, the exact lineage NCM's Stage 1 architecturally descends from (`zeghidour2021soundstream` is already cited in `main.tex`).
- **GSRQ: Gain-Shape Residual Quantization for Sub-1-bit KV Cache**, Kim et al., ICML 2026, [arXiv:2607.01065](https://arxiv.org/pdf/2607.01065). The closest analog to Track B found in this scan: a **residual quantization** pipeline (same architectural family as NCM's Stage 1) built on "Gain-Shape K-means" (GSKM). Their motivating argument: plain Euclidean K-means/EMA centroid-averaging in high dimensions causes *centroid shrinkage*, which weakens directional alignment — decoupling gain from shape fixes this directly in the clustering update itself, not just at lookup time. Reports large gains over Euclidean-centroid RQ baselines on LLaMA-3-8B KV-cache compression.
- **SQuAT: Spherical Lattice Vector Quantization-Aware Training**, [arXiv:2610.31412](https://arxiv.org/pdf/2610.31412). General rationale for spherical/gain-shape geometry: most representational budget should go to direction, gain needs few bits — and it studies how STE updates interact with shape-gain geometry specifically, which is exactly the STE-design question Track B's B1/B4 sidestepped by keeping the gain EMA-estimated rather than backprop-trained.
- A CSI-feedback VQ-VAE paper (found via the same search, not independently verified) quantizes magnitude with a non-uniform scalar codebook and direction with a trainable Grassmannian codebook under a unit-norm constraint — another independent instance of the same gain/shape split showing up once people look at it.

**Implication — this is the single most important finding of the scan.** Track B's B4 (`ema_gain`, RESULT3.md SSB) is, in essence, re-deriving gain-shape VQ from first principles, and GSRQ's own motivation (Euclidean averaging causes centroid shrinkage that hurts directional alignment) is a plausible mechanistic explanation for *why* B4 improved Stage 1 reconstruction over plain EMA baseline (91.58% vs 90.94% content-acc) and had the best rel_mse of the three variants tested. But **our B4 result diverges sharply from GSRQ/Equalizer/SQuAT's framing**: those papers apply gain-shape decomposition to *static* reconstruction/compression tasks (KV cache, audio codec bitrate) where there is no autoregressive free-running rollout to destabilize. We found B4 produces the *worst* free-running ROUGE and repetition of all variants tested despite the best teacher-forced numbers — a failure mode that is invisible in a one-shot compression benchmark but dominant in sequential generation. This is a genuinely citable point of contrast for the paper's Related Work / Discussion: gain-shape decomposition helping static reconstruction is already established; gain-shape decomposition *destabilizing autoregressive free-running generation specifically* appears to be new.

## 3. Coarse-to-fine / next-scale autoregressive generation (VAR and relatives)

- **VAR (Visual Autoregressive Modeling)** — Tian et al., NeurIPS 2024 oral, [arXiv:2404.02905](https://arxiv.org/pdf/2404.02905). The closest architectural cousin to NCM found in this scan: reframes autoregressive image generation as coarse-to-fine "next-scale prediction" instead of raster-scan next-token prediction, using a **multi-scale residual quantization scheme with a single codebook shared across all K scales** (confirmed: each scale downsamples/quantizes the running residual, nearest-code lookup by L2/argmin — standard Euclidean 1-NN, same baseline mechanism NCM uses per-level, except VAR shares one codebook across scales where NCM uses separate per-level codebooks). Scaling laws and inference speed results mirror the kind of claims NCM itself makes for text.
- Could not confirm from search alone whether VAR's codebook update is EMA or gradient-trained, or whether it encounters a coarse-level collapse / selection-flip-sensitivity issue analogous to what this paper documents — would need to read the paper's tokenizer section directly to settle this (flagged as a gap, not resolved in this quick-scan pass).
- Several follow-ups surfaced (SAR3D, FlexVAR, CSD-VAR, HSI-VAR) extending the next-scale-prediction idea to 3D objects, flexible scales, style decomposition, and hyperspectral images — confirms this is an active, fast-moving architecture family worth situating NCM's text-domain work against.

**Implication:** worth a sentence in Related Work positioning NCM as the text-domain analog of the VAR coarse-to-fine family, and worth a follow-up (not done in this quick scan) reading VAR's tokenizer section directly to check whether their shared-codebook, Euclidean-1-NN design has published ablations on OMP-like sparse coding or gain-shape alternatives — if VAR's own team tried and abandoned something similar, that's a directly relevant negative result to cite.

## 4. Exposure bias / teacher-forced-vs-free-running gap in discrete-token & next-scale generative models

This is the most directly relevant thread to the paper's **central empirical finding** (OMP/hybrid variants win decisively under teacher forcing, lose under free-running generation) — and it turns out to be an actively-studied problem in the *image* next-scale-generation literature specifically, not just classical NLP exposure bias:

- **SAR (Stagger-Scale Rollout)**, [arXiv:2512.06421](https://arxiv.org/pdf/2512.06421). States plainly that next-scale image models suffer from exposure bias because training conditions on ground-truth early-scale latents while inference conditions on the model's own predictions — the *exact* mechanism this paper's §9-15 and the WMT14/XSum Track B experiments keep re-discovering independently in the text/NCM setting. Their fix (Stagger-Scale Rollout + a Contrastive Student-Forcing Loss) runs student rollouts during training, in the scheduled-sampling lineage.
- **REAR**, [arXiv:2510.04450](https://arxiv.org/pdf/2510.04450). Argues the visual *tokenizer* amplifies exposure bias by spreading token-level errors into pixel space — a close parallel to this paper's own finding that a quantizer's teacher-forced reconstruction quality does not predict its free-running generation stability (and, per Track B's B4 result, can actively anti-predict it).
- **VPG (Visual Prefix Guidance)**, [arXiv:2605.30317](https://arxiv.org/pdf/2605.30317). Same train-test mismatch, remedy is mixing model-generated prefixes into training (closer to classical scheduled sampling).
- **Self-Forcing** ([arXiv:2506.08009](https://arxiv.org/pdf/2506.08009v1.pdf)) and **Rolling Forcing** ([arXiv:2509.25161](https://arxiv.org/pdf/2509.25161)) — video-diffusion analogs; Rolling Forcing specifically notes error accumulation persists beyond the trained window even after exposure bias is reduced, a caution for any fix NCM tries.
- Could not find a discrete-token *audio* paper studying this exact gap (OmniForcing uses a continuous-diffusion audio branch, not discrete tokens) — flagged as an open gap, not a finding.

**Implication:** this is the strongest Related Work material found in the scan. The paper's central phenomenon (reconstruction/teacher-forced gains failing to transfer to free-running generation) is not NCM-specific or even text-specific — it has an actively-studied name and multiple proposed fixes in the adjacent next-scale image-generation literature (scheduled-sampling-style student rollouts). Citing SAR/REAR directly strengthens the paper's framing *and* suggests a concrete next experiment: does a Stagger-Scale-Rollout-style training fix (rather than this paper's own signed-selection + decoupled-STE + level-placement fix) also close NCM's teacher-forced/free-running gap for the hybrid OMP variants, and if so, is it complementary to or redundant with the fix already found here?

## 5. Codebook collapse & dead-code revival (comparison point for `restart_threshold`/`fine_drop`)

- **CVQ-VAE** (Zheng & Vedaldi), [arXiv:2307.15139](https://arxiv.org/abs/2307.15139?context=cs). Resets dead codes using encoder-feature anchors rather than random residuals; reports 100% codebook utilization on CIFAR10 vs. ~10% for vanilla VQ-VAE.
- **SimVQ** (see thread 1) attributes collapse to disjoint optimization specifically, fixed structurally rather than via revival.
- Token-collapse vs. embedding-collapse distinction (Zhao et al., [arXiv:2411.16550](https://arxiv.org/html/2411.16550v1)): untrained-encoder initialization is specifically implicated in token collapse, which is a different failure mode from embedding collapse.
- A 2026 revival-strategy paper ([arXiv:2601.22244](https://arxiv.org/pdf/2601.22244)) reports periodic resets + tuned codebook size/dim substantially reduce collapse, and explicitly credits EMA updates with generally better stability/usage than gradient-trained alternatives — a useful general-literature data point *for* this paper's own finding that EMA is a strong, hard-to-beat baseline once a pretrained encoder isn't anchoring the rollout.
- **NSVQ** ([arXiv:2606.11363](https://arxiv.org/pdf/2606.11363)) replaces encoder-drift with a noise-substitution estimator instead of STE, applied selectively in an early training stage.

**Implication:** this repo's own `restart_threshold` (random-residual revival) and `fine_drop` (train-only prefix truncation) mechanisms are reasonable, literature-consistent choices but not state-of-the-art — CVQ-VAE's anchor-based revival and SimVQ's structural reparameterization are both candidates worth a citation as "alternatives we didn't try" in Future Work, and the 2026 revival paper's explicit "EMA is generally more stable" framing is a useful outside confirmation of this paper's own EMA-favoring results.

## 6. Benchmark state-of-the-art, regardless of technique (honest absolute-scale comparison)

The threads above compare *techniques*. This section compares *benchmark numbers* — what the
best published systems score on the same datasets this paper uses, independent of what
architecture gets there — so the paper can honestly state where its own numbers sit on an
absolute scale. This paper's own numbers come from from-scratch-trained 13-52M-parameter
models built for *relative, controlled* comparisons between quantizer variants, not for
chasing a leaderboard; the point of this section is transparency, not a claim of
competitiveness.

- **XSum (ROUGE-1/2/L).** PEGASUS (Zhang et al., 2019/2020) — verified from the original
  paper's released-checkpoint README via its HuggingFace model card: **45.20/22.06/36.99**
  (C4 pretraining), **47.21/24.56/39.25** (HugeNews pretraining), **47.60/24.83/39.64**
  (Mixed & Stochastic). This paper's own locked 3-seed `hybrid_signed_v4` greedy result is
  **13.85/1.42/11.28** — roughly **3.4x lower on R1, 17x lower on R2, 3.5x lower on RL**.
  Search could not confirm a clean 2024-2025 LLM-based XSum ROUGE record (gap, not a
  finding) — but multiple sources agree that zero-shot LLM summaries often score *worse*
  than fine-tuned PEGASUS/BART on ROUGE specifically, even when judged better by humans, so
  "SOTA ROUGE" and "best actual summarization" have diverged since the LLM era began — worth
  stating explicitly if this comparison goes into the paper, so the PEGASUS numbers aren't
  mistaken for "what the best models do today."
- **CNN/DailyMail (ROUGE-1/2/L).** BRIO (Liu et al., 2022, arXiv:2203.16804) leads a
  third-party tracker (Codesota) at **47.78/23.55/44.57**; PEGASUS-Large (2019) scores
  **44.17** ROUGE-1. That same tracker states ROUGE-based evaluation on this dataset has
  seen **no significant improvement since 2022** and recommends LLM-as-judge or factual-
  consistency metrics instead — i.e. the field itself has stopped treating ROUGE-on-CNN/DM
  as a meaningful target. This paper's own locked `hybrid_signed` greedy result is
  **11.82/0.51/8.98** — roughly **4x lower on R1, 46x lower on R2, 5x lower on RL** than BRIO.
- **WMT14 De→En (BLEU).** Could not confirm a precise De→En BLEU figure via search — results
  kept returning the En→De direction instead (original Transformer-big: **28.4** BLEU
  En→De, a later "Transformer++" variant claims **32.1**). De→En is conventionally reported
  as somewhat higher than En→De in the NMT literature, but that specific number is
  **unverified here and should not be cited without checking a primary source** (e.g. the
  original Vaswani et al. 2017 table, or a SacreBLEU-signed leaderboard entry) — flagged as
  a gap, not stated as fact. Whatever the exact modern number is, this paper's own
  Conditional WMT14 De→En BLEU (`baseline` 0.25, `hybrid_signed` 0.11 — see `AGENT_A.md` in
  the `exp/wmt14-conditional` worktree) is near-zero by construction: an 8k-vocabulary,
  200k-pair, from-scratch toy run explicitly built to test a relative EMA-vs-OMP question,
  not a translation system. The absolute gap to any real NMT system is enormous regardless
  of the exact SOTA figure, and the paper's own caveats already say as much.
- **TinyStories.** No standard numeric leaderboard exists for this dataset — the original
  paper's own evaluation protocol is GPT-4-based qualitative grading (grammar, creativity,
  consistency, assigned age-group), not perplexity or another metric directly comparable
  across papers. This paper's TinyStories perplexity numbers are therefore only meaningful
  as *internal* relative comparisons between quantizer variants (which is exactly how they're
  used throughout `RESULT.md`/`RESULT2.md`) — there is no external "SOTA perplexity" to
  compare against, and claiming one would be the wrong framing for this specific dataset.

**Bottom line for the paper:** every benchmark used here sits several-fold below the best
published absolute numbers, which is expected and fine given the explicit from-scratch,
small-scale, controlled-ablation framing already stated throughout `RESULT.md`/`RESULT2.md`/
`RESULT3.md` and `main.tex`'s own caveats — but the paper should say this plainly in Related
Work or a scope/limitations note (e.g. "all comparisons in this paper are relative, between
quantizer variants trained identically from scratch at 13-52M scale; absolute ROUGE/BLEU
numbers are 3-45x below published SOTA systems and are not meant to be compared against them")
rather than leaving a reader to wonder why the ROUGE/BLEU numbers look low. The one open
item before writing that sentence is pinning down a verified WMT14 De→En BLEU figure.

## Summary: what this changes about the paper's framing

1. **Add a Related Work section** (currently absent) citing at minimum: FSQ/LFQ (thread 1, as the "neither EMA nor OMP" alternative), the rotation trick (already informally cited in RESULT3.md), gain-shape VQ's classical lineage + Equalizer/GSRQ/SQuAT (thread 2), VAR (thread 3, as the architectural cousin), and SAR/REAR (thread 4, as the direct prior-art for the teacher-forced/free-running gap).
2. **Track B's B4 finding is more interesting in light of GSRQ/Equalizer**, not less: gain-shape decomposition is independently proven to help in *static* compression settings, which sharpens (rather than undermines) the claim that its failure here is specifically about autoregressive free-running instability, not about the gain-shape mechanism being generally weak.
3. **SAR/REAR give a concrete, citable prior-art frame** for the paper's central phenomenon, and suggest a genuinely new follow-up experiment (does a scheduled-sampling/student-rollout style fix, borrowed from the next-scale image literature, also fix NCM's gap, and how does it compare to/combine with the existing signed-selection + decoupled-STE fix).
4. No prior work found that runs OMP/sparse-coding-based residual quantization in this exact (EMA vs. gradient-trained dictionary) ablation frame for *text* generation — the core comparison in this paper and in Track A/B appears to still be novel, which is good news for the paper's contribution claim.
5. **Add an explicit scope/limitations sentence stating the absolute-scale gap to published benchmark SOTA** (thread 6): every dataset used here (XSum, CNN/DailyMail, WMT14) has published results several-fold above this paper's own numbers, which is expected given the from-scratch, 13-52M-scale, controlled-ablation design, but should be said plainly rather than left for a reader to wonder about. One number is still unverified (WMT14 De→En BLEU) and needs a primary-source check before any specific figure goes into the paper.

*Caveat: this was a quick scan (one round of standard web searches per thread, no full paper reads beyond abstracts/excerpts returned by search). Treat every claim above as a lead to verify against the actual paper text before it goes into `main.tex`'s citations.*

---

## 7. Second pass (December 2026): does anything confirm or beat this paper's results?

This pass is scoped tighter than threads 1-6: not "what's adjacent" but specifically (a) has anyone
already found OMP's abs-value/signed-correlation selection-flip issue, (b) has anyone already beaten
this paper's multi-atom depth-cut / Pareto-dominance result for coarse-to-fine *text* generation, and
(c) has the base NCM paper (`kumbong2026ncm`, arXiv:2610.14162, posted 2026-10-09) picked up any citing
follow-up work yet.

**(c) No citations found yet.** Still only one version (v1) on arXiv as of late November 2026, and no
citing paper surfaced in search (Semantic Scholar/Google Scholar would be the authoritative check, but
neither is reachable via plain web search). Unsurprising given the paper is ~2 months old — but it also
means no one has yet built on NCM with sparse coding, multi-atom prediction, or otherwise. The novelty
claim from thread 6's summary (point 4) still holds.

**(a) No direct hit on the signed-vs-abs-value OMP selection-flip mechanism.** Searches for "signed
correlation selection instability," "codebook flip under noise," and "dictionary coherence threshold
neural codebook" return only classical sparse-recovery theory (coherence/RIP bounds for OMP recovery
guarantees, e.g. Tropp's coherence critique, cumulative-coherence bounds) predating any neural
application, plus unrelated speech-codec patents. Nobody appears to have diagnosed this exact failure
mode (an atom and its negation tying under `abs()` correlation, causing selection to flip under tiny
input noise) in a *learned, gradient-trained* dictionary before. This paper's $\tau{=}0.60$
coherence-capping trick for stabilizing multi-atom OMP also appears to be a first application of the
classical coherence bound to a gradient-trained neural dictionary, not previously published, though the
bound itself is decades old (worth citing Tropp/Mallat as the origin of the coherence concept itself,
distinct from claiming novelty on the bound).

However, two 2026 papers independently confirm the *broader* theme that entangled/leaked gradient
signals destabilize VQ training, via different mechanisms than this paper's decoupled STE:
- **StableVQ** (Tang et al., NeurIPS 2026, [arXiv:2609.26774](https://arxiv.org/pdf/2609.26774)) argues
  VQ training instability comes from *entanglement* between encoder-decoder and codebook optimization,
  and fixes it with a "Dynamic STE," a "Region VQ Loss," and a **decoupled learning-rate schedule**
  for encoder-decoder vs. codebook. The framing ("decoupling the two optimization paths fixes
  instability") is a close conceptual parallel to this paper's own diagnosis (Section 4.4: an
  undetached `z_rest` let the codebook-MSE loss leak an unintended gradient into the encoder) --
  independent confirmation from a different modality (ImageNet reconstruction, not text generation)
  that "decoupling" is the right class of fix for this family of bug, via a different decoupling axis
  (learning-rate schedules, not gradient-detachment points).
- **VP-VAE** (Zhai et al., Feb 2026, [arXiv:2602.17133](https://arxiv.org/html/2602.17133v1)) sidesteps
  the issue differently: no codebook exists during training at all (quantization is modeled as a
  learned perturbation the decoder is trained to tolerate, codebook built post-hoc). Not directly
  comparable, but further evidence 2026's VQ-stability literature is converging on "don't let codebook
  and encoder gradients fight," independent of this paper's own route to the same conclusion.

**(b) Nothing found that beats or replicates the multi-atom depth-cut result.** Two 2026 papers attack a
similar-sounding problem (fewer sequential decoding steps over a residual-quantized hierarchy) via
unrelated mechanisms:
- **RQ-MoE** (ICML 2026, [arXiv:2605.14359](https://arxiv.org/pdf/2605.14359)) reports 6-14x faster
  decoding over prior RVQ methods by making codebooks *input-dependent* via a mixture-of-experts layer,
  not by reducing hierarchy depth through sparse multi-atom coding. Applied to general vector
  compression/retrieval, not autoregressive text generation -- an orthogonal lever (dynamic codebook
  selection vs. this paper's static coherence-bounded multi-atom dictionary) worth a sentence in Future
  Work as a combinable idea (could RQ-MoE's input-dependent codebooks compound with multi-atom OMP's
  depth cut?), not a competing result.
- Searches for OMP or general sparse-code ablations inside the VAR (Visual Autoregressive, next-scale
  prediction) family -- including its 2026 derivatives FVAR and SparVAR -- again found nothing (same gap
  flagged in thread 3): FVAR's "sparse" codebook is just a smaller auxiliary codebook, not an OMP-style
  multi-atom combination, and SparVAR's sparsity is in attention patterns, not latent codes.
- No 2026 non-autoregressive/parallel-decoding paper was found reporting XSum *and* CNN/DailyMail ROUGE
  at a scale comparable to this paper's 19-54M-parameter models with a discrete coarse-to-fine tokenizer
  (Set Diffusion, arXiv:2607.01775, is the closest 2026 hit but evaluates CNN/DailyMail only, with no
  XSum numbers surfaced, and uses a diffusion-style ordering rather than NCM's residual-quantized
  hierarchy).

**Bottom line for this pass:** the paper's two most distinctive claims -- the signed-selection
flip diagnosis for learned multi-atom OMP dictionaries, and the Pareto-dominant depth cut from
coherence-bounded multi-atom coding in a coarse-to-fine *text* generator -- still appear to be
unconfirmed and unbeaten in the published literature as of this scan. The closest material is
StableVQ's independent, differently-mechanized confirmation that decoupling entangled gradient paths
fixes VQ training instability generally, which is worth a citation in Related Work as outside support
for the paper's own diagnosis, framed as independent convergence rather than prior art the paper
failed to credit.

*Caveat: same quick-scan standard as threads 1-6 above -- one or two search rounds per question, no
full paper reads, no Semantic Scholar/Google Scholar citation-graph access (not reachable via plain web
search). A literature claim this specific ("nobody has found X") is inherently hard to fully confirm by
search alone; treat the "nothing found" results as leads that stayed cold under this search budget, not
as a proof of absence.*
