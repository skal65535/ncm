# RESULT3.md — Phase 3: Multi-Atom OMP ($s > 1$), Stronger Simple EMA, and Benchmark Expansion

> **Prior work log:** See [`RESULT2.md`](RESULT2.md) (and [`RESULT.md`](RESULT.md)) for the full history of Phases 1–26: ITAD/OMP failure diagnostics, perturbation flip-rate analysis, signed fine-level hybrid OMP ($s=1$, `clean_ste=True`), TinyStories (2.7M & 23.7M), Conditional WMT14 (raw 8k prefix), CNN/DailyMail (`L=64`), and 3-seed Large XSum (`L=48`).
>
> **Starting checkpoint:** branch `exp/itad-omp-tokenizer`, commit `8476a61` (corresponding paper draft in [`main.tex`](main.tex) / [`main.pdf`](main.pdf)).

---

## 0. Strategic Motivation & Track Assignment

Our Phase 1–26 results established a sharp empirical boundary:
- **ITAD** adds Householder aligners and mandatory inverse-rotation bookkeeping in Stage 2 for zero free-running gain. **Decision: ITAD is formally retired** as a documented negative result.
- **General multi-atom ($s > 1$) and all-level OMP** degraded free-running rollouts in our initial tests, leaving only **$s = 1$ signed fine-level hybrid OMP (`clean_ste=True`)** beating EMA end-to-end — and only on unsaturated 50k-vocab conditional tasks anchored by a frozen pretrained encoder (XSum 3-seed, CNN/DailyMail).
- At $s = 1$, OMP reduces to a single cosine dot product plus a scalar amplitude $\alpha$ (no Cholesky solve). That raises two honest scientific questions we must resolve before expanding benchmarks:
  1. **Track A (Agent 1 — primary agent here):** Can we make **genuine multi-atom ($s > 1$) OMP** work end-to-end in the winning regime — beating $s=1$ on quality (especially closing the bigram ROUGE-2 gap) and/or cutting parallel decoding depth $K$ for a real speed–quality win?
  2. **Track B (Agent 2 — peer agent):** Using everything we learned (unit-sphere geometry, decoupled STE, gain-shape separation, root-sparing dead-code revival, tapered codebook sizes), can we make **"simple" EMA** beat the original EMA baseline — and match or beat $s=1$ hybrid OMP without OMP at all?
  3. **Track C (Deferred until A & B report back; dataset collection may run in background):** Stress-test the winning quantizers from Tracks A & B on new domains, causal regime flips, longer targets ($L = 128$), larger Stage 2 models, and richer generation metrics.

### Coordination & Conflict-Free Working Rules
- **Baseline lock:** Both Track A and Track B evaluate first on **Large XSum** using the exact Stage 1 / Stage 2 protocol in `scripts/train_xsum.py` (`50,304` GPT-2 BPE vocab, `SUMMARY_LEN=48`, `PREFIX_LEN=256` frozen GPT-2 124M, `S1_EMBED_DIM=256`, `S1_CODEBOOK_V=2048`, `5,000` S1 steps `lr=1e-3`, `3,000` S2 steps `lr=5e-4`, `N=256` held-out test ROUGE eval, `seed=0` for screening, seeds `0–2` for winners).
- **Separate branches & artifact directories:**
  - **Track A (Agent 1):** works on `exp/itad-omp-tokenizer` (or `exp/track-a-omp-s2`), writes artifacts to `artifacts/track_a_omp_s2/`, and logs results in **Section A** below.
  - **Track B (Agent 2):** works on its own branch/worktree (e.g., `exp/track-b-ema-upgrades`), writes artifacts to `artifacts/track_b_ema/`, and writes its findings to `TRACK_B.md` (to be merged cleanly into **Section B** below, avoiding concurrent edits to `RESULT3.md` and `models/quant.py`).
- **Shared evaluation hygiene:** Report Stage 1 content accuracy, val CE, rel-MSE, per-level codebook utilization (`L0–L8`), and single-code perturbation flip rate (`eps=0.05`); report Stage 2 TF code accuracy, rel-MSE, Greedy (`T=0.0`) and Sampled (`T=0.7, top_p=0.9`) ROUGE-1/2/L, word-repetition rate, entropy $H$, average summary length, and qualitative samples.

---

## 1. Locked Reference Baselines (from `RESULT2.md` §25–§26)

### Large XSum (`L=48`, `LEVELS=[4,6,10,14,20,26,32,40,48]`, `K=9`, 3 seeds `0–2`)
| Variant | S1 Content Acc | S1 Val CE | Greedy R1 / R2 / RL | Greedy Rep | Sampled (`T=0.7`) R1 / R2 / RL | Sampled Rep |
| :--- | --: | --: | --: | --: | --: | --: |
| `baseline` (9 EMA, Seed 0) | 90.94% | 0.4248 | 11.79 / 1.80 / 9.80 | 38.7% | 13.74 / 1.14 / 10.72 | 20.6% |
| **`baseline` (9 EMA, 3-seed Mean ± SD)** | **90.84 ± 0.09%** | **0.4253 ± 0.0041** | **11.52±0.43 / 1.60±0.20 / 9.71±0.22** | **36.8 ± 2.6%** | **13.51±0.35 / 1.28±0.13 / 10.65±0.09** | **20.9 ± 1.0%** |
| `hybrid_signed_v4` ($s=1$, Seed 0) | 93.06% | 0.3502 | 13.37 / 1.34 / 10.95 | 22.9% | 14.17 / 1.25 / 11.15 | 9.7% |
| **`hybrid_signed_v4` ($s=1$, 3-seed Mean ± SD)** | **92.98 ± 0.14%** | **0.3511 ± 0.0035** | **13.85±0.52 / 1.42±0.19 / 11.28±0.53** | **22.3 ± 2.3%** | **14.04±0.39 / 1.12±0.16 / 11.00±0.22** | **9.3 ± 0.6%** |

### Large CNN/DailyMail 3.0.0 (`L=64`, `LEVELS=[4,8,12,18,24,32,42,52,64]`, `K=9`, Seed 0)
| Variant | S1 Content Acc | S1 Val CE | Greedy R1 / R2 / RL | Greedy Rep | Sampled (`T=0.7`) R1 / R2 / RL | Sampled Rep |
| :--- | --: | --: | --: | --: | --: | --: |
| `baseline` (9 EMA) | 92.41% | 0.3987 | 8.80 / 0.51 / 6.95 | 39.8% | 12.11 / 0.48 / 8.58 | 20.1% |
| `hybrid_signed` ($s=1$, `clean_ste=True`) | **94.83%** | **0.3096** | **11.82 / 0.51 / 8.98** | **25.7%** | **13.61 / 0.41 / 9.17** | **9.4%** |

---

## Section A — Track A: Making Multi-Atom ($s > 1$) OMP Work for Real
**Owner:** Agent 1 (primary agent)  
**Status:** Planned — ready to start  
**Artifacts:** `artifacts/track_a_omp_s2/`

### Hypothesis & Root Causes to Solve
Our only prior signed $s=2$ experiment (`track_c1_signed_gen`, `RESULT2.md` §16) ran all 12 levels as OMP without `clean_ste=True`, predicted both atoms independently, and ran on saturated 2.7M TinyStories. Even in the winning 50k-vocab XSum regime, $s > 1$ introduces two real structural obstacles that $s=1$ avoids:
1. **Stage 1 conditioning & ordering instability (`tokenization/cholesky_omp.py`):**
   - `coherence_thresh=0.98` permits nearly collinear atom pairs whose Cholesky least-squares refit produces large cancelling coefficients (`+5 / -4.8`) and can flip $\alpha_1 < 0$ even when `signed=True`.
   - Near-equal correlations between two orthogonal atoms cause $(i_1, i_2) \leftrightarrow (i_2, i_1)$ order swaps under small noise perturbations, inflating flip rate and splitting Stage 2 probability mass.
2. **Stage 2 independent slot prediction (`scripts/train_xsum.py`):**
   - Predicting $(i_1, i_2)$ and $(\alpha_1, \alpha_2)$ independently from the same Transformer hidden state $h$ ignores both atom-to-atom orthogonality and the Gram coupling $d_{i_1}^\top d_{i_2}$ of the *actually sampled* support.

### Experiment Plan (Track A)
1. **A0 — Stage 1 Multi-Atom Diagnostics on XSum (`K=9`, `6 EMA + 3 signed OMP`, `s=2`, `clean_ste=True`):**
   - Compare two Stage 1 pursuit formulations before investing in Stage 2:
     - **A0a (Conditioned Cholesky-OMP, `s=2`):** `signed=True`, tightened `coherence_thresh=0.60` (vs. `0.98`), checking Stage 1 token accuracy, `val_ce`, fraction of negative/cancelling $\alpha$ entries, Gram condition numbers, and per-slot flip rate (`eps=0.05`) on `L6–L8`.
     - **A0b (2-Step Non-Negative Greedy Matching Pursuit / Orthogonalized Non-Negative Pursuit, `s=2`):** Strict greedy residual step 1 ($\alpha_1 = \max(0, \langle u, d_{i_1} \rangle)$) followed by step 2 on $r_1 = u - \alpha_1 d_{i_1}$ ($\alpha_2 = \max(0, \langle r_1, d_{i_2} \rangle)$) — guarantees $\alpha_1, \alpha_2 \ge 0$, zero sign-flip refit blowup, and a strictly canonical primary→residual ordering.
   - **Gate:** Stage 1 accuracy must clearly beat $s=1$'s `93.06%` (target $\ge 94.5\%$) with well-behaved coefficients and low slot-1 / slot-2 flip rates.
2. **A1 — Lightweight Intra-Level Coupled Stage 2 Micro-Head (`K=9` Quality Test on XSum):**
   - Keep the exact `6L/384d/6H` Stage 2 Transformer backbone (zero extra Transformer forward passes). On OMP levels (`L6–L8`), add a compact sequential micro-head on top of hidden state $h$:
     $$h \to \text{logits}(i_1) \;\longrightarrow\; [h,\, d_{i_1}] \to \text{logits}(i_2) \;\longrightarrow\; [h,\, d_{i_1},\, d_{i_2},\, d_{i_1}^\top d_{i_2}] \to (\alpha_1, \alpha_2)$$
     (masking $i_2 \neq i_1$ and optionally masking $|d_{i_1}^\top d_j| \ge \tau$ during sampling).
   - Ablate against naive independent-head $s=2$ Stage 2 to verify the coupled micro-head is actually responsible for rollout stability.
   - **Target:** Beat $s=1$ (`13.85 / 1.42 / 11.28` greedy, `14.04 / 1.12 / 11.00` sampled), retain $\le 10\%$ sampled repetition, and **close or surpass EMA's bigram ROUGE-2 (`1.60` greedy / `1.28` sampled)**.
3. **A2 — Depth-Reduction Speed Prize (`K=9 → K=6` on XSum):**
   - Test whether $s=2$ (or $s=3$) on the finest levels allows cutting Stage 2's sequential decoding hierarchy from `K=9` (`[4,6,10,14,20,26,32,40,48]`) to `K=6` (e.g., `[4, 8, 14, 22, 34, 48]`, `3 EMA + 3 signed OMP s=2/3` — **33% fewer Stage 2 forward passes**).
   - Compare quality AND measured wall-clock tokens/sec against `K=9` EMA and `K=9` $s=1$ hybrid.
4. **A3 — Confirmation (CNN/DailyMail `L=64` + 3-Seed XSum):**
   - Port the winning Track A configuration (best of A1 / A2) to CNN/DailyMail (`L=64`, seed 0) and XSum seeds `1–2`.

### Track A Results Log
*(To be populated by Agent 1 as A0 → A3 complete.)*

---

## Section B — Track B: Making "Simple" EMA Beat the Original Baseline
**Owner:** Agent 2 (peer agent)  
**Status:** Assigned — awaiting Agent 2 handoff (`TRACK_B.md` / branch merge)  
**Artifacts:** `artifacts/track_b_ema/`

### Hypothesis & Design Isolation
`models/quant.py` (`MultiscaleResidualVectorQuantizer`) already detaches `z_rest = z.detach().clone()` (clean STE). Therefore, on the finest 3 levels (`L6–L8`), only **three ingredients** separate `hybrid_signed` ($s=1$) from `baseline` EMA:
1. Gradient-trained codebook vs. EMA moving average;
2. Unit-sphere cosine selection ($\langle u, d_j \rangle$) vs. Euclidean 1-NN ($\|u - e_j\|^2$);
3. Free scalar radial gain $\alpha = \langle u, d_j \rangle$ (decoupling magnitude from direction).

Plus one pure-EMA structural lesson from `RESULT2.md` §22.4–§22.5:
4. Flat codebook sizing (`V=2048` at all levels) and disabled dead-code revival (`restart_threshold=0.0`), where revivals must spare root levels `L0–L1`.

### Experiment Plan (Track B — XSum `seed=0` Screening First)
Run each variant on the exact XSum protocol (`scripts/train_xsum.py`, `50k` vocab, `K=9`, `L=48`, `seed=0`) so results are directly comparable to Section 1's locked table:

| ID | Variant | Stage 2 Changes? | Isolates |
| :--- | :--- | :--- | :--- |
| **B1** | **Spherical / L2-Norm EMA** (unit-norm residual & EMA codebook on `L6–L8` or all levels + learned per-level scalar scale) | **None** | Pure cosine geometry on the unit sphere without per-token $\alpha$ |
| **B2** | **Gradient-Trained 1-NN / Rotation-Trick STE** (gradient-trained codebook on `L6–L8` and/or Fifty et al. 2024 rotation-trick STE, no $\alpha$ head) | **None** | Better encoder/codebook gradient flow without changing Stage 2 |
| **B3** | **Tapered-$V$ + Root-Sparing Revival EMA** (e.g., `V=[512,512,1024,1024,2048,2048,4096,4096,4096]`, `restart_threshold>0` on `L2–L8` only) | **None** | Applies TS-Large $V$-sweep & depth-revival findings directly to EMA |
| **B4** | **Gain-Shape EMA** (EMA unit-norm direction $d_j$ + scalar gain $\alpha = \max(0, \langle u, d_j \rangle)$ on `L6–L8`) | Scalar $\alpha$ head only (identical to $s=1$ hybrid) | Pure Gain-Shape VQ: isolates scalar radial gain $\alpha$ from gradient-trained OMP |
| **B5** | **Best Combination & Cross-Check** (combine winning zero-S2 levers from B1–B3, or confirm top B1–B4 winner on XSum seeds `1–2` + CNN/DailyMail `L=64`) | Depends on winner | Tests whether a simple EMA upgrade matches or beats `hybrid_signed` |

### Decision Matrix for Track B
- **If B1–B3 match/beat `hybrid_signed` ($s=1$):** We obtain a zero-Stage-2-complexity drop-in upgrade for standard NCM (and raise the bar that Track A's $s>1$ OMP must beat).
- **If B4 matches/beats `hybrid_signed` ($s=1$):** We prove the $s=1$ win comes from **Gain-Shape VQ** (separating radial magnitude from unit direction), not gradient-trained dictionaries or OMP.
- **If `hybrid_signed` still beats B1–B4:** We confirm gradient-trained sparse dictionaries provide a distinct benefit beyond spherical geometry, STE improvements, and EMA gain-shape VQ.

### Track B Results Log
*(To be merged from Agent 2's `TRACK_B.md` once complete.)*

---

## Section C — Track C: Benchmark Expansion & Scale-Up (Post A & B)
**Owner:** Shared (scheduled after Tracks A & B identify the winning quantizers)  
**Status:** Deferred — background dataset collection permitted now

### Planned Benchmarks & Diagnostics
1. **C1 — Causal Regime-Flip Test on WMT14 De→En (Highest Priority):**
   - Raw 8k-vocab WMT14 (`RESULT2.md` §23) favored EMA. Re-run WMT14 with **50k BPE + frozen pretrained multilingual encoder** (`xlm-roberta-base` or `Qwen2.5-0.5B`) using the exact `data/wmt14/` corpus already on disk.
   - If the winner flips from EMA to Track A / Track B on the *same* translation dataset, our 3-condition regime boundary becomes a **causal proof**.
2. **C2 — Non-News 50k-Vocab Domains (Proving Generality Beyond Summarization):**
   - **Code generation (`CodeSearchNet` Python docstring → code):** 50k BPE, frozen pretrained prefix encoder, evaluated with exact syntax/AST-parse rate, CodeBLEU/ROUGE, and repetition.
   - **Open-ended continuation (`FineWeb-Edu` or `WikiText-103` prefix → continuation):** 50k GPT-2 BPE + frozen GPT-2 prefix, evaluated with GPT-2 NLL, distinct-$n$, repetition, and MAUVE.
3. **C3 — Longer Parallel Targets (`L=128`) & Larger Stage 2 (`~80–120M`):**
   - Extend CNN/DailyMail multi-sentence summaries from `L=64` to `L=128` (`K=12` baseline vs. Track A depth-cut `K=7/8` and Track B EMA).
   - Scale Stage 2 from `18M` (`6L/384d`) to `~80–100M` (`12L/768d`) or upgrade prefix encoder (GPT-2 Medium / Qwen2.5-0.5B) to verify whether the tokenizer gap persists at higher generator capacity.
4. **C4 — Deeper Generation Quality Audit (Immediate Diagnostic on Existing Checkpoints):**
   - Add **BERTScore**, **distinct-2 / distinct-3**, and **external GPT-2 NLL** on saved XSum and CNN/DailyMail outputs to determine whether `hybrid_signed`'s slightly lower ROUGE-2 reflects healthier lexical diversity (less phrase looping) or local bigram errors.

### Background Data Preparation Checklist (Non-Blocking)
- [x] `data/xsum/` — cached and tokenized (204k train / 11.3k val / 11.3k test)
- [x] `data/cnndm/` — cached and tokenized (191k train / 13.4k val / 11.5k test; re-tokenize `L=128` for C3 when needed)
- [x] `data/wmt14/` — on disk (ready for C1 50k + pretrained multilingual encoder tokenization)
- [ ] `data/codesearchnet_py/` — download Python split (`docstring` → `code`) for C2
- [ ] `data/fineweb_edu_sample/` (or `wikitext-103`) — download/cache shard for C2 open-ended continuation
- [ ] Pretrained multilingual encoder weights (`xlm-roberta-base` or `Qwen/Qwen2.5-0.5B`) cached in HF cache for C1
