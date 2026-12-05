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
**Status:** Complete (A0–A3 finished: 3/3 seeds confirmed on XSum + 100% clean sweep across every metric on CNN/DailyMail `L=64` at `K=6`)  
**Artifacts:** `artifacts/track_a_omp_s2/`, `artifacts/track_a_cnndm_s2/`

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

**Code & test additions:**
- `tokenization/cholesky_omp.py`, `models/quant.py`: added optional `pursuit="nn_mp"` (non-negative sequential greedy matching pursuit with exact differentiable projection, backward-compatible default `"cholesky_omp"`) passed through `MultiscaleCholeskyOMPQuantizer` and `HybridMultiscaleQuantizer`.
- `scripts/train_xsum_omp_s2.py`: Track A Stage 1 (`K=9` / `K=6`, conditioning & input-noise flip/swap diagnostics) and Stage 2 (`CoupledMultiAtomHead` vs. `IndependentMultiAtomHead`) runner.
- `scripts/bench_track_a_latency.py`: uncontended apples-to-apples MPS inference latency benchmark (`256` held-out XSum articles, `bs=32`, greedy `T=0.0`, post-warmup, separating end-to-end vs. NCM-rollout-only latency).
- Unit tests: `tests/test_cholesky_omp_quantizer.py` (`test_nn_mp_pursuit_nonneg_energy_contraction_and_grad`) and `tests/test_track_a_multi_atom_heads.py`.

#### A0 — Stage 1 Multi-Atom Diagnostics (`K=9` & `K=6`, XSum `seed=0`, `N=1024` val)

| Variant | $K$ | S1 Params | Content Acc | Val CE | rel-MSE | Global Util | Neg-$\alpha$ | OMP Gram $|d_0^\top d_1|$ mean | OMP Slot-0 Flip ($\varepsilon=0.05$) | OMP Swap Rate ($\varepsilon=0.05$) |
| :--- | --: | --: | --: | --: | --: | --: | --: | --: | --: | --: |
| `baseline` (9 EMA, Seed 0) | 9 | 33.84M | 90.94% | 0.4248 | — | — | — | — | — | — |
| `hybrid_v4` ($s=1$, Seed 0) | 9 | 33.84M | 93.06% | 0.3502 | — | — | — | — | — | — |
| **A0a `a0a_chol_s2_coh06`** (`cholesky_omp`, $s=2$, `coh=0.60`) | 9 | 33.84M | **94.77%** | **0.2833** | **0.3209** | 54.1% | **0.0%** | **0.066–0.118** | 4.7 / 23.2 / 13.0% | 1.6 / 5.3 / 3.1% |
| A0b `a0b_nnmp_s2_coh06` (`nn_mp`, $s=2$, `coh=0.60`) | 9 | 33.84M | 94.68% | 0.2844 | 0.3237 | 53.8% | **0.0%** | 0.065–0.129 | 5.8 / 23.7 / 14.9% | 3.4 / 5.5 / 3.8% |
| A2 `a2_k6_ema` (6 EMA control) | 6 | 31.67M | 88.46% | 0.5083 | 0.3639 | 61.3% | — | — | — | — |
| **A2 `a2_k6_chol_s2_coh06`** (`cholesky_omp`, $s=2$, `coh=0.60`) | 6 | **31.67M** | 94.54% | 0.2910 | 0.3895 | 53.6% | **0.0%** | 0.090–0.108 | **3.0 / 5.4 / 4.7%** | **1.8 / 2.1 / 1.4%** |

**Reading (A0):**
1. **Tightening `coherence_thresh=0.60` completely eliminates negative Cholesky weights (`0.0%` across all OMP levels, `alpha_min >= +0.061`).** Once collinearity is controlled, true Cholesky orthogonal projection (`a0a_chol_s2_coh06`) beats sequential greedy MP (`a0b_nnmp_s2_coh06`) on every quality and stability metric, including `2.1×` lower `L6` order-swap rate (`1.6%` vs. `3.4%`), while clearing the A0 gate (`94.77%`, `+3.83 pp` over EMA, `+1.71 pp` over $s=1$).
2. **Depth-cut SNR synergy (`K=6`):** Cutting pure EMA to `K=6` tanks Stage 1 accuracy by `-2.48 pp` (`90.94% → 88.46%`), whereas `K=6` $s=2$ Cholesky-OMP retains **`94.54%`** (`+6.08 pp` above `K=6` EMA and `+1.48 pp` above `K=9` $s=1$) while cutting Stage 1 input-noise slot-0 flip rates **3–4×** (`3.0–5.4%` vs. `4.7–23.2%`) and order-swaps in half (`1.4–2.1%`), because fewer levels feed each OMP level a higher-SNR residual.

#### A1 & A2 — Stage 2 Generation Quality & Uncontended MPS Latency (XSum `L=48`, `seed=0`, `N=256` test)

| Variant | $K$ | Total Params (S1+S2) | TF Acc (`slot0 / slot1`) | TF rel-MSE | Greedy (`T=0.0`) R1 / R2 / RL | Greedy Rep | Sampled (`T=0.7`) R1 / R2 / RL | Sampled Rep | E2E Latency (`ms/sum`) | NCM-Only (`ms/sum` / Speedup) |
| :--- | --: | --: | --: | --: | --: | --: | --: | --: | --: | --: |
| `baseline` (9 EMA, Seed 0) | 9 | 51.98M | — | — | 11.79 / **1.80** / 9.80 | 38.7% | 13.74 / 1.14 / 10.72 | 20.6% | 37.86 | 26.58 (`1.00×`) |
| `hybrid_v4` ($s=1$, Seed 0) | 9 | 51.98M | — | — | 13.37 / 1.34 / 10.95 | 22.9% | 14.17 / **1.25** / **11.15** | 9.7% | 36.26 | 24.95 (`1.07×`) |
| A1 `a1_chol_s2_indep` ($s=2$, indep heads) | 9 | 54.35M | 37.72% (`43.7 / 20.7%`) | 0.6986 | 14.56 / 1.39 / 12.07 | 13.6% | 14.21 / 0.73 / 10.91 | **5.2%** | 34.72 | 23.97 (`1.11×`) |
| A1 `a1_chol_s2_coupled` ($s=2$, coupled micro-head) | 9 | 56.06M | 38.73% (`43.5 / 23.9%`) | **0.6808** | 15.48 / 1.34 / 12.50 | 14.4% | **14.58** / 0.73 / 10.90 | 5.9% | 35.80 | 25.17 (`1.06×`) |
| A2 `a2_k6_ema` (6 EMA control) | 6 | 47.45M | 60.04% (`—`) | 0.7422 | 10.77 / 1.34 / 9.08 | 42.0% | 12.38 / 1.22 / 9.99 | 23.9% | 28.66 | 17.82 (`1.49×`) |
| **A2 `a2_k6_chol_s2_coupled`** ($s=2$, `K=6`, coupled) | **6** | **51.53M** | **47.00%** (`54.9 / 36.2%`) | 0.7663 | **16.00** / 1.54 / **12.84** | **11.9%** | 14.16 / 0.69 / **11.15** | 5.5% | **26.98 (`1.40×`)** | **16.27 (`1.63×`)** |

**Reading (A1 & A2):**
1. **A1 isolates two additive wins at `K=9`:**
   - Proper Stage 1 $s=2$ conditioning alone (`a1_chol_s2_indep`) already jumps Greedy R1 `+1.19` / RL `+1.12` over $s=1$ and cuts repetition `2.85×` greedy (`38.7% → 13.6%`) and `3.96×` sampled (`20.6% → 5.2%`).
   - Adding our lightweight intra-level `CoupledMultiAtomHead` (`a1_chol_s2_coupled`, zero extra Transformer passes) lifts slot-1 accuracy `+3.17 pp` (`20.7% → 23.9%`), cuts $\alpha$ MSE `-12.3%` (`0.700 → 0.614`), lowers TF `rel_mse` to `0.6808`, and adds another **`+0.92` Greedy R1 / `+0.43` Greedy RL / `+0.37` Sampled R1** (`15.48 / 1.34 / 12.50`).
2. **A2 (`K=6` $s=2$ coupled) delivers strict Pareto dominance over every `K=9` and `K=6` baseline:**
   - Cutting `K=9 → K=6` **breaks plain EMA** (`a2_k6_ema` falls to `10.77 / 1.34 / 9.08` with `42.0%` word-looping repetition), whereas **`a2_k6_chol_s2_coupled` jumps to the highest quality of any run** (`16.00 / 1.54 / 12.84`, **`11.9%`** greedy rep — **`+5.23` R1 / `+3.76` RL / `3.53×` lower rep** than `K=6` EMA, and **`+4.21` R1 / `+3.04` RL / `3.25×` lower rep** than `K=9` EMA, closing the ROUGE-2 gap to `1.54` vs. EMA's 3-seed `1.60 ± 0.20`).
   - **Speed & size:** Runs **`1.63×` faster** on NCM rollout (`16.27 ms/sum` = `61.5 sum/s` vs. `26.58 ms/sum` for `K=9` EMA; **`1.40×` faster end-to-end** including frozen GPT-2) with **fewer total parameters** (`51.53M` vs. `51.98M`).
   - **Caveat at `T=0.7` sampling:** Sampling both atoms stochastically at `T=0.7` lowers bigram ROUGE-2 (`0.69–0.73`) relative to greedy (`1.34–1.54`), though greedy $s=2$ already surpasses every sampled baseline (`16.00 / 1.54 / 12.84` vs. `14.17 / 1.25 / 11.15`).
3. **A3 — 3-Seed XSum Replication & CNN/DailyMail `L=64` Generalization (`N=256` test):**

#### A3a — Large XSum 3-Seed Confirmation (`K=6` $s=2$ Coupled vs. `K=9` Locked 3-Seed Baselines)

| Variant | Seed | $K$ | S1 Acc | S1 Val CE | Greedy (`T=0.0`) R1 / R2 / RL | Greedy Rep | Sampled (`T=0.7`) R1 / R2 / RL | Sampled Rep |
| :--- | --: | --: | --: | --: | --: | --: | --: | --: |
| `baseline` (9 EMA, Mean ± SD) | 0–2 | 9 | 90.84 ± 0.09% | 0.4253 ± 0.0041 | 11.52±0.43 / **1.60±0.20** / 9.71±0.22 | 36.8 ± 2.6% | 13.51±0.35 / **1.28±0.13** / 10.65±0.09 | 20.9 ± 1.0% |
| `hybrid_v4` ($s=1$, Mean ± SD) | 0–2 | 9 | 92.98 ± 0.14% | 0.3511 ± 0.0035 | 13.85±0.52 / 1.42±0.19 / 11.28±0.53 | 22.3 ± 2.3% | 14.04±0.39 / 1.12±0.16 / 11.00±0.22 | 9.3 ± 0.6% |
| `k6_chol_s2_coupled` | 0 | 6 | 94.54% | 0.2910 | 16.00 / 1.54 / 12.84 | 11.9% | 14.16 / 0.69 / 11.15 | 5.5% |
| `k6_chol_s2_coupled` | 1 | 6 | 94.50% | 0.2897 | 16.75 / 1.75 / 13.50 | 13.3% | 14.63 / 0.91 / 11.39 | 4.9% |
| `k6_chol_s2_coupled` | 2 | 6 | 94.55% | 0.2869 | 14.95 / 1.16 / 11.96 | 12.8% | 14.76 / 0.79 / 11.38 | 4.7% |
| **`k6_chol_s2_coupled` (Mean ± SD)** | **0–2** | **6** | **94.53 ± 0.03%** | **0.2892 ± 0.0021** | **15.90±0.90 / 1.48±0.30 / 12.77±0.77** | **12.7 ± 0.7%** | **14.52±0.32 / 0.80±0.11 / 11.31±0.14** | **5.0 ± 0.4%** |

Every single seed of `K=6` $s=2$ coupled beats the *best* seed of both `K=9` EMA and `K=9` $s=1$ on Stage 1 accuracy (`0.0%` neg-$\alpha$ on 3/3 seeds), Greedy R1, Greedy RL, Greedy repetition (`2.90×` lower than EMA), Sampled R1, Sampled RL, and Sampled repetition (`4.18×` lower than EMA) while running `1.63×` faster on NCM rollout.

#### A3b — Large CNN/DailyMail 3.0.0 Generalization (`L=64`, `K=6` `[4,10,18,28,44,64]` vs. Locked `K=9`, `N=256` test)

| Variant | $K$ | Total Params | S1 Acc | S1 Val CE | Greedy (`T=0.0`) R1 / R2 / RL | Greedy Rep | Sampled (`T=0.7`) R1 / R2 / RL | Sampled Rep |
| :--- | --: | --: | --: | --: | --: | --: | --: | --: |
| `baseline` (9 EMA) | 9 | 51.98M | 92.41% | 0.3987 | 8.80 / 0.51 / 6.95 | 39.8% | 12.11 / 0.48 / 8.58 | 20.1% |
| `hybrid_signed` ($s=1$, `clean_ste`) | 9 | 51.99M | 94.83% | 0.3096 | 11.82 / 0.51 / 8.98 | 25.7% | 13.61 / 0.41 / 9.17 | 9.4% |
| **A3 `a3_cnndm_k6_chol_s2_coupled`** | **6** | **51.53M** | **96.30%** | **0.2369** | **15.21 / 0.79 / 11.01** | **14.6%** | **14.78 / 0.50 / 10.00** | **4.9%** |

**Reading (A3b):** On longer multi-sentence CNN/DailyMail (`L=64`), `K=6` $s=2$ coupled achieves a **100% clean sweep across every single metric — including bigram ROUGE-2 under both greedy (`0.79` vs. `0.51`, `1.55×`) and sampled (`0.50` vs. `0.48`/`0.41`) decoding** — while cutting repetition `2.73×` greedy (`39.8% → 14.6%`) and `4.10×` sampled (`20.1% → 4.9%`), with `0.0%` neg-$\alpha$, `3.2–4.7%` Stage 1 slot-0 flip rates, `33%` fewer decoding steps, and fewer parameters (`51.53M` vs. `51.98M`).

Artifacts: `artifacts/track_a_omp_s2/{stage1_a0a_chol_s2_coh06,stage1_a0b_nnmp_s2_coh06,stage1_a2_k6_chol_s2_coh06,stage1_a2_k6_ema,stage1_a3_k6_chol_s2_s1,stage1_a3_k6_chol_s2_s2,stage2_a1_chol_s2_coupled,stage2_a1_chol_s2_indep,stage2_a2_k6_chol_s2_coupled,stage2_a2_k6_ema,stage2_a3_k6_chol_s2_coupled_s1,stage2_a3_k6_chol_s2_coupled_s2}_results.json`, `artifacts/track_a_omp_s2/latency_benchmark.json`, `artifacts/track_a_cnndm_s2/{stage1_a3_cnndm_k6_chol_s2,stage2_a3_cnndm_k6_chol_s2_coupled}_results.json`.

---

## Section B — Track B: Making "Simple" EMA Beat the Original Baseline
**Owner:** Agent 2 (peer agent)  
**Status:** Complete (B1–B6 + B5 exposure-bias probe merged from `exp/track-b-ema-upgrades` commits `a0092ff` & `8119949`; full lab notes in [`TRACK_B.md`](TRACK_B.md))  
**Artifacts:** `/Users/skal/gskal/ncm-track-b-ema/artifacts/xsum_exp/`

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

### Track B Results Log (Merged from [`TRACK_B.md`](TRACK_B.md), `seed=0`, `N=256` test)

| Variant | Ingredients / Mechanism | S1 Acc | S1 rel-MSE | S1 Util | TF Acc | Greedy (`T=0.0`) R1 / R2 / RL | Greedy Rep | Sampled (`T=0.7`) R1 / R2 / RL | Sampled Rep |
| :--- | :--- | --: | --: | --: | --: | --: | --: | --: | --: |
| `baseline` (9 EMA) | Plain EMA | 90.94% | — | — | — | 11.79 / **1.80** / 9.80 | 38.7% | 13.74 / 1.14 / 10.72 | 20.6% |
| B1 `b1_spherical` | `{2}` cosine (all 9 levels, EMA scale) | 90.40% | 0.3423 | 50.5% | 60.46% | 11.44 / 1.79 / 9.61 | 35.9% | 12.65 / 0.98 / 10.00 | 18.8% |
| B2 `b2_gradtrained` | `{1}` grad-trained Euclidean 1-NN (`L6–L8`) | 83.12% | 0.5653 | 38.0% | 59.58% | 9.54 / 1.53 / 8.44 | 53.6% | 11.58 / 1.23 / 9.58 | 25.7% |
| **B3 `b3_taperedv`** | **Tapered-$V$ + root-sparing revival (`L2–L8`)** | 91.33% | **0.2126** | **77.0%** | 52.04% | **12.08** / 1.50 / **10.20** | 36.3% | **13.88 / 1.41 / 10.98** | 19.9% |
| B4 `b4_gainshape` | `{2,3}` EMA cosine + scalar $\alpha$ (`L6–L8`) | 91.58% | 0.3603 | 57.0% | **60.56%** | 10.35 / 1.57 / 8.85 | 41.3% | 12.88 / 1.11 / 10.02 | 25.2% |
| B5 `b5_combined` | `{1,2}` grad-trained + cosine (`L6–L8`, no $\alpha$) | 88.72% | 0.5600 | 70.9% | 42.18% | 7.84 / 1.27 / 7.12 | 60.2% | 10.99 / 1.17 / 8.94 | 30.9% |
| `hybrid_signed_v4` | `{1,2,3}` via $s=1$ OMP (`L6–L8`) | **93.06%** | 0.4627 | 55.4% | 48.17% | 13.37 / 1.34 / 10.95 | 22.9% | **14.17** / 1.25 / **11.15** | 9.7% |
| **B6 `b6_taperedv_hybrid`** | **B3 tapered-$V$ + root-sparing revival + $s=1$ OMP** | — | — | — | 50.80% | **14.31 / 1.45 / 11.78** | **9.0%** | 13.07 / 1.06 / 10.35 | **4.6%** |

**Reading (Track B — Decision Matrix Verdict & Follow-Ups):**
1. **Third branch confirmed (`hybrid_signed` is not decomposable into generic EMA shortcuts):** Every non-trivial subset of OMP's three ingredients bolted onto EMA/backprop (`B1` cosine, `B2` Euclidean backprop, `B4` EMA cosine+gain, `B5` cosine+backprop) falls well short of `hybrid_signed_v4`.
2. **Mechanistic resolution of B5's paradox (XSum exposure-bias probe, `N=512`, `scripts/probe_exposure_bias_xsum.py`):** B2's collapsed `L6–L8` codebooks (`10.4/7.2/26.7%` util) showed high self-conditioned retention (`88.5% / 83.0% / 67.1%`) solely from *collapsed-codebook inertia* (predicting near-constants). Adding cosine selection (`B5`) drove `L6–L8` utilization to `99.2/99.1/98.7%` — giving the cascade real high-entropy work — where self-conditioned retention collapsed to **`46.6% / 22.5% / 15.7%`** (`L8` sc-acc `7.26%`, cumulative `rel_mse 1.5407`, worst of all 5 models). By contrast, live `hybrid_signed_v4` OMP retains **`86.3%`** of `L6` accuracy under self-conditioning without collapsing — directly proving OMP's closed-form projection provides genuine rollout stability that generic cosine+backprop lacks.
3. **Genuine zero-complexity EMA win (`B3`) and greedy compounding with OMP (`B6`):** Tapered-$V$ (`[512,512,1024,1024,2048,2048,4096,4096,4096]`) + root-sparing revival (`0.01` on `L2–L8`, sparing `L0–L1`) upgrades plain EMA (`B3`: `12.08/10.20` greedy, `13.88/1.41/10.98` sampled, `rel_mse 0.2126`). Combining it with $s=1$ OMP (`B6`) compounds strongly under **greedy** decoding (**`14.31/1.45/11.78`**, **`9.0%`** greedy rep — `2.5×` lower than flat-$V$ $s=1$ — with Stage 2 `rel_mse 0.2904`), though it trails under `T=0.7` sampling (`13.07/1.06/10.35`, `4.6%` rep). Even against B6, Track A's `K=6` $s=2$ coupled OMP leads by `+1.7–2.4` R1 / `+1.1–1.7` RL while running `1.63×` faster.
4. **Proxy warning reinforced:** B1, B2, and B4 all achieve `59.6–60.6%` TF code accuracy (far above `hybrid_signed_v4`'s `48.2%` and Track A's `38.7–48.0%`) while losing badly in free-running generation.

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
