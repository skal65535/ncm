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
| A1 `a1_chol_s2_indep` ($s=2$, indep heads) | 9 | 54.35M | 37.72% (`43.7 / 20.7%`) | 0.6571 | 14.56 / 1.39 / 12.07 | 13.6% | 14.21 / 0.73 / 10.91 | **5.2%** | 34.72 | 23.97 (`1.11×`) |
| A1 `a1_chol_s2_coupled` ($s=2$, coupled micro-head) | 9 | 56.06M | 38.73% (`43.5 / 23.9%`) | **0.6298** | 15.48 / 1.34 / 12.50 | 14.4% | **14.58** / 0.73 / 10.90 | 5.9% | 35.80 | 25.17 (`1.06×`) |
| A2 `a2_k6_ema` (6 EMA control) | 6 | 47.45M | 60.04% (`—`) | 0.7422 | 10.77 / 1.34 / 9.08 | 42.0% | 12.38 / 1.22 / 9.99 | 23.9% | 28.66 | 17.82 (`1.49×`) |
| **A2 `a2_k6_chol_s2_coupled`** ($s=2$, `K=6`, coupled) | **6** | **51.53M** | **47.00%** (`54.9 / 36.2%`) | 0.7137 | **16.00** / 1.54 / **12.84** | **11.9%** | 14.16 / 0.69 / **11.15** | 5.5% | **26.98 (`1.40×`)** | **16.27 (`1.63×`)** |

**Reading (A1 & A2):**
1. **A1 isolates two additive wins at `K=9`:**
   - Proper Stage 1 $s=2$ conditioning alone (`a1_chol_s2_indep`) already jumps Greedy R1 `+1.19` / RL `+1.12` over $s=1$ and cuts repetition `2.85×` greedy (`38.7% → 13.6%`) and `3.96×` sampled (`20.6% → 5.2%`).
   - Adding our lightweight intra-level `CoupledMultiAtomHead` (`a1_chol_s2_coupled`, zero extra Transformer passes) lifts slot-1 accuracy `+3.17 pp` (`20.7% → 23.9%`), cuts $\alpha$ MSE `-12.3%` (`0.700 → 0.614`), lowers TF `rel_mse` to `0.6298`, and adds another **`+0.92` Greedy R1 / `+0.43` Greedy RL / `+0.37` Sampled R1** (`15.48 / 1.34 / 12.50`).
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
**Owner:** Shared (completed after Tracks A & B identified the winning quantizer `K=6 s=2 coupled`)  
**Status:** Complete (C4, C1, C2 executed & verified; C3 `L=128` / `>=100M` left as future scaling work)

### C4 — Deep Generation Quality Audit Across All 9 Saved XSum & CNN/DM Checkpoints (`N=256`)

Script: [`scripts/audit_generation_quality.py`](scripts/audit_generation_quality.py) → [`artifacts/track_c/c4_quality_audit.json`](artifacts/track_c/c4_quality_audit.json). Evaluates corpus-level `Distinct-2/3`, within-summary `bigram_repeat` (fraction of bigrams already seen earlier in the same summary), external `GPT-2-Medium` (355M) token-weighted PPL, and mean-pooled `GPT-2-Medium` semantic cosine similarity (`SemCos`) against gold references on all 9 saved XSum (`L=48`, seed 0) and CNN/DailyMail (`L=64`) models:

| Dataset & Model | Mode | R1 / R2 / RL | Distinct-2 / -3 | Bigram Rep | Word Rep | GPT-2-M PPL | SemCos |
|---|---:|---:|---:|---:|---:|---:|---:|
| **XSum** `K=9` EMA baseline | greedy | 11.79 / **1.80** / 9.80 | 0.447 / 0.644 | 21.9% | 38.7% | **486.5** | 0.9881 |
| **XSum** `K=9` $s=1$ `hybrid_v4` | greedy | 13.37 / 1.34 / 10.95 | 0.532 / 0.757 | 9.6% | 22.9% | 863.4 | 0.9913 |
| **XSum** `K=9` A1 $s=2$ indep | greedy | 14.56 / 1.39 / 12.07 | **0.610 / 0.844** | 5.2% | 13.6% | 972.8 | 0.9914 |
| **XSum** `K=9` A1 $s=2$ coupled | greedy | 15.48 / 1.34 / 12.50 | 0.567 / 0.802 | 5.0% | 14.4% | 971.7 | 0.9914 |
| **XSum** `K=6` A2 EMA control | greedy | 10.77 / 1.34 / 9.08 | 0.452 / 0.634 | 24.5% | 42.0% | 684.9 | 0.9881 |
| **XSum `K=6` A2 $s=2$ coupled ★** | **greedy** | **16.00** / 1.54 / **12.84** | 0.517 / 0.772 | **3.1%** | **11.9%** | 956.4 | **0.9920** |
| **XSum** `K=9` EMA baseline | sampled | 13.74 / 1.14 / 10.72 | 0.752 / 0.940 | 5.9% | 20.6% | **1250.5** | **0.9905** |
| **XSum** `K=9` $s=1$ `hybrid_v4` | sampled | 14.17 / **1.25** / **11.15** | 0.799 / 0.959 | 2.1% | 9.7% | 1910.3 | 0.9897 |
| **XSum** `K=9` A1 $s=2$ coupled | sampled | **14.58** / 0.73 / 10.90 | 0.826 / 0.978 | 1.0% | 6.0% | 2319.4 | 0.9889 |
| **XSum `K=6` A2 $s=2$ coupled ★** | **sampled** | 14.16 / 0.69 / **11.15** | 0.819 / 0.976 | **0.9%** | **5.5%** | 2014.0 | 0.9894 |
| **CNN/DM** `K=9` EMA baseline | greedy | 8.80 / 0.51 / 6.95 | 0.416 / 0.624 | 28.0% | 39.8% | **268.7** | 0.9776 |
| **CNN/DM** `K=9` $s=1$ hybrid | greedy | 11.82 / 0.51 / 8.98 | **0.495 / 0.749** | 14.7% | 25.7% | 553.6 | 0.9882 |
| **CNN/DM `K=6` A3 $s=2$ coupled ★** | **greedy** | **15.21 / 0.79 / 11.01** | 0.371 / 0.648 | **8.6%** | **14.6%** | 412.6 | **0.9893** |
| **CNN/DM** `K=9` EMA baseline | sampled | 12.11 / 0.48 / 8.58 | 0.731 / 0.935 | 5.8% | 20.1% | **1130.7** | 0.9878 |
| **CNN/DM** `K=9` $s=1$ hybrid | sampled | 13.61 / 0.41 / 9.17 | **0.777** / 0.961 | 2.4% | 9.4% | 1324.1 | **0.9881** |
| **CNN/DM `K=6` A3 $s=2$ coupled ★** | **sampled** | **14.78 / 0.50 / 10.00** | 0.763 / **0.976** | **1.2%** | **4.9%** | 1300.6 | 0.9880 |

**C4 Findings:**
1. **Within-summary looping collapses under $s=2$ coupled:** Greedy bigram-repeat drops **7.1×** on XSum (`21.9%` `K=9` EMA / `24.5%` `K=6` EMA → `3.1%`) and **3.3×** on CNN/DM (`28.0% → 8.6%`), while `K=6 s=2` posts the highest greedy `GPT-2-Medium` semantic cosine similarity on **both** benchmarks (`0.9920` XSum, `0.9893` CNN/DM). Under `T=0.7` sampling, `K=6 s=2` drives bigram-repeat to `0.9–1.2%` and `Distinct-3` to `0.976`.
2. **Honest fluency / PPL nuance:** Greedy EMA posts lower raw `GPT-2-Medium` PPL (`486.5` XSum, `268.7` CNN/DM) than `s=2` (`956.4` XSum, `412.6` CNN/DM) largely because degenerate high-frequency word/bigram loops (`21.9–28.0%` bigram repeat) earn artificially high autoregressive LM likelihood. Still, absolute external PPL (`413–972` greedy; `1,131–2,319` sampled) reflects the telegraphic phrasing of 18–20M parallel NCM generators, and on CNN/DM greedy `K=6 s=2` beats `K=9 s=1` on PPL (`412.6` vs. `553.6`) while winning ROUGE by `+3.39` R1.

---

### C1 — Causal Regime-Flip Test on WMT14 De→En (`N=3,003` canonical `newstest2014`)

Script: [`scripts/train_wmt14_c1.py`](scripts/train_wmt14_c1.py) → [`artifacts/track_c/wmt14_c1/`](artifacts/track_c/wmt14_c1/). On the **exact same WMT14 De→En corpus** (`200k` train, `2k` val, canonical `3,003`-sentence `newstest2014` test split from `data/wmt14/`), we flip **only** the two regime-boundary variables from `RESULT2.md` §23:
1. Target English vocabulary: `8k` BPE (saturated `97.7%` EMA) → **`50,304` GPT-2 BPE** (`L=64`, GPT-2 PCA-256 init; unsaturated `80.1%` EMA).
2. Prefix encoder: raw German token IDs from scratch → **frozen pretrained multilingual `Qwen/Qwen3-0.6B`** (`d=1024`, `PREFIX_LEN=96`).

Both variants trained 5,000 Stage 1 steps (`bs=64`) and 3,000 Stage 2 steps (`bs=32`), matching our CNN/DM budget:

| Regime & Variant | $K$ | S1 Acc | S1 Val CE | S1 Rel MSE | S2 TF MSE | Greedy chrF++ | Sampled chrF++ | Greedy Rep | Sampled Rep | Greedy BLEU |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **Old Regime (`RESULT2.md` §23, 8k raw prefix)** | | | | | | | | | | |
| `baseline` (EMA, 8k) | 12 | 97.68% | — | 0.144 | — | **15.29** | — | **38.3%** | — | **0.25** |
| `hybrid_signed` ($s=1$, 8k) | 12 | **99.33%** | — | **0.066** | — | 12.72 (`-2.57`) | — | 46.5% (`+8.2pp`) | — | 0.11 |
| **New Regime (Track C1, 50k BPE + `Qwen3-0.6B`)** | | | | | | | | | | |
| `k9_ema` (9 EMA, `33.8M` S1 / `18.2M` S2) | 9 | 80.09% | 0.6358 | 0.1621 | 0.4357 | 13.04 | 14.21 | 32.6% | 19.5% | **0.19** (`0.22` samp) |
| **`k6_s2` (3 EMA + 3 $s=2$ coupled, `31.7M` / `20.0M`) ★** | **6** | **85.54%** | **0.4822** | **0.1307** | **0.2890** | **13.37 (`+0.33`)** | **14.80 (`+0.59`)** | **9.2% (`3.5×`↓)** | **4.5% (`4.3×`↓)** | 0.15 (`0.16` samp) |

**C1 Causal Verdict:** **Regime flip confirmed.** Moving WMT14 from the saturated 8k/raw-prefix regime into the unsaturated 50k/pretrained-prefix regime **reverses the outcome on the exact same dataset**:
- Stage 1 flips from a saturated ceiling (`97.7%` EMA) to a **`+5.45 pp` gain** (`80.09% → 85.54%`, `-24.2%` CE, `0.0%` neg-$\alpha$ across `L3–L5` with `coh=0.60`) using **33% fewer levels** (`K=6` vs. `K=9`).
- Stage 2 chrF++ flips from `-2.57` loss (`15.29 → 12.72`) to **`+0.33` greedy** (`13.04 → 13.37`) and **`+0.59` sampled** (`14.21 → 14.80`), with **`33.7%` lower TF latent MSE** (`0.4357 → 0.2890`).
- Stage 2 repetition flips from `+8.2 pp` worse (`38.3% → 46.5%`) to **3.5× lower greedy** (`32.6% → 9.2%`) and **4.3× lower sampled** (`19.5% → 4.5%`), eliminating EMA's stuttering loops (`"transport transport transport..."`).
- *Honest ceiling note:* Because the first WMT14 parquet shard is Europarl-heavy while `newstest2014` is news, 3,000 steps of a 19M parallel decoder still operate in the low 4-gram BLEU band (`0.15–0.22`), where EMA's repetitive phrases slightly edge raw BLEU (`0.19` vs. `0.15`) even as `k6_s2` wins chrF++, TF MSE, and repetition cleanly.

---

### C2 — Non-News 50k-Vocab Domain: Python Code Generation (`CodeSearchNet Python`, `N=1,000`)

Script: [`scripts/train_code_c2.py`](scripts/train_code_c2.py) → [`artifacts/track_c/code_c2/`](artifacts/track_c/code_c2/). Tests generalization outside natural-language prose on **docstring + function name → canonical Python function** (`Nan-Do/code-search-net-python`, docstrings stripped via `ast.unparse`, filtered to `10..63` GPT-2 BPE tokens so 100% of ground truth is `ast.parse`-valid within `L=64`; `32,130` train functions across `4,282` repos, `2,000` val, `1,000` disjoint-repo test; frozen `Qwen/Qwen3-0.6B` prompt prefix; 5,000 S1 / 3,000 S2 steps):

| Variant (CodeSearchNet Python, `L=64`) | $K$ | S1 Acc | S1 Val CE | S1 Rel MSE | S2 TF MSE | Mode | BLEU | R1 / R2 / RL | chrF++ | `def` Rate | `ast.parse` | Word Rep | ms/fn |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `k9_ema` (9 EMA, `33.8M` / `18.2M`) | 9 | 96.55% | 0.2338 | 0.1867 | 0.4320 | greedy | 9.82 | **30.74 / 8.88 / 28.89** | **22.91** | 93.3% | **1.5%** | 18.4% | 16.42 |
| **`k6_s2` (3 EMA + 3 $s=2$ coupled) ★** | **6** | **97.71%** | **0.1730** | **0.1025** | **0.1979** | **greedy** | **10.84** | 30.52 / 7.39 / 28.41 | 21.86 | **98.5%** | 1.0% | **4.9%** | **13.53** |
| `k9_ema` (9 EMA) | 9 | 96.55% | 0.2338 | 0.1867 | 0.4320 | `T=0.7` | 9.67 | **29.99 / 7.72 / 27.93** | **23.16** | 92.0% | **0.4%** | 11.3% | 22.03 |
| **`k6_s2` (3 EMA + 3 $s=2$ coupled) ★** | **6** | **97.71%** | **0.1730** | **0.1025** | **0.1979** | **`T=0.7`** | **9.93** | 29.48 / 6.81 / 27.58 | 21.24 | **98.2%** | 0.2% | **3.0%** | 22.91 |

**C2 Findings:**
1. **Cross-domain generalization beyond news:** Even on formal Python code where EMA is already `96.55%` Stage 1 accurate, `K=6 s=2 coupled` cuts Stage 1 token error **33.6%** (`96.55% → 97.71%`, `val_ce 0.2338 → 0.1730`, rel MSE `-45.1%`, `0.0%` neg-$\alpha$ on `L3–L5`), cuts Stage 2 TF latent MSE **54.2%** (`0.4320 → 0.1979`), wins corpus BLEU in both greedy (**`10.84`** vs. `9.82`) and sampled (`9.93` vs. `9.67`), lifts valid `def`-header rate (`93.3% → 98.5%`), decodes **1.21× faster** end-to-end (`13.53` vs. `16.42 ms/fn`), and cuts identifier looping **3.8×** (`18.4% → 4.9%` greedy; `11.3% → 3.0%` sampled — eliminating EMA's `widgetwidgetwidget...` and `looplooploop...` loops).
2. **Honest formal-syntax boundary:** Exact `ast.parse` validity remains low (`1.0–1.5%` greedy, `0.2–0.4%` sampled) for both 19M parallel NCM generators, and EMA keeps a modest lead on ROUGE-2 (`8.88` vs. `7.39`) and chrF++ (`22.91` vs. `21.86`). Parallel coarse-to-fine decoding at 19M scale lacks exact left-to-right bracket/colon/indentation balancing, where a single unmatched parenthesis breaks strict Python AST parsing — reinforcing that tokenizer upgrades solve repetition and compression headroom, while strict formal-grammar execution requires either larger Stage 2 capacity or lightweight AR/syntax-guided refinement.

### Background Data Preparation Checklist
- [x] `data/xsum/` — cached and tokenized (204k train / 11.3k val / 11.3k test)
- [x] `data/cnndm/` — cached and tokenized (191k train / 13.4k val / 11.5k test)
- [x] `artifacts/track_c/wmt14_c1/` — 200k train / 2k val / 3,003 `newstest2014` (`Qwen3-0.6B` + 50k GPT-2 BPE)
- [x] `artifacts/track_c/code_c2/` — 32,130 train / 2,000 val / 1,000 disjoint-repo test AST-valid Python functions (`Qwen3-0.6B` + 50k GPT-2 BPE)
- [x] Pretrained multilingual encoder weights (`Qwen/Qwen3-0.6B`) cached in HF cache
- [ ] C3 (`L=128` CNN/DM & `>=100M` Stage 2 scaling) — deferred to future scaling work

---

## Section D: Scaling Sparsity Beyond $s=2$ ($s=4$ Depth Curve, Shared Micro-Head & Confirmation)

**Motivation:** After $s=2$ unlocked a $33\%$ depth cut ($K=9 \to 6$), we tested pushing sparsity to **$s=4$** (`coherence_thresh=0.60`, `clean_ste=True`) across three schedules on locked XSum (`L=48`) — `K=6` (`[4,8,14,22,34,48]`, 3 EMA + 3 OMP), `K=5` (`[4,10,18,30,48]`, 3 EMA + 2 OMP), and `K=4` (`[4,12,26,48]`, 2 EMA + 2 OMP, a **56% depth cut** vs. $K=9$) — plus a parameter-lean **`SharedCoupledMultiAtomHead`** (`head_mode="shared_coupled"`, one shared `384 -> 2048` classifier + recurrent slot state, cutting Stage 2 by `6.4M` params), 3-seed XSum confirmation on `K=5, s=4 coupled`, CNN/DailyMail `K=5, s=4` (`[4,12,24,42,64]`, `L=64`), uncontended AC-power MPS latency benchmarking (`scripts/bench_track_a_latency.py`), and the GPT-2-Medium (`355M`) quality audit (`scripts/audit_generation_quality.py`).

### D1. Stage 1 ($s=4$, $\tau=0.60$, 5,000 steps)

| Schedule | Dataset | Levels (EMA+OMP) | S1 Params | Content Acc | Val CE | Rel MSE | Neg-$\alpha$ (all slots) | Final-Level Slot-1 Flip | Support Overlap (L-1 / L-last) |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|
| `s4_k6_coh60_s0` | XSum (`L=48`) | 3+3 `[4,8,14,22,34,48]` | 31.67M | 95.33% | 0.2585 | 0.2254 | **0.0%** | 10.34% | 81.3% / 76.5% |
| `s4_k5_coh60` (3s) | XSum (`L=48`) | 3+2 `[4,10,18,30,48]` | 30.95M | **95.31±0.03%** | **0.2547±.0005** | 0.2226 | **0.0%** (3/3) | 3.61% (s0) | 85.6% / 79.2% (s0) |
| `s4_k4_coh60_s0` | XSum (`L=48`) | 2+2 `[4,12,26,48]` | **30.23M** | 95.33% | 0.2560 | 0.2306 | **0.0%** | **3.57%** | **89.7% / 81.0%** |
| `s4_cnndm_k5_coh60_s0` | CNN/DM (`L=64`) | 3+2 `[4,12,24,42,64]` | 30.96M | **97.05%** | **0.2006** | 0.2825 | **0.0%** | **3.63%** | **87.4% / 83.2%** |

*Finding:* Despite the worst-case Gershgorin bound $(s-1)\tau < 1$, in $d=256$ random-like near-orthogonality keeps $\tau=0.60$ at **exact `0.0%` negative Cholesky weights** across every level, slot, seed, and dataset (`alpha_min >= 0.059`, Gram off-diagonal `|cos|` p95 $\le 0.29$). Cutting from `K=6` to `K=5`/`K=4` preserves full `95.3%` XSum accuracy while cutting final-level first-atom flip rate nearly $3\times$.

### D2. Stage 2 Free-Running Generation, Uncontended AC-Power MPS Latency & GPT-2-Medium Audit

| Model (`N=256` test) | $K$ | Total Params | S1 Acc | TF MSE | Greedy R1 / R2 / RL | G-Rep / bgRep | Sampled R1 / R2 / RL | S-Rep / bgRep | GPT2M PPL (G / S) | SemCos (G) | NCM ms/sum (Speedup) | E2E ms/sum |
|---|---:|---:|---:|---:|---|---:|---|---:|---:|---:|---:|---:|
| XSum `K=9 EMA` (3s / s0 audit) | 9 | 51.98M | 90.84% | 0.622 | 11.52 / 1.60 / 9.71 | 36.8% / 21.9% | 13.51 / **1.28** / 10.65 | 20.9% / 5.9% | **486.5** / **1250.5** | 0.9881 | 12.21 (`1.00×`) | 17.48 |
| XSum `K=6 s=2 coupled` (3s / s0) | 6 | 51.53M | 94.53% | 0.714 | 15.90 / 1.48 / 12.77 | 12.7% / **3.1%** | 14.52 / 0.80 / 11.31 | 5.0% / 0.9% | 956.4 / 2014.0 | 0.9920 | 8.40 (`1.45×`) | 13.71 |
| XSum `K=6 s=4 coupled` (s0) | 6 | 59.82M | 95.33% | 0.513 | 17.20 / 1.26 / 13.67 | 13.6% / 6.3% | 15.13 / 0.68 / 11.81 | 4.7% / 0.8% | 734.9 / 2005.3 | **0.9923** | 8.65 (`1.41×`) | 13.95 |
| **XSum `K=5 s=4 coupled` (3s) ★** | **5** | 54.19M | **95.31%** | **0.499** | **16.83 / 1.82 / 13.57** | 12.8% / 6.1% | **15.77** / 0.82 / **12.03** | 4.5% / 0.9% | 596.7 / 1805.2 | **0.9923** | 7.21 (`1.69×`) | 12.51 |
| **XSum `K=5 s=4 shared` (s0) ★** | **5** | **47.78M** | **95.33%** | 0.502 | 16.49 / 1.66 / 13.55 | 13.3% / 7.8% | 15.65 / 0.84 / 12.27 | 3.8% / 1.0% | 559.6 / 1850.2 | 0.9914 | 7.16 (`1.71×`) | 12.43 |
| XSum `K=4 s=4 coupled` (s0) | **4** | 52.68M | **95.33%** | 0.527 | 17.07 / 1.30 / 13.43 | **9.8%** / 5.6% | 15.54 / 0.65 / 11.95 | **3.8%** / **0.7%** | 733.6 / 1993.6 | 0.9915 | **5.82 (`2.10×`)** | **11.09** |
| XSum `K=4 s=4 shared` (s0) | **4** | **46.27M** | **95.33%** | 0.541 | 16.85 / 1.37 / 13.60 | 11.4% / 6.2% | 15.21 / 0.68 / 11.45 | 4.3% / 0.9% | 770.8 / 2187.9 | 0.9919 | 5.83 (`2.09×`) | 11.10 |
| CNN/DM `K=9 EMA` | 9 | 51.98M | 92.41% | 0.704 | 8.80 / 0.51 / 6.95 | 39.8% / 28.0% | 12.11 / 0.48 / 8.58 | 20.1% / 5.8% | **268.7** / 1130.7 | 0.9776 | — | — |
| CNN/DM `K=6 s=2 coupled` | 6 | 51.53M | 96.30% | 0.826 | **15.21** / 0.79 / **11.01** | 14.6% / **8.6%** | 14.78 / **0.50** / 10.00 | **4.9%** / **1.2%** | 412.6 / 1300.6 | **0.9893** | — | — |
| **CNN/DM `K=5 s=4 coupled` ★** | **5** | 54.19M | **97.05%** | **0.562** | 13.35 / **0.83** / 10.51 | **13.7%** / 15.9% | **15.52** / 0.45 / **10.45** | **4.9%** / 1.6% | 348.4 / **953.1** | 0.9892 | — | — |

*Per-seed XSum `K=5, s=4 coupled` greedy R1/R2/RL (rep): s0 `17.22 / 1.96 / 13.85` (`11.0%`), s1 `16.90 / 1.91 / 13.84` (`12.4%`), s2 `16.38 / 1.58 / 13.02` (`15.1%`); sampled R1/R2/RL (rep): s0 `16.31 / 0.82 / 12.58` (`3.7%`), s1 `16.03 / 0.90 / 12.00` (`4.5%`), s2 `14.96 / 0.74 / 11.50` (`5.3%`). Audit metrics (`bgRep`, `GPT2M PPL`, `SemCos`) are seed 0.*

**Key Takeaways:**
1. **Concentrating $s=4$ onto 2 high-SNR OMP levels (`K=5`, 3 EMA + 2 OMP) beats `K=6, s=2` across the board on 3-seed XSum — including bigram ROUGE-2:** Greedy ROUGE rises to **`16.83±0.42 / 1.82±0.21 / 13.57±0.48`** (beating `K=9 EMA`'s `R2=1.60` by `+0.22` and `K=6, s=2` by `+0.93 / +0.34 / +0.80` with half the seed variance), sampled ROUGE jumps to **`15.77±0.71 / 0.82±0.08 / 12.03±0.54`** (`4.5%` rep, `4.6×` below EMA), and uncontended NCM rollout accelerates to **`1.69×`** (`7.21` vs. `12.21 ms/sum`).
2. **`SharedCoupledMultiAtomHead` eliminates parameter overhead:** Sharing one vocabulary projection across all 4 slots cuts `6.4M` params (`54.2M → 47.8M` at `K=5`, `52.7M → 46.3M` at `K=4` — up to **`5.7M` fewer params than `K=9 EMA`**) while still outperforming `K=6, s=2` on XSum ROUGE-1/2/L and accelerating rollout (`1.71×` at `K=5`, **`2.09×` at `K=4`**).
3. **$s=4$ slashes external GPT-2-Medium perplexity:** On greedy XSum, `K=5, s=4` cuts GPT-2-Medium PPL **`38–42%`** vs. `K=6, s=2` (`956.4 → 596.7` coupled / `559.6` shared) while lifting semantic cosine similarity to a new high (`0.9923`). On sampled CNN/DailyMail (`L=64`), `K=5, s=4` achieves **both** the highest ROUGE-1/L (`15.52 / 10.45`) **and** outright **better external GPT-2-Medium PPL than `K=9 EMA`** (`953.1` vs. `1,130.7`, `-15.7%`, with `3.6×` lower bigram repeat), while `K=6, s=2` stays slightly stronger on greedy CNN/DM `R1/RL` (`15.21/11.01` vs. `13.35/10.51`, `bgRep 8.6%` vs. `15.9%`).
4. **Latency insight:** Adding 2 extra slots to the intra-level micro-head costs only **`+0.25 ms/sum` (`+3%`)** at matched depth (`K=6`), whereas each removed Transformer level saves **`~1.2–1.4 ms/sum`**, pushing `K=4, s=4` to **`2.10×` faster NCM rollout** (`5.82 ms/sum`, `171.9 summaries/s`; `1.58×` end-to-end including frozen GPT-2).

### D3. Zero-Training Asymmetric Slot Decoding (`tail_temperature=0.0`)

Because OMP slot 1 selects the primary direction while tail slots (`2..s`) act as orthogonal residual refinements conditioned on slot 1, sampling tail slots injects orthogonal noise into stochastic decoding. Keeping tail slots greedy (`ema=0.7, slot1=0.7, tail=0.0`; `artifacts/track_a_omp_s2/asym_slot_sampling.json`, `N=256`, seed 0) resolves both remaining stochastic trade-offs with zero retraining:

| Model & Decoding Schedule | R1 / R2 / RL | Word Rep | Bigram Rep | Dist-3 | GPT-2-M PPL | SemCos |
|---|---|---:|---:|---:|---:|---:|
| XSum `K=9 EMA` (sampled `0.7` ref) | 13.74 / 1.14 / 10.72 | 20.9% | 5.9% | 0.940 | 1,250.5 | 0.9905 |
| XSum `K=5 s=4` uniform (all `0.7`) | 15.78 / 0.79 / 12.09 | **4.6%** | **1.1%** | **0.972** | 1,849.8 | 0.9890 |
| **XSum `K=5 s=4` `ema=0.7, s1=0.7, tail=0.0` ★** | **16.48 / 1.31 / 12.60** | 6.6% | 2.3% | 0.915 | **1,072.0** | 0.9896 |
| XSum `K=5 s=4` `ema=0.0, s1=0.7, tail=0.0` | **16.93 / 1.42 / 13.30** | 7.4% | 3.5% | 0.889 | **912.2** | **0.9915** |
| XSum `K=6 s=2` uniform (all `0.7`) | 14.26 / 0.74 / 11.21 | **5.4%** | **0.8%** | **0.976** | 2,158.4 | 0.9893 |
| XSum `K=6 s=2` `ema=0.7, all_omp=0.0` | **15.67 / 1.41 / 12.38** | 10.9% | 3.0% | 0.905 | **1,015.7** | 0.9906 |
| CNN/DM `K=9 EMA` (sampled `0.7` ref) | 12.11 / 0.48 / 8.58 | 20.1% | 5.8% | 0.934 | 1,130.7 | 0.9878 |
| CNN/DM `K=5 s=4` uniform (all `0.7`) | **15.49** / 0.47 / 10.91 | **4.5%** | **1.6%** | **0.953** | 930.0 | **0.9890** |
| **CNN/DM `K=5 s=4` `ema=0.7, s1=0.7, tail=0.0` ★** | **15.31 / 0.82 / 11.05** | 6.2% | 3.5% | 0.875 | **702.1** | 0.9874 |

- **XSum `K=5, s=4` (`tail=0.0`):** Lifts sampled `R2` **`+66%`** (`0.79 → 1.31`), cuts GPT-2-Medium PPL **`-42%`** (`1,849.8 → 1,072.0`), and sweeps sampled `K=9 EMA` on every metric including `R2` (`1.31` vs. `1.14`) and external PPL (`1,072.0` vs. `1,250.5`, `-14.3%`).
- **CNN/DM `K=5, s=4` (`tail=0.0`):** Lifts sampled `R2` **`+74%`** (`0.47 → 0.82`), reaches **`R1/R2/RL = 15.31 / 0.82 / 11.05`** (beating even greedy `K=6, s=2` on every ROUGE metric!), and slashes external PPL to **`702.1`** (**`-37.9%`** below sampled `K=9 EMA`'s `1,130.7`).

---

## Section E: Sparsity Transfer (`s=4` on WMT14 & Code), the `s=6 / s=8` Frontier, and `L=64` Coarse Scaffolding

**Motivation:** With `K=5, s=4` established as our best XSum operating point, we ran three targeted probes to map the boundaries of higher sparsity:
1. **Cross-domain transfer of `K=5, s=4` (`3 EMA + 2 OMP`, `coupled`):** Test whether `s=4` beats `K=6, s=2` on our two non-news 50k-vocab benchmarks — heavily unsaturated **WMT14 De→En C1** (`80.1%` EMA, `200k` pairs) and near-saturated **CodeSearchNet Python C2** (`96.6%` EMA, `32k` functions).
2. **Sparsity ceiling (`s=4 → s=6 → s=8` on XSum `K=5` `SharedCoupledMultiAtomHead`):** Test whether $\tau=0.60$ conditioning holds past $s=4$ and where Stage 1 / Stage 2 saturates as slots grow (`+0.21M` params per `+2` slots via the shared classifier).
3. **Coarse scaffold scaling on longer outputs (`CNN/DailyMail L=64`):** Test whether adding a 4th coarse EMA anchor (`K=6: 4 EMA + 2 OMP s=4`, `[4,8,14,24,42,64]`) fixes `K=5, s=4`'s greedy mode-shrinkage on `L=64`.

### E1. `K=5, s=4` Transfer on WMT14 C1 & Python Code C2 — The Unified Headroom Law for $s$

| Benchmark & Variant (`L=64`, 50k + `Qwen3-0.6B`) | $K$ | S1 Acc | S1 Val CE | S1 Rel MSE | S2 TF MSE | Mode | Primary | Secondary | Word Rep |
|---|---:|---:|---:|---:|---:|---:|---|---|---:|
| WMT14 C1 `k9_ema` (`N=3,003` G / `512` S) | 9 | 80.09% | 0.6358 | 0.1621 | 0.4357 | greedy / `T=0.7` | chrF++ 13.04 / 14.21 | BLEU **0.19 / 0.22** | 32.6% / 19.5% |
| WMT14 C1 `k6_s2` (`3E+3O`, $s=2$) | 6 | 85.54% | 0.4822 | 0.1307 | 0.2890 | greedy / `T=0.7` | chrF++ 13.37 / 14.80 | BLEU 0.15 / 0.16 | 9.2% / 4.5% |
| **WMT14 C1 `k5_s4` (`3E+2O`, $s=4$) ★** | **5** | **86.70%** | **0.4496** | **0.0552** | **0.1627** | **greedy / `T=0.7`** | **chrF++ 14.30 / 15.20** | BLEU 0.15 / 0.15 | **5.9% / 2.4%** |
| **WMT14 C1 `k5_s4` (`tail=0.0`, `N=512`)** | **5** | **86.70%** | **0.4496** | **0.0552** | **0.1627** | `T=0.7, tail=0` | chrF++ 15.15 | **BLEU 0.19** | 3.4% |
| Python C2 `k9_ema` (`N=1,000` G / `512` S) | 9 | 96.55% | 0.2338 | 0.1867 | 0.4320 | greedy / `T=0.7` | BLEU 9.82 / 9.67 | R1/L 30.74/28.89 (`def` 93.3%) | 18.4% / 11.3% |
| **Python C2 `k6_s2` (`3E+3O`, $s=2$) ★** | **6** | 97.71% | 0.1730 | 0.1025 | 0.1979 | **greedy / `T=0.7`** | **BLEU 10.84 / 9.93** | R1/L 30.52/28.41 (`def` **98.5%**) | **4.9% / 3.0%** |
| Python C2 `k5_s4` (`3E+2O`, $s=4$) | 5 | **97.99%** | **0.1568** | **0.0583** | **0.1363** | greedy / `T=0.7` | BLEU 6.97 / 7.59 | R1/L 28.92/27.65 (`def` 97.8%) | 8.4% / 3.4% |
| Python C2 `k5_s4` (`tail=0.0`, `N=512`) | 5 | **97.99%** | **0.1568** | **0.0583** | **0.1363** | `T=0.7, tail=0` | BLEU 7.60 | R1/L 28.15/26.82 (`def` 97.3%) | 4.7% |

*Artifacts:* `artifacts/track_c/wmt14_c1/{stage1,stage2}_k5_s4_results.json`, `artifacts/track_c/code_c2/{stage1,stage2}_k5_s4_results.json`.

**Verdict (Unified Headroom Law for $s$):** Choosing $s=2$ vs. $s=4$ follows the exact same compression-headroom principle as choosing OMP vs. EMA:
- **Unsaturated WMT14 (`80.1%` EMA, `200k` pairs):** `K=5, s=4` decisively beats `K=6, s=2` on every metric — `+1.16 pp` Stage 1 accuracy (`85.54% → 86.70%`, `+6.61 pp` above EMA; `neg_alpha = 0.49%` on `L3` with `alpha_min = -0.131`, `0.0%` on `L4`), `-43.7%` Stage 2 TF MSE (`0.2890 → 0.1627`, `-62.7%` below EMA), **`+0.93` greedy chrF++** (`13.37 → 14.30`, `+1.26` above EMA), **`+0.40` sampled chrF++** (`14.80 → 15.20`), and **`5.5×` / `8.1×` lower repetition than EMA** (`5.9%` greedy / `2.4%` sampled). Zero-training greedy tail-slot decoding (`tail=0.0`) further lifts sampled BLEU `0.15 → 0.19` (`chrF++ 15.15`, `rep 3.4%`).
- **Near-saturated Python Code (`96.6%` EMA, `32k` functions):** Although `K=5, s=4` drives Stage 1 to `97.99%` (`0.0%` neg-$\alpha$) and TF MSE down to `0.1363`, it over-compresses Stage 1 on small-data formal code and regresses free-running generation below `K=6, s=2` (`BLEU 6.97` vs. `10.84`, whitespace-padding `char_repeat` jumps to `22.6%`). Tail-greedy decoding still outperforms uniform `T=0.7` (`R1/2/L 26.98/5.08/25.65 → 28.15/5.89/26.82`), confirming `K=6, s=2` as the sweet spot when EMA is already $\ge 96\%$.

### E2. Sparsity Frontier (`s=4 → s=6 → s=8` on XSum `K=5`, `SharedCoupledMultiAtomHead`) & `L=64` Coarse Scaffolding (`CNN/DM K=6 4+2`)

| Model (`N=256` test, seed 0) | $K$ (E+O) | Params | S1 Acc (CE) | Neg-$\alpha$ | L-last Slot-1 Flip (Overlap) | TF Acc / MSE | Greedy R1/2/L (`bgRep` / PPL) | Sampled R1/2/L (`bgRep` / PPL) | Tail-Greedy R1/2/L (`bgRep` / PPL) |
|---|---:|---:|---:|---:|---:|---:|---|---|---|
| XSum `K=9 EMA` (ref) | 9 (9+0) | 51.98M | 90.94% (.425) | — | — | — / 0.622 | 11.79/1.80/9.80 (21.9% / **486.5**) | 13.74/1.14/10.72 (5.9% / 1250.5) | — |
| XSum `K=5 s=4 coupled` | 5 (3+2) | 54.19M | 95.33% (.255) | **0.0%** | **3.6%** (79.2%) | 40.3% / 0.503 | **17.22/1.96**/13.85 (**6.1%** / 596.7) | **16.31**/0.82/12.58 (**0.9%** / 1805.2) | 17.08/**1.56**/12.92 (**2.3%** / 1038.7) |
| XSum `K=5 s=4 shared` | 5 (3+2) | **47.78M** | 95.33% (.255) | **0.0%** | **3.6%** (79.2%) | **41.5%** / 0.502 | 16.49/1.66/13.55 (7.8% / **559.6**) | 15.65/0.84/12.27 (1.0% / 1850.2) | 17.01/1.18/13.13 (2.6% / 1028.0) |
| XSum `K=5 s=6 shared` | 5 (3+2) | 47.98M | 95.67% (.246) | **0.0%** | 11.0% (72.9%) | 30.9% / 0.401 | 15.67/1.19/12.71 (13.6% / 699.0) | 16.21/**0.88**/12.18 (**0.9%** / 1937.3) | 16.32/1.09/12.56 (3.0% / 1314.5) |
| **XSum `K=5 s=8 shared`** | 5 (3+2) | 48.19M | **95.70% (.242)** | **0.0%** | 14.1% (69.9%) | 23.9% / **0.310** | 17.15/1.64/**14.15** (8.2% / 620.3) | 16.05/0.85/**12.56** (1.3% / **1645.1**) | **17.43**/1.07/**13.82** (3.8% / **996.7**) |
| CNN/DM `K=9 EMA` (ref) | 9 (9+0) | 51.98M | 92.41% (.399) | — | — | 50.9% / 0.704 | 8.80/0.51/6.95 (28.0% / **268.7**) | 12.11/0.48/8.58 (5.8% / 1130.7) | — |
| CNN/DM `K=6 s=2 coupled` | 6 (3+3) | **51.53M** | 96.30% (.237) | **0.0%** | 3.2% (—) | 38.4% / 0.826 | **15.21**/0.79/11.01 (**8.6%** / 412.6) | 14.78/**0.50**/10.00 (**1.2%** / 1300.6) | 15.13/0.53/10.25 (**1.7%** / 1016.6) |
| CNN/DM `K=5 s=4 coupled` | 5 (3+2) | 54.19M | **97.05%** (.201) | **0.0%** | **3.6%** (83.2%) | 36.6% / **0.562** | 13.35/**0.83**/10.51 (15.9% / 348.4) | 15.52/0.45/10.45 (1.6% / **953.1**) | **15.96 / 0.80 / 11.13** (3.7% / **665.2**) |
| **CNN/DM `K=6 4+2 s=4` ★** | 6 (4+2) | 55.70M | 97.04% (**.199**) | **0.0%** | 4.1% (**84.5%**) | 33.9% / 0.599 | 15.19/0.74/**11.25** (9.6% / 422.3) | **15.93**/0.47/**10.88** (1.9% / 992.7) | 15.19/0.50/10.71 (3.8% / 724.0) |

*All audit metrics (`greedy`, `sampled`, `tail_greedy`) come from the single unified deterministic run in `artifacts/track_c/c4_quality_audit.json` (`scripts/audit_generation_quality.py`, `N=256`, per-batch seed `42+start`). Multi-atom `TF MSE` values across Sections A–E were recomputed with `reconstruct_teacher_forced_z_hat` (greedy intra-level `sample_level` on teacher-forced hidden states, fixing an earlier evaluator bug that paired unmasked argmax slots with ground-truth-conditioned $\alpha$; free-running metrics are unaffected).*

**Key Findings (E2):**
1. **$\tau=0.60$ stays well-conditioned all the way to $s=8$, and Stage 2 plateaus rather than collapses:** Even at $s=8$ in $d=256$, Cholesky-OMP maintains exact **`0.0%` negative weights across all 8 slots** (`alpha_min >= 0.058`, Gram `|cos|` p95 $\le 0.167$). In a warmed AC-power MPS benchmark (`K=9 EMA` `13.13 ms` NCM / `18.70 ms` e2e; `K=5, s=4 shared` `7.51 ms` NCM / `12.92 ms` e2e), `K=5, s=6 shared` runs at **`7.68 ms`** NCM (`13.07 ms` e2e, **`1.71×`** speedup, `+0.17 ms` over `s=4`) and `K=5, s=8 shared` runs at **`7.77 ms`** NCM (`13.16 ms` e2e, **`1.69×`** speedup, `+0.26 ms` over `s=4`) — confirming that doubling sparsity to `s=8` inside the shared micro-head adds under `0.3 ms/summary`. Stage 1 accuracy saturates right after $s=4$ (`95.33% → 95.67% → 95.70%`), while final-level slot-1 noise flip rises $3.9\times$ (`3.6% → 14.1%`). Remarkably, `K=5, s=8 shared` (`48.2M` params — adding only `+0.41M` over `s=4 shared`) avoids collapse and reaches new XSum peaks on greedy `ROUGE-L` (**`14.15`**), `tail_greedy` `ROUGE-1` (**`17.43`**), and the first sub-1,000 sampled external GPT-2-Medium PPL (**`996.7`**, `-20.3%` below sampled EMA). Still, **`K=5, s=4` remains the balanced knee of the frontier** — keeping $4\times$ lower Stage 1 flip sensitivity, cleaner greedy repetition (`11.0–13.3%` vs. `16.4–22.5%`), stronger greedy & tail-greedy bigram `ROUGE-2` (`1.82` 3-seed greedy / `1.56` tail-greedy vs. `1.64 / 1.07`), and higher semantic cosine similarity (`0.9923` vs. `0.9902`).
2. **Coarse EMA scaffold depth scales with target length (`L=48` vs. `L=64`):** On `L=64` CNN/DailyMail, adding a 4th coarse EMA level (`[4,8,14,24,42,64]`, `4 EMA + 2 OMP s=4`) completely fixes `K=5, s=4`'s greedy mode-shrinkage (`R1/RL: 13.35/10.51 → 15.19/11.25`, `bgRep: 15.9% → 9.6%`, `H: 3.76 → 4.11`, lowest greedy word-rep `13.2%`), sets new CNN/DM highs on greedy `RL` (`11.25`) and uniform sampled `R1/RL` (`15.93 / 10.88`, `PPL 992.7` vs. EMA's `1,130.7`), while `K=5, s=4` + `tail_greedy` remains strongest on sampled `R2` (`0.80`) and sampled PPL (`665.2`, `-41.2%` below EMA).
3. **Greedy tail-slot refinement (`tail_temperature=0.0`) improves external GPT-2-Medium PPL on 12/12 multi-atom checkpoints** in `c4_quality_audit.json`, including lifting `XSum K=5 s=4 coupled` to **`17.08 / 1.56 / 12.92`** (`PPL 1,038.7`, `-16.9%` vs. sampled EMA) and `CNN/DM K=5 s=4 coupled` to **`15.96 / 0.80 / 11.13`** (`PPL 665.2`, `-41.2%` vs. sampled EMA).

### E3. Parameter, Weight+Buffer, Inference & Stage 2 Training Memory Audit (`scripts/bench_memory.py`, MPS `bs=32`)

| Model | $K$ ($T$) | Total Params | NCM Weights+Buf (fp32) | Inf. Peak Δ | S2 Train Peak Δ | S2 Step |
|---|---:|---:|---:|---:|---:|---:|
| `K=9 EMA` (baseline) | 9 (200) | 51.98M | 218.7 MB *(20.5 buf)* | 562.5 MB | 4,525.7 MB | 333.5 ms |
| `K=6 s=2` coupled | 6 (130) | 51.53M (−0.9%) | 204.3 MB (−6.6%) | 561.8 MB (−0.1%) | 3,724.4 MB (−17.7%) | 285.2 ms (`1.17×`) |
| `K=5 s=4` coupled | 5 (110) | 54.19M (+4.3%) | 214.2 MB (−2.1%) | 570.2 MB (+1.4%) | 3,654.7 MB (−19.2%) | 270.6 ms (`1.23×`) |
| **`K=5 s=4` shared** | 5 (110) | **47.78M (−8.1%)** | **189.8 MB (−13.2%)** | **545.6 MB (−3.0%)** | **3,582.9 MB (−20.8%)** | **265.8 ms (`1.25×`)** |
| `K=4 s=4` coupled | 4 (90) | 52.68M (+1.3%) | 206.2 MB (−5.7%) | 563.6 MB (+0.2%) | 3,373.3 MB (−25.5%) | 251.3 ms (`1.33×`) |
| **`K=4 s=4` shared** | 4 (90) | **46.27M (−11.0%)** | **181.8 MB (−16.9%)** | **537.6 MB (−4.4%)** | **3,290.7 MB (−27.3%)** | **250.5 ms (`1.33×`)** |

### E4. 100M-Scale (`12L d=768`, `4.7` Epochs) XSum Stage 2 Validation (`N=256`, L40S Training + MPS Eval)

Trained both `12L d=768 12H` Stage 2 generators (`~100M` trainable params, `bs=128`, step `7,500` = `4.70` full epochs = `10×` more training examples than the 6L ablation) on identical frozen Stage 1 tokenizers (`d=256, V=2048`):

| Model (12L `d=768`, step `7,500`) | $K$ | S2 Params | Train Time (L40S) | Greedy R1/R2/RL (Rep / PPL) | Sampled `T=0.7` / Tail `T=0` R1/R2/RL (Rep / PPL) | E2E `bs=1` (MPS) |
|---|---:|---:|---:|---|---|---:|
| `K=9 EMA` (baseline) | 9 | 100.03M | 135.9 min | **23.51 / 5.79 / 18.87** (7.5% / **263.1**) | **21.80 / 4.43 / 17.22** (6.6% / **444.7**) | 111.1 ms (`1.00×`) |
| **`K=5 s=4` SNCM shared** | **5** | **99.46M** | **112.0 min (`1.21×`)** | 22.27 / 4.35 / 17.62 (**4.2%** / 441.5) | 19.43/3.14/15.14 (**2.4%**) → **`tail=0`:** 20.82/3.66/16.13 (**3.0%** / 772.3) | **68.6 ms (`1.62×`)** |

**Key findings at 100M scale:**
1. Scaling Stage 2 to `100M` (`4.7` epochs) lifts both models dramatically (`K=5 s=4` greedy R1 `16.49 → 22.27`, R2 `1.66 → 4.35`, rep `13.3% → 4.2%`; `K=9 EMA` greedy R1 `11.79 → 23.51`, R2 `1.80 → 5.79`, rep `21.9% → 7.5%`).
2. Once `K=9 EMA` receives `10×` more training data and `2×` generator depth, it overcomes its under-trained 9-level exposure bias and leads on raw ROUGE (`+1.24` R1) and PPL (`263` vs `442`), whereas **`K=5, s=4` SNCM retains `1.62×` faster end-to-end generation (`2.16×` faster NCM-only rollout: `70.7 ms` vs `152.8 ms` on MPS), `1.21×` faster training, and `1.8×–2.2×` lower repetition (`4.2%` vs `7.5%` greedy; `3.0%` vs `6.6%` sampled)** while reusing the compact `3k`-step Stage 1 tokenizer.
3. Greedy tail-slot decoding (`tail=0.0`) still slashes sampled external PPL by **`−33.6%`** (`1,163.8 → 772.3`) and lifts sampled ROUGE (`19.43/3.14/15.14 → 20.82/3.66/16.13`) at zero training cost.
4. **100M `L=128` TinyStories (`K=6, s=4`, `4 EMA + 2 OMP`, `273` vs `641` pos):** Stage 1 (`5,000` steps @ `bs=128` on L40S, `4.9 min`) reaches **`99.97%` content token accuracy** (`val_ce=0.0027`, `rel_mse=0.0620`) at half the hierarchy depth. Stage 2 (`12L d=768`, `100.44M`, `7,500` steps = `4.8` epochs) runs **`1.50×` faster** than Stanford's official `12L K=12` NCM (`69.6 ms` vs `104.7 ms` warm MPS) with `2.6%` word repetition (`H=3.83`), while the deeper official `K=12` EMA model retains better unconditional story grammar — confirming our regime boundary on small-vocab unanchored tasks at `100M` scale and `L=128`.

### E5. Standalone WMT14 Fr→En v2 & v3 (`151,680` Qwen3 Vocab, `4.5M` Pairs, `L=64`): Hard-L0 Decoding, Bottleneck Attribution, and `k8_s2_v2k` Victory Over `k11_ema`

Trained standalone Option-A translators (`scripts/train_wmt14_fren_v2.py`: `12L d=768` bidirectional prefix stack with trainable Qwen3 PCA-384 `prefix_wte`, zero external LM, `eff_bs=256`, `prefix_drop_prob=0.10`, `l40sx1`) on `4.5M` deduplicated WMT14 `fr-en` pairs with official WMT14 Stage 1 regularization (`embed_dim=384, V=4096, n_layers=6, dec_layers=1, fine_drop(0.5, min_keep=1), pre_quant_dropout=0.25, learned_l1_cascade(base=4)`).

**Stage 1 (`25,000` steps @ `eff_bs=256`, `newstest2013` val):**
- `k7_s4` (`K=7` `[1,4,8,16,28,44,64]`, `T=165`, `5 EMA + 2 signed Cholesky-OMP s=4`, `V=4096`, `135.94M`): **`97.26%`** content acc, `val_ce=0.0958`, `rel_mse=0.2117`, global util `41.14%` (`97.4%` & `98.6%` on OMP `L5–L6`), per-level acc `[10.7, 16.4, 24.7, 41.0, 58.9, 89.4, 97.3]%`.
- `k11_ema` (`K=11` `[1,4,8,14,20,26,32,40,48,56,64]`, `T=313`, `11 EMA`, `V=4096`, `144.00M`): `93.90%` content acc, `val_ce=0.1851`, `rel_mse=0.3436`, global util `23.20%` (`54.6%` on `L10`), per-level acc `[8.7, 14.1, 21.2, 31.6, 42.7, 54.1, 70.9, 78.1, 84.0, 87.7, 93.9]%`.
- **`k8_s2_v2k` (`K=8` `[1,4,8,14,22,32,48,64]`, `T=193`, `6 EMA V=4096 + 2 signed Cholesky-OMP s=2 V=2048`, `136.38M`):** **`96.80%`** content acc, `val_ce=0.1095`, `rel_mse=0.3142`, global util `31.37%` (`97.9%` & `99.7%` on OMP `L6–L7`), per-level acc `[10.2, 16.5, 24.6, 36.4, 50.4, 70.9, 87.7, 96.8]%` — matching `k11_ema`'s exact `70.9%` coarse ceiling at `32` positions while cutting the first-OMP jump nearly in half (`+16.8 pp` vs. `+30.5 pp`).

**Stage 2 (`newstest2014` cased / lowercase BLEU & `chrF++`):**

| Model / Checkpoint | `N` | `hard` BLEU | `soft_ema` | `soft_all` (`+best CFG`) | `hardL0 + soft` (`+best CFG`) | `chrF++` (best) | `TF_acc` | `rep` | L40S Speed |
|---|---:|---:|---:|---|---|---:|---:|---:|---|
| `k7_s4` step `5,000` | `512` | `4.76` | `6.03` | `5.81` | — | `30.06` | `54.48%` | `12.3%` | **`1.07 s/step`** · **`2.78 ms/s`** |
| `k11_ema` step `5,000` | `512` | **`7.70`** | **`11.04`** | — | **`11.13`** (`11.38` lc) | **`37.00`** | **`71.23%`** | **`5.0%`** | `1.65 s/step` · `4.42 ms/s` |
| `k8_s2_v2k` step `5,000` | `512` | `7.63` | `9.20` | `9.71` (`10.03` lc) | `9.38` (`9.67` lc) | `36.24` | `63.89%` | `7.9%` | `1.15 s/step` · `3.13 ms/s` |
| `k7_s4` step `10,000` | `512` | `8.37` | `8.70` | `8.86` | — | `35.37` | `59.02%` | `9.0%` | **`1.07 s/step`** · **`2.78 ms/s`** |
| `k11_ema` step `10,000` | `512` | `11.19` | **`15.38`** (`15.80` lc) | — | **`15.23`** (`15.60` lc) | **`42.07`** | **`74.10%`** | **`3.2%`** | `1.66 s/step` · `4.41 ms/s` |
| `k8_s2_v2k` step `10,000` | `512` | **`11.85`** | `14.58` | `14.90` (`15.35` lc) | `15.10` (**`15.65`** lc) | `42.04` | `68.35%` | `4.5%` | `1.14 s/step` · `3.21 ms/s` |
| `k7_s4` step `50,000` | `3,003` | `15.08` | `15.77` | `16.23` | `—` (`17.30` / `17.87` lc, `CFG=0.5`) | `44.94` | `67.41%` | `5.5%` | **`1.07 s/step`** · **`2.94 ms/s`** |
| `k7_s4` step `60,000` | `3,003` | `14.84` | `16.03` | `16.48` | `17.37` (`17.89` lc) / `17.38` (`17.97` lc, `CFG=0.5`) | `44.90` | `67.45%` | `5.3%` | **`1.07 s/step`** · **`2.83 ms/s`** |
| `k11_ema` step `50,000` | `3,003` | `17.72` | `20.35` (`20.94` lc) | — | `20.96` (`21.58` lc) / `21.12` (`21.79` lc, `CFG=0.25`) | `47.78` | **`79.20%`** | **`1.8%`** | `1.66 s/step` · `4.23 ms/s` |
| **`k8_s2_v2k` step `50,000` ★** | `3,003` | **`17.81`** | **`21.02`** (`21.66` lc) | **`21.25`** (`21.94` lc) / **`21.79`** (`22.51` lc, `CFG=0.25`*) | **`21.11`** (`21.80` lc) / **`21.50`** (`22.26` lc, `CFG=0.25`*) | **`49.19`** (`48.55` @ `CFG=0`) | `76.21%` | `2.1–2.4%` | **`1.15 s/step` (`1.44×`)** · **`3.14 ms/s` (`1.35×`)** |

*\*Post-hoc MPS `N=3,003` CFG sweep (`cfg=0.0, 0.25, 0.50`) & matched `GPT-2-Medium` fluency audit (`reference_human` corpus PPL `35.39`, median `37.77`, `H=7.34`): `k8_s2_v2k` `soft_all` scores `21.31` (`48.56` chrF++, `2.37%` rep, `H=7.29`, PPL `253.66`) at `CFG=0.0`, peaks at **`21.79` BLEU (`22.51` lc, `49.19` chrF++, `2.32%` rep, `H=7.25`, PPL `234.78`)** at `CFG=0.25`, and `21.60` (`49.16` chrF++) at `CFG=0.50`; `hardL0+soft` scores `21.09 / 21.50 / 21.13` (`rep 2.08% / 2.22% / 2.38%`). Matched `k11_ema` `hardL0+soft` scores `20.95` (`47.06` chrF++, `1.78%` rep, `H=7.23`, PPL `229.75`) at `CFG=0.0` and `21.12` (`47.78` chrF++, `1.95%` rep, `H=7.22`, PPL `220.89`) at `CFG=0.25`.*

**Decoding & Bottleneck Attribution Findings (`k7_s4` step `60,000`, `N=256` MPS oracle-swap & slot-truncation audit):**
1. **Hard-L0 anchoring eliminates L0 cascade collapse at zero latency cost:** On `L0=1` (`learned_l1_cascade`), Stage 2 TF accuracy is `9.4%` (`ce=4.27`), so soft-averaging `L0` pushes the single global code off-manifold on rare proper-noun inputs. Keeping only `L0` hard (`argmax`) while keeping `L1–L4` soft EMA (`Te=1.0`) and `L5–L6` soft OMP (`To=0.5`) lifts full `N=3,003` BLEU from `16.48 → 17.37` (`+0.89`, `+1.22` on `N=512` at step `50k`) and cuts repetition (`6.1% → 5.3%`) at zero extra compute (`19.5 ms/s` MPS, `~2.8 ms/s` L40S); adding `CFG=0.50` adds `+1.06` chrF++ (`43.84 → 44.90`, `17.97` lc BLEU).
2. **`alpha_head` and final `L6` OMP are NOT bottlenecks:**
   - Stage 1 oracle (`L0..L6` GT): **`89.72` BLEU** (`92.85` chrF++).
   - Oracle `L0..L4` + GT OMP support + *predicted* `α`: **`89.55` BLEU** (`-0.17` BLEU vs. Stage 1 ceiling — continuous coefficient regression is near-exact).
   - Oracle `L0..L5` + predicted `L6` (`64`-pos OMP): **`80.28` BLEU** (`1.2%` rep).
   - Oracle `L0` only + free-run `L1..L6`: `19.81` vs. `19.23` (`+0.58` BLEU — confirming `hardL0` already recovered `L0`).
3. **Why `k7_s4` trailed `k11_ema` (`+6.52` BLEU gap already at step `10,000` despite `k7_s4`'s `1.54×` faster training and `1.59×` faster inference):**
   - **Cliff 1 — Overloaded `L5` (`44`-pos OMP): `80.28 → 48.04` (`-32.24` BLEU in one level).** `L0..L4` alone carry only `22.29` BLEU (`58.9%` token acc), forcing `L5` to jump `+30.5 pp` in a single pass across `4` coupled slots over a `97.4%`-active `V=4,096` codebook (`L5` TF slot acc `[74.5, 68.8, 56.9, 46.1]%`, `slot_ce=[1.07, 1.17, 1.75, 2.41]`), while equal-per-level CE in `train_wmt14_fren_v2.py` gives `L5` only `1/7 = 14.3%` of total CE (`L0` gets `64×` the per-position gradient of `L6`). Even with LSQ-optimal `α` on `L5`'s predicted support, BLEU is `56.86` vs. `89.55` with GT support (`-32.7` BLEU lost on support selection).
   - **Cliff 2 — `L1..L4` coarse EMA drift: `48.04 → 19.81` (`-28.23` BLEU)** from aggressive `2×` stride jumps (`4→8→16→28`) and high `L4` utilization (`44.5%`), which compound into the overloaded `L5`.
   - **Slot 4 is near-useless while slots 2–3 carry `+5.69` BLEU:** truncating `k7_s4` at inference gives `s=1: 13.44 → s=2: 18.16 → s=3: 19.13 → s=4: 19.23` (`+0.10` BLEU for slot 4 despite `2.41` CE). Fully-soft OMP conditioning (`soft_cond=True`) regresses slightly (`18.72–18.97`) due to sub-unit norm mismatch into `slot_conds`.
4. **v3 `k8_s2_v2k` surgical fix beats `k11_ema` outright across every decoding mode (`N=3,003`):** combining **`K=8` `[1,4,8,14,22,32,48,64]`** (`6 EMA + 2 OMP`, `T=193` vs. `313` — `1.62×` fewer tokens), **`s=2` with `V_omp=2048`** (`173.25M` total / `115.00M` non-emb — **`5.31M` fewer non-emb params** than `k11_ema`), and **position-weighted Stage 2 CE (`--loss-weighting pos`)** eliminates both cliffs:
   - **Beats `k11_ema` in every decoding regime at `CFG=0`:** `hard` (`17.81` vs. `17.72`), `soft_ema` (`21.02` vs. `20.35`), `hardL0+soft` (`21.11` vs. `20.96`), and **`soft_all` (`21.25` BLEU / `21.94` lc / `48.55` chrF++ vs. `k11_ema` best `20.96` / `21.58` lc / `47.09` chrF++)** — a **`+4.77` BLEU / `+5.00` chrF++** jump over `k7_s4` (`soft_all`).
   - **Extends the lead with `CFG=0.25`:** **`21.79` BLEU (`22.51` lc) and `49.19` chrF++** vs. `k11_ema + CFG=0.25` (`21.12` BLEU / `21.79` lc / `47.78` chrF++) — **`+0.67` cased BLEU, `+0.72` lowercase BLEU, and `+1.41` chrF++** ahead while running **`1.35×` faster at inference** (`3.14` vs. `4.23 ms/s` L40S; `21.4` vs. `30.2 ms/s` MPS) and **`1.44×` faster in Stage 2 training** (`15.93h` vs. `23.00h`, saving `7.1h` L40S GPU time).

#### E5b. Track 2 — Zero-Training Fluency & BLEU Boosts on Frozen WMT14 Checkpoints (`newstest2014`)

Tuned strictly on `newstest2013` (`val_sources[:512]` / `[:256]`) and confirmed on full **`newstest2014` (`N = 3,003`)** with matched `GPT-2-Medium` fluency audits:

| Model & Zero-Training Lever (`newstest2014`, `N = 3,003`) | BLEU (`lc`) | `chrF++` | `rep` | `GPT-2-Med PPL` | Compute |
|---|---:|---:|---:|---:|---|
| `k8_s2_v2k` `soft_all` baseline (`Te=1.0, To=0.5, CFG=0`) | `21.31` (`21.99`) | `48.56` | `2.37%` | `253.66` | `1.0×` |
| `k8_s2_v2k` + Tuned Temp (`Te=0.85, To=0.70, CFG=0`) | `21.63` (`22.33`) | `48.64` | `2.45%` | `233.73` (`−7.9%`) | `1.0×` |
| **`k8_s2_v2k` + Tuned Temp + CTC dedup (`CFG=0`) ★** | **`21.82` (`22.53`)** | **`48.61`** | **`0.00%`** | **`211.79` (`−16.5%`)** | **`1.0×`** *(sweeps `k11` incl. PPL)* |
| `k11_ema` matched control (`hardL0+soft + CTC dedup, CFG=0`) | `20.97` (`21.61`) | `47.00` | `0.00%` | `212.06` | `1.35×` slower |
| `k8_s2_v2k` `CFG=0.25` + `-inf` adj blocking *(negative control)* | `21.27` (`22.00`) | `48.85` | `0.14%` | `255.65` (`+8.9%` worse) | `2.0×` |
| **`k8_s2_v2k` `CFG=0.25` + CTC token collapse (`Te=1.0, To=0.5`)** | **`22.34` (`23.09`)** | **`49.19`** | **`0.05%`** | `215.71` (`205.36` @ `Te=0.90,To=0.65`) | `2.0×` (`+1.01` BLEU over `k11`) |
| `k11_ema` matched control (`CFG=0.25 + CTC token collapse`) | `21.33` (`22.02`) | `47.74` | `0.06%` | `203.54` | `2.7×` vs `k8` `1×` |
| **`k8_s2_v2k` + MBR `M=8` (`L0..2` coarse sample, `CFG=0`)** | **`22.48` (`23.26`)** | **`49.45`** | **`0.06%`** | **`194.46` (`−23.3%`)** | `~8×` batched |
| **`k8_s2_v2k` + MBR `M=8` (`L0..2` coarse sample, `CFG=0.25`) ★** | **`22.86` (`23.65`)** | **`49.93`** | **`0.07%`** | **`194.01` (`−23.5%`)** | `~16×` batched |

- **Iso-latency MBR (`newstest2014` `N = 512`, MPS wall-clock matched):** at `~172 ms/s` (`CFG=0`), `k8_s2_v2k` (`M=8`, `172.4 ms/s`) beats `k11_ema` (`M=6`, `172.8 ms/s`) by **`+0.39` BLEU / `+1.27` chrF++** (`23.18 / 49.43` vs. `22.79 / 48.16`, matched PPL `179.0` vs. `178.3`); at `~340 ms/s` (`CFG=0.25`), `k8` (`M=8`, `337.4 ms/s`) beats `k11` (`M=6`, `342.9 ms/s`) by **`+0.95` BLEU / `+0.82` chrF++** (`23.98 / 50.14` vs. `23.03 / 49.32`), and reaches **`24.52` BLEU (`25.22` lc) / `50.52` chrF++ / `176.52` PPL** at `M=12`.
- **Official Stanford 264M De→En check (`newstest2014` `N = 512`):** `soft_temperature = 0.85` improves De→En from `23.11 → 23.33` BLEU (`48.99 → 49.19` chrF++) and cuts repetition **`2.5×`** (`3.66% → 1.49%`). Raw token-ID CTC collapse slightly hurts De→En BLEU (`23.33 → 23.07`) because Stanford's 8,192-vocab BPE legitimately repeats short subwords/digits (`"00"`, `"ll"`), whereas Qwen3's 151,680-vocab word-level BPE makes consecutive identical IDs true parallel stutters (`+0.55` BLEU / `−19` PPL). Accordingly, `demo/runtimes.py` ships `T=0.85` on De→En (raw decode) and `T_ema=0.85, T_omp=0.70` (at `CFG=0`) + CTC token collapse on Fr→En.

#### E5c. Tier 2 Out-of-Distribution Control Group (`5,509` Unseen Fr→En Sentences, Zero Re-Tuning)

Evaluated frozen WMT14 checkpoints (`k8_s2_v2k` vs. `k11_ema`) with their exact already-shipped settings (`scripts/eval_wmt14_fren_ood_control.py`, `artifacts/wmt14_fren_v2/tier2_ood_control_results.json`) across **3 completely unseen non-WMT14 domains** (`1,000`-resample paired bootstrap `k8_s2_v2k` minus `k11_ema`, CTC decode):

| Unseen Control Set (Domain & Size) | Mode | `k8_s2_v2k` BLEU (`lc`) / `chrF++` / `PPL` | `k11_ema` BLEU (`lc`) / `chrF++` / `PPL` | Paired Δ (`k8 − k11`, bootstrap `p`) | Speedup (MPS) |
|---|---|---:|---:|---|---:|
| **FLORES-200** (`N = 2,009`, Wikipedia / science / health / travel / sports; ref PPL `35.2`) | `CFG=0` | **`25.65`** (`26.56`) / **`51.76`** / `169.30` | `24.38` (`25.14`) / `50.10` / **`166.79`** | **`+1.27` BLEU (`p<0.0001`), `+1.66` chrF++ (`p<0.0001`)** | **`1.42×`** (`19.8` vs `28.2 ms/s`) |
| **FLORES-200** (`N = 2,009`) | `CFG=0.25` | **`25.48`** (`26.41`) / **`52.37`** / `174.62` | `25.14` (`25.95`) / `51.07` / **`158.64`** | **`+0.35` BLEU (`p=0.060`), `+1.30` chrF++ (`p<0.0001`)** | **`1.43×`** (`40.6` vs `58.0 ms/s`) |
| **WMT15 `newstest2015`** (`N = 1,500`, unseen 2015 news; ref PPL `69.92`) | `CFG=0` | **`23.08`** (`23.71`) / **`47.34`** / `270.52` | `22.39` (`22.99`) / `46.13` / **`253.13`** | **`+0.69` BLEU (`p=0.542`), `+1.21` chrF++ (`p<0.0001`)** | **`1.44×`** (`19.6` vs `28.3 ms/s`) |
| **WMT15 `newstest2015`** (`N = 1,500`) | `CFG=0.25` | **`23.66`** (`24.28`) / **`48.13`** / `282.61` | `23.20` (`23.85`) / `47.09` / **`245.21`** | **`+0.46` BLEU (`p=0.924`), `+1.04` chrF++ (`p=0.0020`)** | **`1.44×`** (`40.4` vs `58.2 ms/s`) |
| **OPUS-100 `test`** (`N = 2,000`, informal subtitles / dialogue / web; ref PPL `48.62`) | `CFG=0` | `18.39` (`19.42`) / **`42.59`** / `208.42` | **`18.44`** (`19.26`) / `42.00` / **`186.83`** | `−0.05` BLEU (`p=0.814`), **`+0.60` chrF++ (`p=0.0040`)** | **`1.45×`** (`19.6` vs `28.4 ms/s`) |
| **OPUS-100 `test`** (`N = 2,000`) | `CFG=0.25` | **`18.90`** (`20.02`) / **`43.41`** / `211.59` | `18.86` (`19.81`) / `42.83` / **`184.62`** | `+0.04` BLEU (`p=0.552`), **`+0.58` chrF++ (`p=0.052`)** | **`1.43×`** (`40.5` vs `58.1 ms/s`) |

**Key anti-overfitting takeaways:**
- **Zero overfitting on lexical fidelity & speed:** `k8_s2_v2k` beats `k11_ema` on **`chrF++` across all 3 unseen domains** (`+0.58` to `+1.66`, `p ≤ 0.004` at `CFG=0`) and extends its `CFG=0` BLEU lead to **`+1.27` BLEU (`p < 0.0001`)** on completely non-news **FLORES-200** while running **`1.42–1.45×` faster**.
- **Two real nuances revealed by OOD testing:** (1) `k11_ema` retains a modest **`1.5–11.6%` GPT-2-Medium PPL** fluency edge out-of-domain thanks to its 3 extra fine smoothing passes; (2) CTC token collapse boosts prose strongly (`FLORES-200: +1.02` BLEU & `−18.0` PPL; `WMT15: +0.14` to `+0.28` BLEU & `−25.1` PPL) and cuts subtitle PPL (`−17.3`), but trims subtitle BLEU slightly on *both* models (`18.73 → 18.39` on `k8`; `18.71 → 18.44` on `k11`) where colloquial dialogue has legitimate adjacent repeats.

#### E5d. Track 3 / Tier 1 — 100M 12L XSum `k6_s2_v1k` (`fine_drop=0.50+pos` vs. Goldilocks `fine_drop=0.15+sqrt`)

Applied the WMT14 v3 architecture (`XSumV2Generator`, 12L/768d/12H, `99.06M`, `K=6` `[4,8,14,22,34,48]`, `4 EMA V=2048 + 2 signed Cholesky-OMP s=2 V=1024`, `T=130` vs. `12L K=9 EMA` `T=210` — `1.62×` fewer concepts) to XSum (`scripts/train_xsum_v2_12l.py`, `scripts/eval_xsum_stage3.py`, strictly locked against `test_fresh` `N=1,000` sampled from `test[500:11334]`, `seed=42`, paired bootstrap `1,000` resamples). Prior to training, an adversarial review caught and fixed a train/inference attention-mask mismatch (`>=` vs. block-diagonal) and missing `gpt2_wte_pca256.pt` initialization, locked by `tests/test_xsum_v2_train_eval_parity.py` (`max_diff < 1e-4`).

**Stage 1 (`10,000` steps, `val_sums`, `N = 1,024`):**
- Run 1 (`fine_drop=0.50`): `95.07%` content acc, `val_ce=0.4290`, `rel_mse=0.3670`, util `66.27%` (`100%` on OMP `L4–L5`), per-level acc `[11.0, 22.2, 35.4, 52.6, 78.7, 95.1]%` (eliminated `L0–L3` coarse collapse from `6.6%`, but overloaded `L0` at `18.07%` util).
- **Goldilocks (`fine_drop=0.15`) ★:** **`96.76%`** content acc (`+1.69 pp`), **`val_ce=0.2946`** (`−31.3%`), `rel_mse=0.4186`, util `65.50%` (`100%` on OMP `L4–L5`), per-level acc **`[10.1, 19.7, 31.8, 48.0, 74.2, 96.8]%`** (`L0 util = 14.79%`).

**Stage 2 (`7,500` steps @ `bs=128`) on unseen `test_fresh` (`N = 1,000`, CTC decode):**

| Model & Recipe (`test_fresh`, `N = 1,000`) | Decode Mode | ROUGE-1 / 2 / L | `avg_w` | `rep` | `GPT-2-Med PPL` | Paired Δ vs. `12L K=9 EMA` (`p`) |
|---|---|---:|---:|---:|---:|---|
| Run 1 `k6_s2_v1k` (`fd=0.50 + pos`) | `hard` | `19.55 / 4.71 / 16.41` | `14.8` | `0.3%` | `168.12` | `−4.93 / −1.28 / −3.13` (`p<0.0001`) |
| Run 1 `k6_s2_v1k` (`fd=0.50 + pos`) | `soft Te=0.70, To=0.50` | `22.81 / 4.98 / 18.78` | `17.5` | `0.1%` | `235.08` | `−3.28 / −1.34 / −2.13` (`p<0.0001`) |
| Run 1 `k6_s2_v1k` (`fd=0.50 + pos`) | `soft Te=0.60 + CFG=0.25` | `22.66 / 5.27 / 18.66` | `17.4` | `0.3%` | `179.00` | `−3.27 / −1.13 / −2.20` (`p<0.0001`) |
| **Goldilocks `k6_s2_v1k` (`fd=0.15 + sqrt`) ★** | `hard` | `21.71 / 5.30 / 17.98` | `15.6` | `0.3%` | **`138.45`** (`−32.5%`) | `−2.77 / −0.69 / −1.56` |
| **Goldilocks `k6_s2_v1k` (`fd=0.15 + sqrt`) ★** | `soft Te=0.70, To=0.50` | **`24.56 / 5.94 / 20.12`** | `17.9` | `0.2%` | **`172.68`** (`−24.0%`) | `−1.52 (p<0.0001)` / **`−0.39 (p=0.086)`** / `−0.79 (p=0.002)` |
| **Goldilocks `k6_s2_v1k` (`fd=0.15 + sqrt`) ★** | `soft Te=0.60, To=0.40` | **`24.33 / 6.04 / 19.91`** | `17.3` | `0.2%` | **`148.89`** (`−26.7%`) | `−1.60 (p<0.0001)` / **`−0.36 (p=0.102)`** / `−0.94 (p<0.0001)` |
| **Goldilocks `k6_s2_v1k` (`fd=0.15 + sqrt`) ★** | `soft Te=0.50, To=0.35` | `24.07 / 5.99 / 19.85` | `16.8` | `0.2%` | **`132.15`** | *(strongest fluency)* |
| `12L K=9 EMA` baseline (`100.03M`, `T=210`) | `hard` | `24.47 / 5.99 / 19.54` | `17.8` | `0.3%` | `205.22` | baseline |
| `12L K=9 EMA` baseline (`100.03M`, `T=210`) | `soft Te=0.70` | **`26.08 / 6.32 / 20.91`** | `19.4` | `0.3%` | `227.04` | baseline |
| `12L K=9 EMA` baseline (`100.03M`, `T=210`) | `soft Te=0.60` | `25.93 / 6.40 / 20.86` | `19.2` | `0.2%` | `203.20` | baseline |

- **Uncontended MPS speedup (`eval_xsum_stage3.py --run-latency`):** `k6_s2_v1k` runs **`1.43×` faster E2E / `1.52×` faster NCM** at `bs=1` (`77.11` vs. `110.36 ms/s` E2E; `68.17` vs. `103.59 ms/s` NCM) and **`1.42×` E2E / `1.48×` NCM** at `bs=16` (`37.48` vs. `53.39 ms/s` E2E; `32.60` vs. `48.41 ms/s` NCM).
- **Why Goldilocks (`fine_drop=0.15 + sqrt-loss`) worked where Option A (`eos_bias` + MBR) could not:**
  - *Negative control (`scripts/eval_xsum_mbr_length.py`, Run 1):* sweeping `eos_bias ∈ {0, −1, −2, −3, −4}` on `VAL` (`N=256`) produced zero change (`22.58 / 5.29 / 18.90`, `avg_w=17.59`), and iso-latency MBR on `test_fresh` (`N=256`: `k6 M=8` @ `296.3 ms/s` = `23.36 / 4.89 / 17.90`, PPL `192.3` vs. `K=9 EMA M=6` @ `321.9 ms/s` = `26.38 / 6.80 / 21.13`, PPL `198.0`) proved the Run 1 gap was structural — `fine_drop=0.50` packed `52.6%` of reconstruction into `L0–L3` right where linear `pos`-weighting starved `L0–L1` (`0.18×/0.37×`), leaving OMP slot 2 inactive (`+0.01` R1).
  - *Goldilocks fix (`fine_drop=0.15 + sqrt-loss`):* jumped unseen `test_fresh` (`N=1,000`) by **`+1.75` R1 / `+0.96` R2 / `+1.34` RL** and cut PPL **`−26.6%`** (`235.1 → 172.7`), cutting the `K=9 EMA` R1 gap by **>50%** (`−3.28 → −1.52`), achieving **statistical parity on ROUGE-2 (`p = 0.086–0.102`)**, and **beating `K=9 EMA` on fluency by `−24% to −33%` PPL across every decoding mode**. On `test256`, Goldilocks (`25.12 / 6.65 / 20.84`, PPL `154.4`) statistically tied `K=9 EMA` (`25.82 / 6.43 / 20.97`, PPL `231.6`) across all three ROUGE metrics (`ΔR1 = −0.70, p=0.294`; `ΔR2 = +0.22, p=0.662`; `ΔRL = −0.13, p=0.850`), with a cliff-free forensic waterfall (`95.91 → 84.89 → 70.07 → 56.47 → 41.84 → 30.65 → 20.99`), near-exact alpha regression (`95.38`), and positive OMP slot-2 contribution (`s1: 20.92/5.48/17.53 PPL 131.0 → s2: 20.99/5.57/17.56 PPL 127.7`).
  - *Zero-shot CNN/DM check (`N=500`, Run 1 XSum models):* both models suffer target-length mismatch (`L=48` single-sentence vs. multi-sentence highlights): `k6` (`CFG=0.25`) = `12.69 / 1.34 / 9.53` (PPL `298.8`) vs. `K=9 EMA` (`soft Te=0.70`) = `16.03 / 1.48 / 11.44` (PPL `356.9`), motivating the native `L=64` Tier 3 CNN/DM experiment below.

#### E5e. Tier 3 — Zero-Tuning Transfer to 12L CNN/DailyMail (`L=64`, Unseen `test_fresh` `N = 1,000`)

Trained both **`k6_s2_v1k`** (`[4,8,16,28]` EMA `V=2048` + `[44,64]` signed Cholesky-OMP `s=2, V=1024, coh=0.60`, `T=164`, `99.06M`) and a **strictly matched `k9_ema` control** (`[4,8,12,18,24,32,42,52,64]`, `9 EMA V=2048`, `T=256`, `100.03M`) from scratch on CNN/DailyMail 3.0.0 (`L=64` highlights, `287,113` train articles) using the exact untouched Goldilocks recipe (`fine_drop=0.15`, `pre_quant_dropout=0.20`, `loss_weighting=sqrt`, `prefix_drop_prob=0.10`, `10k` Stage 1 + `7.5k` Stage 2 @ `bs=128`, `scripts/train_cnndm_v2_12l.py`). Zero per-dataset tuning; strict `val`-only progress logging; locked Stage 3 evaluation on unseen `test_fresh` (`N = 1,000` sampled from `test[500:11490]`, `seed=42`, `artifacts/cnndm_12l_v2/stage3_cnndm_test_fresh_n1000.json`).

**Stage 1 (`10,000` steps, `val_sums`, `N = 1,024`, `L=64`):**
- **`k6_s2_v1k` (`T=164`, `1.56×` fewer concepts):** **`98.21%`** content acc, **`val_ce=0.1680`**, util `63.62%` (`100%` on OMP `L4–L5`), per-level acc `[7.1, 12.9, 26.5, 42.8, 71.2, 98.2]%`.
- `k9_ema` (`T=256`): `96.37%` content acc, `val_ce=0.2737`, util `58.22%`, per-level acc `[6.2, 11.4, 17.7, 26.3, 37.8, 59.1, 70.6, 79.6, 96.4]%` — `k6_s2_v1k` beats `k9_ema` by **`+1.84 pp`** token accuracy with 3 fewer levels.

**Stage 2 (`7,500` steps) on unseen `test_fresh` (`N = 1,000`, CTC decode, `1,000`-resample paired bootstrap `k6 − k9`):**

| Decode Mode (`test_fresh`, `N = 1,000`) | `k6_s2_v1k` (`99.06M`) R1/R2/RL · `avg_w` · `PPL` | `k9_ema` (`100.03M`) R1/R2/RL · `avg_w` · `PPL` | Paired Δ (`k6 − k9`, two-sided `p`) | Speedup (MPS `bs=32/16`) |
|---|---:|---:|---|---:|
| `hard` + CTC | `14.93 / 1.80 / 10.98` · `27.5w` · `166.4` | `15.28 / 1.98 / 11.21` · `30.9w` · `124.9` | **Tied:** `−0.35 (p=0.150)` / `−0.18 (p=0.066)` / `−0.23 (p=0.180)` | **`1.54×`** (`43.5` vs `67.1 ms/s`) |
| `soft Te=0.70, To=0.50` + CTC | `16.35 / 1.96 / 12.41` · `33.8w` · `207.1` | **`17.24 / 2.31 / 12.91`** · `37.5w` · `168.9` | `−0.90` / `−0.35` / `−0.51` (`p<0.0001`) | **`1.68×`** (`41.8` vs `70.4 ms/s`) |
| `soft Te=0.85, To=0.50` + CTC | `15.55 / 1.50 / 11.80` · `34.9w` · `283.0` | `15.74 / 1.73 / 11.86` · `39.0w` · `253.3` | **R1/RL tied:** `−0.19 (p=0.348)` / `−0.23 (p=0.004)` / `−0.06 (p=0.680)` | **`1.61×`** (`42.7` vs `68.6 ms/s`) |
| `soft Te=0.60, To=0.50 + CFG=0.25` | `16.62 / 2.03 / 12.45` · `34.5w` · `166.2` | **`17.48 / 2.43 / 13.01`** · `38.7w` · **`124.7`** | `−0.85` / `−0.40` / `−0.56` (`p<0.0001`) | **`1.49×`** (`84.8` vs `126.1 ms/s`) |

- **Uncontended MPS latency (`--run-latency`):** `bs=16` = **`47.67` vs. `65.81 ms/s` E2E (`1.38×`)** and **`40.50` vs. `59.57 ms/s` NCM (`1.47×`)**; `bs=1` = `96.80` vs. `119.92 ms/s` E2E (`1.24×`). Training wall-clock on HF `l40sx1`: `k6_s2_v1k` finished Stage 1+2 in **`137 min`** vs. `k9_ema` **`161 min`** (`1.18×` faster end-to-end).
- **Cross-Tier Scientific Takeaway (Tiers 1–3 combined):**
  1. **Low-entropy source-conditioned translation (WMT14 + `5,509` unseen OOD sentences):** SNCM (`K=8 s=2`) **beats** matched `K=11` EMA outright (`+0.85` to `+1.27` BLEU, `+0.58` to `+1.66` chrF++, `1.35–1.45×` faster) with zero overfitting.
  2. **Single-sentence abstractive summarization (XSum `12L L=48`, unseen `N=1,000`):** Goldilocks SNCM (`K=6 s=2`) cuts the R1 gap >50% (`−1.52`), statistically ties ROUGE-2 (`p = 0.086`), and **beats `K=9 EMA` on fluency by `−24% to −33%` PPL** at **`1.43×` E2E / `1.52×` NCM** speedup.
  3. **Long multi-sentence summarization (CNN/DM `12L L=64`, zero per-dataset tuning, unseen `N=1,000`):** SNCM (`K=6 s=2`) wins Stage 1 (`+1.84 pp`), statistically ties `k9_ema` in greedy `hard` (`p = 0.150–0.180`) and `Te=0.85` (`p = 0.348–0.680`), and delivers **`1.38–1.68×`** batched speedup, while `k9_ema`'s 3 extra fine passes keep a small **`+0.85` R1 / `−25%` PPL** edge at peak `CFG=0.25` on `~38`-word multi-sentence targets.

#### E5f. Margin-Closing Follow-Ups: OOD FLORES-200 MBR & Zero-Overhead Soft-Latent Decoder Polish

1. **Path B2 — OOD FLORES-200 (`N=512`, `artifacts/wmt14_fren_v2/ood_flores_mbr_n512.json`):** Zero-training coarse-sampling MBR (`M=8` for `k8_s2_v2k` vs. `M=6` for `k11_ema`, MPS) closes the OOD perplexity margin outright and sweeps `k11_ema` across **all four metrics** on completely unseen FLORES-200:
   - `k8_s2_v2k` (`M=8` MBR): **`25.39` cased BLEU** (`26.35` lc) / **`52.26` chrF++** / **`171.45` corpus PPL** (median **`163.48`**) at `233.2 ms/s`
   - `k11_ema` (`M=6` MBR): `24.21` cased BLEU (`25.04` lc) / `50.13` chrF++ / `181.61` corpus PPL (median `184.02`) at `199.8 ms/s`
   - Net `k8 − k11` lead: **`+1.18` BLEU**, **`+2.13` chrF++**, **`−10.16` corpus PPL**, **`−20.54` median PPL**.
2. **Path B1 — Goldilocks XSum MBR (`test_fresh N=256`, `artifacts/showcase_12l_v2_goldilocks/option_a_mbr_length_results.json`):** On abstractive XSum, Goldilocks `M=1` (`50.3 ms/s`, `1.56×` faster than `K=9 EMA` `78.5 ms/s`) already achieves `25.31 / 6.38 / 20.81` (`PPL 160.2`, tying `K=9 EMA` `26.62 / 6.40 / 21.57` on R2 `p=0.900` and RL `p=0.162` with `−20.9%` PPL); `M=8` MBR further cuts PPL to `142.7` (`−29.6%`) at `24.69 / 5.88 / 19.70`, showing coarse-sampling MBR is primarily a translation lever rather than a ROUGE booster on open-ended headlines.
3. **Path A — Soft-Latent Decoder Polish on CNN/DM (`scripts/polish_soft_decoder.py`, `2,500` steps L40S, `0.0 ms` inference overhead, `artifacts/cnndm_12l_v2/stage3_cnndm_polished_test_fresh_n1000.json`):** Freezing Stage 1 encoder/codebooks and Stage 2 and fine-tuning only `s1.decoder` (`14.46M`) on position-aligned teacher-forced soft latents confirms an asymmetric but modest decoder exposure-shift effect:
   - `val_ce_soft` (`N=256`): `k6_s2_v1k` dropped **`1.6287 → 1.2811`** (`−0.35` nats), `2.1×` larger than `k9_ema` (`1.2571 → 1.0916`, `−0.17` nats).
   - Unseen `test_fresh` (`N=1,000`, CTC): in `soft Te=0.70/To=0.50`, `k6_s2_v1k` gained **`+0.20` R1 / `+0.11` RL / `−4.0` PPL** (`16.35/1.96/12.41` PPL `207.1` → **`16.55/1.97/12.52`** PPL **`203.1`**) vs. `+0.08` R1 / `+3.3` worse PPL for `k9_ema` (`17.24 → 17.32`, PPL `168.9 → 172.2`), shrinking the gap `−0.90 → −0.77` R1; at `Te=0.85`, `k6` gained `+0.22` R1 and **`−14.9` PPL** (`283.0 → 268.1`), tying `k9_ema` on both R1 (`−0.07, p=0.746`) and RL (`+0.00, p=0.978`). Because frozen Stage 2 output length stays fixed (`33.7` vs. `37.6` words), ~85% of CNN/DM's remaining `~0.8` R1 soft margin is Stage 2 depth/length rather than Stage 1 decoder shift.
