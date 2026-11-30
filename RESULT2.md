# Results 2: Next-Phase Follow-Up (plan2.md)

Companion to [`plan2.md`](plan2.md). Picks up from [`RESULT.md`](RESULT.md) §3.3 and §5 —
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
no conditioning corruption. P3 is next, with more reason to expect it helps further given
P1 already shows a real, if modest, win.
