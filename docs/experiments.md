# Experiment inventory

The labels below describe how to navigate the fork. **Current** identifies the control and demo paths covered by this maintenance pass. **Reference** identifies earlier comparisons. **Exploratory** identifies probes and ablations. These are editorial groupings. Historical experiments remain available.

Paths in the artifact column are relative to `artifacts/`. The table identifiers are LaTeX labels in the [manuscript](../paper/main.tex) and [appendix](../paper/supplement.tex). See the [reproduction guide](reproduction.md) for commands and limitations.

| Role and dataset | Training entrypoint | Evaluation or comparison | Artifact directory | Paper or log |
| --- | --- | --- | --- | --- |
| Current XSum, 12-layer k6 | [XSum v2](../scripts/train_xsum_v2_12l.py) | [Stage 3](../scripts/eval_xsum_stage3.py), test256 or test_fresh | `showcase_12l_v2_goldilocks` with explicit prefix | tab:scale100m, tab:controls |
| Current CNN/DailyMail, k6 and k9 | [CNN/DM v2](../scripts/train_cnndm_v2_12l.py) | stage3, test_fresh | `cnndm_12l_v2` | tab:controls |
| Current WMT14 Fr→En, k8 and k11 | [Fr→En v2](../scripts/train_wmt14_fren_v2.py) | stage2 test set and [out-of-domain controls](../scripts/eval_wmt14_fren_ood_control.py) | `wmt14_fren_v2` | tab:fren, tab:controls |
| Reference XSum, EMA and signed hybrids | [XSum](../scripts/train_xsum.py), [multi-atom](../scripts/train_xsum_omp_s2.py) | stage2 and [quality audit](../scripts/audit_generation_quality.py) | `xsum_exp`, `track_a_omp_s2` | tab:phase3, tab:audit |
| Reference XSum, 12-layer EMA and k5 | [showcase](../scripts/train_xsum_showcase_12l.py) | [Stage 3 EMA loader](../evaluation/xsum.py) and showcase evaluation | `showcase_12l` plus Stage 1 weights | tab:scale100m |
| Reference CNN/DailyMail | [baseline](../scripts/train_cnndm.py), [multi-atom](../scripts/train_cnndm_omp_s2.py) | stage2 and quality audit | `cnndm_exp`, `track_a_cnndm_s2` | tab:phase3, tab:audit |
| Reference TinyStories | [large](../scripts/train_tinystories_large.py), [sparse showcase](../scripts/train_tinystories_omp_showcase.py) | story generation and perplexity | `ts_large`, `ts_omp_showcase` | tab:scale100m |
| Reference WMT14 De→En | [C1](../scripts/train_wmt14_c1.py) | stage2, newstest2014 | `track_c/wmt14_c1` | tab:transfer |
| Reference Python generation | [C2](../scripts/train_code_c2.py) | held-out code targets | `track_c/code_c2` | tab:transfer |
| Reference OPUS Fr→En | [earlier showcase](../scripts/train_fren_showcase.py) | OPUS test data | `fren_showcase` | [experiment source](../scripts/train_fren_showcase.py) |

## Variant and split conventions

- The v2 pairs above use `stage1_<variant>.pt` and `stage2_v2_<variant>.pt`. The two summarization variants used by the local integration tests are `k6_s2_v1k` and `k9_ema`. WMT14 uses `k8_s2_v2k` and `k11_ema`.
- XSum `test256` uses the leading subset and saved reference text. The XSum and CNN/DM v2 `test_fresh` paths draw from test rows starting at index 500. The XSum zero-shot CNN/DM path uses a different pool. Record the split, count and seed with each result.
- The earlier XSum showcase and WMT14 Fr→En training scripts reference test data during evaluation. Keep those results distinct from controls on unseen data.

## Exploratory work

[Decoder polish](../scripts/polish_soft_decoder.py), [MBR and length](../scripts/eval_xsum_mbr_length.py), [exposure bias](../scripts/probe_exposure_bias.py), [XSum exposure bias](../scripts/probe_exposure_bias_xsum.py), [memory](../scripts/bench_memory.py) and [latency](../scripts/bench_track_a_latency.py) are separate experiments. Record the selected checkpoint, decoding settings, precision and hardware before comparing runs.

The archived [first journal](results/RESULT.md), [second journal](results/RESULT2.md), [third journal](results/RESULT3.md) and [planning notes](history/) use the paths and names in effect when written. Their task assignments are historical.
