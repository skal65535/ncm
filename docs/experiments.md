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

## Browser translation smoke test · 2026-12-21

[Exporter](../web/export.py) and [browser worker](../web/worker.mjs) use k8_s2_v2k
with soft temperatures 0.85 and 0.70, no guidance and consecutive duplicate collapse.
The INT8 row export produced 282,085,173 bytes of sharded ONNX data.
Headless Chrome on the development machine reported 365 ms for
“Bonjour, comment allez-vous ?” followed by “Je suis français.” on a new line,
then 150 ms for “La France est un pays européen.” in the same session.
These are individual runs excluding initialization. The first sentence matched
the PyTorch reference (“Hello, how do you go?”). Corpus quality and peak memory
remain unmeasured.

## French literary probes · 2026-12-21

[Eight examples and reproduction steps](../benchmarks/fren/README.md) compare
the browser model, CPU FP32 with matching chunks and OPUS-MT. See the
[outputs](../benchmarks/fren/comparison.md) for the duplicate removal control.

## Three-panel browser comparison · 2026-12-21

On the [1789 preamble](../benchmarks/fren/declaration.txt), concurrent warm
Chrome workers reported 888 ms for SNCM and 1.36 s for OPUS-MT in one run.
SNCM used six chunks and still invented words such as “Conliament”.
OPUS-MT kept three “so that” clauses and the Constitution but lost the
timing nuance of “à chaque instant”. The browser uses q8 greedy OPUS-MT
on WASM. The earlier offline benchmark used four beams and FP32.
Both the precision and decoding strategy differ.

## Four-panel comparison · 2026-12-21

One warm run on the 1789 preamble with concurrent Chrome workers took
1.69 s for SNCM, 1.31 s for NCM and 1.60 s for OPUS-MT. These timings
include contention. The NCM k11_ema export uses a hard first level, then
soft EMA decoding at temperature 1.0. Both NCM variants use the same
tokenizer, chunker and duplicate collapse. The NCM output included
“ignorance, ignorance” and “asced”. OPUS-MT preserved the three purpose clauses.

## Browser latency by input and concurrency · 2026-12-21

[Timing script](../benchmarks/fren/timing.cjs) on local headless Chrome
159.0.8154.110. Median worker times in ms over three trials after a concurrent
preamble warmup. Models stayed resident. Solo runs rotated the order of the
three workers. Concurrent runs started all workers together. The timers include
chunking and decoding and exclude model loading and rendering.

| Input | Solo SNCM | Solo NCM | Solo OPUS-MT | Concurrent SNCM | Concurrent NCM | Concurrent OPUS-MT |
|---|---:|---:|---:|---:|---:|---:|
| Greeting | 144 | 169 | 62 | 247 | 211 | 73 |
| Train | 145 | 168 | 107 | 246 | 216 | 126 |
| 1789 preamble | 875 | 1020 | 1291 | 1660 | 1296 | 1478 |

The ranking changed with input and concurrent work. This run did not profile
individual kernels or measure translation accuracy.

## Browser prefix reuse and backend comparison · 2026-12-21

[Backend runner](../benchmarks/fren/backends.cjs), isolated warm median ms
over three runs per cell in local headless Chrome. WebGPU sessions allow
WASM fallback operators. WASM-only sessions use one thread. The new export
combines source attention reuse with shortening the padded prefix from 96
to the existing 60-token chunk limit. Individual contributions are unknown.

| Model and input | Original GPU | Cached GPU | Original WASM | Cached WASM |
|---|---:|---:|---:|---:|
| SNCM greeting | 138 | 122 | 3342 | 1125 |
| SNCM train | 137 | 123 | 3314 | 1128 |
| SNCM preamble | 828 | 734 | 19830 | 6771 |
| NCM greeting | 164 | 140 | 4592 | 1551 |
| NCM train | 164 | 140 | 4595 | 1547 |
| NCM preamble | 988 | 847 | 27550 | 9303 |

Before and after outputs matched within each backend on the eight sample
lines and preamble for both models. This is a regression check on selected
inputs. No pure JavaScript kernels or threaded WASM were benchmarked.

With all three workers active, timing.cjs reported these warm medians in ms
over three trials without reuse between edits (Chrome 159.0.8154.110).

| Input | SNCM | NCM | OPUS-MT |
|---|---:|---:|---:|
| Greeting | 213 | 171 | 86 |
| Train | 195 | 173 | 129 |
| Preamble | 1323 | 1059 | 1459 |

## Rotary embedding and two-atom mask export · 2026-12-21

Isolated warm medians over three runs of backends.cjs on the 1789 preamble.
The previous build already cached prefix attention.

| Model | WebGPU before | WebGPU after | WASM before | WASM after |
|---|---:|---:|---:|---:|
| SNCM | 734 ms | 660 ms | 6771 ms | 6684 ms |
| NCM | 847 ms | 815 ms | 9303 ms | 9245 ms |

The exported graphs use the ONNX Runtime rotary embedding operator. SNCM
also precomputes the second atom exclusion mask. On a warm greeting,
instrumenting WebGPU dispatchWorkgroups and mapAsync yielded 5969 to 4665
dispatches and 12 to 2 mappings for SNCM. The vocabulary projection remains
intact. The timings do not isolate the effect of each change.

## French to English pilot · 2026-12-22

[Output pruning, bilingual BPE and OPUS-MT distillation](../benchmarks/fren/PILOT.md)
includes matched training controls, length slices and paired intervals.
The new BPE candidates have sequence length measurements only.

The [scaling follow-up](../benchmarks/fren/SCALE.md) records two training
orders, digit and repetition checks and paired WASM latency under load.
