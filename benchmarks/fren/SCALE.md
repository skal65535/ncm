# Scaling the French to English pilot

Follow [pilot setup](PILOT.md#reproduce) first. Use the same prepared data,
checkpoint, tokenizer and converted OPUS-MT model. Keep the original pilot
outputs for comparison. From the repository root run

```sh
export PYTHONPATH=. HF_HUB_OFFLINE=1
python3 benchmarks/fren/vocabulary.py --export-pairs
python3 benchmarks/fren/teacher.py train --scale
```

The sample uses the same seed and source exclusion as the bilingual BPE
experiment. The teacher saves batches of 128 translations in
`artifacts/fren_pilot/scale/`. Rerunning the teacher command checks
source alignment and skips completed shards. Use a fresh directory if
the teacher or decoding settings change. Avoid concurrent writers.

Once `part-003968.json` exists, a second terminal can run the intermediate
experiment. The 100,000-source run requires the last shard,
`part-099968.json`. Replace 4096 with 100000 to run that stage.

```sh
export PYTHONPATH=. HF_HUB_OFFLINE=1
python3 benchmarks/fren/scale.py 4096 --seeds 42 43
python3 benchmarks/fren/retention.py
python3 -m pytest -q benchmarks/fren/test_pilot.py
```

Each seed starts from the original generator and changes the training
order on the same examples. The runner skips a seed if its results JSON
exists. It saves generator weights and validation predictions at both
output sizes. No test-set selection. The digit metric counts distinct
digit strings per sentence shared by source and reference and retained in
the translation. Adjacent repeats count sentences with consecutive equal
lowercased whitespace tokens. This misses inflected repetitions such as
“cause causes” and includes legitimate repeats.

## Paired browser timing

With the original local demo on port 18648, the compact graph exported
and playwright-core on NODE_PATH, run

```sh
node benchmarks/fren/timing.cjs --compact
```

The second worker uses the NCM URL with Playwright routing its graph
requests to compact SNCM. Both workers use WASM. After warming up on the
preamble, measure ten solo translations per graph per input, alternating
order. The worker clock excludes model loading. Measurements here include
background teacher generation, with training also active during the long
passage. Repeat on an idle machine before using absolute latencies.

Chrome 159.0.8154.113 warm worker medians in milliseconds

| Text | Full | 32k | Reduction |
|---|---:|---:|---:|
| Greeting | 1,452.5 | 1,301.5 | 10.4% |
| Train sentence | 1,478 | 1,330 | 10.0% |
| Declaration preamble | 13,153 | 11,819.5 | 10.1% |

Compact SNCM was faster in all 30 pairs. Full preamble times ranged
from 8,840 to 13,691 ms as load changed. These measurements apply to
the frozen graphs, with no change to the live demo.

## Intermediate validation

The first 4,096 sources yielded 4,072 usable pairs after target length
filtering and batch alignment. Each run used 509 updates. Metrics below
use 3,000 validation sentences and the original full output layer.

| Training | BLEU | Digits / 744 | Sentences with repeat | 95% BLEU change vs 1,016 |
|---|---:|---:|---:|---:|
| Frozen | 21.321 | 499 | 31 | — |
| 1,016 pairs, seed 42 | 22.032 | 514 | 26 | — |
| 4,072 pairs, seed 42 | 22.146 | 511 | 21 | −0.088 to +0.332 |
| 4,072 pairs, seed 43 | 22.225 | 512 | 25 | −0.008 to +0.394 |

With 32,768 output rows the two larger runs reached 22.167 and 22.242
BLEU respectively. Both full-output paired bootstrap intervals include
zero. Evidence for an additional benefit from quadrupling the sample
is inconclusive. The comparison also changes the number of optimizer
steps. Use a matched update budget for a follow-up data-size study.

## Completed 100k experiment

Both runs retained 99,536 pairs. Each result file contains 3,000 validation
predictions per output size. Checkpoints are under `artifacts/fren_pilot/scale/`.

| Seed | Full BLEU | 32k BLEU | Full chrF++ | Digits / 744 | Sentences with repeat |
|---|---:|---:|---:|---:|---:|
| 42 | 22.373 | 22.398 | 47.440 | 504 | 26 |
| 43 | 22.589 | 22.575 | 47.627 | 503 | 25 |

Both seeds improved validation BLEU over the corresponding 4k runs.
Digit retention fell for both. Repeats increased for seed 42 and stayed
level for seed 43. Select seed 43 for test and literary evaluation.

## Seed 43 test evaluation

Selected by validation BLEU. Scores below use the same 3,003 newstest2014
sentences in PyTorch. This test set has been used in earlier experiments.

| Model | BLEU | chrF++ | Digits / 905 | Sentences with repeat |
|---|---:|---:|---:|---:|
| Original full | 21.872 | 48.632 | 640 | 30 |
| 1,016 pairs full | 22.925 | 49.373 | 636 | 25 |
| Seed 43 full | 24.067 | 50.069 | 633 | 23 |
| Seed 43 compact | 24.057 | 50.079 | 633 | 23 |

Full seed 43 gained 2.195 BLEU over the original (paired 95% bootstrap
interval +1.830 to +2.533) and 1.142 over the pilot (+0.857 to +1.451).
Pruning changed 172 predictions. The compact ONNX graph is 236,878,059 bytes.

Follow the setup above with a fresh export directory and the local demo running.
The scoring command saves predictions to `scale/test-100000-43.json` under
`artifacts/fren_pilot`. Apply retention.py's diagnostics to each prediction
list with test_sources and test_references to reproduce the last two columns.

```sh
export PYTHONPATH=. HF_HUB_OFFLINE=1
d=artifacts/fren_pilot/scale
python3 benchmarks/fren/confirm.py --scaled-seed 43
python3 web/export.py --generator "$d/teacher-100000-43.pt" --out "$d/export-43"
python3 benchmarks/fren/compact.py --scaled-seed 43
cat benchmarks/fren/samples.txt benchmarks/fren/declaration.txt > "$d/samples.txt"
node benchmarks/fren/browser.cjs "$d/samples.txt" --scaled-seed=43 > "$d/browser-43.json"
node benchmarks/fren/browser.cjs "$d/samples.txt" --scaled-seed=43 --full > "$d/browser-43-full.json"
```

Both browser graphs produced identical text on all nine passages.
The Declaration still contains “the only cause causes” and “unresolved
resolved”. Verne's 1866 became 186. The train translation omitted
“demain matin”. Keep this checkpoint experimental. Compare PyTorch and
browser outputs on identical input chunks before attributing these errors
to training or export.
