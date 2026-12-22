# French to English vocabulary and distillation pilot

2026-12-22, local SNCM k8_s2_v2k experiment. Keep the 32,768-row English
output layer for further trials. Leave the live demo unchanged pending
literary evaluation and warm browser timing.

## Results

Scores use SacreBLEU on 3,003 newstest2014 sentences. SNCM ran in PyTorch
on MPS. OPUS-MT used CTranslate2 INT8 with four beams and its own length
limits. These are quality comparisons across different decoding budgets.
OPUS-MT training overlap is unverified and this test set has been reused.

| Model | Output rows | BLEU | chrF++ |
|---|---:|---:|---:|
| Frozen SNCM | 151,680 | 21.87 | 48.63 |
| Frozen SNCM | 32,768 | 21.88 | 48.65 |
| Distilled SNCM | 151,680 | 22.92 | 49.37 |
| Distilled SNCM | 32,768 | 22.93 | 49.38 |
| OPUS-MT teacher | — | 37.97 | 61.43 |

Distillation plus pruning gained 1.06 BLEU over the original. The paired
95% bootstrap interval was +0.745 to +1.331. Pruning alone after distillation
gave an interval of −0.014 to +0.010. These intervals use 1,000 sentence
resamples with seed 42 and do not capture training variance.

| French whitespace words | Sentences | Frozen | Frozen 32k | OPUS-MT |
|---|---:|---:|---:|---:|
| 1–10 | 435 | 19.34 | 19.34 | 34.20 |
| 11–20 | 966 | 21.37 | 21.37 | 36.57 |
| 21–40 | 1,328 | 22.42 | 22.43 | 38.84 |
| 41+ | 274 | 21.37 | 21.39 | 37.70 |

Both frozen variants reproduced 640 of 905 distinct digit strings shared by
source and reference, counted per sentence. OPUS-MT reproduced 900. For
capitalized ASCII words the counts were 1,855, 1,860 and 3,130 out of
3,203 respectively. This proxy includes ordinary sentence-initial words.

## What changed

**Output pruning.** Rank Qwen IDs by frequency in training targets, reserve
EOS and padding and map predictions back to original IDs. Validation BLEU
was 18.38, 20.42, 21.34 and 21.32 at 8,192, 16,384, 32,768 and 65,536
rows respectively, versus 21.32 at full size. The 32,768-row version
changed 197 frozen test translations. The INT8 ONNX graph shrank from
282,884,770 to 236,878,059 bytes. French embeddings and tokenization stay
unchanged. This measures graph size. Browser latency remains unmeasured.

**New tokenizer candidates.** Fit bilingual byte-level BPE on 100,000
distinct French training sources and their English targets. On 3,000
validation pairs the following counts exceed 96 French or 63 English tokens.
These are sequence lengths only. Neither new tokenizer has a trained model.

| Tokenizer | Mean FR | Mean EN | FR over | EN over |
|---|---:|---:|---:|---:|
| Qwen | 35.10 | 23.72 | 39 | 47 |
| BPE 32,768 | 30.06 | 24.95 | 15 | 68 |
| BPE 65,536 | 28.50 | 23.69 | 11 | 45 |

**Sequence distillation.** Exclude exact validation and test sources from
the sample. Translate 1,024 training inputs with OPUS-MT. Keep teacher
outputs of 2–63 tokens and complete batches, leaving 1,016 matched pairs.
Restart Stage 2 from the same weights for each run, freeze the codec and
French token embeddings, and train one pass with seed 42, batch size 8
and AdamW at 1e-5. Validation BLEU was 21.32 frozen, 21.20 human labels,
21.97 alternating human and teacher labels and 22.03 teacher labels.
Select the latter for test evaluation. The small margin over mixed labels
needs replication.

**Browser checks.** Pruning alone matched the original on eight examples
and the 1789 preamble. Distillation changed all nine. The preamble still
contains “the only cause causes” and “determined decided”. Next, repeat
with more training pairs and multiple seeds, track number retention and
repetition, and review long literary passages against human references.

## Reproduce

From the repository root follow the [browser setup](../../docs/reproduction.md#local-french-to-english-browser-demo)
and [OPUS-MT setup](README.md#repeat-with-your-own-text). Cache the Qwen
tokenizer first. Use a fresh workspace for independent runs. The pilot
reuses train.json and converted teacher weights under artifacts/fren_pilot,
and generator export requires a new output directory.

```sh
python3 -m pip install ctranslate2==4.9.4 sacrebleu==2.6.0 sentencepiece==0.2.3 onnx==1.17.0
hf download skal65535/ncm-omp-xsum --revision de66c4c98799373b0642f055f4fca9cda7d6da73 wmt14_fren_v2/wmt14_fren_tokens.pt wmt14_fren_v2/newstest2014_fren_refs.json wmt14_fren_v2/stage1_k8_s2_v2k.pt wmt14_fren_v2/stage2_v2_k8_s2_v2k.pt --local-dir artifacts
export PYTHONPATH=. HF_HUB_OFFLINE=1
python3 -m pytest -q benchmarks/fren/test_pilot.py
python3 benchmarks/fren/teacher.py test
python3 benchmarks/fren/vocabulary.py
python3 benchmarks/fren/teacher.py train
python3 benchmarks/fren/student.py
python3 benchmarks/fren/distill.py
python3 benchmarks/fren/analysis.py
python3 benchmarks/fren/confirm.py
python3 benchmarks/fren/compact.py
python3 web/export.py --generator artifacts/fren_pilot/teacher.pt --out artifacts/fren_pilot/distilled
python3 benchmarks/fren/compact.py --distilled
```

The teacher test can run alongside vocabulary fitting. Teacher training
labels can start once vocabulary.py prints “Teacher input ready”.
With Chrome, playwright-core on NODE_PATH and the demo on port 18648,
run the following local checks.

```sh
work=$(mktemp -d)
cat benchmarks/fren/samples.txt benchmarks/fren/declaration.txt > "$work/samples.txt"
node benchmarks/fren/browser.cjs "$work/samples.txt" > "$work/full.json"
node benchmarks/fren/browser.cjs "$work/samples.txt" --compact > "$work/small.json"
node benchmarks/fren/browser.cjs "$work/samples.txt" --distilled > "$work/new.json"
```
