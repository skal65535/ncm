# Reproduction guide

Run commands from the repository root in an isolated Python 3.12 environment. [Status](STATUS.md) records the verified subset. The experiment commands below identify the intended entrypoints. They have not been used to regenerate the paper in this pass.

## Environment and tests

```sh
python -m pip install -r requirements-dev.txt
python -m pytest -q -rs tests/
python -m pytest -q -m "not hardware and not artifacts" tests/
python -m pytest -q -rs -m artifacts tests/
python -m pytest -q -rs -m hardware tests/
```

The development file pins selected dependencies. It is not a full platform lock. Install an appropriate PyTorch build for the device. Node.js enables the browser-client behavior test. Missing hardware or model pairs produce explicit skips. The local checkpoint tests load trusted weights from the directories listed in the [inventory](experiments.md). Some loaders use Python object deserialization. Do not run them against untrusted files.

## SNCM runs

Use a fresh output directory to avoid replacing results. Some commands can fetch missing data, models and tokenizers. The XSum paired comparison also expects the baseline Stage 1 and 12-layer EMA Stage 2 files under `xsum_exp` and `showcase_12l`.

```sh
out=$(mktemp -d)
python scripts/eval_xsum_stage3.py --variant k6_s2_v1k --hub-prefix showcase_12l_v2_goldilocks --split test_fresh --n-eval 1000 --seed 42 --out-json "$out/xsum.json"
python scripts/train_cnndm_v2_12l.py stage3 --split test_fresh --n-eval 1000 --seed 42 --out-json "$out/cnndm.json"
python scripts/eval_wmt14_fren_ood_control.py --out-json "$out/translation.json"
```

The translation control expects `artifacts/wmt14_fren_v2/ood_control_sets.json`, both checkpoint pairs and locally available tokenizer and scoring resources. The script sets offline flags. Confirm both comparison variants are present before interpreting CNN/DM scores. Its evaluator can skip a missing pair.

For a new XSum training experiment, choose a fresh prefix shared by both stages. The following flags specify the fine-drop and loss-weighting choices explicitly.

```sh
python scripts/train_xsum_v2_12l.py stage1 --variant k6_s2_v1k --fine-drop-prob 0.15 --hub-prefix my_xsum_run
python scripts/train_xsum_v2_12l.py stage2 --variant k6_s2_v1k --loss-weighting sqrt --hub-prefix my_xsum_run
```

For WMT14 Fr→En use the `prepare`, `stage1` and `stage2` subcommands of [the translation script](../scripts/train_wmt14_fren_v2.py). Select the variant at both training stages and specify `--loss-weighting pos` for the position-weighted experiment. Check for existing outputs before training. These entrypoints write to task-specific artifact directories.

## Demo, released NCM and paper

```sh
python demo/app.py --host 127.0.0.1 --port 8765
```

For released NCM checkpoints, follow the [generation](../README.md#generation), [evaluation](../README.md#evaluation) and [benchmark](../README.md#benchmarking) instructions. The CUDA evaluation worker and the SNCM experiments use different checkpoint layouts.

Compile the manuscript into a new temporary directory to preserve the checked-in [PDF](../paper/sncm.pdf). Omit `--only-cached` if Tectonic needs to fetch packages.

```sh
out=$(mktemp -d)
(cd paper && tectonic --only-cached --outdir "$out" main.tex)
```

The [architecture](../scripts/plot_figure0_arch.py), [Pareto](../scripts/plot_figure2_pareto.py) and [translation](../scripts/plot_figure3_wmt14_fren.py) figure scripts target `paper/figures/`. Regenerating figures can overwrite tracked assets.

## Local French-to-English browser demo

From the repository root, serve an existing build with
`python3 -m http.server 18648 --bind 127.0.0.1 --directory web/dist`.
Open http://127.0.0.1:18648/ in Chrome. The first input starts the model download.
The timer covers tokenization, inference and decoding after session creation.

To rebuild, use the project Python environment with PyTorch 2.16.0, ONNX 1.17.0
and protobuf 5.29.5. The exporter expects the Stage 1 and Stage 2 checkpoints for both k8_s2_v2k and k11_ema
in artifacts/wmt14_fren_v2 and the cached Qwen3-0.6B tokenizer.

```sh
PYTHONPATH=. HF_HUB_OFFLINE=1 python3 web/export.py
PYTHONPATH=. HF_HUB_OFFLINE=1 python3 web/export.py --variant ncm
deps=$(mktemp -d)
npm install --prefix "$deps" --ignore-scripts onnxruntime-web@1.31.1
mkdir -p web/runtime
for file in ort.webgpu.min.mjs ort-wasm-simd-threaded.asyncify.mjs ort-wasm-simd-threaded.asyncify.wasm
do
  cp "$deps/node_modules/onnxruntime-web/dist/$file" web/runtime/
done
hf download Xenova/opus-mt-fr-en --revision 6b166a182780e118c997879d0ad5be4b53671644 --include '*.json' --include 'onnx/encoder_model_quantized.onnx' --include 'onnx/decoder_model_merged_quantized.onnx' --local-dir artifacts/opus_web
npm install --prefix "$deps/opus" --ignore-scripts @huggingface/transformers@3.8.1 playwright-core@1.56.1
for file in transformers.min.js ort-wasm-simd-threaded.jsep.mjs ort-wasm-simd-threaded.jsep.wasm
do
  cp "$deps/opus/node_modules/@huggingface/transformers/dist/$file" web/runtime/
done
node --test web/*.test.mjs
python3 web/package.py web/dist
# With the packaged server running on port 18648 and Chrome installed
NODE_PATH="$deps/opus/node_modules" node web/compare.test.cjs
```

The packaging destination must be fresh. For another build use a new directory
and serve that directory instead. Publish just the packaged files after reviewing
redistribution notices. The generated weights and runtime are ignored by Git.

For warm solo and concurrent timings, start the packaged server on port 18648
and run `NODE_PATH="$deps/opus/node_modules" node benchmarks/fren/timing.cjs`.
Arrays report milliseconds in SNCM, NCM, OPUS-MT order.

For the backend comparison run
`NODE_PATH="$deps/opus/node_modules" node benchmarks/fren/backends.cjs`.
This runs one model at a time with a warmup on the preamble. Each JSON line
contains the model, backend, output strings and worker times in ms for
samples.txt followed by declaration.txt. Save the output before and after
a graph change and match by model, backend and sample index. WebGPU mode
permits WASM operators within the session. WASM mode uses one thread.
The worker backend flag is for benchmarks. Normal UI edits reuse unchanged
pieces from the preceding completed request. Clear discards them. Direct
benchmark messages bypass that reuse.

## French to English distillation and output pruning

Follow the [pilot commands](../benchmarks/fren/PILOT.md#reproduce) for
offline teacher generation, matched training, evaluation and local browser
overrides. Experimental checkpoints stay under `artifacts/fren_pilot/`.

For resumable teacher generation and multi-seed validation, follow the
[scaling instructions](../benchmarks/fren/SCALE.md).
