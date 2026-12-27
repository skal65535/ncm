# SNCM handoff

**2026-12-21 · branch `sncm` · reorganization implemented and locally tested.** The pre-refactor baseline is `662f2ea51964a22e8ef45b14310c34420b3e25a1`. See [fork provenance](upstream.md) for the upstream comparison.

[Architecture](architecture.md) · [Experiment inventory](experiments.md) · [Reproduction](reproduction.md) · [Paper](../paper/main.tex)

## 2026-12-27 · Translation pilot added to manuscript sources

Added the seed-43 99,536-pair distillation and 32,768-row pruning results as a
separate follow-up in `paper/main.tex` and the Markdown reading copy. The text
states the existing-test-set caveat and distinguishes this pilot from the
4.5M-pair main comparison. The 25-page `paper/sncm.pdf` was rebuilt with Tectonic. Extracted PDF text
contains the new follow-up and Appendix guide. The revised PDF is ready for HF upload.

## 2026-12-27 · Article 2 landing state

The browser demo now loads the Constitution at startup, selects ARTICLE 2. and
starts translation. Clear has a filled, higher-contrast style. The Pages
publication is at commit
[8a9da20](https://github.com/skal65535/ncm/commit/8a9da2065bd9d215e29beb7212a1e2e91d815bd7).
Chrome verified the selected article and computed button background locally.
Pages was still building at the last status check.

## 2026-12-27 · OPUS-MT hosted from the Hub

The browser demo now loads the Transformers.js ONNX export from
[onnx-community/opus-mt-fr-en](https://huggingface.co/onnx-community/opus-mt-fr-en)
on first use and enables browser caching. The package excludes the local OPUS
copy and is 627,754,772 bytes. This keeps the browser comparison on Pages within
the published package size and avoids adding OPUS weights to the existing HF
Space. The OPUS model request needs network access to Hugging Face.

`node --test web/*.test.mjs` passed 8 tests and `python3 -m py_compile
web/package.py` passed. Live Pages deployment and Chrome inference against the
remote OPUS repo are pending.

## 2026-12-26 · Constitution demo sample

The French panel loads [the Conseil constitutionnel text](https://www.conseil-constitutionnel.fr/le-bloc-de-constitutionnalite/texte-integral-de-la-constitution-du-4-octobre-1958-en-vigueur)
from a local snapshot in `web/constitution.txt` when the picker opens. The snapshot
covers PRÉAMBULE through ARTICLE 89, with HTML removed and entities decoded.
The selector offers the preamble and 108 articles. Title headings accompany the
first article under each title. The 10,000-character limit stays in place.

`node --test web/*.test.mjs` passed 8 tests, including reconstruction and passage
lengths. `python3 web/package.py "$(mktemp -d)/site"` succeeded. Chrome passed
`node web/compare.test.cjs` with the local port changed to 18649. All three
models produced output for Article 89. This checks execution, not accuracy.

The local, ignored upload directory `artifacts/hf-update/` targets the Docker
Space [skal65535/sncm-demo](https://huggingface.co/spaces/skal65535/sncm-demo)
at revision `caa9ad198ea8075c72b41f52f1e9ff96df1eb879`. It uses that revision's
`demo/app.py` and `demo/static/index.html` with a WMT14 link and explicit static
routes for the packaged browser demo under `/translate/`. The server compiled
and the packaged files matched the Chrome build byte for byte. The Docker
deployment is untested. Before publishing, recheck the Space revision and
redistribution notices. Upload the staged files without deleting unrelated
Space files, then check both translation pages.

## Verification at this handoff

From the repository root, using Python 3.12 on macOS and the development dependencies:

```sh
uv run --python 3.12 --no-project --with-requirements requirements-dev.txt python -m pytest -q -rs tests/
ruff check --select F821 scripts evaluation sncm models demo tests utils
git diff --check
```

| Check | Outcome |
| --- | --- |
| Local worktree with checkpoints | 212 passed, CUDA graph test skipped |
| Separate source copy without artifacts or datasets, same pytest command | 207 passed, CUDA graph test and five checkpoint tests skipped |
| Ruff undefined-name check and Git whitespace check | Passed |
| Paper build | `tectonic --only-cached --outdir <temporary-directory> main.tex` from `paper/` produced a PDF. The checked-in PDF was moved unchanged. |

## What changed

1. **Environment and scoring.** The initial install failed collection. With Transformers 4.x and PyArrow, the baseline reached 165 passes and one stale demo expectation. Added development requirements, renamed the local kernel package, updated the variant expectation and added a [CI workflow](../.github/workflows/tests.yml). The released evaluation launcher now names current files and assigns a run ID. The merger checks membership, settings and coverage. Missing Sudoku cells count against the full reference and extra cells invalidate cell credit.
2. **Numerical reference.** Captured small residual, OMP and hybrid state dictionaries before moving classes. [Reference tests](../tests/quantization/test_checkpoint.py) load them strictly and compare output, loss and input gradients. Investigate differences before replacing the fixture.
3. **Shared library.** Moved task generators, shared checkpoint and sampling routines, masking, artifact helpers and XSum split selection into [sncm](../sncm/). Moved common control scoring to [evaluation](../evaluation/). Benchmarking accepts an explicit context.
4. **Demo.** Separated task runtimes from display metadata. Added behavior tests for missing dependencies, import independence, URL routes and metadata fallback. The ten runtime class definitions matched the pre-move syntax trees after normalizing the official-model namespace and config path.
5. **Quantizers.** The twelve original class definitions matched their moved syntax trees. The registry continues to import through [models.quant](../models/quant.py).
6. **Repository layout.** Canonical configuration lives under [configs](../configs/). Old evaluation and benchmark paths are symlinks. The [paper](../paper/), [results](results/) and [history](history/) are separate.
7. **Tests.** Grouped by subsystem. Synthetic fixtures exercise PCA initialization and split selection. Real CPU smoke tests loaded Stage 1 and Stage 2 pairs for Goldilocks XSum, CNN/DM k6 and k9, and Fr→En k8 and k11. They checked finite quantizer and first-level generator outputs.

## Remaining verification and maintenance

- Run the hardware tests on CUDA and compare eager and accelerated outputs with a released checkpoint. The local benchmark test covers request construction on CPU. GPU throughput and multi-GPU launch behavior remain unverified.
- Inspect the first hosted Linux CI run when available. The clean-copy run was local.
- Full training, browser interactions with real models, and reproduction of published scores were outside this verification run. Historical scores remain historical. Use the [experiment inventory](experiments.md) to select a control before changing model behavior.
- Some earlier training scripts share task-specific evaluators through script imports. Preserve those paths for historical runs. The demo and shared generator modules are independent of training entrypoints.
- For future work, update this handoff with the revision, commands, results, open risks and next step. Update the inventory for new experiments and record fresh measurements separately from archived journals.

## Paper review · 2026-12-21

At `f8f6ffc`, the published manuscript is [main.tex](../paper/main.tex) and [sncm.pdf](../paper/sncm.pdf). A separate [Markdown proposal](../paper/paper.md) and [six-page reading copy](../paper/proposed-results.pdf) cover §§4.4–5. See the [editorial review](../paper/review.md) for placement of figures, proposed supplementary material and open reporting questions. The preview used Pandoc and cached Tectonic resources. Checked page count with `pdfinfo paper/proposed-results.pdf` and extracted text with `pdftotext -layout`. No experiment was rerun. Next, reconcile the calibration baseline, latency labels and bootstrap reporting before integrating accepted wording into LaTeX.

## Paper v4 · 2026-12-21

Integrated the rewrite into [main.tex](../paper/main.tex) and rebuilt the [24-page PDF](../paper/sncm.pdf). The [Markdown excerpt](../paper/paper.md) follows §§4.4–5. The six-page proposal and review above are historical. [Supplementary tables and diagnostics](../paper/supplement.tex) follow the references.

The L40S and Apple MPS evaluations have separate baselines. Guided and calibrated runs use different temperatures. Appendix H distinguishes sentence-level intervals from corpus differences using saved paired summaries. The isolated 100M XSum generator timings had unclear comparability with end-to-end measurements and were omitted. No experiments were rerun.

Verified with cached Tectonic, pdfinfo, pdftotext -layout, rendered page previews and git diff --check. Before restoring the omitted timings, confirm their measurement conditions or benchmark both paths together. The external PDF has not been updated.

## Browser translator · 2026-12-21

The [local demo](reproduction.md#local-french-to-english-browser-demo) uses an
ONNX Runtime Web worker. The soft OMP mask uses tensor comparisons because
the original boolean scatter failed during TorchScript tracing. Large matrices
are packed as INT8. The French embedding lookup gathers before conversion to
float. Other weights can expand at load time. The previous v4 paper was also
published to Hugging Face at de66c4c.

Verified the export, two Node tests, three tests in
tests/generators/test_wmt14_fren_v2.py and a local Chrome run against web/dist.
The 10,000-character stress case repeats a sentence and exercises per-request
reuse. Long sentences split at 60 input tokens, which can lose context.
Next measure peak browser memory and compare held-out BLEU before trying
packed 4-bit matrix kernels. GitHub Pages deployment remains pending.

## Translation comparison · 2026-12-21

Ran [browser.cjs and compare.py](../benchmarks/fren/README.md) against the
local build and OPUS-MT. The browser and matched FP32 outputs agreed on five
of eight examples. The FP32 Proust output already misreads the opening sentence.
Duplicate collapse changes 1866 to 186 in Verne. The browser splits Hugo after
“M.” and the whole-line FP32 control still misses the bishop's title.
Next test digit-preserving collapse and abbreviation handling separately.
These probes do not establish held-out quality. No demo behavior changed here.

## OPUS-MT panel · 2026-12-21

[Rebuild instructions](reproduction.md#local-french-to-english-browser-demo)
now include the local OPUS-MT artifacts. The packaged demo is 452,578,122
bytes. Workers run independently and share scheduling and French sentence
segmentation. The example button loads the user-supplied 1789 passage.
SNCM now splits long text at clause boundaries where possible and keeps
“M.” with the following name. Earlier browser benchmark results predate this change.

Five Node tests and the Chrome comparison passed with external requests
blocked. Tested input replacement, two outputs, the preamble, repeated
10,000-character input and clearing. Next compare the browser and four-beam
OPUS-MT results on more sentences. Public deployment remains pending.

## NCM baseline panel · 2026-12-21

Added the eleven-level k11_ema translator between SNCM and OPUS-MT.
[Rebuild both graphs](reproduction.md#local-french-to-english-browser-demo)
before packaging. The static build totals 741,563,775 bytes including
288,984,797 bytes of NCM graph shards. Generated assets remain local.

Five text tests and the four-panel Chrome test passed with external requests
blocked. The browser test covered the 1789 example, input replacement, repeated
10,000-character input and clearing. Next compare the quantized NCM baseline
against FP32 on held-out text and measure each worker in isolation.

## Browser timing · 2026-12-21

Ran [timing.cjs](../benchmarks/fren/timing.cjs) on the local four-panel build.
[Warm medians](experiments.md#browser-latency-by-input-and-concurrency--2026-12-21)
show a short-input advantage for OPUS-MT and a substantial concurrency cost for
SNCM. Next profile prefix recomputation and the vocabulary projection separately.

## Browser optimization · 2026-12-21

Rebuilt both browser graphs with request-local prefix K/V and 60 padded
positions. Kept WebGPU preferred with single-thread WASM fallback after the
[backend comparison](experiments.md#browser-prefix-reuse-and-backend-comparison--2026-12-21).
The UI reuses matching chunks from the last completed edit per worker.
Clear discards the previous results. Static build size is 739,692,789 bytes.

Four generator tests, seven Node tests, the Chrome four-panel test,
backends.cjs and timing.cjs passed. See the [commands](reproduction.md).
Graph output comparisons cover nine inputs. Next profile the decoder
projection and mixed-provider copies. Threaded WASM remains untested.

## Browser dispatch optimization · 2026-12-21

The local build includes fused rotary embeddings and a precomputed SNCM
pair mask. [Measurements](experiments.md#rotary-embedding-and-two-atom-mask-export)
show unchanged translations on nine samples per model and backend against
the preceding build. Four generator tests, seven Node tests, the four-panel
Chrome check and the backend comparison passed. The served directory matched
the packaged build. Next validate on a larger corpus before publication.

## GitHub Pages deployment · 2026-12-22

[Live demo](https://skal65535.github.io/ncm/) published from the root of
[gh-pages at 0e7d4ad](https://github.com/skal65535/ncm/commit/0e7d4ad57b762627c4e420f9e1942facd79a5eff).
The build from sncm da882de matched web/dist before adding .nojekyll,
credits and license notices. The deployment branch contains the model files.
Changes to sncm require a separate deployment. For subsequent releases,
preserve the notices and update the existing gh-pages history.

GitHub reported built. The Chrome comparison passed against the public URL
with other origins blocked and a longer timeout for the initial download.
Covered all three models, edits, the 1789 example, 10,000 repeated characters
and Clear. Monitor Pages bandwidth given the roughly 741 MB package.

## 2026-12-22 · Local French to English pilot

[Results and commands](../benchmarks/fren/PILOT.md). Distillation and a
32,768-row English output layer reached 22.93 WMT14 BLEU versus 21.87
frozen. The browser graph dropped to 236.9 MB. The 1789 preamble still
has repeated words. No deployment. Next check multiple seeds, longer
passages and browser latency before replacing the demo model.

## Scaling follow-up after 2aa08fd

[Two-seed validation and WASM timing](../benchmarks/fren/SCALE.md).
The 4,072-pair runs finished. The BLEU gain over 1,016 pairs remains
uncertain. Compact SNCM saved about 10% warm worker time under load.
All 100,000 teacher translations matched the ordered training sources
and saved shards, with no empty outputs. Both MPS runs completed with 99,536 retained pairs.
Validation BLEU reached 22.37 and 22.59 for seeds 42 and 43.
[Seed 43 test results](../benchmarks/fren/SCALE.md#seed-43-test-evaluation)
reached 24.07 BLEU full and 24.06 compact. Both browser graphs made
the same literary errors. Next compare against PyTorch on matching
chunks. No new deployment.

On `experiment/fren-distillation`, `python -m pytest -q benchmarks/fren/test_pilot.py`
passed six tests and `node --test web/serve.test.mjs web/text.test.mjs`
passed seven. The experimental checkpoints remain local.
