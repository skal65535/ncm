# SNCM handoff

**2026-12-21 · branch `sncm` · reorganization implemented and locally tested.** The pre-refactor baseline is `662f2ea51964a22e8ef45b14310c34420b3e25a1`. See [fork provenance](upstream.md) for the upstream comparison.

[Architecture](architecture.md) · [Experiment inventory](experiments.md) · [Reproduction](reproduction.md) · [Paper](../paper/main.tex)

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
