# Architecture and ownership

[Status](STATUS.md) · [Experiments](experiments.md) · [Reproduction](reproduction.md)

## Follow a prediction

1. **Stage 1** converts tokens to latent vectors and quantizes a sequence of resolutions. [VQVAE](../models/vqvae.py) and the [registry](../utils/registry.py) select the implementation through [models.quant](../models/quant.py).
2. **Stage 2** predicts each level conditioned on the prefix and coarser levels. The released model lives in [next_concept.py](../models/next_concept.py). The fork's experiment-specific implementations live in [sncm/generators](../sncm/generators/).
3. **Decoding and scoring** depend on the task. The released generation path is [utils/generation.py](../utils/generation.py). The SNCM summarization control uses [evaluation/xsum.py](../evaluation/xsum.py) and [shared scoring](../evaluation/summarization.py). Preserve the distinction between raw tokens and consecutive-token collapse when comparing outputs.

## Where to make changes

| Concern | Implementation and contract |
| --- | --- |
| Quantizers | [residual](../models/quantization/residual.py), [Cholesky](../models/quantization/cholesky.py), [hybrid](../models/quantization/hybrid.py). Preserve the class paths re-exported by `models.quant` and parameter names. |
| Quantizer internals | [base](../models/quantization/base.py), [codebooks](../models/quantization/codebooks.py), [alignment](../models/quantization/alignment.py), [resampling](../models/quantization/resampling.py). The sparse solver and revival helper live in [tokenization](../tokenization/cholesky_omp.py). |
| Summarization | [XSum](../sncm/generators/xsum.py), [multi-atom heads and targets](../sncm/generators/multi_atom.py), [XSum v2](../sncm/generators/xsum_v2.py), [CNN/DM](../sncm/generators/cnndm.py). Preserve level order, vocabulary sizes, support indices and signed coefficients. |
| Translation and stories | [Fr→En](../sncm/generators/translation.py), [TinyStories](../sncm/generators/tinystories.py), [sparse TinyStories](../sncm/generators/tinystories_omp.py). Keep task-specific sampling defaults explicit. |
| Shared operations | [prefix masks](../sncm/masking.py), [sampling](../sncm/sampling.py), [legacy checkpoint loading](../sncm/checkpoints.py), [artifact transfers](../sncm/artifacts.py), [XSum training splits](../sncm/training/splits.py). |
| Training | [scripts](../scripts/) owns CLI arguments, optimization, periodic validation and saving. Historical scripts still import some experiment-specific evaluation and data helpers from each other. Put new reusable inference code under `sncm/`. |
| Demo | [app.py](../demo/app.py) serves HTTP. [runtimes](../demo/runtimes/) owns loaders and inference, [variants](../demo/variants/) holds display metadata and [static](../demo/static/) holds the browser client. Keep shared MPS coordination in `common.py`. |
| Released evaluation | [evaluate.py](../evaluate.py) starts [workers](../scripts/eval_shard.py) and passes the expected files and run identifier to [the merger](../scripts/eval_merge.py). [Shard validation](../evaluation/shards.py) checks run metadata, membership, row alignment and conditional indices or unconditional seed coverage. Older files lack some provenance. |
| Performance | [BenchmarkContext](../utils/benchmarking.py) passes worker inputs and callables explicitly. [CUDA graph replay](../utils/fast_generation.py) reuses output storage. Consume results before the next replay. [Triton kernels](../ncm_kernels/) use a project-specific package name. |

## Compatibility details

- Canonical YAML lives in [configs](../configs/). The old `config/eval` and `config/benchmark` paths are relative symlinks. Use the canonical paths on systems without symlink support.
- The demo imports task generators directly. A missing optional dependency should identify the failing import in the log. Patch dependencies in their owning runtime module when writing tests.
- A run identifier and checkpoint path identify evaluation runs. They do not authenticate model bytes. Keep weights immutable during evaluation and use separate output directories for concurrent jobs.
- Legacy checkpoints may use `vqvae_vocab_size`, while the XSum v2 loader uses `vocab_sizes`. Pair a checkpoint with its matching builder. The [CPU reference fixture](../tests/quantization/reference.json) captures small models from the pre-move implementation.
