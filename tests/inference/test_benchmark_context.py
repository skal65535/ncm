from argparse import Namespace

import pytest
import torch
from omegaconf import OmegaConf

from utils.benchmarking import BenchmarkContext, InferenceBenchmark


@pytest.mark.parametrize("unconditional", [False, True])
def test_benchmark_prepares_worker_inputs(tmp_path, monkeypatch, unconditional):
    config = tmp_path / "bench.yaml"
    config.write_text("benchmark: {samples: 3, batch_size: 2, seed: 1}")
    args = Namespace(
        benchmark_config=config, out=str(tmp_path / "results.json"), cuda_graphs=False
    )
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 0)
    context = BenchmarkContext(
        args=args,
        config=OmegaConf.create({}),
        unconditional=unconditional,
        items=[1, 2, 3],
        refs=[],
        raw_ids=[],
        generate=lambda x, codes: (x, codes),
        prepare_prefix=lambda x: [x, 0],
        graph_runner=lambda: None,
        eos_token_id=9,
        cut_at_eos=False,
        checkpoint_dir=".",
        data_dir=".",
        levels=[2, 4],
        initial_probabilities=torch.tensor([0.0, 1.0]),
    )
    benchmark = InferenceBenchmark(context)
    benchmark.device = torch.device("cpu")
    assert benchmark.batches == [(0, 2), (2, 1)]
    prefix, codes = benchmark.request(2, 1)
    if unconditional:
        assert prefix.tolist() == [[9]]
        assert codes.tolist() == [[1, 1]]
    else:
        assert prefix.tolist() == [[3, 0]]
        assert codes is None
