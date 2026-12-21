import pytest
import torch

from utils.fast_generation import CUDAGraphRunner


@pytest.mark.hardware
@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA graph support")
def test_graph_replay_matches_eager_with_new_prefix_and_codes():
    def generate(prefix, codes):
        return prefix * 3 + codes if codes is not None else prefix * 3

    graph = CUDAGraphRunner(generate)
    for i in range(3):
        prefix = torch.full((2, 4), i, device="cuda")
        for codes in (None, prefix + 1):
            assert torch.equal(graph(prefix, codes), generate(prefix, codes))
    assert len(graph.graphs) == 2
