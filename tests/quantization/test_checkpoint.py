"""CPU reference captured before splitting models.quant at 662f2ea."""

import json
from pathlib import Path

import pytest
import torch
from omegaconf import OmegaConf

from models import quant

CASES = {
    "MultiscaleResidualVectorQuantizer": {},
    "MultiscaleCholeskyOMPQuantizer": {"sparsity": 2},
    "HybridMultiscaleQuantizer": {"kinds": ["ema", "omp"], "sparsity": 2},
}
REFERENCE = Path(__file__).with_name("reference.json")


def snapshot(name, state=None):
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(71)
        model = getattr(quant, name)(
            vqvae_vocab_size=[8, 8],
            embed_dim=4,
            levels=OmegaConf.create(dict(use_manual_levels=True, manual_levels=[2, 4])),
            **CASES[name],
        )
        if state is not None:
            model.load_state_dict(
                {k: torch.tensor(v) for k, v in state.items()}, strict=True
            )
        model.eval()
        z = torch.linspace(-1, 1, 16).view(1, 4, 4).requires_grad_()
        output, loss, *_ = model(z)
        (output.sum() + loss).backward()
        return dict(
            state={k: v.tolist() for k, v in model.state_dict().items()},
            output=output.tolist(),
            gradient=z.grad.tolist(),
            loss=loss.item(),
        )


@pytest.mark.parametrize("name", CASES)
def test_reference_checkpoint(name):
    expected = json.loads(REFERENCE.read_text())[name]
    actual = snapshot(name, expected["state"])
    for key in ("output", "gradient", "loss"):
        torch.testing.assert_close(
            torch.tensor(actual[key]), torch.tensor(expected[key]), atol=1e-5, rtol=1e-4
        )
