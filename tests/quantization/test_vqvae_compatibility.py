from __future__ import annotations

from pathlib import Path
import sys

from omegaconf import OmegaConf
import pytest
import torch

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from models.quant import MultiscaleResidualVectorQuantizer
from models.vqvae import VQVAE
from utils.fast_generation import enable_resize_matmuls

def _manual_levels(vals: list[int]):
    return OmegaConf.create({"use_manual_levels": True, "manual_levels": vals})


def test_vqvae_guards_quantizers_without_index_api():
    """Finding #7: VQVAE index methods must raise NotImplementedError on OMP/Hybrid quantizers."""
    omp_cfg = OmegaConf.create(
        {
            "clss": "multiscale_cholesky_omp_quantizer",
            "levels": {"use_manual_levels": True, "manual_levels": [2, 4]},
            "sparsity": 2,
            "commitment_cost": 0.25,
        }
    )
    model = VQVAE(
        in_vocab_size=32,
        context_length=4,
        embed_dim=8,
        vqvae_vocab_size=[16, 16],
        n_layers=1,
        vector_quantizer_config=omp_cfg,
    ).eval()
    x = torch.randint(0, 32, (1, 4))
    idx = torch.zeros(1, 6, dtype=torch.long)

    for fn, arg in [
        (model.encode, x),
        (model.decode, idx),
        (model.get_ncm_inputs, x),
        (model.reconstruct_multiscales, x),
    ]:
        with pytest.raises(NotImplementedError):
            fn(arg)


def test_enable_resize_matmuls_tracks_module_moves():
    """Finding #8: enable_resize_matmuls must register non-persistent buffers so .to() moves them."""
    vq = MultiscaleResidualVectorQuantizer(
        vqvae_vocab_size=[16, 16, 16],
        embed_dim=8,
        levels=_manual_levels([1, 2, 4]),
        decay=0.99,
        commitment_cost=0.25,
    ).eval()

    state_keys_before = set(vq.state_dict().keys())
    enable_resize_matmuls(vq)
    assert set(vq.state_dict().keys()) == state_keys_before

    # Resize matrices must be registered buffers so vq.to(...) moves them automatically
    resize_bufs = {
        name: buf for name, buf in vq.named_buffers() if name.startswith("_fast_resize_")
    }
    assert len(resize_bufs) >= 2

    # Move module to meta device to verify registered buffers follow .to() automatically
    vq_meta = vq.to("meta")
    for name, buf in vq_meta.named_buffers():
        if name.startswith("_fast_resize_"):
            assert buf.device.type == "meta"

    # Also verify actual forward execution after moving devices (cpu -> mps/cuda -> cpu when available)
    vq2 = MultiscaleResidualVectorQuantizer(
        vqvae_vocab_size=[16, 16, 16],
        embed_dim=8,
        levels=_manual_levels([1, 2, 4]),
        decay=0.99,
        commitment_cost=0.25,
    ).eval()
    enable_resize_matmuls(vq2)
    alt_dev = (
        torch.device("mps")
        if torch.backends.mps.is_available()
        else (torch.device("cuda") if torch.cuda.is_available() else torch.device("cpu"))
    )
    vq2.to(alt_dev)
    q = torch.randn(1, 2, 8, device=alt_dev)
    out = vq2._up_to_full(q, 1, 4)
    assert out.device.type == alt_dev.type
    assert out.shape == (1, 4, 8)
    vq2.to("cpu")
    q_cpu = torch.randn(1, 2, 8, device="cpu")
    out_cpu = vq2._up_to_full(q_cpu, 1, 4)
    assert out_cpu.device.type == "cpu"
    assert out_cpu.shape == (1, 4, 8)


def test_restart_dead_codes_respects_per_level_thresholds():
    """Finding #9: _restart_dead_codes must not silently fall back to level-0 threshold."""
    vq = MultiscaleResidualVectorQuantizer(
        vqvae_vocab_size=[8, 8, 8],
        embed_dim=4,
        levels=_manual_levels([1, 2, 4]),
        decay=0.99,
        commitment_cost=0.25,
        restart_threshold=[0.0, 0.5, 2.0],
    )
    flat = torch.randn(4, 4)
    ema_cs = torch.full((8,), 1.0)  # < 2.0 (level 2), > 0.0 (level 0)
    ema_w = torch.zeros(8, 4)
    emb = vq.embeddings[2]

    # Omitting both threshold and level_idx when per-level thresholds exist must error
    with pytest.raises(ValueError):
        vq._restart_dead_codes(flat, ema_cs.clone(), ema_w.clone(), emb, threshold=None)

    # Passing level_idx=2 must use threshold=2.0 and revive codes (ema_cs=1.0 < 2.0)
    cs_l2 = ema_cs.clone()
    vq._restart_dead_codes(flat, cs_l2, ema_w.clone(), emb, threshold=None, level_idx=2)
    assert (cs_l2 > 1.0).all()
