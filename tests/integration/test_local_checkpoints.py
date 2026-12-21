"""Use trusted local checkpoints. These tests do not fetch models or data."""

from pathlib import Path

import pytest
import torch

from scripts.eval_wmt14_fren_ood_control import load_variant
from evaluation.xsum import load_v2_models
from sncm.generators.cnndm import build_stage1_cnndm
from sncm.generators.xsum_v2 import XSumV2Generator


@pytest.mark.artifacts
@pytest.mark.parametrize(
    "directory,variant",
    [
        ("showcase_12l_v2_goldilocks", "k6_s2_v1k"),
        ("cnndm_12l_v2", "k6_s2_v1k"),
        ("cnndm_12l_v2", "k9_ema"),
        ("wmt14_fren_v2", "k8_s2_v2k"),
        ("wmt14_fren_v2", "k11_ema"),
    ],
)
@torch.inference_mode()
def test_local_checkpoint_pair(directory, variant):
    root = Path("artifacts") / directory
    first = root / f"stage1_{variant}.pt"
    second = root / f"stage2_v2_{variant}.pt"
    if not first.exists() or not second.exists():
        pytest.skip(f"Missing local checkpoint pair for {root}/{variant}")
    cpu = torch.device("cpu")
    if directory == "wmt14_fren_v2":
        codec, gen, *_ = load_variant(root, variant, cpu)
        prefix = gen.encode_prefix_tokens(
            torch.zeros(1, gen.prefix_len, dtype=torch.long)
        )
    else:
        if directory == "cnndm_12l_v2":
            ck = torch.load(first, map_location=cpu, weights_only=False)
            codec, *_ = build_stage1_cnndm(
                variant, coherence_thresh=ck["coherence_thresh"]
            )
            codec.load_state_dict(ck["state_dict"], strict=True)
            codec.eval()
            ck = torch.load(second, map_location=cpu, weights_only=False)
            keys = (
                "levels",
                "level_kinds",
                "codebook_vs",
                "sparsity",
                "head_mode",
                "prefix_len",
                "n_embd",
                "n_layer",
                "n_head",
            )
            gen = XSumV2Generator(
                vqvae_embed_dim=codec.embed_dim, dropout=0.0, **{k: ck[k] for k in keys}
            ).eval()
            gen.load_state_dict(ck["state_dict"], strict=True)
        else:
            codec, gen, *_ = load_v2_models(first, second, cpu)
        prefix = gen.encode_prefix(torch.zeros(1, gen.prefix_len, 768))
    assert list(gen.levels) == list(codec.vq.levels)
    z = torch.zeros(1, gen.levels[-1], codec.embed_dim)
    assert torch.isfinite(codec.vq(z)[0]).all()
    hidden = gen.forward_single_level_hidden(prefix, z[:, : gen.levels[0]], 0)
    assert torch.isfinite(hidden).all()
