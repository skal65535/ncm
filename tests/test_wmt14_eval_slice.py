"""Regression tests for batch-slice clamping in evaluate_wmt14_stage2."""

from __future__ import annotations

from pathlib import Path
import sys
from unittest.mock import patch

import torch

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
SCRIPTS_DIR = ROOT / "scripts"
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

import train_wmt14_c1 as wmt14


class _DummyVQ:
    def __init__(self, levels):
        self.levels = list(levels)


class _DummyS1:
    def __init__(self, levels, dim=4):
        self.vq = _DummyVQ(levels)
        self.dim = dim
        self.encode_batch_sizes: list[int] = []

    def encode_z(self, tgt):
        self.encode_batch_sizes.append(int(tgt.shape[0]))
        return torch.ones(tgt.shape[0], self.vq.levels[-1], self.dim)


class _DummyGen:
    def __init__(self, levels, vocab_v=8, dim=4):
        self.levels = list(levels)
        self.level_kinds = ["ema"] * len(levels)
        self.l0_query = torch.zeros(1, levels[0], dim)
        self.vocab_v = vocab_v
        self.training = True

    def eval(self):
        self.training = False
        return self

    def train(self):
        self.training = True
        return self

    def __call__(self, prefix_ctx, x_target, targets, dicts_norm, **kwargs):
        bs = prefix_ctx.shape[0]
        outputs = [torch.zeros(bs, lv, self.vocab_v) for lv in self.levels]
        h_levels = [torch.zeros(bs, lv, 4) for lv in self.levels]
        return outputs, h_levels


class _DummyTok:
    def decode(self, ids, skip_special_tokens=True):
        return "hello world"


def _run_eval(n_total: int, n_refs: int, n_eval: int, batch_size: int):
    levels = [2, 4]
    gen = _DummyGen(levels=levels)
    s1 = _DummyS1(levels=levels)
    eval_src = torch.ones((n_total, 6), dtype=torch.long)
    eval_tgt = torch.ones((n_total, 4), dtype=torch.long)
    eval_refs = [f"reference sentence {i}" for i in range(n_refs)]
    gen_batch_sizes: list[int] = []

    def fake_vq_encode_targets(vq, z):
        return [torch.zeros(z.shape[0], lv, dtype=torch.long) for lv in vq.levels]

    def fake_vq_targets_to_ncm_input(vq, targets):
        bs = targets[0].shape[0]
        return torch.zeros(bs, sum(vq.levels[1:]), 4)

    def fake_encode_prefix(qwen, src, pad_id, eos_id, device):
        return torch.zeros(src.shape[0], src.shape[1], 4), torch.zeros(src.shape, dtype=torch.bool)

    def fake_recon_z(gen_m, vq, h_levels, outputs, dicts_norm, **kwargs):
        bs = outputs[0].shape[0]
        return torch.ones(bs, vq.levels[-1], 4)

    def fake_gen_batch(gen_m, frozen_s1, qwen, src, *args, **kwargs):
        gen_batch_sizes.append(int(src.shape[0]))
        return torch.ones((src.shape[0], 4), dtype=torch.long)

    with (
        patch.object(wmt14, "vq_encode_targets", side_effect=fake_vq_encode_targets),
        patch.object(wmt14, "vq_targets_to_ncm_input", side_effect=fake_vq_targets_to_ncm_input),
        patch.object(wmt14, "encode_prefix_with_qwen", side_effect=fake_encode_prefix),
        patch.object(wmt14, "reconstruct_teacher_forced_z_hat", side_effect=fake_recon_z),
        patch.object(wmt14, "generate_translations_batch", side_effect=fake_gen_batch),
        patch.object(wmt14, "decode_summary_ids", return_value="hello world"),
    ):
        res = wmt14.evaluate_wmt14_stage2(
            gen=gen,
            frozen_s1=s1,
            qwen=None,
            gpt2_tok=_DummyTok(),
            eval_src=eval_src,
            eval_tgt=eval_tgt,
            eval_refs=eval_refs,
            qwen_pad_id=0,
            qwen_eos_id=1,
            device=torch.device("cpu"),
            dicts_norm=[None, None],
            n_eval=n_eval,
            batch_size=batch_size,
        )
    return res, s1.encode_batch_sizes, gen_batch_sizes


def test_evaluate_wmt14_clamps_generation_batch_to_n_eval():
    """n_eval not divisible by batch_size must not overshoot into extra rows."""
    res, _, gen_sizes = _run_eval(n_total=16, n_refs=16, n_eval=5, batch_size=8)
    assert res["n_eval"] == 5
    assert sum(gen_sizes) == 5
    assert len(res["samples"]) == 5


def test_evaluate_wmt14_clamps_n_run_to_len_eval_refs():
    """n_run must clamp to len(eval_refs) when eval_src has more rows than refs."""
    res, _, gen_sizes = _run_eval(n_total=16, n_refs=6, n_eval=10, batch_size=8)
    assert res["n_eval"] == 6
    assert sum(gen_sizes) == 6
    assert len(res["samples"]) == 6


def test_evaluate_wmt14_clamps_teacher_forced_batch_to_n_tf():
    """Teacher-forced loop must clamp its final slice to n_tf=256 when batch_size doesn't divide 256."""
    _, tf_sizes, _ = _run_eval(n_total=270, n_refs=270, n_eval=10, batch_size=48)
    assert sum(tf_sizes) == 256
    assert tf_sizes[-1] == 256 % 48
