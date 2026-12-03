"""Interactive web playground comparing NCM Baseline (EMA) vs. OMP variants
against our strongest result: `track_hybrid_signed` (EMA 0-7 + signed OMP 8-11).

Runs 100% locally on CPU using only Python's standard library + the repo's PyTorch models.
"""

from __future__ import annotations

import argparse
from collections import Counter
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import math
import os
from pathlib import Path
import pickle
import sys
import threading
import time
from typing import Any
from urllib.parse import urlparse

import torch
import torch.nn as nn
import torch.nn.functional as F
from omegaconf import OmegaConf

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from models.common import Block, LayerNorm, precompute_rope_cos_sin
from models.vqvae import VQVAE
from tokenization.bpe_tokenizer import BPETokenizer

try:
    from rouge_score import rouge_scorer
    from transformers import GPT2Model
    from scripts.train_xsum import (
        LEVELS as XSUM_LEVELS,
        PAD_ID as XSUM_PAD_ID,
        PREFIX_LEN as XSUM_PREFIX_LEN,
        XSumNextConceptGenerator,
        decode_summary_ids,
        generate_summaries_batch,
        get_tokenizer as get_xsum_tokenizer,
        load_stage1_checkpoint as load_xsum_s1,
        pick_device as pick_xsum_device,
        text_health_metrics as xsum_text_health,
    )
    _XSUM_DEPS_OK = True
except Exception:
    _XSUM_DEPS_OK = False

try:
    from scripts.train_tinystories_large import (
        LEVELS as TS_LARGE_LEVELS,
        LargeTSNextConceptGenerator,
        decode_story_ids as decode_ts_large_story,
        generate_stories_batch as generate_ts_large_batch,
        load_bpe_tokenizer as load_ts_large_bpe,
        load_stage1_checkpoint as load_ts_large_s1,
        pick_device as pick_ts_large_device,
        story_health_metrics as ts_large_health,
    )
    _TS_LARGE_DEPS_OK = True
except Exception:
    _TS_LARGE_DEPS_OK = False

try:
    from models.next_concept import NextConceptTransformer
    from tokenization.cholesky_omp import BatchedCholeskyOMP
    from tokenization.vqvae_tokenizer import VQVAETokenizer
    _WMT14_OFFICIAL_DEPS_OK = True
except Exception:
    _WMT14_OFFICIAL_DEPS_OK = False

DEFAULT_SCRATCH = (
    "/private/tmp/claude-501/-Users-skal-gskal-ncm/"
    "9b759aad-6732-4095-83fd-bfbc04f72708/scratchpad"
)

CONTEXT_LEN = 128
CODEBOOK_V = 512
N_EMBD, N_HEAD, N_LAYER = 128, 4, 3

VARIANT_SPECS = [
    {
        "id": "baseline",
        "label": "Baseline (EMA 0-11)",
        "short": "Baseline EMA",
        "kind": "rvq",
        "color": "#38bdf8",
        "stage1_ckpt": "phase1_train_baseline_ckpt.pt",
        "stage2_ckpt": "phase2_train_baseline_gen_ckpt.pt",
        "summary": "1-NN EMA codebook across all 12 levels (Stage 1: 87.38%, Gen. PPL: 1,119)",
    },
    {
        "id": "track_d0",
        "label": "Pure abs() OMP (0-11)",
        "short": "Pure abs() OMP",
        "kind": "omp",
        "color": "#f87171",
        "stage1_ckpt": "phase1_train_track_b_s1_k12_ckpt.pt",
        "stage2_ckpt": "phase2_train_track_d0_gen_ckpt.pt",
        "summary": "Unit-sphere abs() Cholesky-OMP s=1 on all 12 levels (Stage 1: 92.6%, Gen. PPL: 4,960)",
    },
    {
        "id": "track_hybrid",
        "label": "Hybrid abs() (EMA 0-7, OMP 8-11)",
        "short": "Hybrid abs()",
        "kind": "hybrid",
        "color": "#fbbf24",
        "stage1_ckpt": "phase1_train_track_hybrid_ckpt.pt",
        "stage2_ckpt": "phase2_train_track_hybrid_gen_ckpt.pt",
        "summary": "EMA 0-7 + abs() OMP 8-11 under fixed STE (Stage 1: 93.00%, Gen. PPL: 1,534)",
    },
    {
        "id": "track_hybrid_signed",
        "label": "Hybrid Signed (EMA 0-7, signed OMP 8-11)",
        "short": "Hybrid Signed (Ours)",
        "kind": "hybrid",
        "color": "#34d399",
        "stage1_ckpt": "phase1_train_track_hybrid_signed_ckpt.pt",
        "stage2_ckpt": "phase2_train_track_hybrid_signed_gen_ckpt.pt",
        "summary": "Strongest result: EMA 0-7 + signed=True OMP 8-11 (Stage 1: 92.96%, Gen. PPL: 1,123)",
    },
]

# Verified benchmark table from RESULT2.md (SS1-SS18)
RESULT_POINTS = [
    {"id": "baseline_gen", "label": "Baseline (EMA)", "s1_acc": 87.38, "s2_acc": 36.8, "rel_mse": 0.674, "gen_ppl": 1119, "entropy": 4.109, "repeat": 16.0, "group": "baseline"},
    {"id": "track_a_gen", "label": "Track A (ITAD)", "s1_acc": 88.00, "s2_acc": 36.7, "rel_mse": 0.611, "gen_ppl": 1153, "entropy": 4.111, "repeat": 17.0, "group": "itad"},
    {"id": "control_a_gen", "label": "Control A (Grad. Euclid)", "s1_acc": 86.46, "s2_acc": 34.65, "rel_mse": 0.700, "gen_ppl": 1168, "entropy": 4.142, "repeat": 17.5, "group": "control"},
    {"id": "track_d0_gen", "label": "Pure abs() OMP (s=1)", "s1_acc": 92.60, "s2_acc": 21.4, "rel_mse": 0.661, "gen_ppl": 4960, "entropy": 4.057, "repeat": 10.5, "group": "omp"},
    {"id": "track_c1_gen", "label": "Pure abs() OMP (s=2)", "s1_acc": 95.97, "s2_acc": 13.8, "rel_mse": 0.668, "gen_ppl": 3940, "entropy": 3.721, "repeat": 17.5, "group": "omp"},
    {"id": "track_c1_signed_gen", "label": "Signed OMP (s=2)", "s1_acc": 95.87, "s2_acc": 15.8, "rel_mse": 0.778, "gen_ppl": 3278, "entropy": 4.550, "repeat": 8.0, "group": "signed"},
    {"id": "control_b0a_gen", "label": "Control B0a (Signed s=1)", "s1_acc": 92.76, "s2_acc": 20.5, "rel_mse": 0.770, "gen_ppl": 1697, "entropy": 4.355, "repeat": 4.1, "group": "signed"},
    {"id": "control_b0b_gen", "label": "Control B0b (abs+margin)", "s1_acc": 92.58, "s2_acc": 18.7, "rel_mse": 0.736, "gen_ppl": 6082, "entropy": 3.843, "repeat": 7.1, "group": "omp"},
    {"id": "track_hybrid_gen", "label": "Hybrid abs() (EMA+OMP)", "s1_acc": 93.00, "s2_acc": 26.9, "rel_mse": 0.737, "gen_ppl": 1534, "entropy": 4.194, "repeat": 18.5, "group": "hybrid"},
    {"id": "track_hybrid_l11_gen", "label": "Hybrid L11 only", "s1_acc": 91.47, "s2_acc": 38.93, "rel_mse": 0.740, "gen_ppl": 1576, "entropy": 4.252, "repeat": 15.1, "group": "hybrid"},
    {"id": "track_hybrid_signed_gen", "label": "Hybrid Signed (OURS)", "s1_acc": 92.96, "s2_acc": 28.3, "rel_mse": 0.699, "gen_ppl": 1123, "entropy": 4.153, "repeat": 15.0, "group": "ours"},
    {"id": "track_d0_gen_corr", "label": "OMP + Corrupt (collapse)", "s1_acc": 92.60, "s2_acc": 21.4, "rel_mse": 0.678, "gen_ppl": 228, "entropy": 2.540, "repeat": 47.5, "group": "collapse"},
    {"id": "track_c3_gen_corr", "label": "Coupled + Corrupt (collapse)", "s1_acc": 95.97, "s2_acc": 14.2, "rel_mse": 0.681, "gen_ppl": 455, "entropy": 2.740, "repeat": 50.5, "group": "collapse"},
    {"id": "control_b0a_upred_gen", "label": "Signed + u_pred (collapse)", "s1_acc": 92.76, "s2_acc": 21.1, "rel_mse": 0.758, "gen_ppl": 386, "entropy": 2.717, "repeat": 41.6, "group": "collapse"},
]


# Verified 3-seed TinyStories replication from RESULT2.md SS20
SEED_REPLICATION = [
    {"variant": "baseline_gen (EMA)", "seed": 0, "s1_acc": 87.38, "s2_acc": 36.80, "rel_mse": 0.674, "gen_ppl": 1118.67, "entropy": 4.109, "repeat": None, "group": "baseline"},
    {"variant": "baseline_gen (EMA)", "seed": 1, "s1_acc": 87.59, "s2_acc": 36.44, "rel_mse": 0.685, "gen_ppl": 1157.04, "entropy": 4.120, "repeat": 18.6, "group": "baseline"},
    {"variant": "baseline_gen (EMA)", "seed": 2, "s1_acc": 87.50, "s2_acc": 36.04, "rel_mse": 0.686, "gen_ppl": 1130.07, "entropy": 4.124, "repeat": 18.5, "group": "baseline"},
    {"variant": "track_hybrid_signed_gen (Ours)", "seed": 0, "s1_acc": 92.96, "s2_acc": 28.35, "rel_mse": 0.700, "gen_ppl": 1123.06, "entropy": 4.153, "repeat": 15.0, "group": "ours"},
    {"variant": "track_hybrid_signed_gen (Ours)", "seed": 1, "s1_acc": 92.90, "s2_acc": 28.21, "rel_mse": 0.698, "gen_ppl": 1133.66, "entropy": 4.164, "repeat": 14.2, "group": "ours"},
    {"variant": "track_hybrid_signed_gen (Ours)", "seed": 2, "s1_acc": 92.90, "s2_acc": 28.22, "rel_mse": 0.690, "gen_ppl": 1142.03, "entropy": 4.158, "repeat": 13.6, "group": "ours"},
]

# Verified WMT14 domain-transfer check from RESULT2.md SS19 (unconditional, 3,003 docs)
WMT14_RESULTS = [
    {"variant": "baseline_gen_wmt14 (EMA)", "s1_acc": None, "s2_acc": None, "rel_mse": None, "gen_ppl": 4951, "entropy": 4.077, "word_rep": 5.6, "char_rep": None, "note": "Healthy baseline", "group": "baseline"},
    {"variant": "track_d0_gen_wmt14 (pure abs() OMP s=1)", "s1_acc": None, "s2_acc": None, "rel_mse": None, "gen_ppl": 5.95, "entropy": 1.003, "word_rep": 42.9, "char_rep": None, "note": "Severe collapse", "group": "collapse"},
    {"variant": "track_hybrid_gen_wmt14 (EMA 0-7, abs OMP 8-11)", "s1_acc": 69.49, "s2_acc": 77.07, "rel_mse": 0.541, "gen_ppl": 7758, "entropy": 4.198, "word_rep": 13.5, "char_rep": 6.7, "note": "No char-collapse", "group": "hybrid"},
    {"variant": "track_hybrid_signed_gen_wmt14 (EMA 0-7, signed OMP 8-11)", "s1_acc": 68.69, "s2_acc": 78.08, "rel_mse": 0.544, "gen_ppl": 8281, "entropy": 4.346, "word_rep": 11.3, "char_rep": 5.7, "note": "+6.7% vs abs(); no transfer", "group": "warn"},
]


class _Cfg:
    def __init__(self, **kw: Any):
        self.__dict__.update(kw)


class MinimalGenerator(nn.Module):
    def __init__(self, vqvae_embed_dim: int, levels: list[int], is_idx: bool, sparsity: int, V: int):
        super().__init__()
        self.levels = levels
        self.is_idx = is_idx
        self.sparsity = sparsity
        self.V = V
        n_levels = len(levels)

        cfg = _Cfg(n_embd=N_EMBD, n_head=N_HEAD, bias=True, dropout=0.0, use_qk_norm=True)
        self.wte = nn.Linear(vqvae_embed_dim, N_EMBD, bias=True)
        self.blocks = nn.ModuleList([Block(cfg) for _ in range(N_LAYER)])
        self.ln_f = LayerNorm(N_EMBD, bias=True)
        self.wle = nn.Embedding(n_levels, N_EMBD)

        head_dim = N_EMBD // N_HEAD
        pos_full = torch.cat(
            [torch.zeros(1, dtype=torch.long)]
            + [torch.arange(l, dtype=torch.long) for l in levels]
        )
        cos_full, sin_full = precompute_rope_cos_sin(pos_full, head_dim, 100000)
        self.register_buffer("rope_cos", cos_full, persistent=False)
        self.register_buffer("rope_sin", sin_full, persistent=False)

        level_id_target = torch.cat(
            [torch.full((l,), i, dtype=torch.long) for i, l in enumerate(levels)]
        )
        level_id_full = torch.cat([torch.full((1,), -1, dtype=torch.long), level_id_target])
        same_level = level_id_full[:, None] == level_id_full[None, :]
        is_prefix_col = level_id_full == -1
        can_attend = same_level | is_prefix_col[None, :]
        attn_mask = torch.where(can_attend, torch.zeros(()), torch.full((), float("-inf")))
        self.register_buffer("attn_mask", attn_mask.view(1, 1, *attn_mask.shape), persistent=False)
        self.register_buffer("level_id_target", level_id_target, persistent=False)

        self.l0_query = nn.Parameter(torch.zeros(1, levels[0], vqvae_embed_dim))
        if is_idx:
            self.heads = nn.ModuleList([nn.Linear(N_EMBD, V) for _ in levels])
        else:
            self.support_heads = nn.ModuleList(
                [nn.ModuleList([nn.Linear(N_EMBD, V) for _ in range(sparsity)]) for _ in levels]
            )
            self.alpha_heads = nn.ModuleList([nn.Linear(N_EMBD, sparsity) for _ in levels])

    def forward_partial(self, x_target_so_far: torch.Tensor, prefix: torch.Tensor) -> torch.Tensor:
        t_partial = x_target_so_far.shape[1]
        mask = self.attn_mask[:, :, : t_partial + 1, : t_partial + 1]
        cos, sin = self.rope_cos[: t_partial + 1], self.rope_sin[: t_partial + 1]
        h_target = self.wte(x_target_so_far) + self.wle(self.level_id_target[:t_partial])
        h_prefix = self.wte(prefix)
        h = torch.cat([h_prefix, h_target], dim=1)
        for block in self.blocks:
            h = block(h, attn_mask=mask, rope_cos_sin=(cos, sin))
        return self.ln_f(h)[:, 1:, :]


class HybridGenerator(nn.Module):
    def __init__(self, vqvae_embed_dim: int, levels: list[int], level_kinds: list[str], sparsity: int, V: int):
        super().__init__()
        self.levels = levels
        self.level_kinds = level_kinds
        self.sparsity = sparsity
        self.V = V
        n_levels = len(levels)

        cfg = _Cfg(n_embd=N_EMBD, n_head=N_HEAD, bias=True, dropout=0.0, use_qk_norm=True)
        self.wte = nn.Linear(vqvae_embed_dim, N_EMBD, bias=True)
        self.blocks = nn.ModuleList([Block(cfg) for _ in range(N_LAYER)])
        self.ln_f = LayerNorm(N_EMBD, bias=True)
        self.wle = nn.Embedding(n_levels, N_EMBD)

        head_dim = N_EMBD // N_HEAD
        pos_full = torch.cat(
            [torch.zeros(1, dtype=torch.long)]
            + [torch.arange(l, dtype=torch.long) for l in levels]
        )
        cos_full, sin_full = precompute_rope_cos_sin(pos_full, head_dim, 100000)
        self.register_buffer("rope_cos", cos_full, persistent=False)
        self.register_buffer("rope_sin", sin_full, persistent=False)

        level_id_target = torch.cat(
            [torch.full((l,), i, dtype=torch.long) for i, l in enumerate(levels)]
        )
        level_id_full = torch.cat([torch.full((1,), -1, dtype=torch.long), level_id_target])
        same_level = level_id_full[:, None] == level_id_full[None, :]
        is_prefix_col = level_id_full == -1
        can_attend = same_level | is_prefix_col[None, :]
        attn_mask = torch.where(can_attend, torch.zeros(()), torch.full((), float("-inf")))
        self.register_buffer("attn_mask", attn_mask.view(1, 1, *attn_mask.shape), persistent=False)
        self.register_buffer("level_id_target", level_id_target, persistent=False)

        self.l0_query = nn.Parameter(torch.zeros(1, levels[0], vqvae_embed_dim))

        self.heads = nn.ModuleList()
        self.support_heads = nn.ModuleList()
        self.alpha_heads = nn.ModuleList()
        for kind in level_kinds:
            if kind == "ema":
                self.heads.append(nn.Linear(N_EMBD, V))
                self.support_heads.append(None)
                self.alpha_heads.append(None)
            else:
                self.heads.append(None)
                self.support_heads.append(nn.ModuleList([nn.Linear(N_EMBD, V) for _ in range(sparsity)]))
                self.alpha_heads.append(nn.Linear(N_EMBD, sparsity))

    def forward_partial(self, x_target_so_far: torch.Tensor, prefix: torch.Tensor) -> torch.Tensor:
        t_partial = x_target_so_far.shape[1]
        mask = self.attn_mask[:, :, : t_partial + 1, : t_partial + 1]
        cos, sin = self.rope_cos[: t_partial + 1], self.rope_sin[: t_partial + 1]
        h_target = self.wte(x_target_so_far) + self.wle(self.level_id_target[:t_partial])
        h_prefix = self.wte(prefix)
        h = torch.cat([h_prefix, h_target], dim=1)
        for block in self.blocks:
            h = block(h, attn_mask=mask, rope_cos_sin=(cos, sin))
        return self.ln_f(h)[:, 1:, :]


def _sample_from_logits(logits: torch.Tensor, temperature: float, gen_rng: torch.Generator) -> torch.Tensor:
    if temperature <= 0.0:
        return logits.argmax(-1)
    probs = F.softmax(logits / temperature, dim=-1)
    orig_shape = probs.shape[:-1]
    flat = probs.reshape(-1, probs.shape[-1])
    idx = torch.multinomial(flat, 1, generator=gen_rng).squeeze(-1)
    return idx.reshape(orig_shape)


def _text_metrics(text: str, token_ids: list[int]) -> dict[str, Any]:
    clean_ids = [t for t in token_ids if t not in (0, 1)]
    if clean_ids:
        counts = Counter(clean_ids)
        n = len(clean_ids)
        entropy = -sum((c / n) * math.log(c / n) for c in counts.values())
    else:
        entropy = 0.0

    words = text.split()
    if len(words) >= 2:
        word_rep = sum(1 for a, b in zip(words, words[1:]) if a == b) / (len(words) - 1)
    else:
        word_rep = 0.0

    stripped = text.strip()
    if len(stripped) >= 2:
        char_rep = sum(1 for a, b in zip(stripped, stripped[1:]) if a == b) / (len(stripped) - 1)
    else:
        char_rep = 0.0

    collapsed = entropy < 3.0 or word_rep > 0.35 or char_rep > 0.22
    return {
        "entropy": round(entropy, 3),
        "word_repeat_pct": round(word_rep * 100.0, 1),
        "char_repeat_pct": round(char_rep * 100.0, 1),
        "status": "collapse" if collapsed else "healthy",
    }


class DemoRuntime:
    def __init__(self, ckpt_dir: Path):
        self.ckpt_dir = ckpt_dir
        tok_dir = ROOT / "artifacts" / "tinystories"
        cfg = OmegaConf.load(tok_dir / "config.yaml").tokenizer.pre_tokenizer
        cfg.vocab_file_path = str(tok_dir / cfg.vocab_file_path)
        cfg.merges_file_path = str(tok_dir / cfg.merges_file_path)
        self.pre_tok = BPETokenizer.from_config(cfg)

        self.models: dict[str, dict[str, Any]] = {}
        for spec in VARIANT_SPECS:
            s1_path = ckpt_dir / spec["stage1_ckpt"]
            s2_path = ckpt_dir / spec["stage2_ckpt"]
            if not s1_path.exists() or not s2_path.exists():
                raise FileNotFoundError(f"Missing checkpoint for {spec['id']}: {s1_path} / {s2_path}")

            ckpt = torch.load(s1_path, map_location="cpu", weights_only=False)
            s1 = VQVAE(
                **ckpt["common"],
                vqvae_vocab_size=ckpt["vqvae_vocab_size"],
                vector_quantizer_config=OmegaConf.create(ckpt["vq_cfg"]),
            )
            missing, unexpected = s1.load_state_dict(ckpt["state_dict"], strict=False)
            bad = [k for k in missing + unexpected if not k.endswith("ema_usage")]
            if bad:
                raise RuntimeError(f"State dict mismatch for {spec['id']}: {bad}")
            s1.eval()
            for p in s1.parameters():
                p.requires_grad_(False)

            levels = list(s1.vq.levels)
            if spec["kind"] == "hybrid":
                s2 = HybridGenerator(s1.embed_dim, levels, list(s1.vq.kinds), sparsity=1, V=CODEBOOK_V)
            else:
                s2 = MinimalGenerator(s1.embed_dim, levels, is_idx=(spec["kind"] == "rvq"), sparsity=1, V=CODEBOOK_V)
            s2_state = torch.load(s2_path, map_location="cpu", weights_only=True)
            s2.load_state_dict(s2_state)
            s2.eval()
            for p in s2.parameters():
                p.requires_grad_(False)

            self.models[spec["id"]] = {
                "spec": spec,
                "s1": s1,
                "s2": s2,
                "levels": levels,
            }

        self.presets = self._load_presets()
        self.flip_data = self._load_flip_json()

    def _load_presets(self) -> list[dict[str, str]]:
        presets: list[dict[str, str]] = []
        val_path = self.ckpt_dir / "ts_val_0.json"
        if val_path.exists():
            with open(val_path) as f:
                rows = json.load(f).get("rows", [])
            for i in [0, 3, 7, 12, 19, 25]:
                if i < len(rows):
                    txt = rows[i]["row"]["text"].strip().replace("\n", " ")
                    presets.append({"title": f"TinyStories Val #{i}", "text": txt[:520]})
        if not presets:
            presets.append({
                "title": "Sample Story",
                "text": (
                    "Once upon a time, there was a little girl named Lily who loved to play "
                    "in the garden. One sunny morning she found a tiny blue bird sitting on "
                    "the wooden fence."
                ),
            })
        return presets

    def _load_flip_json(self) -> dict[str, Any] | None:
        p = self.ckpt_dir / "diag_flip_hybrid_signed_results.json"
        if p.exists():
            with open(p) as f:
                return json.load(f)
        return None

    def _encode_text(self, text: str) -> tuple[torch.Tensor, int]:
        raw_ids = self.pre_tok.encode(text)[:CONTEXT_LEN]
        real_len = len(raw_ids)
        padded = raw_ids + [self.pre_tok.pad_token_id] * (CONTEXT_LEN - real_len)
        return torch.tensor([padded], dtype=torch.long), real_len

    def _token_pieces(self, ids: list[int]) -> list[str]:
        return [self.pre_tok.decode([t], skip_special_tokens=False) for t in ids]

    @torch.no_grad()
    def _encode_level_by_level(self, model_entry: dict[str, Any], z: torch.Tensor):
        """Return per-level (codes_list, z_hats_cumulative, z_rests_clean, level_kinds)."""
        s1 = model_entry["s1"]
        vq = s1.vq
        kind = model_entry["spec"]["kind"]
        levels = model_entry["levels"]
        L = levels[-1]
        num_levels = len(levels)

        z_rest = z.float().clone()
        z_hat = torch.zeros_like(z_rest)
        codes_per_level: list[list[int]] = []
        z_hats: list[torch.Tensor] = []
        z_rests: list[torch.Tensor] = []
        level_kinds: list[str] = []

        for i, level in enumerate(levels):
            z_rests.append(z_rest.clone())
            if kind == "rvq":
                flat_in = vq._down_for_quant(z_rest, i, level) if i != num_levels - 1 else z_rest
                cond = vq._align_cond(z_hat, i, level)
                flat_in = vq._itad_forward(flat_in, cond, i)
                emb_i = vq.embeddings[i]
                idx = torch.argmin(vq._distances(flat_in.reshape(-1, s1.embed_dim), emb_i.weight), dim=1).view(1, level)
                q_blc = vq._itad_inverse(emb_i(idx), cond, i)
                quantized = vq._up_to_full(q_blc, i, L) if i != num_levels - 1 else q_blc
                quantized = vq._apply_quant_resi(quantized, i)
                codes_per_level.append(idx[0].tolist())
                level_kinds.append("ema")
            elif kind == "omp":
                flat_in = vq._downsample(z_rest, level) if i != num_levels - 1 else z_rest
                u_hat, support, _ = vq.quantizers[i](flat_in)
                quantized = vq._upsample(u_hat, L) if i != num_levels - 1 else u_hat
                quantized = vq._apply_quant_resi(quantized, i)
                codes_per_level.append(support[0, :, 0].tolist())
                level_kinds.append("omp")
            else:
                flat_in = vq._downsample(z_rest, level) if i != num_levels - 1 else z_rest
                unit = vq.units[i]
                if vq.kinds[i] == "ema":
                    q_blc, idx = unit(flat_in, training=False)
                    codes_per_level.append(idx[0].tolist())
                    level_kinds.append("ema")
                else:
                    q_blc, support, _ = unit(flat_in)
                    codes_per_level.append(support[0, :, 0].tolist())
                    level_kinds.append("omp-signed" if unit.signed else "omp")
                quantized = vq._upsample(q_blc, L) if i != num_levels - 1 else q_blc
                quantized = vq._apply_quant_resi(quantized, i)

            z_hat = z_hat + quantized
            z_rest = z_rest - quantized
            z_hats.append(z_hat.clone())

        return codes_per_level, z_hats, z_rests, level_kinds

    @torch.no_grad()
    def reconstruct(self, text: str) -> dict[str, Any]:
        t0 = time.perf_counter()
        x, real_len = self._encode_text(text)
        target_ids = x[0, :real_len].tolist()
        target_pieces = self._token_pieces(target_ids)

        variants_out = []
        for spec in VARIANT_SPECS:
            entry = self.models[spec["id"]]
            s1 = entry["s1"]
            z = s1.encode_z(x)
            sig_power = float(z.pow(2).mean().item()) + 1e-12
            codes_per_level, z_hats, _, level_kinds = self._encode_level_by_level(entry, z)

            trajectory = []
            for lvl_idx, zh in enumerate(z_hats):
                pred_ids = s1.decoder(zh).argmax(-1)[0, :real_len].tolist()
                matches = [a == b for a, b in zip(target_ids, pred_ids)]
                acc = sum(matches) / max(real_len, 1)
                rel_mse = float((zh - z).pow(2).mean().item() / sig_power)
                trajectory.append({
                    "level": lvl_idx,
                    "size": entry["levels"][lvl_idx],
                    "kind": level_kinds[lvl_idx],
                    "acc": round(acc * 100.0, 2),
                    "rel_mse": round(rel_mse, 4),
                    "text": self.pre_tok.decode(pred_ids, skip_special_tokens=True),
                    "pieces": self._token_pieces(pred_ids),
                    "matches": matches,
                })

            final = trajectory[-1]
            variants_out.append({
                "id": spec["id"],
                "label": spec["label"],
                "short": spec["short"],
                "color": spec["color"],
                "final_acc": final["acc"],
                "final_rel_mse": final["rel_mse"],
                "trajectory": trajectory,
            })

        return {
            "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 1),
            "n_tokens": real_len,
            "target_pieces": target_pieces,
            "variants": variants_out,
        }

    @torch.no_grad()
    def perturb(self, text: str, eps: float, seed: int, mode: str) -> dict[str, Any]:
        t0 = time.perf_counter()
        x, real_len = self._encode_text(text)
        target_ids = x[0, :real_len].tolist()
        eps = float(max(0.0, min(eps, 0.5)))
        mode = "isolated" if mode == "isolated" else "cascaded"

        variants_out = []
        for spec in VARIANT_SPECS:
            entry = self.models[spec["id"]]
            s1 = entry["s1"]
            vq = s1.vq
            kind = spec["kind"]
            levels = entry["levels"]
            z = s1.encode_z(x)
            z_std = float(z.std().item())

            clean_codes, clean_zhats, clean_zrests, level_kinds = self._encode_level_by_level(entry, z)

            rng = torch.Generator().manual_seed(int(seed))
            noise = torch.randn(z.shape, generator=rng) * (eps * z_std)

            if mode == "cascaded":
                noisy_codes, noisy_zhats, _, _ = self._encode_level_by_level(entry, z + noise)
                final_noisy_zhat = noisy_zhats[-1]
            else:
                noisy_codes = []
                for i, level in enumerate(levels):
                    zr = clean_zrests[i]
                    zr_std = float(zr.std().item())
                    n_i = torch.randn(zr.shape, generator=rng) * (eps * zr_std)
                    zr_noisy = zr + n_i
                    if kind == "rvq":
                        flat_in = vq._down_for_quant(zr_noisy, i, level) if i != len(levels) - 1 else zr_noisy
                        cond = vq._align_cond(clean_zhats[i - 1] if i > 0 else torch.zeros_like(zr), i, level)
                        flat_in = vq._itad_forward(flat_in, cond, i)
                        idx = torch.argmin(
                            vq._distances(flat_in.reshape(-1, s1.embed_dim), vq.embeddings[i].weight), dim=1
                        ).view(1, level)
                        noisy_codes.append(idx[0].tolist())
                    elif kind == "omp":
                        flat_in = vq._downsample(zr_noisy, level) if i != len(levels) - 1 else zr_noisy
                        _, support, _ = vq.quantizers[i](flat_in)
                        noisy_codes.append(support[0, :, 0].tolist())
                    else:
                        flat_in = vq._downsample(zr_noisy, level) if i != len(levels) - 1 else zr_noisy
                        unit = vq.units[i]
                        if vq.kinds[i] == "ema":
                            _, idx = unit(flat_in, training=False)
                            noisy_codes.append(idx[0].tolist())
                        else:
                            _, support, _ = unit(flat_in)
                            noisy_codes.append(support[0, :, 0].tolist())
                _, casc_zhats, _, _ = self._encode_level_by_level(entry, z + noise)
                final_noisy_zhat = casc_zhats[-1]

            per_level_flips = []
            flip_rates = []
            for c_clean, c_noisy in zip(clean_codes, noisy_codes):
                flips = [1 if a != b else 0 for a, b in zip(c_clean, c_noisy)]
                per_level_flips.append(flips)
                flip_rates.append(round(sum(flips) / max(len(flips), 1) * 100.0, 1))

            clean_pred = s1.decoder(clean_zhats[-1]).argmax(-1)[0, :real_len].tolist()
            noisy_pred = s1.decoder(final_noisy_zhat).argmax(-1)[0, :real_len].tolist()
            clean_acc = sum(a == b for a, b in zip(target_ids, clean_pred)) / max(real_len, 1)
            noisy_acc = sum(a == b for a, b in zip(target_ids, noisy_pred)) / max(real_len, 1)

            variants_out.append({
                "id": spec["id"],
                "label": spec["label"],
                "short": spec["short"],
                "color": spec["color"],
                "levels": levels,
                "level_kinds": level_kinds,
                "mean_flip_pct": round(sum(flip_rates) / len(flip_rates), 1),
                "flip_rates": flip_rates,
                "flip_grid": per_level_flips,
                "clean_acc": round(clean_acc * 100.0, 1),
                "noisy_acc": round(noisy_acc * 100.0, 1),
                "noisy_text": self.pre_tok.decode(noisy_pred, skip_special_tokens=True),
            })

        return {
            "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 1),
            "eps": eps,
            "mode": mode,
            "variants": variants_out,
        }

    @torch.no_grad()
    def generate(self, seed: int, temperature: float) -> dict[str, Any]:
        t0 = time.perf_counter()
        temperature = float(max(0.0, min(temperature, 2.0)))

        variants_out = []
        for spec in VARIANT_SPECS:
            entry = self.models[spec["id"]]
            s1 = entry["s1"]
            s2 = entry["s2"]
            vq = s1.vq
            kind = spec["kind"]
            levels = entry["levels"]
            L = levels[-1]

            gen_rng = torch.Generator().manual_seed(int(seed))
            prefix_id = torch.full((1, 1), self.pre_tok.pad_token_id, dtype=torch.long)
            prefix = s1.encoder.wte(prefix_id).detach()
            z_hat = torch.zeros(1, L, s1.embed_dim)
            x_so_far = s2.l0_query.clone()

            level_texts = []
            level_kinds = []
            for level_idx, level in enumerate(levels):
                h = s2.forward_partial(x_so_far, prefix)
                h_level = h[:, -level:, :]

                if kind == "rvq":
                    idx_level = _sample_from_logits(s2.heads[level_idx](h_level), temperature, gen_rng)
                    z_q_level = vq.embeddings[level_idx](idx_level)
                    cond = vq._align_cond(z_hat, level_idx, level)
                    z_q_level = vq._itad_inverse(z_q_level, cond, level_idx)
                    quantized = vq._up_to_full(z_q_level, level_idx, L) if level_idx != len(levels) - 1 else z_q_level
                    quantized = vq._apply_quant_resi(quantized, level_idx)
                    level_kinds.append("ema")
                elif kind == "omp":
                    D = F.normalize(vq.quantizers[level_idx].dictionary, p=2, dim=-1)
                    alpha_pred = s2.alpha_heads[level_idx](h_level)
                    support_logits = torch.stack(
                        [head(h_level) for head in s2.support_heads[level_idx]], dim=2
                    )
                    support_pred = _sample_from_logits(support_logits, temperature, gen_rng)
                    u_hat = (alpha_pred.unsqueeze(-1) * D[support_pred]).sum(dim=2)
                    quantized = vq._upsample(u_hat, L) if level_idx != len(levels) - 1 else u_hat
                    quantized = vq._apply_quant_resi(quantized, level_idx)
                    level_kinds.append("omp")
                else:
                    unit = vq.units[level_idx]
                    if vq.kinds[level_idx] == "ema":
                        idx_level = _sample_from_logits(s2.heads[level_idx](h_level), temperature, gen_rng)
                        z_q_level = unit.embedding(idx_level)
                        level_kinds.append("ema")
                    else:
                        D = F.normalize(unit.dictionary, p=2, dim=-1)
                        alpha_pred = s2.alpha_heads[level_idx](h_level)
                        support_logits = torch.stack(
                            [head(h_level) for head in s2.support_heads[level_idx]], dim=2
                        )
                        support_pred = _sample_from_logits(support_logits, temperature, gen_rng)
                        z_q_level = (alpha_pred.unsqueeze(-1) * D[support_pred]).sum(dim=2)
                        level_kinds.append("omp-signed" if unit.signed else "omp")
                    quantized = vq._upsample(z_q_level, L) if level_idx != len(levels) - 1 else z_q_level
                    quantized = vq._apply_quant_resi(quantized, level_idx)

                z_hat = z_hat + quantized
                if level_idx + 1 < len(levels):
                    nxt = F.interpolate(
                        z_hat.transpose(-1, -2), size=(levels[level_idx + 1],), mode="area"
                    ).transpose(-1, -2)
                    x_so_far = torch.cat([x_so_far, nxt], dim=1)

                tok_ids = s1.decoder(z_hat).argmax(-1)[0].tolist()
                level_texts.append(self.pre_tok.decode(tok_ids, skip_special_tokens=True))

            final_ids = s1.decoder(z_hat).argmax(-1)[0].tolist()
            final_text = level_texts[-1]
            variants_out.append({
                "id": spec["id"],
                "label": spec["label"],
                "short": spec["short"],
                "color": spec["color"],
                "levels": levels,
                "level_kinds": level_kinds,
                "level_texts": level_texts,
                "text": final_text,
                "metrics": _text_metrics(final_text, final_ids),
            })

        return {
            "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 1),
            "seed": int(seed),
            "temperature": temperature,
            "variants": variants_out,
        }

    def metadata(self) -> dict[str, Any]:
        return {
            "variants": VARIANT_SPECS,
            "presets": self.presets,
            "results": RESULT_POINTS,
            "seed_replication": SEED_REPLICATION,
            "wmt14_results": WMT14_RESULTS,
            "flip_data": self.flip_data,
        }


XSUM_VARIANT_SPECS = [
    {
        "id": "baseline",
        "s1_file": "stage1_baseline.pt",
        "s2_file": "stage2_baseline.pt",
        "s1_metrics_file": "stage1_baseline_metrics.json",
        "s2_results_file": "stage2_baseline_results.json",
        "label": "XSum Baseline (EMA 0-8)",
        "short": "Baseline EMA",
        "color": "#38bdf8",
        "description": "All 9 levels EMA RVQ (33.8M S1 + 18.1M S2 + frozen GPT-2 124M)",
    },
    {
        "id": "hybrid_signed",
        "s1_file": "stage1_hybrid_signed.pt",
        "s2_file": "stage2_hybrid_signed.pt",
        "s1_metrics_file": "stage1_hybrid_signed_metrics.json",
        "s2_results_file": "stage2_hybrid_signed_results.json",
        "label": "XSum Hybrid Signed v1 (old STE)",
        "short": "Hybrid Signed v1",
        "color": "#fbbf24",
        "description": "6 EMA + 3 signed-OMP s=1 (old per-level STE: 79.2% S1, 15.27 greedy R1, 6.3% rep)",
    },
    {
        "id": "hybrid_signed_v4",
        "s1_file": "stage1_hybrid_signed_v4.pt",
        "s2_file": "stage2_hybrid_signed_v4.pt",
        "s1_metrics_file": "stage1_hybrid_signed_v4_metrics.json",
        "s2_results_file": "stage2_hybrid_signed_v4_results.json",
        "label": "XSum Hybrid Signed v4 (clean_ste=True, Ours)",
        "short": "Hybrid Signed v4 (clean_ste)",
        "color": "#34d399",
        "description": "6 EMA + 3 signed-OMP s=1 with clean_ste=True: 93.1% S1 (+2.1pp), best T=0.7 ROUGE (14.17/1.25/11.15)",
    },
]


class XSumRuntime:
    """Thread-safe runtime for Large XSum conditional summarization (Baseline vs. Hybrid Signed)."""

    def __init__(self, xsum_dir: Path):
        self.xsum_dir = xsum_dir
        self.available = False
        self.device_name = "cpu"
        self.variants: dict[str, dict[str, Any]] = {}
        self.presets: list[dict[str, Any]] = []
        self.benchmarks: dict[str, Any] = {}
        self._lock = threading.Lock()

        if not _XSUM_DEPS_OK:
            return

        available_specs = [
            spec for spec in XSUM_VARIANT_SPECS
            if (xsum_dir / spec["s1_file"]).exists() and (xsum_dir / spec["s2_file"]).exists()
        ]
        if not available_specs:
            return
        self.active_specs = available_specs

        self.device = pick_xsum_device()
        self.device_name = str(self.device)
        self.tok = get_xsum_tokenizer()
        self.scorer = rouge_scorer.RougeScorer(["rouge1", "rouge2", "rougeL"], use_stemmer=True)
        self.gpt2 = GPT2Model.from_pretrained("gpt2", local_files_only=True).to(self.device).eval()
        for p in self.gpt2.parameters():
            p.requires_grad_(False)

        for spec in self.active_specs:
            vid = spec["id"]
            s1, _ = load_xsum_s1(str(xsum_dir / spec["s1_file"]), self.device)
            s2_ckpt = torch.load(xsum_dir / spec["s2_file"], map_location="cpu", weights_only=False)
            gen = XSumNextConceptGenerator(
                vqvae_embed_dim=s2_ckpt["vqvae_embed_dim"],
                levels=s2_ckpt["levels"],
                level_kinds=s2_ckpt["level_kinds"],
                codebook_v=s2_ckpt["codebook_v"],
                prefix_len=s2_ckpt["prefix_len"],
                n_embd=s2_ckpt["n_embd"],
                n_layer=s2_ckpt["n_layer"],
                n_head=s2_ckpt["n_head"],
                dropout=0.0,
            )
            gen.load_state_dict(s2_ckpt["state_dict"])
            gen.to(self.device).eval()
            for p in gen.parameters():
                p.requires_grad_(False)
            self.variants[vid] = {
                "spec": spec,
                "s1": s1,
                "s2": gen,
                "level_kinds": list(s2_ckpt["level_kinds"]),
            }

            s1_m_path = xsum_dir / spec["s1_metrics_file"]
            s2_r_path = xsum_dir / spec["s2_results_file"]
            s1_m = json.loads(s1_m_path.read_text())["final"] if s1_m_path.exists() else {}
            s2_r = json.loads(s2_r_path.read_text()) if s2_r_path.exists() else {}
            self.benchmarks[vid] = {
                "stage1": s1_m,
                "greedy": s2_r.get("final_greedy", {}),
                "sampled": s2_r.get("final_sampled", {}),
            }

        samples_path = xsum_dir / "test_samples_500.json"
        if samples_path.exists():
            raw = json.loads(samples_path.read_text())
            for i, row in enumerate(raw[:24]):
                summ = row["summary"].strip()
                title = f"BBC Test #{i}: {summ[:68]}{'...' if len(summ) > 68 else ''}"
                self.presets.append({
                    "idx": i,
                    "id": row.get("id", str(i)),
                    "title": title,
                    "document": row["document"].strip(),
                    "summary": summ,
                })

        self.available = True

    def metadata(self) -> dict[str, Any]:
        return {
            "available": self.available,
            "device": self.device_name,
            "levels": list(XSUM_LEVELS) if _XSUM_DEPS_OK else [],
            "variants": getattr(self, "active_specs", XSUM_VARIANT_SPECS),
            "benchmarks": self.benchmarks,
            "presets": self.presets,
        }

    def _encode_article(self, article: str) -> tuple[torch.Tensor, int]:
        ids = self.tok.encode(article.strip(), add_special_tokens=False)[:XSUM_PREFIX_LEN]
        n_tok = len(ids)
        if n_tok < XSUM_PREFIX_LEN:
            ids = ids + [XSUM_PAD_ID] * (XSUM_PREFIX_LEN - n_tok)
        return torch.tensor([ids], dtype=torch.long), n_tok

    @torch.no_grad()
    def summarize(
        self,
        article: str,
        reference: str = "",
        temperature: float = 0.0,
        top_p: float = 0.9,
        seed: int = 42,
    ) -> dict[str, Any]:
        if not self.available:
            raise RuntimeError("XSum checkpoints are not loaded.")
        t0 = time.perf_counter()
        temperature = float(max(0.0, min(temperature, 1.5)))
        top_p = float(max(0.1, min(top_p, 1.0)))
        prefix_ids, n_doc_tokens = self._encode_article(article)

        variants_out = []
        with self._lock:
            for spec in self.active_specs:
                entry = self.variants[spec["id"]]
                stage_tensors = generate_summaries_batch(
                    entry["s2"],
                    entry["s1"],
                    self.gpt2,
                    prefix_ids,
                    self.device,
                    temperature=temperature,
                    top_p=top_p,
                    return_stages=True,
                    seed=int(seed),
                )
                stage_texts = [decode_summary_ids(self.tok, t[0]) for t in stage_tensors]
                final_text = stage_texts[-1]
                health = xsum_text_health([final_text])
                rouge = None
                if reference.strip():
                    sc = self.scorer.score(reference.strip(), final_text)
                    rouge = {
                        "rouge1": round(sc["rouge1"].fmeasure * 100.0, 2),
                        "rouge2": round(sc["rouge2"].fmeasure * 100.0, 2),
                        "rougeL": round(sc["rougeL"].fmeasure * 100.0, 2),
                    }
                variants_out.append({
                    "id": spec["id"],
                    "label": spec["label"],
                    "short": spec["short"],
                    "color": spec["color"],
                    "levels": list(XSUM_LEVELS),
                    "level_kinds": [
                        "omp-signed" if k == "omp" else "ema" for k in entry["level_kinds"]
                    ],
                    "stage_texts": stage_texts,
                    "summary": final_text,
                    "rouge": rouge,
                    "health": health,
                })

        return {
            "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 1),
            "device": self.device_name,
            "n_doc_tokens": n_doc_tokens,
            "temperature": temperature,
            "top_p": top_p,
            "seed": int(seed),
            "variants": variants_out,
        }


TS_LARGE_VARIANT_SPECS = [
    {
        "id": "baseline",
        "label": "Large TinyStories Baseline (12 EMA)",
        "short": "Baseline EMA",
        "color": "#38bdf8",
        "description": "16.0M S1 + 20.2M S2, 200k stories: 99.68% S1, 258.6 PPL @ T=1.0, 124.9 @ T=0.85",
    },
    {
        "id": "hybrid_signed",
        "label": "Large TinyStories Hybrid Signed (clean_ste=True)",
        "short": "Hybrid Signed (clean_ste)",
        "color": "#34d399",
        "description": "16.0M S1 + 20.2M S2, 8 EMA + 4 signed-OMP: 99.93% S1 (4.6x lower MSE), 343.0 PPL @ T=1.0",
    },
]


class LargeTSRuntime:
    """Thread-safe runtime for Large TinyStories (16M S1 + 20M S2, 200k stories)."""

    def __init__(self, ts_dir: Path):
        self.ts_dir = ts_dir
        self.available = False
        self.device_name = "cpu"
        self.variants: dict[str, dict[str, Any]] = {}
        self.benchmarks: dict[str, Any] = {}
        self._lock = threading.Lock()

        if not _TS_LARGE_DEPS_OK:
            return
        required = [
            ts_dir / "stage1_baseline.pt",
            ts_dir / "stage1_hybrid_signed.pt",
            ts_dir / "stage2_baseline.pt",
            ts_dir / "stage2_hybrid_signed.pt",
        ]
        if not all(p.exists() for p in required):
            return

        self.device = pick_ts_large_device()
        self.device_name = str(self.device)
        self.bpe_tok = load_ts_large_bpe()

        for spec in TS_LARGE_VARIANT_SPECS:
            vid = spec["id"]
            s1, _ = load_ts_large_s1(str(ts_dir / f"stage1_{vid}.pt"), self.device)
            s2_ckpt = torch.load(ts_dir / f"stage2_{vid}.pt", map_location="cpu", weights_only=False)
            gen = LargeTSNextConceptGenerator(
                vqvae_embed_dim=s2_ckpt["vqvae_embed_dim"],
                levels=s2_ckpt["levels"],
                level_kinds=s2_ckpt["level_kinds"],
                codebook_v=s2_ckpt["codebook_v"],
                n_embd=s2_ckpt["n_embd"],
                n_layer=s2_ckpt["n_layer"],
                n_head=s2_ckpt["n_head"],
                dropout=0.0,
            )
            gen.load_state_dict(s2_ckpt["state_dict"])
            gen.to(self.device).eval()
            for p in gen.parameters():
                p.requires_grad_(False)
            self.variants[vid] = {
                "spec": spec,
                "s1": s1,
                "s2": gen,
                "level_kinds": list(s2_ckpt["level_kinds"]),
            }

            s1_m_path = ts_dir / f"stage1_{vid}_metrics.json"
            s2_r_path = ts_dir / f"stage2_{vid}_results.json"
            s1_m = json.loads(s1_m_path.read_text())["final"] if s1_m_path.exists() else {}
            s2_r = json.loads(s2_r_path.read_text()) if s2_r_path.exists() else {}
            self.benchmarks[vid] = {
                "stage1": s1_m,
                "t1": s2_r.get("final_t1", {}),
                "nucleus": s2_r.get("final_nucleus", {}),
            }

        self.available = True

    def metadata(self) -> dict[str, Any]:
        return {
            "available": self.available,
            "device": self.device_name,
            "levels": list(TS_LARGE_LEVELS) if _TS_LARGE_DEPS_OK else [],
            "variants": TS_LARGE_VARIANT_SPECS,
            "benchmarks": self.benchmarks,
        }

    @torch.no_grad()
    def generate(self, seed: int = 42, temperature: float = 0.85, top_p: float = 0.9) -> dict[str, Any]:
        if not self.available:
            raise RuntimeError("Large TinyStories checkpoints are not loaded.")
        t0 = time.perf_counter()
        temperature = float(max(0.0, min(temperature, 1.5)))
        top_p = float(max(0.1, min(top_p, 1.0)))

        variants_out = []
        with self._lock:
            for spec in TS_LARGE_VARIANT_SPECS:
                entry = self.variants[spec["id"]]
                stages = generate_ts_large_batch(
                    entry["s2"],
                    entry["s1"],
                    batch_size=1,
                    device=self.device,
                    temperature=temperature,
                    top_p=top_p,
                    return_stages=True,
                    seed=int(seed),
                )
                stage_texts = [decode_ts_large_story(self.bpe_tok, st[0]) for st in stages]
                final_text = stage_texts[-1]
                health = ts_large_health([final_text], [stages[-1][0]])
                variants_out.append({
                    "id": spec["id"],
                    "label": spec["label"],
                    "short": spec["short"],
                    "color": spec["color"],
                    "levels": list(TS_LARGE_LEVELS),
                    "level_kinds": [
                        "omp-signed" if k == "omp" else "ema" for k in entry["level_kinds"]
                    ],
                    "stage_texts": stage_texts,
                    "text": final_text,
                    "health": health,
                })

        return {
            "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 1),
            "device": self.device_name,
            "seed": int(seed),
            "temperature": temperature,
            "top_p": top_p,
            "variants": variants_out,
        }


WMT14_DOMAIN_SPECS = [
    {
        "id": "baseline",
        "label": "WMT14 Baseline (EMA 0-11)",
        "short": "Baseline EMA",
        "kind": "rvq",
        "color": "#38bdf8",
        "stage1_ckpt": "phase1_train_baseline_wmt14_ckpt.pt",
        "stage2_ckpt": "phase2_train_baseline_gen_wmt14_ckpt.pt",
        "summary": "1-NN EMA across all 12 levels (S1: 59.2%, Flip@0.05: 2.2%, Gen. PPL: 4,951)",
    },
    {
        "id": "track_d0",
        "label": "WMT14 Pure abs() OMP (0-11)",
        "short": "Pure abs() OMP",
        "kind": "omp",
        "color": "#f87171",
        "stage1_ckpt": "phase1_train_track_b_s1_k12_wmt14_ckpt.pt",
        "stage2_ckpt": "phase2_train_track_d0_gen_wmt14_ckpt.pt",
        "summary": "All-OMP s=1 abs() (S1: 68.1%, Flip@0.05: 13.5%, Gen. PPL: 5.95 — severe collapse)",
    },
    {
        "id": "track_hybrid",
        "label": "WMT14 Hybrid abs() (EMA 0-7, OMP 8-11)",
        "short": "Hybrid abs()",
        "kind": "hybrid",
        "color": "#fbbf24",
        "stage1_ckpt": "phase1_train_track_hybrid_wmt14_ckpt.pt",
        "stage2_ckpt": "phase2_train_track_hybrid_gen_wmt14_ckpt.pt",
        "summary": "EMA 0-7 + abs() OMP 8-11 (S1: 69.5%, Flip@0.05: 6.5%, Gen. PPL: 7,758, no char-collapse)",
    },
    {
        "id": "track_hybrid_signed",
        "label": "WMT14 Hybrid Signed (EMA 0-7, signed OMP 8-11)",
        "short": "Hybrid Signed",
        "kind": "hybrid",
        "color": "#34d399",
        "stage1_ckpt": "phase1_train_track_hybrid_signed_wmt14_ckpt.pt",
        "stage2_ckpt": "phase2_train_track_hybrid_signed_gen_wmt14_ckpt.pt",
        "summary": "EMA 0-7 + signed OMP 8-11 (S1: 68.7%, Gen. PPL: 8,281, H=4.35, char-rep 5.7%)",
    },
]

# Verified WMT14 experiment benchmark table (RESULT2.md SS15, SS19, scratchpad logs)
WMT14_FULL_TABLE = [
    {
        "variant": "baseline_gen_wmt14 (EMA 0-11)",
        "s1_acc": "59.22%",
        "s2_acc": "83.46%",
        "rel_mse": "0.511",
        "flip": "2.24%",
        "gen_ppl": "4,951",
        "entropy": "4.077",
        "word_rep": "5.6%",
        "char_rep": "—",
        "note": "Healthy baseline",
        "group": "baseline",
    },
    {
        "variant": "track_d0_gen_wmt14 (Pure abs() OMP 0-11)",
        "s1_acc": "68.06%",
        "s2_acc": "76.84%",
        "rel_mse": "0.188",
        "flip": "13.50%",
        "gen_ppl": "5.95",
        "entropy": "1.003",
        "word_rep": "42.9%",
        "char_rep": "—",
        "note": "Severe collapse (6x flip rate)",
        "group": "collapse",
    },
    {
        "variant": "control_b0a_wmt14_gen (Signed all-OMP 0-11)",
        "s1_acc": "67.77%",
        "s2_acc": "78.36%",
        "rel_mse": "0.385",
        "flip": "—",
        "gen_ppl": "1,158",
        "entropy": "3.627",
        "word_rep": "4.0%",
        "char_rep": "27.5%",
        "note": "Punctuation collapse (SS15)",
        "group": "collapse",
    },
    {
        "variant": "track_hybrid_gen_wmt14 (EMA 0-7, abs OMP 8-11)",
        "s1_acc": "69.49%",
        "s2_acc": "77.07%",
        "rel_mse": "0.541",
        "flip": "6.47%",
        "gen_ppl": "7,758",
        "entropy": "4.198",
        "word_rep": "13.5%",
        "char_rep": "6.7%",
        "note": "Prevents char-collapse",
        "group": "hybrid",
    },
    {
        "variant": "track_hybrid_signed_gen_wmt14 (EMA 0-7, signed OMP 8-11)",
        "s1_acc": "68.69%",
        "s2_acc": "78.08%",
        "rel_mse": "0.544",
        "flip": "—",
        "gen_ppl": "8,281",
        "entropy": "4.346",
        "word_rep": "11.3%",
        "char_rep": "5.7%",
        "note": "No char-collapse; +6.7% vs abs()",
        "group": "warn",
    },
]


def _sentence_bleu4(reference: str, hypothesis: str) -> float:
    """Smoothed sentence-level BLEU-4 (0..100) using Chen & Cherry (+1) smoothing."""
    ref_toks = reference.strip().split()
    hyp_toks = hypothesis.strip().split()
    if not ref_toks or not hyp_toks:
        return 0.0
    bp = 1.0 if len(hyp_toks) >= len(ref_toks) else math.exp(1.0 - len(ref_toks) / len(hyp_toks))
    log_p = 0.0
    for n in range(1, 5):
        ref_ng = Counter(tuple(ref_toks[i : i + n]) for i in range(max(0, len(ref_toks) - n + 1)))
        hyp_ng = Counter(tuple(hyp_toks[i : i + n]) for i in range(max(0, len(hyp_toks) - n + 1)))
        total = sum(hyp_ng.values())
        matches = sum(min(c, ref_ng[g]) for g, c in hyp_ng.items())
        if n == 1:
            p = matches / total if total > 0 else 0.0
            if p == 0.0:
                return 0.0
        else:
            p = (matches + 1.0) / (total + 1.0)
        log_p += 0.25 * math.log(p)
    return round(bp * math.exp(log_p) * 100.0, 2)


class WMT14Runtime:
    """WMT14 Demo Runtime combining:
    1. Official 264M Pretrained NCM German->English Translator + live Tier-1 frozen-codebook OMP probe (lazy-loaded).
    2. 4 Native-Vocab WMT14 Domain-Transfer Models from RESULT2.md SS19 (Baseline EMA, Pure OMP, Hybrid abs, Hybrid Signed).
    """

    def __init__(self, ckpt_dir: Path, wmt14_art_dir: Path, wmt14_data_dir: Path):
        self.ckpt_dir = ckpt_dir
        self.art_dir = wmt14_art_dir
        self.data_dir = wmt14_data_dir
        self.domain_available = False
        self.official_available = False
        self.official_loaded = False
        self.official_device_name = "mps" if torch.backends.mps.is_available() else "cpu"
        self._official_lock = threading.Lock()
        self._official_codec = None
        self._official_model = None
        self._official_pre = None
        self._official_cfg = None
        self._official_omp_cache: dict[tuple[int, int], BatchedCholeskyOMP] = {}

        self.presets = self._load_presets()
        self.tier1_n300 = self._load_tier1_json()

        # Check official pretrained WMT14 checkpoints (lazy-loaded on first translate call)
        cfg_path = ROOT / "config" / "eval" / "wmt14.yaml"
        if (
            _WMT14_OFFICIAL_DEPS_OK
            and cfg_path.exists()
            and (wmt14_art_dir / "tokenizer.pt").exists()
            and (wmt14_art_dir / "generator.pt").exists()
        ):
            self.official_available = True

        # Load the 4 small WMT14 domain-transfer models on CPU (~0.25s total)
        self.pre_tok = None
        self.models: dict[str, dict[str, Any]] = {}
        self.active_domain_specs: list[dict[str, Any]] = []
        tok_cfg_path = wmt14_art_dir / "config.yaml"
        if tok_cfg_path.exists():
            try:
                cfg = OmegaConf.load(tok_cfg_path).tokenizer.pre_tokenizer
                cfg.vocab_file_path = str(wmt14_art_dir / cfg.vocab_file_path)
                cfg.merges_file_path = str(wmt14_art_dir / cfg.merges_file_path)
                self.pre_tok = BPETokenizer.from_config(cfg)
            except Exception:
                self.pre_tok = None

        if self.pre_tok is not None:
            for spec in WMT14_DOMAIN_SPECS:
                s1_path = ckpt_dir / spec["stage1_ckpt"]
                s2_path = ckpt_dir / spec["stage2_ckpt"]
                if not s1_path.exists() or not s2_path.exists():
                    continue
                ckpt = torch.load(s1_path, map_location="cpu", weights_only=False)
                s1 = VQVAE(
                    **ckpt["common"],
                    vqvae_vocab_size=ckpt["vqvae_vocab_size"],
                    vector_quantizer_config=OmegaConf.create(ckpt["vq_cfg"]),
                )
                missing, unexpected = s1.load_state_dict(ckpt["state_dict"], strict=False)
                bad = [k for k in missing + unexpected if not k.endswith("ema_usage")]
                if bad:
                    continue
                s1.eval()
                for p in s1.parameters():
                    p.requires_grad_(False)

                levels = list(s1.vq.levels)
                if spec["kind"] == "hybrid":
                    s2 = HybridGenerator(s1.embed_dim, levels, list(s1.vq.kinds), sparsity=1, V=CODEBOOK_V)
                else:
                    s2 = MinimalGenerator(s1.embed_dim, levels, is_idx=(spec["kind"] == "rvq"), sparsity=1, V=CODEBOOK_V)
                s2_state = torch.load(s2_path, map_location="cpu", weights_only=True)
                s2.load_state_dict(s2_state)
                s2.eval()
                for p in s2.parameters():
                    p.requires_grad_(False)

                self.models[spec["id"]] = {
                    "spec": spec,
                    "s1": s1,
                    "s2": s2,
                    "levels": levels,
                }
                self.active_domain_specs.append(spec)
            self.domain_available = len(self.active_domain_specs) > 0

    def _load_presets(self) -> list[dict[str, Any]]:
        presets: list[dict[str, Any]] = []
        src_path = self.data_dir / "sources.pickle"
        ref_path = self.data_dir / "reference_translations.pickle"
        if src_path.exists() and ref_path.exists():
            with open(src_path, "rb") as f:
                sources = pickle.load(f)
            with open(ref_path, "rb") as f:
                refs = pickle.load(f)
            cand_idxs = [
                1, 2, 5, 10, 15, 25, 42, 55, 70, 90, 110, 140,
                180, 220, 260, 310, 380, 450, 520, 640, 780, 920, 1100, 1400,
            ]
            for idx in cand_idxs:
                if idx < len(sources) and idx < len(refs):
                    de = str(sources[idx]).strip()
                    en = str(refs[idx]).strip()
                    presets.append({
                        "idx": idx,
                        "title": f"newstest2014 #{idx}: {en[:66]}{'...' if len(en) > 66 else ''}",
                        "german": de,
                        "english": en,
                    })
        if not presets:
            presets.append({
                "idx": 1,
                "title": "Sample WMT14 German->English",
                "german": "Das normalerweise eher langweilige Gebiet der Straßenplanung hat plötzlich eine intensive Debatte mit bunten Allianzen entfacht.",
                "english": "The usually dull arena of highway planning has suddenly spawned intense debate and colorful alliances.",
            })
        return presets

    def _load_tier1_json(self) -> list[dict[str, Any]]:
        p = self.ckpt_dir / "tier1_omp_probe_wmt14_n300_results.json"
        if not p.exists():
            return []
        try:
            raw = json.loads(p.read_text())
            out = []
            for row in raw:
                out.append({
                    "level_idx": int(row["level_idx"]),
                    "level_len": int(row["level_len"]),
                    "rel_mse_1nn": round(float(row["1nn"]["rel_mse"]), 4),
                    "rel_mse_s1": round(float(row["omp_s1"]["rel_mse"]), 4),
                    "rel_mse_s2": round(float(row["omp_s2"]["rel_mse"]), 4),
                    "rel_mse_s4": round(float(row["omp_s4"]["rel_mse"]), 4),
                    "util_1nn": round(float(row["1nn"]["utilization"]) * 100.0, 1),
                    "util_s4": round(float(row["omp_s4"]["utilization"]) * 100.0, 1),
                })
            return out
        except Exception:
            return []

    def _ensure_official_loaded(self) -> float:
        if self.official_loaded:
            return 0.0
        if not self.official_available:
            raise RuntimeError("Official pretrained WMT14 checkpoints are not available in artifacts/wmt14/.")
        t0 = time.perf_counter()
        cfg = OmegaConf.load(ROOT / "config" / "eval" / "wmt14.yaml")
        cfg.tokenizer.vqvae.checkpoint_path = str(self.art_dir / "tokenizer.pt")
        dev = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
        tok = VQVAETokenizer.from_config(cfg.tokenizer)
        codec = tok.vqvae.to(dev).eval()
        for p in codec.parameters():
            p.requires_grad_(False)
        model = NextConceptTransformer(vqvae_local=codec, config=cfg.model).to(dev).eval()
        ckpt = torch.load(self.art_dir / "generator.pt", map_location="cpu", weights_only=True)
        model.load_state_dict(ckpt["model"], strict=True)
        for p in model.parameters():
            p.requires_grad_(False)

        self._official_cfg = cfg
        self._official_codec = codec
        self._official_model = model
        self._official_pre = tok.pre_tokenizer
        self._official_device = dev
        self.official_device_name = str(dev)
        self.official_loaded = True
        return round((time.perf_counter() - t0) * 1000.0, 1)

    @torch.no_grad()
    def _run_tier1_omp_probe(self, english_text: str) -> dict[str, Any]:
        """Compare frozen 1-NN vs. frozen Cholesky-OMP (s=1,2,4) on the official 144M WMT14 VQ-VAE."""
        codec = self._official_codec
        vq = codec.vq
        pre = self._official_pre
        dev = self._official_device
        eos_id = pre.eos_token_id
        pad_id = pre.pad_token_id
        ctx_len = int(self._official_cfg.tokenizer.vqvae.context_length)
        levels = list(vq.levels)
        num_levels = len(levels)
        L = levels[-1]

        raw_ids = pre.encode(english_text.strip())[:ctx_len]
        real_len = len(raw_ids)
        if real_len == 0:
            return {"levels": [], "mean_rel_mse_1nn": 0.0, "mean_rel_mse_s4": 0.0, "mse_drop_pct": 0.0}
        padded = raw_ids + [pad_id] * (ctx_len - real_len)
        x_tok = torch.tensor([padded], dtype=torch.long, device=dev)
        z = codec.encode_z(x_tok).float()

        def _dec(ids_list: list[int]) -> str:
            return pre.decode([t for t in ids_list if t not in (eos_id, pad_id)], skip_special_tokens=True)

        # Pass 1: Standard 1-NN cascade + isolated per-level OMP probe (s=1,2,4) on identical frozen residuals
        z_rest = z.clone()
        z_hat_1nn = torch.zeros_like(z)
        z_rest_s4 = z.clone()
        z_hat_s4 = torch.zeros_like(z)
        per_level = []

        for i, level in enumerate(levels):
            flat_in = vq._down_for_quant(z_rest, i, level) if i != num_levels - 1 else z_rest
            cond = vq._align_cond(z_hat_1nn, i, level)
            flat_in_itad = vq._itad_forward(flat_in, cond, i)
            emb_w = vq.embeddings[i].weight.float()
            V_i, C = emb_w.shape
            u_flat = flat_in_itad.reshape(-1, C)
            u_norm_sq = (u_flat ** 2).mean().clamp(min=1e-12)

            # 1-NN on frozen codebook
            dists = vq._distances(u_flat, emb_w)
            idx_1nn = torch.argmin(dists, dim=1)
            q_1nn = emb_w[idx_1nn]
            rel_1nn = float(((u_flat - q_1nn) ** 2).mean() / u_norm_sq)

            # Frozen Cholesky-OMP at s=1, 2, 4 on the exact same frozen codebook (unit-normalized atoms)
            D_norm = F.normalize(emb_w, p=2, dim=-1)
            rel_omp = {}
            for s_val in (1, 2, 4):
                omp = self._official_omp_cache.get((i, s_val))
                if omp is None:
                    omp = BatchedCholeskyOMP(num_atoms=V_i, dim=C, sparsity=s_val, eps=1e-4, signed=False).to(dev)
                    omp.dictionary.data.copy_(D_norm)
                    omp.eval()
                    self._official_omp_cache[(i, s_val)] = omp
                u_hat_s, _, _ = omp(flat_in_itad)
                rel_omp[s_val] = float(((u_flat - u_hat_s.reshape(-1, C)) ** 2).mean() / u_norm_sq)

            # Advance 1-NN cascade
            q_blc = vq._itad_inverse(q_1nn.view(1, level, C), cond, i)
            quant_1nn = vq._up_to_full(q_blc, i, L) if i != num_levels - 1 else q_blc
            quant_1nn = vq._apply_quant_resi(quant_1nn, i)
            z_hat_1nn = z_hat_1nn + quant_1nn
            z_rest = z_rest - quant_1nn

            # Advance cascaded 4-sparse OMP reconstruction on the same frozen codebook
            flat_s4 = vq._down_for_quant(z_rest_s4, i, level) if i != num_levels - 1 else z_rest_s4
            cond_s4 = vq._align_cond(z_hat_s4, i, level)
            flat_s4_itad = vq._itad_forward(flat_s4, cond_s4, i)
            u_hat_s4_casc, _, _ = self._official_omp_cache[(i, 4)](flat_s4_itad)
            q_s4_blc = vq._itad_inverse(u_hat_s4_casc, cond_s4, i)
            quant_s4 = vq._up_to_full(q_s4_blc, i, L) if i != num_levels - 1 else q_s4_blc
            quant_s4 = vq._apply_quant_resi(quant_s4, i)
            z_hat_s4 = z_hat_s4 + quant_s4
            z_rest_s4 = z_rest_s4 - quant_s4

            pred_1nn_lvl = codec.decoder(z_hat_1nn).argmax(-1)[0, :real_len].tolist()
            pred_s4_lvl = codec.decoder(z_hat_s4).argmax(-1)[0, :real_len].tolist()
            acc_1nn_lvl = sum(a == b for a, b in zip(raw_ids, pred_1nn_lvl)) / max(real_len, 1)
            acc_s4_lvl = sum(a == b for a, b in zip(raw_ids, pred_s4_lvl)) / max(real_len, 1)

            per_level.append({
                "level_idx": i,
                "level_len": int(level),
                "rel_mse_1nn": round(rel_1nn, 4),
                "rel_mse_s1": round(rel_omp[1], 4),
                "rel_mse_s2": round(rel_omp[2], 4),
                "rel_mse_s4": round(rel_omp[4], 4),
                "drop_s4_pct": round((1.0 - rel_omp[4] / max(rel_1nn, 1e-8)) * 100.0, 1),
                "acc_1nn_pct": round(acc_1nn_lvl * 100.0, 1),
                "acc_s4_pct": round(acc_s4_lvl * 100.0, 1),
                "text_1nn": _dec(pred_1nn_lvl),
                "text_s4": _dec(pred_s4_lvl),
            })

        mean_1nn = sum(r["rel_mse_1nn"] for r in per_level) / len(per_level)
        mean_s4 = sum(r["rel_mse_s4"] for r in per_level) / len(per_level)
        return {
            "target_text": _dec(raw_ids),
            "n_tokens": real_len,
            "levels": per_level,
            "mean_rel_mse_1nn": round(mean_1nn, 4),
            "mean_rel_mse_s4": round(mean_s4, 4),
            "mse_drop_pct": round((1.0 - mean_s4 / max(mean_1nn, 1e-8)) * 100.0, 1),
            "acc_1nn_pct": per_level[-1]["acc_1nn_pct"],
            "acc_s4_pct": per_level[-1]["acc_s4_pct"],
            "text_1nn": per_level[-1]["text_1nn"],
            "text_s4": per_level[-1]["text_s4"],
        }

    @torch.inference_mode()
    def translate(
        self,
        german: str,
        reference: str = "",
        temperature: float = 1.0,
        top_k: int = 1,
        soft_decisions: bool = True,
        seed: int = 42,
        run_omp_probe: bool = True,
    ) -> dict[str, Any]:
        with self._official_lock:
            first_load_ms = self._ensure_official_loaded()
            t0 = time.perf_counter()
            pre = self._official_pre
            codec = self._official_codec
            model = self._official_model
            dev = self._official_device
            pad_id = pre.pad_token_id
            eos_id = pre.eos_token_id
            prefix_len = int(self._official_cfg.model.prefix_len)
            levels = [int(l) for l in codec.vq.levels]

            src_ids = pre.encode(german.strip())[:prefix_len]
            n_src_tokens = len(src_ids)
            padded = src_ids + [pad_id] * (prefix_len - n_src_tokens)
            prefix = torch.tensor([padded], dtype=torch.long, device=dev)

            torch.manual_seed(int(seed))
            temperature = float(max(0.05, min(temperature, 1.5)))
            top_k = int(max(1, min(top_k, 100)))
            _, latents = model.generate(
                None,
                prefix,
                temperature=temperature,
                top_k=top_k,
                top_p=0.0,
                cfg_scale=0.0,
                cfg_null_eos=eos_id,
                soft_decisions=bool(soft_decisions),
                soft_temperature=1.0,
                use_kv_cache=True,
                return_latent=True,
                return_trajectory=True,
            )

            level_texts: list[str] = []
            for lvl_i in range(len(levels)):
                out_ids = codec.decoder(latents[:, lvl_i]).argmax(-1)[0].tolist()
                if eos_id in out_ids:
                    out_ids = out_ids[: out_ids.index(eos_id)]
                txt = pre.decode([t for t in out_ids if t not in (eos_id, pad_id)], skip_special_tokens=True)
                level_texts.append(txt)

            final_text = level_texts[-1]
            bleu4 = _sentence_bleu4(reference, final_text) if reference.strip() else None
            translate_ms = round((time.perf_counter() - t0) * 1000.0, 1)

            probe = None
            if run_omp_probe:
                probe_target = reference.strip() or final_text
                probe = self._run_tier1_omp_probe(probe_target)

            return {
                "elapsed_ms": translate_ms,
                "first_load_ms": first_load_ms,
                "device": self.official_device_name,
                "n_src_tokens": n_src_tokens,
                "levels": levels,
                "level_texts": level_texts,
                "translation": final_text,
                "bleu4": bleu4,
                "soft_decisions": bool(soft_decisions),
                "temperature": temperature,
                "top_k": top_k,
                "omp_probe": probe,
            }

    # --- 4-Model WMT14 Native-Vocab Domain-Transfer Lab (RESULT2.md SS19) ---

    def _encode_domain_text(self, text: str) -> tuple[torch.Tensor, int]:
        raw_ids = self.pre_tok.encode(text)[:CONTEXT_LEN]
        real_len = len(raw_ids)
        padded = raw_ids + [self.pre_tok.pad_token_id] * (CONTEXT_LEN - real_len)
        return torch.tensor([padded], dtype=torch.long), real_len

    def _domain_pieces(self, ids: list[int]) -> list[str]:
        return [self.pre_tok.decode([t], skip_special_tokens=False) for t in ids]

    @torch.no_grad()
    def _encode_level_by_level(self, model_entry: dict[str, Any], z: torch.Tensor):
        s1 = model_entry["s1"]
        vq = s1.vq
        kind = model_entry["spec"]["kind"]
        levels = model_entry["levels"]
        L = levels[-1]
        num_levels = len(levels)

        z_rest = z.float().clone()
        z_hat = torch.zeros_like(z_rest)
        codes_per_level: list[list[int]] = []
        z_hats: list[torch.Tensor] = []
        z_rests: list[torch.Tensor] = []
        level_kinds: list[str] = []

        for i, level in enumerate(levels):
            z_rests.append(z_rest.clone())
            if kind == "rvq":
                flat_in = vq._down_for_quant(z_rest, i, level) if i != num_levels - 1 else z_rest
                cond = vq._align_cond(z_hat, i, level)
                flat_in = vq._itad_forward(flat_in, cond, i)
                emb_i = vq.embeddings[i]
                idx = torch.argmin(vq._distances(flat_in.reshape(-1, s1.embed_dim), emb_i.weight), dim=1).view(1, level)
                q_blc = vq._itad_inverse(emb_i(idx), cond, i)
                quantized = vq._up_to_full(q_blc, i, L) if i != num_levels - 1 else q_blc
                quantized = vq._apply_quant_resi(quantized, i)
                codes_per_level.append(idx[0].tolist())
                level_kinds.append("ema")
            elif kind == "omp":
                flat_in = vq._downsample(z_rest, level) if i != num_levels - 1 else z_rest
                u_hat, support, _ = vq.quantizers[i](flat_in)
                quantized = vq._upsample(u_hat, L) if i != num_levels - 1 else u_hat
                quantized = vq._apply_quant_resi(quantized, i)
                codes_per_level.append(support[0, :, 0].tolist())
                level_kinds.append("omp")
            else:
                flat_in = vq._downsample(z_rest, level) if i != num_levels - 1 else z_rest
                unit = vq.units[i]
                if vq.kinds[i] == "ema":
                    q_blc, idx = unit(flat_in, training=False)
                    codes_per_level.append(idx[0].tolist())
                    level_kinds.append("ema")
                else:
                    q_blc, support, _ = unit(flat_in)
                    codes_per_level.append(support[0, :, 0].tolist())
                    level_kinds.append("omp-signed" if unit.signed else "omp")
                quantized = vq._upsample(q_blc, L) if i != num_levels - 1 else q_blc
                quantized = vq._apply_quant_resi(quantized, i)

            z_hat = z_hat + quantized
            z_rest = z_rest - quantized
            z_hats.append(z_hat.clone())

        return codes_per_level, z_hats, z_rests, level_kinds

    @torch.no_grad()
    def domain_reconstruct(self, text: str) -> dict[str, Any]:
        if not self.domain_available:
            raise RuntimeError("WMT14 domain-transfer checkpoints are not loaded.")
        t0 = time.perf_counter()
        x_tok, real_len = self._encode_domain_text(text)
        target_ids = x_tok[0, :real_len].tolist()
        target_pieces = self._domain_pieces(target_ids)

        variants_out = []
        for spec in self.active_domain_specs:
            entry = self.models[spec["id"]]
            s1 = entry["s1"]
            z = s1.encode_z(x_tok)
            _, z_hats, _, level_kinds = self._encode_level_by_level(entry, z)

            z_norm_sq = (z ** 2).mean().item() + 1e-12
            trajectory = []
            for lvl_i, z_h in enumerate(z_hats):
                pred_ids = s1.decoder(z_h).argmax(-1)[0, :real_len].tolist()
                matches = [a == b for a, b in zip(target_ids, pred_ids)]
                acc = sum(matches) / max(real_len, 1)
                rel_mse = ((z - z_h) ** 2).mean().item() / z_norm_sq
                trajectory.append({
                    "level": lvl_i,
                    "size": entry["levels"][lvl_i],
                    "kind": level_kinds[lvl_i],
                    "acc": round(acc * 100.0, 1),
                    "rel_mse": round(rel_mse, 3),
                    "text": self.pre_tok.decode(pred_ids, skip_special_tokens=True),
                    "pieces": self._domain_pieces(pred_ids),
                    "matches": matches,
                })

            variants_out.append({
                "id": spec["id"],
                "label": spec["label"],
                "short": spec["short"],
                "color": spec["color"],
                "final_acc": trajectory[-1]["acc"],
                "final_rel_mse": trajectory[-1]["rel_mse"],
                "trajectory": trajectory,
            })

        return {
            "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 1),
            "n_tokens": real_len,
            "target_text": self.pre_tok.decode(target_ids, skip_special_tokens=True),
            "target_pieces": target_pieces,
            "variants": variants_out,
        }

    @torch.no_grad()
    def domain_perturb(self, text: str, eps: float, seed: int, mode: str) -> dict[str, Any]:
        if not self.domain_available:
            raise RuntimeError("WMT14 domain-transfer checkpoints are not loaded.")
        t0 = time.perf_counter()
        eps = float(max(0.0, min(eps, 0.5)))
        x_tok, real_len = self._encode_domain_text(text)
        target_ids = x_tok[0, :real_len].tolist()

        variants_out = []
        for spec in self.active_domain_specs:
            entry = self.models[spec["id"]]
            s1 = entry["s1"]
            vq = s1.vq
            kind = spec["kind"]
            levels = entry["levels"]
            z = s1.encode_z(x_tok)
            clean_codes, clean_zhats, clean_zrests, level_kinds = self._encode_level_by_level(entry, z)

            g = torch.Generator().manual_seed(int(seed))
            z_std = float(z.std().item())
            noise = torch.randn(z.shape, generator=g, dtype=z.dtype) * (eps * z_std)

            if mode == "cascaded":
                noisy_codes, noisy_zhats, _, _ = self._encode_level_by_level(entry, z + noise)
                final_noisy_zhat = noisy_zhats[-1]
            else:
                noisy_codes = []
                for i, level in enumerate(levels):
                    zr = clean_zrests[i]
                    n_i = torch.randn(zr.shape, generator=g, dtype=zr.dtype) * (eps * float(zr.std().item() + 1e-8))
                    zr_noisy = zr + n_i
                    if kind == "rvq":
                        flat_in = vq._down_for_quant(zr_noisy, i, level) if i != len(levels) - 1 else zr_noisy
                        cond = vq._align_cond(clean_zhats[i - 1] if i > 0 else torch.zeros_like(zr), i, level)
                        flat_in = vq._itad_forward(flat_in, cond, i)
                        idx = torch.argmin(
                            vq._distances(flat_in.reshape(-1, s1.embed_dim), vq.embeddings[i].weight), dim=1
                        ).view(1, level)
                        noisy_codes.append(idx[0].tolist())
                    elif kind == "omp":
                        flat_in = vq._downsample(zr_noisy, level) if i != len(levels) - 1 else zr_noisy
                        _, support, _ = vq.quantizers[i](flat_in)
                        noisy_codes.append(support[0, :, 0].tolist())
                    else:
                        flat_in = vq._downsample(zr_noisy, level) if i != len(levels) - 1 else zr_noisy
                        unit = vq.units[i]
                        if vq.kinds[i] == "ema":
                            _, idx = unit(flat_in, training=False)
                            noisy_codes.append(idx[0].tolist())
                        else:
                            _, support, _ = unit(flat_in)
                            noisy_codes.append(support[0, :, 0].tolist())
                _, casc_zhats, _, _ = self._encode_level_by_level(entry, z + noise)
                final_noisy_zhat = casc_zhats[-1]

            per_level_flips = []
            flip_rates = []
            for c_clean, c_noisy in zip(clean_codes, noisy_codes):
                flips = [1 if a != b else 0 for a, b in zip(c_clean, c_noisy)]
                per_level_flips.append(flips)
                flip_rates.append(round(sum(flips) / max(len(flips), 1) * 100.0, 1))

            clean_pred = s1.decoder(clean_zhats[-1]).argmax(-1)[0, :real_len].tolist()
            noisy_pred = s1.decoder(final_noisy_zhat).argmax(-1)[0, :real_len].tolist()
            clean_acc = sum(a == b for a, b in zip(target_ids, clean_pred)) / max(real_len, 1)
            noisy_acc = sum(a == b for a, b in zip(target_ids, noisy_pred)) / max(real_len, 1)

            variants_out.append({
                "id": spec["id"],
                "label": spec["label"],
                "short": spec["short"],
                "color": spec["color"],
                "levels": levels,
                "level_kinds": level_kinds,
                "mean_flip_pct": round(sum(flip_rates) / len(flip_rates), 1),
                "flip_rates": flip_rates,
                "flip_grid": per_level_flips,
                "clean_acc": round(clean_acc * 100.0, 1),
                "noisy_acc": round(noisy_acc * 100.0, 1),
                "noisy_text": self.pre_tok.decode(noisy_pred, skip_special_tokens=True),
            })

        return {
            "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 1),
            "eps": eps,
            "mode": mode,
            "variants": variants_out,
        }

    @torch.no_grad()
    def domain_generate(self, seed: int, temperature: float) -> dict[str, Any]:
        if not self.domain_available:
            raise RuntimeError("WMT14 domain-transfer checkpoints are not loaded.")
        t0 = time.perf_counter()
        temperature = float(max(0.0, min(temperature, 2.0)))

        variants_out = []
        for spec in self.active_domain_specs:
            entry = self.models[spec["id"]]
            s1 = entry["s1"]
            s2 = entry["s2"]
            vq = s1.vq
            kind = spec["kind"]
            levels = entry["levels"]
            L = levels[-1]

            gen_rng = torch.Generator().manual_seed(int(seed))
            prefix_id = torch.full((1, 1), self.pre_tok.pad_token_id, dtype=torch.long)
            prefix = s1.encoder.wte(prefix_id).detach()
            z_hat = torch.zeros(1, L, s1.embed_dim)
            x_so_far = s2.l0_query.clone()

            level_texts = []
            level_kinds = []
            for level_idx, level in enumerate(levels):
                h = s2.forward_partial(x_so_far, prefix)
                h_level = h[:, -level:, :]

                if kind == "rvq":
                    idx_level = _sample_from_logits(s2.heads[level_idx](h_level), temperature, gen_rng)
                    z_q_level = vq.embeddings[level_idx](idx_level)
                    cond = vq._align_cond(z_hat, level_idx, level)
                    z_q_level = vq._itad_inverse(z_q_level, cond, level_idx)
                    quantized = vq._up_to_full(z_q_level, level_idx, L) if level_idx != len(levels) - 1 else z_q_level
                    quantized = vq._apply_quant_resi(quantized, level_idx)
                    level_kinds.append("ema")
                elif kind == "omp":
                    D = F.normalize(vq.quantizers[level_idx].dictionary, p=2, dim=-1)
                    alpha_pred = s2.alpha_heads[level_idx](h_level)
                    support_logits = torch.stack(
                        [head(h_level) for head in s2.support_heads[level_idx]], dim=2
                    )
                    support_pred = _sample_from_logits(support_logits, temperature, gen_rng)
                    u_hat = (alpha_pred.unsqueeze(-1) * D[support_pred]).sum(dim=2)
                    quantized = vq._upsample(u_hat, L) if level_idx != len(levels) - 1 else u_hat
                    quantized = vq._apply_quant_resi(quantized, level_idx)
                    level_kinds.append("omp")
                else:
                    unit = vq.units[level_idx]
                    if vq.kinds[level_idx] == "ema":
                        idx_level = _sample_from_logits(s2.heads[level_idx](h_level), temperature, gen_rng)
                        z_q_level = unit.embedding(idx_level)
                        level_kinds.append("ema")
                    else:
                        D = F.normalize(unit.dictionary, p=2, dim=-1)
                        alpha_pred = s2.alpha_heads[level_idx](h_level)
                        support_logits = torch.stack(
                            [head(h_level) for head in s2.support_heads[level_idx]], dim=2
                        )
                        support_pred = _sample_from_logits(support_logits, temperature, gen_rng)
                        z_q_level = (alpha_pred.unsqueeze(-1) * D[support_pred]).sum(dim=2)
                        level_kinds.append("omp-signed" if unit.signed else "omp")
                    quantized = vq._upsample(z_q_level, L) if level_idx != len(levels) - 1 else z_q_level
                    quantized = vq._apply_quant_resi(quantized, level_idx)

                z_hat = z_hat + quantized
                if level_idx + 1 < len(levels):
                    nxt = F.interpolate(
                        z_hat.transpose(-1, -2), size=(levels[level_idx + 1],), mode="area"
                    ).transpose(-1, -2)
                    x_so_far = torch.cat([x_so_far, nxt], dim=1)

                tok_ids = s1.decoder(z_hat).argmax(-1)[0].tolist()
                level_texts.append(self.pre_tok.decode(tok_ids, skip_special_tokens=True))

            final_ids = s1.decoder(z_hat).argmax(-1)[0].tolist()
            final_text = level_texts[-1]
            variants_out.append({
                "id": spec["id"],
                "label": spec["label"],
                "short": spec["short"],
                "color": spec["color"],
                "levels": levels,
                "level_kinds": level_kinds,
                "level_texts": level_texts,
                "text": final_text,
                "metrics": _text_metrics(final_text, final_ids),
            })

        return {
            "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 1),
            "seed": int(seed),
            "temperature": temperature,
            "variants": variants_out,
        }

    def metadata(self) -> dict[str, Any]:
        return {
            "official_available": self.official_available,
            "official_loaded": self.official_loaded,
            "official_device": self.official_device_name,
            "domain_available": self.domain_available,
            "domain_variants": self.active_domain_specs,
            "presets": self.presets,
            "full_table": WMT14_FULL_TABLE,
            "tier1_n300": self.tier1_n300,
        }


HTML_PAGE = r"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width, initial-scale=1" />
<title>NCM Sparse Coding Playground — Baseline vs. Signed Hybrid OMP</title>
<style>
  :root {
    --bg: #0b1020;
    --panel: #131a2e;
    --panel-2: #19233d;
    --border: #263459;
    --text: #e6edf7;
    --muted: #8fa1c7;
    --accent: #34d399;
    --blue: #38bdf8;
    --amber: #fbbf24;
    --red: #f87171;
  }
  * { box-sizing: border-box; }
  body {
    margin: 0; font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Inter, Roboto, sans-serif;
    background: var(--bg); color: var(--text); line-height: 1.5;
  }
  header {
    padding: 20px 28px; border-bottom: 1px solid var(--border);
    background: linear-gradient(180deg, #111830 0%, #0b1020 100%);
    display: flex; flex-wrap: wrap; align-items: center; justify-content: space-between; gap: 16px;
  }
  header h1 { margin: 0; font-size: 20px; font-weight: 700; letter-spacing: -0.01em; }
  header p { margin: 4px 0 0; font-size: 13px; color: var(--muted); }
  .hero-pills { display: flex; gap: 10px; flex-wrap: wrap; }
  .pill {
    padding: 6px 12px; border-radius: 999px; font-size: 12px; font-weight: 600;
    border: 1px solid var(--border); background: var(--panel);
  }
  .pill.win { border-color: rgba(52, 211, 153, 0.5); color: var(--accent); background: rgba(52, 211, 153, 0.08); }
  .pill.warn { border-color: rgba(251, 191, 36, 0.5); color: var(--amber); background: rgba(251, 191, 36, 0.08); }
  nav {
    display: flex; gap: 6px; padding: 12px 28px; border-bottom: 1px solid var(--border);
    background: var(--panel); overflow-x: auto;
  }
  nav button {
    border: 1px solid transparent; background: transparent; color: var(--muted);
    padding: 8px 14px; border-radius: 8px; cursor: pointer; font-size: 13px; font-weight: 600;
    white-space: nowrap; transition: 0.15s ease;
  }
  nav button:hover { color: var(--text); background: var(--panel-2); }
  nav button.active {
    color: var(--text); background: var(--panel-2); border-color: var(--accent);
  }
  main { max-width: 1400px; margin: 0 auto; padding: 22px 28px 60px; }
  .tab { display: none; }
  .tab.active { display: block; }
  .controls {
    background: var(--panel); border: 1px solid var(--border); border-radius: 12px;
    padding: 16px; margin-bottom: 18px; display: flex; flex-direction: column; gap: 12px;
  }
  .row { display: flex; flex-wrap: wrap; gap: 12px; align-items: center; }
  textarea {
    width: 100%; min-height: 78px; background: #0c1224; color: var(--text);
    border: 1px solid var(--border); border-radius: 8px; padding: 10px 12px;
    font-family: ui-monospace, SFMono-Regular, Menlo, monospace; font-size: 13px; resize: vertical;
  }
  select, input[type="number"] {
    background: #0c1224; color: var(--text); border: 1px solid var(--border);
    border-radius: 8px; padding: 7px 10px; font-size: 13px;
  }
  input[type="range"] { accent-color: var(--accent); cursor: pointer; }
  .btn {
    background: var(--accent); color: #052216; border: none; border-radius: 8px;
    padding: 8px 16px; font-size: 13px; font-weight: 700; cursor: pointer;
  }
  .btn:hover { filter: brightness(1.08); }
  .btn.secondary { background: var(--panel-2); color: var(--text); border: 1px solid var(--border); }
  .grid-2 { display: grid; grid-template-columns: repeat(auto-fit, minmax(460px, 1fr)); gap: 16px; }
  .card {
    background: var(--panel); border: 1px solid var(--border); border-radius: 12px;
    padding: 16px; display: flex; flex-direction: column; gap: 10px;
  }
  .card.featured { border-color: rgba(52, 211, 153, 0.6); box-shadow: 0 0 0 1px rgba(52, 211, 153, 0.18); }
  .card-head { display: flex; justify-content: space-between; align-items: baseline; gap: 8px; flex-wrap: wrap; }
  .card-title { font-weight: 700; font-size: 14px; display: flex; align-items: center; gap: 8px; }
  .dot { width: 10px; height: 10px; border-radius: 50%; display: inline-block; }
  .metrics { display: flex; gap: 10px; flex-wrap: wrap; font-size: 12px; color: var(--muted); }
  .metric-val { color: var(--text); font-weight: 700; font-family: ui-monospace, Menlo, monospace; }
  .badge {
    font-size: 11px; font-weight: 700; padding: 2px 8px; border-radius: 999px;
    text-transform: uppercase; letter-spacing: 0.03em;
  }
  .badge.healthy { background: rgba(52, 211, 153, 0.15); color: var(--accent); }
  .badge.collapse { background: rgba(248, 113, 113, 0.18); color: var(--red); }
  .badge.ema { background: rgba(56, 189, 248, 0.16); color: var(--blue); }
  .badge.omp { background: rgba(248, 113, 113, 0.16); color: var(--red); }
  .badge.omp-signed { background: rgba(52, 211, 153, 0.18); color: var(--accent); }
  .text-box {
    background: #0c1224; border: 1px solid var(--border); border-radius: 8px;
    padding: 12px; font-family: ui-monospace, SFMono-Regular, Menlo, monospace;
    font-size: 13px; line-height: 1.65; white-space: pre-wrap; word-break: break-word;
    min-height: 92px;
  }
  .tok-ok { color: #dbeafe; }
  .tok-err {
    background: rgba(248, 113, 113, 0.28); color: #fecaca;
    border-bottom: 2px solid var(--red); border-radius: 3px; padding: 0 1px;
  }
  .heatmap { display: flex; flex-direction: column; gap: 3px; background: #0c1224; padding: 10px; border-radius: 8px; border: 1px solid var(--border); }
  .hm-row { display: flex; align-items: center; gap: 8px; font-size: 11px; font-family: ui-monospace, Menlo, monospace; }
  .hm-lbl { width: 92px; color: var(--muted); flex-shrink: 0; }
  .hm-cells { flex: 1; display: flex; height: 11px; gap: 1px; }
  .hm-cell { flex: 1; border-radius: 1px; background: #1e293b; }
  .hm-cell.flip { background: #f87171; }
  .hm-pct { width: 44px; text-align: right; color: var(--text); flex-shrink: 0; }
  .status-line { font-size: 12px; color: var(--muted); }
  .chart-wrap { background: #0c1224; border: 1px solid var(--border); border-radius: 10px; padding: 12px; overflow-x: auto; }
  svg text { font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif; }
  table { width: 100%; border-collapse: collapse; font-size: 12.5px; }
  th, td { padding: 8px 10px; border-bottom: 1px solid var(--border); text-align: right; }
  th:first-child, td:first-child { text-align: left; }
  th { color: var(--muted); font-weight: 600; }
  tr.highlight-row { background: rgba(52, 211, 153, 0.08); }
</style>
</head>
<body>
<header>
  <div>
    <h1>NCM Sparse Coding Playground</h1>
    <p>Live side-by-side comparison of Baseline (EMA) vs. Pure abs() OMP vs. Hybrid abs() vs. <strong>Hybrid Signed (Ours)</strong></p>
  </div>
  <div class="hero-pills">
    <span class="pill win">TinyStories Toy (3-seed &sect;20): Hybrid Signed 1,132.9 vs EMA 1,135.3</span>
    <span class="pill warn">WMT14 Uncond (&sect;19): 8,281 vs EMA 4,951</span>
    <span class="pill win">Large XSum BBC: Hybrid Signed v4 93.1% S1 &middot; 14.2 R1 &middot; 9.7% rep vs EMA 90.9% &middot; 13.7 &middot; 20.6%</span>
    <span class="pill">Large TinyStories (36M): Hybrid 99.93% S1 / 343 PPL vs EMA 99.68% S1 / 259 PPL</span>
  </div>
</header>

<nav>
  <button class="active" data-tab="reconstruct">1. Reconstruction &amp; Hierarchy Slider</button>
  <button data-tab="perturb">2. Perturbation &amp; Flip-Rate Lab</button>
  <button data-tab="generate">3. Free-Running Generation</button>
  <button data-tab="results">4. Full Study Results (&sect;1&ndash;&sect;20)</button>
  <button data-tab="xsum">5. Large XSum News Summarizer (BBC)</button>
  <button data-tab="tslarge">6. Large TinyStories Scale Check (36M)</button>
  <button data-tab="wmt14">7. WMT14 Translation &amp; Domain Lab</button>
</nav>

<main>
  <!-- TAB 1 -->
  <section id="tab-reconstruct" class="tab active">
    <div class="controls">
      <div class="row">
        <label style="font-size:13px;color:var(--muted)">Preset text:</label>
        <select id="rec-preset"></select>
        <button class="btn" id="rec-run">Encode &amp; Reconstruct</button>
        <span class="status-line" id="rec-status"></span>
      </div>
      <textarea id="rec-text"></textarea>
      <div class="row">
        <label style="font-size:13px;font-weight:600">Hierarchy Level: <span id="rec-lvl-label" style="color:var(--accent)">11 (size 128 — Full)</span></label>
        <input type="range" id="rec-slider" min="0" max="11" value="11" style="flex:1;min-width:220px" />
        <button class="btn secondary" id="rec-play">&#9654; Animate L0 &rarr; L11</button>
      </div>
    </div>
    <div id="rec-grid" class="grid-2"></div>
  </section>

  <!-- TAB 2 -->
  <section id="tab-perturb" class="tab">
    <div class="controls">
      <div class="row">
        <label style="font-size:13px;color:var(--muted)">Preset:</label>
        <select id="pert-preset"></select>
        <label style="font-size:13px">Noise &epsilon;: <strong id="pert-eps-lbl" style="color:var(--accent)">0.05</strong> &times; std(z)</label>
        <input type="range" id="pert-eps" min="0" max="0.25" step="0.01" value="0.05" style="width:180px" />
        <label style="font-size:13px">Mode:</label>
        <select id="pert-mode">
          <option value="cascaded">Cascaded (perturb z once)</option>
          <option value="isolated">Isolated per-level (no cascade)</option>
        </select>
        <label style="font-size:13px">Seed:</label>
        <input type="number" id="pert-seed" value="0" min="0" max="9999" style="width:74px" />
        <button class="btn" id="pert-run">Measure Flips</button>
        <span class="status-line" id="pert-status"></span>
      </div>
      <textarea id="pert-text"></textarea>
    </div>
    <div id="pert-grid" class="grid-2"></div>
  </section>

  <!-- TAB 3 -->
  <section id="tab-generate" class="tab">
    <div class="controls">
      <div class="row">
        <label style="font-size:13px">Seed:</label>
        <input type="number" id="gen-seed" value="42" min="0" max="99999" style="width:88px" />
        <label style="font-size:13px">Temperature: <strong id="gen-temp-lbl" style="color:var(--accent)">1.00</strong></label>
        <input type="range" id="gen-temp" min="0.5" max="1.4" step="0.05" value="1.0" style="width:160px" />
        <button class="btn" id="gen-run">Generate Side-by-Side</button>
        <button class="btn secondary" id="gen-random">Random Seed</button>
        <span class="status-line" id="gen-status"></span>
      </div>
      <div class="row">
        <label style="font-size:13px;font-weight:600">Inspect Generation Level: <span id="gen-lvl-label" style="color:var(--accent)">11 (size 128 — Final)</span></label>
        <input type="range" id="gen-slider" min="0" max="11" value="11" style="flex:1;min-width:220px" />
      </div>
    </div>
    <div id="gen-grid" class="grid-2"></div>
  </section>

  <!-- TAB 4 -->
  <section id="tab-results" class="tab">
    <div class="grid-2" style="margin-bottom:18px">
      <div class="card">
        <div class="card-head">
          <div class="card-title">Pareto Frontier: Stage 1 Accuracy vs. Free-Running Gen. PPL</div>
          <span class="status-line">Lower PPL + Higher Acc = Better</span>
        </div>
        <div class="chart-wrap" id="chart-pareto"></div>
      </div>
      <div class="card">
        <div class="card-head">
          <div class="card-title">Collapse Detector: Unigram Entropy H vs. Word-Repeat %</div>
          <span class="status-line">Shaded = Fake-win repetition collapse zone</span>
        </div>
        <div class="chart-wrap" id="chart-collapse"></div>
      </div>
    </div>
    <div class="card" style="margin-bottom:18px">
      <div class="card-head">
        <div class="card-title">Per-Level Flip-Rate @ &epsilon;=0.05 (500 Held-Out TinyStories &middot; &sect;18.1)</div>
        <span class="status-line">L7&rarr;L8 cliff persists (~3.0&times; vs ~3.1&times;), while signed OMP lowers flip-rate 3.7&ndash;18.3% within L8&ndash;L11</span>
      </div>
      <div class="chart-wrap" id="chart-flips"></div>
    </div>
    <div class="grid-2" style="margin-bottom:18px">
      <div class="card featured">
        <div class="card-head">
          <div class="card-title">3-Seed TinyStories Replication (&sect;20): Confirmed Parity, Not Seed Luck</div>
          <span class="badge healthy">1,132.9 &plusmn; 9.5 vs 1,135.3 &plusmn; 19.7</span>
        </div>
        <div class="status-line">Full pipeline across seeds 0, 1, 2: sign of per-seed diff flips (+0.4%, &minus;2.0%, +1.1%); Hybrid Signed keeps +5.4pp S1 acc &amp; lower word-repeat every seed.</div>
        <div style="overflow-x:auto"><table id="seed-rep-table"></table></div>
      </div>
      <div class="card">
        <div class="card-head">
          <div class="card-title">Domain Generalization Caveat (&sect;19): Unconditional WMT14 (3,003 docs)</div>
          <span class="badge collapse">No transfer on WMT14</span>
        </div>
        <div class="status-line">Retrained identically on WMT14, signed hybrid moves +6.7% <em>away</em> from EMA (8,281 vs 7,758 vs 4,951), though EMA L0&ndash;L7 prevents &sect;15 char-repeat collapse (0.057 &lt; 0.15). Compare against Large Conditional XSum in Tab 5.</div>
        <div style="overflow-x:auto"><table id="wmt14-table"></table></div>
      </div>
    </div>
    <div class="card">
      <div class="card-head"><div class="card-title">Summary Table (RESULT2.md &sect;1&ndash;&sect;18 Seed-0 TinyStories Benchmarks)</div></div>
      <div style="overflow-x:auto"><table id="results-table"></table></div>
    </div>
  </section>

  <!-- TAB 5: LARGE XSUM NEWS SUMMARIZER -->
  <section id="tab-xsum" class="tab">
    <div class="controls">
      <div class="row">
        <label style="font-size:13px;color:var(--muted)">Held-out BBC Article:</label>
        <select id="xsum-preset" style="max-width:540px"></select>
        <label style="font-size:13px">Temp: <strong id="xsum-temp-lbl" style="color:var(--accent)">0.00</strong></label>
        <input type="range" id="xsum-temp" min="0.0" max="1.0" step="0.05" value="0.0" style="width:130px" />
        <label style="font-size:13px">Seed:</label>
        <input type="number" id="xsum-seed" value="42" min="0" max="99999" style="width:76px" />
        <button class="btn" id="xsum-run">Summarize Side-by-Side</button>
        <span class="status-line" id="xsum-status"></span>
      </div>
      <div class="grid-2">
        <div>
          <label style="font-size:12px;color:var(--muted);display:block;margin-bottom:4px">BBC News Article (first 256 BPE tokens fed to frozen GPT-2 prefix encoder)</label>
          <textarea id="xsum-article" style="min-height:130px"></textarea>
        </div>
        <div>
          <label style="font-size:12px;color:var(--muted);display:block;margin-bottom:4px">Gold BBC Reference Summary (optional — used for live ROUGE-1/2/L)</label>
          <textarea id="xsum-ref" style="min-height:130px"></textarea>
        </div>
      </div>
      <div class="row">
        <label style="font-size:13px;font-weight:600">Coarse-to-Fine Crystallization: <span id="xsum-lvl-label" style="color:var(--accent)">L8 (size 48 — Final)</span></label>
        <input type="range" id="xsum-slider" min="0" max="8" value="8" style="flex:1;min-width:220px" />
        <button class="btn secondary" id="xsum-play">&#9654; Animate L0 (4) &rarr; L8 (48)</button>
      </div>
    </div>
    <div id="xsum-grid" class="grid-2" style="margin-bottom:18px"></div>
    <div class="card">
      <div class="card-head">
        <div class="card-title">Large XSum Held-Out Benchmark (204k train &middot; 256 test BBC articles &middot; 50,304 GPT-2 BPE vocab)</div>
        <span class="status-line">33.8M Stage 1 VQ-VAE (5k steps) + 18.1M Stage 2 Next-Concept Generator (3k steps) + frozen GPT-2 124M</span>
      </div>
      <div style="overflow-x:auto"><table id="xsum-bench-table"></table></div>
    </div>
  </section>

  <!-- TAB 6: LARGE TINYSTORIES SCALE CHECK -->
  <section id="tab-tslarge" class="tab">
    <div class="controls">
      <div class="row">
        <label style="font-size:13px">Seed:</label>
        <input type="number" id="tsl-seed" value="42" min="0" max="99999" style="width:82px" />
        <label style="font-size:13px">Temp: <strong id="tsl-temp-lbl" style="color:var(--accent)">0.85</strong></label>
        <input type="range" id="tsl-temp" min="0.50" max="1.20" step="0.05" value="0.85" style="width:140px" />
        <label style="font-size:13px">Top-p: <strong id="tsl-topp-lbl" style="color:var(--accent)">0.90</strong></label>
        <input type="range" id="tsl-topp" min="0.50" max="1.00" step="0.05" value="0.90" style="width:120px" />
        <button class="btn" id="tsl-run">Generate Side-by-Side</button>
        <button class="btn secondary" id="tsl-random">Random Seed</button>
        <span class="status-line" id="tsl-status"></span>
      </div>
      <div class="row">
        <label style="font-size:13px;font-weight:600">Coarse-to-Fine Crystallization: <span id="tsl-lvl-label" style="color:var(--accent)">L11 (size 128 — Final)</span></label>
        <input type="range" id="tsl-slider" min="0" max="11" value="11" style="flex:1;min-width:220px" />
        <button class="btn secondary" id="tsl-play">&#9654; Animate L0 (1) &rarr; L11 (128)</button>
      </div>
    </div>
    <div id="tsl-grid" class="grid-2" style="margin-bottom:18px"></div>
    <div class="card">
      <div class="card-head">
        <div class="card-title">Scale Check: Toy TinyStories (1.5M, 2k docs) vs. Large TinyStories (36M, 200k docs, N=256 eval)</div>
        <span class="status-line">16.0M Stage 1 VQ-VAE (5k steps) + 20.2M Stage 2 Generator (4k steps) &middot; Directly tests PAPER.md Future Work #3</span>
      </div>
      <div style="overflow-x:auto"><table id="tsl-bench-table"></table></div>
    </div>
  </section>

  <!-- TAB 7: WMT14 TRANSLATION & DOMAIN-TRANSFER LAB -->
  <section id="tab-wmt14" class="tab">
    <div class="controls">
      <div class="row" style="justify-content:space-between">
        <div>
          <strong style="font-size:15px">Part A &mdash; Official 264M Pretrained NCM German &rarr; English Translator + Live Tier-1 Frozen-Codebook OMP Probe</strong>
          <div class="status-line">144M VQ-VAE (Qwen3 BPE, 11 levels, V=4096) + 120M Next-Concept Transformer &middot; Lazy-loads in ~3s on first click, then ~150ms/sentence</div>
        </div>
        <span class="badge ema" id="wmt-off-badge">Ready (lazy load)</span>
      </div>
      <div class="row">
        <label style="font-size:13px;color:var(--muted)">WMT14 newstest2014:</label>
        <select id="wmt-preset" style="max-width:500px"></select>
        <label style="font-size:13px">Top-k:</label>
        <select id="wmt-topk" style="width:92px">
          <option value="1" selected>1 (greedy)</option>
          <option value="5">5</option>
          <option value="20">20</option>
        </select>
        <label style="font-size:13px">Temp: <strong id="wmt-temp-lbl" style="color:var(--accent)">1.00</strong></label>
        <input type="range" id="wmt-temp" min="0.20" max="1.20" step="0.05" value="1.00" style="width:110px" />
        <label style="font-size:13px;display:flex;align-items:center;gap:4px">
          <input type="checkbox" id="wmt-soft" checked /> Soft decisions
        </label>
        <label style="font-size:13px">Seed:</label>
        <input type="number" id="wmt-seed" value="42" min="0" max="99999" style="width:72px" />
        <button class="btn" id="wmt-translate-btn">Translate &amp; Probe OMP</button>
        <span class="status-line" id="wmt-translate-status"></span>
      </div>
      <div class="grid-2">
        <div>
          <label style="font-size:12px;color:var(--muted);display:block;margin-bottom:4px">German Source Input (editable &mdash; type any German sentence)</label>
          <textarea id="wmt-german" style="min-height:84px"></textarea>
        </div>
        <div>
          <label style="font-size:12px;color:var(--muted);display:block;margin-bottom:4px">Gold English Reference (optional &mdash; used for live BLEU-4 &amp; Tier-1 OMP probe)</label>
          <textarea id="wmt-ref" style="min-height:84px"></textarea>
        </div>
      </div>
      <div class="row">
        <label style="font-size:13px;font-weight:600">Translation Crystallization: <span id="wmt-tr-lvl-label" style="color:var(--accent)">L10 (size 64 — Final)</span></label>
        <input type="range" id="wmt-tr-slider" min="0" max="10" value="10" style="flex:1;min-width:220px" />
        <button class="btn secondary" id="wmt-tr-play">&#9654; Animate L0 (1) &rarr; L10 (64)</button>
      </div>
    </div>
    <div id="wmt-translate-grid" class="grid-2" style="margin-bottom:22px"></div>

    <div class="controls">
      <div class="row" style="justify-content:space-between">
        <div>
          <strong style="font-size:15px">Part B &mdash; WMT14 Native-Vocab Domain-Transfer Lab (RESULT2.md &sect;19, 4 Trained Models)</strong>
          <div class="status-line">Baseline EMA vs. Pure abs() OMP (collapse) vs. Hybrid abs() vs. Hybrid Signed &middot; 8,192 WMT14 BPE vocab on CPU</div>
        </div>
        <div class="row" style="gap:6px">
          <button class="btn" id="wmt-mode-rec">A. Reconstruct</button>
          <button class="btn secondary" id="wmt-mode-pert">B. Flip-Rate (6&times; Gap)</button>
          <button class="btn secondary" id="wmt-mode-gen">C. Free-Running Gen</button>
        </div>
      </div>

      <!-- Sub-panel A: Domain Reconstruction -->
      <div id="wmt-sub-rec">
        <div class="row" style="margin-bottom:10px">
          <label style="font-size:13px;font-weight:600">Hierarchy Level: <span id="wmt-rec-lvl-label" style="color:var(--accent)">11 (size 128 — Full)</span></label>
          <input type="range" id="wmt-rec-slider" min="0" max="11" value="11" style="flex:1;min-width:220px" />
          <button class="btn" id="wmt-rec-run">Encode &amp; Reconstruct English</button>
          <span class="status-line" id="wmt-rec-status"></span>
        </div>
        <textarea id="wmt-domain-text" style="min-height:66px"></textarea>
      </div>

      <!-- Sub-panel B: Domain Perturbation -->
      <div id="wmt-sub-pert" style="display:none">
        <div class="row" style="margin-bottom:10px">
          <label style="font-size:13px">Noise &epsilon;: <strong id="wmt-pert-eps-lbl" style="color:var(--accent)">0.05</strong> &times; std(z)</label>
          <input type="range" id="wmt-pert-eps" min="0" max="0.25" step="0.01" value="0.05" style="width:170px" />
          <label style="font-size:13px">Mode:</label>
          <select id="wmt-pert-mode">
            <option value="cascaded">Cascaded (perturb z once)</option>
            <option value="isolated">Isolated per-level</option>
          </select>
          <label style="font-size:13px">Seed:</label>
          <input type="number" id="wmt-pert-seed" value="0" min="0" max="9999" style="width:72px" />
          <button class="btn" id="wmt-pert-run">Measure WMT14 Flips</button>
          <span class="status-line" id="wmt-pert-status"></span>
        </div>
      </div>

      <!-- Sub-panel C: Domain Generation -->
      <div id="wmt-sub-gen" style="display:none">
        <div class="row" style="margin-bottom:10px">
          <label style="font-size:13px">Seed:</label>
          <input type="number" id="wmt-gen-seed" value="42" min="0" max="99999" style="width:82px" />
          <label style="font-size:13px">Temperature: <strong id="wmt-gen-temp-lbl" style="color:var(--accent)">1.00</strong></label>
          <input type="range" id="wmt-gen-temp" min="0.5" max="1.4" step="0.05" value="1.0" style="width:140px" />
          <button class="btn" id="wmt-gen-run">Generate Side-by-Side</button>
          <button class="btn secondary" id="wmt-gen-random">Random Seed</button>
          <span class="status-line" id="wmt-gen-status"></span>
        </div>
        <div class="row">
          <label style="font-size:13px;font-weight:600">Level: <span id="wmt-gen-lvl-label" style="color:var(--accent)">11 (size 128 — Final)</span></label>
          <input type="range" id="wmt-gen-slider" min="0" max="11" value="11" style="flex:1;min-width:220px" />
        </div>
      </div>
    </div>

    <div id="wmt-domain-grid" class="grid-2" style="margin-bottom:22px"></div>

    <div class="grid-2">
      <div class="card">
        <div class="card-head">
          <div class="card-title">WMT14 Domain-Transfer Benchmarks (RESULT2.md &sect;15 &amp; &sect;19)</div>
          <span class="status-line">3,003 real WMT14 docs &middot; 8,192 BPE vocab &middot; GPT-2 124M ref</span>
        </div>
        <div style="overflow-x:auto"><table id="wmt-bench-table"></table></div>
      </div>
      <div class="card">
        <div class="card-head">
          <div class="card-title">Tier-1 Frozen-Codebook OMP Probe (Official 144M WMT14, N=300)</div>
          <span class="status-line">Zero retraining &middot; V=4096, d=384 &middot; ~40% lower MSE at s=4</span>
        </div>
        <div style="overflow-x:auto"><table id="wmt-tier1-table"></table></div>
      </div>
    </div>
  </section>
</main>

<script>
let META = null;
let XSUM_META = null;
let TSL_META = null;
let WMT_META = null;
let lastRec = null;
let lastGen = null;
let lastXsum = null;
let lastTsl = null;
let lastWmtTr = null;
let lastWmtRec = null;
let lastWmtPert = null;
let lastWmtGen = null;
let wmtDomainMode = "rec";
let wmtTrTriggered = false;
let animTimer = null;
let xsumAnimTimer = null;
let tslAnimTimer = null;
let wmtTrAnimTimer = null;

function esc(s) {
  return String(s).replace(/&/g, "&amp;").replace(/</g, "&lt;").replace(/>/g, "&gt;").replace(/"/g, "&quot;");
}

document.querySelectorAll("nav button").forEach(btn => {
  btn.addEventListener("click", () => {
    document.querySelectorAll("nav button").forEach(b => b.classList.remove("active"));
    document.querySelectorAll(".tab").forEach(t => t.classList.remove("active"));
    btn.classList.add("active");
    document.getElementById("tab-" + btn.dataset.tab).classList.add("active");
    if (btn.dataset.tab === "wmt14" && WMT_META && WMT_META.official_available && !wmtTrTriggered) {
      wmtTrTriggered = true;
      runWmt14Translate();
    }
  });
});

async function api(path, body = null) {
  const opts = body ? { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(body) } : {};
  const res = await fetch(path, opts);
  if (!res.ok) throw new Error(await res.text());
  return res.json();
}

function renderRecLevel(lvl) {
  if (!lastRec) return;
  const sizes = [1, 8, 16, 24, 32, 40, 52, 64, 76, 92, 108, 128];
  document.getElementById("rec-lvl-label").textContent = `${lvl} (size ${sizes[lvl]}${lvl === 11 ? " — Full" : ""})`;
  const grid = document.getElementById("rec-grid");
  grid.innerHTML = lastRec.variants.map(v => {
    const step = v.trajectory[lvl];
    const featured = v.id === "track_hybrid_signed" ? " featured" : "";
    const diffHtml = step.pieces.map((p, idx) => {
      const ok = step.matches[idx];
      const tgt = lastRec.target_pieces[idx] || "";
      return ok
        ? `<span class="tok-ok">${esc(p)}</span>`
        : `<span class="tok-err" title="Expected: ${esc(tgt)}">${esc(p)}</span>`;
    }).join("");
    return `
      <div class="card${featured}">
        <div class="card-head">
          <div class="card-title"><span class="dot" style="background:${v.color}"></span>${esc(v.label)}</div>
          <span class="badge ${step.kind}">${step.kind}</span>
        </div>
        <div class="metrics">
          <span>Level ${lvl} Acc: <span class="metric-val">${step.acc.toFixed(1)}%</span></span>
          <span>Rel-MSE: <span class="metric-val">${step.rel_mse.toFixed(4)}</span></span>
          <span>Final L11 Acc: <span class="metric-val">${v.final_acc.toFixed(1)}%</span></span>
        </div>
        <div class="text-box">${diffHtml}</div>
      </div>
    `;
  }).join("");
}

async function runReconstruct() {
  const text = document.getElementById("rec-text").value;
  document.getElementById("rec-status").textContent = "Running all 4 Stage 1 models...";
  lastRec = await api("/api/reconstruct", { text });
  document.getElementById("rec-status").textContent = `${lastRec.n_tokens} tokens decoded in ${lastRec.elapsed_ms} ms`;
  renderRecLevel(Number(document.getElementById("rec-slider").value));
}

async function runPerturb() {
  const text = document.getElementById("pert-text").value;
  const eps = Number(document.getElementById("pert-eps").value);
  const mode = document.getElementById("pert-mode").value;
  const seed = Number(document.getElementById("pert-seed").value);
  document.getElementById("pert-status").textContent = "Measuring flips...";
  const data = await api("/api/perturb", { text, eps, seed, mode });
  document.getElementById("pert-status").textContent = `Done in ${data.elapsed_ms} ms (${data.mode}, eps=${data.eps})`;

  const grid = document.getElementById("pert-grid");
  grid.innerHTML = data.variants.map(v => {
    const featured = v.id === "track_hybrid_signed" ? " featured" : "";
    const rows = v.flip_grid.map((flips, i) => {
      const cells = flips.map(f => `<div class="hm-cell${f ? " flip" : ""}"></div>`).join("");
      return `<div class="hm-row"><span class="hm-lbl">L${String(i).padStart(2,"0")} (${v.levels[i]}) ${v.level_kinds[i] === "ema" ? "EMA" : "OMP"}</span><div class="hm-cells">${cells}</div><span class="hm-pct">${v.flip_rates[i].toFixed(1)}%</span></div>`;
    }).join("");
    return `
      <div class="card${featured}">
        <div class="card-head">
          <div class="card-title"><span class="dot" style="background:${v.color}"></span>${esc(v.label)}</div>
          <span class="metrics">Mean flip: <span class="metric-val">${v.mean_flip_pct.toFixed(1)}%</span> &middot; Acc: <span class="metric-val">${v.clean_acc}% &rarr; ${v.noisy_acc}%</span></span>
        </div>
        <div class="heatmap">${rows}</div>
        <div class="text-box" style="min-height:60px;font-size:12px">${esc(v.noisy_text)}</div>
      </div>
    `;
  }).join("");
}

function renderGenLevel(lvl) {
  if (!lastGen) return;
  const sizes = [1, 8, 16, 24, 32, 40, 52, 64, 76, 92, 108, 128];
  document.getElementById("gen-lvl-label").textContent = `${lvl} (size ${sizes[lvl]}${lvl === 11 ? " — Final" : ""})`;
  const grid = document.getElementById("gen-grid");
  grid.innerHTML = lastGen.variants.map(v => {
    const featured = v.id === "track_hybrid_signed" ? " featured" : "";
    const m = v.metrics;
    return `
      <div class="card${featured}">
        <div class="card-head">
          <div class="card-title"><span class="dot" style="background:${v.color}"></span>${esc(v.label)}</div>
          <span class="badge ${m.status}">${m.status}</span>
        </div>
        <div class="metrics">
          <span>Entropy H: <span class="metric-val">${m.entropy}</span></span>
          <span>Word-rep: <span class="metric-val">${m.word_repeat_pct}%</span></span>
          <span>Char-rep: <span class="metric-val">${m.char_repeat_pct}%</span></span>
          <span class="badge ${v.level_kinds[lvl]}">L${lvl}: ${v.level_kinds[lvl]}</span>
        </div>
        <div class="text-box">${esc(v.level_texts[lvl])}</div>
      </div>
    `;
  }).join("");
}

async function runGenerate() {
  const seed = Number(document.getElementById("gen-seed").value);
  const temperature = Number(document.getElementById("gen-temp").value);
  document.getElementById("gen-status").textContent = "Sampling all 4 Stage 2 generators...";
  lastGen = await api("/api/generate", { seed, temperature });
  document.getElementById("gen-status").textContent = `Generated in ${lastGen.elapsed_ms} ms (seed=${lastGen.seed}, T=${lastGen.temperature})`;
  renderGenLevel(Number(document.getElementById("gen-slider").value));
}

function renderCharts() {
  const pts = META.results;
  const colors = { baseline: "#38bdf8", itad: "#a78bfa", control: "#94a3b8", omp: "#f87171", signed: "#fb923c", hybrid: "#fbbf24", ours: "#34d399", collapse: "#64748b" };

  // Chart 1: Stage 1 Acc vs log10(Gen. PPL)
  {
    const W = 560, H = 310, pad = { l: 58, r: 22, t: 22, b: 44 };
    const xMin = 85.5, xMax = 97.0;
    const yMin = Math.log10(180), yMax = Math.log10(7500);
    const sx = x => pad.l + (x - xMin) / (xMax - xMin) * (W - pad.l - pad.r);
    const sy = p => pad.t + (1 - (Math.log10(p) - yMin) / (yMax - yMin)) * (H - pad.t - pad.b);
    const yTicks = [250, 500, 1000, 2000, 4000, 6000];
    const xTicks = [86, 88, 90, 92, 94, 96];

    let svg = `<svg viewBox="0 0 ${W} ${H}" width="100%" height="${H}">`;
    yTicks.forEach(t => {
      const y = sy(t);
      svg += `<line x1="${pad.l}" y1="${y}" x2="${W-pad.r}" y2="${y}" stroke="#1f2d4d" stroke-dasharray="3,3"/>`;
      svg += `<text x="${pad.l-8}" y="${y+4}" text-anchor="end" fill="#8fa1c7" font-size="11">${t}</text>`;
    });
    xTicks.forEach(t => {
      const x = sx(t);
      svg += `<line x1="${x}" y1="${pad.t}" x2="${x}" y2="${H-pad.b}" stroke="#1f2d4d" stroke-dasharray="3,3"/>`;
      svg += `<text x="${x}" y="${H-pad.b+16}" text-anchor="middle" fill="#8fa1c7" font-size="11">${t}%</text>`;
    });
    svg += `<text x="${W/2}" y="${H-8}" text-anchor="middle" fill="#8fa1c7" font-size="12">Stage 1 Reconstruction Token Accuracy (%)</text>`;
    svg += `<text x="16" y="${H/2}" text-anchor="middle" fill="#8fa1c7" font-size="12" transform="rotate(-90 16 ${H/2})">Gen. PPL (log scale)</text>`;
    pts.forEach(p => {
      const cx = sx(p.s1_acc), cy = sy(p.gen_ppl);
      const r = p.group === "ours" ? 8 : (p.group === "baseline" ? 7 : 5);
      const stroke = p.group === "ours" ? "#ffffff" : "none";
      const op = p.group === "collapse" ? 0.55 : 0.95;
      svg += `<circle cx="${cx}" cy="${cy}" r="${r}" fill="${colors[p.group]}" stroke="${stroke}" stroke-width="2" opacity="${op}"><title>${esc(p.label)}: S1=${p.s1_acc}%, PPL=${p.gen_ppl}, H=${p.entropy}</title></circle>`;
      if (["baseline_gen", "track_d0_gen", "track_hybrid_gen", "track_hybrid_signed_gen", "control_b0a_gen", "track_d0_gen_corr"].includes(p.id)) {
        const dx = p.id === "track_hybrid_signed_gen" ? -6 : 8;
        const anchor = p.id === "track_hybrid_signed_gen" ? "end" : "start";
        const dy = p.id === "track_hybrid_signed_gen" ? 16 : 4;
        svg += `<text x="${cx+dx}" y="${cy+dy}" text-anchor="${anchor}" fill="${p.group === "ours" ? "#34d399" : "#cbd5e1"}" font-size="10.5" font-weight="${p.group === "ours" ? "700" : "500"}">${esc(p.label)}</text>`;
      }
    });
    svg += `</svg>`;
    document.getElementById("chart-pareto").innerHTML = svg;
  }

  // Chart 2: Entropy vs Word-Repeat %
  {
    const W = 560, H = 310, pad = { l: 54, r: 22, t: 22, b: 44 };
    const xMin = 2.2, xMax = 4.75, yMin = 0, yMax = 55;
    const sx = x => pad.l + (x - xMin) / (xMax - xMin) * (W - pad.l - pad.r);
    const sy = y => pad.t + (1 - (y - yMin) / (yMax - yMin)) * (H - pad.t - pad.b);
    let svg = `<svg viewBox="0 0 ${W} ${H}" width="100%" height="${H}">`;
    // Shaded collapse zone (H < 3.0 or repeat > 35%)
    svg += `<rect x="${pad.l}" y="${pad.t}" width="${sx(3.0)-pad.l}" height="${H-pad.t-pad.b}" fill="rgba(248,113,113,0.10)"/>`;
    svg += `<rect x="${pad.l}" y="${pad.t}" width="${W-pad.l-pad.r}" height="${sy(35)-pad.t}" fill="rgba(248,113,113,0.08)"/>`;
    svg += `<text x="${pad.l+8}" y="${pad.t+16}" fill="#f87171" font-size="11" font-weight="600">Repetition Collapse Zone</text>`;
    [0, 10, 20, 30, 40, 50].forEach(t => {
      const y = sy(t);
      svg += `<line x1="${pad.l}" y1="${y}" x2="${W-pad.r}" y2="${y}" stroke="#1f2d4d" stroke-dasharray="3,3"/>`;
      svg += `<text x="${pad.l-8}" y="${y+4}" text-anchor="end" fill="#8fa1c7" font-size="11">${t}%</text>`;
    });
    [2.5, 3.0, 3.5, 4.0, 4.5].forEach(t => {
      const x = sx(t);
      svg += `<line x1="${x}" y1="${pad.t}" x2="${x}" y2="${H-pad.b}" stroke="#1f2d4d" stroke-dasharray="3,3"/>`;
      svg += `<text x="${x}" y="${H-pad.b+16}" text-anchor="middle" fill="#8fa1c7" font-size="11">${t.toFixed(1)}</text>`;
    });
    svg += `<text x="${W/2}" y="${H-8}" text-anchor="middle" fill="#8fa1c7" font-size="12">Mean Unigram Entropy H</text>`;
    svg += `<text x="16" y="${H/2}" text-anchor="middle" fill="#8fa1c7" font-size="12" transform="rotate(-90 16 ${H/2})">Word-Repeat Rate (%)</text>`;
    pts.forEach(p => {
      const cx = sx(p.entropy), cy = sy(p.repeat);
      const r = p.group === "ours" ? 8 : (p.group === "baseline" ? 7 : 5);
      svg += `<circle cx="${cx}" cy="${cy}" r="${r}" fill="${colors[p.group]}" stroke="${p.group === "ours" ? "#fff" : "none"}" stroke-width="2"><title>${esc(p.label)}: H=${p.entropy}, repeat=${p.repeat}%, PPL=${p.gen_ppl}</title></circle>`;
      if (["baseline_gen", "track_hybrid_signed_gen", "control_b0a_gen", "track_d0_gen_corr", "control_b0a_upred_gen"].includes(p.id)) {
        const anchor = cx > W - 140 ? "end" : "start";
        const dx = anchor === "end" ? -10 : 9;
        svg += `<text x="${cx+dx}" y="${cy+4}" text-anchor="${anchor}" fill="${p.group === "ours" ? "#34d399" : "#cbd5e1"}" font-size="10.5" font-weight="${p.group === "ours" ? "700" : "500"}">${esc(p.label)}</text>`;
      }
    });
    svg += `</svg>`;
    document.getElementById("chart-collapse").innerHTML = svg;
  }

  // Chart 3: Per-level flip-rate from diag_flip_hybrid_signed_results.json
  if (META.flip_data) {
    const fd = META.flip_data;
    const W = 1080, H = 250, pad = { l: 54, r: 24, t: 24, b: 42 };
    const lvls = fd.levels;
    const series = [
      { name: "Baseline (EMA 0-11)", color: "#38bdf8", vals: fd.baseline_per_level["0.05"] },
      { name: "Hybrid abs() (EMA 0-7, abs OMP 8-11)", color: "#fbbf24", vals: fd.hybrid_per_level["0.05"] },
      { name: "Hybrid Signed (EMA 0-7, signed OMP 8-11)", color: "#34d399", vals: fd.hybrid_signed_per_level["0.05"] },
    ];
    const sx = i => pad.l + (i / (lvls.length - 1)) * (W - pad.l - pad.r);
    const sy = v => pad.t + (1 - v / 0.40) * (H - pad.t - pad.b);
    let svg = `<svg viewBox="0 0 ${W} ${H}" width="100%" height="${H}">`;
    // Shade OMP region (levels 8-11)
    svg += `<rect x="${sx(7.5)}" y="${pad.t}" width="${sx(11)-sx(7.5)+12}" height="${H-pad.t-pad.b}" fill="rgba(52,211,153,0.06)"/>`;
    svg += `<text x="${sx(9.5)}" y="${pad.t+14}" text-anchor="middle" fill="#34d399" font-size="11" font-weight="600">OMP Levels (8-11)</text>`;
    [0, 0.1, 0.2, 0.3, 0.4].forEach(t => {
      const y = sy(t);
      svg += `<line x1="${pad.l}" y1="${y}" x2="${W-pad.r}" y2="${y}" stroke="#1f2d4d" stroke-dasharray="3,3"/>`;
      svg += `<text x="${pad.l-8}" y="${y+4}" text-anchor="end" fill="#8fa1c7" font-size="11">${Math.round(t*100)}%</text>`;
    });
    lvls.forEach((sz, i) => {
      svg += `<text x="${sx(i)}" y="${H-pad.b+18}" text-anchor="middle" fill="#8fa1c7" font-size="11">L${i} (${sz})</text>`;
    });
    series.forEach((s, si) => {
      const d = s.vals.map((v, i) => `${i === 0 ? "M" : "L"}${sx(i).toFixed(1)},${sy(v).toFixed(1)}`).join(" ");
      svg += `<path d="${d}" fill="none" stroke="${s.color}" stroke-width="2.5"/>`;
      s.vals.forEach((v, i) => {
        svg += `<circle cx="${sx(i)}" cy="${sy(v)}" r="4" fill="${s.color}"><title>${s.name} L${i}: ${(v*100).toFixed(1)}%</title></circle>`;
      });
      svg += `<rect x="${pad.l + 10 + si * 280}" y="${pad.t+2}" width="12" height="4" fill="${s.color}"/>`;
      svg += `<text x="${pad.l + 28 + si * 280}" y="${pad.t+8}" fill="#e6edf7" font-size="11">${s.name}</text>`;
    });
    svg += `</svg>`;
    document.getElementById("chart-flips").innerHTML = svg;
  }

  // Table: SS20 3-seed replication
  if (META.seed_replication) {
    const sr = META.seed_replication;
    document.getElementById("seed-rep-table").innerHTML =
      `<thead><tr><th>Variant</th><th>Seed</th><th>S1 Acc</th><th>S2 Acc</th><th>rel-MSE</th><th>Gen. PPL</th><th>H</th><th>Rep</th></tr></thead><tbody>` +
      sr.map(r => `<tr class="${r.group === "ours" ? "highlight-row" : ""}"><td>${esc(r.variant)}</td><td>${r.seed}</td><td>${r.s1_acc.toFixed(2)}%</td><td>${r.s2_acc.toFixed(2)}%</td><td>${r.rel_mse.toFixed(3)}</td><td><strong>${r.gen_ppl.toFixed(2)}</strong></td><td>${r.entropy.toFixed(3)}</td><td>${r.repeat != null ? r.repeat.toFixed(1) + "%" : "&mdash;"}</td></tr>`).join("") +
      `<tr><td><strong>Mean &plusmn; std — baseline_gen</strong></td><td>0&ndash;2</td><td>87.49%</td><td>36.43%</td><td>0.682</td><td><strong>1,135.3 &plusmn; 19.7</strong></td><td>4.118</td><td>18.6%</td></tr>` +
      `<tr class="highlight-row"><td><strong>Mean &plusmn; std — track_hybrid_signed</strong></td><td>0&ndash;2</td><td><strong>92.92%</strong></td><td>28.26%</td><td>0.696</td><td><strong>1,132.9 &plusmn; 9.5</strong></td><td>4.158</td><td><strong>14.3%</strong></td></tr>` +
      `</tbody>`;
  }

  // Table: SS19 WMT14 domain-transfer check
  if (META.wmt14_results) {
    const wr = META.wmt14_results;
    document.getElementById("wmt14-table").innerHTML =
      `<thead><tr><th>Variant (WMT14)</th><th>S1 Acc</th><th>S2 Acc</th><th>Gen. PPL</th><th>H</th><th>Word-Rep</th><th>Char-Rep</th><th>Note</th></tr></thead><tbody>` +
      wr.map(r => `<tr class="${r.group === "warn" ? "highlight-row" : ""}"><td>${esc(r.variant)}</td><td>${r.s1_acc != null ? r.s1_acc.toFixed(2) + "%" : "&mdash;"}</td><td>${r.s2_acc != null ? r.s2_acc.toFixed(2) + "%" : "&mdash;"}</td><td><strong>${r.gen_ppl.toLocaleString()}</strong></td><td>${r.entropy.toFixed(3)}</td><td>${r.word_rep.toFixed(1)}%</td><td>${r.char_rep != null ? r.char_rep.toFixed(1) + "%" : "&mdash;"}</td><td>${esc(r.note)}</td></tr>`).join("") +
      `</tbody>`;
  }

  // Table
  const tbl = document.getElementById("results-table");
  tbl.innerHTML = `<thead><tr><th>Variant</th><th>Stage 1 Acc</th><th>Stage 2 Code Acc</th><th>Stage 2 rel-MSE</th><th>Gen. PPL</th><th>Entropy H</th><th>Word-Repeat</th></tr></thead><tbody>` +
    pts.map(p => `<tr class="${p.group === "ours" ? "highlight-row" : ""}"><td>${esc(p.label)}</td><td>${p.s1_acc.toFixed(2)}%</td><td>${p.s2_acc.toFixed(1)}%</td><td>${p.rel_mse.toFixed(3)}</td><td><strong>${p.gen_ppl.toLocaleString()}</strong></td><td>${p.entropy.toFixed(3)}</td><td>${p.repeat.toFixed(1)}%</td></tr>`).join("") +
    `</tbody>`;
}

async function init() {
  META = await api("/api/meta");
  for (const selId of ["rec-preset", "pert-preset"]) {
    const sel = document.getElementById(selId);
    sel.innerHTML = META.presets.map((p, i) => `<option value="${i}">${esc(p.title)}</option>`).join("");
  }
  document.getElementById("rec-text").value = META.presets[0].text;
  document.getElementById("pert-text").value = META.presets[0].text;

  document.getElementById("rec-preset").addEventListener("change", e => {
    document.getElementById("rec-text").value = META.presets[Number(e.target.value)].text;
    runReconstruct();
  });
  document.getElementById("pert-preset").addEventListener("change", e => {
    document.getElementById("pert-text").value = META.presets[Number(e.target.value)].text;
    runPerturb();
  });

  document.getElementById("rec-run").addEventListener("click", runReconstruct);
  document.getElementById("rec-slider").addEventListener("input", e => renderRecLevel(Number(e.target.value)));
  document.getElementById("rec-play").addEventListener("click", () => {
    if (animTimer) { clearInterval(animTimer); animTimer = null; return; }
    let l = 0;
    const slider = document.getElementById("rec-slider");
    slider.value = 0; renderRecLevel(0);
    animTimer = setInterval(() => {
      l += 1;
      if (l > 11) { clearInterval(animTimer); animTimer = null; return; }
      slider.value = l; renderRecLevel(l);
    }, 320);
  });

  document.getElementById("pert-eps").addEventListener("input", e => {
    document.getElementById("pert-eps-lbl").textContent = Number(e.target.value).toFixed(2);
  });
  document.getElementById("pert-run").addEventListener("click", runPerturb);

  document.getElementById("gen-temp").addEventListener("input", e => {
    document.getElementById("gen-temp-lbl").textContent = Number(e.target.value).toFixed(2);
  });
  document.getElementById("gen-run").addEventListener("click", runGenerate);
  document.getElementById("gen-random").addEventListener("click", () => {
    document.getElementById("gen-seed").value = Math.floor(Math.random() * 10000);
    runGenerate();
  });
  document.getElementById("gen-slider").addEventListener("input", e => renderGenLevel(Number(e.target.value)));

  renderCharts();
  await Promise.all([runReconstruct(), runPerturb(), runGenerate()]);
  await initXsum();
  await initTsLarge();
  await initWmt14();
}

function renderXsumLevel(lvl) {
  if (!lastXsum) return;
  const sizes = (XSUM_META && XSUM_META.levels) || [4, 6, 10, 14, 20, 26, 32, 40, 48];
  document.getElementById("xsum-lvl-label").textContent = `L${lvl} (size ${sizes[lvl]}${lvl === sizes.length - 1 ? " — Final" : ""})`;
  const grid = document.getElementById("xsum-grid");
  grid.innerHTML = lastXsum.variants.map(v => {
    const featured = v.id === "hybrid_signed_v4" ? " featured" : "";
    const kind = v.level_kinds[lvl];
    const r = v.rouge;
    const h = v.health;
    const rougeHtml = r
      ? `<span>ROUGE-1: <span class="metric-val">${r.rouge1.toFixed(1)}</span></span>
         <span>ROUGE-2: <span class="metric-val">${r.rouge2.toFixed(1)}</span></span>
         <span>ROUGE-L: <span class="metric-val">${r.rougeL.toFixed(1)}</span></span>`
      : "";
    const repPct = (h.word_repeat_rate * 100).toFixed(1);
    const repBadge = h.word_repeat_rate > 0.25 ? "collapse" : "healthy";
    return `
      <div class="card${featured}">
        <div class="card-head">
          <div class="card-title"><span class="dot" style="background:${v.color}"></span>${esc(v.label)}</div>
          <div style="display:flex;gap:6px;align-items:center">
            <span class="badge ${kind}">L${lvl}: ${kind}</span>
            <span class="badge ${repBadge}">rep ${repPct}%</span>
          </div>
        </div>
        <div class="metrics">
          ${rougeHtml}
          <span>Entropy H: <span class="metric-val">${h.word_entropy_H.toFixed(2)}</span></span>
          <span>Words: <span class="metric-val">${h.avg_words}</span></span>
        </div>
        <div class="text-box">${esc(v.stage_texts[lvl] || "(empty)")}</div>
      </div>
    `;
  }).join("");
}

async function runXsum() {
  if (!XSUM_META || !XSUM_META.available) return;
  const article = document.getElementById("xsum-article").value;
  const reference = document.getElementById("xsum-ref").value;
  const temperature = Number(document.getElementById("xsum-temp").value);
  const seed = Number(document.getElementById("xsum-seed").value);
  document.getElementById("xsum-status").textContent = `Running both XSum models on ${XSUM_META.device}...`;
  lastXsum = await api("/api/xsum/summarize", { article, reference, temperature, top_p: 0.9, seed });
  document.getElementById("xsum-status").textContent =
    `${lastXsum.n_doc_tokens} article tokens summarized in ${lastXsum.elapsed_ms} ms (${lastXsum.device}, T=${lastXsum.temperature.toFixed(2)})`;
  renderXsumLevel(Number(document.getElementById("xsum-slider").value));
}

function renderXsumBenchTable() {
  if (!XSUM_META || !XSUM_META.available) return;
  const b = XSUM_META.benchmarks;
  const rows = [];
  for (const spec of XSUM_META.variants) {
    const entry = b[spec.id] || {};
    const s1 = entry.stage1 || {};
    const g = entry.greedy || {};
    const s = entry.sampled || {};
    rows.push({
      highlight: spec.id === "hybrid_signed_v4",
      label: spec.label + " — Greedy (T=0.0)",
      s1_acc: s1.content_token_acc != null ? (s1.content_token_acc * 100).toFixed(2) + "%" : "—",
      s1_mse: s1.rel_mse != null ? s1.rel_mse.toFixed(4) : "—",
      tf_mse: g.teacher_forced_rel_mse != null ? g.teacher_forced_rel_mse.toFixed(4) : "—",
      r1: g.rouge1 != null ? g.rouge1.toFixed(2) : "—",
      r2: g.rouge2 != null ? g.rouge2.toFixed(2) : "—",
      rL: g.rougeL != null ? g.rougeL.toFixed(2) : "—",
      rep: g.word_repeat_rate != null ? (g.word_repeat_rate * 100).toFixed(1) + "%" : "—",
      H: g.word_entropy_H != null ? g.word_entropy_H.toFixed(3) : "—",
    });
    rows.push({
      highlight: false,
      label: spec.label + " — Sampled (T=0.7, top_p=0.9)",
      s1_acc: s1.content_token_acc != null ? (s1.content_token_acc * 100).toFixed(2) + "%" : "—",
      s1_mse: s1.rel_mse != null ? s1.rel_mse.toFixed(4) : "—",
      tf_mse: s.teacher_forced_rel_mse != null ? s.teacher_forced_rel_mse.toFixed(4) : "—",
      r1: s.rouge1 != null ? s.rouge1.toFixed(2) : "—",
      r2: s.rouge2 != null ? s.rouge2.toFixed(2) : "—",
      rL: s.rougeL != null ? s.rougeL.toFixed(2) : "—",
      rep: s.word_repeat_rate != null ? (s.word_repeat_rate * 100).toFixed(1) + "%" : "—",
      H: s.word_entropy_H != null ? s.word_entropy_H.toFixed(3) : "—",
    });
  }
  document.getElementById("xsum-bench-table").innerHTML =
    `<thead><tr><th>Variant &amp; Decode</th><th>S1 Content Acc</th><th>S1 rel-MSE</th><th>S2 TF rel-MSE</th><th>ROUGE-1</th><th>ROUGE-2</th><th>ROUGE-L</th><th>Word-Repeat</th><th>Entropy H</th></tr></thead><tbody>` +
    rows.map(r => `<tr class="${r.highlight ? "highlight-row" : ""}"><td>${esc(r.label)}</td><td>${r.s1_acc}</td><td>${r.s1_mse}</td><td>${r.tf_mse}</td><td><strong>${r.r1}</strong></td><td>${r.r2}</td><td><strong>${r.rL}</strong></td><td>${r.rep}</td><td>${r.H}</td></tr>`).join("") +
    `</tbody>`;
}

async function initXsum() {
  XSUM_META = await api("/api/xsum/meta");
  if (!XSUM_META.available) {
    document.getElementById("xsum-status").textContent = "XSum checkpoints not found in artifacts/xsum_exp/.";
    return;
  }
  const sel = document.getElementById("xsum-preset");
  sel.innerHTML = XSUM_META.presets.map((p, i) => `<option value="${i}">${esc(p.title)}</option>`).join("");
  if (XSUM_META.presets.length > 0) {
    // Default to preset #1 (police/Edinburgh) which showcases a clean contrast
    const defIdx = XSUM_META.presets.length > 1 ? 1 : 0;
    sel.value = String(defIdx);
    document.getElementById("xsum-article").value = XSUM_META.presets[defIdx].document;
    document.getElementById("xsum-ref").value = XSUM_META.presets[defIdx].summary;
  }
  sel.addEventListener("change", e => {
    const p = XSUM_META.presets[Number(e.target.value)];
    document.getElementById("xsum-article").value = p.document;
    document.getElementById("xsum-ref").value = p.summary;
    runXsum();
  });
  document.getElementById("xsum-temp").addEventListener("input", e => {
    document.getElementById("xsum-temp-lbl").textContent = Number(e.target.value).toFixed(2);
  });
  document.getElementById("xsum-run").addEventListener("click", runXsum);
  document.getElementById("xsum-slider").addEventListener("input", e => renderXsumLevel(Number(e.target.value)));
  document.getElementById("xsum-play").addEventListener("click", () => {
    if (xsumAnimTimer) { clearInterval(xsumAnimTimer); xsumAnimTimer = null; return; }
    let l = 0;
    const slider = document.getElementById("xsum-slider");
    slider.value = 0; renderXsumLevel(0);
    xsumAnimTimer = setInterval(() => {
      l += 1;
      if (l > 8) { clearInterval(xsumAnimTimer); xsumAnimTimer = null; return; }
      slider.value = l; renderXsumLevel(l);
    }, 360);
  });
  renderXsumBenchTable();
  await runXsum();
}

function renderTsLargeLevel(lvl) {
  if (!lastTsl) return;
  const sizes = (TSL_META && TSL_META.levels) || [1, 8, 16, 24, 32, 40, 52, 64, 76, 92, 108, 128];
  document.getElementById("tsl-lvl-label").textContent = `L${lvl} (size ${sizes[lvl]}${lvl === sizes.length - 1 ? " — Final" : ""})`;
  const grid = document.getElementById("tsl-grid");
  grid.innerHTML = lastTsl.variants.map(v => {
    const featured = v.id === "hybrid_signed" ? " featured" : "";
    const kind = v.level_kinds[lvl];
    const h = v.health;
    const repPct = (h.word_repeat_rate * 100).toFixed(1);
    const charPct = (h.char_repeat_rate * 100).toFixed(1);
    const collapsed = h.mean_entropy_H < 3.0 || h.word_repeat_rate > 0.35 || h.char_repeat_rate > 0.15;
    return `
      <div class="card${featured}">
        <div class="card-head">
          <div class="card-title"><span class="dot" style="background:${v.color}"></span>${esc(v.label)}</div>
          <div style="display:flex;gap:6px;align-items:center">
            <span class="badge ${kind}">L${lvl}: ${kind}</span>
            <span class="badge ${collapsed ? "collapse" : "healthy"}">${collapsed ? "collapse" : "healthy"}</span>
          </div>
        </div>
        <div class="metrics">
          <span>Entropy H: <span class="metric-val">${h.mean_entropy_H.toFixed(3)}</span></span>
          <span>Word-rep: <span class="metric-val">${repPct}%</span></span>
          <span>Char-rep: <span class="metric-val">${charPct}%</span></span>
          <span>Words: <span class="metric-val">${h.avg_words}</span></span>
        </div>
        <div class="text-box" style="min-height:140px">${esc(v.stage_texts[lvl] || "(empty)")}</div>
      </div>
    `;
  }).join("");
}

async function runTsLarge() {
  if (!TSL_META || !TSL_META.available) return;
  const seed = Number(document.getElementById("tsl-seed").value);
  const temperature = Number(document.getElementById("tsl-temp").value);
  const top_p = Number(document.getElementById("tsl-topp").value);
  document.getElementById("tsl-status").textContent = `Sampling both 36M Large TinyStories models on ${TSL_META.device}...`;
  lastTsl = await api("/api/ts_large/generate", { seed, temperature, top_p });
  document.getElementById("tsl-status").textContent =
    `Generated in ${lastTsl.elapsed_ms} ms (${lastTsl.device}, seed=${lastTsl.seed}, T=${lastTsl.temperature.toFixed(2)}, top_p=${lastTsl.top_p.toFixed(2)})`;
  renderTsLargeLevel(Number(document.getElementById("tsl-slider").value));
}

function renderTsLargeBenchTable() {
  if (!TSL_META || !TSL_META.available) return;
  const b = TSL_META.benchmarks;
  const rows = [
    { hl: false, label: "Toy TinyStories — Baseline EMA (1.5M, 3-seed §20)", s1: "87.49%", mse: "—", flip: "11.1%", tf_mse: "0.682", ppl1: "1,135.3 ± 19.7", ppl2: "—", H: "4.118", rep: "18.6%" },
    { hl: false, label: "Toy TinyStories — Hybrid Signed (1.5M, 3-seed §20)", s1: "92.92%", mse: "—", flip: "—", tf_mse: "0.696", ppl1: "1,132.9 ± 9.5", ppl2: "—", H: "4.158", rep: "14.3%" },
  ];
  for (const spec of TSL_META.variants) {
    const e = b[spec.id] || {};
    const s1 = e.stage1 || {};
    const t1 = e.t1 || {};
    const nuc = e.nucleus || {};
    rows.push({
      hl: spec.id === "baseline",
      label: spec.label + " — T=1.0, top_p=1.0",
      s1: s1.content_token_acc != null ? (s1.content_token_acc * 100).toFixed(2) + "%" : "—",
      mse: s1.rel_mse != null ? s1.rel_mse.toFixed(4) : "—",
      flip: s1.mean_flip_rate_eps005 != null ? (s1.mean_flip_rate_eps005 * 100).toFixed(2) + "%" : "—",
      tf_mse: t1.teacher_forced_rel_mse != null ? t1.teacher_forced_rel_mse.toFixed(4) : "—",
      ppl1: t1.gen_ppl_gpt2 != null ? t1.gen_ppl_gpt2.toFixed(2) : "—",
      ppl2: t1.gen_ppl_gpt2_medium != null ? t1.gen_ppl_gpt2_medium.toFixed(2) : "—",
      H: t1.mean_entropy_H != null ? t1.mean_entropy_H.toFixed(3) : "—",
      rep: t1.word_repeat_rate != null ? (t1.word_repeat_rate * 100).toFixed(1) + "%" : "—",
    });
    rows.push({
      hl: false,
      label: spec.label + " — T=0.85, top_p=0.9",
      s1: s1.content_token_acc != null ? (s1.content_token_acc * 100).toFixed(2) + "%" : "—",
      mse: s1.rel_mse != null ? s1.rel_mse.toFixed(4) : "—",
      flip: s1.mean_flip_rate_eps005 != null ? (s1.mean_flip_rate_eps005 * 100).toFixed(2) + "%" : "—",
      tf_mse: nuc.teacher_forced_rel_mse != null ? nuc.teacher_forced_rel_mse.toFixed(4) : "—",
      ppl1: nuc.gen_ppl_gpt2 != null ? nuc.gen_ppl_gpt2.toFixed(2) : "—",
      ppl2: nuc.gen_ppl_gpt2_medium != null ? nuc.gen_ppl_gpt2_medium.toFixed(2) : "—",
      H: nuc.mean_entropy_H != null ? nuc.mean_entropy_H.toFixed(3) : "—",
      rep: nuc.word_repeat_rate != null ? (nuc.word_repeat_rate * 100).toFixed(1) + "%" : "—",
    });
  }
  document.getElementById("tsl-bench-table").innerHTML =
    `<thead><tr><th>Variant &amp; Decode</th><th>S1 Acc</th><th>S1 rel-MSE</th><th>Flip @ 0.05</th><th>S2 TF rel-MSE</th><th>Gen. PPL (GPT-2)</th><th>Gen. PPL (GPT-2 Med)</th><th>Entropy H</th><th>Word-Rep</th></tr></thead><tbody>` +
    rows.map(r => `<tr class="${r.hl ? "highlight-row" : ""}"><td>${esc(r.label)}</td><td>${r.s1}</td><td>${r.mse}</td><td>${r.flip}</td><td>${r.tf_mse}</td><td><strong>${r.ppl1}</strong></td><td><strong>${r.ppl2}</strong></td><td>${r.H}</td><td>${r.rep}</td></tr>`).join("") +
    `</tbody>`;
}

async function initTsLarge() {
  TSL_META = await api("/api/ts_large/meta");
  if (!TSL_META.available) {
    document.getElementById("tsl-status").textContent = "Large TinyStories checkpoints not found in artifacts/ts_large/.";
    return;
  }
  document.getElementById("tsl-temp").addEventListener("input", e => {
    document.getElementById("tsl-temp-lbl").textContent = Number(e.target.value).toFixed(2);
  });
  document.getElementById("tsl-topp").addEventListener("input", e => {
    document.getElementById("tsl-topp-lbl").textContent = Number(e.target.value).toFixed(2);
  });
  document.getElementById("tsl-run").addEventListener("click", runTsLarge);
  document.getElementById("tsl-random").addEventListener("click", () => {
    document.getElementById("tsl-seed").value = Math.floor(Math.random() * 10000);
    runTsLarge();
  });
  document.getElementById("tsl-slider").addEventListener("input", e => renderTsLargeLevel(Number(e.target.value)));
  document.getElementById("tsl-play").addEventListener("click", () => {
    if (tslAnimTimer) { clearInterval(tslAnimTimer); tslAnimTimer = null; return; }
    let l = 0;
    const slider = document.getElementById("tsl-slider");
    slider.value = 0; renderTsLargeLevel(0);
    tslAnimTimer = setInterval(() => {
      l += 1;
      if (l > 11) { clearInterval(tslAnimTimer); tslAnimTimer = null; return; }
      slider.value = l; renderTsLargeLevel(l);
    }, 320);
  });
  renderTsLargeBenchTable();
  await runTsLarge();
}

function renderWmtTranslateLevel(lvl) {
  if (!lastWmtTr) return;
  const levels = lastWmtTr.levels || [1, 4, 8, 14, 20, 26, 32, 40, 48, 56, 64];
  document.getElementById("wmt-tr-lvl-label").textContent =
    `L${lvl} (size ${levels[lvl]}${lvl === levels.length - 1 ? " — Final" : ""})`;
  const grid = document.getElementById("wmt-translate-grid");
  const bleuHtml = lastWmtTr.bleu4 != null
    ? `<span>Sentence BLEU-4: <span class="metric-val">${lastWmtTr.bleu4.toFixed(1)}</span></span>`
    : "";
  const trCard = `
    <div class="card featured">
      <div class="card-head">
        <div class="card-title"><span class="dot" style="background:#38bdf8"></span>Official NCM 264M Translation (De &rarr; En)</div>
        <div style="display:flex;gap:6px;align-items:center">
          <span class="badge ema">L${lvl}: ${levels[lvl]} concepts</span>
          <span class="badge healthy">${lastWmtTr.device} &middot; ${lastWmtTr.elapsed_ms} ms</span>
        </div>
      </div>
      <div class="metrics">
        ${bleuHtml}
        <span>Source tokens: <span class="metric-val">${lastWmtTr.n_src_tokens}</span></span>
        <span>Decode: <span class="metric-val">${lastWmtTr.soft_decisions ? "soft" : "hard"}, top-k=${lastWmtTr.top_k}, T=${lastWmtTr.temperature.toFixed(2)}</span></span>
      </div>
      <div class="text-box">${esc(lastWmtTr.level_texts[lvl] || "(empty)")}</div>
    </div>
  `;

  let probeCard = "";
  const p = lastWmtTr.omp_probe;
  if (p && p.levels && p.levels.length) {
    const cur = p.levels[lvl] || p.levels[p.levels.length - 1];
    const barsHtml = p.levels.map(r => {
      const w1 = Math.min(100, Math.round(r.rel_mse_1nn * 100));
      const w4 = Math.min(100, Math.round(r.rel_mse_s4 * 100));
      const activeStyle = r.level_idx === lvl ? "background:rgba(52,211,153,0.12);border-radius:4px;padding:1px 4px;margin:0 -4px" : "";
      return `
        <div class="hm-row" style="${activeStyle}">
          <span class="hm-lbl">L${r.level_idx} (n=${r.level_len})</span>
          <div style="flex:1;display:flex;flex-direction:column;gap:2px">
            <div style="height:5px;width:${w1}%;background:#38bdf8;border-radius:2px" title="1-NN rel-MSE: ${r.rel_mse_1nn}"></div>
            <div style="height:5px;width:${w4}%;background:#34d399;border-radius:2px" title="OMP s=4 rel-MSE: ${r.rel_mse_s4}"></div>
          </div>
          <span class="hm-pct" style="width:94px;font-size:10.5px">${r.rel_mse_1nn.toFixed(2)} &rarr; <strong style="color:var(--accent)">${r.rel_mse_s4.toFixed(2)}</strong></span>
        </div>
      `;
    }).join("");
    probeCard = `
      <div class="card">
        <div class="card-head">
          <div class="card-title"><span class="dot" style="background:#34d399"></span>Live Tier-1 Frozen-Codebook OMP Probe (Autoencoder, NOT Translation)</div>
          <span class="badge omp-signed">&minus;${p.mse_drop_pct.toFixed(1)}% mean rel-MSE at s=4</span>
        </div>
        <div class="metrics">
          <span>Mean rel-MSE: <span class="metric-val">${p.mean_rel_mse_1nn.toFixed(3)} &rarr; <span style="color:var(--accent)">${p.mean_rel_mse_s4.toFixed(3)}</span></span></span>
          <span>L${lvl} Recon Acc: <span class="metric-val">${cur.acc_1nn_pct.toFixed(1)}% (1-NN) vs. ${cur.acc_s4_pct.toFixed(1)}% (s=4)</span></span>
        </div>
        <div class="heatmap">${barsHtml}</div>
        <div style="font-size:11.5px;color:var(--muted)">
          <div style="margin-bottom:4px"><em>Reconstructing English target through frozen 144M VQ-VAE at L${lvl} (drag slider to L4&ndash;L6 to see the gap; both saturate near 100% at L10):</em></div>
          <span style="color:#38bdf8">&#9632; 1-NN EMA (L${lvl}, ${cur.acc_1nn_pct.toFixed(1)}%):</span> ${esc(cur.text_1nn)}<br/>
          <span style="color:#34d399">&#9632; 4-sparse OMP (L${lvl}, ${cur.acc_s4_pct.toFixed(1)}%):</span> ${esc(cur.text_s4)}
        </div>
      </div>
    `;
  }
  grid.innerHTML = trCard + probeCard;
}

async function runWmt14Translate() {
  if (!WMT_META || !WMT_META.official_available) return;
  const german = document.getElementById("wmt-german").value;
  const reference = document.getElementById("wmt-ref").value;
  const temperature = Number(document.getElementById("wmt-temp").value);
  const top_k = Number(document.getElementById("wmt-topk").value);
  const soft_decisions = document.getElementById("wmt-soft").checked;
  const seed = Number(document.getElementById("wmt-seed").value);
  const badge = document.getElementById("wmt-off-badge");
  const statusEl = document.getElementById("wmt-translate-status");
  statusEl.textContent = WMT_META.official_loaded
    ? `Translating + probing frozen OMP on ${WMT_META.official_device}...`
    : `First click: loading 264M official WMT14 checkpoint onto ${WMT_META.official_device} (~3s)...`;
  try {
    lastWmtTr = await api("/api/wmt14/translate", {
      german, reference, temperature, top_k, soft_decisions, seed, run_omp_probe: true,
    });
    WMT_META.official_loaded = true;
    badge.className = "badge healthy";
    badge.textContent = `Loaded on ${lastWmtTr.device}`;
    const loadNote = lastWmtTr.first_load_ms > 0 ? ` (initial load ${(lastWmtTr.first_load_ms / 1000).toFixed(2)}s)` : "";
    statusEl.textContent = `Translated ${lastWmtTr.n_src_tokens} src tokens in ${lastWmtTr.elapsed_ms} ms${loadNote}`;
    renderWmtTranslateLevel(Number(document.getElementById("wmt-tr-slider").value));
  } catch (err) {
    statusEl.textContent = "Error: " + err.message;
  }
}

function setWmtDomainMode(mode) {
  wmtDomainMode = mode;
  for (const m of ["rec", "pert", "gen"]) {
    document.getElementById("wmt-sub-" + m).style.display = m === mode ? "block" : "none";
    document.getElementById("wmt-mode-" + m).className = m === mode ? "btn" : "btn secondary";
  }
  if (mode === "rec") {
    if (lastWmtRec) renderWmtRecLevel(Number(document.getElementById("wmt-rec-slider").value));
    else runWmtDomainRec();
  } else if (mode === "pert") {
    if (lastWmtPert) renderWmtPert(lastWmtPert);
    else runWmtDomainPert();
  } else {
    if (lastWmtGen) renderWmtGenLevel(Number(document.getElementById("wmt-gen-slider").value));
    else runWmtDomainGen();
  }
}

function renderWmtRecLevel(lvl) {
  if (!lastWmtRec || wmtDomainMode !== "rec") return;
  const sizes = [1, 8, 16, 24, 32, 40, 52, 64, 76, 92, 108, 128];
  document.getElementById("wmt-rec-lvl-label").textContent = `${lvl} (size ${sizes[lvl]}${lvl === 11 ? " — Full" : ""})`;
  document.getElementById("wmt-domain-grid").innerHTML = lastWmtRec.variants.map(v => {
    const step = v.trajectory[lvl];
    const featured = v.id === "track_hybrid_signed" ? " featured" : "";
    const diffHtml = step.pieces.map((p, idx) => {
      const ok = step.matches[idx];
      const tgt = lastWmtRec.target_pieces[idx] || "";
      return ok
        ? `<span class="tok-ok">${esc(p)}</span>`
        : `<span class="tok-err" title="Target: ${esc(tgt)}">${esc(p)}</span>`;
    }).join("");
    return `
      <div class="card${featured}">
        <div class="card-head">
          <div class="card-title"><span class="dot" style="background:${v.color}"></span>${esc(v.label)}</div>
          <span class="badge ${step.kind}">L${lvl}: ${step.kind}</span>
        </div>
        <div class="metrics">
          <span>Level Acc: <span class="metric-val">${step.acc.toFixed(1)}%</span></span>
          <span>Final Acc: <span class="metric-val">${v.final_acc.toFixed(1)}%</span></span>
          <span>Rel-MSE: <span class="metric-val">${step.rel_mse.toFixed(3)}</span></span>
        </div>
        <div class="text-box">${diffHtml || "<span style='color:var(--muted)'>(empty)</span>"}</div>
      </div>
    `;
  }).join("");
}

async function runWmtDomainRec() {
  if (!WMT_META || !WMT_META.domain_available) return;
  const text = document.getElementById("wmt-domain-text").value;
  document.getElementById("wmt-rec-status").textContent = "Encoding across 4 WMT14 models...";
  lastWmtRec = await api("/api/wmt14/reconstruct", { text });
  document.getElementById("wmt-rec-status").textContent = `${lastWmtRec.n_tokens} tokens encoded in ${lastWmtRec.elapsed_ms} ms`;
  if (wmtDomainMode === "rec") renderWmtRecLevel(Number(document.getElementById("wmt-rec-slider").value));
}

function renderWmtPert(data) {
  if (wmtDomainMode !== "pert") return;
  document.getElementById("wmt-domain-grid").innerHTML = data.variants.map(v => {
    const featured = v.id === "track_hybrid_signed" ? " featured" : "";
    const rowsHtml = v.flip_grid.map((row, lvl) => {
      const cells = row.map(f => `<div class="hm-cell${f ? " flip" : ""}"></div>`).join("");
      const kind = v.level_kinds[lvl];
      return `
        <div class="hm-row">
          <span class="hm-lbl">L${lvl} (${v.levels[lvl]}) ${kind === "ema" ? "EMA" : "OMP"}</span>
          <div class="hm-cells">${cells}</div>
          <span class="hm-pct">${v.flip_rates[lvl].toFixed(0)}%</span>
        </div>
      `;
    }).join("");
    return `
      <div class="card${featured}">
        <div class="card-head">
          <div class="card-title"><span class="dot" style="background:${v.color}"></span>${esc(v.label)}</div>
          <span class="badge ${v.mean_flip_pct > 10 ? "collapse" : "healthy"}">Mean Flip: ${v.mean_flip_pct.toFixed(1)}%</span>
        </div>
        <div class="metrics">
          <span>Clean Acc: <span class="metric-val">${v.clean_acc.toFixed(1)}%</span></span>
          <span>Noisy Acc: <span class="metric-val">${v.noisy_acc.toFixed(1)}%</span></span>
        </div>
        <div class="heatmap">${rowsHtml}</div>
        <div class="text-box" style="min-height:56px;font-size:12px">${esc(v.noisy_text)}</div>
      </div>
    `;
  }).join("");
}

async function runWmtDomainPert() {
  if (!WMT_META || !WMT_META.domain_available) return;
  const text = document.getElementById("wmt-domain-text").value;
  const eps = Number(document.getElementById("wmt-pert-eps").value);
  const mode = document.getElementById("wmt-pert-mode").value;
  const seed = Number(document.getElementById("wmt-pert-seed").value);
  document.getElementById("wmt-pert-status").textContent = "Perturbing across 4 WMT14 models...";
  lastWmtPert = await api("/api/wmt14/perturb", { text, eps, seed, mode });
  document.getElementById("wmt-pert-status").textContent = `Computed in ${lastWmtPert.elapsed_ms} ms (eps=${eps.toFixed(2)}, ${mode})`;
  if (wmtDomainMode === "pert") renderWmtPert(lastWmtPert);
}

function renderWmtGenLevel(lvl) {
  if (!lastWmtGen || wmtDomainMode !== "gen") return;
  const sizes = [1, 8, 16, 24, 32, 40, 52, 64, 76, 92, 108, 128];
  document.getElementById("wmt-gen-lvl-label").textContent = `${lvl} (size ${sizes[lvl]}${lvl === 11 ? " — Final" : ""})`;
  document.getElementById("wmt-domain-grid").innerHTML = lastWmtGen.variants.map(v => {
    const featured = v.id === "track_hybrid_signed" ? " featured" : "";
    const m = v.metrics;
    const kind = v.level_kinds[lvl];
    return `
      <div class="card${featured}">
        <div class="card-head">
          <div class="card-title"><span class="dot" style="background:${v.color}"></span>${esc(v.label)}</div>
          <div style="display:flex;gap:6px;align-items:center">
            <span class="badge ${kind}">L${lvl}: ${kind}</span>
            <span class="badge ${m.status}">${m.status}</span>
          </div>
        </div>
        <div class="metrics">
          <span>Entropy H: <span class="metric-val">${m.entropy.toFixed(3)}</span></span>
          <span>Word-Rep: <span class="metric-val">${m.word_repeat_pct.toFixed(1)}%</span></span>
          <span>Char-Rep: <span class="metric-val">${m.char_repeat_pct.toFixed(1)}%</span></span>
        </div>
        <div class="text-box">${esc(v.level_texts[lvl])}</div>
      </div>
    `;
  }).join("");
}

async function runWmtDomainGen() {
  if (!WMT_META || !WMT_META.domain_available) return;
  const seed = Number(document.getElementById("wmt-gen-seed").value);
  const temperature = Number(document.getElementById("wmt-gen-temp").value);
  document.getElementById("wmt-gen-status").textContent = "Sampling 4 WMT14 Stage 2 generators...";
  lastWmtGen = await api("/api/wmt14/generate", { seed, temperature });
  document.getElementById("wmt-gen-status").textContent = `Generated in ${lastWmtGen.elapsed_ms} ms (seed=${seed}, T=${temperature.toFixed(2)})`;
  if (wmtDomainMode === "gen") renderWmtGenLevel(Number(document.getElementById("wmt-gen-slider").value));
}

function renderWmtTables() {
  if (!WMT_META) return;
  document.getElementById("wmt-bench-table").innerHTML =
    `<thead><tr><th>WMT14 Variant</th><th>S1 Acc</th><th>S2 Acc</th><th>Flip@0.05</th><th>Gen. PPL</th><th>H</th><th>Word-Rep</th><th>Char-Rep</th><th>Note</th></tr></thead><tbody>` +
    WMT_META.full_table.map(r => {
      const style = r.group === "collapse" ? ' style="color:var(--red)"' : "";
      return `<tr class="${r.group === "baseline" ? "highlight-row" : ""}"${style}><td>${esc(r.variant)}</td><td>${r.s1_acc}</td><td>${r.s2_acc}</td><td>${r.flip}</td><td><strong>${r.gen_ppl}</strong></td><td>${r.entropy}</td><td>${r.word_rep}</td><td>${r.char_rep}</td><td>${esc(r.note)}</td></tr>`;
    }).join("") +
    `</tbody>`;

  const t1 = WMT_META.tier1_n300 || [];
  if (t1.length) {
    document.getElementById("wmt-tier1-table").innerHTML =
      `<thead><tr><th>Level</th><th>Size</th><th>1-NN MSE</th><th>OMP s=1</th><th>OMP s=2</th><th>OMP s=4</th><th>1-NN Util</th><th>s=4 Util</th></tr></thead><tbody>` +
      t1.map(r => `<tr><td>L${r.level_idx}</td><td>${r.level_len}</td><td>${r.rel_mse_1nn.toFixed(3)}</td><td>${r.rel_mse_s1.toFixed(3)}</td><td>${r.rel_mse_s2.toFixed(3)}</td><td><strong style="color:var(--accent)">${r.rel_mse_s4.toFixed(3)}</strong></td><td>${r.util_1nn.toFixed(1)}%</td><td>${r.util_s4.toFixed(1)}%</td></tr>`).join("") +
      `</tbody>`;
  }
}

async function initWmt14() {
  WMT_META = await api("/api/wmt14/meta");
  const sel = document.getElementById("wmt-preset");
  sel.innerHTML = WMT_META.presets.map((p, i) => `<option value="${i}">${esc(p.title)}</option>`).join("");
  const applyPreset = idx => {
    const p = WMT_META.presets[idx];
    if (!p) return;
    document.getElementById("wmt-german").value = p.german;
    document.getElementById("wmt-ref").value = p.english;
    document.getElementById("wmt-domain-text").value = p.english;
  };
  applyPreset(0);
  sel.addEventListener("change", () => {
    applyPreset(Number(sel.value));
    if (WMT_META.official_loaded) runWmt14Translate();
    if (wmtDomainMode === "rec") runWmtDomainRec();
    else if (wmtDomainMode === "pert") runWmtDomainPert();
  });

  document.getElementById("wmt-temp").addEventListener("input", e => {
    document.getElementById("wmt-temp-lbl").textContent = Number(e.target.value).toFixed(2);
  });
  document.getElementById("wmt-translate-btn").addEventListener("click", () => {
    wmtTrTriggered = true;
    runWmt14Translate();
  });
  document.getElementById("wmt-tr-slider").addEventListener("input", e => renderWmtTranslateLevel(Number(e.target.value)));
  document.getElementById("wmt-tr-play").addEventListener("click", () => {
    if (wmtTrAnimTimer) { clearInterval(wmtTrAnimTimer); wmtTrAnimTimer = null; return; }
    let l = 0;
    const slider = document.getElementById("wmt-tr-slider");
    slider.value = 0; renderWmtTranslateLevel(0);
    wmtTrAnimTimer = setInterval(() => {
      l += 1;
      if (l > 10) { clearInterval(wmtTrAnimTimer); wmtTrAnimTimer = null; return; }
      slider.value = l; renderWmtTranslateLevel(l);
    }, 320);
  });

  document.getElementById("wmt-mode-rec").addEventListener("click", () => setWmtDomainMode("rec"));
  document.getElementById("wmt-mode-pert").addEventListener("click", () => setWmtDomainMode("pert"));
  document.getElementById("wmt-mode-gen").addEventListener("click", () => setWmtDomainMode("gen"));
  document.getElementById("wmt-rec-run").addEventListener("click", runWmtDomainRec);
  document.getElementById("wmt-rec-slider").addEventListener("input", e => renderWmtRecLevel(Number(e.target.value)));
  document.getElementById("wmt-pert-eps").addEventListener("input", e => {
    document.getElementById("wmt-pert-eps-lbl").textContent = Number(e.target.value).toFixed(2);
  });
  document.getElementById("wmt-pert-run").addEventListener("click", runWmtDomainPert);
  document.getElementById("wmt-gen-temp").addEventListener("input", e => {
    document.getElementById("wmt-gen-temp-lbl").textContent = Number(e.target.value).toFixed(2);
  });
  document.getElementById("wmt-gen-run").addEventListener("click", runWmtDomainGen);
  document.getElementById("wmt-gen-random").addEventListener("click", () => {
    document.getElementById("wmt-gen-seed").value = Math.floor(Math.random() * 10000);
    runWmtDomainGen();
  });
  document.getElementById("wmt-gen-slider").addEventListener("input", e => renderWmtGenLevel(Number(e.target.value)));

  if (!WMT_META.official_available) {
    document.getElementById("wmt-off-badge").textContent = "Checkpoints missing";
    document.getElementById("wmt-off-badge").className = "badge collapse";
  }
  renderWmtTables();
  if (WMT_META.domain_available) {
    await runWmtDomainRec();
  }
}
init();
</script>
</body>
</html>
"""


def make_handler(
    runtime: DemoRuntime,
    xsum_runtime: XSumRuntime,
    ts_large_runtime: LargeTSRuntime,
    wmt14_runtime: WMT14Runtime,
):
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, fmt: str, *args: Any) -> None:
            return

        def _send_json(self, obj: Any, status: int = HTTPStatus.OK) -> None:
            raw = json.dumps(obj).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

        def _read_json(self) -> dict[str, Any]:
            n = int(self.headers.get("Content-Length", "0"))
            raw = self.rfile.read(n) if n > 0 else b"{}"
            return json.loads(raw.decode("utf-8"))

        def do_GET(self) -> None:
            path = urlparse(self.path).path
            if path == "/" or path == "/index.html":
                raw = HTML_PAGE.encode("utf-8")
                self.send_response(HTTPStatus.OK)
                self.send_header("Content-Type", "text/html; charset=utf-8")
                self.send_header("Content-Length", str(len(raw)))
                self.end_headers()
                self.wfile.write(raw)
            elif path == "/api/meta":
                self._send_json(runtime.metadata())
            elif path == "/api/xsum/meta":
                self._send_json(xsum_runtime.metadata())
            elif path == "/api/ts_large/meta":
                self._send_json(ts_large_runtime.metadata())
            elif path == "/api/wmt14/meta":
                self._send_json(wmt14_runtime.metadata())
            else:
                self._send_json({"error": "not found"}, HTTPStatus.NOT_FOUND)

        def do_POST(self) -> None:
            path = urlparse(self.path).path
            try:
                body = self._read_json()
                if path == "/api/reconstruct":
                    self._send_json(runtime.reconstruct(str(body.get("text", ""))))
                elif path == "/api/perturb":
                    self._send_json(
                        runtime.perturb(
                            str(body.get("text", "")),
                            float(body.get("eps", 0.05)),
                            int(body.get("seed", 0)),
                            str(body.get("mode", "cascaded")),
                        )
                    )
                elif path == "/api/generate":
                    self._send_json(
                        runtime.generate(
                            int(body.get("seed", 42)),
                            float(body.get("temperature", 1.0)),
                        )
                    )
                elif path == "/api/xsum/summarize":
                    self._send_json(
                        xsum_runtime.summarize(
                            str(body.get("article", "")),
                            reference=str(body.get("reference", "")),
                            temperature=float(body.get("temperature", 0.0)),
                            top_p=float(body.get("top_p", 0.9)),
                            seed=int(body.get("seed", 42)),
                        )
                    )
                elif path == "/api/ts_large/generate":
                    self._send_json(
                        ts_large_runtime.generate(
                            seed=int(body.get("seed", 42)),
                            temperature=float(body.get("temperature", 0.85)),
                            top_p=float(body.get("top_p", 0.9)),
                        )
                    )
                elif path == "/api/wmt14/translate":
                    self._send_json(
                        wmt14_runtime.translate(
                            str(body.get("german", "")),
                            reference=str(body.get("reference", "")),
                            temperature=float(body.get("temperature", 1.0)),
                            top_k=int(body.get("top_k", 1)),
                            soft_decisions=bool(body.get("soft_decisions", True)),
                            seed=int(body.get("seed", 42)),
                            run_omp_probe=bool(body.get("run_omp_probe", True)),
                        )
                    )
                elif path == "/api/wmt14/reconstruct":
                    self._send_json(wmt14_runtime.domain_reconstruct(str(body.get("text", ""))))
                elif path == "/api/wmt14/perturb":
                    self._send_json(
                        wmt14_runtime.domain_perturb(
                            str(body.get("text", "")),
                            float(body.get("eps", 0.05)),
                            int(body.get("seed", 0)),
                            str(body.get("mode", "cascaded")),
                        )
                    )
                elif path == "/api/wmt14/generate":
                    self._send_json(
                        wmt14_runtime.domain_generate(
                            int(body.get("seed", 42)),
                            float(body.get("temperature", 1.0)),
                        )
                    )
                else:
                    self._send_json({"error": "not found"}, HTTPStatus.NOT_FOUND)
            except Exception as exc:
                self._send_json({"error": str(exc)}, HTTPStatus.INTERNAL_SERVER_ERROR)

    return Handler


def main() -> None:
    parser = argparse.ArgumentParser(description="Interactive NCM Sparse Coding Playground")
    parser.add_argument("--ckpt-dir", type=Path, default=Path(DEFAULT_SCRATCH))
    parser.add_argument("--xsum-dir", type=Path, default=ROOT / "artifacts" / "xsum_exp")
    parser.add_argument("--ts-large-dir", type=Path, default=ROOT / "artifacts" / "ts_large")
    parser.add_argument("--wmt14-dir", type=Path, default=ROOT / "artifacts" / "wmt14")
    parser.add_argument("--wmt14-data-dir", type=Path, default=ROOT / "data" / "wmt14")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8765)
    args = parser.parse_args()

    t0 = time.perf_counter()
    print(f"Loading 4 TinyStories Stage 1 + 4 Stage 2 checkpoints from {args.ckpt_dir}...", flush=True)
    runtime = DemoRuntime(args.ckpt_dir)
    print(f"Loading Large XSum checkpoints from {args.xsum_dir}...", flush=True)
    xsum_runtime = XSumRuntime(args.xsum_dir)
    print(f"Loading Large TinyStories checkpoints from {args.ts_large_dir}...", flush=True)
    ts_large_runtime = LargeTSRuntime(args.ts_large_dir)
    print(f"Loading WMT14 Domain Lab + configuring Official 264M Translator from {args.wmt14_dir}...", flush=True)
    wmt14_runtime = WMT14Runtime(args.ckpt_dir, args.wmt14_dir, args.wmt14_data_dir)
    print(
        f"Ready in {time.perf_counter() - t0:.2f}s "
        f"(XSum={'ON on ' + xsum_runtime.device_name if xsum_runtime.available else 'OFF'}, "
        f"TS-Large={'ON on ' + ts_large_runtime.device_name if ts_large_runtime.available else 'OFF'}, "
        f"WMT14-Domain={'ON (' + str(len(wmt14_runtime.active_domain_specs)) + ' models)' if wmt14_runtime.domain_available else 'OFF'}, "
        f"WMT14-Official={'LAZY on ' + wmt14_runtime.official_device_name if wmt14_runtime.official_available else 'OFF'}). "
        f"Open http://{args.host}:{args.port}",
        flush=True,
    )

    server = ThreadingHTTPServer(
        (args.host, args.port),
        make_handler(runtime, xsum_runtime, ts_large_runtime, wmt14_runtime),
    )
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
