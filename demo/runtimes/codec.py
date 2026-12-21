from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F
from omegaconf import OmegaConf

from demo.variants.codec import (
    RESULT_POINTS,
    SEED_REPLICATION,
    VARIANT_SPECS,
)
from demo.variants.wmt14 import (
    WMT14_FULL_TABLE,
)
from models.common import Block, LayerNorm, precompute_rope_cos_sin
from models.vqvae import VQVAE
from tokenization.bpe_tokenizer import BPETokenizer

from .common import (
    CODEBOOK_V,
    CONTEXT_LEN,
    N_EMBD,
    N_HEAD,
    N_LAYER,
    ROOT,
    _sample_from_logits,
    _text_metrics,
)


class _Cfg:
    def __init__(self, **kw: Any):
        self.__dict__.update(kw)


class _BaseToyGenerator(nn.Module):
    """Shared block-diagonal RoPE transformer backbone for 12-level Stage 2 generators."""

    def __init__(self, vqvae_embed_dim: int, levels: list[int], sparsity: int, V: int):
        super().__init__()
        self.levels = levels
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


class MinimalGenerator(_BaseToyGenerator):
    def __init__(self, vqvae_embed_dim: int, levels: list[int], is_idx: bool, sparsity: int, V: int):
        super().__init__(vqvae_embed_dim, levels, sparsity, V)
        self.is_idx = is_idx
        if is_idx:
            self.heads = nn.ModuleList([nn.Linear(N_EMBD, V) for _ in levels])
        else:
            self.support_heads = nn.ModuleList(
                [nn.ModuleList([nn.Linear(N_EMBD, V) for _ in range(sparsity)]) for _ in levels]
            )
            self.alpha_heads = nn.ModuleList([nn.Linear(N_EMBD, sparsity) for _ in levels])


class HybridGenerator(_BaseToyGenerator):
    def __init__(self, vqvae_embed_dim: int, levels: list[int], level_kinds: list[str], sparsity: int, V: int):
        super().__init__(vqvae_embed_dim, levels, sparsity, V)
        self.level_kinds = level_kinds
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


class SmallCodecLabRuntime:
    """Reusable CPU runtime for 12-level Stage 1 + Stage 2 codec experiments.

    Used identically by both the TinyStories toy lab (Tabs 1-3) and the WMT14
    native-vocab domain-transfer lab (Tab 7 Part B). Degrades gracefully
    (`available=False`) if checkpoints or tokenizer files are missing.
    """

    def __init__(
        self,
        tok_dir: Path,
        ckpt_dir: Path,
        specs: list[dict[str, Any]],
        presets: list[dict[str, Any]],
    ):
        self.tok_dir = tok_dir
        self.ckpt_dir = ckpt_dir
        self.specs = specs
        self.presets = presets
        self.available = False
        self.pre_tok: BPETokenizer | None = None
        self.special_ids: set[int] = {0, 1}
        self.models: dict[str, dict[str, Any]] = {}
        self.active_specs: list[dict[str, Any]] = []

        tok_cfg_path = tok_dir / "config.yaml"
        if tok_cfg_path.exists():
            try:
                cfg = OmegaConf.load(tok_cfg_path).tokenizer.pre_tokenizer
                cfg.vocab_file_path = str(tok_dir / cfg.vocab_file_path)
                cfg.merges_file_path = str(tok_dir / cfg.merges_file_path)
                self.pre_tok = BPETokenizer.from_config(cfg)
                self.special_ids = {
                    i for i in (self.pre_tok.eos_token_id, self.pre_tok.pad_token_id) if i is not None
                }
            except Exception:
                self.pre_tok = None

        if self.pre_tok is None:
            return

        for spec in specs:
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
            self.active_specs.append(spec)

        self.available = len(self.active_specs) > 0

    def _encode_text(self, text: str) -> tuple[torch.Tensor, int]:
        assert self.pre_tok is not None
        raw_ids = self.pre_tok.encode(text)[:CONTEXT_LEN]
        real_len = len(raw_ids)
        padded = raw_ids + [self.pre_tok.pad_token_id] * (CONTEXT_LEN - real_len)
        return torch.tensor([padded], dtype=torch.long), real_len

    def _token_pieces(self, ids: list[int]) -> list[str]:
        assert self.pre_tok is not None
        return [self.pre_tok.decode([t], skip_special_tokens=False) for t in ids]

    @torch.no_grad()
    def _quantize_single_level(
        self,
        model_entry: dict[str, Any],
        z_rest: torch.Tensor,
        z_hat_prev: torch.Tensor,
        i: int,
    ) -> tuple[torch.Tensor, list[int], str]:
        s1 = model_entry["s1"]
        vq = s1.vq
        kind = model_entry["spec"]["kind"]
        levels = model_entry["levels"]
        level = levels[i]
        L = levels[-1]
        num_levels = len(levels)

        if kind == "rvq":
            flat_in = vq._down_for_quant(z_rest, i, level) if i != num_levels - 1 else z_rest
            cond = vq._align_cond(z_hat_prev, i, level)
            flat_in = vq._itad_forward(flat_in, cond, i)
            emb_i = vq.embeddings[i]
            idx = torch.argmin(vq._distances(flat_in.reshape(-1, s1.embed_dim), emb_i.weight, i), dim=1).view(1, level)
            q_blc = vq._itad_inverse(emb_i(idx), cond, i)
            quantized = vq._up_to_full(q_blc, i, L) if i != num_levels - 1 else q_blc
            quantized = vq._apply_quant_resi(quantized, i)
            return quantized, idx[0].tolist(), "ema"
        if kind == "omp":
            flat_in = vq._downsample(z_rest, level) if i != num_levels - 1 else z_rest
            u_hat, support, _ = vq.quantizers[i](flat_in)
            quantized = vq._upsample(u_hat, L) if i != num_levels - 1 else u_hat
            quantized = vq._apply_quant_resi(quantized, i)
            return quantized, support[0, :, 0].tolist(), "omp"

        flat_in = vq._downsample(z_rest, level) if i != num_levels - 1 else z_rest
        unit = vq.units[i]
        if vq.kinds[i] == "ema":
            q_blc, idx = unit(flat_in, training=False)
            codes = idx[0].tolist()
            lvl_kind = "ema"
        else:
            q_blc, support, _ = unit(flat_in)
            codes = support[0, :, 0].tolist()
            lvl_kind = "omp-signed" if unit.signed else "omp"
        quantized = vq._upsample(q_blc, L) if i != num_levels - 1 else q_blc
        quantized = vq._apply_quant_resi(quantized, i)
        return quantized, codes, lvl_kind

    @torch.no_grad()
    def _encode_level_by_level(self, model_entry: dict[str, Any], z: torch.Tensor):
        z_rest = z.float().clone()
        z_hat = torch.zeros_like(z_rest)
        codes_per_level: list[list[int]] = []
        z_hats: list[torch.Tensor] = []
        z_rests: list[torch.Tensor] = []
        level_kinds: list[str] = []

        for i in range(len(model_entry["levels"])):
            z_rests.append(z_rest.clone())
            quantized, codes, lvl_kind = self._quantize_single_level(model_entry, z_rest, z_hat, i)
            codes_per_level.append(codes)
            level_kinds.append(lvl_kind)
            z_hat = z_hat + quantized
            z_rest = z_rest - quantized
            z_hats.append(z_hat.clone())

        return codes_per_level, z_hats, z_rests, level_kinds

    @torch.no_grad()
    def reconstruct(self, text: str) -> dict[str, Any]:
        if not self.available or self.pre_tok is None:
            raise RuntimeError(f"Checkpoints are not loaded from {self.ckpt_dir}.")
        t0 = time.perf_counter()
        x, real_len = self._encode_text(text)
        target_ids = x[0, :real_len].tolist()
        target_pieces = self._token_pieces(target_ids)

        variants_out = []
        for spec in self.active_specs:
            entry = self.models[spec["id"]]
            s1 = entry["s1"]
            z = s1.encode_z(x)
            sig_power = float(z.pow(2).mean().item()) + 1e-12
            _, z_hats, _, level_kinds = self._encode_level_by_level(entry, z)

            trajectory = []
            for lvl_idx, zh in enumerate(z_hats):
                pred_ids = s1.decoder(zh).argmax(-1)[0, :real_len].tolist()
                matches = [a == b for a, b in zip(target_ids, pred_ids)]
                acc = sum(matches) / max(real_len, 1) if real_len > 0 else 0.0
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
                "levels": entry["levels"],
                "final_acc": final["acc"],
                "final_rel_mse": final["rel_mse"],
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
    def perturb(self, text: str, eps: float, seed: int, mode: str) -> dict[str, Any]:
        if not self.available or self.pre_tok is None:
            raise RuntimeError(f"Checkpoints are not loaded from {self.ckpt_dir}.")
        t0 = time.perf_counter()
        x, real_len = self._encode_text(text)
        target_ids = x[0, :real_len].tolist()
        eps = float(max(0.0, min(eps, 0.5)))
        mode = "isolated" if mode == "isolated" else "cascaded"

        variants_out = []
        for spec in self.active_specs:
            entry = self.models[spec["id"]]
            s1 = entry["s1"]
            levels = entry["levels"]
            z = s1.encode_z(x)
            z_std = float(z.std().item())

            clean_codes, clean_zhats, clean_zrests, level_kinds = self._encode_level_by_level(entry, z)

            rng = torch.Generator().manual_seed(int(seed))
            noise = torch.randn(z.shape, generator=rng, dtype=z.dtype) * (eps * z_std)

            if mode == "cascaded":
                noisy_codes, noisy_zhats, _, _ = self._encode_level_by_level(entry, z + noise)
                final_noisy_zhat = noisy_zhats[-1]
            else:
                # Perturb each level's clean residual independently and accumulate the
                # resulting isolated quantized contributions into final_noisy_zhat.
                noisy_codes = []
                final_noisy_zhat = torch.zeros_like(clean_zhats[-1])
                for i in range(len(levels)):
                    zr = clean_zrests[i]
                    zr_std = float(zr.std().item())
                    n_i = torch.randn(zr.shape, generator=rng, dtype=zr.dtype) * (eps * zr_std)
                    z_hat_prev = clean_zhats[i - 1] if i > 0 else torch.zeros_like(zr)
                    quant_noisy, codes_noisy, _ = self._quantize_single_level(entry, zr + n_i, z_hat_prev, i)
                    noisy_codes.append(codes_noisy)
                    final_noisy_zhat = final_noisy_zhat + quant_noisy

            per_level_flips = []
            flip_rates = []
            for c_clean, c_noisy in zip(clean_codes, noisy_codes):
                flips = [1 if a != b else 0 for a, b in zip(c_clean, c_noisy)]
                per_level_flips.append(flips)
                flip_rates.append(round(sum(flips) / max(len(flips), 1) * 100.0, 1))

            clean_pred = s1.decoder(clean_zhats[-1]).argmax(-1)[0, :real_len].tolist()
            noisy_pred = s1.decoder(final_noisy_zhat).argmax(-1)[0, :real_len].tolist()
            clean_acc = sum(a == b for a, b in zip(target_ids, clean_pred)) / max(real_len, 1) if real_len > 0 else 0.0
            noisy_acc = sum(a == b for a, b in zip(target_ids, noisy_pred)) / max(real_len, 1) if real_len > 0 else 0.0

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
        if not self.available or self.pre_tok is None:
            raise RuntimeError(f"Checkpoints are not loaded from {self.ckpt_dir}.")
        t0 = time.perf_counter()
        temperature = float(max(0.0, min(temperature, 2.0)))

        variants_out = []
        for spec in self.active_specs:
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
            final_ids: list[int] = []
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
                    nxt = vq._downsample(z_hat, levels[level_idx + 1])
                    x_so_far = torch.cat([x_so_far, nxt], dim=1)

                tok_ids = s1.decoder(z_hat).argmax(-1)[0].tolist()
                level_texts.append(self.pre_tok.decode(tok_ids, skip_special_tokens=True))
                final_ids = tok_ids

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
                "metrics": _text_metrics(final_text, final_ids, special_ids=self.special_ids),
            })

        return {
            "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 1),
            "seed": int(seed),
            "temperature": temperature,
            "variants": variants_out,
        }


class DemoRuntime(SmallCodecLabRuntime):
    """TinyStories 4-model toy lab (Tabs 1-4)."""

    def __init__(self, ckpt_dir: Path):
        presets = self._load_presets(ckpt_dir)
        super().__init__(ROOT / "artifacts" / "tinystories", ckpt_dir, VARIANT_SPECS, presets)
        self.flip_data = self._load_flip_json(ckpt_dir)

    @staticmethod
    def _load_presets(ckpt_dir: Path) -> list[dict[str, str]]:
        presets: list[dict[str, str]] = []
        val_path = ckpt_dir / "ts_val_0.json"
        if val_path.exists():
            try:
                rows = json.loads(val_path.read_text()).get("rows", [])
                for i in [0, 3, 7, 12, 19, 25]:
                    if i < len(rows):
                        txt = rows[i]["row"]["text"].strip().replace("\n", " ")
                        presets.append({"title": f"TinyStories Val #{i}", "text": txt[:520]})
            except Exception:
                pass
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

    @staticmethod
    def _load_flip_json(ckpt_dir: Path) -> dict[str, Any] | None:
        p = ckpt_dir / "diag_flip_hybrid_signed_results.json"
        if p.exists():
            try:
                return json.loads(p.read_text())
            except Exception:
                return None
        return None

    def metadata(self) -> dict[str, Any]:
        return {
            "available": self.available,
            "variants": self.active_specs,
            "presets": self.presets,
            "results": RESULT_POINTS,
            "seed_replication": SEED_REPLICATION,
            "wmt14_results": WMT14_FULL_TABLE,
            "flip_data": self.flip_data,
        }
