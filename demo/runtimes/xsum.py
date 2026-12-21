from __future__ import annotations

import json
import math
import time
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F
from omegaconf import OmegaConf

from demo.variants.xsum import (
    PARETO_FRONTIER_POINTS,
    PHASE3_XSUM_SUMMARY_TABLE,
    XSUM_VARIANT_SPECS,
)
from models.common import apply_rotary_emb

from . import official
from .common import (
    _MPS_LOCK,
    ROOT,
    _collapse_adjacent_tokens,
    _pick_demo_device,
    _pick_penalized_tokens,
    logger,
)

try:
    from rouge_score import rouge_scorer
    from transformers import GPT2Model

    from sncm.generators.multi_atom import (
        MultiAtomXSumGenerator,
    )
    from sncm.generators.multi_atom import (
        get_normalized_dicts as get_track_a_dicts,
    )
    from sncm.generators.xsum import (
        EOS_ID as XSUM_EOS_ID,
    )
    from sncm.generators.xsum import (
        LEVELS as XSUM_LEVELS,
    )
    from sncm.generators.xsum import (
        PAD_ID as XSUM_PAD_ID,
    )
    from sncm.generators.xsum import (
        PREFIX_LEN as XSUM_PREFIX_LEN,
    )
    from sncm.generators.xsum import (
        S1_CODEBOOK_V as XSUM_CODEBOOK_V,
    )
    from sncm.generators.xsum import (
        S2_N_EMBD as XSUM_S2_N_EMBD,
    )
    from sncm.generators.xsum import (
        S2_N_HEAD as XSUM_S2_N_HEAD,
    )
    from sncm.generators.xsum import (
        S2_N_LAYER as XSUM_S2_N_LAYER,
    )
    from sncm.generators.xsum import (
        SUMMARY_LEN as XSUM_SUMMARY_LEN,
    )
    from sncm.generators.xsum import (
        XSumNextConceptGenerator,
        decode_summary_ids,
    )
    from sncm.generators.xsum import (
        encode_prefix_with_gpt2 as encode_xsum_prefix,
    )
    from sncm.generators.xsum import (
        get_tokenizer as get_xsum_tokenizer,
    )
    from sncm.generators.xsum import (
        load_stage1_checkpoint as load_xsum_s1,
    )
    from sncm.generators.xsum import (
        pick_device as pick_xsum_device,
    )
    from sncm.generators.xsum import (
        sample_logits as sample_xsum_logits,
    )
    from sncm.generators.xsum import (
        text_health_metrics as xsum_text_health,
    )
    from sncm.generators.xsum import (
        vq_step_z_hat as xsum_vq_step_z_hat,
    )
    _XSUM_DEPS_OK = True
except ImportError as error:
    logger.warning("XSUM unavailable (%s)", error)
    _XSUM_DEPS_OK = False

try:
    from sncm.generators.xsum_v2 import (
        XSumV2Generator,
    )
    from sncm.generators.xsum_v2 import (
        _sample_omp_v2 as xsum_v2_sample_omp,
    )
    from sncm.generators.xsum_v2 import (
        _vq_step_from_emb as xsum_v2_vq_step_from_emb,
    )
    from sncm.generators.xsum_v2 import (
        build_stage1_model as build_xsum_v2_s1,
    )
    _XSUM_V2_DEPS_OK = True
except ImportError as error:
    logger.warning("XSUM_V2 unavailable (%s)", error)
    _XSUM_V2_DEPS_OK = False


class XSumRuntime:
    """Thread-safe runtime for Large XSum conditional summarization (Tab 5).

    Loads both standard XSum checkpoints (`artifacts/xsum_exp/`) and Track A
    multi-atom s=2 coupled checkpoints (`artifacts/track_a_omp_s2/`).
    """

    def __init__(
        self,
        xsum_dir: Path,
        track_a_dir: Path | None = None,
        showcase_12l_dir: Path | None = None,
        official_dir: Path | None = None,
    ):
        self.xsum_dir = xsum_dir
        self.track_a_dir = track_a_dir if track_a_dir is not None else (xsum_dir.parent / "track_a_omp_s2")
        self.showcase_12l_dir = showcase_12l_dir if showcase_12l_dir is not None else (xsum_dir.parent / "showcase_12l")
        self.showcase_12l_v2_goldilocks_dir = xsum_dir.parent / "showcase_12l_v2_goldilocks"
        self.official_dir = official_dir if official_dir is not None else (xsum_dir.parent / "xsum")
        self.available = False
        self.device_name = "cpu"
        self.variants: dict[str, dict[str, Any]] = {}
        self.presets: list[dict[str, Any]] = []
        self.benchmarks: dict[str, Any] = {}
        self.active_specs: list[dict[str, Any]] = []
        self.scorer = rouge_scorer.RougeScorer(["rouge1", "rouge2", "rougeL"], use_stemmer=True) if _XSUM_DEPS_OK else None

        self.official_available = (
            official.available
            and (self.official_dir / "generator.pt").exists()
            and (self.official_dir / "tokenizer.pt").exists()
            and (ROOT / "configs" / "eval" / "xsum.yaml").exists()
        )
        self.official_loaded = False
        self.official_device_name = str(_pick_demo_device())
        self._official_cfg: Any = None
        self._official_codec: Any = None
        self._official_model: Any = None
        self._official_pre: Any = None
        self._official_device: Any = None
        self._official_picker: Any = None
        self._official_omp_cache: dict[tuple[int, int], Any] = {}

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

        if not _XSUM_DEPS_OK:
            return

        def _resolve_dir(src: str) -> Path:
            if src == "track_a":
                return self.track_a_dir
            if src == "showcase_12l":
                return self.showcase_12l_dir
            if src == "showcase_12l_v2_goldilocks":
                return self.showcase_12l_v2_goldilocks_dir
            return self.xsum_dir

        def _s1_dir_for(spec: dict[str, Any]) -> Path:
            return _resolve_dir(str(spec.get("s1_source", spec.get("source", "xsum"))))

        def _s2_dir_for(spec: dict[str, Any]) -> Path:
            return _resolve_dir(str(spec.get("s2_source", spec.get("source", "xsum"))))

        available_specs = [
            spec for spec in XSUM_VARIANT_SPECS
            if (not spec.get("is_v2", False) or _XSUM_V2_DEPS_OK)
            and (_s1_dir_for(spec) / spec["s1_file"]).exists()
            and (_s2_dir_for(spec) / spec["s2_file"]).exists()
        ]
        if not available_specs:
            return
        self.active_specs = available_specs

        self.device = pick_xsum_device()
        self.device_name = str(self.device)
        self.tok = get_xsum_tokenizer()
        self.gpt2 = GPT2Model.from_pretrained("gpt2", local_files_only=True).to(self.device).eval()
        for p in self.gpt2.parameters():
            p.requires_grad_(False)

        s1_cache: dict[str, Any] = {}
        for spec in self.active_specs:
            vid = spec["id"]
            s1_dir = _s1_dir_for(spec)
            s2_dir = _s2_dir_for(spec)
            s1_key = str(s1_dir / spec["s1_file"])
            is_v2 = bool(spec.get("is_v2", False))
            if s1_key not in s1_cache:
                if is_v2:
                    ck1 = torch.load(s1_key, map_location="cpu", weights_only=False)
                    s1_m, _, _, _ = build_xsum_v2_s1(
                        str(ck1.get("variant", "k6_s2_v1k")),
                        coherence_thresh=float(ck1.get("coherence_thresh", 0.60)),
                    )
                    s1_m.load_state_dict(ck1["state_dict"])
                    s1_m = s1_m.to(self.device).eval()
                    for p in s1_m.parameters():
                        p.requires_grad_(False)
                    s1_cache[s1_key] = s1_m
                else:
                    s1_cache[s1_key], _ = load_xsum_s1(s1_key, self.device)
            s1 = s1_cache[s1_key]
            s2_ckpt = torch.load(s2_dir / spec["s2_file"], map_location="cpu", weights_only=False)
            is_track_a = bool(spec.get("is_track_a", spec.get("source") == "track_a"))
            if is_v2:
                gen = XSumV2Generator(
                    vqvae_embed_dim=s1.embed_dim,
                    levels=s2_ckpt["levels"],
                    level_kinds=s2_ckpt["level_kinds"],
                    codebook_vs=s2_ckpt["codebook_vs"],
                    sparsity=int(s2_ckpt.get("sparsity", 2)),
                    head_mode=str(s2_ckpt.get("head_mode", "shared_coupled")),
                    prefix_len=int(s2_ckpt.get("prefix_len", XSUM_PREFIX_LEN)),
                    n_embd=int(s2_ckpt.get("n_embd", 768)),
                    n_layer=int(s2_ckpt.get("n_layer", 12)),
                    n_head=int(s2_ckpt.get("n_head", 12)),
                    dropout=0.0,
                )
            elif is_track_a:
                gen = MultiAtomXSumGenerator(
                    vqvae_embed_dim=s1.embed_dim,
                    levels=s2_ckpt["levels"],
                    level_kinds=s2_ckpt["level_kinds"],
                    codebook_v=s2_ckpt.get("codebook_v", XSUM_CODEBOOK_V),
                    sparsity=int(s2_ckpt.get("sparsity", 2)),
                    head_mode=str(s2_ckpt.get("head_mode", "coupled")),
                    prefix_len=int(s2_ckpt.get("prefix_len", XSUM_PREFIX_LEN)),
                    n_embd=int(s2_ckpt.get("n_embd", XSUM_S2_N_EMBD)),
                    n_layer=int(s2_ckpt.get("n_layer", XSUM_S2_N_LAYER)),
                    n_head=int(s2_ckpt.get("n_head", XSUM_S2_N_HEAD)),
                    dropout=0.0,
                )
            else:
                gen = XSumNextConceptGenerator(
                    vqvae_embed_dim=int(s2_ckpt.get("vqvae_embed_dim", s1.embed_dim)),
                    levels=s2_ckpt["levels"],
                    level_kinds=s2_ckpt["level_kinds"],
                    codebook_v=s2_ckpt["codebook_v"],
                    prefix_len=int(s2_ckpt.get("prefix_len", XSUM_PREFIX_LEN)),
                    n_embd=int(s2_ckpt.get("n_embd", XSUM_S2_N_EMBD)),
                    n_layer=int(s2_ckpt.get("n_layer", XSUM_S2_N_LAYER)),
                    n_head=int(s2_ckpt.get("n_head", XSUM_S2_N_HEAD)),
                    dropout=0.0,
                )
            gen.load_state_dict(s2_ckpt["state_dict"])
            gen.to(self.device).eval()
            for p in gen.parameters():
                p.requires_grad_(False)
            self.variants[vid] = {
                "spec": spec,
                "is_track_a": is_track_a,
                "is_v2": is_v2,
                "s1": s1,
                "s2": gen,
                "levels": list(s2_ckpt["levels"]),
                "level_kinds": list(s2_ckpt["level_kinds"]),
                "sparsity": int(s2_ckpt.get("sparsity", 1)),
                "coherence_thresh": float(s2_ckpt.get("coherence_thresh", 0.60 if is_v2 else 1.0)),
                "clamp_nonneg": bool(s2_ckpt.get("clamp_nonneg", is_v2)),
                "dicts_norm": get_track_a_dicts(s1.vq) if is_track_a else None,
            }

            s1_m_path = s1_dir / spec["s1_metrics_file"]
            s2_r_path = s2_dir / spec["s2_results_file"]
            s1_raw = json.loads(s1_m_path.read_text()) if s1_m_path.exists() else {}
            s1_m = s1_raw.get("final", s1_raw.get("final_val", {}))
            s2_r = json.loads(s2_r_path.read_text()) if s2_r_path.exists() else {}
            self.benchmarks[vid] = {
                "stage1": s1_m,
                "greedy": s2_r.get("final_greedy", {}),
                "sampled": s2_r.get("final_sampled", {}),
            }

        self.available = True

    def metadata(self) -> dict[str, Any]:
        return {
            "available": self.available,
            "official_available": self.official_available,
            "official_loaded": self.official_loaded,
            "official_device": self.official_device_name,
            "device": self.device_name,
            "levels": list(XSUM_LEVELS) if _XSUM_DEPS_OK else [],
            "variants": self.active_specs if self.active_specs else XSUM_VARIANT_SPECS,
            "benchmarks": self.benchmarks,
            "phase3_table": PHASE3_XSUM_SUMMARY_TABLE,
            "pareto_points": PARETO_FRONTIER_POINTS,
            "presets": self.presets,
        }

    @staticmethod
    def _sync_device(dev: torch.device) -> None:
        if dev.type == "mps":
            torch.mps.synchronize()
        elif dev.type == "cuda":
            torch.cuda.synchronize()

    def _ensure_official_loaded(self) -> float:
        if self.official_loaded:
            return 0.0
        if not self.official_available:
            raise RuntimeError("Official Stanford XSum checkpoints are not available in artifacts/xsum/.")
        t0 = time.perf_counter()
        cfg = OmegaConf.load(ROOT / "configs" / "eval" / "xsum.yaml")
        cfg.tokenizer.vqvae.checkpoint_path = str(self.official_dir / "tokenizer.pt")
        dev = _pick_demo_device()
        tok = official.VQVAETokenizer.from_config(cfg.tokenizer)
        codec = tok.vqvae.to(dev).eval()
        for p in codec.parameters():
            p.requires_grad_(False)
        model = official.NextConceptTransformer(vqvae_local=codec, config=cfg.model).to(dev).eval()
        ckpt = torch.load(self.official_dir / "generator.pt", map_location="cpu", weights_only=True)
        model.load_state_dict(ckpt["model"], strict=True)
        for p in model.parameters():
            p.requires_grad_(False)

        gen_cfg = cfg.generation
        allowance = ckpt.get("inference", {}).get("token_unigram")
        allowance = allowance.double() if allowance is not None else None
        freq = float(gen_cfg.get("frequency_penalty", 2.0))
        deficit = float(gen_cfg.get("frequency_deficit", 1.0))
        adj_raw = gen_cfg.get("adjacency_penalty", "5,4,0.5")
        adj = [float(v) for v in str(adj_raw).split(",")] if adj_raw else None

        self._official_cfg = cfg
        self._official_codec = codec
        self._official_model = model
        self._official_pre = tok.pre_tokenizer
        self._official_device = dev
        self._official_picker = official.make_token_picker(freq, deficit, adj, allowance)
        self.official_device_name = str(dev)
        self.official_loaded = True
        return round((time.perf_counter() - t0) * 1000.0, 1)

    @torch.no_grad()
    def _run_official_omp_probe(self, target_text: str) -> dict[str, Any]:
        """Compare frozen 1-NN vs. drop-in 4-Atom Cholesky-OMP on Stanford's official 60.6M XSum VQ-VAE."""
        codec = self._official_codec
        vq = codec.vq
        pre = self._official_pre
        dev = self._official_device
        eos_id = pre.eos_token_id
        pad_id = pre.pad_token_id
        ctx_len = int(self._official_cfg.tokenizer.vqvae.context_length)
        levels = [int(lv) for lv in vq.levels]
        num_levels = len(levels)
        L = levels[-1]

        raw_ids = pre.encode(target_text.strip())[:ctx_len]
        real_len = len(raw_ids)
        if real_len == 0:
            return {"levels": [], "mean_rel_mse_1nn": 0.0, "mean_rel_mse_s4": 0.0, "mse_drop_pct": 0.0}
        padded = raw_ids + [pad_id] * (ctx_len - real_len)
        x_tok = torch.tensor([padded], dtype=torch.long, device=dev)
        z = codec.encode_z(x_tok).float()

        for i in range(num_levels):
            emb_w = vq.embeddings[i].weight.float()
            V_i, C = emb_w.shape
            if (i, 4) not in self._official_omp_cache:
                D_norm = F.normalize(emb_w, p=2, dim=-1)
                omp = official.BatchedCholeskyOMP(num_atoms=V_i, dim=C, sparsity=4, eps=1e-4, signed=False).to(dev)
                omp.dictionary.data.copy_(D_norm)
                omp.eval()
                self._official_omp_cache[(i, 4)] = omp

        def _dec(ids_list: list[int]) -> str:
            return pre.decode([t for t in ids_list if t not in (eos_id, pad_id)], skip_special_tokens=True)

        z_rest = z.clone()
        z_hat_1nn = torch.zeros_like(z)
        z_rest_s4 = z.clone()
        z_hat_s4 = torch.zeros_like(z)
        per_level = []
        cum_ms_1nn = 0.0
        cum_ms_s4 = 0.0
        cum_positions = 0

        for i, level in enumerate(levels):
            emb_w = vq.embeddings[i].weight.float()
            _, C = emb_w.shape
            cum_positions += level

            self._sync_device(dev)
            t_nn = time.perf_counter()
            flat_in = vq._down_for_quant(z_rest, i, level) if i != num_levels - 1 else z_rest
            cond = vq._align_cond(z_hat_1nn, i, level)
            flat_in_itad = vq._itad_forward(flat_in, cond, i)
            u_flat = flat_in_itad.reshape(-1, C)
            dists = vq._distances(u_flat, emb_w, i)
            idx_1nn = torch.argmin(dists, dim=1)
            q_1nn = emb_w[idx_1nn]
            q_blc = vq._itad_inverse(q_1nn.view(1, level, C), cond, i)
            quant_1nn = vq._up_to_full(q_blc, i, L) if i != num_levels - 1 else q_blc
            quant_1nn = vq._apply_quant_resi(quant_1nn, i)
            z_hat_1nn = z_hat_1nn + quant_1nn
            z_rest = z_rest - quant_1nn
            self._sync_device(dev)
            ms_1nn = (time.perf_counter() - t_nn) * 1000.0
            cum_ms_1nn += ms_1nn

            self._sync_device(dev)
            t_s4 = time.perf_counter()
            flat_s4 = vq._down_for_quant(z_rest_s4, i, level) if i != num_levels - 1 else z_rest_s4
            cond_s4 = vq._align_cond(z_hat_s4, i, level)
            flat_s4_itad = vq._itad_forward(flat_s4, cond_s4, i)
            u_hat_s4_casc, _, _ = self._official_omp_cache[(i, 4)](flat_s4_itad)
            q_s4_blc = vq._itad_inverse(u_hat_s4_casc, cond_s4, i)
            quant_s4 = vq._up_to_full(q_s4_blc, i, L) if i != num_levels - 1 else q_s4_blc
            quant_s4 = vq._apply_quant_resi(quant_s4, i)
            z_hat_s4 = z_hat_s4 + quant_s4
            z_rest_s4 = z_rest_s4 - quant_s4
            self._sync_device(dev)
            ms_s4 = (time.perf_counter() - t_s4) * 1000.0
            cum_ms_s4 += ms_s4

            u_norm_sq = (u_flat ** 2).mean().clamp(min=1e-12)
            rel_1nn = float(((u_flat - q_1nn) ** 2).mean() / u_norm_sq)
            u_hat_s4_shared, _, _ = self._official_omp_cache[(i, 4)](flat_in_itad)
            rel_s4 = float(((u_flat - u_hat_s4_shared.reshape(-1, C)) ** 2).mean() / u_norm_sq)

            pred_1nn_lvl = codec.decoder(z_hat_1nn).argmax(-1)[0, :real_len].tolist()
            pred_s4_lvl = codec.decoder(z_hat_s4).argmax(-1)[0, :real_len].tolist()
            acc_1nn_lvl = sum(a == b for a, b in zip(raw_ids, pred_1nn_lvl)) / max(real_len, 1)
            acc_s4_lvl = sum(a == b for a, b in zip(raw_ids, pred_s4_lvl)) / max(real_len, 1)

            per_level.append({
                "level_idx": i,
                "level_len": int(level),
                "cum_positions": int(cum_positions),
                "rel_mse_1nn": round(rel_1nn, 4),
                "rel_mse_s4": round(rel_s4, 4),
                "drop_s4_pct": round((1.0 - rel_s4 / max(rel_1nn, 1e-8)) * 100.0, 1),
                "acc_1nn_pct": round(acc_1nn_lvl * 100.0, 1),
                "acc_s4_pct": round(acc_s4_lvl * 100.0, 1),
                "ms_1nn": round(ms_1nn, 2),
                "ms_s4": round(ms_s4, 2),
                "cum_ms_1nn": round(cum_ms_1nn, 1),
                "cum_ms_s4": round(cum_ms_s4, 1),
                "text_1nn": _dec(pred_1nn_lvl),
                "text_s4": _dec(pred_s4_lvl),
            })

        mean_1nn = sum(r["rel_mse_1nn"] for r in per_level) / len(per_level)
        mean_s4 = sum(r["rel_mse_s4"] for r in per_level) / len(per_level)
        idx_100_1nn = next((i for i, r in enumerate(per_level) if r["acc_1nn_pct"] >= 99.9), num_levels - 1)
        idx_100_s4 = next((i for i, r in enumerate(per_level) if r["acc_s4_pct"] >= 99.9), num_levels - 1)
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
            "first_100_1nn": idx_100_1nn,
            "first_100_s4": idx_100_s4,
            "elapsed_1nn_ms": per_level[idx_100_1nn]["cum_ms_1nn"],
            "elapsed_s4_ms": per_level[idx_100_s4]["cum_ms_s4"],
            "total_1nn_ms": per_level[-1]["cum_ms_1nn"],
            "total_s4_ms": per_level[-1]["cum_ms_s4"],
            "positions_1nn": per_level[idx_100_1nn]["cum_positions"],
            "positions_s4": per_level[idx_100_s4]["cum_positions"],
            "total_positions": int(cum_positions),
        }

    @torch.inference_mode()
    def summarize_official(
        self,
        article: str,
        reference: str = "",
        temperature: float = 1.0,
        soft_decisions: bool = True,
        seed: int = 42,
        run_omp_probe: bool = True,
    ) -> dict[str, Any]:
        if not article.strip():
            raise ValueError("Article text must not be empty.")
        with _MPS_LOCK:
            first_load_ms = self._ensure_official_loaded()
            pre = self._official_pre
            codec = self._official_codec
            model = self._official_model
            dev = self._official_device
            self._sync_device(dev)
            t0 = time.perf_counter()

            pad_id = pre.pad_token_id
            eos_id = pre.eos_token_id
            prefix_len = int(self._official_cfg.model.prefix_len)
            levels = [int(lv) for lv in codec.vq.levels]

            src_ids = pre.encode(article.strip())[:prefix_len]
            n_doc_tokens = len(src_ids)
            if n_doc_tokens == 0:
                raise ValueError("Article encoded to zero tokens.")
            padded = src_ids + [pad_id] * (prefix_len - n_doc_tokens)
            prefix = torch.tensor([padded], dtype=torch.long, device=dev)

            torch.manual_seed(int(seed))
            temperature = float(max(0.0, min(temperature, 1.5)))
            soft = bool(soft_decisions)
            _, latents = model.generate(
                None,
                prefix,
                temperature=temperature,
                top_k=1,
                top_p=0.0,
                cfg_scale=0.0,
                cfg_null_eos=eos_id,
                soft_decisions=soft,
                soft_temperature=max(0.05, temperature) if soft else 1.0,
                use_kv_cache=True,
                return_latent=True,
                return_trajectory=True,
            )

            level_texts: list[str] = []
            for lvl_i in range(len(levels)):
                logits = codec.decoder(latents[:, lvl_i])
                if lvl_i == len(levels) - 1 and self._official_picker is not None:
                    out_ids = self._official_picker(logits.cpu())[0].tolist()
                else:
                    out_ids = logits.argmax(-1)[0].tolist()
                if eos_id in out_ids:
                    out_ids = out_ids[: out_ids.index(eos_id)]
                txt = pre.decode([t for t in out_ids if t not in (eos_id, pad_id)], skip_special_tokens=True)
                level_texts.append(txt)

            final_text = level_texts[-1]
            ref_clean = reference.strip()
            rouge = None
            level_rouges: list[float | None] = [None] * len(level_texts)
            if ref_clean and self.scorer is not None:
                sc_final = self.scorer.score(ref_clean, final_text)
                rouge = {
                    "rouge1": round(sc_final["rouge1"].fmeasure * 100.0, 2),
                    "rouge2": round(sc_final["rouge2"].fmeasure * 100.0, 2),
                    "rougeL": round(sc_final["rougeL"].fmeasure * 100.0, 2),
                }
                level_rouges = [
                    round(self.scorer.score(ref_clean, lt)["rouge1"].fmeasure * 100.0, 1)
                    for lt in level_texts
                ]

            self._sync_device(dev)
            elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 1)

            probe = None
            if run_omp_probe:
                probe_target = final_text or ref_clean
                probe = self._run_official_omp_probe(probe_target)

            return {
                "elapsed_ms": elapsed_ms,
                "first_load_ms": first_load_ms,
                "device": self.official_device_name,
                "n_doc_tokens": n_doc_tokens,
                "levels": levels,
                "level_texts": level_texts,
                "level_rouges": level_rouges,
                "summary": final_text,
                "rouge": rouge,
                "soft_decisions": soft,
                "temperature": temperature,
                "omp_probe": probe,
            }

    def _encode_article(self, article: str) -> tuple[torch.Tensor, int]:
        ids = self.tok.encode(article.strip(), add_special_tokens=False)[:XSUM_PREFIX_LEN]
        n_tok = len(ids)
        if n_tok < XSUM_PREFIX_LEN:
            ids = ids + [XSUM_PAD_ID] * (XSUM_PREFIX_LEN - n_tok)
        return torch.tensor([ids], dtype=torch.long), n_tok

    @staticmethod
    def _pool_activation_grid(x_LD: torch.Tensor, n_bins: int = 24) -> list[list[float]]:
        """Downsample a (L, D) activation tensor into (L, n_bins) normalized to [-1, 1]."""
        xf = x_LD.detach().float().cpu()
        L, D = xf.shape
        bins = max(1, min(n_bins, D))
        # Adaptive average pool across feature dimension D -> bins
        pooled = F.adaptive_avg_pool1d(xf.unsqueeze(1), bins).squeeze(1)
        scale = float(pooled.std().item())
        if scale < 1e-6:
            scale = 1.0
        normed = torch.tanh(pooled / (1.8 * scale))
        return [[round(float(v), 3) for v in row] for row in normed.tolist()]

    @torch.no_grad()
    def _trace_single_level_hidden_and_attn(
        self,
        gen: Any,
        h_prefix: torch.Tensor,
        x_level: torch.Tensor,
        level_idx: int,
        pad_mask: torch.Tensor,
        n_doc_tokens: int,
    ) -> tuple[torch.Tensor, list[float], torch.Tensor]:
        """Run one Stage 2 level while recording per-layer norms and real cross-attention."""
        P = gen.prefix_len
        lv = gen.levels[level_idx]
        lv_emb = gen.wle.weight[level_idx].view(1, 1, -1)
        h_cur = gen.wte(x_level) + lv_emb
        h = torch.cat([h_prefix, h_cur], dim=1)

        mask = torch.zeros(1, 1, P + lv, P + lv, dtype=h.dtype, device=h.device)
        mask[:, :, :P, P:] = float("-inf")
        if pad_mask is not None:
            if hasattr(gen, "_prefix_pad_bias"):
                mask = mask + gen._prefix_pad_bias(pad_mask, P + lv, mask.dtype, h.device)
            elif hasattr(gen, "_build_mask"):
                mask = gen._build_mask(mask, pad_mask, P + lv)

        cos = getattr(gen, f"rope_cos_gen_{level_idx}", None)
        if cos is None:
            cos = getattr(gen, f"rope_cos_lvl_{level_idx}")
        sin = getattr(gen, f"rope_sin_gen_{level_idx}", None)
        if sin is None:
            sin = getattr(gen, f"rope_sin_lvl_{level_idx}")

        layer_energies: list[float] = []
        attn_accum: torch.Tensor | None = None
        n_attn = 0
        n_blocks = len(gen.blocks)
        n_valid = max(1, min(int(n_doc_tokens), P))

        for bi, blk in enumerate(gen.blocks):
            if bi >= n_blocks - 2:
                # Extract exact multi-head cross-attention from target queries -> BBC prefix keys
                x_ln = blk.ln_1(h)
                attn_mod = blk.attn
                B, T, C = x_ln.shape
                hd = C // attn_mod.n_head
                q, k, _ = attn_mod.c_attn(x_ln).split(
                    [attn_mod.n_embd, attn_mod._kv_dim, attn_mod._kv_dim], dim=2
                )
                q = q.view(B, T, attn_mod.n_head, hd).transpose(1, 2)
                k = k.view(B, T, attn_mod.n_kv_head, hd).transpose(1, 2)
                if attn_mod.n_kv_head != attn_mod.n_head:
                    k = k.repeat_interleave(attn_mod.n_head // attn_mod.n_kv_head, dim=1)
                if attn_mod.use_qk_norm:
                    q = attn_mod.q_norm(q)
                    k = attn_mod.k_norm(k)
                q = apply_rotary_emb(q, cos[:T], sin[:T])
                k = apply_rotary_emb(k, cos[:T], sin[:T])
                scores = torch.matmul(
                    q[:, :, P:, :].float(),
                    k[:, :, :n_valid, :].float().transpose(-2, -1),
                ) / math.sqrt(hd)
                probs = F.softmax(scores, dim=-1).mean(dim=1)[0]  # (lv, n_valid)
                attn_accum = probs if attn_accum is None else (attn_accum + probs)
                n_attn += 1

            h = blk(h, attn_mask=mask, rope_cos_sin=(cos, sin))
            layer_energies.append(round(float(h[0, P:, :].float().norm(dim=-1).mean().item()), 3))

        h_out = gen.ln_f(h)[:, P:, :]
        cross_attn = (attn_accum / float(max(n_attn, 1))).detach().cpu()
        return h_out, layer_energies, cross_attn

    @torch.no_grad()
    def _generate_track_a_stages(
        self,
        entry: dict[str, Any],
        prefix_ctx: torch.Tensor,
        pad_mask: torch.Tensor,
        temperature: float,
        top_p: float,
        seed: int,
        tail_temperature: float | None = None,
    ) -> list[torch.Tensor]:
        gen = entry["s2"]
        s1 = entry["s1"]
        B = prefix_ctx.shape[0]
        h_prefix = gen.ctx_ln(gen.ctx_proj(prefix_ctx))
        g_cpu = torch.Generator(device=self.device if self.device.type != "mps" else "cpu")
        g_cpu.manual_seed(int(seed))

        z_hat = torch.zeros(B, XSUM_SUMMARY_LEN, s1.embed_dim, device=self.device)
        cur_in = gen.l0_query.expand(B, -1, -1)
        stage_ids: list[torch.Tensor] = []
        use_amp = self.device.type in ("mps", "cuda")

        for li in range(len(gen.levels)):
            with torch.autocast(device_type=self.device.type, dtype=torch.bfloat16, enabled=use_amp):
                h_out = gen.forward_single_level_hidden(h_prefix, cur_in, li, prefix_pad_mask=pad_mask)
            h_out = h_out.float()
            if gen.level_kinds[li] == "omp":
                sup, alp = gen.level_heads[li].sample_level(
                    h_out,
                    entry["dicts_norm"][li],
                    temperature=temperature,
                    top_p=top_p,
                    generator=g_cpu,
                    coherence_thresh=entry["coherence_thresh"],
                    clamp_nonneg=entry["clamp_nonneg"],
                    tail_temperature=tail_temperature,
                )
                pred = (sup, alp)
            else:
                logits = gen.level_heads[li](h_out)
                if temperature > 0.0 and self.device.type == "mps":
                    pred = sample_xsum_logits(logits.cpu(), temperature=temperature, top_p=top_p, generator=g_cpu).to(self.device)
                else:
                    pred = sample_xsum_logits(logits, temperature=temperature, top_p=top_p, generator=g_cpu)

            z_hat, next_in = xsum_vq_step_z_hat(s1.vq, z_hat, li, pred)
            dec_logits = s1.decoder(z_hat)
            if li == len(gen.levels) - 1:
                stage_ids.append(
                    _pick_penalized_tokens(
                        dec_logits,
                        frequency=0.25,
                        adjacency=(3.5, 4, 0.5),
                        ignore_ids=(XSUM_EOS_ID, XSUM_PAD_ID),
                    )
                )
            else:
                stage_ids.append(dec_logits.argmax(dim=-1).cpu())
            if next_in is not None:
                cur_in = next_in
        return stage_ids

    @torch.no_grad()
    def _generate_ema_stages(
        self,
        entry: dict[str, Any],
        prefix_ctx: torch.Tensor,
        pad_mask: torch.Tensor,
        temperature: float,
        top_p: float,
        seed: int,
    ) -> list[torch.Tensor]:
        gen = entry["s2"]
        s1 = entry["s1"]
        B = prefix_ctx.shape[0]
        h_prefix = gen.ctx_ln(gen.ctx_proj(prefix_ctx))
        g_cpu = torch.Generator(device=self.device if self.device.type != "mps" else "cpu")
        g_cpu.manual_seed(int(seed))

        z_hat = torch.zeros(B, XSUM_SUMMARY_LEN, s1.embed_dim, device=self.device)
        cur_in = gen.l0_query.expand(B, -1, -1)
        stage_ids: list[torch.Tensor] = []
        use_amp = self.device.type in ("mps", "cuda")

        for li in range(len(gen.levels)):
            with torch.autocast(device_type=self.device.type, dtype=torch.bfloat16, enabled=use_amp):
                out_li = gen.forward_single_level(h_prefix, cur_in, li, prefix_pad_mask=pad_mask)
            if gen.level_kinds[li] == "omp":
                logits, alpha = out_li
                if temperature > 0.0 and self.device.type == "mps":
                    idx_pred = sample_xsum_logits(logits.cpu(), temperature=temperature, top_p=top_p, generator=g_cpu).to(self.device)
                else:
                    idx_pred = sample_xsum_logits(logits, temperature=temperature, top_p=top_p, generator=g_cpu)
                pred = (idx_pred.unsqueeze(-1), alpha)
            else:
                logits = out_li
                if temperature > 0.0 and self.device.type == "mps":
                    pred = sample_xsum_logits(logits.cpu(), temperature=temperature, top_p=top_p, generator=g_cpu).to(self.device)
                else:
                    pred = sample_xsum_logits(logits, temperature=temperature, top_p=top_p, generator=g_cpu)

            z_hat, next_in = xsum_vq_step_z_hat(s1.vq, z_hat, li, pred)
            dec_logits = s1.decoder(z_hat)
            if li == len(gen.levels) - 1:
                stage_ids.append(
                    _pick_penalized_tokens(
                        dec_logits,
                        frequency=0.25,
                        adjacency=(3.5, 4, 0.5),
                        ignore_ids=(XSUM_EOS_ID, XSUM_PAD_ID),
                    )
                )
            else:
                stage_ids.append(dec_logits.argmax(dim=-1).cpu())
            if next_in is not None:
                cur_in = next_in
        return stage_ids

    @torch.no_grad()
    def _generate_v2_stages(
        self,
        entry: dict[str, Any],
        prefix_ctx: torch.Tensor,
        pad_mask: torch.Tensor,
        temperature: float,
        top_p: float,
        seed: int,
        tail_temperature: float | None = None,
    ) -> list[torch.Tensor]:
        """Soft-expectation coarse-to-fine decode + CTC collapse for 12L Goldilocks SNCM v2."""
        gen = entry["s2"]
        s1 = entry["s1"]
        B = prefix_ctx.shape[0]
        h_prefix = gen.encode_prefix(prefix_ctx)
        z_hat = torch.zeros(B, XSUM_SUMMARY_LEN, s1.embed_dim, device=self.device)
        cur_in = gen.l0_query.expand(B, -1, -1)
        stage_ids: list[torch.Tensor] = []
        use_amp = self.device.type in ("mps", "cuda")
        # Verified Goldilocks operating point: soft Te=0.70 / To=0.50 in default Greedy mode;
        # scale smoothly if user selects a custom temperature.
        soft_te = 0.70 if temperature <= 0.0 else max(0.35, min(float(temperature), 1.0))
        soft_to = 0.50 if tail_temperature is None or tail_temperature <= 0.0 else max(0.25, min(float(tail_temperature), 0.9))
        coh = float(entry.get("coherence_thresh", 0.60))

        for li in range(len(gen.levels)):
            with torch.autocast(device_type=self.device.type, dtype=torch.bfloat16, enabled=use_amp):
                h_out = gen.forward_single_level_hidden(h_prefix, cur_in, li, prefix_pad_mask=pad_mask)
            h_out_f = h_out.float()
            if gen.level_kinds[li] == "omp":
                res, is_emb = xsum_v2_sample_omp(
                    gen.level_heads[li],
                    h_out_f,
                    None,
                    entry["dicts_norm"][li],
                    soft_omp=True,
                    soft_temp=soft_to,
                    coherence_thresh=coh,
                    cfg_scale=0.0,
                )
                z_hat, next_in = (
                    xsum_v2_vq_step_from_emb(s1.vq, z_hat, li, res)
                    if is_emb
                    else xsum_vq_step_z_hat(s1.vq, z_hat, li, res)
                )
            else:
                logits = gen.level_heads[li](h_out_f).float()
                probs = (logits / soft_te).softmax(dim=-1)
                q_blc = probs @ s1.vq.units[li].embedding.weight.float()
                z_hat, next_in = xsum_v2_vq_step_from_emb(s1.vq, z_hat, li, q_blc)

            dec_logits = s1.decoder(z_hat)
            raw_ids = dec_logits.argmax(dim=-1).cpu()
            if li == len(gen.levels) - 1:
                collapsed = _collapse_adjacent_tokens(raw_ids[0], eos_id=XSUM_EOS_ID, pad_id=XSUM_PAD_ID)
                stage_ids.append(torch.tensor([collapsed], dtype=torch.long))
            else:
                stage_ids.append(raw_ids)
            if next_in is not None:
                cur_in = next_in
        return stage_ids

    @torch.no_grad()
    def summarize(
        self,
        article: str,
        reference: str = "",
        temperature: float = 0.0,
        tail_temperature: float | None = None,
        top_p: float = 0.9,
        seed: int = 42,
    ) -> dict[str, Any]:
        if not self.available:
            raise RuntimeError("XSum checkpoints are not loaded.")
        if not article.strip():
            raise ValueError("Article text must not be empty.")
        t0 = time.perf_counter()
        temperature = float(max(0.0, min(temperature, 1.5)))
        if tail_temperature is not None:
            tail_temperature = float(max(0.0, min(tail_temperature, 1.5)))
        top_p = float(max(0.1, min(top_p, 1.0)))
        prefix_ids, n_doc_tokens = self._encode_article(article)

        variants_out = []
        with _MPS_LOCK:
            prefix_ctx, pad_mask = encode_xsum_prefix(self.gpt2, prefix_ids.long().to(self.device), self.device)
            for spec in self.active_specs:
                entry = self.variants[spec["id"]]
                tv0 = time.perf_counter()
                if entry.get("is_v2", False):
                    stage_tensors = self._generate_v2_stages(
                        entry,
                        prefix_ctx,
                        pad_mask,
                        temperature,
                        top_p,
                        int(seed),
                        tail_temperature=tail_temperature,
                    )
                elif entry["is_track_a"]:
                    stage_tensors = self._generate_track_a_stages(
                        entry,
                        prefix_ctx,
                        pad_mask,
                        temperature,
                        top_p,
                        int(seed),
                        tail_temperature=tail_temperature,
                    )
                else:
                    stage_tensors = self._generate_ema_stages(
                        entry,
                        prefix_ctx,
                        pad_mask,
                        temperature,
                        top_p,
                        int(seed),
                    )
                if self.device.type == "mps":
                    torch.mps.synchronize()
                var_ms = round((time.perf_counter() - tv0) * 1000.0, 1)
                stage_texts = [decode_summary_ids(self.tok, t[0]) for t in stage_tensors]
                final_text = stage_texts[-1]
                health = xsum_text_health([final_text])
                ref_clean = reference.strip()
                rouge = None
                stage_metrics = []
                for st in stage_texts:
                    st_health = xsum_text_health([st])
                    m: dict[str, Any] = {
                        "repeat_pct": round(st_health["word_repeat_rate"] * 100.0, 1),
                    }
                    if ref_clean:
                        sc_st = self.scorer.score(ref_clean, st)
                        m["rouge1"] = round(sc_st["rouge1"].fmeasure * 100.0, 1)
                        m["rouge2"] = round(sc_st["rouge2"].fmeasure * 100.0, 1)
                        m["rougeL"] = round(sc_st["rougeL"].fmeasure * 100.0, 1)
                    else:
                        m["rouge1"] = None
                        m["rouge2"] = None
                        m["rougeL"] = None
                    stage_metrics.append(m)
                if ref_clean:
                    sc = self.scorer.score(ref_clean, final_text)
                    rouge = {
                        "rouge1": round(sc["rouge1"].fmeasure * 100.0, 2),
                        "rouge2": round(sc["rouge2"].fmeasure * 100.0, 2),
                        "rougeL": round(sc["rougeL"].fmeasure * 100.0, 2),
                    }
                s_tag = f"omp-s{entry['sparsity']}" if entry["sparsity"] > 1 else "omp-signed"
                variants_out.append({
                    "id": spec["id"],
                    "label": spec["label"],
                    "short": spec["short"],
                    "color": spec["color"],
                    "levels": entry["levels"],
                    "sparsity": entry["sparsity"],
                    "elapsed_ms": var_ms,
                    "level_kinds": [
                        s_tag if k == "omp" else "ema" for k in entry["level_kinds"]
                    ],
                    "stage_texts": stage_texts,
                    "stage_metrics": stage_metrics,
                    "summary": final_text,
                    "rouge": rouge,
                    "health": health,
                })

        return {
            "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 1),
            "device": self.device_name,
            "n_doc_tokens": n_doc_tokens,
            "temperature": temperature,
            "tail_temperature": tail_temperature,
            "top_p": top_p,
            "seed": int(seed),
            "variants": variants_out,
        }

    @torch.no_grad()
    def xray(
        self,
        article: str,
        reference: str = "",
        variant: str = "s4_k5_coupled_s0",
        temperature: float = 0.7,
        tail_temperature: float | None = 0.0,
        top_p: float = 0.9,
        seed: int = 42,
    ) -> dict[str, Any]:
        """Full neural X-ray of a BBC article summarization pass for /live.

        Captures real Stage 2 cross-attention over BBC tokens, intermediate hidden
        layer activations (h_out), cumulative latent canvas (z_hat), per-token
        multi-atom OMP decompositions (atoms, alphas, s x s Gram matrix, residual
        decay), and a synchronized K=9 EMA baseline race trace.
        """
        if not self.available:
            raise RuntimeError("XSum checkpoints are not loaded.")
        if not article.strip():
            raise ValueError("Article text must not be empty.")
        if variant not in self.variants:
            # Fall back to first available Track A variant if default missing
            track_a_ids = [k for k, v in self.variants.items() if v["is_track_a"]]
            if not track_a_ids:
                raise ValueError(f"Unknown variant: {variant!r}")
            variant = track_a_ids[0]

        t0 = time.perf_counter()
        temperature = float(max(0.0, min(temperature, 1.5)))
        if tail_temperature is not None:
            tail_temperature = float(max(0.0, min(tail_temperature, 1.5)))
        top_p = float(max(0.1, min(top_p, 1.0)))

        prefix_ids, n_doc_tokens = self._encode_article(article)
        raw_doc_ids = prefix_ids[0, :n_doc_tokens].tolist()
        doc_tokens = [{"i": i, "text": self.tok.decode([tid])} for i, tid in enumerate(raw_doc_ids)]

        entry = self.variants[variant]
        gen = entry["s2"]
        s1 = entry["s1"]
        use_amp = self.device.type in ("mps", "cuda")

        with _MPS_LOCK:
            t_gpt0 = time.perf_counter()
            prefix_ctx, pad_mask = encode_xsum_prefix(self.gpt2, prefix_ids.long().to(self.device), self.device)
            if self.device.type == "mps":
                torch.mps.synchronize()
            gpt2_ms = round((time.perf_counter() - t_gpt0) * 1000.0, 2)

            # ---- Hero OMP model detailed trace ----
            h_prefix = gen.ctx_ln(gen.ctx_proj(prefix_ctx))
            g_cpu = torch.Generator(device=self.device if self.device.type != "mps" else "cpu")
            g_cpu.manual_seed(int(seed))

            z_hat = torch.zeros(1, XSUM_SUMMARY_LEN, s1.embed_dim, device=self.device)
            cur_in = gen.l0_query.expand(1, -1, -1)
            prev_tok_ids: list[int] | None = None
            hero_steps: list[dict[str, Any]] = []
            cum_ms = 0.0
            final_tok_ids: list[int] = []

            for li in range(len(gen.levels)):
                kind = gen.level_kinds[li]
                omp_info = None
                ema_codes = None
                raw_omp_tensors = None

                # Time pure neural inference (apples-to-apples with K=9 EMA baseline)
                ts0 = time.perf_counter()
                with torch.autocast(device_type=self.device.type, dtype=torch.bfloat16, enabled=use_amp):
                    h_out = gen.forward_single_level_hidden(h_prefix, cur_in, li, prefix_pad_mask=pad_mask)
                h_out = h_out.float()

                is_v2_entry = bool(entry.get("is_v2", False))
                z_prev = z_hat.clone()
                if is_v2_entry:
                    soft_te = 0.70 if temperature <= 0.0 else max(0.35, min(float(temperature), 1.0))
                    soft_to = 0.50 if tail_temperature is None or tail_temperature <= 0.0 else max(0.25, min(float(tail_temperature), 0.9))
                    if kind == "omp":
                        D_norm = entry["dicts_norm"][li]
                        res, is_emb = xsum_v2_sample_omp(
                            gen.level_heads[li],
                            h_out,
                            None,
                            D_norm,
                            soft_omp=True,
                            soft_temp=soft_to,
                            coherence_thresh=float(entry.get("coherence_thresh", 0.60)),
                            cfg_scale=0.0,
                        )
                        z_hat, next_in = (
                            xsum_v2_vq_step_from_emb(s1.vq, z_hat, li, res)
                            if is_emb
                            else xsum_vq_step_z_hat(s1.vq, z_hat, li, res)
                        )
                        sup_vis, alp_vis = gen.level_heads[li].sample_level(
                            h_out,
                            D_norm,
                            temperature=0.0,
                            coherence_thresh=float(entry.get("coherence_thresh", 0.60)),
                            clamp_nonneg=True,
                        )
                        raw_omp_tensors = (sup_vis, alp_vis, D_norm)
                    else:
                        logits = gen.level_heads[li](h_out).float()
                        probs = (logits / soft_te).softmax(dim=-1)
                        q_blc = probs @ s1.vq.units[li].embedding.weight.float()
                        z_hat, next_in = xsum_v2_vq_step_from_emb(s1.vq, z_hat, li, q_blc)
                        pred = logits.argmax(dim=-1)
                elif kind == "omp" and entry["is_track_a"]:
                    D_norm = entry["dicts_norm"][li]
                    sup, alp = gen.level_heads[li].sample_level(
                        h_out,
                        D_norm,
                        temperature=temperature,
                        top_p=top_p,
                        generator=g_cpu,
                        coherence_thresh=entry["coherence_thresh"],
                        clamp_nonneg=entry["clamp_nonneg"],
                        tail_temperature=tail_temperature,
                    )
                    pred = (sup, alp)
                    raw_omp_tensors = (sup, alp, D_norm)
                    z_hat, next_in = xsum_vq_step_z_hat(s1.vq, z_hat, li, pred)
                elif kind == "omp":
                    logits, alpha_pred = gen.level_heads[li](h_out)
                    idx = sample_xsum_logits(
                        logits.cpu() if (temperature > 0.0 and self.device.type == "mps") else logits,
                        temperature=temperature,
                        top_p=top_p,
                        generator=g_cpu,
                    ).to(self.device)
                    pred = (idx.unsqueeze(-1), alpha_pred.float().clamp_min(0.0))
                    z_hat, next_in = xsum_vq_step_z_hat(s1.vq, z_hat, li, pred)
                else:
                    logits = gen.level_heads[li](h_out)
                    if temperature > 0.0 and self.device.type == "mps":
                        pred = sample_xsum_logits(logits.cpu(), temperature=temperature, top_p=top_p, generator=g_cpu).to(self.device)
                    else:
                        pred = sample_xsum_logits(logits, temperature=temperature, top_p=top_p, generator=g_cpu)
                    z_hat, next_in = xsum_vq_step_z_hat(s1.vq, z_hat, li, pred)

                raw_tok_ids = s1.decoder(z_hat).argmax(dim=-1)[0].cpu().tolist()
                if is_v2_entry and li == len(gen.levels) - 1:
                    tok_ids_t = _collapse_adjacent_tokens(raw_tok_ids, eos_id=XSUM_EOS_ID, pad_id=XSUM_PAD_ID)
                else:
                    tok_ids_t = raw_tok_ids
                if self.device.type == "mps":
                    torch.mps.synchronize()
                step_ms = round((time.perf_counter() - ts0) * 1000.0, 2)
                cum_ms = round(cum_ms + step_ms, 2)

                # Extract X-Ray telemetry outside the neural latency timer
                with torch.autocast(device_type=self.device.type, dtype=torch.bfloat16, enabled=use_amp):
                    _, layer_energies, cross_attn = self._trace_single_level_hidden_and_attn(
                        gen, h_prefix, cur_in, li, pad_mask, n_doc_tokens
                    )
                z_delta = (z_hat - z_prev)[0].float().norm(dim=-1).cpu()
                if kind == "ema":
                    ema_codes = [int(x) for x in pred[0].detach().cpu().tolist()]
                if raw_omp_tensors is not None:
                    sup, alp, D_norm = raw_omp_tensors
                    sup_cpu = sup[0].detach().cpu()
                    alp_cpu = alp[0].detach().float().cpu()
                    D_cpu = D_norm.detach().float().cpu()
                    s_dim = int(sup_cpu.shape[-1])
                    positions = []
                    max_offdiag = 0.0
                    neg_alpha_count = int((alp_cpu < 0).sum().item())
                    for p in range(sup_cpu.shape[0]):
                        a_ids = sup_cpu[p]
                        a_vals = alp_cpu[p]
                        vecs = D_cpu[a_ids]
                        gram_m = torch.matmul(vecs, vecs.t()).abs()
                        if s_dim > 1:
                            off = gram_m.clone()
                            off.fill_diagonal_(0.0)
                            max_offdiag = max(max_offdiag, float(off.max().item()))
                        weighted = vecs * a_vals.unsqueeze(-1)
                        total_vec = weighted.sum(dim=0)
                        total_norm = float(total_vec.norm().item()) + 1e-8
                        cum_frac = []
                        running = torch.zeros_like(total_vec)
                        for slot_i in range(s_dim):
                            running = running + weighted[slot_i]
                            rem = float((total_vec - running).norm().item()) / total_norm
                            cum_frac.append(round(max(0.0, min(1.0, 1.0 - rem)), 3))
                        positions.append({
                            "atoms": [int(x) for x in a_ids.tolist()],
                            "alphas": [round(float(x), 3) for x in a_vals.tolist()],
                            "gram": [[round(float(v), 3) for v in row] for row in gram_m.tolist()],
                            "cum_fit": cum_frac,
                        })
                    omp_info = {
                        "sparsity": s_dim,
                        "mean_alpha_per_slot": [round(float(v), 3) for v in alp_cpu.mean(dim=0).tolist()],
                        "max_gram_offdiag": round(max_offdiag, 3),
                        "neg_alpha_count": neg_alpha_count,
                        "positions": positions,
                    }

                # Decode individual tokens cleanly up to EOS/PAD
                tok_texts = []
                stopped = False
                for tid in tok_ids_t:
                    if tid in (XSUM_EOS_ID, XSUM_PAD_ID):
                        stopped = True
                    tok_texts.append("" if stopped else self.tok.decode([tid]))
                changed = [
                    True if prev_tok_ids is None else (tok_ids_t[i] != prev_tok_ids[i])
                    for i in range(len(tok_ids_t))
                ]
                prev_tok_ids = tok_ids_t
                final_tok_ids = tok_ids_t

                # Aggregate BBC cross-attention across this level's queries (normalized 0..1)
                level_doc_attn = cross_attn.mean(dim=0)  # (n_doc_tokens,)
                a_max = float(level_doc_attn.max().item()) + 1e-8
                doc_attn_norm = [round(float(v) / a_max, 3) for v in level_doc_attn.tolist()]

                # Per-summary-token top-12 BBC cross-attention for interactive word hover on final level
                token_doc_attn = None
                if li == len(gen.levels) - 1:
                    k_top = min(14, cross_attn.shape[1])
                    top_vals, top_idx = torch.topk(cross_attn, k=k_top, dim=-1)
                    token_doc_attn = []
                    for p in range(cross_attn.shape[0]):
                        row_max = float(top_vals[p, 0].item()) + 1e-8
                        token_doc_attn.append([
                            [int(top_idx[p, j].item()), round(float(top_vals[p, j].item()) / row_max, 3)]
                            for j in range(k_top)
                        ])

                hero_steps.append({
                    "level_idx": li,
                    "L_k": int(gen.levels[li]),
                    "kind": kind,
                    "elapsed_ms": step_ms,
                    "cum_ms": cum_ms,
                    "text": decode_summary_ids(self.tok, tok_ids_t),
                    "token_texts": tok_texts,
                    "changed_positions": changed,
                    "doc_attn": doc_attn_norm,
                    "token_doc_attn": token_doc_attn,
                    "layer_energies": layer_energies,
                    "h_grid": self._pool_activation_grid(h_out[0], n_bins=24),
                    "z_grid": self._pool_activation_grid(z_hat[0], n_bins=24),
                    "z_delta_norms": [round(float(v), 3) for v in z_delta.tolist()],
                    "ema_codes": ema_codes,
                    "omp": omp_info,
                })
                if next_in is not None:
                    cur_in = next_in

            hero_final_text = hero_steps[-1]["text"]
            hero_health = xsum_text_health([hero_final_text])
            hero_rouge = None
            if reference.strip():
                sc = self.scorer.score(reference.strip(), hero_final_text)
                hero_rouge = {
                    "rouge1": round(sc["rouge1"].fmeasure * 100.0, 2),
                    "rouge2": round(sc["rouge2"].fmeasure * 100.0, 2),
                    "rougeL": round(sc["rougeL"].fmeasure * 100.0, 2),
                }
            final_tokens = []
            stopped = False
            for pos_i, tid in enumerate(final_tok_ids):
                if tid in (XSUM_EOS_ID, XSUM_PAD_ID):
                    stopped = True
                final_tokens.append({
                    "pos": pos_i,
                    "id": int(tid),
                    "text": "" if stopped else self.tok.decode([tid]),
                    "is_pad": stopped,
                })

            # ---- Synchronized K=9 EMA Baseline Race ----
            baseline_out = None
            base_id = (
                "showcase12l_ema_k9"
                if (variant.startswith("showcase12l_") and "showcase12l_ema_k9" in self.variants)
                else ("baseline" if "baseline" in self.variants else ("showcase12l_ema_k9" if "showcase12l_ema_k9" in self.variants else None))
            )
            if base_id is not None:
                b_entry = self.variants[base_id]
                b_gen = b_entry["s2"]
                b_s1 = b_entry["s1"]
                b_h_prefix = b_gen.ctx_ln(b_gen.ctx_proj(prefix_ctx))
                b_rng = torch.Generator(device=self.device if self.device.type != "mps" else "cpu")
                b_rng.manual_seed(int(seed))
                b_z = torch.zeros(1, XSUM_SUMMARY_LEN, b_s1.embed_dim, device=self.device)
                b_in = b_gen.l0_query.expand(1, -1, -1)
                b_steps = []
                b_cum = 0.0
                for bli in range(len(b_gen.levels)):
                    bt0 = time.perf_counter()
                    with torch.autocast(device_type=self.device.type, dtype=torch.bfloat16, enabled=use_amp):
                        b_logits = b_gen.forward_single_level(b_h_prefix, b_in, bli, prefix_pad_mask=pad_mask)
                    if temperature > 0.0 and self.device.type == "mps":
                        b_pred = sample_xsum_logits(b_logits.cpu(), temperature=temperature, top_p=top_p, generator=b_rng).to(self.device)
                    else:
                        b_pred = sample_xsum_logits(b_logits, temperature=temperature, top_p=top_p, generator=b_rng)
                    b_z_prev = b_z.clone()
                    b_z, b_next = xsum_vq_step_z_hat(b_s1.vq, b_z, bli, b_pred)
                    b_ids = b_s1.decoder(b_z).argmax(dim=-1)[0].cpu().tolist()
                    if self.device.type == "mps":
                        torch.mps.synchronize()
                    b_ms = round((time.perf_counter() - bt0) * 1000.0, 2)
                    b_cum = round(b_cum + b_ms, 2)
                    b_steps.append({
                        "level_idx": bli,
                        "L_k": int(b_gen.levels[bli]),
                        "elapsed_ms": b_ms,
                        "cum_ms": b_cum,
                        "text": decode_summary_ids(self.tok, b_ids),
                        "z_delta_mean": round(float((b_z - b_z_prev)[0].float().norm(dim=-1).mean().item()), 3),
                    })
                    if b_next is not None:
                        b_in = b_next
                b_text = b_steps[-1]["text"]
                b_rouge = None
                if reference.strip():
                    bsc = self.scorer.score(reference.strip(), b_text)
                    b_rouge = {
                        "rouge1": round(bsc["rouge1"].fmeasure * 100.0, 2),
                        "rouge2": round(bsc["rouge2"].fmeasure * 100.0, 2),
                        "rougeL": round(bsc["rougeL"].fmeasure * 100.0, 2),
                    }
                baseline_out = {
                    "id": base_id,
                    "label": b_entry["spec"]["label"],
                    "levels": b_entry["levels"],
                    "total_ms": b_cum,
                    "summary": b_text,
                    "rouge": b_rouge,
                    "health": xsum_text_health([b_text]),
                    "steps": b_steps,
                }

        return {
            "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 1),
            "gpt2_ms": gpt2_ms,
            "device": self.device_name,
            "temperature": temperature,
            "tail_temperature": tail_temperature,
            "top_p": top_p,
            "seed": int(seed),
            "n_doc_tokens": n_doc_tokens,
            "doc_tokens": doc_tokens,
            "hero": {
                "id": entry["spec"]["id"],
                "label": entry["spec"]["label"],
                "short": entry["spec"]["short"],
                "color": entry["spec"]["color"],
                "levels": entry["levels"],
                "level_kinds": entry["level_kinds"],
                "sparsity": entry["sparsity"],
                "total_ms": cum_ms,
                "summary": hero_final_text,
                "rouge": hero_rouge,
                "health": hero_health,
                "final_tokens": final_tokens,
                "steps": hero_steps,
            },
            "baseline": baseline_out,
        }
