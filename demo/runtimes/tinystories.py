from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F
from omegaconf import OmegaConf

from demo.variants.tinystories import (
    TS_LARGE_VARIANT_SPECS,
)

from . import official
from .common import (
    _MPS_LOCK,
    ROOT,
    _pick_demo_device,
    _pick_penalized_tokens,
    logger,
)

try:
    from sncm.generators.tinystories import (
        LEVELS as TS_LARGE_LEVELS,
    )
    from sncm.generators.tinystories import (
        LargeTSNextConceptGenerator,
    )
    from sncm.generators.tinystories import (
        decode_story_ids as decode_ts_large_story,
    )
    from sncm.generators.tinystories import (
        generate_stories_batch as generate_ts_large_batch,
    )
    from sncm.generators.tinystories import (
        load_bpe_tokenizer as load_ts_large_bpe,
    )
    from sncm.generators.tinystories import (
        load_stage1_checkpoint as load_ts_large_s1,
    )
    from sncm.generators.tinystories import (
        pick_device as pick_ts_large_device,
    )
    from sncm.generators.tinystories import (
        story_health_metrics as ts_large_health,
    )
    _TS_LARGE_DEPS_OK = True
except ImportError as error:
    logger.warning("TS_LARGE unavailable (%s)", error)
    _TS_LARGE_DEPS_OK = False

try:
    from sncm.generators.multi_atom import get_normalized_dicts as get_track_a_dicts
    from sncm.generators.tinystories_omp import (
        generate_ts_omp_batch,
        load_ts_omp_stage1,
        load_ts_omp_stage2,
    )
    _TS_OMP_SHOWCASE_DEPS_OK = True
except ImportError as error:
    logger.warning("TS_OMP_SHOWCASE unavailable (%s)", error)
    _TS_OMP_SHOWCASE_DEPS_OK = False


class LargeTSRuntime:
    """Thread-safe runtime for Large TinyStories (36M, 200k stories, Tab 6).

    Dynamically discovers any completed Stage 1 + Stage 2 checkpoint pairs from
    TS_LARGE_VARIANT_SPECS (including in-flight V-sweep runs such as
    ``hybrid_signed_omp1024`` once their Stage 2 checkpoint lands on disk).
    """

    def __init__(self, ts_dir: Path, official_dir: Path | None = None, omp_showcase_dir: Path | None = None):
        self.ts_dir = ts_dir
        self.official_dir = official_dir if official_dir is not None else (ts_dir.parent / "tinystories")
        self.omp_showcase_dir = omp_showcase_dir if omp_showcase_dir is not None else (ts_dir.parent / "ts_omp_showcase")
        self.available = False
        self.device: torch.device | None = None
        self.device_name = str(_pick_demo_device())
        self.bpe_tok = None
        self.variants: dict[str, dict[str, Any]] = {}
        self.active_specs: list[dict[str, Any]] = []
        self.benchmarks: dict[str, Any] = {}

        # Official Stanford 12L K=12 TinyStories NCM (lazy-loaded)
        cfg_path = ROOT / "configs" / "eval" / "tinystories.yaml"
        self.official_available = (
            official.available
            and cfg_path.exists()
            and (self.official_dir / "tokenizer.pt").exists()
            and (self.official_dir / "generator.pt").exists()
            and (self.official_dir / "bpe_vocab_8192.pickle").exists()
            and (self.official_dir / "bpe_merges_8192.pickle").exists()
        )
        self.official_loaded = False
        self._official_cfg = None
        self._official_codec = None
        self._official_model = None
        self._official_pre = None
        self._official_level0_probs = None
        self._official_device = torch.device(self.device_name)
        self._official_omp_cache: dict[tuple[int, int], Any] = {}

        # Trained 12L K=6 s=4 OMP TinyStories NCM (auto-discovered when steps >= 1000)
        self.omp_showcase_available = False
        self._omp_s1 = None
        self._omp_s2 = None
        self._omp_dicts = None
        self._omp_meta: dict[str, Any] = {}

        self.seed_presets = [
            {"seed": 7, "title": "Story Seed #7 (Default)"},
            {"seed": 42, "title": "Story Seed #42"},
            {"seed": 19, "title": "Story Seed #19"},
            {"seed": 101, "title": "Story Seed #101"},
            {"seed": 256, "title": "Story Seed #256"},
            {"seed": 777, "title": "Story Seed #777"},
        ]

        with _MPS_LOCK:
            self._sync_variants_locked()

    @staticmethod
    def _sync_device(dev: torch.device) -> None:
        if dev.type == "mps":
            torch.mps.synchronize()
        elif dev.type == "cuda":
            torch.cuda.synchronize()

    @staticmethod
    def _normalize_codebook_vs(raw_v: Any, num_levels: int) -> list[int]:
        if isinstance(raw_v, (list, tuple)):
            return [int(v) for v in raw_v]
        return [int(raw_v)] * num_levels

    def _refresh_benchmark_entry(self, vid: str) -> None:
        s1_m_path = self.ts_dir / f"stage1_{vid}_metrics.json"
        s2_r_path = self.ts_dir / f"stage2_{vid}_results.json"
        s1_m: dict[str, Any] = {}
        s2_r: dict[str, Any] = {}
        if s1_m_path.exists():
            try:
                s1_m = json.loads(s1_m_path.read_text()).get("final", {})
            except (OSError, json.JSONDecodeError):
                s1_m = self.benchmarks.get(vid, {}).get("stage1", {})
        if s2_r_path.exists():
            try:
                s2_r = json.loads(s2_r_path.read_text())
            except (OSError, json.JSONDecodeError):
                s2_r = {}
        if s1_m or s2_r or vid in self.variants:
            prev = self.benchmarks.get(vid, {})
            self.benchmarks[vid] = {
                "stage1": s1_m or prev.get("stage1", {}),
                "t1": s2_r.get("final_t1", prev.get("t1", {})),
                "nucleus": s2_r.get("final_nucleus", prev.get("nucleus", {})),
                "stage2_ready": vid in self.variants,
            }

    def _sync_omp_showcase_locked(self) -> None:
        if not _TS_OMP_SHOWCASE_DEPS_OK or not self.omp_showcase_dir.exists():
            return
        s1_path = self.omp_showcase_dir / "stage1_ts_omp_k6_s4.pt"
        s2_path = self.omp_showcase_dir / "stage2_ts_omp_k6_s4.pt"
        if not (s1_path.exists() and s2_path.exists()):
            return
        try:
            s2_mtime = s2_path.stat().st_mtime
            if self.omp_showcase_available and self._omp_meta.get("mtime") == s2_mtime:
                return
            meta_ckpt = torch.load(s2_path, map_location="cpu", weights_only=False)
            steps = int(meta_ckpt.get("steps", 0))
            if steps < 1000:
                return
            dev = self._official_device
            s1, _ = load_ts_omp_stage1(str(s1_path), dev)
            s2, _ = load_ts_omp_stage2(str(s2_path), dev)
            dicts = get_track_a_dicts(s1.vq)
            self._omp_s1 = s1
            self._omp_s2 = s2
            self._omp_dicts = dicts
            self._omp_meta = {
                "steps": steps,
                "mtime": s2_mtime,
                "levels": list(s2.levels),
                "level_kinds": list(s2.level_kinds),
                "sparsity": int(meta_ckpt.get("sparsity", 4)),
                "coherence_thresh": float(meta_ckpt.get("coherence_thresh", 0.60)),
                "n_params_M": round(sum(p.numel() for p in s2.parameters()) / 1e6, 2),
            }
            self.omp_showcase_available = True
        except Exception:
            logger.warning("Failed to load TS OMP showcase checkpoints from %s", self.omp_showcase_dir, exc_info=True)

    def _sync_variants_locked(self) -> None:
        self._sync_omp_showcase_locked()
        if _TS_LARGE_DEPS_OK and self.ts_dir.exists():
            for spec in TS_LARGE_VARIANT_SPECS:
                vid = spec["id"]
                if vid not in self.variants:
                    s1_path = self.ts_dir / f"stage1_{vid}.pt"
                    s2_path = self.ts_dir / f"stage2_{vid}.pt"
                    if s1_path.exists() and s2_path.exists():
                        try:
                            if self.device is None:
                                self.device = pick_ts_large_device()
                                self.device_name = str(self.device)
                                self.bpe_tok = load_ts_large_bpe()
                            s1, _ = load_ts_large_s1(str(s1_path), self.device)
                            s2_ckpt = torch.load(s2_path, map_location="cpu", weights_only=False)
                            levels = list(s2_ckpt["levels"])
                            codebook_vs = self._normalize_codebook_vs(s2_ckpt["codebook_v"], len(levels))
                            gen = LargeTSNextConceptGenerator(
                                vqvae_embed_dim=s2_ckpt["vqvae_embed_dim"],
                                levels=levels,
                                level_kinds=s2_ckpt["level_kinds"],
                                codebook_v=codebook_vs,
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
                                "levels": levels,
                                "level_kinds": list(s2_ckpt["level_kinds"]),
                                "codebook_vs": codebook_vs,
                            }
                        except Exception:
                            logger.warning("Failed to load LargeTS variant %s from %s", vid, self.ts_dir, exc_info=True)
                self._refresh_benchmark_entry(vid)

        self.active_specs = [spec for spec in TS_LARGE_VARIANT_SPECS if spec["id"] in self.variants]
        self.available = self.official_available or self.omp_showcase_available or len(self.active_specs) > 0

    def _ensure_official_loaded(self) -> float:
        if self.official_loaded:
            return 0.0
        if not self.official_available:
            raise RuntimeError("Official TinyStories checkpoints are not available in artifacts/tinystories/.")
        t0 = time.perf_counter()
        cfg = OmegaConf.load(ROOT / "configs" / "eval" / "tinystories.yaml")
        cfg.tokenizer.vqvae.checkpoint_path = str(self.official_dir / "tokenizer.pt")
        cfg.tokenizer.pre_tokenizer.vocab_file_path = str(self.official_dir / "bpe_vocab_8192.pickle")
        cfg.tokenizer.pre_tokenizer.merges_file_path = str(self.official_dir / "bpe_merges_8192.pickle")
        dev = self._official_device
        tok = official.VQVAETokenizer.from_config(cfg.tokenizer)
        codec = tok.vqvae.to(dev).eval()
        for p in codec.parameters():
            p.requires_grad_(False)
        model = official.NextConceptTransformer(vqvae_local=codec, config=cfg.model).to(dev).eval()
        ckpt = torch.load(self.official_dir / "generator.pt", map_location="cpu", weights_only=True)
        model.load_state_dict(ckpt["model"], strict=True)
        for p in model.parameters():
            p.requires_grad_(False)
        l0_probs = ckpt.get("inference", {}).get("level0_unigram")
        self._official_level0_probs = l0_probs.float().cpu() if l0_probs is not None else None
        self._official_cfg = cfg
        self._official_codec = codec
        self._official_model = model
        self._official_pre = tok.pre_tokenizer
        self.official_loaded = True
        return round((time.perf_counter() - t0) * 1000.0, 1)

    @torch.no_grad()
    def _run_official_omp_probe(self, story_text: str) -> dict[str, Any]:
        """Compare frozen 1-NN vs. frozen 4-Atom Cholesky-OMP on the official 12-level TinyStories VQ-VAE."""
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

        raw_ids = pre.encode(story_text.strip())[:ctx_len]
        real_len = len(raw_ids)
        if real_len == 0:
            return {"levels": [], "mean_rel_mse_1nn": 0.0, "mean_rel_mse_s4": 0.0, "mse_drop_pct": 0.0}
        padded = raw_ids + [pad_id] * (ctx_len - real_len)
        x_tok = torch.tensor([padded], dtype=torch.long, device=dev)
        z = codec.encode_z(x_tok).float()

        for i in range(num_levels):
            if (i, 4) not in self._official_omp_cache:
                emb_w = vq.embeddings[i].weight.float()
                V_i, C = emb_w.shape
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
            u_hat_s4_ref, _, _ = self._official_omp_cache[(i, 4)](flat_in_itad)
            rel_s4 = float(((u_flat - u_hat_s4_ref.reshape(-1, C)) ** 2).mean() / u_norm_sq)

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

    def metadata(self) -> dict[str, Any]:
        with _MPS_LOCK:
            self._sync_variants_locked()
            return {
                "available": self.available,
                "official_available": self.official_available,
                "omp_showcase_available": self.omp_showcase_available,
                "omp_showcase_meta": dict(self._omp_meta) if self.omp_showcase_available else None,
                "presets": self.seed_presets,
                "device": self.device_name,
                "levels": list(TS_LARGE_LEVELS) if _TS_LARGE_DEPS_OK else [],
                "variants": list(self.active_specs),
                "all_specs": TS_LARGE_VARIANT_SPECS,
                "benchmarks": {k: dict(v) for k, v in self.benchmarks.items()},
            }

    @torch.no_grad()
    def generate(
        self,
        seed: int = 42,
        temperature: float = 0.85,
        top_p: float = 0.9,
        mode: str = "probe",
    ) -> dict[str, Any]:
        t0 = time.perf_counter()
        temperature = float(max(0.05, min(temperature, 1.5)))
        top_p = float(max(0.1, min(top_p, 1.0)))
        req_mode = "e2e" if str(mode).lower() == "e2e" else "probe"

        with _MPS_LOCK:
            self._sync_variants_locked()
            if not self.available:
                raise RuntimeError("TinyStories checkpoints are not loaded.")

            official_out = None
            omp_probe = None
            omp_showcase_out = None
            want_e2e = req_mode == "e2e" and self.omp_showcase_available and self._omp_s1 is not None and self._omp_s2 is not None

            if self.official_available:
                self._ensure_official_loaded()
                dev = self._official_device
                pre = self._official_pre
                codec = self._official_codec
                model = self._official_model
                eos_id = pre.eos_token_id
                pad_id = pre.pad_token_id
                levels = [int(lv) for lv in codec.vq.levels]

                self._sync_device(dev)
                t_off = time.perf_counter()
                torch.manual_seed(int(seed))
                g_cpu = torch.Generator(device="cpu").manual_seed(int(seed))
                if self._official_level0_probs is not None:
                    init_code = torch.multinomial(self._official_level0_probs, 1, generator=g_cpu).view(1, 1).to(dev)
                else:
                    init_code = torch.randint(0, int(codec.vq.vqvae_vocab_sizes[0]), (1, 1), generator=g_cpu).to(dev)
                prefix = torch.full((1, 1), eos_id, dtype=torch.long, device=dev)
                _, latents = model.generate(
                    init_code,
                    prefix,
                    temperature=temperature,
                    top_k=0,
                    top_p=top_p,
                    cfg_scale=0.0,
                    cfg_null_eos=eos_id,
                    soft_decisions=False,
                    use_kv_cache=True,
                    return_latent=True,
                    return_trajectory=True,
                )
                ts_picker = lambda lg: _pick_penalized_tokens(
                    lg, frequency=0.15, adjacency=(3.5, 4, 0.5), ignore_ids=(eos_id, pad_id)
                )
                level_texts: list[str] = []
                final_ids_t = None
                for lvl_i in range(len(levels)):
                    dec_lg = codec.decoder(latents[:, lvl_i])
                    raw_out = ts_picker(dec_lg)[0] if lvl_i == len(levels) - 1 else dec_lg.argmax(-1)[0].cpu()
                    final_ids_t = raw_out
                    out_list = raw_out.tolist()
                    if eos_id in out_list:
                        out_list = out_list[: out_list.index(eos_id)]
                    txt = pre.decode([t for t in out_list if t not in (eos_id, pad_id)], skip_special_tokens=True)
                    level_texts.append(txt)
                self._sync_device(dev)
                official_ms = round((time.perf_counter() - t_off) * 1000.0, 1)

                final_story = level_texts[-1]
                off_health = ts_large_health([final_story], [final_ids_t]) if _TS_LARGE_DEPS_OK else {}
                official_out = {
                    "label": "Official 1-NN EMA (12L, K=12)",
                    "levels": levels,
                    "level_kinds": ["ema"] * len(levels),
                    "stage_texts": level_texts,
                    "text": final_story,
                    "elapsed_ms": official_ms,
                    "health": off_health,
                }
                if not want_e2e:
                    omp_probe = self._run_official_omp_probe(final_story)

            if want_e2e:
                dev = self._official_device
                pre = self._official_pre if self.official_loaded else self.bpe_tok
                if pre is None and _TS_LARGE_DEPS_OK:
                    pre = load_ts_large_bpe()
                self._sync_device(dev)
                t_omp = time.perf_counter()
                omp_eos = pre.eos_token_id if hasattr(pre, "eos_token_id") else 0
                omp_pad = pre.pad_token_id if hasattr(pre, "pad_token_id") else 1
                omp_picker = lambda lg: _pick_penalized_tokens(
                    lg, frequency=0.15, adjacency=(3.5, 4, 0.5), ignore_ids=(omp_eos, omp_pad)
                )
                stages = generate_ts_omp_batch(
                    self._omp_s2,
                    self._omp_s1,
                    self._omp_dicts,
                    batch_size=1,
                    device=dev,
                    temperature=temperature,
                    top_p=top_p,
                    tail_temperature=0.0,
                    coherence_thresh=self._omp_meta["coherence_thresh"],
                    clamp_nonneg=True,
                    return_stages=True,
                    seed=int(seed),
                    token_picker=omp_picker,
                )
                stage_texts = [decode_ts_large_story(pre, st[0]) for st in stages]
                self._sync_device(dev)
                omp_ms = round((time.perf_counter() - t_omp) * 1000.0, 1)
                final_omp = stage_texts[-1]
                omp_health = ts_large_health([final_omp], [stages[-1][0]]) if _TS_LARGE_DEPS_OK else {}
                omp_showcase_out = {
                    "label": f"4-Atom OMP (12L, K={len(self._omp_meta['levels'])})",
                    "levels": list(self._omp_meta["levels"]),
                    "level_kinds": list(self._omp_meta["level_kinds"]),
                    "sparsity": self._omp_meta["sparsity"],
                    "steps": self._omp_meta["steps"],
                    "stage_texts": stage_texts,
                    "text": final_omp,
                    "elapsed_ms": omp_ms,
                    "health": omp_health,
                }

            variants_out = []
            if official_out is None and omp_showcase_out is None and self.device is not None and self.bpe_tok is not None:
                for spec in self.active_specs:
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
                        "levels": list(entry["levels"]),
                        "level_kinds": [
                            "omp-signed" if k == "omp" else "ema" for k in entry["level_kinds"]
                        ],
                        "codebook_vs": list(entry["codebook_vs"]),
                        "stage_texts": stage_texts,
                        "text": final_text,
                        "health": health,
                    })
            device_name = self.device_name

        return {
            "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 1),
            "device": device_name,
            "seed": int(seed),
            "temperature": temperature,
            "top_p": top_p,
            "mode": "e2e_race" if (official_out and omp_showcase_out) else ("probe_race" if official_out else "legacy"),
            "official": official_out,
            "omp_showcase": omp_showcase_out,
            "omp_probe": omp_probe,
            "variants": variants_out,
        }
