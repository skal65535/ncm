from __future__ import annotations

import json
import pickle
import random
import time
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F
from omegaconf import OmegaConf

from demo.variants.wmt14 import (
    WMT14_DOMAIN_SPECS,
    WMT14_FULL_TABLE,
)

from . import official
from .codec import (
    SmallCodecLabRuntime,
)
from .common import (
    _MPS_LOCK,
    ROOT,
    _collapse_adjacent_tokens,
    _pick_demo_device,
    _sentence_bleu4,
    logger,
)

try:
    from sncm.generators.translation import (
        WMT14OptionAGenerator,
        decode_qwen_ids,
        generate_v2_batch,
        get_normalized_dicts,
        get_qwen_tokenizer,
    )
    from sncm.generators.translation import (
        load_stage1_checkpoint as load_fren_v2_stage1,
    )
    _WMT14_FREN_V2_DEPS_OK = True
except ImportError as error:
    logger.warning("WMT14_FREN_V2 unavailable (%s)", error)
    _WMT14_FREN_V2_DEPS_OK = False


class WMT14Runtime:
    """WMT14 Demo Runtime (Tab 7):
    1. Official 264M Pretrained NCM German->English Translator + live Tier-1 frozen-codebook OMP probe (lazy-loaded).
    2. SmallCodecLabRuntime for the 4 native-vocab WMT14 domain-transfer models (RESULT2.md SS19).
    """

    def __init__(
        self,
        ckpt_dir: Path,
        wmt14_art_dir: Path,
        wmt14_data_dir: Path,
        fren_v2_dir: Path | None = None,
    ):
        self.ckpt_dir = ckpt_dir
        self.art_dir = wmt14_art_dir
        self.data_dir = wmt14_data_dir
        self.fren_v2_dir = fren_v2_dir if fren_v2_dir is not None else (wmt14_art_dir.parent / "wmt14_fren_v2")
        self.official_available = False
        self.official_loaded = False
        self.official_device_name = str(_pick_demo_device())
        self._official_codec = None
        self._official_model = None
        self._official_pre = None
        self._official_cfg = None
        self._official_omp_cache: dict[tuple[int, int], Any] = {}

        self.fren_v2_available = False
        self.fren_v2_loaded = False
        self.fren_v2_device_name = str(_pick_demo_device())
        self.fren_v2_variants: list[str] = []
        self._fren_v2_models: dict[str, dict[str, Any]] = {}
        self._fren_v2_s1 = None
        self._fren_v2_gen = None
        self._fren_v2_tok = None
        self._fren_v2_eos_id = None
        self._fren_v2_pad_id = None
        self._fren_v2_dicts = None
        self._fren_v2_meta: dict[str, Any] = {}

        self.presets = self._load_presets()
        self._fren_v2_test_pool = self._load_fren_v2_test_pool()
        self.fren_v2_presets = self._load_fren_v2_presets()
        self.tier1_n300 = self._load_tier1_json()
        self.domain = SmallCodecLabRuntime(wmt14_art_dir, ckpt_dir, WMT14_DOMAIN_SPECS, self.presets)

        cfg_path = ROOT / "configs" / "eval" / "wmt14.yaml"
        if (
            official.available
            and cfg_path.exists()
            and (wmt14_art_dir / "tokenizer.pt").exists()
            and (wmt14_art_dir / "generator.pt").exists()
        ):
            self.official_available = True

        if _WMT14_FREN_V2_DEPS_OK:
            for cand in ("k8_s2_v2k", "k11_ema", "k7_s4"):
                if (
                    (self.fren_v2_dir / f"stage1_{cand}.pt").exists()
                    and (self.fren_v2_dir / f"stage2_v2_{cand}.pt").exists()
                ):
                    self.fren_v2_variants.append(cand)
            self.fren_v2_available = len(self.fren_v2_variants) > 0

    @property
    def domain_available(self) -> bool:
        return self.domain.available

    @property
    def active_domain_specs(self) -> list[dict[str, Any]]:
        return self.domain.active_specs

    def _load_presets(self) -> list[dict[str, Any]]:
        curated: list[dict[str, Any]] = [
            {
                "idx": 0,
                "title": "NCM Blog: Es besteht allerdings die Sorge, dass kleine und mittlere Unternehmen...",
                "german": "Es besteht allerdings die Sorge, dass kleine und mittlere Unternehmen angreifbar gegenüber Hacking und Überwachung bleiben.",
                "english": "However, there is concern that small and medium-sized companies remain vulnerable to hacking and surveillance.",
            },
            {
                "idx": 42,
                "title": "newstest2014 #42: Das normalerweise eher langweilige Gebiet der Straßenplanung...",
                "german": "Das normalerweise eher langweilige Gebiet der Straßenplanung hat plötzlich eine intensive Debatte mit bunten Allianzen entfacht.",
                "english": "The usually dull arena of highway planning has suddenly spawned intense debate and colorful alliances.",
            },
            {
                "idx": 15,
                "title": "newstest2014 #15: Die Anlage ist mit farbigen LEDs ausgestattet, die so kräftig...",
                "german": "Die Anlage ist mit farbigen LEDs ausgestattet, die so kräftig leuchten, dass die Lichter von den Autofahrern beispielsweise auch bei tiefstehender Sonne gut zu erkennen sind.",
                "english": "The system is fitted with coloured LEDs, which are bright enough that drivers can easily see the lights, even when the sun is low in the sky.",
            },
            {
                "idx": 25,
                "title": "newstest2014 #25: Josef Winkler schreibt sich seit mehr als 30 Jahren...",
                "german": "Josef Winkler schreibt sich seit mehr als 30 Jahren die Nöte seiner Kindheit und Jugend von der Seele.",
                "english": "For more than 30 years, Josef Winkler has been writing from the heart, telling of the hardships of his childhood and youth.",
            },
            {
                "idx": 5,
                "title": "newstest2014 #5: Die Kluser-Ampel sichere sowohl Radfahrer als auch...",
                "german": "Die Kluser-Ampel sichere sowohl Radfahrer als auch Busfahrgäste und die Bergle-Bewohner.",
                "english": "The Kluser lights protect cyclists, as well as those travelling by bus and the residents of Bergle.",
            },
            {
                "idx": 70,
                "title": "newstest2014 #70: Doch die Mehrheit im Repräsentantenhaus verhinderte...",
                "german": "Doch die Mehrheit im Repräsentantenhaus verhinderte den Vorstoß und reagierte damit auf die Bedenken von Abgeordneten aus ländlichen Gebieten.",
                "english": "But the House leadership killed the proposal, acting on concerns of rural lawmakers.",
            },
            {
                "idx": 2,
                "title": "newstest2014 #2: Zwei Anlagen so nah beieinander: Absicht oder Schildbürgerstreich?",
                "german": "Zwei Anlagen so nah beieinander: Absicht oder Schildbürgerstreich?",
                "english": "Two sets of lights so close to one another: intentional or just a silly error?",
            },
            {
                "idx": 18,
                "title": "newstest2014 #18: Arnold erklärte die Technik der neuen Anlage...",
                "german": "Arnold erklärte die Technik der neuen Anlage: Diese ist mit zwei Radarsensoren ausgestattet.",
                "english": "Arnold explained the technology used by the new system: It is fitted with two radar sensors.",
            },
            {
                "idx": 33,
                "title": "newstest2014 #33: Vor allem die Schauspielerinnen kommen bei den...",
                "german": "Vor allem die Schauspielerinnen kommen bei den mitunter etwas fragwürdigen szenischen Umsetzungen dran.",
                "english": "In particular, the actresses play a major role in the sometimes rather dubious staging.",
            },
            {
                "idx": 45,
                "title": "newstest2014 #45: Die amerikanische Bürgerrechtsvereinigung (ACLU)...",
                "german": "Die amerikanische Bürgerrechtsvereinigung (ACLU) ist ebenfalls zutiefst besorgt und äußert eine Reihe von Datenschutzbedenken.",
                "english": "The American Civil Liberties Union is deeply concerned, too, raising a variety of privacy issues.",
            },
            {
                "idx": 110,
                "title": "newstest2014 #110: Zwei Atemschutzträger der Wehr machten sich...",
                "german": "Zwei Atemschutzträger der Wehr machten sich nach der ersten Überprüfung der Sachlage durch Hans Kammerer bereit, das Gebäude zu betreten.",
                "english": "Two fire fighters equipped with respiratory gear prepared to enter the building following the initial inspection of the situation by Hans Kammerer.",
            },
            {
                "idx": 158,
                "title": "newstest2014 #158: Ein wichtiges Wort bei der historischen Schulmauersanierung...",
                "german": "Ein wichtiges Wort bei der historischen Schulmauersanierung, die sogar schon für Filmaufnahmen benutzt wurde, wird das Landesdenkmalamt mitsprechen.",
                "english": "The Regional Memorial Authority will have a major say in the historic school wall renovation, which has even been used for filming.",
            },
            {
                "idx": 180,
                "title": "newstest2014 #180: Auf mexikanischer Seite liegt der Zugang in einem Gebäude...",
                "german": "Auf mexikanischer Seite liegt der Zugang in einem Gebäude, das 80 Meter von der Grenze entfernt ist.",
                "english": "On the Mexican side, the entrance is located in a building located 80 metres from the border.",
            },
            {
                "idx": 240,
                "title": "newstest2014 #240: Die Untersuchung kam zu dem Ergebnis, dass nicht auszuschließen...",
                "german": "Die Untersuchung kam zu dem Ergebnis, dass nicht auszuschließen sei, dass die Neigungsverhältnisse der Straße dazu führen könnten, dass längere Fahrzeuge aufsitzen.",
                "english": "The investigation came to the conclusion that it could not be ruled out that the inclination of the road could result in longer vehicles becoming stuck.",
            },
            {
                "idx": 420,
                "title": "newstest2014 #420: Das geschieht während des gesamten Flugprogramms.",
                "german": "Das geschieht während des gesamten Flugprogramms.",
                "english": "That will happen all through the flight program.",
            },
            {
                "idx": 500,
                "title": "newstest2014 #500: Anwälte müssen die höchsten Standards an Integrität...",
                "german": "Anwälte müssen die höchsten Standards an Integrität aufrechterhalten und in der Öffentlichkeit für Vertrauen und Zuversicht sorgen.",
                "english": "Solicitors should uphold the highest standards of integrity and should instil trust and confidence in the public.",
            },
            {
                "idx": 610,
                "title": "newstest2014 #610: Helfer können Eltern, Großeltern, Freunde, Vereine...",
                "german": "Helfer können Eltern, Großeltern, Freunde, Vereine und natürlich die Erzieher und Kinder selbst sein.",
                "english": "Helpers can include parents, grandparents, friends, organisations and, of course, the teachers and children themselves.",
            },
            {
                "idx": 720,
                "title": "newstest2014 #720: Vegane Ernährung erfordert pflanzliche Alternativen...",
                "german": "Vegane Ernährung erfordert pflanzliche Alternativen zu Eiern, Milch und Milchprodukten.",
                "english": "Vegan nutrition promotes vegetable alternatives to eggs, milk and dairy products.",
            },
            {
                "idx": 1200,
                "title": "newstest2014 #1200: „So funktioniert das nicht“, sagt Hasso Plattner...",
                "german": "„So funktioniert das nicht“, sagt Hasso Plattner, Vorsitzender des deutschen Softwareherstellers SAP.",
                "english": '"That\'s not the way," Hasso Plattner, chairman of German business software company SAP, says.',
            },
            {
                "idx": 1350,
                "title": "newstest2014 #1350: Das ist kein Kampf, zu dem man kleine Kinder...",
                "german": "Das ist kein Kampf, zu dem man kleine Kinder zu diesem Zeitpunkt zwingen sollte.",
                "english": "That is not a battle young children should have to take up at this point.",
            },
            {
                "idx": 1500,
                "title": "newstest2014 #1500: Auf der Strecke kann die Mail über etliche andere Server...",
                "german": "Auf der Strecke kann die Mail über etliche andere Server im Internet laufen.",
                "english": "En route, the mail can pass through any number of other servers on the Internet.",
            },
        ]
        presets = list(curated)
        seen_idx = {p["idx"] for p in curated}
        src_path = self.data_dir / "sources.pickle"
        ref_path = self.data_dir / "reference_translations.pickle"
        if src_path.exists() and ref_path.exists():
            with open(src_path, "rb") as f:
                sources = pickle.load(f)
            with open(ref_path, "rb") as f:
                refs = pickle.load(f)
            cand_idxs = [1, 2, 10, 55, 90, 110, 140, 180, 220, 260, 310, 380]
            for idx in cand_idxs:
                if idx not in seen_idx and idx < len(sources) and idx < len(refs):
                    de = str(sources[idx]).strip()
                    en = str(refs[idx]).strip()
                    short_de = de[:66] + ("..." if len(de) > 66 else "")
                    presets.append({
                        "idx": idx,
                        "title": f"newstest2014 #{idx}: {short_de}",
                        "german": de,
                        "english": en,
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
            logger.warning("Failed to parse WMT14 Tier-1 probe summary %s", p, exc_info=True)
            return []

    def _ensure_official_loaded(self) -> float:
        if self.official_loaded:
            return 0.0
        if not self.official_available:
            raise RuntimeError("Official pretrained WMT14 checkpoints are not available in artifacts/wmt14/.")
        t0 = time.perf_counter()
        cfg = OmegaConf.load(ROOT / "configs" / "eval" / "wmt14.yaml")
        cfg.tokenizer.vqvae.checkpoint_path = str(self.art_dir / "tokenizer.pt")
        dev = _pick_demo_device()
        tok = official.VQVAETokenizer.from_config(cfg.tokenizer)
        codec = tok.vqvae.to(dev).eval()
        for p in codec.parameters():
            p.requires_grad_(False)
        model = official.NextConceptTransformer(vqvae_local=codec, config=cfg.model).to(dev).eval()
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

    @staticmethod
    def _sync_device(dev: torch.device) -> None:
        if dev.type == "mps":
            torch.mps.synchronize()
        elif dev.type == "cuda":
            torch.cuda.synchronize()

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
        levels = [int(lv) for lv in vq.levels]
        num_levels = len(levels)
        L = levels[-1]

        raw_ids = pre.encode(english_text.strip())[:ctx_len]
        real_len = len(raw_ids)
        if real_len == 0:
            return {"levels": [], "mean_rel_mse_1nn": 0.0, "mean_rel_mse_s4": 0.0, "mse_drop_pct": 0.0}
        padded = raw_ids + [pad_id] * (ctx_len - real_len)
        x_tok = torch.tensor([padded], dtype=torch.long, device=dev)
        z = codec.encode_z(x_tok).float()

        # Pre-populate OMP modules before timing so one-time initialization is excluded.
        for i in range(num_levels):
            emb_w = vq.embeddings[i].weight.float()
            V_i, C = emb_w.shape
            D_norm = None
            for s_val in (1, 2, 4):
                if (i, s_val) not in self._official_omp_cache:
                    if D_norm is None:
                        D_norm = F.normalize(emb_w, p=2, dim=-1)
                    omp = official.BatchedCholeskyOMP(num_atoms=V_i, dim=C, sparsity=s_val, eps=1e-4, signed=False).to(dev)
                    omp.dictionary.data.copy_(D_norm)
                    omp.eval()
                    self._official_omp_cache[(i, s_val)] = omp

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

            # Timed 1-NN cascade step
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

            # Timed 4-Atom OMP cascade step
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

            # Untimed per-level relative MSE comparison on the shared residual input
            u_norm_sq = (u_flat ** 2).mean().clamp(min=1e-12)
            rel_1nn = float(((u_flat - q_1nn) ** 2).mean() / u_norm_sq)
            rel_omp = {}
            for s_val in (1, 2, 4):
                u_hat_s, _, _ = self._official_omp_cache[(i, s_val)](flat_in_itad)
                rel_omp[s_val] = float(((u_flat - u_hat_s.reshape(-1, C)) ** 2).mean() / u_norm_sq)

            pred_1nn_lvl = codec.decoder(z_hat_1nn).argmax(-1)[0, :real_len].tolist()
            pred_s4_lvl = codec.decoder(z_hat_s4).argmax(-1)[0, :real_len].tolist()
            acc_1nn_lvl = sum(a == b for a, b in zip(raw_ids, pred_1nn_lvl)) / max(real_len, 1)
            acc_s4_lvl = sum(a == b for a, b in zip(raw_ids, pred_s4_lvl)) / max(real_len, 1)

            per_level.append({
                "level_idx": i,
                "level_len": int(level),
                "cum_positions": int(cum_positions),
                "rel_mse_1nn": round(rel_1nn, 4),
                "rel_mse_s1": round(rel_omp[1], 4),
                "rel_mse_s2": round(rel_omp[2], 4),
                "rel_mse_s4": round(rel_omp[4], 4),
                "drop_s4_pct": round((1.0 - rel_omp[4] / max(rel_1nn, 1e-8)) * 100.0, 1),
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
    def translate(
        self,
        german: str,
        reference: str = "",
        temperature: float = 0.85,
        top_k: int = 1,
        soft_decisions: bool = True,
        seed: int = 42,
        run_omp_probe: bool = True,
    ) -> dict[str, Any]:
        if not german.strip():
            raise ValueError("German source text must not be empty.")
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
            levels = [int(l) for l in codec.vq.levels]

            src_ids = pre.encode(german.strip())[:prefix_len]
            n_src_tokens = len(src_ids)
            if n_src_tokens == 0:
                raise ValueError("German source text encoded to zero tokens.")
            padded = src_ids + [pad_id] * (prefix_len - n_src_tokens)
            prefix = torch.tensor([padded], dtype=torch.long, device=dev)

            torch.manual_seed(int(seed))
            temperature = float(max(0.0, min(temperature, 1.5)))
            top_k = int(max(0, min(top_k, 100)))
            soft = bool(soft_decisions)
            # top_p=1.0 disables nucleus pruning so top_k>1 actually samples in hard mode
            # (and top_k=0 performs unrestricted sampling); soft_temperature stays >=0.05.
            _, latents = model.generate(
                None,
                prefix,
                temperature=temperature,
                top_k=top_k,
                top_p=1.0,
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
                out_ids = codec.decoder(latents[:, lvl_i]).argmax(-1)[0].tolist()
                if eos_id in out_ids:
                    out_ids = out_ids[: out_ids.index(eos_id)]
                txt = pre.decode([t for t in out_ids if t not in (eos_id, pad_id)], skip_special_tokens=True)
                level_texts.append(txt)

            final_text = level_texts[-1]
            ref_clean = reference.strip()
            level_bleus = [_sentence_bleu4(ref_clean, lt) for lt in level_texts] if ref_clean else [None] * len(level_texts)
            bleu4 = level_bleus[-1] if ref_clean else None
            self._sync_device(dev)
            translate_ms = round((time.perf_counter() - t0) * 1000.0, 1)

            probe = None
            if run_omp_probe:
                probe_target = final_text or ref_clean
                probe = self._run_tier1_omp_probe(probe_target)

            return {
                "elapsed_ms": translate_ms,
                "first_load_ms": first_load_ms,
                "device": self.official_device_name,
                "n_src_tokens": n_src_tokens,
                "levels": levels,
                "level_texts": level_texts,
                "level_bleus": level_bleus,
                "translation": final_text,
                "bleu4": bleu4,
                "soft_decisions": soft,
                "temperature": temperature,
                "top_k": top_k,
                "omp_probe": probe,
            }

    def _load_fren_v2_test_pool(self) -> list[tuple[int, str, str]]:
        refs_path = self.fren_v2_dir / "newstest2014_fren_refs.json"
        if not refs_path.exists():
            return []
        try:
            raw = json.loads(refs_path.read_text())
            srcs = raw.get("test_sources") or []
            refs = raw.get("test_references") or []
            pool: list[tuple[int, str, str]] = []
            for idx, (fr, en) in enumerate(zip(srcs, refs)):
                fr_s = str(fr).strip()
                en_s = str(en).strip()
                if fr_s:
                    pool.append((idx, fr_s, en_s))
            return pool
        except Exception:
            logger.warning("Failed to load WMT14 Fr->En newstest2014 pool %s", refs_path, exc_info=True)
            return []

    def random_fren_v2_example(self) -> dict[str, Any]:
        if self._fren_v2_test_pool:
            idx, fr, en = random.choice(self._fren_v2_test_pool)
            short_fr = fr[:64] + ("..." if len(fr) > 64 else "")
            return {
                "idx": idx,
                "total": len(self._fren_v2_test_pool),
                "title": f"newstest2014 #{idx}: {short_fr}",
                "french": fr,
                "english": en,
            }
        p = random.choice(self.fren_v2_presets)
        return {
            "idx": int(p["idx"]),
            "total": len(self.fren_v2_presets),
            "title": str(p["title"]),
            "french": str(p["french"]),
            "english": str(p["english"]),
        }

    def _load_fren_v2_presets(self) -> list[dict[str, Any]]:
        return [
            {
                "idx": 9,
                "title": "newstest2014 #9: L'American Civil Liberties Union est elle aussi très préoccupée...",
                "french": "L'American Civil Liberties Union est elle aussi très préoccupée et exprime son inquiétude concernant la protection de la vie privée.",
                "english": "The American Civil Liberties Union is deeply concerned, too, raising a variety of privacy issues.",
            },
            {
                "idx": 6,
                "title": "newstest2014 #6: Le secteur généralement sans intérêt de la planification...",
                "french": "Le secteur généralement sans intérêt de la planification des grands axes a soudain provoqué un débat fort animé et des alliances mouvementées.",
                "english": "The usually dull arena of highway planning has suddenly spawned intense debate and colorful alliances.",
            },
            {
                "idx": 10,
                "title": "newstest2014 #10: Et tandis que les membres du Congrès n'arrivent pas...",
                "french": "Et tandis que les membres du Congrès n'arrivent pas à se mettre d'accord pour savoir s'il faut continuer, plusieurs États n'ont pas attendu.",
                "english": "And while Congress can't agree on whether to proceed, several states are not waiting.",
            },
            {
                "idx": 15,
                "title": "newstest2014 #15: Il va y avoir du changement dans la façon dont nous payons...",
                "french": "Il va y avoir du changement dans la façon dont nous payons ces taxes.",
                "english": "There is going to be a change in how we pay these taxes.",
            },
            {
                "idx": 20,
                "title": "newstest2014 #20: La taxe fédérale elle-même, qui est de 18,4 cents...",
                "french": "La taxe fédérale elle-même, qui est de 18,4 cents par gallon, n'a pas augmenté depuis 20 ans.",
                "english": "The federal tax itself, 18.4 cents per gallon, hasn't gone up in 20 years.",
            },
            {
                "idx": 42,
                "title": "newstest2014 #42: Le concept n'est pas un succès universel.",
                "french": "Le concept n'est pas un succès universel.",
                "english": "The concept is not a universal hit.",
            },
            {
                "idx": 50,
                "title": "newstest2014 #50: La recherche de cette technologie a amené certaines agences...",
                "french": "La recherche de cette technologie a amené certaines agences d'État à faire appel à une petite start-up de Californie du nom de True Mileage.",
                "english": "The hunt for that technology has led some state agencies to a small California startup called True Mileage.",
            },
            {
                "idx": 90,
                "title": "newstest2014 #90: Space Oddity, à côté, était beaucoup plus grave.",
                "french": "Space Oddity, à côté, était beaucoup plus grave.",
                "english": "Space Oddity, by comparison, was much more solemn.",
            },
            {
                "idx": 135,
                "title": "newstest2014 #135: M. Snowden a écrit dans sa lettre qu'il avait fait l'objet...",
                "french": "M. Snowden a écrit dans sa lettre qu'il avait fait l'objet d'une campagne de persécution « grave et soutenue » qui l'avait forcé à quitter son pays.",
                "english": 'Mr Snowden said in his letter that he had faced a "severe and sustained" campaign of persecution that forced him from his home.',
            },
            {
                "idx": 180,
                "title": "newstest2014 #180: Frontier Airlines envisage de faire payer jusqu'à 100 $...",
                "french": "Frontier Airlines envisage de faire payer jusqu'à 100 $ aux passagers qui transportent des bagages à main sur ses vols.",
                "english": "Frontier Airlines plans to charge up to $100 for passengers to store carry-on luggage on board their flight.",
            },
            {
                "idx": 225,
                "title": "newstest2014 #225: Les allégations selon lesquelles la panne était due à une attaque...",
                "french": "Les allégations selon lesquelles la panne était due à une attaque de déni de service distribué [DSD] sont fausses.",
                "english": "Claims that the outage was caused by a distributed denial of service [DDoS] attack are not true.",
            },
            {
                "idx": 250,
                "title": "newstest2014 #250: Arnaud Montebourg, ministre du redressement productif...",
                "french": "Arnaud Montebourg, ministre du redressement productif, l'avait déjà annoncé, lundi 21 octobre.",
                "english": "Arnaud Montebourg, Minister of Industrial Recovery, had already announced this on Monday October 21.",
            },
            {
                "idx": 270,
                "title": "newstest2014 #270: Maintenant, imaginons que Titan achète à Goodyear...",
                "french": "Maintenant, imaginons que Titan achète à Goodyear l'usine fermée.",
                "english": "Now, let's imagine that Titan buys a closed factory from Goodyear.",
            },
            {
                "idx": 300,
                "title": "newstest2014 #300: Les dirigeants ont également rassurés les analystes...",
                "french": "Les dirigeants ont également rassurés les analystes et les médias jeudi en leur indiquant que le programme avançait conformément au calendrier.",
                "english": "Executives also reassured analysts and media on Thursday the program was progressing according to schedule.",
            },
            {
                "idx": 315,
                "title": "newstest2014 #315: Le retard dans la division Aéronautique représentait 32,9 Md$...",
                "french": "Le retard dans la division Aéronautique représentait 32,9 Md$ au 30 septembre, chiffre inchangé par rapport au 31 décembre de l'année précédente.",
                "english": "The backlog in the aerospace division was $32.9 billion as of September 30, unchanged from December 31.",
            },
            {
                "idx": 360,
                "title": "newstest2014 #360: Ils peuvent ainsi acquérir un écouteur, un chargeur...",
                "french": "Ils peuvent ainsi acquérir un écouteur, un chargeur ou bien encore un étui de rangement.",
                "english": "It means they can now get headphones, a charger or even a storage case.",
            },
            {
                "idx": 495,
                "title": "newstest2014 #495: Il a entravé l'enquête de la police autant qu'il a pu...",
                "french": "Il a entravé l'enquête de la police autant qu'il a pu pour lui permettre de poursuivre ses activités criminelles.",
                "english": "He thwarted the police's investigation as much as possible to enable them to continue in their criminal activities.",
            },
            {
                "idx": 765,
                "title": "newstest2014 #765: La Commission sénatoriale du renseignement a approuvé...",
                "french": "Dans ce contexte, la Commission sénatoriale du renseignement a approuvé jeudi un renforcement des contrôles sur les programmes gouvernementaux de surveillance mais a autorisé leur poursuite.",
                "english": "In this regard, the Senate Intelligence Committee approved strengthening of the controls on government surveillance programmes on Thursday, but still authorised them to proceed.",
            },
            {
                "idx": 810,
                "title": "newstest2014 #810: Omar Sultuane, un manifestant, a dit que les gens...",
                "french": "Omar Sultuane, un manifestant, a dit que les gens voulaient seulement de la stabilité.",
                "english": "Omar Sultuane, a demonstrator, said people just wanted stability.",
            },
            {
                "idx": 855,
                "title": "newstest2014 #855: Anne Hidalgo, candidate socialiste à la mairie de Paris...",
                "french": "Anne Hidalgo, candidate socialiste à la mairie de Paris doit y assister, et expliquera ensuite, lors d'une conférence de presse ses propositions en matière de funéraire.",
                "english": "Anne Hidalgo, socialist candidate for Paris mayorship, is expected to attend and will later explain her proposals on funerary matters at a press conference.",
            },
            {
                "idx": 900,
                "title": "newstest2014 #900: Les flammes se sont déclarées dans une maison...",
                "french": "Les flammes se sont déclarées dans une maison de trois logements répartis sur quatre étages située derrière la cour du Séminaire de Québec.",
                "english": "The fire started in a three-apartment house on four floors, situated behind the yard of the Quebec Seminary.",
            },
            {
                "idx": 1125,
                "title": "newstest2014 #1125: Stage Entertainment popularise des comédies musicales...",
                "french": "Stage Entertainment popularise des comédies musicales anglo-saxonnes de variété en les adaptant en français.",
                "english": "Stage Entertainment popularizes variety English musicals by adapting them into French.",
            },
            {
                "idx": 1350,
                "title": "newstest2014 #1350: Vous n'avez pas à vous précipiter pour une intervention...",
                "french": "Vous n'avez pas à vous précipiter pour une intervention chirurgicale qui est irréversible.",
                "english": "We don't have to rush into surgery that is irreversible.",
            },
            {
                "idx": 1395,
                "title": "newstest2014 #1395: Il en a eu l'idée après avoir lu une étude sur les méduses...",
                "french": "Il en a eu l'idée après avoir lu une étude sur les méduses et a convaincu des scientifiques chinois de recréer chimiquement la protéine brillante.",
                "english": "He came up with the idea after reading a research paper on jellyfish and convinced scientists in China to chemically recreate the glowing protein.",
            },
            {
                "idx": 1530,
                "title": "newstest2014 #1530: Il y a toujours eu une opposition nationale au projet...",
                "french": "Il y a toujours eu une opposition nationale au projet de création d'une Europe fédérale.",
                "english": "There has always been domestic opposition to the plan to create a federal Europe.",
            },
            {
                "idx": 1710,
                "title": "newstest2014 #1710: Le virus infecte de manière sélective les cellules du foie...",
                "french": "Le virus infecte de manière sélective les cellules du foie, qui commence alors à produire un flux régulier d'anticorps.",
                "english": "The virus selectively infects liver cells, which then start to make a steady stream of the antibodies.",
            },
            {
                "idx": 1935,
                "title": "newstest2014 #1935: FAA : Les passagers aériens peuvent désormais utiliser...",
                "french": "FAA : Les passagers aériens peuvent désormais utiliser des gadgets à bord des avions (mais pas passer un appel avec leur téléphone portable)",
                "english": "FAA: Air passengers can now use gadgets on planes (but not make cell phone calls)",
            },
            {
                "idx": 2025,
                "title": "newstest2014 #2025: Gazprom a indiqué que la construction devrait démarrer...",
                "french": "Gazprom a indiqué que la construction devrait démarrer dans d'autres pays situés en aval d'ici la fin de l'année.",
                "english": "Gazprom said construction should begin in other downstream countries by year's end.",
            },
            {
                "idx": 2205,
                "title": "newstest2014 #2205: NEC propose ainsi la reconnaissance de VIP...",
                "french": "NEC propose ainsi la reconnaissance de VIP à l'entrée d'un hôtel ou d'un magasin.",
                "english": "NEC is therefore proposing VIP recognition at the entrance of a hotel or store.",
            },
            {
                "idx": 2425,
                "title": "newstest2014 #2425: Les banques épluchent les messages instantanés...",
                "french": "Les banques épluchent les messages instantanés et les emails envoyés depuis des années pour trouver des cas d'actes répréhensibles.",
                "english": 'Banks are scouring through years" worth of instant messages and emails to search for instances of wrongdoing.',
            },
            {
                "idx": 2590,
                "title": "newstest2014 #2590: Plusieurs traders ont rapporté que l'action Renault...",
                "french": 'Plusieurs traders ont rapporté que l\'action Renault était affectée ce matin par le "warning".',
                "english": "Several traders reported that Renault shares had been affected by the warning this morning.",
            },
            {
                "idx": 2920,
                "title": "newstest2014 #2920: Il est probable qu'il aura un autre casque spécial dimanche...",
                "french": "Il est probable qu'il aura un autre casque spécial dimanche, pour la course, destiné à marquer son 4e titre mondial consécutif.",
                "english": "He will probably have another special helmet for the race on Sunday designed to mark his fourth consecutive world title.",
            },
        ]

    def _ensure_fren_v2_loaded(self, variant: str = "k7_s4") -> tuple[dict[str, Any], float]:
        if variant in self._fren_v2_models:
            return self._fren_v2_models[variant], 0.0
        # Backward-compat hook for tests that wire legacy single-model mocks directly.
        if self.fren_v2_loaded and self._fren_v2_meta and variant not in self.fren_v2_variants:
            return {
                "s1": self._fren_v2_s1,
                "gen": self._fren_v2_gen,
                "dicts": self._fren_v2_dicts,
                "eos_id": self._fren_v2_eos_id,
                "pad_id": self._fren_v2_pad_id,
                "device": self._fren_v2_device,
                "meta": self._fren_v2_meta,
            }, 0.0
        if not self.fren_v2_available or variant not in self.fren_v2_variants:
            raise RuntimeError(f"WMT14 Fr->En v2 variant {variant!r} checkpoints are not available in {self.fren_v2_dir}.")
        t0 = time.perf_counter()
        dev = _pick_demo_device()
        if self._fren_v2_tok is None:
            tok, eos_id, pad_id = get_qwen_tokenizer()
            self._fren_v2_tok = tok
            self._fren_v2_eos_id = int(eos_id)
            self._fren_v2_pad_id = int(pad_id)
        s1, _ = load_fren_v2_stage1(str(self.fren_v2_dir / f"stage1_{variant}.pt"), dev)
        dicts_norm = get_normalized_dicts(s1.vq)
        ckpt = torch.load(self.fren_v2_dir / f"stage2_v2_{variant}.pt", map_location="cpu", weights_only=False)
        codebook_v = ckpt.get("codebook_vs", int(ckpt["codebook_v"]))
        gen = WMT14OptionAGenerator(
            in_vocab_size=int(ckpt["in_vocab_size"]),
            vqvae_embed_dim=int(s1.embed_dim),
            levels=list(ckpt["levels"]),
            level_kinds=list(ckpt["level_kinds"]),
            codebook_v=codebook_v,
            sparsity=int(ckpt["sparsity"]),
            head_mode=str(ckpt["head_mode"]),
            prefix_len=int(ckpt["prefix_len"]),
            n_embd=int(ckpt["n_embd"]),
            n_layer=int(ckpt["n_layer"]),
            n_head=int(ckpt["n_head"]),
            dropout=0.0,
        ).to(dev)
        gen.load_state_dict(ckpt["state_dict"], strict=True)
        gen.eval()
        for p in gen.parameters():
            p.requires_grad_(False)

        bundle = {
            "s1": s1,
            "gen": gen,
            "dicts": dicts_norm,
            "eos_id": int(ckpt.get("eos_id", self._fren_v2_eos_id)),
            "pad_id": int(ckpt.get("pad_id", self._fren_v2_pad_id)),
            "device": dev,
            "meta": {
                "variant": variant,
                "levels": [int(lv) for lv in ckpt["levels"]],
                "level_kinds": list(ckpt["level_kinds"]),
                "sparsity": int(ckpt["sparsity"]),
                "coherence_thresh": float(ckpt.get("coherence_thresh", 0.60)),
                "prefix_len": int(ckpt["prefix_len"]),
                "steps": int(ckpt.get("steps", 50000)),
                "total_params": int(ckpt.get("total_params", 0)),
                "non_emb_params": int(ckpt.get("non_emb_params", 0)),
            },
        }
        self._fren_v2_models[variant] = bundle
        self.fren_v2_device_name = str(dev)
        self.fren_v2_loaded = True
        return bundle, round((time.perf_counter() - t0) * 1000.0, 1)

    def _run_fren_v2_single(
        self,
        variant: str,
        french: str,
        ref_clean: str,
        decode_mode: str,
        soft_ema: bool,
        soft_omp: bool,
        hard_l0: bool,
        soft_ema_temp: float | None,
        soft_omp_temp: float | None,
        cfg_scale: float,
        ctc_dedup: bool = True,
    ) -> dict[str, Any]:
        bundle, first_load_ms = self._ensure_fren_v2_loaded(variant)
        dev = bundle["device"]
        tok = self._fren_v2_tok
        s1 = bundle["s1"]
        gen = bundle["gen"]
        eos_id = bundle["eos_id"]
        pad_id = bundle["pad_id"]
        meta = bundle["meta"]
        prefix_len = int(meta["prefix_len"])
        has_omp = any(k == "omp" for k in meta["level_kinds"])

        # Track 2A optimal zero-training soft temperatures:
        # At CFG=0 (1x speed), k8_s2_v2k peaks at T_ema=0.85 / T_omp=0.70 (+0.32 BLEU, -7.9% PPL).
        # At CFG>0 (which implicitly sharpens logits by 1+w), 1.0 / 0.5 stays optimal.
        if soft_ema_temp is None:
            eff_ema_temp = 0.85 if (variant == "k8_s2_v2k" and cfg_scale == 0.0) else 1.0
        else:
            eff_ema_temp = float(max(0.1, min(soft_ema_temp, 1.5)))
        if soft_omp_temp is None:
            eff_omp_temp = 0.70 if (variant == "k8_s2_v2k" and cfg_scale == 0.0) else 0.5
        else:
            eff_omp_temp = float(max(0.1, min(soft_omp_temp, 1.5)))

        self._sync_device(dev)
        t0 = time.perf_counter()
        src_ids = tok(
            french.strip(),
            add_special_tokens=False,
            truncation=True,
            max_length=prefix_len,
        )["input_ids"]
        n_src_tokens = len(src_ids)
        if n_src_tokens == 0:
            raise ValueError("French source text encoded to zero tokens.")
        padded = src_ids + [pad_id] * (prefix_len - n_src_tokens)
        prefix = torch.tensor([padded], dtype=torch.long)

        _, traj_ids = generate_v2_batch(
            gen,
            s1,
            prefix,
            pad_id,
            dev,
            bundle["dicts"],
            soft_ema=soft_ema,
            soft_ema_temp=eff_ema_temp,
            soft_omp=(soft_omp and has_omp),
            soft_omp_temp=eff_omp_temp,
            coherence_thresh=float(meta["coherence_thresh"]),
            hard_l0=hard_l0,
            cfg_scale=cfg_scale,
            cfg_omp=True,
            eos_id=eos_id,
            return_trajectory=True,
        )

        level_texts = [decode_qwen_ids(tok, step_ids[0], eos_id, pad_id) for step_ids in traj_ids]
        if ctc_dedup and traj_ids:
            dedup_ids = _collapse_adjacent_tokens(traj_ids[-1][0], eos_id=eos_id, pad_id=pad_id)
            level_texts[-1] = decode_qwen_ids(tok, torch.tensor(dedup_ids, dtype=torch.long), eos_id, pad_id)
        final_text = level_texts[-1]
        level_bleus = [_sentence_bleu4(ref_clean, lt) for lt in level_texts] if ref_clean else [None] * len(level_texts)
        bleu4 = level_bleus[-1] if ref_clean else None
        self._sync_device(dev)
        translate_ms = round((time.perf_counter() - t0) * 1000.0, 1)

        return {
            "variant": variant,
            "elapsed_ms": translate_ms,
            "first_load_ms": first_load_ms,
            "device": self.fren_v2_device_name,
            "n_src_tokens": n_src_tokens,
            "levels": list(meta["levels"]),
            "level_kinds": list(meta["level_kinds"]),
            "sparsity": int(meta["sparsity"]),
            "level_texts": level_texts,
            "level_bleus": level_bleus,
            "translation": final_text,
            "bleu4": bleu4,
            "decode_mode": decode_mode,
            "soft_ema_temp": eff_ema_temp,
            "soft_omp_temp": eff_omp_temp,
            "cfg_scale": cfg_scale,
            "ctc_dedup": bool(ctc_dedup),
            "steps": int(meta["steps"]),
            "total_params_M": round(float(meta["total_params"]) / 1e6, 2),
            "non_emb_params_M": round(float(meta["non_emb_params"]) / 1e6, 2),
        }

    @torch.inference_mode()
    def translate_fren_v2(
        self,
        french: str,
        reference: str = "",
        variant: str = "",
        decode_mode: str = "hard_l0_soft_all",
        soft_ema_temp: float | None = None,
        soft_omp_temp: float | None = None,
        cfg_scale: float = 0.0,
        compare: bool = False,
        ctc_dedup: bool = True,
    ) -> dict[str, Any]:
        if not french.strip():
            raise ValueError("French source text must not be empty.")
        if not variant:
            variant = self.fren_v2_variants[0] if self.fren_v2_variants else "k8_s2_v2k"
        if variant not in ("k7_s4", "k11_ema", "k8_s2_v2k"):
            raise ValueError(f"Unsupported Fr->En v2 variant: {variant!r}")
        mode_map = {
            "hard_l0_soft_all": (True, True, True),
            "soft_all": (True, True, False),
            "soft_ema": (True, False, False),
            "hard": (False, False, False),
        }
        if decode_mode not in mode_map:
            raise ValueError(f"Unsupported decode_mode: {decode_mode!r}")
        soft_ema, soft_omp, hard_l0 = mode_map[decode_mode]
        cfg_scale = float(max(0.0, min(cfg_scale, 1.5)))
        ref_clean = reference.strip()

        with _MPS_LOCK:
            primary = self._run_fren_v2_single(
                variant, french, ref_clean, decode_mode,
                soft_ema, soft_omp, hard_l0, soft_ema_temp, soft_omp_temp, cfg_scale,
                ctc_dedup=ctc_dedup,
            )
            if compare:
                if variant == "k11_ema":
                    partner = "k8_s2_v2k" if "k8_s2_v2k" in self.fren_v2_variants else "k7_s4"
                else:
                    partner = "k11_ema"
                if partner in self.fren_v2_variants:
                    primary["comparison"] = self._run_fren_v2_single(
                        partner, french, ref_clean, decode_mode,
                        soft_ema, soft_omp, hard_l0, soft_ema_temp, soft_omp_temp, cfg_scale,
                        ctc_dedup=ctc_dedup,
                    )
            return primary

    def domain_reconstruct(self, text: str) -> dict[str, Any]:
        return self.domain.reconstruct(text)

    def domain_perturb(self, text: str, eps: float, seed: int, mode: str) -> dict[str, Any]:
        return self.domain.perturb(text, eps, seed, mode)

    def domain_generate(self, seed: int, temperature: float) -> dict[str, Any]:
        return self.domain.generate(seed, temperature)

    def metadata(self) -> dict[str, Any]:
        fren_summaries = {
            "k8_s2_v2k": {
                "variant": "k8_s2_v2k",
                "label": "SNCM K=8 v3 (6 EMA + 2 OMP s=2, V_omp=2048)",
                "levels": [1, 4, 8, 14, 22, 32, 48, 64],
                "level_kinds": ["ema", "ema", "ema", "ema", "ema", "ema", "omp", "omp"],
                "sparsity": 2,
                "steps": 50000,
                "total_params_M": 173.25,
                "non_emb_params_M": 115.00,
                "bleu_hard": 17.81,
                "bleu_soft_ema": 21.02,
                "bleu_soft_all": 21.25,
                "bleu_lc_soft_all": 21.94,
                "bleu_hard_l0_soft_all": 21.11,
                "bleu_lc_hard_l0_soft_all": 21.80,
                "bleu_soft_all_cfg025": 21.79,
                "bleu_lc_soft_all_cfg025": 22.51,
                "bleu_soft_all_ctc": 21.83,
                "bleu_soft_all_cfg025_ctc": 22.34,
                "bleu_mbr8_cfg025": 22.86,
                "bleu_hard_l0_cfg025": 21.50,
                "bleu_lc_hard_l0_cfg025": 22.26,
                "chrf_soft_all": 48.55,
                "chrf_soft_all_cfg025": 49.19,
                "chrf_hard_l0_soft_all": 48.23,
                "chrf_hard_l0_cfg025": 48.85,
                "rep_pct": 2.4,
                "rep_hard_l0_pct": 2.1,
                "l40s_ms_per_sent": 3.14,
            },
            "k7_s4": {
                "variant": "k7_s4",
                "label": "SNCM K=7 v2 (5 EMA + 2 OMP s=4)",
                "levels": [1, 4, 8, 16, 28, 44, 64],
                "level_kinds": ["ema", "ema", "ema", "ema", "ema", "omp", "omp"],
                "sparsity": 4,
                "steps": 60000,
                "total_params_M": 197.28,
                "non_emb_params_M": 139.04,
                "bleu_hard": 14.84,
                "bleu_soft_all": 16.48,
                "bleu_hard_l0_soft_all": 17.37,
                "bleu_lc_hard_l0_soft_all": 17.89,
                "bleu_hard_l0_cfg05": 17.38,
                "bleu_lc_hard_l0_cfg05": 17.97,
                "chrf_hard_l0_soft_all": 43.84,
                "chrf_hard_l0_cfg05": 44.90,
                "rep_pct": 5.3,
                "l40s_ms_per_sent": 2.83,
            },
            "k11_ema": {
                "variant": "k11_ema",
                "label": "EMA K=11 Baseline (11 EMA)",
                "levels": [1, 4, 8, 14, 20, 26, 32, 40, 48, 56, 64],
                "level_kinds": ["ema"] * 11,
                "sparsity": 1,
                "steps": 50000,
                "total_params_M": 178.55,
                "non_emb_params_M": 120.31,
                "bleu_hard": 17.72,
                "bleu_soft_all": 20.35,
                "bleu_hard_l0_soft_all": 20.96,
                "bleu_lc_hard_l0_soft_all": 21.58,
                "bleu_hard_l0_cfg025": 21.12,
                "bleu_lc_hard_l0_cfg025": 21.79,
                "chrf_hard_l0_soft_all": 47.09,
                "chrf_hard_l0_cfg025": 47.78,
                "rep_pct": 1.8,
                "l40s_ms_per_sent": 4.23,
            },
        }
        primary_key = "k8_s2_v2k" if "k8_s2_v2k" in self.fren_v2_variants else "k7_s4"
        return {
            "official_available": self.official_available,
            "official_loaded": self.official_loaded,
            "official_device": self.official_device_name,
            "fren_v2_available": self.fren_v2_available,
            "fren_v2_loaded": self.fren_v2_loaded,
            "fren_v2_variants": list(self.fren_v2_variants),
            "fren_v2_device": self.fren_v2_device_name,
            "fren_v2_presets": self.fren_v2_presets,
            "fren_v2_test_count": len(self._fren_v2_test_pool) or len(self.fren_v2_presets),
            "fren_v2_summary": fren_summaries[primary_key],
            "fren_v2_summaries": fren_summaries,
            "domain_available": self.domain_available,
            "domain_variants": self.active_domain_specs,
            "presets": self.presets,
            "full_table": WMT14_FULL_TABLE,
            "tier1_n300": self.tier1_n300,
        }
