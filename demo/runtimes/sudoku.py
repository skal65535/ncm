from __future__ import annotations

import time
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F
from omegaconf import OmegaConf

from demo.variants.sudoku import (
    SUDOKU_PRESETS,
)

from . import official
from .common import (
    _MPS_LOCK,
    ROOT,
    _pick_demo_device,
    logger,
)


class SudokuRuntime:
    """Lazy-loaded Official Stanford 40M Sudoku-Hard NCM solver + 1-NN vs. 4-Atom OMP probe."""

    def __init__(self, art_dir: Path):
        self.art_dir = art_dir
        self.available = (
            official.available
            and (art_dir / "generator.pt").exists()
            and (art_dir / "tokenizer.pt").exists()
            and (ROOT / "configs" / "eval" / "sudoku-hard.yaml").exists()
        )
        self.loaded = False
        self.device_name = str(_pick_demo_device())
        self.presets = list(SUDOKU_PRESETS)
        self._cfg: Any = None
        self._codec: Any = None
        self._model: Any = None
        self._pre: Any = None
        self._device: Any = None
        self._omp_cache: dict[tuple[int, int], Any] = {}

    @staticmethod
    def _sync_device(dev: torch.device) -> None:
        if dev.type == "mps":
            torch.mps.synchronize()
        elif dev.type == "cuda":
            torch.cuda.synchronize()

    @staticmethod
    def _normalize_grid81(text: str) -> str:
        cleaned = []
        for ch in str(text or ""):
            if ch in "123456789":
                cleaned.append(ch)
            elif ch in "0._":
                cleaned.append("0")
        grid = "".join(cleaned)
        if len(grid) != 81:
            raise ValueError(f"Sudoku grid must contain exactly 81 cells (digits 1-9 or 0/./_ for blanks); got {len(grid)}.")
        return grid

    @staticmethod
    def _is_valid_sudoku(grid81: str) -> bool:
        if len(grid81) != 81 or any(c not in "123456789" for c in grid81):
            return False
        target = set("123456789")
        for r in range(9):
            if set(grid81[r * 9 : (r + 1) * 9]) != target:
                return False
        for c in range(9):
            if {grid81[r * 9 + c] for r in range(9)} != target:
                return False
        for br in range(0, 9, 3):
            for bc in range(0, 9, 3):
                box = {grid81[(br + dr) * 9 + (bc + dc)] for dr in range(3) for dc in range(3)}
                if box != target:
                    return False
        return True

    @staticmethod
    def _find_conflicts(grid81: str) -> list[int]:
        """Return cell indices participating in duplicate-digit row/col/box conflicts."""
        bad: set[int] = set()
        if len(grid81) != 81:
            return []
        for r in range(9):
            seen: dict[str, int] = {}
            for c in range(9):
                idx = r * 9 + c
                d = grid81[idx]
                if d in "123456789":
                    if d in seen:
                        bad.add(idx)
                        bad.add(seen[d])
                    seen[d] = idx
        for c in range(9):
            seen = {}
            for r in range(9):
                idx = r * 9 + c
                d = grid81[idx]
                if d in "123456789":
                    if d in seen:
                        bad.add(idx)
                        bad.add(seen[d])
                    seen[d] = idx
        for br in range(0, 9, 3):
            for bc in range(0, 9, 3):
                seen = {}
                for dr in range(3):
                    for dc in range(3):
                        idx = (br + dr) * 9 + (bc + dc)
                        d = grid81[idx]
                        if d in "123456789":
                            if d in seen:
                                bad.add(idx)
                                bad.add(seen[d])
                            seen[d] = idx
        return sorted(bad)

    @staticmethod
    def _ids_to_grid81(ids: list[int]) -> str:
        if len(ids) < 89:
            return "0" * 81
        out = []
        for r in range(9):
            for c in range(9):
                v = int(ids[r * 10 + c])
                out.append(str(v) if 1 <= v <= 9 else "0")
        return "".join(out)

    def _ensure_loaded(self) -> float:
        if self.loaded:
            return 0.0
        if not self.available:
            raise RuntimeError("Official Sudoku checkpoints are not available in artifacts/sudoku/hard/.")
        t0 = time.perf_counter()
        cfg = OmegaConf.load(ROOT / "configs" / "eval" / "sudoku-hard.yaml")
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
        self._cfg = cfg
        self._codec = codec
        self._model = model
        self._pre = tok.pre_tokenizer
        self._device = dev
        self.device_name = str(dev)
        self.loaded = True
        return round((time.perf_counter() - t0) * 1000.0, 1)

    @torch.no_grad()
    def _run_omp_probe(self, target_grid81: str) -> dict[str, Any]:
        codec = self._codec
        vq = codec.vq
        pre = self._pre
        dev = self._device
        levels = [int(lv) for lv in vq.levels]
        num_levels = len(levels)
        L = levels[-1]

        sol_rows = "|".join(target_grid81[i : i + 9] for i in range(0, 81, 9))
        sol_ids = pre.encode(sol_rows)
        x_tok = torch.tensor([sol_ids], dtype=torch.long, device=dev)
        z = codec.encode_z(x_tok).float()

        for i in range(num_levels):
            emb_w = vq.embeddings[i].weight.float()
            V_i, C = emb_w.shape
            if (i, 4) not in self._omp_cache:
                D_norm = F.normalize(emb_w, p=2, dim=-1)
                omp = official.BatchedCholeskyOMP(num_atoms=V_i, dim=C, sparsity=4, eps=1e-4, signed=False).to(dev)
                omp.dictionary.data.copy_(D_norm)
                omp.eval()
                self._omp_cache[(i, 4)] = omp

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
            idx_1nn = torch.argmin(vq._distances(u_flat, emb_w, i), dim=1)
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
            if i == 0:
                # Keep the coarse 1-position global anchor as 1-NN (hybrid SNCM) so
                # antipodal OMP weights on the large-norm L0 embedding never push z_hat OOD.
                idx_s4_l0 = torch.argmin(vq._distances(flat_s4_itad.reshape(-1, C), emb_w, i), dim=1)
                u_hat_s4_casc = emb_w[idx_s4_l0].view(1, level, C)
            else:
                u_hat_s4_casc, _, _ = self._omp_cache[(i, 4)](flat_s4_itad)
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
            if i == 0:
                rel_s4 = rel_1nn
            else:
                u_hat_s4_shared, _, _ = self._omp_cache[(i, 4)](flat_in_itad)
                rel_s4 = float(((u_flat - u_hat_s4_shared.reshape(-1, C)) ** 2).mean() / u_norm_sq)

            pred_1nn = self._ids_to_grid81(codec.decoder(z_hat_1nn).argmax(-1)[0].tolist())
            pred_s4 = self._ids_to_grid81(codec.decoder(z_hat_s4).argmax(-1)[0].tolist())
            cells_1nn = sum(a == b for a, b in zip(target_grid81, pred_1nn))
            cells_s4 = sum(a == b for a, b in zip(target_grid81, pred_s4))

            per_level.append({
                "level_idx": i,
                "level_len": int(level),
                "cum_positions": int(cum_positions),
                "rel_mse_1nn": round(rel_1nn, 4),
                "rel_mse_s4": round(rel_s4, 4),
                "drop_s4_pct": round((1.0 - rel_s4 / max(rel_1nn, 1e-8)) * 100.0, 1),
                "cells_1nn": int(cells_1nn),
                "cells_s4": int(cells_s4),
                "acc_1nn_pct": round(cells_1nn / 81.0 * 100.0, 1),
                "acc_s4_pct": round(cells_s4 / 81.0 * 100.0, 1),
                "ms_1nn": round(ms_1nn, 2),
                "ms_s4": round(ms_s4, 2),
                "cum_ms_1nn": round(cum_ms_1nn, 1),
                "cum_ms_s4": round(cum_ms_s4, 1),
                "grid_1nn": pred_1nn,
                "grid_s4": pred_s4,
            })

        mean_1nn = sum(r["rel_mse_1nn"] for r in per_level) / len(per_level)
        mean_s4 = sum(r["rel_mse_s4"] for r in per_level) / len(per_level)
        idx_100_1nn = next((i for i, r in enumerate(per_level) if r["cells_1nn"] == 81), num_levels - 1)
        idx_100_s4 = next((i for i, r in enumerate(per_level) if r["cells_s4"] == 81), num_levels - 1)
        return {
            "target_grid": target_grid81,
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
        }

    @torch.inference_mode()
    def solve(
        self,
        puzzle: str,
        solution: str = "",
        soft_temperature: float = 3.75,
        soft_decisions: bool = True,
        run_omp_probe: bool = True,
    ) -> dict[str, Any]:
        puzzle81 = self._normalize_grid81(puzzle)
        ref81 = self._normalize_grid81(solution) if solution and solution.strip() else ""
        n_clues = sum(1 for c in puzzle81 if c != "0")

        with _MPS_LOCK:
            first_load_ms = self._ensure_loaded()
            pre = self._pre
            codec = self._codec
            model = self._model
            dev = self._device
            self._sync_device(dev)
            t0 = time.perf_counter()

            rows = "|".join(puzzle81[i : i + 9] for i in range(0, 81, 9))
            prompt_ids = pre.encode("<BOS>" + rows + "<BOS>")
            prefix = torch.tensor([prompt_ids], dtype=torch.long, device=dev)
            soft = bool(soft_decisions)
            soft_temp = float(max(0.1, min(soft_temperature, 10.0)))
            levels = [int(lv) for lv in codec.vq.levels]

            _, latents = model.generate(
                None,
                prefix,
                temperature=0.0,
                top_k=0,
                top_p=1.0,
                cfg_scale=0.0,
                soft_decisions=soft,
                soft_temperature=soft_temp if soft else 1.0,
                use_kv_cache=True,
                return_latent=True,
                return_trajectory=True,
            )

            level_grids = [
                self._ids_to_grid81(codec.decoder(latents[:, lvl_i]).argmax(-1)[0].tolist())
                for lvl_i in range(len(levels))
            ]
            final_grid = level_grids[-1]
            self._sync_device(dev)
            solve_ms = round((time.perf_counter() - t0) * 1000.0, 1)

            target_ref = ref81 or final_grid
            level_cells = [sum(a == b for a, b in zip(target_ref, g)) for g in level_grids]
            clue_overwrites = [
                {"idx": i, "given": puzzle81[i], "pred": final_grid[i]}
                for i in range(81)
                if puzzle81[i] != "0" and final_grid[i] != puzzle81[i]
            ]
            conflict_cells = self._find_conflicts(final_grid)
            clues_ok = len(clue_overwrites) == 0
            solved_valid = self._is_valid_sudoku(final_grid) and clues_ok
            exact_match = (final_grid == ref81) if ref81 else solved_valid

            probe = self._run_omp_probe(target_ref) if run_omp_probe else None

            return {
                "elapsed_ms": solve_ms,
                "first_load_ms": first_load_ms,
                "device": self.device_name,
                "puzzle": puzzle81,
                "reference": ref81,
                "n_clues": n_clues,
                "levels": levels,
                "level_grids": level_grids,
                "level_cells": level_cells,
                "solution": final_grid,
                "solved_valid": solved_valid,
                "exact_match": exact_match,
                "cells_correct": level_cells[-1],
                "conflict_cells": conflict_cells,
                "clue_overwrites": clue_overwrites,
                "soft_decisions": soft,
                "soft_temperature": soft_temp,
                "omp_probe": probe,
            }

    def metadata(self) -> dict[str, Any]:
        return {
            "available": self.available,
            "loaded": self.loaded,
            "device": self.device_name,
            "presets": self.presets,
        }
