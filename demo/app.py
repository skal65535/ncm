"""Interactive web playground comparing NCM Baseline (EMA) vs. OMP variants
against our strongest result: `track_hybrid_signed` (EMA 0-7 + signed OMP 8-11).

Runs locally using Python's standard library HTTP server + the repo's PyTorch models.
"""

from __future__ import annotations

import argparse
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
from pathlib import Path
import sys
import time
from typing import Any
from urllib.parse import urlparse

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from demo.runtimes import (  # noqa: E402, F401
    DEFAULT_SCRATCH,
    DemoRuntime,
    LargeTSRuntime,
    SmallCodecLabRuntime,
    SudokuRuntime,
    WMT14Runtime,
    XSumRuntime,
    _sentence_bleu4,
    _text_metrics,
)

STATIC_DIR = Path(__file__).resolve().parent / "static"
MAX_BODY_BYTES = 1_048_576  # 1 MiB cap on incoming JSON payloads

_STATIC_FILES: dict[str, tuple[str, str]] = {
    "/": ("index.html", "text/html; charset=utf-8"),
    "/index.html": ("index.html", "text/html; charset=utf-8"),
    "/live": ("live.html", "text/html; charset=utf-8"),
    "/live.html": ("live.html", "text/html; charset=utf-8"),
    "/static/styles.css": ("styles.css", "text/css; charset=utf-8"),
    "/static/app.js": ("app.js", "application/javascript; charset=utf-8"),
    "/static/live.css": ("live.css", "text/css; charset=utf-8"),
    "/static/live.js": ("live.js", "application/javascript; charset=utf-8"),
}


class PayloadTooLargeError(Exception):
    """Raised when an HTTP POST body exceeds MAX_BODY_BYTES."""


class _ReusableThreadingHTTPServer(ThreadingHTTPServer):
    allow_reuse_address = True
    daemon_threads = True


def make_handler(
    runtime: DemoRuntime,
    xsum_runtime: XSumRuntime,
    ts_large_runtime: LargeTSRuntime,
    wmt14_runtime: WMT14Runtime,
    sudoku_runtime: SudokuRuntime | None = None,
):
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, fmt: str, *args: Any) -> None:
            return

        def _send_bytes(
            self,
            raw: bytes,
            content_type: str,
            status: int = HTTPStatus.OK,
            no_store: bool = False,
        ) -> None:
            try:
                self.send_response(status)
                self.send_header("Content-Type", content_type)
                self.send_header("Content-Length", str(len(raw)))
                if no_store:
                    self.send_header("Cache-Control", "no-store")
                self.end_headers()
                self.wfile.write(raw)
            except (BrokenPipeError, ConnectionResetError):
                return

        def _send_json(self, obj: Any, status: int = HTTPStatus.OK) -> None:
            raw = json.dumps(obj).encode("utf-8")
            self._send_bytes(raw, "application/json; charset=utf-8", status=status, no_store=True)

        def _read_json(self) -> dict[str, Any]:
            raw_len = self.headers.get("Content-Length", "0")
            try:
                n = int(raw_len)
            except ValueError as exc:
                raise ValueError(f"Invalid Content-Length header: {raw_len!r}") from exc
            if n < 0:
                raise ValueError("Content-Length must be non-negative.")
            if n > MAX_BODY_BYTES:
                raise PayloadTooLargeError(f"Request body exceeds {MAX_BODY_BYTES} bytes.")
            raw = self.rfile.read(n) if n > 0 else b"{}"
            data = json.loads(raw.decode("utf-8"))
            if not isinstance(data, dict):
                raise ValueError("JSON request body must be an object.")
            return data

        def do_GET(self) -> None:
            path = urlparse(self.path).path
            if path in _STATIC_FILES:
                filename, content_type = _STATIC_FILES[path]
                file_path = STATIC_DIR / filename
                if not file_path.is_file():
                    self._send_json({"error": f"missing static asset: {filename}"}, HTTPStatus.NOT_FOUND)
                    return
                self._send_bytes(file_path.read_bytes(), content_type)
            elif path == "/api/meta":
                self._send_json(runtime.metadata())
            elif path == "/api/xsum/meta":
                self._send_json(xsum_runtime.metadata())
            elif path == "/api/ts_large/meta":
                self._send_json(ts_large_runtime.metadata())
            elif path == "/api/wmt14/meta":
                self._send_json(wmt14_runtime.metadata())
            elif path == "/api/wmt14/fren/random":
                self._send_json(wmt14_runtime.random_fren_v2_example())
            elif path == "/api/sudoku/meta":
                self._send_json(
                    sudoku_runtime.metadata() if sudoku_runtime is not None else {"available": False, "presets": []}
                )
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
                    raw_tail = body.get("tail_temperature", None)
                    tail_temp = None if raw_tail is None else float(raw_tail)
                    self._send_json(
                        xsum_runtime.summarize(
                            str(body.get("article", "")),
                            reference=str(body.get("reference", "")),
                            temperature=float(body.get("temperature", 0.0)),
                            tail_temperature=tail_temp,
                            top_p=float(body.get("top_p", 0.9)),
                            seed=int(body.get("seed", 42)),
                        )
                    )
                elif path == "/api/xsum/official":
                    self._send_json(
                        xsum_runtime.summarize_official(
                            str(body.get("article", "")),
                            reference=str(body.get("reference", "")),
                            temperature=float(body.get("temperature", 1.0)),
                            soft_decisions=bool(body.get("soft_decisions", True)),
                            seed=int(body.get("seed", 42)),
                            run_omp_probe=bool(body.get("run_omp_probe", True)),
                        )
                    )
                elif path == "/api/xsum/xray":
                    raw_tail = body.get("tail_temperature", 0.0)
                    tail_temp = None if raw_tail is None else float(raw_tail)
                    self._send_json(
                        xsum_runtime.xray(
                            str(body.get("article", "")),
                            reference=str(body.get("reference", "")),
                            variant=str(body.get("variant", "s4_k5_coupled_s0")),
                            temperature=float(body.get("temperature", 0.7)),
                            tail_temperature=tail_temp,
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
                            mode=str(body.get("mode", "probe")),
                        )
                    )
                elif path == "/api/wmt14/translate":
                    self._send_json(
                        wmt14_runtime.translate(
                            str(body.get("german", "")),
                            reference=str(body.get("reference", "")),
                            temperature=float(body.get("temperature", 0.85)),
                            top_k=int(body.get("top_k", 1)),
                            soft_decisions=bool(body.get("soft_decisions", True)),
                            seed=int(body.get("seed", 42)),
                            run_omp_probe=bool(body.get("run_omp_probe", True)),
                        )
                    )
                elif path == "/api/wmt14/fren/translate":
                    raw_te = body.get("soft_ema_temp")
                    raw_to = body.get("soft_omp_temp")
                    self._send_json(
                        wmt14_runtime.translate_fren_v2(
                            str(body.get("french", "")),
                            reference=str(body.get("reference", "")),
                            variant=str(body.get("variant") or ""),
                            decode_mode=str(body.get("decode_mode", "hard_l0_soft_all")),
                            soft_ema_temp=float(raw_te) if raw_te is not None else None,
                            soft_omp_temp=float(raw_to) if raw_to is not None else None,
                            cfg_scale=float(body.get("cfg_scale", 0.0)),
                            compare=bool(body.get("compare", False)),
                            ctc_dedup=bool(body.get("ctc_dedup", True)),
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
                elif path == "/api/sudoku/solve":
                    if sudoku_runtime is None:
                        self._send_json({"error": "Sudoku runtime not configured"}, HTTPStatus.NOT_FOUND)
                        return
                    self._send_json(
                        sudoku_runtime.solve(
                            str(body.get("puzzle", "")),
                            solution=str(body.get("solution", "")),
                            soft_temperature=float(body.get("soft_temperature", 3.75)),
                            soft_decisions=bool(body.get("soft_decisions", True)),
                            run_omp_probe=bool(body.get("run_omp_probe", True)),
                        )
                    )
                else:
                    self._send_json({"error": "not found"}, HTTPStatus.NOT_FOUND)
            except PayloadTooLargeError as exc:
                self._send_json({"error": str(exc)}, HTTPStatus.REQUEST_ENTITY_TOO_LARGE)
            except (json.JSONDecodeError, ValueError, TypeError) as exc:
                self._send_json({"error": str(exc)}, HTTPStatus.BAD_REQUEST)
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
    parser.add_argument("--fren-v2-dir", type=Path, default=ROOT / "artifacts" / "wmt14_fren_v2")
    parser.add_argument("--sudoku-dir", type=Path, default=ROOT / "artifacts" / "sudoku" / "hard")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8765)
    args = parser.parse_args()

    t0 = time.perf_counter()
    print(f"Loading TinyStories toy lab from {args.ckpt_dir}...", flush=True)
    runtime = DemoRuntime(args.ckpt_dir)
    print(f"Loading Large XSum checkpoints from {args.xsum_dir}...", flush=True)
    xsum_runtime = XSumRuntime(args.xsum_dir)
    print(f"Loading Large TinyStories checkpoints from {args.ts_large_dir}...", flush=True)
    ts_large_runtime = LargeTSRuntime(args.ts_large_dir)
    print(f"Loading WMT14 Domain Lab + configuring Official 264M & Fr->En SNCM from {args.wmt14_dir}...", flush=True)
    wmt14_runtime = WMT14Runtime(args.ckpt_dir, args.wmt14_dir, args.wmt14_data_dir, fren_v2_dir=args.fren_v2_dir)
    sudoku_runtime = SudokuRuntime(args.sudoku_dir)
    print(
        f"Ready in {time.perf_counter() - t0:.2f}s "
        f"(TS-Toy={'ON (' + str(len(runtime.active_specs)) + ' models)' if runtime.available else 'OFF'}, "
        f"XSum={'ON on ' + xsum_runtime.device_name if xsum_runtime.available else 'OFF'}, "
        f"XSum-Official={'LAZY on ' + xsum_runtime.official_device_name if xsum_runtime.official_available else 'OFF'}, "
        f"TS-Large={'ON (' + str(len(ts_large_runtime.active_specs)) + ' models on ' + ts_large_runtime.device_name + ')' if ts_large_runtime.available else 'OFF'}, "
        f"WMT14-Domain={'ON (' + str(len(wmt14_runtime.active_domain_specs)) + ' models)' if wmt14_runtime.domain_available else 'OFF'}, "
        f"WMT14-Official={'LAZY on ' + wmt14_runtime.official_device_name if wmt14_runtime.official_available else 'OFF'}, "
        f"WMT14-FrEn-v2={'LAZY (' + ','.join(wmt14_runtime.fren_v2_variants) + ' on ' + wmt14_runtime.fren_v2_device_name + ')' if wmt14_runtime.fren_v2_available else 'OFF'}, "
        f"Sudoku={'LAZY on ' + sudoku_runtime.device_name if sudoku_runtime.available else 'OFF'}). "
        f"Open http://{args.host}:{args.port}",
        flush=True,
    )

    server = _ReusableThreadingHTTPServer(
        (args.host, args.port),
        make_handler(runtime, xsum_runtime, ts_large_runtime, wmt14_runtime, sudoku_runtime),
    )
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
