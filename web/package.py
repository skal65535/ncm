"""Copy the active model and browser assets into a fresh static directory."""
import json
import shutil
import sys
from pathlib import Path

root = Path(__file__).resolve().parent
out = Path(sys.argv[1])
out.mkdir()
if (root / "model/tokens.json").read_bytes() != (root / "ncm/tokens.json").read_bytes():
    raise ValueError("SNCM and NCM need the same tokenizer")
files = ["index.html", "constitution.mjs", "constitution.txt", "worker.mjs", "text.mjs", "app.mjs", "serve.mjs", "opus.mjs"]
files += ["runtime/" + name for name in ("ort.webgpu.min.mjs", "transformers.min.js",
          "ort-wasm-simd-threaded.jsep.mjs", "ort-wasm-simd-threaded.jsep.wasm",
          "ort-wasm-simd-threaded.asyncify.mjs", "ort-wasm-simd-threaded.asyncify.wasm")]
files.append("model/tokens.json")
for directory in ("model", "ncm"):
    manifest = json.loads((root / directory / "manifest.json").read_text())
    files += [directory + "/" + name for name in ["manifest.json", *manifest["files"]]]
for name in files:
    (out / name).parent.mkdir(exist_ok=True)
    src = root / name
    shutil.copyfile(src, out / name)
shutil.copyfile(root.parent / "benchmarks/fren/declaration.txt", out / "declaration.txt")
files.append("declaration.txt")
print(sum((out / name).stat().st_size for name in files), "bytes")
