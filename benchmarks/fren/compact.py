"""Restrict a quantized browser graph's output rows without changing input IDs."""

import argparse
import json
from pathlib import Path
import numpy as np
import onnx


def restrict(model, ids):
    graph = model.graph
    prefix = "codec.decoder.output_layer.weight."
    weights = {
        x.name[len(prefix) :]: x for x in graph.initializer if x.name.startswith(prefix)
    }
    if set(weights) != {"q", "scale"} or len(graph.output) != 1:
        raise ValueError("expected row-quantized SNCM decoder")
    if ids.ndim != 1 or not np.issubdtype(ids.dtype, np.integer) or not len(ids):
        raise ValueError("expected integer vocabulary IDs")
    if np.any(ids[1:] <= ids[:-1]) or ids[0] < 0 or ids[-1] >= weights["q"].dims[0]:
        raise ValueError("expected sorted unique IDs in range")
    for tensor in weights.values():
        selected = onnx.numpy_helper.to_array(tensor)[ids]
        tensor.CopyFrom(onnx.numpy_helper.from_array(selected, tensor.name))
    # Keep English output IDs in the original Qwen namespace.
    output = graph.output[0].name
    if list(graph.node[-1].output) != [output]:
        raise ValueError("expected final token ID output")
    graph.node[-1].output[0] = "compact_ids"
    graph.initializer.append(
        onnx.numpy_helper.from_array(ids.astype("int32"), "output_ids")
    )
    graph.node.append(
        onnx.helper.make_node("Gather", ["output_ids", "compact_ids"], [output])
    )
    onnx.checker.check_model(model)


def main():
    root = Path(__file__).resolve().parents[2]
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--distilled", action="store_true")
    group.add_argument("--scaled-seed", type=int)
    args = parser.parse_args()
    distilled = args.distilled
    out = root / "artifacts/fren_pilot"
    base = out / "distilled" if distilled else root / "web/model"
    if args.scaled_seed is not None:
        base = out / "scale" / f"export-{args.scaled_seed}"
    ids = np.load(out / "ids_32768.npy")
    info = json.loads((base / "manifest.json").read_text())
    if not {info["pad"], info["eos"]}.issubset(ids):
        raise ValueError("missing special tokens")
    model = onnx.load_from_string(
        b"".join((base / f).read_bytes() for f in info["files"])
    )
    restrict(model, ids)
    data = model.SerializeToString()
    block = 32 * 1024**2
    dest = out / ("distilled_compact" if distilled else "compact")
    if args.scaled_seed is not None:
        dest = out / "scale" / f"compact-{args.scaled_seed}"
    dest.mkdir(exist_ok=True)
    files = []
    for i in range(0, len(data), block):
        files.append(f"part-{len(files)}.bin")
        (dest / files[-1]).write_bytes(data[i : i + block])
    print("Graph bytes", info["size"], "->", len(data))
    info.update(files=files, size=len(data))
    (dest / "manifest.json").write_text(json.dumps(info))


if __name__ == "__main__":
    main()
