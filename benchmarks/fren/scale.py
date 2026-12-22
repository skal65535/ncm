"""One-pass teacher experiments on a prefix of the 100k sample."""

import argparse
import copy
import json
import torch

from distill import fit, prepare, preencode_targets
from student import load, evaluate
from teacher import OUT
from retention import diagnostics


def pairs_from_shards(path, count):
    data = json.loads((path / "train.json").read_text())
    if not 1 <= count <= len(data["sources"]):
        raise ValueError("Invalid sample size")
    train = {key: values[:count] for key, values in data.items()}
    predictions = []
    for i in range(0, count, 128):
        part = json.loads((path / f"part-{i:06}.json").read_text())
        if part["sources"] != data["sources"][i : i + 128] or len(
            part["predictions"]
        ) != len(part["sources"]):
            raise ValueError(f"Unpaired teacher shard at {i}")
        predictions.extend(part["predictions"])
    return train, dict(
        split="train", sources=train["sources"], predictions=predictions[:count]
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("count", type=int)
    parser.add_argument("--seeds", nargs="+", type=int, default=[42, 43])
    args = parser.parse_args()
    path = OUT / "scale"
    pairs = pairs_from_shards(path, args.count)
    ctx = load()
    device, _, refs, _, (codec, gen, _, _) = ctx
    src, _, teacher = prepare(ctx, pairs)
    print("Retained", len(src), flush=True)
    labels = preencode_targets(
        codec, teacher, device, gen.level_kinds, 2, chunk_size=32
    )
    start = copy.deepcopy(gen.cpu().state_dict())
    gen.to(device)
    for seed in args.seeds:
        name = f"teacher-{args.count}-{seed}"
        dest = path / (name + ".json")
        if dest.exists():
            print("Already evaluated", name)
            continue
        gen.load_state_dict(start)
        fit(ctx, src, labels, name, seed)
        gen.eval()
        results = evaluate(ctx, "val", (32768,))
        for item in results.values():
            item["diagnostics"] = diagnostics(
                refs["val_sources"], refs["val_references"], item["predictions"]
            )
            print(name, item["diagnostics"], flush=True)
        torch.save(gen.state_dict(), path / (name + ".pt"))
        tmp = dest.with_suffix(".tmp")
        tmp.write_text(
            json.dumps(
                dict(seed=seed, retained=len(src), results=results), ensure_ascii=False
            )
        )
        tmp.replace(dest)


if __name__ == "__main__":
    main()
