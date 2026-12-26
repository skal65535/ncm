"""Evaluate the validation-selected teacher-only run at both vocabulary sizes."""

import argparse
import json

import torch

from student import load, evaluate
from teacher import OUT
from analysis import interval, read


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scaled-seed", type=int)
    seed = parser.parse_args().scaled_seed
    name = "teacher" if seed is None else f"scale/teacher-100000-{seed}"
    ctx = load()
    gen = ctx[-1][1]
    gen.load_state_dict(
        torch.load(OUT / f"{name}.pt", map_location="cpu", weights_only=True)
    )
    results = evaluate(ctx, "test", (32768,))
    (
        OUT
        / (
            f"scale/test-100000-{seed}.json"
            if seed is not None
            else "teacher_test.json"
        )
    ).write_text(json.dumps(results, ensure_ascii=False))
    baseline = read("student_test")["151680"]["predictions"]
    for k, item in results.items():
        print(
            k,
            "vs frozen",
            interval(baseline, item["predictions"], ctx[2]["test_references"]),
        )
        if seed is not None:
            pilot = read("teacher_test")[str(k)]["predictions"]
            print(
                k,
                "vs pilot",
                interval(pilot, item["predictions"], ctx[2]["test_references"]),
            )
    print(
        "shortlist vs full after distillation",
        interval(
            results[151680]["predictions"],
            results[32768]["predictions"],
            ctx[2]["test_references"],
        ),
    )
