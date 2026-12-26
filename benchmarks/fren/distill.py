"""Paired, one-pass Stage 2 fine-tuning pilot on human and teacher labels."""

import copy
import json

import torch
import torch.nn.functional as F

from sncm.generators.multi_atom import vq_targets_to_ncm_input
from student import load, evaluate
from teacher import OUT
from sncm.generators.translation import (
    TARGET_LEN,
    preencode_targets,
    _slice_cached_targets,
)


def prepare(ctx, pairs=None):
    _, data, refs, tok, _ = ctx
    if pairs is None:
        train = json.loads((OUT / "train.json").read_text())
        labels = json.loads((OUT / "opus_train.json").read_text())
    else:
        train, labels = pairs
    if labels["split"] != "train" or train["sources"] != labels["sources"]:
        raise ValueError("Teacher labels do not match training sources")
    held = set(refs["val_sources"] + refs["test_sources"])
    if held.intersection(train["sources"]):
        raise ValueError("Held-out source in training")
    idx = train["indices"]
    src = data["train_src"][idx]
    if (
        tok.batch_decode(
            src.tolist(), skip_special_tokens=True, clean_up_tokenization_spaces=False
        )
        != train["sources"]
    ):
        raise ValueError("Training indices do not match the token file")
    encoded = tok(labels["predictions"], add_special_tokens=False).input_ids
    if len(idx) != len(encoded):
        raise ValueError("Missing labels")
    keep = [i for i, row in enumerate(encoded) if 2 <= len(row) < TARGET_LEN]
    keep = keep[: len(keep) // 8 * 8]
    if not keep:
        raise ValueError("No complete batch")
    human = data["train_tgt"][idx][keep]
    teacher = torch.full_like(human, data["pad_id"])
    for j, i in enumerate(keep):
        ids = encoded[i] + [data["eos_id"]]
        teacher[j, : len(ids)] = torch.tensor(ids)
    return src[keep], human, teacher


def objective(gen, outputs, targets):
    loss = 0.0
    for size, kind, output, target in zip(
        gen.levels, gen.level_kinds, outputs, targets, strict=True
    ):
        weight = len(gen.levels) * size / sum(gen.levels)
        if kind == "omp":
            slots, alpha = output
            support, scales = target
            ce = sum(
                F.cross_entropy(x.flatten(0, 1), support[..., k].flatten())
                for k, x in enumerate(slots)
            ) / len(slots)
            loss += F.mse_loss(alpha.float(), scales.float())
        else:
            ce = F.cross_entropy(output.flatten(0, 1), target.flatten())
        loss += weight * ce
    return loss


def fit(ctx, src, targets, name, seed=42):
    device, data, _, _, (codec, gen, dictionaries, threshold) = ctx
    torch.manual_seed(seed)
    gen.train()
    gen.prefix_wte.requires_grad_(False)
    opt = torch.optim.AdamW(
        [p for p in gen.parameters() if p.requires_grad],
        lr=1e-5,
        betas=(0.9, 0.95),
        weight_decay=0.05,
    )
    pad = data["pad_id"]
    for step, indices in enumerate(torch.randperm(len(src)).split(8)):
        opt.zero_grad(set_to_none=True)
        batch = src[indices].long().to(device)
        labels = _slice_cached_targets(targets, gen.level_kinds, indices, device)
        with torch.no_grad():
            embedded = vq_targets_to_ncm_input(codec.vq, labels)
        x = torch.cat([gen.l0_query.expand(len(batch), -1, -1), embedded], dim=1)
        with torch.autocast(
            device_type=device.type, dtype=torch.bfloat16, enabled=device.type == "mps"
        ):
            outputs = gen(
                batch,
                x,
                labels,
                dictionaries,
                prefix_pad_mask=batch == pad,
                coherence_thresh=threshold,
            )
            loss = objective(gen, outputs, labels)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(gen.parameters(), 1.0, error_if_nonfinite=True)
        opt.step()
        if step % 25 == 0:
            print(name, step, loss.item(), flush=True)
    opt.zero_grad(set_to_none=True)


def main():
    ctx = load()
    device, _, _, _, (codec, gen, _, _) = ctx
    src, human, teacher = prepare(ctx)
    print("Paired training size", len(src), flush=True)
    start = copy.deepcopy(gen.cpu().state_dict())
    gen.to(device)

    def cache(rows):
        return preencode_targets(codec, rows, device, gen.level_kinds, 2, chunk_size=32)

    a, b = cache(human), cache(teacher)
    for name in ["human", "teacher", "mixed"]:
        gen.load_state_dict(start)
        if name == "mixed":
            mixed = human.clone()
            mixed[::2] = teacher[::2]
            labels = cache(mixed)
        else:
            labels = a if name == "human" else b
        fit(ctx, src, labels, name)
        torch.save(gen.state_dict(), OUT / f"{name}.pt")
        result = evaluate(ctx, "val")
        (OUT / f"{name}_val.json").write_text(json.dumps(result, ensure_ascii=False))


if __name__ == "__main__":
    main()
