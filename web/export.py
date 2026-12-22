"""Export the standalone Fr-En inference graph and row-quantized external data."""
import argparse
from unittest.mock import patch
from models.common import apply_rotary_emb
import io
import json
from pathlib import Path

import numpy as np
import onnx
import torch

from sncm.generators.translation import (
    WMT14OptionAGenerator, generate_v2_batch, get_normalized_dicts,
    get_qwen_tokenizer, load_stage1_checkpoint,
)

ROOT = Path(__file__).resolve().parents[1]
VARIANTS = {"sncm": "k8_s2_v2k", "ncm": "k11_ema"}
SRC = ROOT / "artifacts/wmt14_fren_v2"
CPU = torch.device("cpu")


class Rotary(torch.autograd.Function):
    """Emit one ORT operation for a fixed-length, non-interleaved rotation."""

    @staticmethod
    def forward(ctx, x, cos, sin):
        return apply_rotary_emb(x, cos, sin)

    @staticmethod
    def symbolic(g, x, cos, sin):
        _, heads, length, width = x.type().sizes()
        positions = g.op("Constant", value_t=torch.arange(length).view(1, -1))
        def half(t):
            return g.op("Slice", t, g.op("Constant", value_t=torch.tensor([0])),
                        g.op("Constant", value_t=torch.tensor([width // 2])),
                        g.op("Constant", value_t=torch.tensor([1])))
        return g.op("com.microsoft::RotaryEmbedding", x, positions, half(cos), half(sin),
                    num_heads_i=heads, interleaved_i=0).setType(x.type())


class Translator(torch.nn.Module):
    def __init__(self, variant="sncm", *, browser=False):
        super().__init__()
        self.baseline = variant == "ncm"
        tag = VARIANTS[variant]
        self.codec, _ = load_stage1_checkpoint(str(SRC / f"stage1_{tag}.pt"), CPU)
        c = torch.load(SRC / f"stage2_v2_{tag}.pt", map_location=CPU, weights_only=False)
        # Match the browser chunk limit. The prefix uses independent rotary
        # positions, so removing trailing padding preserves level positions.
        if browser:
            c["prefix_len"] = min(60, c["prefix_len"])
        self.gen = WMT14OptionAGenerator(
            **{k: c[k] for k in ("in_vocab_size", "levels", "level_kinds", "sparsity",
                                 "head_mode", "prefix_len", "n_embd", "n_layer", "n_head")},
            codebook_v=c.get("codebook_vs", c["codebook_v"]), vqvae_embed_dim=self.codec.embed_dim, dropout=0.,
        )
        self.gen.load_state_dict(c["state_dict"])
        self.pad = c["pad_id"]
        self.dicts = get_normalized_dicts(self.codec.vq)

    def forward(self, tokens):
        return generate_v2_batch(self.gen, self.codec, tokens, self.pad, CPU, self.dicts,
                                 hard_l0=self.baseline, soft_ema_temp=1.0 if self.baseline else .85,
                                 soft_omp=not self.baseline, soft_omp_temp=.70, cache_prefix=True).int()


@torch.no_grad()
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--variant", choices=VARIANTS, default="sncm")
    parser.add_argument("--generator", type=Path, help="Local Stage 2 state dictionary")
    parser.add_argument("--out", type=Path, help="Separate graph directory for experiments")
    args = parser.parse_args()
    if args.generator and not args.out:
        parser.error("--generator requires --out")
    variant = args.variant
    out = args.out or ROOT / ("web/ncm" if variant == "ncm" else "web/model")
    out.mkdir(parents=True, exist_ok=not args.generator)
    model = Translator(variant, browser=True).eval()
    if args.generator:
        model.gen.load_state_dict(torch.load(args.generator, map_location="cpu", weights_only=True))
    tok, eos, pad = get_qwen_tokenizer()
    ids = tok("Bonjour, comment allez-vous ?", add_special_tokens=False)["input_ids"]
    tokens = torch.tensor([ids + [pad] * (model.gen.prefix_len - len(ids))], dtype=torch.int32)
    print(ids, model(tokens).tolist(), flush=True)
    # Fixed-length pooling bins can overlap when the ratio is fractional.
    from torch.onnx.symbolic_helper import _parse_arg

    def pool(g, x, size):
        n = _parse_arg(size, "is")[0]
        weights = torch.nn.functional.adaptive_avg_pool1d(torch.eye(x.type().sizes()[-1]), n)
        return g.op("MatMul", x, g.op("Constant", value_t=weights))

    torch.onnx.register_custom_op_symbolic("aten::adaptive_avg_pool1d", pool, 18)
    stream = io.BytesIO()
    with patch("models.common.apply_rotary_emb", Rotary.apply):
        torch.onnx.export(model, tokens, stream, export_params=False, do_constant_folding=False,
                      opset_version=18, dynamo=False, input_names=["tokens"], output_names=["english"])
    graph = onnx.load_from_string(stream.getvalue())
    print(len(graph.graph.node), len(graph.graph.input), flush=True)
    pack(graph, model.state_dict(), tok, eos, pad, out)


def pack(graph, state, tok, eos, pad, out):
    g = graph.graph
    # Browser kernels lack float64 constants and boolean Where.
    types = {v.name: v.type.tensor_type.elem_type
             for v in onnx.shape_inference.infer_shapes(graph).graph.value_info}
    rewritten = []
    make = onnx.helper.make_node
    prefix = "gen.prefix_wte.weight"
    constants, aliases = {}, {}
    for node in g.node:
        for i, name in enumerate(node.input):
            if name in aliases:
                node.input[i] = aliases[name]
        if node.op_type == "Constant":
            key = node.attribute[0].SerializeToString()
            if key in constants:
                aliases[node.output[0]] = constants[key]
                continue
            constants[key] = node.output[0]
        # Keep the vocabulary in int8. Expand just the selected French rows.
        if prefix in node.input:
            assert node.op_type == "Gather"
            ids = node.input[1]
            rewritten.extend([
                make("Gather", [prefix+".q", ids], ["rows"]),
                make("Gather", [prefix+".scale", ids], ["scales"]),
                make("Cast", ["rows"], ["rows32"], to=onnx.TensorProto.FLOAT),
                make("Mul", ["rows32", "scales"], list(node.output)),
            ])
            continue
        if node.op_type == "Constant" and node.attribute[0].t.data_type == onnx.TensorProto.DOUBLE:
            t = node.attribute[0].t
            t.CopyFrom(onnx.numpy_helper.from_array(onnx.numpy_helper.to_array(t).astype("float32")))
        if node.op_type == "Where" and types.get(node.output[0]) == onnx.TensorProto.BOOL:
            mask, yes, no = node.input
            dst = node.output[0]
            rewritten.extend([make("Not", [mask], [dst+"inv"]),
                              make("And", [mask, yes], [dst+"yes"]),
                              make("And", [dst+"inv", no], [dst+"no"]),
                              make("Or", [dst+"yes", dst+"no"], [dst])])
        else:
            rewritten.append(node)
    del g.node[:]
    g.node.extend(rewritten)
    nodes = []
    for arg in list(g.input)[1:]:
        name = arg.name
        a = state[name].numpy()
        if a.ndim == 2 and a.size >= 65536:
            scale = np.maximum(np.abs(a).max(axis=1) / 127, 1e-12)
            q = np.rint(a / scale[:, None]).astype("int8")
            if name == prefix:
                scale = scale[:, None]
            g.initializer.extend([onnx.numpy_helper.from_array(q, name + ".q"),
                                  onnx.numpy_helper.from_array(scale, name + ".scale")])
            if name == prefix:
                continue
            nodes.append(onnx.helper.make_node("DequantizeLinear", [name+".q", name+".scale"],
                                               [name], axis=0))
        else:
            g.initializer.append(onnx.numpy_helper.from_array(a, name))
    del g.input[1:]
    for node in reversed(nodes):
        g.node.insert(0, node)
    onnx.checker.check_model(graph)
    data = graph.SerializeToString()
    block = 32 * 1024**2
    files = []
    for i in range(0, len(data), block):
        path = out / f"part-{len(files)}.bin"
        path.write_bytes(data[i:i+block])
        files.append(path.name)
    config = json.loads(tok.backend_tokenizer.to_str())
    (out / "tokens.json").write_text(json.dumps(config["model"], ensure_ascii=False))
    (out / "manifest.json").write_text(json.dumps(dict(files=files, size=len(data), eos=eos,
                                                       pad=pad, length=g.input[0].type.tensor_type.shape.dim[1].dim_value)))


if __name__ == "__main__":
    main()
