"""Generate a Markdown comparison from browser.cjs output, entirely offline."""
import json
import sys
from pathlib import Path

import torch
from transformers import MarianMTModel, MarianTokenizer

from web.export import ROOT, Translator, get_qwen_tokenizer
from sncm.generators.translation import decode_qwen_ids
from demo.runtimes.common import _collapse_adjacent_tokens


@torch.inference_mode()
def compare(rows):
    path = ROOT / "artifacts/reference_fr_en"
    mt = MarianMTModel.from_pretrained(path, local_files_only=True).eval()
    sp = MarianTokenizer.from_pretrained(path, local_files_only=True)
    model = Translator().eval()
    tok, eos, pad = get_qwen_tokenizer()

    def predict(ids):
        if len(ids) > model.gen.prefix_len:
            raise ValueError("SNCM prefix too long")
        padded = ids + [pad] * (model.gen.prefix_len - len(ids))
        tokens = model(torch.tensor([padded], dtype=torch.int32))[0].tolist()
        raw = decode_qwen_ids(tok, tokens, eos, pad)
        collapsed = _collapse_adjacent_tokens(tokens, eos, pad)
        return decode_qwen_ids(tok, collapsed, eos, pad), raw

    lines = ["# French to English comparison", ""]
    for row in rows:
        text = row["text"]
        inputs = sp(text, return_tensors="pt")
        if inputs.input_ids.shape[1] > mt.config.max_position_embeddings:
            raise ValueError("OPUS-MT input too long")
        result = mt.generate(**inputs, num_beams=4, max_new_tokens=256)
        reference = sp.decode(result[0], skip_special_tokens=True)
        predictions = [predict(ids) for ids in row["pieces"]]
        fp32, raw = (" ".join(parts) for parts in zip(*predictions))
        lines.extend(["## " + text, "", "- **Browser SNCM** " + row["output"],
                      "- **FP32, same chunks** " + fp32,
                      "- **FP32, before duplicate removal** " + raw])
        full = tok(text, add_special_tokens=False)["input_ids"]
        if [full] != row["pieces"] and len(full) <= model.gen.prefix_len:
            lines.append("- **FP32, whole input** " + predict(full)[0])
        lines.extend(["- **OPUS-MT, whole input** " + reference, ""])
    return "\n".join(lines)


if __name__ == "__main__":
    report = compare(json.loads(Path(sys.argv[1]).read_text()))
    Path(sys.argv[2]).write_text(report)
