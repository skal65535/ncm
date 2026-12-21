# Literary translation checks

[Read the comparison](comparison.md). OPUS-MT is an independent machine baseline.
These are eight selected examples for diagnosis. They do not measure corpus quality.

The excerpts come from [Proust](https://fr.wikisource.org/wiki/Mod%C3%A8le%3AT5),
[Hugo](https://fr.wikisource.org/wiki/Page%3AHugo_-_%C5%92uvres_compl%C3%A8tes%2C_Impr._nat.%2C_Roman%2C_tome_III.djvu/23)
and [Verne](https://fr.wikisource.org/wiki/Vingt_mille_lieues_sous_les_mers/Partie_1/Chapitre_1).
The other sentences are diagnostic prompts. Here are suggested English readings
for judging meaning independently of the models. These are fresh translations,
not quotations from published editions.

1. Hello, how are you?
2. The train will arrive at nine tomorrow morning.
3. For a long time I used to go to bed early.
4. In 1815, Monsieur Charles-François-Bienvenu Myriel was Bishop of Digne.
5. The year 1866 was marked by a strange event, an unexplained and inexplicable phenomenon that surely no one has forgotten.
6. No sooner had he sat down than the bell rang.
7. It was not the night she feared, but the day that would follow.
8. The old man had barely closed the door when, from the far end of the garden where the rain bent the roses, he heard the very voice he had believed for so many years he would never hear again.

## Repeat with your own text

Start the [local demo](../../docs/reproduction.md#local-french-to-english-browser-demo)
on port 18648. Use the same Python environment with sentencepiece 0.2.3.
Install the [OPUS-MT reference](https://huggingface.co/Helsinki-NLP/opus-mt-fr-en)
once. The browser test requires Chrome. Run from the repository root.

```sh
hf download Helsinki-NLP/opus-mt-fr-en --revision c4aed37b318c763fd177aa449b44e3b783cc6c02 --include '*.json' --include '*.spm' --include 'model.safetensors' --local-dir artifacts/reference_fr_en
work=$(mktemp -d)
npm install --prefix "$work" --ignore-scripts playwright-core@1.56.1
NODE_PATH="$work/node_modules" node benchmarks/fren/browser.cjs benchmarks/fren/samples.txt > "$work/rows.json"
PYTHONPATH=. HF_HUB_OFFLINE=1 python3 benchmarks/fren/compare.py "$work/rows.json" "$work/report.md"
cat "$work/report.md"
```

Substitute a UTF-8 file with one short French passage per line. The intermediate
JSON and report contain the input text. Keep private examples outside Git.
The browser runs the packaged worker. FP32 uses the same token IDs from the
browser chunker, plus a whole-input comparison when tokenization differs and
the input fits. OPUS-MT translates each line with four beams. The test run
used MarianTokenizer without the optional sacremoses package.
