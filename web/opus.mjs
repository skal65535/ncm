import {sentences} from './text.mjs';
import {env, pipeline} from './runtime/transformers.min.js';
import {serve} from './serve.mjs';

env.allowRemoteModels = true;
env.allowLocalModels = true;
// OPUS-MT loads from its public, browser-ready Hub repo on first use.
env.useBrowserCache = true;
env.backends.onnx.wasm.wasmPaths = new URL('./runtime/', import.meta.url).href;
env.backends.onnx.wasm.numThreads = 1;

// Leave enough room for English expansion and split unusually long words safely.
function* split(text, tokenizer) {
  if (tokenizer.encode(text).length <= 220) { yield text; return; }
  const chars = Array.from(text);
  let i = Math.floor(chars.length / 2);
  const space = chars.lastIndexOf(' ', i);
  if (space > i / 2) i = space;
  yield* split(chars.slice(0,i).join('').trim(), tokenizer);
  yield* split(chars.slice(i).join('').trim(), tokenizer);
}

async function load() {
  postMessage({status:'Loading OPUS-MT…'});
  const model = await pipeline('translation', 'onnx-community/opus-mt-fr-en', {device:'wasm', dtype:'q8'});
  return {
    *pieces(text) {
      for (const sentence of sentences(text)) {
        if (sentence.startsWith('\n')) yield sentence;
        else yield* split(sentence, model.tokenizer);
      }
    },
    async infer(text) {
      const [out] = await model(text, {num_beams:1, max_new_tokens:256});
      return out.translation_text.trim();
    }
  };
}
serve(load);
