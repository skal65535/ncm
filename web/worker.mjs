import {serve} from './serve.mjs';
import * as ort from './runtime/ort.webgpu.min.mjs';
import {chunks, tokenizer} from './text.mjs';

ort.env.wasm.numThreads = 1;
const params = new URL(import.meta.url).searchParams;
const backend = params.get('backend');
const modelDir = params.get('model') === 'ncm' ? 'ncm' : 'model';
async function get(name, directory = modelDir) {
  const res = await fetch('./' + directory + '/' + name);
  if (!res.ok) throw Error('Missing model file: ' + name);
  return res;
}
async function load() {
  const info = await (await get('manifest.json')).json();
  const data = new Uint8Array(info.size);
  let offset = 0;
  for (const file of info.files) {
    const part = new Uint8Array(await (await get(file)).arrayBuffer());
    data.set(part, offset);
    offset += part.length;
    postMessage({status:'Loading model · ' + Math.round(offset / info.size * 100) + '%'});
  }
  const tok = tokenizer(await (await get('tokens.json', 'model')).json());
  postMessage({status:'Preparing translator…'});
  let session;
  if (backend !== 'wasm' && navigator.gpu && await navigator.gpu.requestAdapter()) {
    try {
      session = await ort.InferenceSession.create(data, {executionProviders:['webgpu','wasm']});
    } catch (e) { console.warn(e); }
  }
  if (backend === 'webgpu' && !session) throw Error('WebGPU unavailable');
  session ??= await ort.InferenceSession.create(data, {executionProviders:['wasm']});
  return {
    pieces: text => chunks(text, tok.encode, Math.min(60, info.length)),
    async infer(piece) {
      const input = new Int32Array(info.length).fill(info.pad);
      input.set(piece);
      const {english} = await session.run({tokens:new ort.Tensor('int32',input,[1,info.length])});
      return tok.decode(english.data, info);
    },
  };
}

serve(load);
