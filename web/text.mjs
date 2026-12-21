// Qwen byte-level BPE. The merge order comes from the exported tokenizer.
export function tokenizer({vocab, merges}) {
  const chars = [], bytes = new Map(), ids = [];
  let extra = 256;
  for (let b = 0; b < 256; b++) {
    const visible = b >= 33 && b <= 126 || b >= 161 && b <= 172 || b >= 174;
    chars[b] = String.fromCharCode(visible ? b : extra++);
    bytes.set(chars[b], b);
  }
  for (const [word, id] of Object.entries(vocab)) ids[id] = word;
  const ranks = new Map(merges.map(([a,b], i) => [a + ' ' + b, i]));
  const encoder = new TextEncoder();
  function encode(text) {
    const result = [];
    const pattern = /'(?:s|t|re|ve|m|ll|d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+/giu;
    for (const piece of text.normalize('NFC').match(pattern) || []) {
      let parts = Array.from(encoder.encode(piece), b => chars[b]);
      while (parts.length > 1) {
        let rank = Infinity;
        const pair = i => parts[i] + ' ' + parts[i+1];
        for (let i=0; i+1<parts.length; i++) {
          const r = ranks.get(pair(i));
          if (r < rank) rank = r;
        }
        if (!Number.isFinite(rank)) break;
        const next = [];
        for (let i=0; i<parts.length; i++) {
          next.push(ranks.get(pair(i)) === rank ? parts[i] + parts[++i] : parts[i]);
        }
        parts = next;
      }
      for (const part of parts) result.push(vocab[part]);
    }
    return result;
  }
  function decode(tokens, {pad,eos}) {
    let str = '', last;
    for (const t of tokens) {
      if (t === eos) break;
      if (t !== pad && t !== last) str += ids[t] || '';
      last = t;
    }
    return new TextDecoder().decode(Uint8Array.from(str, c => bytes.get(c))).trim();
  }
  return {encode, decode};
}

export function* sentences(text) {
  const segmenter = new Intl.Segmenter('fr', {granularity:'sentence'});
  for (const line of text.split(/(\n+)/)) {
    if (line.startsWith('\n')) { yield line; continue; }
    let pending = '';
    for (const {segment} of segmenter.segment(line)) {
      pending += segment;
      if (/\bM\.\s*$/.test(pending)) continue;
      if (pending.trim()) yield pending.trim();
      pending = '';
    }
    if (pending.trim()) yield pending.trim();
  }
}

// Prefer semicolons and commas to mid-phrase cuts when a sentence overflows.
function* clauses(sentence, encode, limit) {
  if (encode(sentence).length <= limit) { yield sentence; return; }
  for (const clause of sentence.split(/(?<=[;:])\s+|(?<=,)\s+(?=(?:considérant que|afin que|pour que|bien que|alors que|parce que|tandis que)\b)/i)) {
    if (encode(clause).length <= limit) { yield clause; continue; }
    // Minimize squared unused capacity so a short trailing fragment can
    // borrow context from its neighbor. A single oversize phrase falls
    // through to the word splitter below.
    const phrases = clause.split(/(?<=,)\s+/);
    const sizes = phrases.map(p => encode(' ' + p).length);
    const costs = [0], prev = [];
    for (let end = 1; end <= phrases.length; end++) {
      let size = 0;
      costs[end] = Infinity;
      for (let start = end - 1; start >= 0; start--) {
        size += sizes[start];
        if (size > limit && start < end - 1) break;
        const cost = costs[start] + (limit - size) ** 2;
        if (cost < costs[end]) {
          costs[end] = cost;
          prev[end] = start;
        }
      }
    }
    const groups = [];
    for (let i = phrases.length; i > 0; i = prev[i]) {
      groups.push(phrases.slice(prev[i], i).join(' '));
    }
    yield* groups.reverse();
  }
}

export function* chunks(text, encode, limit) {
  for (const sentence of sentences(text)) {
    if (sentence.startsWith('\n')) { yield sentence; continue; }
    for (const segment of clauses(sentence, encode, limit)) {
      let pending = [];
      for (const word of segment.trim().split(/\s+/)) {
        let tokens = encode((pending.length ? ' ' : '') + word);
        if (pending.length + tokens.length > limit) {
          if (pending.length) yield pending;
          pending = [];
          tokens = encode(word);
        }
        if (tokens.length <= limit) pending.push(...tokens);
        else for (const c of word) {
          const part = encode(c);
          if (pending.length + part.length > limit) { yield pending; pending = []; }
          pending.push(...part);
        }
      }
      if (pending.length) yield pending;
    }
  }
}
