export function serve(load) {
  // Serialize inference. While a chunk runs, retain just the latest edit.
  let ready, latest, queued, busy = false;
  // Only UI edits opt in. Benchmark messages always run fresh inference.
  let previous = new Map();
  onmessage = async ({data}) => {
    latest = data.id;
    if (!data.edit) previous.clear();
    queued = data.text ? data : null;
    if (busy) return;
    busy = true;
    while (queued) {
      const job = queued;
      queued = null;
      await translate(job);
    }
    busy = false;
  };

  async function translate({id, text, edit}) {
    try {
      ready ??= load();
      const {pieces, infer} = await ready;
      if (id !== latest) return;
      const start = performance.now();
      postMessage({id, status:'Translating…'});
      let lastPaint = start;
      let reused = 0;
      const memo = new Map();
      let output = '';
      for (const piece of pieces(text)) {
        if (typeof piece === 'string' && piece.startsWith('\n')) { output += piece; continue; }
        const key = typeof piece === 'string' ? piece : piece.join(',');
        if (!memo.has(key)) {
          if (previous.has(key)) {
            memo.set(key, previous.get(key));
            reused++;
          } else {
            memo.set(key, await infer(piece));
          }
          if (id !== latest) return;
        }
        const line = memo.get(key);
        if (output && !output.endsWith('\n')) output += ' ';
        output += line || '[No translation]';
        if (performance.now() - lastPaint < 32) continue;
        lastPaint = performance.now();
        postMessage({id, output, ms:lastPaint-start});
        await new Promise(resolve => setTimeout(resolve, 0));
        if (id !== latest) return;
      }
      if (edit) previous = memo;
      postMessage({id, output, ms:performance.now()-start, done:true, reused});
    } catch (e) {
      ready = undefined;
      console.error(e);
      postMessage({id, status:'Translation failed. Reload to retry.'});
    }
  }
}
