import test from 'node:test';
import assert from 'node:assert/strict';
import {serve} from './serve.mjs';

function harness(infer) {
  const results = [];
  globalThis.onmessage = null;
  globalThis.postMessage = data => { if (data.done) results.push(data); };
  serve(async () => ({pieces: text => text.split(' '), infer}));
  let id = 0;
  return {results, send:(text, edit=true) => globalThis.onmessage({data:{id:++id, text, edit}})};
}

test('reuse exact pieces during edits, evict absent pieces, clear and bypass for timing', async () => {
  const calls = [];
  const {send,results} = harness(async word => { calls.push(word); return word.toUpperCase(); });
  await send('a b');
  await send('');
  await send('a c');
  assert.equal(results.at(-1).output,'A C');
  assert.equal(results.at(-1).reused,1);
  assert.deepEqual(calls,['a','b','c']);
  await send('b c');
  assert.deepEqual(calls,['a','b','c','b']);
  await send('',false);
  await send('b c');
  await send('b c',false);
  assert.deepEqual(calls.slice(4),['b','c','b','c']);
});

test('clear while running cannot repopulate the edit cache', async () => {
  let resume, started;
  const running = new Promise(resolve => {started=resolve;});
  let calls = 0;
  const {send,results} = harness(async () => {
    if (++calls === 1) await new Promise(resolve => {resume=resolve; started();});
    return 'yes';
  });
  const first = send('oui');
  await running;
  await send('',false);
  resume();
  await first;
  assert.equal(results.length,0);
  await send('oui');
  assert.equal(calls,2);
});
