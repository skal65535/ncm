import test from 'node:test';
import assert from 'node:assert/strict';
import {readFileSync} from 'node:fs';
import {chunks,tokenizer} from './text.mjs';

test('long text, newlines and oversized words survive chunking', () => {
  const text = 'Bonjour.\n' + 'Très bien ! '.repeat(400) + 'œ'.repeat(5191);
  assert.equal(text.length, 10000);
  const parts = [...chunks(text, s => [...s], 60)];
  assert.ok(parts.every(p => p.length > 0 && p.length <= 60));
  assert.equal(parts.map(p => typeof p === 'string' ? p : p.join('')).join('').replace(/ /g,''),text.replace(/ /g,''));
});
test('Qwen encoding and duplicate collapse match reference', () => {
  const read = file => JSON.parse(readFileSync(new URL('./model/'+file,import.meta.url)));
  const tok = tokenizer(read('tokens.json'));
  const info = read('manifest.json');
  assert.deepEqual(tok.encode('Bonjour, comment allez-vous ?'),[81581,11,3980,12304,89,44225,937]);
  assert.equal(tok.decode([9707,9707,11,1246,653,498,728,30,info.eos,9707], info),'Hello, how do you go?');
});
test('the Declaration keeps its final clauses together', () => {
  const tok = tokenizer(JSON.parse(readFileSync(new URL('./model/tokens.json',import.meta.url))));
  const source = readFileSync(new URL('../benchmarks/fren/declaration.txt',import.meta.url),'utf8').trim();
  const parts = [...chunks(source, tok.encode, 60)];
  assert.ok(parts.every(p => p.length <= 60));
  const decoded = parts.map(p => tok.decode(p, {}));
  assert.equal(decoded.join(' '), source);
  assert.equal(decoded.filter(p => p.startsWith('afin que')).length, 3);
});
test('French honorific stays with the name', () => {
  const parts = [...chunks('En 1815, M. Myriel était évêque.', s => [...s], 60)];
  assert.equal(parts.length, 1);
});
test('the rights list stays together', () => {
  const tok = tokenizer(JSON.parse(readFileSync(new URL('./model/tokens.json',import.meta.url))));
  const source = readFileSync(new URL('../benchmarks/fren/declaration.txt',import.meta.url),'utf8').trim();
  assert.ok([...chunks(source, tok.encode, 60)].some(p =>
    tok.decode(p, {}).includes("les droits naturels, inaliénables et sacrés de l'homme")));
});
