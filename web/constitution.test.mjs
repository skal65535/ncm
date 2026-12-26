import test from 'node:test';
import assert from 'node:assert/strict';
import {readFileSync} from 'node:fs';
import {passages} from './constitution.mjs';

test('Constitution passages fit individually and preserve the source in order', () => {
  const text = readFileSync(new URL('./constitution.txt', import.meta.url), 'utf8');
  const parts = passages(text);
  assert.equal(parts.length, 109);
  assert.equal(parts[0].label, 'PRÉAMBULE');
  assert.equal(parts.at(-1).label, 'ARTICLE 89.');
  assert.ok(parts.every(p => p.text.length <= 10000));
  assert.equal(parts.map(p => p.text).join('\n'), text.trim());
});
