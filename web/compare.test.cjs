// Run against the packaged site with Chrome and playwright-core.
const {chromium} = require('playwright-core');
const assert = require('node:assert/strict');

(async () => {
  const browser = await chromium.launch({channel:'chrome'});
  try {
    const page = await browser.newPage();
    const origin = 'http://127.0.0.1:18648';
    const external = [];
    await page.route('**/*', route => {
      if (new URL(route.request().url()).origin === origin) return route.continue();
      if (new URL(route.request().url()).hostname.endsWith('huggingface.co')) return route.continue();
      external.push(route.request().url());
      return route.abort();
    });
    page.on('console', m => { if (m.type() === 'error') console.error(m.text()); });
    page.on('pageerror', console.error);
    await page.goto(origin);
    assert.equal(await page.locator('output').count(), 3);
    const input = page.locator('#source');
    const wait = async () => {
      await page.waitForFunction(() => [...document.querySelectorAll('[role=status]')]
        .every(s => /Translated in|failed/.test(s.textContent)), null, {timeout:120000});
      const times = await page.locator('[role=status]').allTextContents();
      const outputs = await page.locator('output').allTextContents();
      console.log(times, outputs.map(o => o.slice(0,130)));
      times.forEach(t => assert.match(t, /^Translated in /));
      outputs.forEach(o => assert.ok(o.length));
      return outputs;
    };
    await input.fill('Bonjour, comment allez-vous ?');
    await page.waitForTimeout(300);
    await input.fill('Longtemps, je me suis couché de bonne heure.\nLe train arrivera demain matin à neuf heures.');
    const outputs = await wait();
    for (const o of outputs) assert.equal(o.split('\n').length,2);
    assert.match(outputs[2], /train will arrive tomorrow/i);
    assert.notEqual(outputs[0], outputs[1]);
    await input.fill('Longtemps, je me suis couché de bonne heure.\nJe suis français.');
    const edited = await wait();
    edited.forEach((text,i) => assert.equal(text.split('\n')[0],outputs[i].split('\n')[0]));
    for (const status of await page.locator('[role=status]').allTextContents()) {
      assert.match(status, /1 reused/);
    }
    const passage = require('node:fs').readFileSync('benchmarks/fren/declaration.txt','utf8').trim();
    await page.click('#example');
    await page.waitForFunction(text => document.querySelector('#source').value === text, passage);
    const pair = await wait();
    console.log(pair);
    assert.match(pair[2], /Constitution/i);
    assert.equal(pair[2].match(/so that/gi)?.length, 3);
    await page.click('#constitution summary');
    await page.selectOption('#article', {label:'ARTICLE 89.'});
    assert.match(await input.inputValue(), /La forme républicaine du Gouvernement/);
    for (const translation of await wait()) assert.ok(translation.trim());
    await input.fill('Bonjour.  '.repeat(1000));
    for (const o of await wait()) assert.ok(o.length > 999);
    await page.click('#clear');
    assert.deepEqual(await page.locator('output').allTextContents(),['','','']);
    assert.deepEqual(external,[]);
  } finally { await browser.close(); }
})().catch(e => { console.error(e); process.exitCode = 1; });
