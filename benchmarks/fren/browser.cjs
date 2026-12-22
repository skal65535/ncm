// Collect exact browser inputs alongside the deployed worker's translations.
const { chromium } = require('playwright-core');
const fs = require('node:fs');

async function run() {
  const sources = fs.readFileSync(process.argv[2], 'utf8').split(/\r?\n/).filter(s => s.trim());
  const browser = await chromium.launch({channel:'chrome'});
  try {
    const page = await browser.newPage();
    const seed = process.argv.find(arg => arg.startsWith('--scaled-seed='));
    if (seed && !/^--scaled-seed=\d+$/.test(seed)) throw Error('Invalid seed');
    const prefix = process.argv.includes('--full') ? 'export-' : 'compact-';
    if (seed || process.argv.includes('--compact') || process.argv.includes('--distilled')) {
      const dir = require('node:path').resolve(__dirname, '../../artifacts/fren_pilot',
        seed ? 'scale/' + prefix + seed.split('=')[1] :
        process.argv.includes('--distilled') ? 'distilled_compact' : 'compact');
      await page.route(/\/model\/(manifest\.json|part-\d+\.bin)$/, route => {
        const name = new URL(route.request().url()).pathname.split('/').pop();
        return route.fulfill({path:dir+'/'+name});
      });
    }
    await page.goto('http://127.0.0.1:18648/');
    const results = await page.evaluate(async sources => {
      const {chunks,tokenizer} = await import('./text.mjs');
      const tok = tokenizer(await (await fetch('./model/tokens.json')).json());
      const worker = new Worker('./worker.mjs',{type:'module'});
      const rows = [];
      for (const [id, text] of sources.entries()) {
        const output = await new Promise((resolve,reject) => {
          worker.onerror = e => reject(Error(e.message));
          worker.onmessage = ({data}) => {
            if (data.done) resolve(data.output);
            if (data.status?.includes('failed')) reject(Error(data.status));
          };
          worker.postMessage({id, text});
        });
        rows.push({text, output, pieces:[...chunks(text,tok.encode,60)]});
      }
      return rows;
    }, sources);
    console.log(JSON.stringify(results));
  } finally { await browser.close(); }
}
run().catch(e => { console.error(e); process.exitCode = 1; });
