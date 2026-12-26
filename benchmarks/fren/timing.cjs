// Run with the local packaged demo on port 18648. All models stay resident.
const {chromium} = require('playwright-core');
const fs = require('node:fs');
const inputs = {
  greeting: 'Bonjour, comment allez-vous ?',
  train: 'Le train arrivera demain matin à neuf heures.',
  preamble: fs.readFileSync(__dirname + '/declaration.txt','utf8').trim(),
};

async function main() {
  const browser = await chromium.launch({channel:'chrome'});
  try {
    console.log('Chrome', browser.version());
    const page = await browser.newPage();
    const compare = process.argv.includes('--compact');
    if (compare) {
      const dir = require('node:path').resolve(__dirname, '../../artifacts/fren_pilot/compact');
      await page.route(/\/ncm\/(manifest\.json|part-\d+\.bin)$/, route =>
        route.fulfill({path:dir+'/'+new URL(route.request().url()).pathname.split('/').pop()}));
      console.log('WASM paired solo runs in order [full SNCM, compact SNCM]');
    }
    await page.goto('http://127.0.0.1:18648/');
    page.on('console', m => { if (m.type() === 'log') console.log(m.text()); });
    await page.evaluate(async ({samples, compare}) => {
      const paths = compare
        ? ['./worker.mjs?backend=wasm','./worker.mjs?model=ncm&backend=wasm']
        : ['./worker.mjs','./worker.mjs?model=ncm','./opus.mjs'];
      const workers = paths.map(p => new Worker(p, {type:'module'}));
      let id = 0;
      function run(worker, text) {
        return new Promise((resolve,reject) => {
          const timeout = setTimeout(() => reject(Error('Worker timeout')), 120000);
          worker.onerror = e => reject(Error(e.message));
          worker.onmessage = ({data}) => {
            if (data.status?.includes('failed')) reject(Error(data.status));
            if (data.done) {
              clearTimeout(timeout);
              if (!data.output || data.output.includes('[No translation]')) reject(Error('Empty result'));
              else resolve(Math.round(data.ms));
            }
          };
          worker.postMessage({id:++id,text});
        });
      }
      await Promise.all(workers.map(w => run(w, samples.preamble)));
      for (const [name,text] of Object.entries(samples)) {
        const solo = [], together = [];
        for (let r=0; r<(compare ? 10 : 3); r++) {
          const row = [];
          for (let j=0; j<workers.length; j++) {
            const i = (j+r)%workers.length;
            row[i] = await run(workers[i], text);
          }
          solo.push(row);
          if (!compare) together.push(await Promise.all(workers.map(w => run(w, text))));
        }
        const median = rows => !rows.length ? [] : workers.map((_,i) => {
          const values = rows.map(row=>row[i]).sort((a,b)=>a-b);
          return (values[Math.floor((values.length-1)/2)] + values[Math.floor(values.length/2)]) / 2;
        });
        console.log(JSON.stringify({name,solo,together,medianSolo:median(solo),medianTogether:median(together)}));
      }
    },{samples:inputs, compare});
  } finally { await browser.close(); }
}
main().catch(e => { console.error(e); process.exitCode = 1; });
