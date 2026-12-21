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
    await page.goto('http://127.0.0.1:18648/');
    page.on('console', m => { if (m.type() === 'log') console.log(m.text()); });
    await page.evaluate(async samples => {
      const paths = ['./worker.mjs','./worker.mjs?model=ncm','./opus.mjs'];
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
        for (let r=0; r<3; r++) {
          const row = [];
          for (let j=0; j<3; j++) {
            const i = (j+r)%3;
            row[i] = await run(workers[i], text);
          }
          solo.push(row);
          together.push(await Promise.all(workers.map(w => run(w, text))));
        }
        const median = rows => workers.map((_,i) => rows.map(row=>row[i]).sort((a,b)=>a-b)[1]);
        console.log(JSON.stringify({name,solo,together,medianSolo:median(solo),medianTogether:median(together)}));
      }
    },inputs);
  } finally { await browser.close(); }
}
main().catch(e => { console.error(e); process.exitCode = 1; });
