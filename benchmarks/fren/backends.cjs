// One browser worker at a time. Capture text alongside latency for regression checks.
const {chromium} = require('playwright-core');
const fs = require('node:fs');
const samples = ['samples','declaration'].flatMap(file =>
  fs.readFileSync(__dirname+'/'+file+'.txt','utf8').trim().split(/\r?\n/));

async function main() {
  const browser = await chromium.launch({channel:'chrome'});
  try {
    for (const backend of ['webgpu','wasm']) {
      for (const model of ['sncm','ncm']) {
        const page = await browser.newPage();
        page.on('console', m => { if (m.type()==='error') console.error(m.text()); });
        await page.goto('http://127.0.0.1:18648/');
        const results = await page.evaluate(async ({model,backend,samples}) => {
          const worker = new Worker('./worker.mjs?model='+model+'&backend='+backend,{type:'module'});
          let id = 0;
          function run(text) {
            return new Promise((resolve,reject) => {
              const timer = setTimeout(()=>reject(Error('Timeout')),120000);
              worker.onerror = e => reject(Error(e.message));
              worker.onmessage = ({data}) => {
                if (data.status?.includes('failed')) reject(Error(data.status));
                if (!data.done) return;
                clearTimeout(timer);
                resolve(data);
              };
              worker.postMessage({id:++id,text});
            });
          }
          await run(samples.at(-1));
          const results = [];
          for (const [i,text] of samples.entries()) {
            const times = [];
            let output;
            const trials = [0,1,samples.length-1].includes(i) ? 3 : 1;
            for (let j=0;j<trials;j++) {
              const row = await run(text);
              if (!row.output || row.output.includes('[No translation]')) throw Error('Empty output');
              if (output && output !== row.output) throw Error('Output changed between trials');
              output = row.output;
              times.push(Math.round(row.ms));
            }
            results.push({output,times});
          }
          worker.terminate();
          return results;
        },{model,backend,samples});
        console.log(JSON.stringify({model,backend,results}));
        await page.close();
      }
    }
  } finally { await browser.close(); }
}
main().catch(e=>{ console.error(e); process.exitCode=1; });
