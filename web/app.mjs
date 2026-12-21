const $ = id => document.getElementById(id);
const source = $('source');
let id = 0, timer;

function panel(path, prefix) {
  const result = $(prefix+'result'), status = $(prefix+'status'), copy = $(prefix+'copy');
  const worker = new Worker(path, {type:'module'});
  copy.onclick = async () => {
    if (!result.textContent) return;
    try {
      await navigator.clipboard.writeText(result.textContent);
      copy.textContent = 'Copied';
      setTimeout(() => copy.textContent = 'Copy', 1200);
    } catch {
      window.getSelection().selectAllChildren(result);
    }
  };
  worker.onerror = () => status.textContent = 'Could not start the translator. Reload to retry.';
  worker.onmessage = ({data}) => {
    if ((data.id != null && id !== data.id) || !source.value.trim()) return;
    if (data.status) { status.textContent = data.status; return; }
    result.textContent = data.output;
    const time = data.ms < 1000 ? Math.round(data.ms) + ' ms' : (data.ms / 1000).toFixed(2) + ' s';
    status.textContent = (data.done ? 'Translated in ' : 'Translating… ') + time +
      (data.reused ? ' · ' + data.reused + ' reused' : '');
  };
  return {worker, status, result};
}
const panels = [
  panel('./worker.mjs', ''),
  panel('./worker.mjs?model=ncm', 'ncm-'),
  panel('./opus.mjs', 'opus-'),
];

function translate(event) {
  clearTimeout(timer);
  id++;
  const text = event?.isComposing ? '' : source.value.trim();
  $('count').textContent = source.value.length.toLocaleString('en-US') + ' / 10,000';
  for (const {worker, status, result} of panels) {
    worker.postMessage({id, text:'', edit:!!text});
    result.textContent = '';
    status.textContent = text ? 'Starting…' : '';
  }
  if (text) timer = setTimeout(() => {
    for (const {worker} of panels) worker.postMessage({id, text, edit:true});
  }, event?.inputType === 'insertFromPaste' ? 0 : 240);
}
source.addEventListener('input', translate);
source.addEventListener('compositionend', translate);
$('clear').onclick = () => {
  source.value = '';
  translate();
  source.focus();
};
$('example').onclick = async () => {
  const request = id;
  try {
    const response = await fetch('./declaration.txt');
    if (!response.ok) throw Error('Example unavailable');
    const text = await response.text();
    if (request !== id) return;
    source.value = text.trim();
    translate();
  } catch {
    $('example').textContent = 'Retry example';
  }
};
