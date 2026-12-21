const assert = require("node:assert/strict");
const fs = require("node:fs");
const vm = require("node:vm");

const handlers = {};
const values = {zero: "0", empty: "", bad: "abc", two: "2.5"};
const tabs = {querySelectorAll: () => [], querySelector: () => null};
const client = vm.createContext({
  window: {location: {}, addEventListener: (key, fn) => handlers[key] = fn},
  document: {getElementById: id => id === "main-tabs" ? tabs :
    id in values ? {value: values[id]} : null},
  URLSearchParams,
  fetch: async url => {
    if (url === "/api/meta") throw new Error("offline");
    return {ok: false, status: 500};
  },
});
vm.runInContext(fs.readFileSync("demo/static/app.js", "utf8"), client);
for (const [id, expected] of Object.entries({zero: 0, empty: 1, bad: 1, missing: 1, two: 2.5})) {
  assert.equal(client.parseNumber(id, 1), expected);
}
const routes = {
  "bbc-summarization": "xsum", "bbc-race": "xsum", "de-en-demo": "wmt14",
  "fr-en-demo": "wmt14", tinystories: "tsl", sudoku: "sudoku",
  benchmarks: "pareto", "why-omp-fails": "flip",
};
const location = client.window.location;
for (const [slug, tab] of Object.entries(routes)) {
  location.search = "?tab=" + slug;
  assert.equal(client.parseRouteFromLocation().tab, tab);
}
const seen = [];
for (const name of ["XSum", "Wmt", "Pareto", "Flip", "Tsl", "Sudoku"]) {
  client["init" + name + "Tab"] = meta => seen.push(meta.available);
}
client.bindSettingsToggle = () => {};
let active;
client.activateTab = (tab, options) => active = [tab, options.wmtMode];
client.init().then(() => {
  assert.deepEqual(seen, Array(6).fill(false));
  location.hash = "#fr-en-demo";
  handlers.hashchange();
  assert.deepEqual(active, ["wmt14", "fren"]);
}).catch(error => {console.error(error); process.exitCode = 1;});
