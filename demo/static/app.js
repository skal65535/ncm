let META = null;
let XSUM_META = null;
let TSL_META = null;
let WMT_META = null;

let lastRec = null;
let lastGen = null;
let lastXsum = null;
let lastTsl = null;
let lastWmtTr = null;
let lastWmtRec = null;
let lastWmtPert = null;
let lastWmtGen = null;
let wmtDomainMode = "rec";

const tabRan = {};
const reqSeq = {};
const activeAnimators = new Set();

function esc(s) {
  return String(s).replace(/&/g, "&amp;").replace(/</g, "&lt;").replace(/>/g, "&gt;").replace(/"/g, "&quot;");
}

function setStatus(elId, msg, isErr = false) {
  const el = document.getElementById(elId);
  if (!el) return;
  el.textContent = msg;
  el.classList.toggle("err", Boolean(isErr));
}

function nextSeq(key) {
  reqSeq[key] = (reqSeq[key] || 0) + 1;
  return reqSeq[key];
}

async function api(path, body = null) {
  const opts = body ? { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(body) } : {};
  const res = await fetch(path, opts);
  const text = await res.text();
  if (!res.ok) {
    let msg = text;
    try {
      const parsed = JSON.parse(text);
      if (parsed && parsed.error) msg = parsed.error;
    } catch (_) {}
    throw new Error(msg || `HTTP ${res.status}`);
  }
  return JSON.parse(text);
}

function stopAllAnimators() {
  for (const stop of activeAnimators) stop();
}

function bindAnimator(btnId, sliderId, onLevel, intervalMs = 320) {
  const btn = document.getElementById(btnId);
  const slider = document.getElementById(sliderId);
  const idleLabel = btn.innerHTML;
  let timer = null;

  const stop = () => {
    if (timer) {
      clearInterval(timer);
      timer = null;
      btn.innerHTML = idleLabel;
      activeAnimators.delete(stop);
    }
  };

  btn.addEventListener("click", () => {
    if (timer) {
      stop();
      return;
    }
    const maxLvl = Number(slider.max);
    let l = 0;
    slider.value = 0;
    onLevel(0);
    btn.innerHTML = "&#9632; Stop";
    activeAnimators.add(stop);
    timer = setInterval(() => {
      l += 1;
      if (l > maxLvl) {
        stop();
        return;
      }
      slider.value = l;
      onLevel(l);
    }, intervalMs);
  });
}

function levelSizesFromVariants(variants, fallback) {
  if (variants && variants.length) {
    if (variants[0].levels && variants[0].levels.length) return variants[0].levels;
    if (variants[0].trajectory && variants[0].trajectory.length) {
      return variants[0].trajectory.map(t => t.size);
    }
  }
  return fallback;
}

// --- Shared Card Renderers ---

function renderReconCards(data, lvl, gridId, lblId) {
  if (!data || !data.variants || !data.variants.length) return;
  const sizes = levelSizesFromVariants(data.variants, []);
  const lastIdx = sizes.length - 1;
  document.getElementById(lblId).textContent = `${lvl} (size ${sizes[lvl]}${lvl === lastIdx ? " — Full" : ""})`;
  document.getElementById(gridId).innerHTML = data.variants.map(v => {
    const step = v.trajectory[lvl];
    const featured = v.id === "track_hybrid_signed" ? " featured" : "";
    const diffHtml = step.pieces.map((p, idx) => {
      const ok = step.matches[idx];
      const tgt = data.target_pieces[idx] || "";
      return ok
        ? `<span class="tok-ok">${esc(p)}</span>`
        : `<span class="tok-err" title="Expected: ${esc(tgt)}">${esc(p)}</span>`;
    }).join("");
    return `
      <div class="card${featured}">
        <div class="card-head">
          <div class="card-title"><span class="dot" style="background:${v.color}"></span>${esc(v.label)}</div>
          <span class="badge ${step.kind}">L${lvl}: ${step.kind}</span>
        </div>
        <div class="metrics">
          <span>Level ${lvl} Acc: <span class="metric-val">${step.acc.toFixed(1)}%</span></span>
          <span>Rel-MSE: <span class="metric-val">${step.rel_mse.toFixed(4)}</span></span>
          <span>Final L${lastIdx} Acc: <span class="metric-val">${v.final_acc.toFixed(1)}%</span></span>
        </div>
        <div class="text-box">${diffHtml || "<span style='color:var(--muted)'>(empty)</span>"}</div>
      </div>
    `;
  }).join("");
}

function renderFlipCards(data, gridId) {
  if (!data || !data.variants) return;
  document.getElementById(gridId).innerHTML = data.variants.map(v => {
    const featured = v.id === "track_hybrid_signed" ? " featured" : "";
    const rows = v.flip_grid.map((flips, i) => {
      const cells = flips.map(f => `<div class="hm-cell${f ? " flip" : ""}"></div>`).join("");
      const kindLbl = v.level_kinds[i] === "ema" ? "EMA" : "OMP";
      return `<div class="hm-row"><span class="hm-lbl">L${String(i).padStart(2, "0")} (${v.levels[i]}) ${kindLbl}</span><div class="hm-cells">${cells}</div><span class="hm-pct">${v.flip_rates[i].toFixed(1)}%</span></div>`;
    }).join("");
    return `
      <div class="card${featured}">
        <div class="card-head">
          <div class="card-title"><span class="dot" style="background:${v.color}"></span>${esc(v.label)}</div>
          <span class="badge ${v.mean_flip_pct > 10 ? "collapse" : "healthy"}">Mean Flip: ${v.mean_flip_pct.toFixed(1)}%</span>
        </div>
        <div class="metrics">
          <span>Clean Acc: <span class="metric-val">${v.clean_acc.toFixed(1)}%</span></span>
          <span>Noisy Acc (${esc(data.mode)}): <span class="metric-val">${v.noisy_acc.toFixed(1)}%</span></span>
        </div>
        <div class="heatmap">${rows}</div>
        <div class="text-box" style="min-height:58px;font-size:12px">${esc(v.noisy_text || "(empty)")}</div>
      </div>
    `;
  }).join("");
}

function renderGenCards(data, lvl, gridId, lblId) {
  if (!data || !data.variants || !data.variants.length) return;
  const sizes = levelSizesFromVariants(data.variants, []);
  const lastIdx = sizes.length - 1;
  document.getElementById(lblId).textContent = `${lvl} (size ${sizes[lvl]}${lvl === lastIdx ? " — Final" : ""})`;
  document.getElementById(gridId).innerHTML = data.variants.map(v => {
    const featured = v.id === "track_hybrid_signed" ? " featured" : "";
    const m = v.metrics;
    const kind = v.level_kinds[lvl];
    return `
      <div class="card${featured}">
        <div class="card-head">
          <div class="card-title"><span class="dot" style="background:${v.color}"></span>${esc(v.label)}</div>
          <div style="display:flex;gap:6px;align-items:center">
            <span class="badge ${kind}">L${lvl}: ${kind}</span>
            <span class="badge ${m.status}">${m.status}</span>
          </div>
        </div>
        <div class="metrics">
          <span>Entropy H: <span class="metric-val">${m.entropy.toFixed(3)}</span></span>
          <span>Word-Rep: <span class="metric-val">${m.word_repeat_pct.toFixed(1)}%</span></span>
          <span>Char-Rep: <span class="metric-val">${m.char_repeat_pct.toFixed(1)}%</span></span>
        </div>
        <div class="text-box">${esc(v.level_texts[lvl] || "(empty)")}</div>
      </div>
    `;
  }).join("");
}

// --- Tab Navigation & Lazy Activation ---

document.querySelectorAll("nav button").forEach(btn => {
  btn.addEventListener("click", () => {
    stopAllAnimators();
    document.querySelectorAll("nav button").forEach(b => b.classList.remove("active"));
    document.querySelectorAll(".tab").forEach(t => t.classList.remove("active"));
    btn.classList.add("active");
    const tab = btn.dataset.tab;
    document.getElementById("tab-" + tab).classList.add("active");
    activateTab(tab);
  });
});

function activateTab(tab) {
  if (tabRan[tab]) return;
  tabRan[tab] = true;
  if (tab === "reconstruct") runReconstruct();
  else if (tab === "perturb") runPerturb();
  else if (tab === "generate") runGenerate();
  else if (tab === "xsum") runXsum();
  else if (tab === "tslarge") runTsLarge();
  else if (tab === "wmt14") {
    if (WMT_META && WMT_META.official_available) runWmt14Translate();
    if (WMT_META && WMT_META.domain_available) runWmtDomainRec();
  }
}

// --- Tabs 1-3: TinyStories Toy Lab ---

function renderRecLevel(lvl) {
  renderReconCards(lastRec, lvl, "rec-grid", "rec-lvl-label");
}

async function runReconstruct() {
  if (!META || !META.available) {
    setStatus("rec-status", "TinyStories checkpoints not found.", true);
    return;
  }
  const seq = nextSeq("rec");
  const text = document.getElementById("rec-text").value;
  setStatus("rec-status", `Running ${META.variants.length} Stage 1 models...`);
  try {
    const data = await api("/api/reconstruct", { text });
    if (seq !== reqSeq["rec"]) return;
    lastRec = data;
    setStatus("rec-status", `${lastRec.n_tokens} tokens decoded in ${lastRec.elapsed_ms} ms`);
    renderRecLevel(Number(document.getElementById("rec-slider").value));
  } catch (err) {
    if (seq === reqSeq["rec"]) setStatus("rec-status", "Error: " + err.message, true);
  }
}

async function runPerturb() {
  if (!META || !META.available) {
    setStatus("pert-status", "TinyStories checkpoints not found.", true);
    return;
  }
  const seq = nextSeq("pert");
  const text = document.getElementById("pert-text").value;
  const eps = Number(document.getElementById("pert-eps").value);
  const mode = document.getElementById("pert-mode").value;
  const seed = Number(document.getElementById("pert-seed").value);
  setStatus("pert-status", "Measuring flips...");
  try {
    const data = await api("/api/perturb", { text, eps, seed, mode });
    if (seq !== reqSeq["pert"]) return;
    setStatus("pert-status", `Done in ${data.elapsed_ms} ms (${data.mode}, eps=${data.eps.toFixed(2)})`);
    renderFlipCards(data, "pert-grid");
  } catch (err) {
    if (seq === reqSeq["pert"]) setStatus("pert-status", "Error: " + err.message, true);
  }
}

function renderGenLevel(lvl) {
  renderGenCards(lastGen, lvl, "gen-grid", "gen-lvl-label");
}

async function runGenerate() {
  if (!META || !META.available) {
    setStatus("gen-status", "TinyStories checkpoints not found.", true);
    return;
  }
  const seq = nextSeq("gen");
  const seed = Number(document.getElementById("gen-seed").value);
  const temperature = Number(document.getElementById("gen-temp").value);
  setStatus("gen-status", `Sampling ${META.variants.length} Stage 2 generators...`);
  try {
    const data = await api("/api/generate", { seed, temperature });
    if (seq !== reqSeq["gen"]) return;
    lastGen = data;
    setStatus("gen-status", `Generated in ${lastGen.elapsed_ms} ms (seed=${lastGen.seed}, T=${lastGen.temperature.toFixed(2)})`);
    renderGenLevel(Number(document.getElementById("gen-slider").value));
  } catch (err) {
    if (seq === reqSeq["gen"]) setStatus("gen-status", "Error: " + err.message, true);
  }
}

// --- Tab 4: Charts & Verified Study Tables ---

function renderWmt14TableInto(tableId, rows) {
  document.getElementById(tableId).innerHTML =
    `<thead><tr><th>WMT14 Variant</th><th>S1 Acc</th><th>S2 Acc</th><th>Flip@0.05</th><th>Gen. PPL</th><th>H</th><th>Word-Rep</th><th>Char-Rep</th><th>Note</th></tr></thead><tbody>` +
    rows.map(r => {
      const style = r.group === "collapse" ? ' style="color:var(--red)"' : "";
      const s1 = r.s1_acc != null ? r.s1_acc.toFixed(2) + "%" : "&mdash;";
      const s2 = r.s2_acc != null ? r.s2_acc.toFixed(2) + "%" : "&mdash;";
      const fl = r.flip != null ? r.flip.toFixed(2) + "%" : "&mdash;";
      const cr = r.char_rep != null ? r.char_rep.toFixed(1) + "%" : "&mdash;";
      return `<tr class="${r.group === "baseline" ? "highlight-row" : ""}"${style}><td>${esc(r.variant)}</td><td>${s1}</td><td>${s2}</td><td>${fl}</td><td><strong>${r.gen_ppl.toLocaleString()}</strong></td><td>${r.entropy.toFixed(3)}</td><td>${r.word_rep.toFixed(1)}%</td><td>${cr}</td><td>${esc(r.note)}</td></tr>`;
    }).join("") +
    `</tbody>`;
}

function renderCharts() {
  const pts = META.results;
  const colors = { baseline: "#38bdf8", itad: "#a78bfa", control: "#94a3b8", omp: "#f87171", signed: "#fb923c", hybrid: "#fbbf24", ours: "#34d399", collapse: "#64748b" };

  {
    const W = 560, H = 310, pad = { l: 58, r: 22, t: 22, b: 44 };
    const xMin = 85.5, xMax = 97.0;
    const yMin = Math.log10(180), yMax = Math.log10(7500);
    const sx = x => pad.l + (x - xMin) / (xMax - xMin) * (W - pad.l - pad.r);
    const sy = p => pad.t + (1 - (Math.log10(p) - yMin) / (yMax - yMin)) * (H - pad.t - pad.b);
    let svg = `<svg viewBox="0 0 ${W} ${H}" width="100%" height="${H}">`;
    [250, 500, 1000, 2000, 4000, 6000].forEach(t => {
      const y = sy(t);
      svg += `<line x1="${pad.l}" y1="${y}" x2="${W-pad.r}" y2="${y}" stroke="#1f2d4d" stroke-dasharray="3,3"/>`;
      svg += `<text x="${pad.l-8}" y="${y+4}" text-anchor="end" fill="#8fa1c7" font-size="11">${t}</text>`;
    });
    [86, 88, 90, 92, 94, 96].forEach(t => {
      const x = sx(t);
      svg += `<line x1="${x}" y1="${pad.t}" x2="${x}" y2="${H-pad.b}" stroke="#1f2d4d" stroke-dasharray="3,3"/>`;
      svg += `<text x="${x}" y="${H-pad.b+16}" text-anchor="middle" fill="#8fa1c7" font-size="11">${t}%</text>`;
    });
    svg += `<text x="${W/2}" y="${H-8}" text-anchor="middle" fill="#8fa1c7" font-size="12">Stage 1 Reconstruction Token Accuracy (%)</text>`;
    svg += `<text x="16" y="${H/2}" text-anchor="middle" fill="#8fa1c7" font-size="12" transform="rotate(-90 16 ${H/2})">Gen. PPL (log scale)</text>`;
    pts.forEach(p => {
      const cx = sx(p.s1_acc), cy = sy(p.gen_ppl);
      const r = p.group === "ours" ? 8 : (p.group === "baseline" ? 7 : 5);
      const stroke = p.group === "ours" ? "#ffffff" : "none";
      const op = p.group === "collapse" ? 0.55 : 0.95;
      svg += `<circle cx="${cx}" cy="${cy}" r="${r}" fill="${colors[p.group]}" stroke="${stroke}" stroke-width="2" opacity="${op}"><title>${esc(p.label)}: S1=${p.s1_acc}%, PPL=${p.gen_ppl}, H=${p.entropy}</title></circle>`;
      if (["baseline_gen", "track_d0_gen", "track_hybrid_gen", "track_hybrid_signed_gen", "control_b0a_gen", "track_d0_gen_corr"].includes(p.id)) {
        const dx = p.id === "track_hybrid_signed_gen" ? -6 : 8;
        const anchor = p.id === "track_hybrid_signed_gen" ? "end" : "start";
        const dy = p.id === "track_hybrid_signed_gen" ? 16 : 4;
        svg += `<text x="${cx+dx}" y="${cy+dy}" text-anchor="${anchor}" fill="${p.group === "ours" ? "#34d399" : "#cbd5e1"}" font-size="10.5" font-weight="${p.group === "ours" ? "700" : "500"}">${esc(p.label)}</text>`;
      }
    });
    svg += `</svg>`;
    document.getElementById("chart-pareto").innerHTML = svg;
  }

  {
    const W = 560, H = 310, pad = { l: 54, r: 22, t: 22, b: 44 };
    const xMin = 2.2, xMax = 4.75, yMin = 0, yMax = 55;
    const sx = x => pad.l + (x - xMin) / (xMax - xMin) * (W - pad.l - pad.r);
    const sy = y => pad.t + (1 - (y - yMin) / (yMax - yMin)) * (H - pad.t - pad.b);
    let svg = `<svg viewBox="0 0 ${W} ${H}" width="100%" height="${H}">`;
    svg += `<rect x="${pad.l}" y="${pad.t}" width="${sx(3.0)-pad.l}" height="${H-pad.t-pad.b}" fill="rgba(248,113,113,0.10)"/>`;
    svg += `<rect x="${pad.l}" y="${pad.t}" width="${W-pad.l-pad.r}" height="${sy(35)-pad.t}" fill="rgba(248,113,113,0.08)"/>`;
    svg += `<text x="${pad.l+8}" y="${pad.t+16}" fill="#f87171" font-size="11" font-weight="600">Repetition Collapse Zone</text>`;
    [0, 10, 20, 30, 40, 50].forEach(t => {
      const y = sy(t);
      svg += `<line x1="${pad.l}" y1="${y}" x2="${W-pad.r}" y2="${y}" stroke="#1f2d4d" stroke-dasharray="3,3"/>`;
      svg += `<text x="${pad.l-8}" y="${y+4}" text-anchor="end" fill="#8fa1c7" font-size="11">${t}%</text>`;
    });
    [2.5, 3.0, 3.5, 4.0, 4.5].forEach(t => {
      const x = sx(t);
      svg += `<line x1="${x}" y1="${pad.t}" x2="${x}" y2="${H-pad.b}" stroke="#1f2d4d" stroke-dasharray="3,3"/>`;
      svg += `<text x="${x}" y="${H-pad.b+16}" text-anchor="middle" fill="#8fa1c7" font-size="11">${t.toFixed(1)}</text>`;
    });
    svg += `<text x="${W/2}" y="${H-8}" text-anchor="middle" fill="#8fa1c7" font-size="12">Mean Unigram Entropy H</text>`;
    svg += `<text x="16" y="${H/2}" text-anchor="middle" fill="#8fa1c7" font-size="12" transform="rotate(-90 16 ${H/2})">Word-Repeat Rate (%)</text>`;
    pts.forEach(p => {
      const cx = sx(p.entropy), cy = sy(p.repeat);
      const r = p.group === "ours" ? 8 : (p.group === "baseline" ? 7 : 5);
      svg += `<circle cx="${cx}" cy="${cy}" r="${r}" fill="${colors[p.group]}" stroke="${p.group === "ours" ? "#fff" : "none"}" stroke-width="2"><title>${esc(p.label)}: H=${p.entropy}, repeat=${p.repeat}%, PPL=${p.gen_ppl}</title></circle>`;
      if (["baseline_gen", "track_hybrid_signed_gen", "control_b0a_gen", "track_d0_gen_corr", "control_b0a_upred_gen"].includes(p.id)) {
        const anchor = cx > W - 140 ? "end" : "start";
        const dx = anchor === "end" ? -10 : 9;
        svg += `<text x="${cx+dx}" y="${cy+4}" text-anchor="${anchor}" fill="${p.group === "ours" ? "#34d399" : "#cbd5e1"}" font-size="10.5" font-weight="${p.group === "ours" ? "700" : "500"}">${esc(p.label)}</text>`;
      }
    });
    svg += `</svg>`;
    document.getElementById("chart-collapse").innerHTML = svg;
  }

  if (META.flip_data) {
    const fd = META.flip_data;
    const W = 1080, H = 250, pad = { l: 54, r: 24, t: 24, b: 42 };
    const lvls = fd.levels;
    const series = [
      { name: "Baseline (EMA 0-11)", color: "#38bdf8", vals: fd.baseline_per_level["0.05"] },
      { name: "Hybrid abs() (EMA 0-7, abs OMP 8-11)", color: "#fbbf24", vals: fd.hybrid_per_level["0.05"] },
      { name: "Hybrid Signed (EMA 0-7, signed OMP 8-11)", color: "#34d399", vals: fd.hybrid_signed_per_level["0.05"] },
    ];
    const sx = i => pad.l + (i / (lvls.length - 1)) * (W - pad.l - pad.r);
    const sy = v => pad.t + (1 - v / 0.40) * (H - pad.t - pad.b);
    let svg = `<svg viewBox="0 0 ${W} ${H}" width="100%" height="${H}">`;
    svg += `<rect x="${sx(7.5)}" y="${pad.t}" width="${sx(11)-sx(7.5)+12}" height="${H-pad.t-pad.b}" fill="rgba(52,211,153,0.06)"/>`;
    svg += `<text x="${sx(9.5)}" y="${pad.t+14}" text-anchor="middle" fill="#34d399" font-size="11" font-weight="600">OMP Levels (8-11)</text>`;
    [0, 0.1, 0.2, 0.3, 0.4].forEach(t => {
      const y = sy(t);
      svg += `<line x1="${pad.l}" y1="${y}" x2="${W-pad.r}" y2="${y}" stroke="#1f2d4d" stroke-dasharray="3,3"/>`;
      svg += `<text x="${pad.l-8}" y="${y+4}" text-anchor="end" fill="#8fa1c7" font-size="11">${Math.round(t*100)}%</text>`;
    });
    lvls.forEach((sz, i) => {
      svg += `<text x="${sx(i)}" y="${H-pad.b+18}" text-anchor="middle" fill="#8fa1c7" font-size="11">L${i} (${sz})</text>`;
    });
    series.forEach((s, si) => {
      const d = s.vals.map((v, i) => `${i === 0 ? "M" : "L"}${sx(i).toFixed(1)},${sy(v).toFixed(1)}`).join(" ");
      svg += `<path d="${d}" fill="none" stroke="${s.color}" stroke-width="2.5"/>`;
      s.vals.forEach((v, i) => {
        svg += `<circle cx="${sx(i)}" cy="${sy(v)}" r="4" fill="${s.color}"><title>${s.name} L${i}: ${(v*100).toFixed(1)}%</title></circle>`;
      });
      svg += `<rect x="${pad.l + 10 + si * 280}" y="${pad.t+2}" width="12" height="4" fill="${s.color}"/>`;
      svg += `<text x="${pad.l + 28 + si * 280}" y="${pad.t+8}" fill="#e6edf7" font-size="11">${s.name}</text>`;
    });
    svg += `</svg>`;
    document.getElementById("chart-flips").innerHTML = svg;
  }

  if (META.seed_replication) {
    const sr = META.seed_replication;
    document.getElementById("seed-rep-table").innerHTML =
      `<thead><tr><th>Variant</th><th>Seed</th><th>S1 Acc</th><th>S2 Acc</th><th>rel-MSE</th><th>Gen. PPL</th><th>H</th><th>Rep</th></tr></thead><tbody>` +
      sr.map(r => `<tr class="${r.group === "ours" ? "highlight-row" : ""}"><td>${esc(r.variant)}</td><td>${r.seed}</td><td>${r.s1_acc.toFixed(2)}%</td><td>${r.s2_acc.toFixed(2)}%</td><td>${r.rel_mse.toFixed(3)}</td><td><strong>${r.gen_ppl.toFixed(2)}</strong></td><td>${r.entropy.toFixed(3)}</td><td>${r.repeat != null ? r.repeat.toFixed(1) + "%" : "&mdash;"}</td></tr>`).join("") +
      `<tr><td><strong>Mean &plusmn; std — baseline_gen</strong></td><td>0&ndash;2</td><td>87.49%</td><td>36.43%</td><td>0.682</td><td><strong>1,135.3 &plusmn; 19.7</strong></td><td>4.118</td><td>18.6%</td></tr>` +
      `<tr class="highlight-row"><td><strong>Mean &plusmn; std — track_hybrid_signed</strong></td><td>0&ndash;2</td><td><strong>92.92%</strong></td><td>28.26%</td><td>0.696</td><td><strong>1,132.9 &plusmn; 9.5</strong></td><td>4.158</td><td><strong>14.3%</strong></td></tr>` +
      `</tbody>`;
  }

  if (META.wmt14_results) {
    renderWmt14TableInto("wmt14-table", META.wmt14_results);
  }

  document.getElementById("results-table").innerHTML =
    `<thead><tr><th>Variant</th><th>Stage 1 Acc</th><th>Stage 2 Code Acc</th><th>Stage 2 rel-MSE</th><th>Gen. PPL</th><th>Entropy H</th><th>Word-Repeat</th></tr></thead><tbody>` +
    pts.map(p => `<tr class="${p.group === "ours" ? "highlight-row" : ""}"><td>${esc(p.label)}</td><td>${p.s1_acc.toFixed(2)}%</td><td>${p.s2_acc.toFixed(1)}%</td><td>${p.rel_mse.toFixed(3)}</td><td><strong>${p.gen_ppl.toLocaleString()}</strong></td><td>${p.entropy.toFixed(3)}</td><td>${p.repeat.toFixed(1)}%</td></tr>`).join("") +
    `</tbody>`;
}

// --- Tab 5: Large XSum ---

function renderXsumLevel(lvl) {
  if (!lastXsum) return;
  const maxLevels = Math.max(...lastXsum.variants.map(v => (v.levels || []).length), 9);
  const clamped = Math.min(lvl, maxLevels - 1);
  const progress = maxLevels > 1 ? clamped / (maxLevels - 1) : 1.0;
  document.getElementById("xsum-lvl-label").textContent = `Step ${clamped + 1}/${maxLevels}${clamped === maxLevels - 1 ? " — Final" : ""}`;
  document.getElementById("xsum-grid").innerHTML = lastXsum.variants.map(v => {
    const featured = v.id === "a2_k6_chol_s2_coupled" ? " featured" : "";
    const vK = v.stage_texts.length;
    const vIdx = Math.min(vK - 1, Math.round(progress * (vK - 1)));
    const vSize = v.levels && v.levels[vIdx] != null ? v.levels[vIdx] : "?";
    const kind = v.level_kinds[vIdx];
    const badgeCls = kind.startsWith("omp") ? "omp-signed" : kind;
    const r = v.rouge;
    const h = v.health;
    const rougeHtml = r
      ? `<span>ROUGE-1: <span class="metric-val">${r.rouge1.toFixed(1)}</span></span>
         <span>ROUGE-2: <span class="metric-val">${r.rouge2.toFixed(1)}</span></span>
         <span>ROUGE-L: <span class="metric-val">${r.rougeL.toFixed(1)}</span></span>`
      : "";
    const latHtml = v.elapsed_ms != null ? `<span>Time: <span class="metric-val">${v.elapsed_ms} ms</span></span>` : "";
    const repPct = (h.word_repeat_rate * 100).toFixed(1);
    const repBadge = h.word_repeat_rate > 0.25 ? "collapse" : "healthy";
    return `
      <div class="card${featured}">
        <div class="card-head">
          <div class="card-title"><span class="dot" style="background:${v.color}"></span>${esc(v.label)}</div>
          <div style="display:flex;gap:6px;align-items:center">
            <span class="badge ${badgeCls}">L${vIdx}/${vK} (${vSize}): ${kind}</span>
            <span class="badge ${repBadge}">rep ${repPct}%</span>
          </div>
        </div>
        <div class="metrics">
          ${rougeHtml}
          <span>Entropy H: <span class="metric-val">${h.word_entropy_H.toFixed(2)}</span></span>
          <span>Words: <span class="metric-val">${h.avg_words}</span></span>
          ${latHtml}
        </div>
        <div class="text-box">${esc(v.stage_texts[vIdx] || "(empty)")}</div>
      </div>
    `;
  }).join("");
}

async function runXsum() {
  if (!XSUM_META || !XSUM_META.available) return;
  const seq = nextSeq("xsum");
  const article = document.getElementById("xsum-article").value;
  const reference = document.getElementById("xsum-ref").value;
  const temperature = Number(document.getElementById("xsum-temp").value);
  const seed = Number(document.getElementById("xsum-seed").value);
  setStatus("xsum-status", `Running ${XSUM_META.variants.length} XSum models on ${XSUM_META.device}...`);
  try {
    const data = await api("/api/xsum/summarize", { article, reference, temperature, top_p: 0.9, seed });
    if (seq !== reqSeq["xsum"]) return;
    lastXsum = data;
    setStatus("xsum-status", `${lastXsum.n_doc_tokens} article tokens summarized in ${lastXsum.elapsed_ms} ms (${lastXsum.device}, T=${lastXsum.temperature.toFixed(2)})`);
    renderXsumLevel(Number(document.getElementById("xsum-slider").value));
  } catch (err) {
    if (seq === reqSeq["xsum"]) setStatus("xsum-status", "Error: " + err.message, true);
  }
}

function renderXsumBenchTable() {
  if (!XSUM_META || !XSUM_META.available) return;
  const p3 = XSUM_META.phase3_table || [];
  const p3El = document.getElementById("xsum-phase3-table");
  if (p3El && p3.length) {
    p3El.innerHTML =
      `<thead><tr><th>Track</th><th>Variant</th><th>K</th><th>Params</th><th>S1 Acc</th><th>TF Acc</th><th>Greedy R1 / R2 / RL</th><th>G-Rep</th><th>Sampled (T=0.7) R1 / R2 / RL</th><th>S-Rep</th><th>NCM Latency</th></tr></thead><tbody>` +
      p3.map(r => `<tr class="${r.highlight ? "highlight-row" : ""}"><td>${esc(r.group)}</td><td>${esc(r.label)}</td><td>${r.k}</td><td>${esc(r.params)}</td><td>${esc(r.s1_acc)}</td><td>${esc(r.tf_acc)}</td><td><strong>${esc(r.g_rouge)}</strong></td><td>${esc(r.g_rep)}</td><td>${esc(r.s_rouge)}</td><td>${esc(r.s_rep)}</td><td><strong>${esc(r.ncm_ms)}</strong></td></tr>`).join("") +
      `</tbody>`;
  }
  const b = XSUM_META.benchmarks;
  const rows = [];
  for (const spec of XSUM_META.variants) {
    const entry = b[spec.id] || {};
    const s1 = entry.stage1 || {};
    const g = entry.greedy || {};
    const s = entry.sampled || {};
    for (const [labelSuffix, metrics, hl] of [
      [" — Greedy (T=0.0)", g, spec.id === "a2_k6_chol_s2_coupled"],
      [" — Sampled (T=0.7, top_p=0.9)", s, false],
    ]) {
      rows.push({
        highlight: hl,
        label: spec.label + labelSuffix,
        s1_acc: s1.content_token_acc != null ? (s1.content_token_acc * 100).toFixed(2) + "%" : "—",
        s1_mse: s1.rel_mse != null ? s1.rel_mse.toFixed(4) : "—",
        tf_mse: metrics.teacher_forced_rel_mse != null ? metrics.teacher_forced_rel_mse.toFixed(4) : "—",
        r1: metrics.rouge1 != null ? metrics.rouge1.toFixed(2) : "—",
        r2: metrics.rouge2 != null ? metrics.rouge2.toFixed(2) : "—",
        rL: metrics.rougeL != null ? metrics.rougeL.toFixed(2) : "—",
        rep: metrics.word_repeat_rate != null ? (metrics.word_repeat_rate * 100).toFixed(1) + "%" : "—",
        H: metrics.word_entropy_H != null ? metrics.word_entropy_H.toFixed(3) : "—",
      });
    }
  }
  document.getElementById("xsum-bench-table").innerHTML =
    `<thead><tr><th>Variant &amp; Decode</th><th>S1 Content Acc</th><th>S1 rel-MSE</th><th>S2 TF rel-MSE</th><th>ROUGE-1</th><th>ROUGE-2</th><th>ROUGE-L</th><th>Word-Repeat</th><th>Entropy H</th></tr></thead><tbody>` +
    rows.map(r => `<tr class="${r.highlight ? "highlight-row" : ""}"><td>${esc(r.label)}</td><td>${r.s1_acc}</td><td>${r.s1_mse}</td><td>${r.tf_mse}</td><td><strong>${r.r1}</strong></td><td>${r.r2}</td><td><strong>${r.rL}</strong></td><td>${r.rep}</td><td>${r.H}</td></tr>`).join("") +
    `</tbody>`;
}

// --- Tab 6: Large TinyStories ---

function renderTsLargeLevel(lvl) {
  if (!lastTsl) return;
  const sizes = levelSizesFromVariants(lastTsl.variants, (TSL_META && TSL_META.levels) || []);
  document.getElementById("tsl-lvl-label").textContent = `L${lvl} (size ${sizes[lvl]}${lvl === sizes.length - 1 ? " — Final" : ""})`;
  document.getElementById("tsl-grid").innerHTML = lastTsl.variants.map(v => {
    const featured = v.id === "hybrid_signed_omp512" ? " featured" : "";
    const kind = v.level_kinds[lvl];
    const vStr = v.codebook_vs && v.codebook_vs[lvl] != null ? ` · V=${v.codebook_vs[lvl]}` : "";
    const h = v.health;
    const repPct = (h.word_repeat_rate * 100).toFixed(1);
    const charPct = (h.char_repeat_rate * 100).toFixed(1);
    const collapsed = h.mean_entropy_H < 3.0 || h.word_repeat_rate > 0.35 || h.char_repeat_rate > 0.15;
    return `
      <div class="card${featured}">
        <div class="card-head">
          <div class="card-title"><span class="dot" style="background:${v.color}"></span>${esc(v.label)}</div>
          <div style="display:flex;gap:6px;align-items:center">
            <span class="badge ${kind}">L${lvl}: ${kind}${vStr}</span>
            <span class="badge ${collapsed ? "collapse" : "healthy"}">${collapsed ? "collapse" : "healthy"}</span>
          </div>
        </div>
        <div class="metrics">
          <span>Entropy H: <span class="metric-val">${h.mean_entropy_H.toFixed(3)}</span></span>
          <span>Word-rep: <span class="metric-val">${repPct}%</span></span>
          <span>Char-rep: <span class="metric-val">${charPct}%</span></span>
          <span>Words: <span class="metric-val">${h.avg_words}</span></span>
        </div>
        <div class="text-box" style="min-height:140px">${esc(v.stage_texts[lvl] || "(empty)")}</div>
      </div>
    `;
  }).join("");
}

async function runTsLarge() {
  if (!TSL_META || !TSL_META.available) return;
  const seq = nextSeq("tsl");
  const seed = Number(document.getElementById("tsl-seed").value);
  const temperature = Number(document.getElementById("tsl-temp").value);
  const top_p = Number(document.getElementById("tsl-topp").value);
  setStatus("tsl-status", `Sampling ${TSL_META.variants.length} Large TinyStories models on ${TSL_META.device}...`);
  try {
    const data = await api("/api/ts_large/generate", { seed, temperature, top_p });
    if (seq !== reqSeq["tsl"]) return;
    lastTsl = data;
    if (data.variants.length !== TSL_META.variants.length) {
      TSL_META = await api("/api/ts_large/meta");
      renderTsLargeBenchTable();
    }
    setStatus("tsl-status", `Generated ${lastTsl.variants.length} models in ${lastTsl.elapsed_ms} ms (${lastTsl.device}, seed=${lastTsl.seed}, T=${lastTsl.temperature.toFixed(2)}, top_p=${lastTsl.top_p.toFixed(2)})`);
    renderTsLargeLevel(Number(document.getElementById("tsl-slider").value));
  } catch (err) {
    if (seq === reqSeq["tsl"]) setStatus("tsl-status", "Error: " + err.message, true);
  }
}

let tslHierMetric = "util";

function renderTsLargeFlipChart() {
  const el = document.getElementById("chart-tsl-flips");
  if (!el || !TSL_META || !TSL_META.available) return;
  const b = TSL_META.benchmarks || {};
  const specs = TSL_META.all_specs || TSL_META.variants || [];
  const lvls = TSL_META.levels || [];
  if (!lvls.length) return;
  const series = [];
  for (const spec of specs) {
    const flips = b[spec.id] && b[spec.id].stage1 && b[spec.id].stage1.cascaded_flip_rate_eps005;
    if (Array.isArray(flips) && flips.length === lvls.length) {
      series.push({ name: spec.short || spec.label, color: spec.color, vals: flips });
    }
  }
  if (!series.length) return;
  const W = 560, H = 260, pad = { l: 44, r: 16, t: 38, b: 36 };
  const maxVal = Math.max(0.40, ...series.flatMap(s => s.vals));
  const yTop = Math.ceil(maxVal * 10) / 10;
  const sx = i => pad.l + (i / (lvls.length - 1)) * (W - pad.l - pad.r);
  const sy = v => pad.t + (1 - v / yTop) * (H - pad.t - pad.b);
  let svg = `<svg viewBox="0 0 ${W} ${H}" width="100%" height="${H}">`;
  svg += `<rect x="${sx(7.5)}" y="${pad.t}" width="${sx(11)-sx(7.5)+8}" height="${H-pad.t-pad.b}" fill="rgba(52,211,153,0.06)"/>`;
  svg += `<text x="${sx(9.5)}" y="${pad.t+14}" text-anchor="middle" fill="#34d399" font-size="10" font-weight="600">OMP (L8&ndash;L11)</text>`;
  for (let t = 0; t <= yTop + 1e-6; t += 0.1) {
    const y = sy(t);
    svg += `<line x1="${pad.l}" y1="${y}" x2="${W-pad.r}" y2="${y}" stroke="#1f2d4d" stroke-dasharray="3,3"/>`;
    svg += `<text x="${pad.l-6}" y="${y+3}" text-anchor="end" fill="#8fa1c7" font-size="10">${Math.round(t*100)}%</text>`;
  }
  lvls.forEach((sz, i) => {
    svg += `<text x="${sx(i)}" y="${H-pad.b+15}" text-anchor="middle" fill="#8fa1c7" font-size="10">L${i}</text>`;
  });
  series.forEach((s, si) => {
    const d = s.vals.map((v, i) => `${i === 0 ? "M" : "L"}${sx(i).toFixed(1)},${sy(v).toFixed(1)}`).join(" ");
    svg += `<path d="${d}" fill="none" stroke="${s.color}" stroke-width="2.2"/>`;
    s.vals.forEach((v, i) => {
      svg += `<circle cx="${sx(i)}" cy="${sy(v)}" r="3.5" fill="${s.color}"><title>${esc(s.name)} L${i} (${lvls[i]}): ${(v*100).toFixed(2)}%</title></circle>`;
    });
    const col = si % 2, row = Math.floor(si / 2);
    const lx = pad.l + col * 245, ly = 10 + row * 14;
    svg += `<rect x="${lx}" y="${ly}" width="10" height="4" fill="${s.color}"/>`;
    svg += `<text x="${lx + 15}" y="${ly + 5}" fill="#e6edf7" font-size="10">${esc(s.name)}</text>`;
  });
  svg += `</svg>`;
  el.innerHTML = svg;
}

function renderTsLargeHierChart() {
  const el = document.getElementById("chart-tsl-hier");
  if (!el || !TSL_META || !TSL_META.available) return;
  const b = TSL_META.benchmarks || {};
  const specs = TSL_META.all_specs || TSL_META.variants || [];
  const lvls = TSL_META.levels || [];
  if (!lvls.length) return;
  const key = tslHierMetric === "acc" ? "per_level_content_acc" : "per_level_util";
  const series = [];
  for (const spec of specs) {
    const vals = b[spec.id] && b[spec.id].stage1 && b[spec.id].stage1[key];
    if (Array.isArray(vals) && vals.length === lvls.length) {
      series.push({ name: spec.short || spec.label, color: spec.color, vals });
    }
  }
  if (!series.length) return;
  const W = 560, H = 240, pad = { l: 44, r: 16, t: 38, b: 36 };
  const sx = i => pad.l + (i / (lvls.length - 1)) * (W - pad.l - pad.r);
  const sy = v => pad.t + (1 - v) * (H - pad.t - pad.b);
  let svg = `<svg viewBox="0 0 ${W} ${H}" width="100%" height="${H}">`;
  if (tslHierMetric === "util") {
    svg += `<rect x="${sx(1.6)}" y="${pad.t}" width="${sx(4.4)-sx(1.6)}" height="${H-pad.t-pad.b}" fill="rgba(248,113,113,0.08)"/>`;
    svg += `<text x="${sx(3)}" y="${pad.t+14}" text-anchor="middle" fill="#f87171" font-size="10" font-weight="600">L2&ndash;L4 Collapse</text>`;
  } else {
    svg += `<rect x="${sx(9.6)}" y="${pad.t}" width="${sx(11)-sx(9.6)+8}" height="${H-pad.t-pad.b}" fill="rgba(251,191,36,0.08)"/>`;
    svg += `<text x="${sx(10.3)}" y="${pad.t+14}" text-anchor="middle" fill="#fbbf24" font-size="10" font-weight="600">L11 Burden</text>`;
  }
  [0, 0.25, 0.5, 0.75, 1.0].forEach(t => {
    const y = sy(t);
    svg += `<line x1="${pad.l}" y1="${y}" x2="${W-pad.r}" y2="${y}" stroke="#1f2d4d" stroke-dasharray="3,3"/>`;
    svg += `<text x="${pad.l-6}" y="${y+3}" text-anchor="end" fill="#8fa1c7" font-size="10">${Math.round(t*100)}%</text>`;
  });
  lvls.forEach((sz, i) => {
    svg += `<text x="${sx(i)}" y="${H-pad.b+15}" text-anchor="middle" fill="#8fa1c7" font-size="10">L${i}</text>`;
  });
  series.forEach((s, si) => {
    const d = s.vals.map((v, i) => `${i === 0 ? "M" : "L"}${sx(i).toFixed(1)},${sy(v).toFixed(1)}`).join(" ");
    svg += `<path d="${d}" fill="none" stroke="${s.color}" stroke-width="2.2"/>`;
    s.vals.forEach((v, i) => {
      svg += `<circle cx="${sx(i)}" cy="${sy(v)}" r="3.5" fill="${s.color}"><title>${esc(s.name)} L${i} (${lvls[i]}): ${(v*100).toFixed(1)}%</title></circle>`;
    });
    const col = si % 2, row = Math.floor(si / 2);
    const lx = pad.l + col * 245, ly = 10 + row * 14;
    svg += `<rect x="${lx}" y="${ly}" width="10" height="4" fill="${s.color}"/>`;
    const suffix = tslHierMetric === "acc" ? ` (L11 +${((s.vals[11]-s.vals[10])*100).toFixed(1)}pp)` : "";
    svg += `<text x="${lx + 15}" y="${ly + 5}" fill="#e6edf7" font-size="10">${esc(s.name + suffix)}</text>`;
  });
  svg += `</svg>`;
  el.innerHTML = svg;
}

function renderTsLargeBenchTable() {
  if (!TSL_META || !TSL_META.available) return;
  renderTsLargeFlipChart();
  renderTsLargeHierChart();
  const b = TSL_META.benchmarks || {};
  const specs = TSL_META.all_specs || TSL_META.variants || [];
  const rows = [
    { hl: false, label: "Toy TinyStories — Baseline EMA (1.5M, 3-seed §20)", s1: "87.49%", mse: "—", flip: "11.1%", tf_acc: "36.43%", tf_mse: "0.682", ppl1: "1,135.3 ± 19.7", ppl2: "—", H: "4.118", rep: "18.6%" },
    { hl: false, label: "Toy TinyStories — Hybrid Signed (1.5M, 3-seed §20)", s1: "92.92%", mse: "—", flip: "—", tf_acc: "28.26%", tf_mse: "0.696", ppl1: "1,132.9 ± 9.5", ppl2: "—", H: "4.158", rep: "14.3%" },
  ];
  for (const spec of specs) {
    const e = b[spec.id];
    if (!e) continue;
    const s1 = e.stage1 || {};
    const hasT1 = e.t1 && Object.keys(e.t1).length > 0;
    const hasNuc = e.nucleus && Object.keys(e.nucleus).length > 0;
    const s1Acc = s1.content_token_acc != null ? (s1.content_token_acc * 100).toFixed(2) + "%" : "—";
    const s1Mse = s1.rel_mse != null ? s1.rel_mse.toFixed(4) : "—";
    const s1Flip = s1.mean_flip_rate_eps005 != null ? (s1.mean_flip_rate_eps005 * 100).toFixed(2) + "%" : "—";
    if (!hasT1 && !hasNuc) {
      if (Object.keys(s1).length > 0) {
        rows.push({
          hl: false,
          label: spec.label + " — Stage 2 running…",
          s1: s1Acc,
          mse: s1Mse,
          flip: s1Flip,
          tf_acc: "—",
          tf_mse: "—",
          ppl1: "pending",
          ppl2: "pending",
          H: "—",
          rep: "—",
        });
      }
      continue;
    }
    for (const [suffix, m, hl] of [
      [" — T=1.0, top_p=1.0", e.t1 || {}, false],
      [" — T=0.85, top_p=0.9", e.nucleus || {}, spec.id === "hybrid_signed_omp512"],
    ]) {
      rows.push({
        hl,
        label: spec.label + suffix,
        s1: s1Acc,
        mse: s1Mse,
        flip: s1Flip,
        tf_acc: m.teacher_forced_code_acc != null ? (m.teacher_forced_code_acc * 100).toFixed(2) + "%" : "—",
        tf_mse: m.teacher_forced_rel_mse != null ? m.teacher_forced_rel_mse.toFixed(4) : "—",
        ppl1: m.gen_ppl_gpt2 != null ? m.gen_ppl_gpt2.toFixed(2) : "—",
        ppl2: m.gen_ppl_gpt2_medium != null ? m.gen_ppl_gpt2_medium.toFixed(2) : "—",
        H: m.mean_entropy_H != null ? m.mean_entropy_H.toFixed(3) : "—",
        rep: m.word_repeat_rate != null ? (m.word_repeat_rate * 100).toFixed(1) + "%" : "—",
      });
    }
  }
  document.getElementById("tsl-bench-table").innerHTML =
    `<thead><tr><th>Variant &amp; Decode</th><th>S1 Acc</th><th>S1 rel-MSE</th><th>Flip @ 0.05</th><th>S2 TF Acc</th><th>S2 TF rel-MSE</th><th>Gen. PPL (GPT-2)</th><th>Gen. PPL (GPT-2 Med)</th><th>Entropy H</th><th>Word-Rep</th></tr></thead><tbody>` +
    rows.map(r => `<tr class="${r.hl ? "highlight-row" : ""}"><td>${esc(r.label)}</td><td>${r.s1}</td><td>${r.mse}</td><td>${r.flip}</td><td>${r.tf_acc}</td><td>${r.tf_mse}</td><td><strong>${r.ppl1}</strong></td><td><strong>${r.ppl2}</strong></td><td>${r.H}</td><td>${r.rep}</td></tr>`).join("") +
    `</tbody>`;
}

// --- Tab 7: WMT14 Translation & Domain Lab ---

function syncWmtSoftControls() {
  const soft = document.getElementById("wmt-soft").checked;
  document.getElementById("wmt-topk").disabled = soft;
  document.getElementById("wmt-seed").disabled = soft;
  document.getElementById("wmt-temp-wrap").title = soft
    ? "Soft temperature (scales softmax weights over codebook embeddings)"
    : "Sampling temperature for top-k hard code sampling";
}

function renderWmtTranslateLevel(lvl) {
  if (!lastWmtTr) return;
  const levels = lastWmtTr.levels || [];
  document.getElementById("wmt-tr-lvl-label").textContent =
    `L${lvl} (size ${levels[lvl]}${lvl === levels.length - 1 ? " — Final" : ""})`;
  const bleuHtml = lastWmtTr.bleu4 != null
    ? `<span>Sentence BLEU-4: <span class="metric-val">${lastWmtTr.bleu4.toFixed(1)}</span></span>`
    : "";
  const decodeDesc = lastWmtTr.soft_decisions
    ? `soft (soft_T=${lastWmtTr.temperature.toFixed(2)})`
    : `hard (top-k=${lastWmtTr.top_k}, T=${lastWmtTr.temperature.toFixed(2)})`;
  const trCard = `
    <div class="card featured">
      <div class="card-head">
        <div class="card-title"><span class="dot" style="background:#38bdf8"></span>Official NCM 264M Translation (De &rarr; En)</div>
        <div style="display:flex;gap:6px;align-items:center">
          <span class="badge ema">L${lvl}: ${levels[lvl]} concepts</span>
          <span class="badge healthy">${esc(lastWmtTr.device)} &middot; ${lastWmtTr.elapsed_ms} ms</span>
        </div>
      </div>
      <div class="metrics">
        ${bleuHtml}
        <span>Source tokens: <span class="metric-val">${lastWmtTr.n_src_tokens}</span></span>
        <span>Decode: <span class="metric-val">${decodeDesc}</span></span>
      </div>
      <div class="text-box">${esc(lastWmtTr.level_texts[lvl] || "(empty)")}</div>
    </div>
  `;

  let probeCard = "";
  const p = lastWmtTr.omp_probe;
  if (p && p.levels && p.levels.length) {
    const cur = p.levels[lvl] || p.levels[p.levels.length - 1];
    const barsHtml = p.levels.map(r => {
      const w1 = Math.min(100, Math.round(r.rel_mse_1nn * 100));
      const w4 = Math.min(100, Math.round(r.rel_mse_s4 * 100));
      const activeStyle = r.level_idx === lvl ? "background:rgba(52,211,153,0.12);border-radius:4px;padding:1px 4px;margin:0 -4px" : "";
      return `
        <div class="hm-row" style="${activeStyle}">
          <span class="hm-lbl">L${r.level_idx} (n=${r.level_len})</span>
          <div style="flex:1;display:flex;flex-direction:column;gap:2px">
            <div style="height:5px;width:${w1}%;background:#38bdf8;border-radius:2px" title="1-NN rel-MSE: ${r.rel_mse_1nn}"></div>
            <div style="height:5px;width:${w4}%;background:#34d399;border-radius:2px" title="OMP s=4 rel-MSE: ${r.rel_mse_s4}"></div>
          </div>
          <span class="hm-pct" style="width:94px;font-size:10.5px">${r.rel_mse_1nn.toFixed(2)} &rarr; <strong style="color:var(--accent)">${r.rel_mse_s4.toFixed(2)}</strong></span>
        </div>
      `;
    }).join("");
    probeCard = `
      <div class="card">
        <div class="card-head">
          <div class="card-title"><span class="dot" style="background:#34d399"></span>Live Tier-1 Frozen-Codebook OMP Probe (Autoencoder, NOT Translation)</div>
          <span class="badge omp-signed">&minus;${p.mse_drop_pct.toFixed(1)}% mean rel-MSE at s=4</span>
        </div>
        <div class="metrics">
          <span>Mean rel-MSE: <span class="metric-val">${p.mean_rel_mse_1nn.toFixed(3)} &rarr; <span style="color:var(--accent)">${p.mean_rel_mse_s4.toFixed(3)}</span></span></span>
          <span>L${lvl} Recon Acc: <span class="metric-val">${cur.acc_1nn_pct.toFixed(1)}% (1-NN) vs. ${cur.acc_s4_pct.toFixed(1)}% (s=4)</span></span>
        </div>
        <div class="heatmap">${barsHtml}</div>
        <div style="font-size:11.5px;color:var(--muted)">
          <div style="margin-bottom:4px"><em>Reconstructing English target through frozen 144M VQ-VAE at L${lvl} (drag slider to L4&ndash;L6 to see the gap; both saturate near 100% at L10):</em></div>
          <span style="color:#38bdf8">&#9632; 1-NN EMA (L${lvl}, ${cur.acc_1nn_pct.toFixed(1)}%):</span> ${esc(cur.text_1nn)}<br/>
          <span style="color:#34d399">&#9632; 4-sparse OMP (L${lvl}, ${cur.acc_s4_pct.toFixed(1)}%):</span> ${esc(cur.text_s4)}
        </div>
      </div>
    `;
  }
  document.getElementById("wmt-translate-grid").innerHTML = trCard + probeCard;
}

async function runWmt14Translate() {
  if (!WMT_META || !WMT_META.official_available) return;
  const seq = nextSeq("wmt-tr");
  const german = document.getElementById("wmt-german").value;
  const reference = document.getElementById("wmt-ref").value;
  const temperature = Number(document.getElementById("wmt-temp").value);
  const top_k = Number(document.getElementById("wmt-topk").value);
  const soft_decisions = document.getElementById("wmt-soft").checked;
  const seed = Number(document.getElementById("wmt-seed").value);
  const badge = document.getElementById("wmt-off-badge");
  setStatus(
    "wmt-translate-status",
    WMT_META.official_loaded
      ? `Translating + probing frozen OMP on ${WMT_META.official_device}...`
      : `First click: loading 264M official WMT14 checkpoint onto ${WMT_META.official_device} (~3s)...`
  );
  try {
    const data = await api("/api/wmt14/translate", {
      german, reference, temperature, top_k, soft_decisions, seed, run_omp_probe: true,
    });
    if (seq !== reqSeq["wmt-tr"]) return;
    lastWmtTr = data;
    WMT_META.official_loaded = true;
    badge.className = "badge healthy";
    badge.textContent = `Loaded on ${lastWmtTr.device}`;
    const loadNote = lastWmtTr.first_load_ms > 0 ? ` (initial load ${(lastWmtTr.first_load_ms / 1000).toFixed(2)}s)` : "";
    setStatus("wmt-translate-status", `Translated ${lastWmtTr.n_src_tokens} src tokens in ${lastWmtTr.elapsed_ms} ms${loadNote}`);
    renderWmtTranslateLevel(Number(document.getElementById("wmt-tr-slider").value));
  } catch (err) {
    if (seq === reqSeq["wmt-tr"]) setStatus("wmt-translate-status", "Error: " + err.message, true);
  }
}

function setWmtDomainMode(mode) {
  wmtDomainMode = mode;
  for (const m of ["rec", "pert", "gen"]) {
    document.getElementById("wmt-sub-" + m).style.display = m === mode ? "block" : "none";
    document.getElementById("wmt-mode-" + m).className = m === mode ? "btn" : "btn secondary";
  }
  if (mode === "rec") {
    if (lastWmtRec) renderWmtRecLevel(Number(document.getElementById("wmt-rec-slider").value));
    else runWmtDomainRec();
  } else if (mode === "pert") {
    if (lastWmtPert) renderFlipCards(lastWmtPert, "wmt-domain-grid");
    else runWmtDomainPert();
  } else {
    if (lastWmtGen) renderWmtGenLevel(Number(document.getElementById("wmt-gen-slider").value));
    else runWmtDomainGen();
  }
}

function renderWmtRecLevel(lvl) {
  if (wmtDomainMode !== "rec") return;
  renderReconCards(lastWmtRec, lvl, "wmt-domain-grid", "wmt-rec-lvl-label");
}

async function runWmtDomainRec() {
  if (!WMT_META || !WMT_META.domain_available) return;
  const seq = nextSeq("wmt-rec");
  const text = document.getElementById("wmt-domain-text").value;
  setStatus("wmt-rec-status", `Encoding across ${WMT_META.domain_variants.length} WMT14 models...`);
  try {
    const data = await api("/api/wmt14/reconstruct", { text });
    if (seq !== reqSeq["wmt-rec"]) return;
    lastWmtRec = data;
    setStatus("wmt-rec-status", `${lastWmtRec.n_tokens} tokens encoded in ${lastWmtRec.elapsed_ms} ms`);
    if (wmtDomainMode === "rec") renderWmtRecLevel(Number(document.getElementById("wmt-rec-slider").value));
  } catch (err) {
    if (seq === reqSeq["wmt-rec"]) setStatus("wmt-rec-status", "Error: " + err.message, true);
  }
}

async function runWmtDomainPert() {
  if (!WMT_META || !WMT_META.domain_available) return;
  const seq = nextSeq("wmt-pert");
  const text = document.getElementById("wmt-domain-text").value;
  const eps = Number(document.getElementById("wmt-pert-eps").value);
  const mode = document.getElementById("wmt-pert-mode").value;
  const seed = Number(document.getElementById("wmt-pert-seed").value);
  setStatus("wmt-pert-status", `Perturbing across ${WMT_META.domain_variants.length} WMT14 models...`);
  try {
    const data = await api("/api/wmt14/perturb", { text, eps, seed, mode });
    if (seq !== reqSeq["wmt-pert"]) return;
    lastWmtPert = data;
    setStatus("wmt-pert-status", `Computed in ${lastWmtPert.elapsed_ms} ms (eps=${eps.toFixed(2)}, ${mode})`);
    if (wmtDomainMode === "pert") renderFlipCards(lastWmtPert, "wmt-domain-grid");
  } catch (err) {
    if (seq === reqSeq["wmt-pert"]) setStatus("wmt-pert-status", "Error: " + err.message, true);
  }
}

function renderWmtGenLevel(lvl) {
  if (wmtDomainMode !== "gen") return;
  renderGenCards(lastWmtGen, lvl, "wmt-domain-grid", "wmt-gen-lvl-label");
}

async function runWmtDomainGen() {
  if (!WMT_META || !WMT_META.domain_available) return;
  const seq = nextSeq("wmt-gen");
  const seed = Number(document.getElementById("wmt-gen-seed").value);
  const temperature = Number(document.getElementById("wmt-gen-temp").value);
  setStatus("wmt-gen-status", `Sampling ${WMT_META.domain_variants.length} WMT14 Stage 2 generators...`);
  try {
    const data = await api("/api/wmt14/generate", { seed, temperature });
    if (seq !== reqSeq["wmt-gen"]) return;
    lastWmtGen = data;
    setStatus("wmt-gen-status", `Generated in ${lastWmtGen.elapsed_ms} ms (seed=${seed}, T=${temperature.toFixed(2)})`);
    if (wmtDomainMode === "gen") renderWmtGenLevel(Number(document.getElementById("wmt-gen-slider").value));
  } catch (err) {
    if (seq === reqSeq["wmt-gen"]) setStatus("wmt-gen-status", "Error: " + err.message, true);
  }
}

function renderWmtTables() {
  if (!WMT_META) return;
  renderWmt14TableInto("wmt-bench-table", WMT_META.full_table);
  const t1 = WMT_META.tier1_n300 || [];
  if (t1.length) {
    document.getElementById("wmt-tier1-table").innerHTML =
      `<thead><tr><th>Level</th><th>Size</th><th>1-NN MSE</th><th>OMP s=1</th><th>OMP s=2</th><th>OMP s=4</th><th>1-NN Util</th><th>s=4 Util</th></tr></thead><tbody>` +
      t1.map(r => `<tr><td>L${r.level_idx}</td><td>${r.level_len}</td><td>${r.rel_mse_1nn.toFixed(3)}</td><td>${r.rel_mse_s1.toFixed(3)}</td><td>${r.rel_mse_s2.toFixed(3)}</td><td><strong style="color:var(--accent)">${r.rel_mse_s4.toFixed(3)}</strong></td><td>${r.util_1nn.toFixed(1)}%</td><td>${r.util_s4.toFixed(1)}%</td></tr>`).join("") +
      `</tbody>`;
  }
}

// --- Initialization ---

async function initCore() {
  META = await api("/api/meta");
  for (const selId of ["rec-preset", "pert-preset"]) {
    const sel = document.getElementById(selId);
    sel.innerHTML = META.presets.map((p, i) => `<option value="${i}">${esc(p.title)}</option>`).join("");
  }
  document.getElementById("rec-text").value = META.presets[0].text;
  document.getElementById("pert-text").value = META.presets[0].text;

  document.getElementById("rec-preset").addEventListener("change", e => {
    document.getElementById("rec-text").value = META.presets[Number(e.target.value)].text;
    runReconstruct();
  });
  document.getElementById("pert-preset").addEventListener("change", e => {
    document.getElementById("pert-text").value = META.presets[Number(e.target.value)].text;
    runPerturb();
  });

  document.getElementById("rec-run").addEventListener("click", runReconstruct);
  document.getElementById("rec-slider").addEventListener("input", e => renderRecLevel(Number(e.target.value)));
  bindAnimator("rec-play", "rec-slider", renderRecLevel, 320);

  document.getElementById("pert-eps").addEventListener("input", e => {
    document.getElementById("pert-eps-lbl").textContent = Number(e.target.value).toFixed(2);
  });
  document.getElementById("pert-run").addEventListener("click", runPerturb);

  document.getElementById("gen-temp").addEventListener("input", e => {
    document.getElementById("gen-temp-lbl").textContent = Number(e.target.value).toFixed(2);
  });
  document.getElementById("gen-run").addEventListener("click", runGenerate);
  document.getElementById("gen-random").addEventListener("click", () => {
    document.getElementById("gen-seed").value = Math.floor(Math.random() * 10000);
    runGenerate();
  });
  document.getElementById("gen-slider").addEventListener("input", e => renderGenLevel(Number(e.target.value)));

  renderCharts();
}

async function initXsum() {
  XSUM_META = await api("/api/xsum/meta");
  if (!XSUM_META.available) {
    setStatus("xsum-status", "XSum checkpoints not found in artifacts/xsum_exp/.", true);
    return;
  }
  const sel = document.getElementById("xsum-preset");
  sel.innerHTML = XSUM_META.presets.map((p, i) => `<option value="${i}">${esc(p.title)}</option>`).join("");
  if (XSUM_META.presets.length > 0) {
    const defIdx = XSUM_META.presets.length > 1 ? 1 : 0;
    sel.value = String(defIdx);
    document.getElementById("xsum-article").value = XSUM_META.presets[defIdx].document;
    document.getElementById("xsum-ref").value = XSUM_META.presets[defIdx].summary;
  }
  sel.addEventListener("change", e => {
    const p = XSUM_META.presets[Number(e.target.value)];
    document.getElementById("xsum-article").value = p.document;
    document.getElementById("xsum-ref").value = p.summary;
    runXsum();
  });
  document.getElementById("xsum-temp").addEventListener("input", e => {
    document.getElementById("xsum-temp-lbl").textContent = Number(e.target.value).toFixed(2);
  });
  document.getElementById("xsum-run").addEventListener("click", runXsum);
  document.getElementById("xsum-slider").addEventListener("input", e => renderXsumLevel(Number(e.target.value)));
  bindAnimator("xsum-play", "xsum-slider", renderXsumLevel, 360);
  renderXsumBenchTable();
}

async function initTsLarge() {
  TSL_META = await api("/api/ts_large/meta");
  if (!TSL_META.available) {
    setStatus("tsl-status", "Large TinyStories checkpoints not found in artifacts/ts_large/.", true);
    return;
  }
  document.getElementById("tsl-temp").addEventListener("input", e => {
    document.getElementById("tsl-temp-lbl").textContent = Number(e.target.value).toFixed(2);
  });
  document.getElementById("tsl-topp").addEventListener("input", e => {
    document.getElementById("tsl-topp-lbl").textContent = Number(e.target.value).toFixed(2);
  });
  document.getElementById("tsl-run").addEventListener("click", runTsLarge);
  document.getElementById("tsl-random").addEventListener("click", () => {
    document.getElementById("tsl-seed").value = Math.floor(Math.random() * 10000);
    runTsLarge();
  });
  document.getElementById("tsl-slider").addEventListener("input", e => renderTsLargeLevel(Number(e.target.value)));
  bindAnimator("tsl-play", "tsl-slider", renderTsLargeLevel, 320);
  const setHierMetric = m => {
    tslHierMetric = m;
    document.getElementById("tsl-hier-util").className = m === "util" ? "btn" : "btn secondary";
    document.getElementById("tsl-hier-acc").className = m === "acc" ? "btn" : "btn secondary";
    renderTsLargeHierChart();
  };
  document.getElementById("tsl-hier-util").addEventListener("click", () => setHierMetric("util"));
  document.getElementById("tsl-hier-acc").addEventListener("click", () => setHierMetric("acc"));
  renderTsLargeBenchTable();
}

async function initWmt14() {
  WMT_META = await api("/api/wmt14/meta");
  const sel = document.getElementById("wmt-preset");
  sel.innerHTML = WMT_META.presets.map((p, i) => `<option value="${i}">${esc(p.title)}</option>`).join("");
  const applyPreset = idx => {
    const p = WMT_META.presets[idx];
    if (!p) return;
    document.getElementById("wmt-german").value = p.german;
    document.getElementById("wmt-ref").value = p.english;
    document.getElementById("wmt-domain-text").value = p.english;
    lastWmtRec = null;
    lastWmtPert = null;
  };
  applyPreset(0);
  sel.addEventListener("change", () => {
    applyPreset(Number(sel.value));
    if (WMT_META.official_loaded) runWmt14Translate();
    if (wmtDomainMode === "rec") runWmtDomainRec();
    else if (wmtDomainMode === "pert") runWmtDomainPert();
  });
  document.getElementById("wmt-domain-text").addEventListener("input", () => {
    lastWmtRec = null;
    lastWmtPert = null;
  });

  document.getElementById("wmt-soft").addEventListener("change", syncWmtSoftControls);
  syncWmtSoftControls();
  document.getElementById("wmt-temp").addEventListener("input", e => {
    document.getElementById("wmt-temp-lbl").textContent = Number(e.target.value).toFixed(2);
  });
  document.getElementById("wmt-translate-btn").addEventListener("click", runWmt14Translate);
  document.getElementById("wmt-tr-slider").addEventListener("input", e => renderWmtTranslateLevel(Number(e.target.value)));
  bindAnimator("wmt-tr-play", "wmt-tr-slider", renderWmtTranslateLevel, 320);

  document.getElementById("wmt-mode-rec").addEventListener("click", () => setWmtDomainMode("rec"));
  document.getElementById("wmt-mode-pert").addEventListener("click", () => setWmtDomainMode("pert"));
  document.getElementById("wmt-mode-gen").addEventListener("click", () => setWmtDomainMode("gen"));
  document.getElementById("wmt-rec-run").addEventListener("click", runWmtDomainRec);
  document.getElementById("wmt-rec-slider").addEventListener("input", e => renderWmtRecLevel(Number(e.target.value)));
  document.getElementById("wmt-pert-eps").addEventListener("input", e => {
    document.getElementById("wmt-pert-eps-lbl").textContent = Number(e.target.value).toFixed(2);
  });
  document.getElementById("wmt-pert-run").addEventListener("click", runWmtDomainPert);
  document.getElementById("wmt-gen-temp").addEventListener("input", e => {
    document.getElementById("wmt-gen-temp-lbl").textContent = Number(e.target.value).toFixed(2);
  });
  document.getElementById("wmt-gen-run").addEventListener("click", runWmtDomainGen);
  document.getElementById("wmt-gen-random").addEventListener("click", () => {
    document.getElementById("wmt-gen-seed").value = Math.floor(Math.random() * 10000);
    runWmtDomainGen();
  });
  document.getElementById("wmt-gen-slider").addEventListener("input", e => renderWmtGenLevel(Number(e.target.value)));

  if (!WMT_META.official_available) {
    document.getElementById("wmt-off-badge").textContent = "Checkpoints missing";
    document.getElementById("wmt-off-badge").className = "badge collapse";
  } else if (WMT_META.official_loaded) {
    document.getElementById("wmt-off-badge").textContent = `Loaded on ${WMT_META.official_device}`;
    document.getElementById("wmt-off-badge").className = "badge healthy";
  }
  renderWmtTables();
}

async function init() {
  await Promise.allSettled([initCore(), initXsum(), initTsLarge(), initWmt14()]);
  // Run only the initially visible tab; other tabs run lazily on first click.
  activateTab("reconstruct");
}

init();
