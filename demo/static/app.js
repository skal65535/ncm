"use strict";

const appState = {
  xsumMeta: null,
  demoMeta: null,
  tslMeta: null,
  wmtMeta: null,
  xsumDecodeMode: "tail_greedy",
  tableFilter: "ALL",
};

const $ = (id) => document.getElementById(id);

function esc(s) {
  return String(s ?? "")
    .replace(/&/g, "&amp;")
    .replace(/</g, "&lt;")
    .replace(/>/g, "&gt;")
    .replace(/"/g, "&quot;");
}

function setupTabs() {
  $("main-tabs").querySelectorAll(".tab").forEach((btn) => {
    btn.addEventListener("click", () => {
      $("main-tabs").querySelectorAll(".tab").forEach((b) => b.classList.remove("active"));
      document.querySelectorAll(".tab-panel").forEach((p) => p.classList.remove("active"));
      btn.classList.add("active");
      $(`tab-${btn.dataset.tab}`).classList.add("active");
    });
  });
}

function syncWmtSoftControls() {
  const soft = $("wmt-soft").checked;
  const topk = $("wmt-topk");
  topk.disabled = soft;
  if (soft) topk.title = "Disabled while Soft decisions is checked (temperature controls soft_temperature)";
  else topk.title = "Hard top-k sampling (top_p=1.0)";
}

async function init() {
  setupTabs();
  const [xsumMeta, demoMeta, tslMeta, wmtMeta] = await Promise.all([
    fetch("/api/xsum/meta").then((r) => r.json()),
    fetch("/api/meta").then((r) => r.json()),
    fetch("/api/ts_large/meta").then((r) => r.json()),
    fetch("/api/wmt14/meta").then((r) => r.json()),
  ]);
  appState.xsumMeta = xsumMeta;
  appState.demoMeta = demoMeta;
  appState.tslMeta = tslMeta;
  appState.wmtMeta = wmtMeta;

  initXSumTab(xsumMeta);
  initParetoTab(xsumMeta);
  initFlipTab(demoMeta);
  initRegimeTab(wmtMeta, tslMeta);
}

/* ==================== TAB 1: BBC NEWS (XSUM) ==================== */
function initXSumTab(meta) {
  const sel = $("xsum-preset");
  sel.innerHTML = "";
  (meta.presets || []).forEach((p, idx) => {
    const opt = document.createElement("option");
    opt.value = String(idx);
    opt.textContent = p.title;
    sel.appendChild(opt);
  });

  const syncPreset = () => {
    const idx = Number(sel.value) || 0;
    const p = (meta.presets || [])[idx];
    if (p) {
      $("xsum-article").value = p.document;
      $("xsum-ref").value = p.summary;
    }
    const liveHref = `/live?preset=${idx}`;
    $("open-live-article").href = liveHref;
    $("open-live-top").href = liveHref;
  };
  sel.addEventListener("change", () => {
    syncPreset();
    if (meta.available) runXSum();
  });
  syncPreset();

  $("xsum-decode-seg").querySelectorAll("button").forEach((btn) => {
    btn.addEventListener("click", () => {
      $("xsum-decode-seg").querySelectorAll("button").forEach((b) => b.classList.remove("active"));
      btn.classList.add("active");
      appState.xsumDecodeMode = btn.dataset.mode;
      if (meta.available) runXSum();
    });
  });

  $("xsum-run-btn").addEventListener("click", () => runXSum());
  if (meta.available) {
    runXSum();
  } else {
    $("xsum-status").textContent = "XSum checkpoints not loaded on this server.";
  }
}

async function runXSum() {
  const btn = $("xsum-run-btn");
  btn.disabled = true;
  $("xsum-status").textContent = "Running 5 live XSum models on MPS...";
  try {
    let temperature = 0.7;
    let tail_temperature = 0.0;
    if (appState.xsumDecodeMode === "greedy") {
      temperature = 0.0;
      tail_temperature = null;
    } else if (appState.xsumDecodeMode === "sampled") {
      temperature = 0.7;
      tail_temperature = null;
    }
    const res = await fetch("/api/xsum/summarize", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        article: $("xsum-article").value,
        reference: $("xsum-ref").value,
        temperature,
        tail_temperature,
        top_p: 0.9,
        seed: Number($("xsum-seed").value) || 42,
      }),
    });
    const data = await res.json();
    if (!res.ok) throw new Error(data.error || "XSum request failed");

    const modeTag =
      appState.xsumDecodeMode === "tail_greedy"
        ? "Tail-Greedy (T=0.7 / tail=0.0)"
        : appState.xsumDecodeMode === "greedy"
        ? "Greedy (T=0.0)"
        : "Uniform Sampled (T=0.7)";
    $("xsum-status").textContent = `${data.n_doc_tokens} BBC tokens • ${modeTag} • ${data.elapsed_ms} ms total on ${data.device.toUpperCase()}`;

    const grid = $("xsum-results");
    grid.innerHTML = "";
    data.variants.forEach((v) => {
      const card = document.createElement("div");
      const isStar = v.id === "s4_k5_coupled_s0";
      card.className = `model-card${isStar ? " star" : ""}`;
      const repPct = (v.health.word_repeat_rate * 100).toFixed(1);
      const repCls = Number(repPct) <= 10 ? "good" : Number(repPct) <= 22 ? "warn" : "bad";
      const rougeHtml = v.rouge
        ? `<span class="badge good">R1 ${v.rouge.rouge1}</span><span class="badge">R2 ${v.rouge.rouge2}</span><span class="badge">RL ${v.rouge.rougeL}</span>`
        : "";
      const stagesHtml = (v.stage_texts || [])
        .map(
          (st, i) =>
            `<div class="stage-row"><code>L${i} (${v.levels[i]} ${v.level_kinds[i]})</code><span>${esc(st || "—")}</span></div>`
        )
        .join("");

      card.innerHTML = `
        <div class="mc-head">
          <span class="mc-title"><i class="dot" style="background:${esc(v.color)}"></i>${esc(v.short)}</span>
          <span class="badge">${v.levels.length} passes • ${v.elapsed_ms} ms</span>
        </div>
        <p class="mc-summary">${esc(v.summary)}</p>
        <div class="mc-badges">
          ${rougeHtml}
          <span class="badge ${repCls}">Rep ${repPct}%</span>
          <span class="badge">H ${v.health.word_entropy_H.toFixed(2)}</span>
        </div>
        <details class="stages-details">
          <summary>Show coarse-to-fine progression (L0 → L${v.levels.length - 1})</summary>
          <div class="stage-list">${stagesHtml}</div>
        </details>
      `;
      grid.appendChild(card);
    });
  } catch (err) {
    $("xsum-status").textContent = `Error: ${err.message}`;
  } finally {
    btn.disabled = false;
  }
}

/* ==================== TAB 2: PARETO & HEADROOM LAW ==================== */
function initParetoTab(meta) {
  renderParetoChart(meta.pareto_points || []);
  renderSummaryTable(meta.phase3_table || [], "ALL");
  $("table-filter-seg").querySelectorAll("button").forEach((btn) => {
    btn.addEventListener("click", () => {
      $("table-filter-seg").querySelectorAll("button").forEach((b) => b.classList.remove("active"));
      btn.classList.add("active");
      appState.tableFilter = btn.dataset.group;
      renderSummaryTable(meta.phase3_table || [], appState.tableFilter);
    });
  });
}

function renderParetoChart(points) {
  const svg = $("pareto-svg");
  const W = 560, H = 310, pl = 48, pr = 22, pt = 22, pb = 42;
  const pw = W - pl - pr, ph = H - pt - pb;
  const xmin = 5.0, xmax = 13.4, ymin = 10.0, ymax = 18.2;
  const mx = (x) => pl + ((x - xmin) / (xmax - xmin)) * pw;
  const my = (y) => pt + ph - ((y - ymin) / (ymax - ymin)) * ph;

  let out = "";
  for (let x = 6; x <= 13; x++) {
    out += `<line x1="${mx(x)}" y1="${pt}" x2="${mx(x)}" y2="${pt + ph}" stroke="#1e293b" stroke-width="1"/>`;
    out += `<text x="${mx(x)}" y="${pt + ph + 16}" fill="#94a3b8" font-size="10.5" text-anchor="middle">${x} ms</text>`;
  }
  for (let y = 11; y <= 18; y++) {
    out += `<line x1="${pl}" y1="${my(y)}" x2="${pl + pw}" y2="${my(y)}" stroke="#1e293b" stroke-width="1"/>`;
    out += `<text x="${pl - 7}" y="${my(y) + 3.5}" fill="#94a3b8" font-size="10.5" text-anchor="end">${y}</text>`;
  }
  out += `<rect x="${pl}" y="${pt}" width="${pw}" height="${ph}" fill="none" stroke="#334155" stroke-width="1"/>`;
  out += `<text x="${pl + pw / 2}" y="${H - 8}" fill="#cbd5e1" font-size="11" text-anchor="middle">NCM Rollout Latency (ms/summary, awake MPS — lower is faster)</text>`;
  out += `<text x="15" y="${pt + ph / 2}" fill="#cbd5e1" font-size="11" text-anchor="middle" transform="rotate(-90 15 ${pt + ph / 2})">Greedy ROUGE-1</text>`;
  out += `<rect x="${pl + pw - 134}" y="${pt + 8}" width="126" height="20" rx="4" fill="rgba(16,185,129,0.14)" stroke="rgba(16,185,129,0.45)"/>`;
  out += `<text x="${pl + pw - 71}" y="${pt + 21.5}" fill="#10b981" font-size="10" font-weight="700" text-anchor="middle">← Faster &amp; Better</text>`;

  // EMA degradation guide
  const e9 = points.find((p) => p.id === "ema_k9");
  const e6 = points.find((p) => p.id === "ema_k6");
  if (e9 && e6) {
    out += `<line x1="${mx(e9.ms)}" y1="${my(e9.r1)}" x2="${mx(e6.ms)}" y2="${my(e6.r1)}" stroke="#64748b" stroke-dasharray="4,3" stroke-width="1.4"/>`;
  }

  points.forEach((p, idx) => {
    const cx = mx(p.ms), cy = my(p.r1);
    const r = p.group === "star" ? 7.5 : 5.6;
    out += `<circle class="pt-dot" data-idx="${idx}" cx="${cx.toFixed(1)}" cy="${cy.toFixed(1)}" r="${r}" fill="${p.color}" stroke="#080d17" stroke-width="1.5" style="cursor:pointer"/>`;
    if (["ema_k9", "ema_k6", "s2_k6", "s4_k5", "s4_k4"].includes(p.id)) {
      const dy = p.id === "ema_k6" ? 15 : -10;
      const dx = p.id === "s4_k4" ? 10 : 0;
      const anc = p.id === "s4_k4" ? "start" : "middle";
      out += `<text x="${(cx + dx).toFixed(1)}" y="${(cy + dy).toFixed(1)}" fill="#e2e8f0" font-size="10" font-weight="${p.id === "s4_k5" ? "700" : "500"}" text-anchor="${anc}">${esc(p.label.split(" (")[0])}</text>`;
    }
  });
  svg.innerHTML = out;

  svg.querySelectorAll(".pt-dot").forEach((c) => {
    c.addEventListener("mouseenter", () => {
      const p = points[Number(c.dataset.idx)];
      $("pareto-hover-readout").textContent = `${p.label}: R1=${p.r1}, R2=${p.r2}, Rep=${p.rep}%, ${p.ms} ms`;
    });
  });
}

function renderSummaryTable(rows, group) {
  const tbody = $("summary-table-body");
  tbody.innerHTML = "";
  rows
    .filter((r) => group === "ALL" || r.group === group)
    .forEach((r) => {
      const tr = document.createElement("tr");
      if (r.highlight) tr.className = "hl";
      const sampCol = r.tail_rouge && r.tail_rouge !== "—" ? `${r.s_rouge} → ${r.tail_rouge}` : r.s_rouge;
      tr.innerHTML = `
        <td><code>${esc(r.group)}</code></td>
        <td>${esc(r.label)}</td>
        <td>${esc(r.k)}</td>
        <td>${esc(r.params)}</td>
        <td>${esc(r.s1_acc)}</td>
        <td>${esc(r.g_rouge)}</td>
        <td>${esc(r.g_rep)}</td>
        <td>${esc(sampCol)}</td>
        <td>${esc(r.ppl)}</td>
        <td>${esc(r.ncm_ms)}</td>
      `;
      tbody.appendChild(tr);
    });
}

/* ==================== TAB 3: FLIP-RATE LAB ==================== */
function initFlipTab(meta) {
  const sel = $("flip-preset");
  sel.innerHTML = "";
  (meta.presets || []).forEach((p, idx) => {
    const opt = document.createElement("option");
    opt.value = String(idx);
    opt.textContent = p.title;
    sel.appendChild(opt);
  });
  const syncText = () => {
    const p = (meta.presets || [])[Number(sel.value) || 0];
    if (p) $("flip-text").value = p.text;
  };
  sel.addEventListener("change", () => {
    syncText();
    if (meta.available) runFlip();
  });
  syncText();

  $("flip-eps").addEventListener("input", () => {
    $("flip-eps-val").textContent = Number($("flip-eps").value).toFixed(2);
  });
  $("flip-run-btn").addEventListener("click", () => runFlip());
  if (meta.available) runFlip();
  else $("flip-status").textContent = "Compact TinyStories checkpoints not loaded.";
}

async function runFlip() {
  const btn = $("flip-run-btn");
  btn.disabled = true;
  $("flip-status").textContent = "Injecting latent noise across 12 levels...";
  try {
    const eps = Number($("flip-eps").value) || 0.05;
    const mode = $("flip-mode").value;
    const res = await fetch("/api/perturb", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ text: $("flip-text").value, eps, seed: 0, mode }),
    });
    const data = await res.json();
    if (!res.ok) throw new Error(data.error || "Perturbation failed");
    $("flip-status").textContent = `ε=${eps.toFixed(2)} (${mode}) • ${data.elapsed_ms} ms`;

    const grid = $("flip-results");
    grid.innerHTML = "";
    data.variants.forEach((v) => {
      const card = document.createElement("div");
      card.className = `model-card${v.id === "track_hybrid_signed" ? " star" : ""}`;
      const meanFlip = (v.mean_flip_rate * 100).toFixed(1);
      const cls = v.mean_flip_rate < 0.06 ? "good" : v.mean_flip_rate < 0.14 ? "warn" : "bad";
      const maxF = Math.max(...v.per_level_flip_rate, 0.25);
      const barsHtml = v.per_level_flip_rate
        .map((f, i) => {
          const h = Math.max(4, Math.round((f / maxF) * 100));
          return `<div class="flip-bar-col" title="L${i}: ${(f * 100).toFixed(1)}% flip"><div class="flip-bar" style="height:${h}%;background:${esc(v.color)}"></div><span class="flip-bar-lbl">${i}</span></div>`;
        })
        .join("");

      card.innerHTML = `
        <div class="mc-head">
          <span class="mc-title"><i class="dot" style="background:${esc(v.color)}"></i>${esc(v.short)}</span>
          <span class="badge ${cls}">Mean Flip ${meanFlip}%</span>
        </div>
        <div class="flip-bars">${barsHtml}</div>
        <div class="mc-badges">
          <span class="badge">Token Match ${(v.perturbed_token_match * 100).toFixed(1)}%</span>
          <span class="badge">Clean Acc ${(v.clean_token_acc * 100).toFixed(1)}%</span>
        </div>
        <p class="mc-summary">${esc(v.perturbed_text)}</p>
      `;
      grid.appendChild(card);
    });
  } catch (err) {
    $("flip-status").textContent = `Error: ${err.message}`;
  } finally {
    btn.disabled = false;
  }
}

/* ==================== TAB 4: REGIME FLIP (WMT14 & LARGE TS) ==================== */
function initRegimeTab(wmtMeta, tslMeta) {
  const wSel = $("wmt-preset");
  wSel.innerHTML = "";
  (wmtMeta.official_presets || []).forEach((p, idx) => {
    const opt = document.createElement("option");
    opt.value = String(idx);
    opt.textContent = p.title;
    wSel.appendChild(opt);
  });
  const syncWmt = () => {
    const p = (wmtMeta.official_presets || [])[Number(wSel.value) || 0];
    if (p) {
      $("wmt-german").value = p.de;
      $("wmt-ref").value = p.en;
    }
  };
  wSel.addEventListener("change", syncWmt);
  syncWmt();

  $("wmt-soft").addEventListener("change", syncWmtSoftControls);
  syncWmtSoftControls();
  $("wmt-run-btn").addEventListener("click", () => runWmtTranslate());

  $("tsl-run-btn").addEventListener("click", () => runTsLarge());
  if (!tslMeta.available) {
    $("tsl-status").textContent = "Large TinyStories checkpoints not loaded.";
  } else {
    $("tsl-status").textContent = `${tslMeta.variants.length} Large TinyStories models ready on ${tslMeta.device.toUpperCase()}.`;
  }
}

async function runWmtTranslate() {
  const btn = $("wmt-run-btn");
  btn.disabled = true;
  $("wmt-status").textContent = "Translating with 264M official NCM...";
  try {
    const res = await fetch("/api/wmt14/translate", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        german: $("wmt-german").value,
        reference: $("wmt-ref").value,
        temperature: Number($("wmt-temp").value) || 0.7,
        top_k: Number($("wmt-topk").value) || 1,
        soft_decisions: $("wmt-soft").checked,
        run_omp_probe: $("wmt-probe").checked,
        seed: 42,
      }),
    });
    const data = await res.json();
    if (!res.ok) throw new Error(data.error || "Translation failed");
    $("wmt-status").textContent = `Done in ${data.elapsed_ms} ms on ${data.device.toUpperCase()}`;

    const probeHtml = data.omp_probe
      ? `<div class="mc-badges">
           <span class="badge">Frozen 1-NN MSE ${data.omp_probe.overall_nn_mse.toFixed(3)}</span>
           <span class="badge good">OMP s=4 MSE ${data.omp_probe.overall_omp_mse.toFixed(3)} (${data.omp_probe.mse_reduction_pct.toFixed(1)}% ↓)</span>
         </div>`
      : "";
    $("wmt-output").innerHTML = `
      <div class="wmt-out-box">
        <p class="wmt-en">${esc(data.translation)}</p>
        <div class="mc-badges">
          ${data.bleu !== null ? `<span class="badge good">Sentence BLEU ${data.bleu.toFixed(1)}</span>` : ""}
          <span class="badge">${data.levels.length} NCM levels</span>
        </div>
        ${probeHtml}
      </div>
    `;
  } catch (err) {
    $("wmt-status").textContent = `Error: ${err.message}`;
  } finally {
    btn.disabled = false;
  }
}

async function runTsLarge() {
  const btn = $("tsl-run-btn");
  btn.disabled = true;
  $("tsl-status").textContent = "Generating Large TinyStories samples...";
  try {
    const res = await fetch("/api/ts_large/generate", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        temperature: Number($("tsl-temp").value),
        top_p: 0.9,
        seed: Number($("tsl-seed").value) || 42,
      }),
    });
    const data = await res.json();
    if (!res.ok) throw new Error(data.error || "Generation failed");
    $("tsl-status").textContent = `${data.variants.length} models • T=${data.temperature} • ${data.elapsed_ms} ms`;

    const wrap = $("tsl-results");
    wrap.innerHTML = "";
    data.variants.forEach((v) => {
      const card = document.createElement("div");
      card.className = "model-card";
      const rep = (v.health.word_repeat_rate * 100).toFixed(1);
      card.innerHTML = `
        <div class="mc-head">
          <span class="mc-title"><i class="dot" style="background:${esc(v.color)}"></i>${esc(v.short)}</span>
          <span class="badge">Rep ${rep}% • H ${v.health.word_entropy_H.toFixed(2)}</span>
        </div>
        <p class="mc-summary">${esc(v.text)}</p>
      `;
      wrap.appendChild(card);
    });
  } catch (err) {
    $("tsl-status").textContent = `Error: ${err.message}`;
  } finally {
    btn.disabled = false;
  }
}

window.addEventListener("DOMContentLoaded", init);
