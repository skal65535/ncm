"use strict";

const state = {
  meta: null,
  xray: null,
  decodeMode: "tail_greedy",
  stepIdx: 0,
  raceTick: 0,
  selectedPos: 0,
  hoverPos: null,
  playing: false,
  timer: null,
  customMode: false,
  controller: null,
  reqSeq: 0,
};

const $ = (id) => document.getElementById(id);

function setBusy(busy) {
  $("status-dot").classList.toggle("busy", busy);
  $("run-btn").textContent = busy ? "Tracing..." : "Run X-Ray";
}

function getDecodeParams() {
  if (state.decodeMode === "greedy") return { temperature: 0.0, tail_temperature: null };
  if (state.decodeMode === "sampled") return { temperature: 0.7, tail_temperature: null };
  return { temperature: 0.7, tail_temperature: 0.0 };
}

function valueToRgb(v) {
  // Diverging dark-mode colormap: -1 (cobalt) -> 0 (midnight) -> +0.5 (emerald) -> +1 (gold)
  const c = Math.max(-1, Math.min(1, v));
  if (c < 0) {
    const t = -c;
    const r = Math.round(14 + t * 44);
    const g = Math.round(22 + t * 108);
    const b = Math.round(42 + t * 204);
    return `rgb(${r},${g},${b})`;
  }
  if (c < 0.55) {
    const t = c / 0.55;
    const r = Math.round(14 + t * 2);
    const g = Math.round(22 + t * 163);
    const b = Math.round(42 + t * 87);
    return `rgb(${r},${g},${b})`;
  }
  const t = (c - 0.55) / 0.45;
  const r = Math.round(16 + t * 234);
  const g = Math.round(185 + t * 18);
  const b = Math.round(129 - t * 105);
  return `rgb(${r},${g},${b})`;
}

async function init() {
  const res = await fetch("/api/xsum/meta");
  const meta = await res.json();
  state.meta = meta;

  $("device-pill").textContent = meta.available ? `LIVE • ${meta.device.toUpperCase()}` : "CHECKPOINTS MISSING";
  if (!meta.available) {
    $("article-tokens").textContent = "XSum checkpoints are not loaded on this server.";
    return;
  }

  // Populate BBC presets
  const pSel = $("preset-select");
  pSel.innerHTML = "";
  (meta.presets || []).forEach((p, idx) => {
    const opt = document.createElement("option");
    opt.value = String(idx);
    opt.textContent = p.title;
    pSel.appendChild(opt);
  });

  // Check URL query param ?preset=N from main playground
  const params = new URLSearchParams(window.location.search);
  const qPreset = params.get("preset");
  if (qPreset !== null && Number(qPreset) >= 0 && Number(qPreset) < (meta.presets || []).length) {
    pSel.value = String(Number(qPreset));
  }

  // Populate Track A OMP models (prioritizing K=5 s=4 coupled)
  const vSel = $("variant-select");
  vSel.innerHTML = "";
  const ompSpecs = (meta.variants || []).filter((v) => v.id !== "baseline");
  ompSpecs.forEach((v) => {
    const opt = document.createElement("option");
    opt.value = v.id;
    opt.textContent = v.label;
    vSel.appendChild(opt);
  });
  const preferred = ompSpecs.find((v) => v.id === "s4_k5_coupled_s0");
  if (preferred) vSel.value = preferred.id;

  bindEvents();
  await runXray();
}

function bindEvents() {
  $("preset-select").addEventListener("change", () => {
    state.customMode = false;
    $("custom-editor").classList.add("hidden");
    runXray();
  });
  $("variant-select").addEventListener("change", () => runXray());
  $("seed-input").addEventListener("change", () => runXray());
  $("run-btn").addEventListener("click", () => runXray());

  $("decode-seg").querySelectorAll("button").forEach((btn) => {
    btn.addEventListener("click", () => {
      $("decode-seg").querySelectorAll("button").forEach((b) => b.classList.remove("active"));
      btn.classList.add("active");
      state.decodeMode = btn.dataset.mode;
      runXray();
    });
  });

  $("toggle-edit-btn").addEventListener("click", () => {
    const ed = $("custom-editor");
    ed.classList.toggle("hidden");
    if (!ed.classList.contains("hidden")) {
      const p = state.meta.presets[Number($("preset-select").value) || 0];
      if (p && !$("custom-article").value.trim()) {
        $("custom-article").value = p.document;
        $("custom-ref").value = p.summary;
      }
      state.customMode = true;
    }
  });
  $("apply-custom-btn").addEventListener("click", () => {
    state.customMode = true;
    runXray();
  });

  $("play-btn").addEventListener("click", () => {
    if (state.playing) stopPlayback();
    else startPlayback(true);
  });
  $("step-prev-btn").addEventListener("click", () => {
    stopPlayback();
    if (!state.xray) return;
    setStep(Math.max(0, state.stepIdx - 1));
  });
  $("step-next-btn").addEventListener("click", () => {
    stopPlayback();
    if (!state.xray) return;
    const maxS = state.xray.hero.steps.length - 1;
    setStep(Math.min(maxS, state.stepIdx + 1));
  });
  $("speed-select").addEventListener("change", () => {
    if (state.playing) {
      stopPlayback();
      startPlayback(false);
    }
  });
}

async function runXray() {
  if (!state.meta || !state.meta.available) return;
  stopPlayback();
  if (state.controller) {
    state.controller.abort();
  }
  const controller = new AbortController();
  state.controller = controller;
  state.reqSeq += 1;
  const seq = state.reqSeq;
  setBusy(true);
  try {
    let article = "";
    let reference = "";
    if (state.customMode && $("custom-article").value.trim()) {
      article = $("custom-article").value.trim();
      reference = $("custom-ref").value.trim();
    } else {
      const p = state.meta.presets[Number($("preset-select").value) || 0];
      article = p ? p.document : "";
      reference = p ? p.summary : "";
    }
    $("ref-text").textContent = reference || "(custom article — no reference)";

    const { temperature, tail_temperature } = getDecodeParams();
    const rawSeed = $("seed-input").value;
    const parsedSeed = rawSeed !== "" && Number.isFinite(Number(rawSeed)) ? Math.trunc(Number(rawSeed)) : 42;
    const payload = {
      article,
      reference,
      variant: $("variant-select").value,
      temperature,
      tail_temperature,
      top_p: 0.9,
      seed: parsedSeed,
    };

    const res = await fetch("/api/xsum/xray", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      signal: controller.signal,
      body: JSON.stringify(payload),
    });
    const data = await res.json();
    if (state.reqSeq !== seq) return;
    if (!res.ok) throw new Error(data.error || "X-Ray request failed");

    state.xray = data;
    // Default selected token: first content token with strong final-level energy (skip punctuation)
    const contentPos = pickInterestingPos(data);
    state.selectedPos = contentPos;
    state.hoverPos = null;
    state.stepIdx = 0;
    state.raceTick = 0;

    buildArticleTokens(data);
    buildLevelPills(data);
    renderHeroMetrics(data);
    setStep(0);
    startPlayback(false);
  } catch (err) {
    if (err?.name === "AbortError" || state.reqSeq !== seq) return;
    $("token-ribbon").textContent = `Error: ${err.message}`;
  } finally {
    if (state.reqSeq === seq) {
      state.controller = null;
      setBusy(false);
    }
  }
}

function pickInterestingPos(data) {
  const last = data.hero.steps[data.hero.steps.length - 1];
  const toks = data.hero.final_tokens || [];
  let best = 0;
  let bestScore = -1;
  for (let i = 0; i < toks.length; i++) {
    if (toks[i].is_pad) break;
    const t = toks[i].text.trim();
    if (t.length < 3 || /^[^a-zA-Z0-9]+$/.test(t)) continue;
    const e = (last.z_delta_norms && last.z_delta_norms[i]) || 0;
    if (e > bestScore) {
      bestScore = e;
      best = i;
    }
  }
  return best;
}

function buildArticleTokens(data) {
  const el = $("article-tokens");
  el.innerHTML = "";
  $("doc-tok-count").textContent = `${data.n_doc_tokens} tok`;
  data.doc_tokens.forEach((dt) => {
    const sp = document.createElement("span");
    sp.className = "doc-tok";
    sp.dataset.idx = String(dt.i);
    sp.textContent = dt.text;
    el.appendChild(sp);
  });
}

function buildLevelPills(data) {
  const wrap = $("level-pills");
  wrap.innerHTML = "";
  data.hero.steps.forEach((st, idx) => {
    const btn = document.createElement("button");
    btn.className = `lvl-pill kind-${st.kind}`;
    const tag = st.kind === "omp" ? `OMP s=${data.hero.sparsity}` : "EMA";
    btn.textContent = `L${idx} (${st.L_k} ${tag})`;
    btn.addEventListener("click", () => {
      stopPlayback();
      setStep(idx);
    });
    wrap.appendChild(btn);
  });
}

function renderHeroMetrics(data) {
  const wrap = $("hero-metrics");
  wrap.innerHTML = "";
  const chips = [];
  if (data.hero.rouge) {
    chips.push({ text: `R1 ${data.hero.rouge.rouge1}`, cls: "good" });
    chips.push({ text: `R2 ${data.hero.rouge.rouge2}`, cls: data.hero.rouge.rouge2 > 0 ? "good" : "" });
    chips.push({ text: `RL ${data.hero.rouge.rougeL}`, cls: "good" });
  }
  const repPct = (data.hero.health.word_repeat_rate * 100).toFixed(1);
  chips.push({ text: `Rep ${repPct}%`, cls: Number(repPct) <= 10 ? "good" : "warn" });
  chips.push({ text: `NCM ${data.hero.total_ms.toFixed(1)} ms`, cls: "" });
  chips.forEach((c) => {
    const s = document.createElement("span");
    s.className = `mchip ${c.cls}`;
    s.textContent = c.text;
    wrap.appendChild(s);
  });
  $("race-hero-name").textContent = data.hero.short;
  $("lane-hero-label").textContent = data.hero.short;
}

function startPlayback(restartIfEnd) {
  if (!state.xray) return;
  const maxRace = Math.max(
    state.xray.hero.steps.length - 1,
    state.xray.baseline ? state.xray.baseline.steps.length - 1 : 0
  );
  if (restartIfEnd && state.raceTick >= maxRace) {
    state.stepIdx = 0;
    state.raceTick = 0;
    setStep(0, 0);
  }
  state.playing = true;
  $("play-btn").textContent = "❚❚ Pause";
  const delay = Number($("speed-select").value) || 1050;
  state.timer = window.setInterval(() => {
    if (!state.xray) return;
    if (state.raceTick >= maxRace) {
      stopPlayback();
      return;
    }
    state.raceTick += 1;
    const nextHeroStep = Math.min(state.raceTick, state.xray.hero.steps.length - 1);
    setStep(nextHeroStep, state.raceTick);
  }, delay);
}

function stopPlayback() {
  state.playing = false;
  if (state.timer !== null) {
    window.clearInterval(state.timer);
    state.timer = null;
  }
  $("play-btn").textContent = "▶ Play";
}

function setStep(heroIdx, explicitRaceTick = null) {
  if (!state.xray) return;
  state.stepIdx = heroIdx;
  if (explicitRaceTick !== null) state.raceTick = explicitRaceTick;
  else state.raceTick = heroIdx;

  const data = state.xray;
  const step = data.hero.steps[heroIdx];

  // Update active pill
  $("level-pills").querySelectorAll(".lvl-pill").forEach((el, i) => {
    el.classList.toggle("active", i === heroIdx);
  });

  // Update architecture node strip
  $("node-gpt2-ms").textContent = `${data.gpt2_ms.toFixed(1)} ms`;
  $("node-step-ms").textContent = `${step.elapsed_ms.toFixed(1)} ms (Σ ${step.cum_ms.toFixed(1)})`;
  const qNode = $("node-quant");
  qNode.classList.remove("lit-ema", "lit-omp");
  if (step.kind === "omp") {
    qNode.classList.add("lit-omp");
    $("node-quant-label").textContent = `Cholesky-OMP (s=${data.hero.sparsity})`;
    $("node-quant-detail").textContent = `τ≤0.60 • ${step.omp ? step.omp.neg_alpha_count : 0} neg-α`;
  } else {
    qNode.classList.add("lit-ema");
    $("node-quant-label").textContent = "EMA 1-NN Anchor";
    $("node-quant-detail").textContent = `${step.L_k} coarse codes`;
  }

  // Layer energy bars (6 layers)
  const lb = $("layer-bars");
  lb.innerHTML = "";
  const maxE = Math.max(...step.layer_energies, 1e-4);
  step.layer_energies.forEach((e, i) => {
    const bar = document.createElement("div");
    bar.className = "layer-bar";
    bar.style.height = `${Math.max(18, Math.round((e / maxE) * 100))}%`;
    bar.title = `Block ${i + 1} mean hidden norm: ${e.toFixed(2)}`;
    lb.appendChild(bar);
  });

  // Update canvases
  $("h-shape").textContent = `h_out (${step.L_k} × 384 → 24 bands)`;
  const meanDelta = step.z_delta_norms.reduce((a, b) => a + b, 0) / Math.max(step.z_delta_norms.length, 1);
  $("delta-summary").textContent = `mean ‖Δz‖ = ${meanDelta.toFixed(2)}`;
  drawHeatmap($("h-canvas"), step.h_grid, null, null);
  drawLatentCanvas($("z-canvas"), step.z_grid, step.z_delta_norms, state.hoverPos ?? state.selectedPos);

  // Render summary token ribbon
  renderTokenRibbon(step, data);
  // Render cross-attention on BBC article
  renderArticleAttention();
  // Render OMP / EMA microscope
  renderMicroscope(step, data);
  // Render synchronized speed race
  renderRace(data, state.raceTick);
}

function drawHeatmap(canvas, grid, highlightCol) {
  const ctx = canvas.getContext("2d");
  const W = canvas.width;
  const H = canvas.height;
  ctx.clearRect(0, 0, W, H);
  if (!grid || !grid.length) return;
  const cols = grid.length;
  const rows = grid[0].length;
  const cw = W / cols;
  const rh = H / rows;
  for (let c = 0; c < cols; c++) {
    for (let r = 0; r < rows; r++) {
      ctx.fillStyle = valueToRgb(grid[c][r]);
      ctx.fillRect(c * cw, r * rh, Math.ceil(cw), Math.ceil(rh));
    }
  }
  if (highlightCol !== null && highlightCol >= 0 && highlightCol < cols) {
    ctx.strokeStyle = "#fbbf24";
    ctx.lineWidth = 2;
    ctx.strokeRect(highlightCol * cw + 0.5, 0.5, Math.max(2, cw - 1), H - 1);
  }
}

function drawLatentCanvas(canvas, zGrid, deltaNorms, highlightPos) {
  const ctx = canvas.getContext("2d");
  const W = canvas.width;
  const H = canvas.height;
  ctx.clearRect(0, 0, W, H);
  if (!zGrid || !zGrid.length) return;
  const heatH = Math.round(H * 0.72);
  const sparkH = H - heatH - 4;
  const cols = zGrid.length;
  const rows = zGrid[0].length;
  const cw = W / cols;
  const rh = heatH / rows;

  for (let c = 0; c < cols; c++) {
    for (let r = 0; r < rows; r++) {
      ctx.fillStyle = valueToRgb(zGrid[c][r]);
      ctx.fillRect(c * cw, r * rh, Math.ceil(cw), Math.ceil(rh));
    }
  }

  // Delta-norm pulse strip at bottom
  const maxD = Math.max(...deltaNorms, 1e-4);
  for (let c = 0; c < cols; c++) {
    const frac = deltaNorms[c] / maxD;
    const bh = Math.max(2, frac * sparkH);
    ctx.fillStyle = c === highlightPos ? "#fbbf24" : "rgba(34, 211, 238, 0.78)";
    ctx.fillRect(c * cw + 1, H - bh, Math.max(2, cw - 2), bh);
  }

  if (highlightPos !== null && highlightPos >= 0 && highlightPos < cols) {
    ctx.strokeStyle = "#fbbf24";
    ctx.lineWidth = 2;
    ctx.strokeRect(highlightPos * cw + 0.5, 0.5, Math.max(2, cw - 1), heatH - 1);
  }
}

function renderTokenRibbon(step, data) {
  const ribbon = $("token-ribbon");
  ribbon.innerHTML = "";
  const tag = step.kind === "omp" ? `L${step.level_idx} • ${step.L_k} OMP s=${data.hero.sparsity}` : `L${step.level_idx} • ${step.L_k} EMA`;
  $("crys-level-tag").textContent = tag;

  const activePos = state.hoverPos ?? state.selectedPos;
  let shown = 0;
  step.token_texts.forEach((txt, pos) => {
    if (!txt) return;
    shown += 1;
    const btn = document.createElement("button");
    btn.className = "tok-pill";
    if (step.changed_positions[pos]) btn.classList.add("changed");
    if (pos === activePos) btn.classList.add("selected");
    btn.textContent = txt.replace(/^\s+/, "");
    btn.title = `Position #${pos} • ‖Δz‖ = ${(step.z_delta_norms[pos] || 0).toFixed(2)}`;

    btn.addEventListener("mouseenter", () => {
      state.hoverPos = pos;
      updateTokenFocus();
    });
    btn.addEventListener("mouseleave", () => {
      state.hoverPos = null;
      updateTokenFocus();
    });
    btn.addEventListener("click", () => {
      state.selectedPos = pos;
      state.hoverPos = null;
      updateTokenFocus();
    });
    ribbon.appendChild(btn);
  });
  if (shown === 0) {
    ribbon.textContent = step.text || "(forming coarse concept...)";
  }
}

function updateTokenFocus() {
  if (!state.xray) return;
  const data = state.xray;
  const step = data.hero.steps[state.stepIdx];
  const pos = state.hoverPos ?? state.selectedPos;

  // Highlight selected pill without rebuilding DOM
  const pills = $("token-ribbon").querySelectorAll(".tok-pill");
  let idx = 0;
  step.token_texts.forEach((txt, p) => {
    if (!txt) return;
    if (pills[idx]) pills[idx].classList.toggle("selected", p === pos);
    idx += 1;
  });

  drawLatentCanvas($("z-canvas"), step.z_grid, step.z_delta_norms, pos);
  renderArticleAttention();
  renderMicroscope(step, data);
}

function renderArticleAttention() {
  if (!state.xray) return;
  const data = state.xray;
  const step = data.hero.steps[state.stepIdx];
  const lastStep = data.hero.steps[data.hero.steps.length - 1];
  const spans = $("article-tokens").querySelectorAll(".doc-tok");

  // If hovering a summary word (or at final level with a selected word), show per-token attention
  const focusPos = state.hoverPos;
  const weights = new Float32Array(data.n_doc_tokens);

  if (focusPos !== null && lastStep.token_doc_attn && lastStep.token_doc_attn[focusPos]) {
    lastStep.token_doc_attn[focusPos].forEach(([docIdx, w]) => {
      if (docIdx < weights.length) weights[docIdx] = w;
    });
    const tokLabel = (data.hero.final_tokens[focusPos]?.text || "").trim() || `#${focusPos}`;
    $("attn-badge").textContent = `Word "${tokLabel}" Attention`;
  } else {
    step.doc_attn.forEach((w, i) => {
      if (i < weights.length) weights[i] = w;
    });
    $("attn-badge").textContent = `Level L${step.level_idx} (${step.L_k} queries)`;
  }

  spans.forEach((sp, i) => {
    const w = weights[i] || 0;
    if (w < 0.14) {
      sp.style.backgroundColor = "transparent";
      sp.style.color = "#cbd5e1";
    } else {
      const alpha = Math.min(0.88, (w - 0.1) * 0.95);
      if (focusPos !== null) {
        sp.style.backgroundColor = `rgba(245, 158, 11, ${alpha.toFixed(2)})`;
        sp.style.color = alpha > 0.45 ? "#041019" : "#fef3c7";
      } else {
        sp.style.backgroundColor = `rgba(34, 211, 238, ${(alpha * 0.72).toFixed(2)})`;
        sp.style.color = alpha > 0.5 ? "#041019" : "#ecfeff";
      }
    }
  });
}

function renderMicroscope(step, data) {
  const pos48 = state.hoverPos ?? state.selectedPos;
  const tokStr = (step.token_texts[pos48] || data.hero.final_tokens[pos48]?.text || "").trim();
  $("selected-tok-chip").textContent = tokStr ? `"${tokStr}" (#${pos48})` : `pos #${pos48}`;

  if (step.kind !== "omp" || !step.omp) {
    $("micro-ema-view").classList.remove("hidden");
    $("micro-omp-view").classList.add("hidden");
    $("micro-subtitle").textContent = `Level L${step.level_idx} coarse EMA anchor (${step.L_k} concepts)`;
    const mapped = Math.min(step.L_k - 1, Math.floor((pos48 * step.L_k) / 48));
    const code = step.ema_codes ? step.ema_codes[mapped] : "—";
    $("ema-code-orb").textContent = `#${code}`;
    const strip = $("ema-codes-strip");
    strip.innerHTML = "";
    (step.ema_codes || []).forEach((c, i) => {
      const sp = document.createElement("span");
      sp.className = "ema-chip";
      if (i === mapped) sp.style.borderColor = "#fbbf24";
      sp.textContent = `${i}:#${c}`;
      strip.appendChild(sp);
    });
    return;
  }

  $("micro-ema-view").classList.add("hidden");
  $("micro-omp-view").classList.remove("hidden");
  const mappedPos = Math.min(step.omp.positions.length - 1, Math.floor((pos48 * step.omp.positions.length) / 48));
  const pInfo = step.omp.positions[mappedPos];
  $("micro-subtitle").textContent = `Level L${step.level_idx} (${step.L_k} pos) • slot #${mappedPos}`;

  $("kpi-cos").textContent = step.omp.max_gram_offdiag.toFixed(3);
  $("kpi-neg").textContent = `${step.omp.neg_alpha_count}`;
  $("kpi-s").textContent = `s=${step.omp.sparsity}`;

  // Atom amplitude bars
  const bars = $("atom-bars");
  bars.innerHTML = "";
  const maxA = Math.max(...pInfo.alphas.map((a) => Math.abs(a)), 0.1);
  const slotColors = ["#10b981", "#22d3ee", "#a855f7", "#f59e0b", "#ec4899", "#38bdf8", "#84cc16", "#f97316"];
  pInfo.atoms.forEach((aid, si) => {
    const a = pInfo.alphas[si];
    const row = document.createElement("div");
    row.className = "atom-row";
    const pct = Math.min(100, Math.round((Math.abs(a) / maxA) * 100));
    const col = slotColors[si % slotColors.length];
    row.innerHTML = `
      <span class="atom-id">s${si + 1} #${aid}</span>
      <div class="atom-track"><div class="atom-fill" style="width:${pct}%;background:${col}"></div></div>
      <span class="atom-alpha">${a >= 0 ? "+" : ""}${a.toFixed(2)}</span>
    `;
    bars.appendChild(row);
  });

  // Gram Matrix Canvas
  drawGramMatrix($("gram-canvas"), pInfo.gram);
  // Residual Fit Curve SVG
  drawFitCurve($("fit-svg"), pInfo.cum_fit);
}

function drawGramMatrix(canvas, gram) {
  const ctx = canvas.getContext("2d");
  const W = canvas.width;
  const H = canvas.height;
  ctx.clearRect(0, 0, W, H);
  const s = gram.length;
  const pad = 22;
  const cell = (W - pad - 6) / s;

  ctx.font = "10px ui-monospace, monospace";
  ctx.textAlign = "center";
  ctx.textBaseline = "middle";

  for (let r = 0; r < s; r++) {
    ctx.fillStyle = "#8b9bb4";
    ctx.fillText(`s${r + 1}`, 10, pad + r * cell + cell / 2);
    ctx.fillText(`s${r + 1}`, pad + r * cell + cell / 2, 11);
    for (let c = 0; c < s; c++) {
      const v = gram[r][c];
      const x = pad + c * cell;
      const y = pad + r * cell;
      if (r === c) {
        ctx.fillStyle = "rgba(34, 211, 238, 0.28)";
      } else {
        const intensity = Math.min(1, v / 0.6);
        const rr = Math.round(16 + intensity * 229);
        const gg = Math.round(185 - intensity * 40);
        const bb = Math.round(129 - intensity * 110);
        ctx.fillStyle = `rgba(${rr},${gg},${bb},${(0.18 + intensity * 0.62).toFixed(2)})`;
      }
      ctx.fillRect(x + 1, y + 1, cell - 2, cell - 2);
      if (s <= 6) {
        ctx.fillStyle = r === c ? "#22d3ee" : "#f8fafc";
        ctx.fillText(v.toFixed(2), x + cell / 2, y + cell / 2);
      }
    }
  }
}

function drawFitCurve(svg, cumFit) {
  const W = 260, H = 88, pl = 28, pr = 12, pt = 10, pb = 20;
  const pw = W - pl - pr;
  const ph = H - pt - pb;
  const pts = [[0, 0], ...cumFit.map((v, i) => [i + 1, v])];
  const s = cumFit.length;
  const mapX = (x) => pl + (x / Math.max(s, 1)) * pw;
  const mapY = (y) => pt + ph - y * ph;

  const poly = pts.map(([x, y]) => `${mapX(x).toFixed(1)},${mapY(y).toFixed(1)}`).join(" ");
  const area = `${mapX(0).toFixed(1)},${mapY(0).toFixed(1)} ${poly} ${mapX(s).toFixed(1)},${mapY(0).toFixed(1)}`;

  let out = `
    <line x1="${pl}" y1="${mapY(0)}" x2="${W - pr}" y2="${mapY(0)}" stroke="#1e2c48" stroke-width="1"/>
    <line x1="${pl}" y1="${mapY(0.5)}" x2="${W - pr}" y2="${mapY(0.5)}" stroke="#1e2c48" stroke-dasharray="3,3" stroke-width="1"/>
    <line x1="${pl}" y1="${mapY(1)}" x2="${W - pr}" y2="${mapY(1)}" stroke="#1e2c48" stroke-width="1"/>
    <text x="${pl - 4}" y="${mapY(1) + 3}" fill="#8b9bb4" font-size="9" text-anchor="end">100%</text>
    <text x="${pl - 4}" y="${mapY(0.5) + 3}" fill="#8b9bb4" font-size="9" text-anchor="end">50%</text>
    <polygon points="${area}" fill="rgba(16,185,129,0.16)"/>
    <polyline points="${poly}" fill="none" stroke="#10b981" stroke-width="2"/>
  `;
  pts.slice(1).forEach(([x, y]) => {
    out += `<circle cx="${mapX(x).toFixed(1)}" cy="${mapY(y).toFixed(1)}" r="3.2" fill="#22d3ee" stroke="#070b14" stroke-width="1"/>`;
    out += `<text x="${mapX(x).toFixed(1)}" y="${H - 5}" fill="#8b9bb4" font-size="9" text-anchor="middle">s${x}</text>`;
  });
  svg.innerHTML = out;
}

function renderRace(data, tick) {
  const hSteps = data.hero.steps;
  const hIdx = Math.min(tick, hSteps.length - 1);
  const hStep = hSteps[hIdx];
  const hDone = tick >= hSteps.length - 1;
  $("lane-hero-prog").textContent = hDone ? `${hSteps.length}/${hSteps.length} DONE ✓` : `Pass ${hIdx + 1}/${hSteps.length}`;
  $("lane-hero-ms").textContent = `${hStep.cum_ms.toFixed(1)} ms`;
  $("lane-hero-fill").style.width = `${Math.round(((hIdx + 1) / hSteps.length) * 100)}%`;
  $("lane-hero-text").textContent = hStep.text || "(drafting...)";

  if (!data.baseline) return;
  const bSteps = data.baseline.steps;
  const bIdx = Math.min(tick, bSteps.length - 1);
  const bStep = bSteps[bIdx];
  const bDone = tick >= bSteps.length - 1;
  $("lane-ema-prog").textContent = bDone
    ? `${bSteps.length}/${bSteps.length} (Rep ${(data.baseline.health.word_repeat_rate * 100).toFixed(0)}%)`
    : `Pass ${bIdx + 1}/${bSteps.length}...`;
  $("lane-ema-ms").textContent = `${bStep.cum_ms.toFixed(1)} ms`;
  $("lane-ema-fill").style.width = `${Math.round(((bIdx + 1) / bSteps.length) * 100)}%`;
  $("lane-ema-text").textContent = bStep.text || "(drafting...)";

  const speedup = data.baseline.total_ms / Math.max(data.hero.total_ms, 0.1);
  $("race-verdict").textContent = `${hSteps.length} vs ${bSteps.length} passes • ${speedup.toFixed(2)}× faster NCM rollout on this article`;
}

window.addEventListener("DOMContentLoaded", init);
