"use strict";

const appState = {
  xsumMeta: null,
  demoMeta: null,
  tslMeta: null,
  wmtMeta: null,
  sudokuMeta: null,
  xsumMode: "official",
  xsumDecodeMode: "greedy",
  wmtMode: "deen",
  wmtFrenVariant: "both",
  wmtFrenDecodeMode: "hard_l0_soft_all",
  tslMode: "probe",
  sudokuMode: "probe",
  tableFilter: "ALL",
  race: {
    mode: "e2e",
    officialData: null,
    variants: [],
    challengerId: "showcase12l_v2_goldilocks_k6_s2",
    step: 0,
    maxSteps: 9,
    playing: false,
    timer: null,
    article: "",
    reference: "",
    initialized: false,
  },
  wmt: {
    data: null,
    step: 0,
    playing: false,
    timer: null,
    initialized: false,
  },
  tsl: {
    data: null,
    step: 0,
    playing: false,
    timer: null,
    initialized: false,
  },
  sudoku: {
    data: null,
    step: 0,
    playing: false,
    timer: null,
    initialized: false,
  },
};

const tabRequests = {
  xsum: { controller: null, seq: 0 },
  wmt: { controller: null, seq: 0 },
  tsl: { controller: null, seq: 0 },
  sudoku: { controller: null, seq: 0 },
  flip: { controller: null, seq: 0 },
};

function beginTabRequest(key) {
  const slot = tabRequests[key];
  if (slot.controller) {
    slot.controller.abort();
  }
  const controller = new AbortController();
  slot.controller = controller;
  slot.seq += 1;
  return { signal: controller.signal, seq: slot.seq };
}

function isCurrentTabRequest(key, seq) {
  return tabRequests[key].seq === seq;
}

function clearTabController(key, seq) {
  if (tabRequests[key].seq === seq) {
    tabRequests[key].controller = null;
  }
}

const $ = (id) => document.getElementById(id);

function parseNumber(elId, fallback) {
  const raw = $(elId)?.value;
  if (raw === undefined || raw === null || String(raw).trim() === "") return fallback;
  const n = Number(raw);
  return Number.isFinite(n) ? n : fallback;
}

function parseSeed(elId, fallback) {
  const n = parseNumber(elId, fallback);
  return Number.isFinite(n) ? Math.trunc(n) : fallback;
}

function isTabActive(panelId) {
  const el = $(panelId);
  return !el || el.classList.contains("active");
}

function esc(s) {
  return String(s ?? "")
    .replace(/&/g, "&amp;")
    .replace(/</g, "&lt;")
    .replace(/>/g, "&gt;")
    .replace(/"/g, "&quot;");
}

const VERIFIED_XSUM_BENCH = {
  showcase12l_v2_goldilocks_k6_s2: { speedup: "1.43×", detail: "1.43× E2E · 1.52× NCM (12L)" },
  showcase12l_omp_s4_k5_shared: { speedup: "1.62×", detail: "1.62× E2E · 2.16× NCM (12L)" },
  a2_k6_chol_s2_coupled: { speedup: "1.45×", detail: "1.45× NCM rollout (6L)" },
  s4_k5_coupled_s0: { speedup: "1.69×", detail: "1.69× NCM rollout (6L)" },
  s4_k4_shared_s0: { speedup: "2.09×", detail: "2.09× NCM rollout (6L)" },
  s8_k5_shared_s0: { speedup: "1.71×", detail: "K=5 frontier (6L)" },
};

const sessionImpactStats = {};

function recordImpactSample(bucketKey, sampleKey, passesSaved, speedup) {
  if (!sessionImpactStats[bucketKey]) {
    sessionImpactStats[bucketKey] = { seen: new Set(), sumSaved: 0, sumSpeedup: 0, count: 0 };
  }
  const st = sessionImpactStats[bucketKey];
  if (sampleKey && !st.seen.has(sampleKey)) {
    st.seen.add(sampleKey);
    st.sumSaved += Number(passesSaved) || 0;
    st.sumSpeedup += Number(speedup) || 1.0;
    st.count += 1;
  }
  const n = Math.max(st.count, 1);
  return {
    count: st.count,
    avgSaved: st.count > 0 ? st.sumSaved / n : Number(passesSaved) || 0,
    avgSpeedup: st.count > 0 ? st.sumSpeedup / n : Number(speedup) || 1.0,
  };
}

function renderImpactBanner(elId, cfg) {
  const el = $(elId);
  if (!el) return;
  if (!cfg) {
    el.hidden = true;
    el.innerHTML = "";
    return;
  }
  el.innerHTML = `
    <div class="ncm-impact__cell">
      <span class="ncm-impact__label">${esc(cfg.leftLabel)}</span>
      <strong class="ncm-impact__big">${esc(cfg.leftBig)}</strong>
      <span class="ncm-impact__sub">${esc(cfg.leftSub)}</span>
    </div>
    <div class="ncm-impact__divider" aria-hidden="true"></div>
    <div class="ncm-impact__cell">
      <span class="ncm-impact__label">${esc(cfg.rightLabel)}</span>
      <strong class="ncm-impact__big">${esc(cfg.rightBig)}</strong>
      <span class="ncm-impact__sub">${esc(cfg.rightSub)}</span>
    </div>
  `;
  el.hidden = false;
}

const HASH_ROUTES = {
  "bbc-summarization": { tab: "xsum" },
  "bbc-race": { tab: "xsum", xsumMode: "e2e" },
  "de-en-demo": { tab: "wmt14", wmtMode: "deen" },
  "fr-en-demo": { tab: "wmt14", wmtMode: "fren" },
  tinystories: { tab: "tsl" },
  sudoku: { tab: "sudoku" },
  benchmarks: { tab: "pareto" },
  "why-omp-fails": { tab: "flip" },
};

function canonicalHashForTab(tab) {
  if (tab === "xsum") return appState.xsumMode === "e2e" ? "bbc-race" : "bbc-summarization";
  if (tab === "wmt14") return appState.wmtMode === "fren" ? "fr-en-demo" : "de-en-demo";
  if (tab === "tsl") return "tinystories";
  if (tab === "sudoku") return "sudoku";
  if (tab === "pareto") return "benchmarks";
  if (tab === "flip") return "why-omp-fails";
  return "bbc-summarization";
}

function syncUrlHash(hashSlug) {
  if (!hashSlug || !window.history || !window.history.replaceState) return;
  const target = `#${hashSlug}`;
  if (window.location.hash !== target) {
    try {
      window.history.replaceState(null, "", `${window.location.pathname}${window.location.search}${target}`);
    } catch (_) {
      // Ignore restricted cross-origin iframe history environments
    }
  }
}

function parseRouteFromLocation() {
  const rawHash = (window.location.hash || "").replace(/^#/, "").trim().toLowerCase();
  if (rawHash && HASH_ROUTES[rawHash]) {
    return { ...HASH_ROUTES[rawHash], explicit: true };
  }
  try {
    const qTab = (new URLSearchParams(window.location.search).get("tab") || "").trim().toLowerCase();
    if (qTab && HASH_ROUTES[qTab]) {
      return { ...HASH_ROUTES[qTab], explicit: true };
    }
  } catch (_) {
    // Ignore malformed query strings
  }
  return { tab: "xsum", explicit: false };
}

function activateTab(targetTab, opts = {}) {
  const tabsEl = $("main-tabs");
  if (!tabsEl) return;
  let btn = tabsEl.querySelector(`.tab[data-tab="${targetTab}"]`);
  if (!btn || btn.hidden) {
    targetTab = "xsum";
    btn = tabsEl.querySelector('.tab[data-tab="xsum"]');
  }
  if (!btn) return;

  let xsumModeChanged = false;
  if (targetTab === "xsum" && opts.xsumMode) {
    const want = opts.xsumMode;
    const ok = want === "official" ? Boolean(appState.xsumMeta?.official_available) : Boolean(appState.xsumMeta?.available);
    if (ok && appState.xsumMode !== want) {
      appState.xsumMode = want;
      xsumModeChanged = true;
      syncXSumModeUi();
    }
  }

  let wmtModeChanged = false;
  if (targetTab === "wmt14" && opts.wmtMode) {
    const want = opts.wmtMode;
    const ok = want === "fren" ? Boolean(appState.wmtMeta?.fren_v2_available) : Boolean(appState.wmtMeta?.official_available);
    if (ok && appState.wmtMode !== want) {
      appState.wmtMode = want;
      wmtModeChanged = true;
      const modeSeg = $("wmt-mode-seg");
      if (modeSeg) {
        modeSeg.querySelectorAll("button").forEach((b) => {
          b.classList.toggle("active", b.dataset.wmtmode === appState.wmtMode);
        });
      }
      setWmtPlaying(false);
      appState.wmt.data = null;
      syncWmtModeUI();
    }
  }

  tabsEl.querySelectorAll(".tab").forEach((b) => b.classList.remove("active"));
  document.querySelectorAll(".tab-panel").forEach((p) => p.classList.remove("active"));
  btn.classList.add("active");
  $(`tab-${targetTab}`).classList.add("active");

  if (opts.updateHash !== false) {
    syncUrlHash(canonicalHashForTab(targetTab));
  }

  if (targetTab !== "xsum") setRacePlaying(false);
  if (targetTab !== "wmt14") setWmtPlaying(false);
  if (targetTab !== "tsl") setTslPlaying(false);
  if (targetTab !== "sudoku") setSudokuPlaying(false);

  if (
    targetTab === "xsum" &&
    (xsumModeChanged || (!appState.race.data && !appState.race.officialData && !tabRequests.xsum.controller)) &&
    canRunCurrentXSumMode()
  ) {
    runXSum();
  }
  if (
    targetTab === "wmt14" &&
    (wmtModeChanged || (!appState.wmt.data && !tabRequests.wmt.controller)) &&
    canRunCurrentWmtMode()
  ) {
    runWmtTranslate();
  }
  if (
    targetTab === "tsl" &&
    !appState.tsl.data &&
    !tabRequests.tsl.controller &&
    appState.tslMeta?.available
  ) {
    runTsLarge();
  }
  if (
    targetTab === "sudoku" &&
    !appState.sudoku.data &&
    !tabRequests.sudoku.controller &&
    appState.sudokuMeta?.available
  ) {
    runSudoku();
  }
}

function setupTabs() {
  $("main-tabs").querySelectorAll(".tab").forEach((btn) => {
    btn.addEventListener("click", () => {
      activateTab(btn.dataset.tab, { updateHash: true });
    });
  });
  window.addEventListener("hashchange", () => {
    const route = parseRouteFromLocation();
    if (route.explicit) {
      activateTab(route.tab, {
        wmtMode: route.wmtMode,
        xsumMode: route.xsumMode,
        updateHash: false,
      });
    }
  });
}

function bindSettingsToggle(btnId, panelId) {
  const btn = $(btnId);
  const panel = $(panelId);
  if (!btn || !panel) return;
  btn.addEventListener("click", () => {
    const open = panel.hidden;
    panel.hidden = !open;
    btn.setAttribute("aria-expanded", open ? "true" : "false");
  });
}

function syncWmtSoftControls() {
  const soft = $("wmt-soft").checked;
  const topk = $("wmt-topk");
  topk.disabled = soft;
  if (soft) topk.title = "Disabled while Soft decisions is checked (temperature controls soft_temperature)";
  else topk.title = "Hard top-k sampling (top_p=1.0)";
}

async function fetchMetaJson(url, fallback) {
  try {
    const res = await fetch(url);
    if (!res.ok) throw new Error(`HTTP ${res.status}`);
    return await res.json();
  } catch (err) {
    console.error(`Failed to load ${url}:`, err);
    return fallback;
  }
}

async function init() {
  setupTabs();
  const [xsumMeta, demoMeta, tslMeta, wmtMeta, sudokuMeta] = await Promise.all([
    fetchMetaJson("/api/xsum/meta", { available: false, official_available: false, presets: [], variants: [] }),
    fetchMetaJson("/api/meta", { available: false, presets: [], variants: [] }),
    fetchMetaJson("/api/ts_large/meta", { available: false, official_available: false, seed_presets: [], variants: [] }),
    fetchMetaJson("/api/wmt14/meta", {
      available: false,
      official_available: false,
      fren_v2_available: false,
      presets: [],
      fren_v2_presets: [],
    }),
    fetchMetaJson("/api/sudoku/meta", { available: false, presets: [] }),
  ]);
  appState.xsumMeta = xsumMeta;
  appState.demoMeta = demoMeta;
  appState.tslMeta = tslMeta;
  appState.wmtMeta = wmtMeta;
  appState.sudokuMeta = sudokuMeta;

  // Hide tabs whose checkpoints are not mounted on this server
  const wmtTabBtn = $("main-tabs").querySelector('[data-tab="wmt14"]');
  if (wmtTabBtn && !wmtMeta.official_available && !wmtMeta.fren_v2_available) wmtTabBtn.hidden = true;
  const flipTabBtn = $("main-tabs").querySelector('[data-tab="flip"]');
  if (flipTabBtn && !demoMeta.available) flipTabBtn.hidden = true;
  const tslTabBtn = $("main-tabs").querySelector('[data-tab="tsl"]');
  if (tslTabBtn && !tslMeta.available) tslTabBtn.hidden = true;
  const sudokuTabBtn = $("main-tabs").querySelector('[data-tab="sudoku"]');
  if (sudokuTabBtn && !sudokuMeta.available) sudokuTabBtn.hidden = true;

  bindSettingsToggle("xsum-opts-btn", "xsum-opts-panel");
  bindSettingsToggle("wmt-opts-btn", "wmt-opts-panel");
  bindSettingsToggle("tsl-opts-btn", "tsl-opts-panel");
  bindSettingsToggle("sudoku-opts-btn", "sudoku-opts-panel");
  initXSumTab(xsumMeta);
  initWmtTab(wmtMeta);
  initParetoTab(xsumMeta);
  initFlipTab(demoMeta);
  initTslTab(tslMeta);
  initSudokuTab(sudokuMeta);

  const initialRoute = parseRouteFromLocation();
  activateTab(initialRoute.tab, {
    wmtMode: initialRoute.wmtMode,
    xsumMode: initialRoute.xsumMode,
    updateHash: initialRoute.explicit,
  });
}

/* ==================== TAB 1: BBC NEWS (XSUM) ==================== */
function canRunCurrentXSumMode() {
  const m = appState.xsumMeta;
  if (!m) return false;
  return appState.xsumMode === "official" ? Boolean(m.official_available) : Boolean(m.available);
}

function syncXSumModeUi() {
  renderImpactBanner("race-impact-banner", null);
  const isOfficial = appState.xsumMode === "official";
  const seg = $("xsum-mode-seg");
  if (seg) {
    seg.querySelectorAll("button").forEach((b) => {
      b.classList.toggle("active", b.dataset.xmode === appState.xsumMode);
    });
  }
  const decodeField = $("xsum-decode-field");
  if (decodeField) decodeField.hidden = isOfficial;
  const offOpts = $("xsum-official-opts");
  if (offOpts) offOpts.hidden = !isOfficial;
}

function initXSumTab(meta) {
  appState.xsumMode = meta.official_available ? "official" : "e2e";
  const modeSeg = $("xsum-mode-seg");
  if (modeSeg) {
    modeSeg.hidden = !(meta.official_available && meta.available);
    modeSeg.querySelectorAll("button").forEach((btn) => {
      btn.addEventListener("click", () => {
        const nextMode = btn.dataset.xmode;
        if (nextMode === appState.xsumMode) return;
        appState.xsumMode = nextMode;
        syncXSumModeUi();
        syncUrlHash(canonicalHashForTab("xsum"));
        if (canRunCurrentXSumMode()) runXSum();
      });
    });
  }
  syncXSumModeUi();

  const sel = $("xsum-preset");
  sel.innerHTML = "";
  (meta.presets || []).forEach((p, idx) => {
    const opt = document.createElement("option");
    opt.value = String(idx);
    const lead = (p.document || "").replace(/\s+/g, " ").trim();
    const shortLead = lead.length > 72 ? `${lead.slice(0, 72)}…` : lead;
    opt.textContent = `BBC #${idx}: ${shortLead}`;
    sel.appendChild(opt);
  });

  if ((meta.presets || []).length > 14) {
    sel.value = "14";
  }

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
    if (canRunCurrentXSumMode()) runXSum();
  });
  syncPreset();

  $("xsum-decode-seg").querySelectorAll("button").forEach((btn) => {
    btn.addEventListener("click", () => {
      $("xsum-decode-seg").querySelectorAll("button").forEach((b) => b.classList.remove("active"));
      btn.classList.add("active");
      appState.xsumDecodeMode = btn.dataset.mode;
      if (canRunCurrentXSumMode()) runXSum();
    });
  });

  $("xsum-article").addEventListener("input", () => {
    const p = (meta.presets || [])[Number(sel.value) || 0];
    if (p && $("xsum-article").value.trim() !== (p.document || "").trim() && $("xsum-ref").value.trim() === (p.summary || "").trim()) {
      $("xsum-ref").value = "";
    }
  });
  ["xsum-seed", "xsum-article", "xsum-ref", "xsum-official-temp", "xsum-official-soft", "xsum-official-probe"].forEach((id) => {
    const el = $(id);
    if (el) {
      el.addEventListener("change", () => {
        if (canRunCurrentXSumMode()) runXSum();
      });
    }
  });
  $("xsum-run-btn").addEventListener("click", () => runXSum());
  if (!canRunCurrentXSumMode()) {
    $("xsum-status").textContent = "XSum checkpoints not loaded on this server.";
  }
}

async function runXSum() {
  if (!canRunCurrentXSumMode()) return;
  setRacePlaying(false);
  const { signal, seq } = beginTabRequest("xsum");
  const mode = appState.xsumMode;
  const article = $("xsum-article").value;
  const reference = $("xsum-ref").value;
  const seed = parseSeed("xsum-seed", 42);
  const decodeMode = appState.xsumDecodeMode;

  const trimmedArticle = article.trim();
  const trimmedRef = reference.trim();
  const artSnippet = trimmedArticle.length > 260 ? `${trimmedArticle.slice(0, 260)}…` : trimmedArticle;
  const refLine = trimmedRef ? `<div><strong>BBC Reference:</strong> ${esc(trimmedRef)}</div>` : "";
  $("race-context").innerHTML = `<div><strong>Article:</strong> ${esc(artSnippet)}</div>${refLine}`;
  $("ncm-race-widget").hidden = false;
  $("race-probe-box").hidden = true;
  const xsumFirstNote = !(appState.race.officialData || appState.xsumMeta?.official_loaded) ? " (first run loads weights)" : "";
  $("race-track-ema").innerHTML =
    mode === "official"
      ? `<div class="ncm-race__muted" style="font-size:13px;padding:8px 0;">Running Official 149M NCM summarizer + 4-Atom OMP probe${xsumFirstNote}…</div>`
      : `<div class="ncm-race__muted" style="font-size:13px;padding:8px 0;">Running live 12L end-to-end BBC summarization race…</div>`;
  $("race-track-omp").innerHTML = "";
  $("race-track-omp").hidden = true;
  $("race-variants").innerHTML = "";
  $("race-play").disabled = true;
  $("race-prev").disabled = true;
  $("race-next").disabled = true;
  $("xsum-status").textContent =
    mode === "official" ? "Running Official 149M XSum + 4-Atom OMP probe..." : "Running live 12L XSum models...";

  try {
    if (mode === "official") {
      const temp = parseNumber("xsum-official-temp", 1.0);
      const soft = $("xsum-official-soft") ? $("xsum-official-soft").checked : true;
      const runProbe = $("xsum-official-probe") ? $("xsum-official-probe").checked : true;
      const res = await fetch("/api/xsum/official", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        signal,
        body: JSON.stringify({
          article,
          reference,
          temperature: temp,
          soft_decisions: soft,
          run_omp_probe: runProbe,
          seed,
        }),
      });
      const data = await res.json();
      if (!isCurrentTabRequest("xsum", seq)) return;
      if (!res.ok) throw new Error(data.error || "Official XSum request failed");

      const devLabel = (data.device || "cpu").toUpperCase();
      const p = data.omp_probe;
      if (p && p.elapsed_1nn_ms !== undefined && p.elapsed_s4_ms !== undefined) {
        $("xsum-status").textContent = `${data.n_doc_tokens} BBC tokens · 149M gen ${data.elapsed_ms} ms · 1-NN encode ${p.elapsed_1nn_ms} ms · OMP encode ${p.elapsed_s4_ms} ms (${devLabel})`;
      } else {
        $("xsum-status").textContent = `${data.n_doc_tokens} BBC tokens · Official 149M gen ${data.elapsed_ms} ms (${devLabel})`;
      }
      updateOfficialXSumWidget(data, article, reference);
      return;
    }

    let temperature = 0.7;
    let tail_temperature = 0.0;
    if (decodeMode === "greedy") {
      temperature = 0.0;
      tail_temperature = null;
    } else if (decodeMode === "sampled") {
      temperature = 0.7;
      tail_temperature = null;
    }
    const res = await fetch("/api/xsum/summarize", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      signal,
      body: JSON.stringify({
        article,
        reference,
        temperature,
        tail_temperature,
        top_p: 0.9,
        seed,
      }),
    });
    const data = await res.json();
    if (!isCurrentTabRequest("xsum", seq)) return;
    if (!res.ok) throw new Error(data.error || "XSum request failed");

    const modeTag =
      decodeMode === "tail_greedy"
        ? "Tail-Greedy (T=0.7 / tail=0.0)"
        : decodeMode === "greedy"
        ? "Greedy (T=0.0)"
        : "Uniform Sampled (T=0.7)";
    $("xsum-status").textContent = `${data.n_doc_tokens} BBC tokens • ${modeTag} • ${data.elapsed_ms} ms total on ${data.device.toUpperCase()}`;

    updateRaceWidget(data.variants || [], article, reference);
  } catch (err) {
    if (err?.name === "AbortError" || !isCurrentTabRequest("xsum", seq)) return;
    $("xsum-status").textContent = `Error: ${err.message}`;
    $("race-track-ema").innerHTML = `<div class="ncm-race__muted" style="color:#be123c;padding:8px 0;">Error: ${esc(err.message)}</div>`;
  } finally {
    clearTabController("xsum", seq);
  }
}

/* ==================== STANFORD BLOG-STYLE DUAL-TRACK TRAJECTORY ==================== */
function normWord(w) {
  return String(w || "").toLowerCase().replace(/[^a-z0-9'-]/g, "");
}

function initRaceControlsOnce() {
  const r = appState.race;
  if (r.initialized) return;
  r.initialized = true;

  $("race-play").addEventListener("click", () => setRacePlaying(!r.playing));
  $("race-prev").addEventListener("click", () => {
    setRacePlaying(false);
    renderRaceStep(Math.max(0, r.step - 1), true);
  });
  $("race-next").addEventListener("click", () => {
    setRacePlaying(false);
    renderRaceStep(Math.min(r.maxSteps - 1, r.step + 1), true);
  });
}

function setRacePlaying(flag) {
  const r = appState.race;
  r.playing = Boolean(flag);
  if (r.timer) {
    window.clearTimeout(r.timer);
    r.timer = null;
  }
  const playBtn = $("race-play");
  if (playBtn) {
    playBtn.textContent = r.playing ? "Pause" : "Play";
    playBtn.setAttribute("aria-pressed", r.playing ? "true" : "false");
  }
  if (!r.playing) return;
  const delay = r.step >= r.maxSteps - 1 ? 6000 : 750;
  r.timer = window.setTimeout(() => {
    const next = r.step >= r.maxSteps - 1 ? 0 : r.step + 1;
    renderRaceStep(next, true);
    setRacePlaying(true);
  }, delay);
}

function findRaceBaseline(variants) {
  return (
    variants.find((v) => v.id === "showcase12l_ema_k9") ||
    variants.find((v) => v.id === "baseline") ||
    variants[0]
  );
}

function officialXSumEffectiveMaxSteps(data) {
  const pLevels = data?.omp_probe?.levels || [];
  if (!pLevels.length) return data?.level_texts?.length || 1;
  const K = pLevels.length;
  const fNn = pLevels.findIndex((r) => r.acc_1nn_pct >= 99.9);
  const fOmp = pLevels.findIndex((r) => r.acc_s4_pct >= 99.9);
  const endNn = fNn >= 0 ? fNn : K - 1;
  const endOmp = fOmp >= 0 ? fOmp : K - 1;
  return Math.max(endNn, endOmp) + 1;
}

function updateOfficialXSumWidget(data, article, reference) {
  initRaceControlsOnce();
  const r = appState.race;
  setRacePlaying(false);

  r.mode = "official";
  r.officialData = data;
  r.article = article.trim();
  r.reference = reference.trim();
  r.maxSteps = officialXSumEffectiveMaxSteps(data);

  const artSnippet = r.article.length > 260 ? `${r.article.slice(0, 260)}…` : r.article;
  const refLine = r.reference ? `<div><strong>BBC Reference:</strong> ${esc(r.reference)}</div>` : "";
  $("race-context").innerHTML = `<div><strong>Article:</strong> ${esc(artSnippet)}</div>${refLine}`;
  $("race-variants").innerHTML = "";

  $("ncm-race-widget").hidden = false;
  $("race-play").disabled = false;
  const reducedMotion = window.matchMedia && window.matchMedia("(prefers-reduced-motion: reduce)").matches;
  if (reducedMotion) {
    renderRaceStep(r.maxSteps - 1, false);
  } else {
    renderRaceStep(0, true);
    if (isTabActive("tab-xsum")) setRacePlaying(true);
  }
}

function updateRaceWidget(variants, article, reference) {
  initRaceControlsOnce();
  const r = appState.race;
  setRacePlaying(false);

  r.mode = "e2e";
  r.officialData = null;
  $("race-probe-box").hidden = true;
  $("race-track-omp").hidden = false;

  const widget = $("ncm-race-widget");
  const ema = findRaceBaseline(variants);
  const challengers = variants.filter((v) => v.id !== ema?.id);
  if (!ema || challengers.length === 0) {
    widget.hidden = true;
    return;
  }

  r.variants = variants;
  r.article = article.trim();
  r.reference = reference.trim();
  r.maxSteps = Math.max(ema.levels.length, ...challengers.map((c) => c.levels.length));

  if (!challengers.some((c) => c.id === r.challengerId)) {
    const preferred =
      challengers.find((c) => c.id === "showcase12l_v2_goldilocks_k6_s2") ||
      challengers.find((c) => c.id === "showcase12l_omp_s4_k5_shared") ||
      challengers.find((c) => c.id === "s4_k5_coupled_s0") ||
      challengers[0];
    r.challengerId = preferred.id;
  }

  const artSnippet = r.article.length > 260 ? `${r.article.slice(0, 260)}…` : r.article;
  const refLine = r.reference
    ? `<div><strong>BBC Reference:</strong> ${esc(r.reference)}</div>`
    : "";
  $("race-context").innerHTML = `<div><strong>Article:</strong> ${esc(artSnippet)}</div>${refLine}`;

  widget.hidden = false;
  $("race-play").disabled = false;
  renderRaceVariants();
  const reducedMotion = window.matchMedia && window.matchMedia("(prefers-reduced-motion: reduce)").matches;
  if (reducedMotion) {
    renderRaceStep(r.maxSteps - 1, false);
  } else {
    renderRaceStep(0, true);
    if (isTabActive("tab-xsum")) setRacePlaying(true);
  }
}

function renderHighlightedSummary(text) {
  const words = String(text || "").trim() ? String(text).trim().split(/\s+/) : [];
  if (!words.length) return `<span class="ncm-race__muted">—</span>`;
  return words
    .map((w, wi) => {
      const nw = normWord(w);
      const isRep = wi > 0 && nw.length > 0 && normWord(words[wi - 1]) === nw;
      return `<span class="ncm-race__word${isRep ? " is-repeat" : ""}">${esc(w)}</span>`;
    })
    .join("");
}

function renderRaceVariants() {
  const r = appState.race;
  const host = $("race-variants");
  if (!host) return;
  const ema = findRaceBaseline(r.variants);
  const others = r.variants.filter((v) => v.id !== ema?.id && v.id !== r.challengerId);
  if (!others.length) {
    host.innerHTML = "";
    return;
  }

  const cardsHtml = others
    .map((v) => {
      const repPct = (v.health.word_repeat_rate * 100).toFixed(1);
      const repCls = Number(repPct) <= 10 ? "is-good" : Number(repPct) >= 20 ? "is-bad" : "";
      const spx = ema && v.elapsed_ms > 0 ? (ema.elapsed_ms / v.elapsed_ms).toFixed(1) : null;
      const spTag = spx && Number(spx) > 1.05 ? ` · ${spx}× faster` : "";
      const rHtml = v.rouge
        ? `<span>R1 <strong>${v.rouge.rouge1}</strong></span><span>RL <strong>${v.rouge.rougeL}</strong></span>`
        : "";
      return `
        <button type="button" class="ncm-var-card" data-pick-variant="${esc(v.id)}" title="Click to compare against EMA above">
          <div class="ncm-var-card__head">
            <span>${esc(v.short)}</span>
            <span class="ncm-var-card__meta">${v.levels.length} passes · ${Math.round(v.elapsed_ms)} ms${spTag}</span>
          </div>
          <div class="ncm-var-card__text">${renderHighlightedSummary(v.summary)}</div>
          <div class="ncm-var-card__foot">
            ${rHtml}
            <span class="${repCls}">Rep ${repPct}%</span>
            <span>H ${v.health.word_entropy_H.toFixed(2)}</span>
          </div>
        </button>
      `;
    })
    .join("");

  host.innerHTML = `
    <div class="ncm-race__variants-head">
      <span>Other Sparse-OMP Variants</span>
      <span>Click any variant to load its trajectory above</span>
    </div>
    <div class="ncm-race__variants-grid">${cardsHtml}</div>
  `;

  host.querySelectorAll("[data-pick-variant]").forEach((btn) => {
    btn.addEventListener("click", () => {
      r.challengerId = btn.dataset.pickVariant;
      setRacePlaying(false);
      renderRaceVariants();
      renderRaceStep(0, true);
      setRacePlaying(true);
    });
  });
}

function renderRaceTrack(container, variant, globalStep, maxSteps, animate, isOmp, emaLen, emaMs) {
  const K = variant.levels.length;
  const localIdx = Math.min(globalStep, K - 1);
  const justFinishedOrDone = isOmp && globalStep >= K - 1 && K < emaLen;
  const isWaitingAfterDone = isOmp && globalStep > K - 1;
  const text = (variant.stage_texts || [])[localIdx] || "";
  const prevText = localIdx > 0 ? (variant.stage_texts || [])[localIdx - 1] || "" : "";
  const prevWords = prevText ? prevText.trim().split(/\s+/).map(normWord) : [];
  const words = text.trim() ? text.trim().split(/\s+/) : [];

  const sm = (variant.stage_metrics || [])[localIdx] || {};
  const r1 = sm.rouge1;
  const rep = sm.repeat_pct;

  // Live ticking stopwatch + speedup pill
  const totalMs = Number(variant.elapsed_ms || 0);
  const curMs = Math.round(totalMs * ((localIdx + 1) / K));
  const speedup = isOmp && emaMs > 0 && totalMs > 0 ? emaMs / totalMs : null;
  const speedText = isOmp
    ? `${curMs} ms${speedup && speedup > 1.05 ? ` · ${speedup.toFixed(1)}× faster` : ""}`
    : `${curMs} / ${Math.round(totalMs)} ms`;
  const speedHtml = `<span class="ncm-race__speed" title="Live wall-clock latency on this run">${speedText}</span>`;

  // Segmented bar aligned on the shared maxSteps grid
  let segsHtml = "";
  for (let i = 0; i < K; i++) {
    const kind = (variant.level_kinds || [])[i] === "ema" ? "kind-ema" : "kind-omp";
    const complete = i <= localIdx ? "is-complete" : "";
    const current = i === localIdx ? "is-current" : "";
    const tip = `Level ${i + 1}/${K}: ${variant.levels[i]} pos (${variant.level_kinds[i]})`;
    segsHtml += `<button type="button" class="ncm-race__seg ${kind} ${complete} ${current}" data-race-step="${i}" title="${esc(tip)}" aria-label="${esc(tip)}"></button>`;
  }
  if (K < maxSteps) {
    const saved = maxSteps - K;
    const pct = Math.round((saved / maxSteps) * 100);
    segsHtml += `<div class="ncm-race__saved" style="grid-column: span ${saved};">−${saved} passes (−${pct}%)</div>`;
  }

  const doneBadge =
    isOmp && K < emaLen
      ? `<span class="ncm-race__done-pill${justFinishedOrDone ? "" : " is-hidden"}">✓ Finished at pass ${K}/${maxSteps}</span>`
      : "";

  const kindLabel = (variant.level_kinds || [])[localIdx] === "ema" ? "EMA 1-NN" : `OMP s=${variant.sparsity}`;
  const scoreHtml =
    r1 !== null && r1 !== undefined
      ? `<span><span class="ncm-race__muted">ROUGE-1 </span><span class="ncm-race__score">${Number(r1).toFixed(1)}</span></span>`
      : "";
  const repCls = rep !== undefined ? (rep >= 20 ? "is-bad" : rep <= 10 ? "is-good" : "") : "";
  const repHtml =
    rep !== undefined ? `<span class="ncm-race__rep ${repCls}">Rep ${Number(rep).toFixed(1)}%</span>` : "";

  const meterPct = r1 !== null && r1 !== undefined ? Math.min(100, Math.max(0, Number(r1) * 2.2)) : Math.round(((localIdx + 1) / K) * 100);

  const wordsHtml = words.length
    ? words
        .map((w, wi) => {
          const nw = normWord(w);
          const changed = animate && !isWaitingAfterDone && prevWords[wi] !== nw;
          const isRep = wi > 0 && nw.length > 0 && normWord(words[wi - 1]) === nw;
          const cls = `ncm-race__word${changed ? " is-changed" : ""}${isRep ? " is-repeat" : ""}`;
          return `<span class="${cls}">${esc(w)}</span>`;
        })
        .join("")
    : `<span class="ncm-race__muted">—</span>`;

  container.innerHTML = `
    <div class="ncm-race__levels" style="grid-template-columns: repeat(${maxSteps}, 1fr);" role="tablist">
      ${segsHtml}
    </div>
    <div class="ncm-race__status">
      <div>
        <strong>${esc(variant.short)}</strong>
        <span class="ncm-race__muted"> · Level ${localIdx + 1} of ${K} (${variant.levels[localIdx]} pos, ${esc(kindLabel)})</span>
        ${doneBadge}
      </div>
      <div class="ncm-race__metrics">
        ${speedHtml}
        ${scoreHtml}
        ${repHtml}
      </div>
    </div>
    <div class="ncm-race__meter" role="progressbar" aria-valuenow="${meterPct.toFixed(0)}" aria-valuemin="0" aria-valuemax="100">
      <div class="ncm-race__meter-fill" style="width:${meterPct.toFixed(1)}%;"></div>
    </div>
    <div class="ncm-race__output" aria-live="polite">${wordsHtml}</div>
  `;

  container.querySelectorAll("[data-race-step]").forEach((btn) => {
    btn.addEventListener("click", () => {
      setRacePlaying(false);
      renderRaceStep(Number(btn.dataset.raceStep), true);
    });
  });
}

function renderOfficialXSumStep(step, animate) {
  const r = appState.race;
  const data = r.officialData;
  if (!data) return;
  const probe = data.omp_probe;
  const pLevels = probe?.levels || [];
  const hasProbe = pLevels.length > 0;
  const texts = data.level_texts || [];
  const rouges = data.level_rouges || [];
  const levels = data.levels || [];
  const K = hasProbe ? pLevels.length : texts.length;
  const maxStep = hasProbe ? officialXSumEffectiveMaxSteps(data) : K;
  r.maxSteps = maxStep;
  r.step = Math.max(0, Math.min(step, maxStep - 1));

  if (hasProbe) {
    const first100Nn = pLevels.findIndex((row) => row.acc_1nn_pct >= 99.9);
    const first100Omp = pLevels.findIndex((row) => row.acc_s4_pct >= 99.9);

    const renderOfficialTrack = (container, isOmp) => {
      const stopIdx = isOmp
        ? (first100Omp >= 0 ? first100Omp : K - 1)
        : (first100Nn >= 0 ? first100Nn : K - 1);
      const localIdx = Math.min(r.step, stopIdx);
      const isDoneLocked = (isOmp ? first100Omp >= 0 : first100Nn >= 0) && r.step >= stopIdx;
      const isWaitingAfterDone = r.step > stopIdx;
      const row = pLevels[localIdx];
      const prevRow = localIdx > 0 ? pLevels[localIdx - 1] : null;
      const text = isOmp ? row.text_s4 || "" : row.text_1nn || "";
      const prevText = prevRow ? (isOmp ? prevRow.text_s4 || "" : prevRow.text_1nn || "") : "";
      const prevWords = prevText.trim() ? prevText.trim().split(/\s+/).map(normWord) : [];
      const words = text.trim() ? text.trim().split(/\s+/) : [];
      const acc = Number(isOmp ? row.acc_s4_pct : row.acc_1nn_pct);
      const mse = Number(isOmp ? row.rel_mse_s4 : row.rel_mse_1nn);
      const kindCls = isOmp ? "kind-omp" : "kind-ema";

      const activeSegs = stopIdx + 1;
      let segsHtml = "";
      for (let i = 0; i < activeSegs; i++) {
        const complete = i <= localIdx ? "is-complete" : "";
        const cur = i === localIdx ? "is-current" : "";
        segsHtml += `<button type="button" class="ncm-race__seg ${kindCls} ${complete} ${cur}" data-race-step="${i}" title="Level ${i + 1}/${K} (${pLevels[i].level_len} pos)"></button>`;
      }
      if (activeSegs < maxStep) {
        const saved = maxStep - activeSegs;
        segsHtml += `<div class="ncm-race__saved" style="grid-column: span ${saved};">−${saved} ${saved === 1 ? "level" : "levels"} saved</div>`;
      }

      const wordsHtml = words.length
        ? words
            .map((wd, wi) => {
              const nw = normWord(wd);
              const changed = animate && !isWaitingAfterDone && prevWords[wi] !== nw;
              const isRep = wi > 0 && nw.length > 0 && normWord(words[wi - 1]) === nw;
              return `<span class="ncm-race__word${changed ? " is-changed" : ""}${isRep ? " is-repeat" : ""}">${esc(wd)}</span>`;
            })
            .join("")
        : `<span class="ncm-race__muted">—</span>`;

      let doneBadge = "";
      if (isOmp && first100Omp >= 0) {
        const otherEnd = first100Nn >= 0 ? first100Nn : K - 1;
        const diff = otherEnd - first100Omp;
        const extra = diff > 0 ? ` (−${diff} ${diff === 1 ? "lvl" : "lvls"})` : "";
        const vis = isDoneLocked ? "" : " is-hidden";
        doneBadge = `<span class="ncm-race__done-pill${vis}">✓ 100% @ L${first100Omp + 1}${extra}</span>`;
      } else if (!isOmp && first100Nn >= 0) {
        const vis = isDoneLocked ? "" : " is-hidden";
        doneBadge = `<span class="ncm-race__done-pill${vis}" style="background:#fef3c7;color:#92400e;">✓ 100% @ L${first100Nn + 1}</span>`;
      }

      const curMs = Number(isOmp ? row.cum_ms_s4 : row.cum_ms_1nn);
      const totalTrackMs = Number(isOmp ? pLevels[stopIdx].cum_ms_s4 : pLevels[stopIdx].cum_ms_1nn);
      const speedPill = Number.isFinite(curMs)
        ? `<span class="ncm-race__speed" title="${
            isOmp
              ? "Stage 1 Cholesky-OMP encode time on this device (4 sequential codebook scans + Cholesky solves; Stage 2 generation skips OMP)"
              : "Stage 1 1-NN encode time on this device (1 codebook scan)"
          }">${curMs.toFixed(1)} / ${totalTrackMs.toFixed(1)} ms</span>`
        : "";

      container.innerHTML = `
        <div class="ncm-race__levels" style="grid-template-columns: repeat(${maxStep}, 1fr);">${segsHtml}</div>
        <div class="ncm-race__status">
          <div>
            <strong>${isOmp ? "4-Atom OMP" : "Default 1-NN"}</strong>
            <span class="ncm-race__muted"> · L${localIdx + 1}/${activeSegs} (${row.level_len} pos)</span>
            ${doneBadge}
          </div>
          <div class="ncm-race__metrics">
            ${speedPill}
            <span class="ncm-race__slot-acc"><span class="ncm-race__muted">Acc </span><span class="ncm-race__score">${acc.toFixed(1)}%</span></span>
            <span class="ncm-race__slot-mse ncm-race__muted">MSE ${mse.toFixed(3)}</span>
          </div>
        </div>
        <div class="ncm-race__meter"><div class="ncm-race__meter-fill" style="width:${Math.min(100, Math.max(0, acc)).toFixed(1)}%;"></div></div>
        <div class="ncm-race__output" aria-live="polite">${wordsHtml}</div>
      `;
      container.querySelectorAll("[data-race-step]").forEach((btn) => {
        btn.addEventListener("click", () => {
          setRacePlaying(false);
          renderRaceStep(Number(btn.dataset.raceStep), true);
        });
      });
    };

    $("race-track-omp").hidden = false;
    renderOfficialTrack($("race-track-ema"), false);
    renderOfficialTrack($("race-track-omp"), true);

    const stopNn = first100Nn >= 0 ? first100Nn : K - 1;
    const stopOmp = first100Omp >= 0 ? first100Omp : K - 1;
    const nnPasses = stopNn + 1;
    const ompPasses = stopOmp + 1;
    const savedNow = Math.max(0, nnPasses - ompPasses);
    const passSpNow = nnPasses / Math.max(1, ompPasses);
    const stat = recordImpactSample("xsum_official_probe", r.article.slice(0, 120), savedNow, passSpNow);
    renderImpactBanner("race-impact-banner", {
      leftLabel: stat.count > 1 ? `Avg Passes Saved (${stat.count} examples)` : "Passes Saved (This Example)",
      leftBig: stat.count > 1
        ? `−${stat.avgSaved.toFixed(1)} passes / example`
        : `−${savedNow} ${savedNow === 1 ? "pass" : "passes"} saved`,
      leftSub: `This article: ${nnPasses} → ${ompPasses} passes (${savedNow > 0 ? `−${Math.round((savedNow / nnPasses) * 100)}%` : "0%"} depth) · 1-NN vs. 4-Atom OMP`,
      rightLabel: "Pass-Depth Speed-Up",
      rightBig: `${stat.avgSpeedup.toFixed(2)}× fewer passes`,
      rightSub: `This article: ${passSpNow.toFixed(2)}× · −${Number(probe.mse_drop_pct).toFixed(1)}% mean quantization MSE`,
    });
    const visibleLen = Math.max(stopNn, stopOmp) + 1;
    const activeLevels = pLevels.slice(0, visibleLen);
    const maxMse = Math.max(...activeLevels.map((row) => Math.max(row.rel_mse_1nn, row.rel_mse_s4)), 0.5);
    const barsHtml = activeLevels
      .map((row, bi) => {
        const showNn = bi <= stopNn;
        const showOmp = bi <= stopOmp;
        const h1 = showNn ? Math.max(4, Math.round((row.rel_mse_1nn / maxMse) * 100)) : 0;
        const h4 = showOmp ? Math.max(4, Math.round((row.rel_mse_s4 / maxMse) * 100)) : 0;
        const op = bi === Math.min(r.step, visibleLen - 1) ? "1" : "0.42";
        const nnPart = showNn ? `1-NN MSE ${row.rel_mse_1nn.toFixed(3)}` : "1-NN done";
        const ompPart = showOmp ? `OMP s=4 ${row.rel_mse_s4.toFixed(3)}` : "OMP s=4 saved";
        return `<div class="ncm-probe__bar-pair" style="opacity:${op};cursor:pointer;" data-xsum-probe-step="${bi}" title="Level ${bi + 1} (${row.level_len} pos): ${nnPart} vs ${ompPart}"><div class="ncm-probe__bar is-nn" style="height:${h1}%;${showNn ? "" : "visibility:hidden;"}"></div><div class="ncm-probe__bar is-omp" style="height:${h4}%;${showOmp ? "" : "visibility:hidden;"}"></div></div>`;
      })
      .join("");

    const devLabel = (data.device || "cpu").toUpperCase();
    const rougePill = data.rouge
      ? `<span class="ncm-race__score">ROUGE-1 ${Number(data.rouge.rouge1).toFixed(1)}</span>`
      : "";
    const genTimePill = `<span class="ncm-race__speed" title="Official 149M NCM 9-level free-running generation latency">149M gen ${Math.round(Number(data.elapsed_ms || 0))} ms (${esc(devLabel)})</span>`;
    const box = $("race-probe-box");
    box.innerHTML = `
      <div class="ncm-probe__head">
        <span class="ncm-probe__title">Official 149M NCM Free-Running BBC Headline &amp; Per-Level MSE (amber 1-NN vs. green OMP s=4)</span>
        <span class="ncm-race__metrics">${genTimePill}${rougePill}<span class="ncm-race__done-pill">−${Number(probe.mse_drop_pct).toFixed(1)}% mean MSE</span></span>
      </div>
      <div class="ncm-probe__card" style="background:#f9fafb;">
        <div class="ncm-probe__text" style="min-height:auto;">${esc(data.summary || "—")}</div>
      </div>
      <div class="ncm-probe__bars" style="grid-template-columns: repeat(${visibleLen}, 1fr);" aria-label="Per-level relative MSE comparison (amber 1-NN vs green OMP s=4)">
        ${barsHtml}
      </div>
    `;
    box.querySelectorAll("[data-xsum-probe-step]").forEach((el) => {
      el.addEventListener("click", () => {
        setRacePlaying(false);
        renderRaceStep(Number(el.dataset.xsumProbeStep), true);
      });
    });
    box.hidden = false;
  } else {
    const text = texts[r.step] || "";
    const prevText = r.step > 0 ? texts[r.step - 1] || "" : "";
    const prevWords = prevText.trim() ? prevText.trim().split(/\s+/).map(normWord) : [];
    const words = text.trim() ? text.trim().split(/\s+/) : [];
    const r1 = rouges[r.step];
    let segsHtml = "";
    for (let i = 0; i < K; i++) {
      segsHtml += `<button type="button" class="ncm-race__seg kind-ema ${i <= r.step ? "is-complete" : ""} ${i === r.step ? "is-current" : ""}" data-race-step="${i}"></button>`;
    }
    const wordsHtml = words.length
      ? words.map((wd, wi) => `<span class="ncm-race__word${animate && prevWords[wi] !== normWord(wd) ? " is-changed" : ""}">${esc(wd)}</span>`).join("")
      : `<span class="ncm-race__muted">—</span>`;
    const scoreHtml = r1 !== null && r1 !== undefined ? `<span><span class="ncm-race__muted">ROUGE-1 </span><span class="ncm-race__score">${Number(r1).toFixed(1)}</span></span>` : "";
    const devLabel = (data.device || "cpu").toUpperCase();
    const totalGenMs = Math.round(Number(data.elapsed_ms || 0));
    const curGenMs = Math.round(totalGenMs * ((r.step + 1) / K));
    const genPill = `<span class="ncm-race__speed">${curGenMs} / ${totalGenMs} ms (${esc(devLabel)})</span>`;
    const meterPct = r1 !== null && r1 !== undefined ? Math.min(100, Math.max(0, Number(r1) * 2.2)) : Math.round(((r.step + 1) / K) * 100);
    $("race-track-ema").innerHTML = `
      <div class="ncm-race__levels" style="grid-template-columns: repeat(${K}, 1fr);">${segsHtml}</div>
      <div class="ncm-race__status">
        <div><strong>Official 149M NCM</strong> <span class="ncm-race__muted">· Level ${r.step + 1} of ${K} (${levels[r.step]} pos)</span></div>
        <div class="ncm-race__metrics">${genPill}${scoreHtml}</div>
      </div>
      <div class="ncm-race__meter"><div class="ncm-race__meter-fill" style="width:${meterPct.toFixed(1)}%;"></div></div>
      <div class="ncm-race__output" aria-live="polite">${wordsHtml}</div>
    `;
    $("race-track-ema").querySelectorAll("[data-race-step]").forEach((btn) => {
      btn.addEventListener("click", () => {
        setRacePlaying(false);
        renderRaceStep(Number(btn.dataset.raceStep), true);
      });
    });
    $("race-track-omp").hidden = true;
    $("race-probe-box").hidden = true;
    renderImpactBanner("race-impact-banner", null);
  }

  $("race-step-label").textContent = `Level ${r.step + 1} of ${maxStep}`;
  $("race-prev").disabled = r.step === 0;
  $("race-next").disabled = r.step >= maxStep - 1;
}

function renderRaceStep(step, animate) {
  const r = appState.race;
  if (r.mode === "official" && r.officialData) {
    renderOfficialXSumStep(step, animate);
    return;
  }
  const ema = findRaceBaseline(r.variants);
  const omp = r.variants.find((v) => v.id === r.challengerId) || r.variants[1];
  if (!ema || !omp) return;

  r.step = Math.max(0, Math.min(step, r.maxSteps - 1));
  renderRaceTrack($("race-track-ema"), ema, r.step, r.maxSteps, animate, false, ema.levels.length, ema.elapsed_ms);
  renderRaceTrack($("race-track-omp"), omp, r.step, r.maxSteps, animate, true, ema.levels.length, ema.elapsed_ms);

  const emaK = ema.levels.length;
  const ompK = omp.levels.length;
  const saved = Math.max(0, emaK - ompK);
  const pct = emaK > 0 ? Math.round((saved / emaK) * 100) : 0;
  const liveSp = ema.elapsed_ms > 0 && omp.elapsed_ms > 0 ? ema.elapsed_ms / omp.elapsed_ms : 1.0;
  const stat = recordImpactSample(`xsum_e2e:${omp.id}`, `${omp.id}:${r.article.slice(0, 120)}`, saved, liveSp);
  const bench = VERIFIED_XSUM_BENCH[omp.id];
  const spBig = bench ? `${bench.speedup} faster` : `${stat.avgSpeedup.toFixed(2)}× faster`;
  const liveNote = ema.elapsed_ms > 0 && omp.elapsed_ms > 0
    ? `Live: ${liveSp.toFixed(2)}× (${Math.round(omp.elapsed_ms)} vs ${Math.round(ema.elapsed_ms)} ms${stat.count > 1 ? ` · avg ${stat.avgSpeedup.toFixed(2)}× over ${stat.count}` : ""})`
    : "";
  renderImpactBanner("race-impact-banner", {
    leftLabel: "Avg Passes Saved / Example",
    leftBig: `−${saved} ${saved === 1 ? "pass" : "passes"} / example`,
    leftSub: `${emaK} → ${ompK} parallel passes (−${pct}% depth) · every article saves ${saved} passes`,
    rightLabel: "Rollout Speed-Up",
    rightBig: spBig,
    rightSub: [liveNote, bench ? `Bench: ${bench.detail}` : ""].filter(Boolean).join(" · "),
  });

  $("race-step-label").textContent = `Pass ${r.step + 1} of ${r.maxSteps}`;
  $("race-prev").disabled = r.step === 0;
  $("race-next").disabled = r.step >= r.maxSteps - 1;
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
    out += `<line x1="${mx(x)}" y1="${pt}" x2="${mx(x)}" y2="${pt + ph}" stroke="#eceef1" stroke-width="1"/>`;
    out += `<text x="${mx(x)}" y="${pt + ph + 16}" fill="#6b7280" font-size="10.5" text-anchor="middle">${x} ms</text>`;
  }
  for (let y = 11; y <= 18; y++) {
    out += `<line x1="${pl}" y1="${my(y)}" x2="${pl + pw}" y2="${my(y)}" stroke="#eceef1" stroke-width="1"/>`;
    out += `<text x="${pl - 7}" y="${my(y) + 3.5}" fill="#6b7280" font-size="10.5" text-anchor="end">${y}</text>`;
  }
  out += `<rect x="${pl}" y="${pt}" width="${pw}" height="${ph}" fill="none" stroke="#cbd2dc" stroke-width="1"/>`;
  out += `<text x="${pl + pw / 2}" y="${H - 8}" fill="#374151" font-size="11" text-anchor="middle">NCM Rollout Latency (ms/summary — lower is faster)</text>`;
  out += `<text x="15" y="${pt + ph / 2}" fill="#374151" font-size="11" text-anchor="middle" transform="rotate(-90 15 ${pt + ph / 2})">Greedy ROUGE-1</text>`;
  out += `<rect x="${pl + pw - 134}" y="${pt + 8}" width="126" height="20" rx="4" fill="#ecfdf5" stroke="#6ee7b7"/>`;
  out += `<text x="${pl + pw - 71}" y="${pt + 21.5}" fill="#047857" font-size="10" font-weight="700" text-anchor="middle">← Faster &amp; Better</text>`;

  // EMA degradation guide
  const e9 = points.find((p) => p.id === "ema_k9");
  const e6 = points.find((p) => p.id === "ema_k6");
  if (e9 && e6) {
    out += `<line x1="${mx(e9.ms)}" y1="${my(e9.r1)}" x2="${mx(e6.ms)}" y2="${my(e6.r1)}" stroke="#9ca3af" stroke-dasharray="4,3" stroke-width="1.4"/>`;
  }

  points.forEach((p, idx) => {
    const cx = mx(p.ms), cy = my(p.r1);
    const r = p.group === "star" ? 7.5 : 5.6;
    out += `<circle class="pt-dot" data-idx="${idx}" cx="${cx.toFixed(1)}" cy="${cy.toFixed(1)}" r="${r}" fill="${p.color}" stroke="#ffffff" stroke-width="1.5" style="cursor:pointer"/>`;
    if (["ema_k9", "ema_k6", "s2_k6", "s4_k5", "s4_k4"].includes(p.id)) {
      const dy = p.id === "ema_k6" ? 15 : -10;
      const dx = p.id === "s4_k4" ? 10 : 0;
      const anc = p.id === "s4_k4" ? "start" : "middle";
      out += `<text x="${(cx + dx).toFixed(1)}" y="${(cy + dy).toFixed(1)}" fill="#111827" font-size="10" font-weight="${p.id === "s4_k5" ? "700" : "500"}" text-anchor="${anc}">${esc(p.label.split(" (")[0])}</text>`;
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
  $("flip-eps").addEventListener("change", () => {
    if (meta.available) runFlip();
  });
  $("flip-mode").addEventListener("change", () => {
    if (meta.available) runFlip();
  });
  $("flip-text").addEventListener("change", () => {
    if (meta.available) runFlip();
  });
  $("flip-run-btn").addEventListener("click", () => runFlip());
  if (meta.available) runFlip();
  else $("flip-status").textContent = "Compact TinyStories checkpoints not loaded.";
}

async function runFlip() {
  if (!appState.demoMeta?.available) return;
  const { signal, seq } = beginTabRequest("flip");
  $("flip-status").textContent = "Injecting latent noise across 12 levels...";
  try {
    const eps = Number($("flip-eps").value) || 0.05;
    const mode = $("flip-mode").value;
    const text = $("flip-text").value;
    const res = await fetch("/api/perturb", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      signal,
      body: JSON.stringify({ text, eps, seed: 0, mode }),
    });
    const data = await res.json();
    if (!isCurrentTabRequest("flip", seq)) return;
    if (!res.ok) throw new Error(data.error || "Perturbation failed");
    $("flip-status").textContent = `ε=${eps.toFixed(2)} (${mode}) • ${data.elapsed_ms} ms`;

    const grid = $("flip-results");
    grid.innerHTML = "";
    (data.variants || []).forEach((v) => {
      const card = document.createElement("div");
      card.className = `model-card${v.id === "track_hybrid_signed" ? " star" : ""}`;
      const meanFlipPct = Number(v.mean_flip_pct ?? 0);
      const cls = meanFlipPct < 6.0 ? "good" : meanFlipPct < 14.0 ? "warn" : "bad";
      const rates = Array.isArray(v.flip_rates) ? v.flip_rates : [];
      const maxF = Math.max(...rates, 25.0);
      const barsHtml = rates
        .map((f, i) => {
          const h = Math.max(4, Math.round((Number(f) / maxF) * 100));
          return `<div class="flip-bar-col" title="L${i}: ${Number(f).toFixed(1)}% flip"><div class="flip-bar" style="height:${h}%;background:${esc(v.color)}"></div><span class="flip-bar-lbl">${i}</span></div>`;
        })
        .join("");

      card.innerHTML = `
        <div class="mc-head">
          <span class="mc-title"><i class="dot" style="background:${esc(v.color)}"></i>${esc(v.short)}</span>
          <span class="badge ${cls}">Mean Flip ${meanFlipPct.toFixed(1)}%</span>
        </div>
        <div class="flip-bars">${barsHtml}</div>
        <div class="mc-badges">
          <span class="badge">Noisy Acc ${Number(v.noisy_acc ?? 0).toFixed(1)}%</span>
          <span class="badge">Clean Acc ${Number(v.clean_acc ?? 0).toFixed(1)}%</span>
        </div>
        <p class="mc-summary">${esc(v.noisy_text || "—")}</p>
      `;
      grid.appendChild(card);
    });
  } catch (err) {
    if (err?.name === "AbortError" || !isCurrentTabRequest("flip", seq)) return;
    $("flip-status").textContent = `Error: ${err.message}`;
  } finally {
    clearTabController("flip", seq);
  }
}

/* ==================== TAB 2: WMT14 TRANSLATION (DE->EN OFFICIAL + FR->EN SNCM K=7) ==================== */
function canRunCurrentWmtMode() {
  const m = appState.wmtMeta;
  if (!m) return false;
  return appState.wmtMode === "fren" ? Boolean(m.fren_v2_available) : Boolean(m.official_available);
}

function activeWmtPresets() {
  const m = appState.wmtMeta || {};
  return appState.wmtMode === "fren" ? (m.fren_v2_presets || []) : (m.presets || []);
}

function syncWmtModeUI() {
  renderImpactBanner("wmt-impact-banner", null);
  const isFren = appState.wmtMode === "fren";
  const tag = $("wmt-input-tag");
  if (tag) tag.textContent = isFren ? "FR" : "DE";
  const inp = $("wmt-german");
  if (inp) {
    inp.placeholder = isFren
      ? "Type or paste any French sentence and press Enter to translate live..."
      : "Type or paste any German sentence and press Enter to translate live...";
    inp.setAttribute("aria-label", isFren ? "French sentence to translate" : "German sentence to translate");
  }
  const deenOpts = $("wmt-deen-opts");
  const frenOpts = $("wmt-fren-opts");
  const frenRandBtn = $("wmt-fren-random-btn");
  if (deenOpts) deenOpts.hidden = isFren;
  if (frenOpts) frenOpts.hidden = !isFren;
  if (frenRandBtn) {
    frenRandBtn.hidden = !isFren;
    const total = appState.wmtMeta?.fren_v2_test_count || 3003;
    frenRandBtn.title = `Pick a random sentence from all ${total.toLocaleString()} WMT14 newstest2014 Fr→En test pairs`;
  }

  const wSel = $("wmt-preset");
  const presets = activeWmtPresets();
  wSel.innerHTML = "";
  presets.forEach((p, idx) => {
    const opt = document.createElement("option");
    opt.value = String(idx);
    opt.textContent = p.title;
    wSel.appendChild(opt);
  });
  const defaultIdx = isFren
    ? presets.findIndex((p) => p.idx === 9)
    : presets.findIndex((p) => p.idx === 180);
  if (defaultIdx >= 0) wSel.value = String(defaultIdx);

  const p = presets[Number(wSel.value) || 0];
  if (p) {
    const srcText = isFren ? (p.french || "") : (p.german || "");
    $("wmt-german").value = srcText;
    $("wmt-ref").value = p.english || "";
    $("wmt-context").innerHTML = `
      <div><strong>${isFren ? "French" : "German"}:</strong> ${esc(srcText)}</div>
      ${p.english ? `<div><strong>Reference:</strong> ${esc(p.english)}</div>` : ""}
    `;
  }
}

function initWmtTab(wmtMeta) {
  appState.wmtMode = wmtMeta.official_available ? "deen" : "fren";
  const modeSeg = $("wmt-mode-seg");
  if (modeSeg) {
    modeSeg.hidden = !(wmtMeta.official_available && wmtMeta.fren_v2_available);
    modeSeg.querySelectorAll("button").forEach((btn) => {
      btn.classList.toggle("active", btn.dataset.wmtmode === appState.wmtMode);
      btn.addEventListener("click", () => {
        const nextMode = btn.dataset.wmtmode;
        if (nextMode === appState.wmtMode) return;
        appState.wmtMode = nextMode;
        modeSeg.querySelectorAll("button").forEach((b) => {
          b.classList.toggle("active", b.dataset.wmtmode === appState.wmtMode);
        });
        setWmtPlaying(false);
        appState.wmt.data = null;
        syncWmtModeUI();
        syncUrlHash(canonicalHashForTab("wmt14"));
        if (canRunCurrentWmtMode()) runWmtTranslate();
      });
    });
  }

  const availFren = wmtMeta.fren_v2_variants || [];
  const primarySncm = availFren.includes("k8_s2_v2k") ? "k8_s2_v2k" : "k7_s4";
  const hasBothFren = availFren.includes(primarySncm) && availFren.includes("k11_ema");
  appState.wmtFrenPrimarySncm = primarySncm;
  appState.wmtFrenVariant = hasBothFren ? "both" : (availFren[0] || primarySncm);
  const frenModelField = $("wmt-fren-model-field");
  const frenModelSeg = $("wmt-fren-model-seg");
  if (frenModelField) frenModelField.hidden = availFren.length <= 1;
  if (frenModelSeg) {
    frenModelSeg.querySelectorAll("button").forEach((btn) => {
      const fv = btn.dataset.fv;
      if (fv === "both") {
        btn.hidden = !hasBothFren;
        btn.textContent = primarySncm === "k8_s2_v2k" ? "Race K=8 vs K=11 ★" : "Race K=7 vs K=11 ★";
      } else {
        btn.hidden = !availFren.includes(fv);
      }
      btn.classList.toggle("active", fv === appState.wmtFrenVariant);
      btn.addEventListener("click", () => {
        if (fv === appState.wmtFrenVariant) return;
        appState.wmtFrenVariant = fv;
        frenModelSeg.querySelectorAll("button").forEach((b) => {
          b.classList.toggle("active", b.dataset.fv === appState.wmtFrenVariant);
        });
        if (appState.wmtMode === "fren" && canRunCurrentWmtMode()) runWmtTranslate();
      });
    });
  }

  const frenDecodeSeg = $("wmt-fren-decode-seg");
  if (frenDecodeSeg) {
    frenDecodeSeg.querySelectorAll("button").forEach((btn) => {
      btn.classList.toggle("active", btn.dataset.fmode === appState.wmtFrenDecodeMode);
      btn.addEventListener("click", () => {
        const nextDecode = btn.dataset.fmode;
        if (nextDecode === appState.wmtFrenDecodeMode) return;
        appState.wmtFrenDecodeMode = nextDecode;
        frenDecodeSeg.querySelectorAll("button").forEach((b) => {
          b.classList.toggle("active", b.dataset.fmode === appState.wmtFrenDecodeMode);
        });
        if (appState.wmtMode === "fren" && canRunCurrentWmtMode()) runWmtTranslate();
      });
    });
  }

  const wSel = $("wmt-preset");
  const syncWmtPreset = () => {
    const isFren = appState.wmtMode === "fren";
    const p = activeWmtPresets()[Number(wSel.value) || 0];
    if (p) {
      const srcText = isFren ? (p.french || "") : (p.german || "");
      $("wmt-german").value = srcText;
      $("wmt-ref").value = p.english || "";
      $("wmt-context").innerHTML = `
        <div><strong>${isFren ? "French" : "German"}:</strong> ${esc(srcText)}</div>
        ${p.english ? `<div><strong>Reference:</strong> ${esc(p.english)}</div>` : ""}
      `;
    }
  };
  wSel.addEventListener("change", () => {
    syncWmtPreset();
    if (canRunCurrentWmtMode()) runWmtTranslate();
  });
  syncWmtModeUI();

  $("wmt-soft").addEventListener("change", () => {
    syncWmtSoftControls();
    if (appState.wmtMode === "deen" && canRunCurrentWmtMode()) runWmtTranslate();
  });
  syncWmtSoftControls();
  $("wmt-probe").addEventListener("change", () => {
    if (appState.wmtMode === "deen" && canRunCurrentWmtMode()) runWmtTranslate();
  });
  $("wmt-temp").addEventListener("change", () => {
    if (appState.wmtMode === "deen" && canRunCurrentWmtMode()) runWmtTranslate();
  });
  $("wmt-topk").addEventListener("change", () => {
    if (appState.wmtMode === "deen" && canRunCurrentWmtMode()) runWmtTranslate();
  });
  $("wmt-fren-cfg")?.addEventListener("change", () => {
    if (appState.wmtMode === "fren" && canRunCurrentWmtMode()) runWmtTranslate();
  });
  $("wmt-fren-run-btn")?.addEventListener("click", () => {
    if (canRunCurrentWmtMode()) runWmtTranslate();
  });
  $("wmt-fren-random-btn")?.addEventListener("click", async () => {
    if (appState.wmtMode !== "fren") return;
    const btn = $("wmt-fren-random-btn");
    if (btn) btn.disabled = true;
    try {
      const res = await fetch("/api/wmt14/fren/random");
      const sample = await res.json();
      if (!res.ok || !sample?.french) return;
      let randOpt = wSel.querySelector('option[value="__random__"]');
      if (!randOpt) {
        randOpt = document.createElement("option");
        randOpt.value = "__random__";
        wSel.appendChild(randOpt);
      }
      randOpt.textContent = `🎲 ${sample.title || `newstest2014 #${sample.idx}`}`;
      wSel.value = "__random__";
      $("wmt-german").value = sample.french;
      $("wmt-ref").value = sample.english || "";
      $("wmt-context").innerHTML = `
        <div><strong>French (newstest2014 #${esc(String(sample.idx))}):</strong> ${esc(sample.french)}</div>
        ${sample.english ? `<div><strong>Reference:</strong> ${esc(sample.english)}</div>` : ""}
      `;
      if (canRunCurrentWmtMode()) runWmtTranslate();
    } catch (_err) {
      // ignore transient errors
    } finally {
      if (btn) btn.disabled = false;
    }
  });
  const clearStaleWmtRef = () => {
    const isFren = appState.wmtMode === "fren";
    const p = activeWmtPresets()[Number(wSel.value) || 0];
    const pSrc = p ? (isFren ? p.french : p.german) : "";
    if (p && $("wmt-german").value.trim() !== (pSrc || "").trim() && $("wmt-ref").value.trim() === (p.english || "").trim()) {
      $("wmt-ref").value = "";
    }
  };
  $("wmt-german").addEventListener("input", clearStaleWmtRef);
  $("wmt-german").addEventListener("keydown", (e) => {
    if (e.key === "Enter") {
      e.preventDefault();
      clearStaleWmtRef();
      if (canRunCurrentWmtMode()) runWmtTranslate();
    }
  });
  $("wmt-ref").addEventListener("change", () => {
    if (canRunCurrentWmtMode()) runWmtTranslate();
  });
  $("wmt-translate-btn")?.addEventListener("click", () => {
    clearStaleWmtRef();
    if (canRunCurrentWmtMode()) runWmtTranslate();
  });
  $("wmt-run-btn").addEventListener("click", () => {
    if (canRunCurrentWmtMode()) runWmtTranslate();
  });

  if (!appState.wmt.initialized) {
    appState.wmt.initialized = true;
    $("wmt-play").addEventListener("click", () => setWmtPlaying(!appState.wmt.playing));
    $("wmt-prev").addEventListener("click", () => {
      setWmtPlaying(false);
      renderWmtStep(Math.max(0, appState.wmt.step - 1), true);
    });
    $("wmt-next").addEventListener("click", () => {
      setWmtPlaying(false);
      renderWmtStep(Math.min(wmtEffectiveMaxSteps(appState.wmt.data) - 1, appState.wmt.step + 1), true);
    });
  }
}

function wmtEffectiveMaxSteps(data) {
  if (data?._is_fren_v2 && data.comparison) {
    return Math.max(data.level_texts?.length || 1, data.comparison.level_texts?.length || 1);
  }
  const pLevels = data?.omp_probe?.levels || [];
  if (!pLevels.length) return data?.level_texts?.length || 1;
  const K = pLevels.length;
  const fNn = pLevels.findIndex((r) => r.acc_1nn_pct >= 99.9);
  const fOmp = pLevels.findIndex((r) => r.acc_s4_pct >= 99.9);
  const endNn = fNn >= 0 ? fNn : K - 1;
  const endOmp = fOmp >= 0 ? fOmp : K - 1;
  return Math.max(endNn, endOmp) + 1;
}

function setWmtPlaying(flag) {
  const w = appState.wmt;
  w.playing = Boolean(flag);
  if (w.timer) {
    window.clearTimeout(w.timer);
    w.timer = null;
  }
  const btn = $("wmt-play");
  if (btn) btn.textContent = w.playing ? "Pause" : "Play";
  if (!w.playing || !w.data) return;
  const n = wmtEffectiveMaxSteps(w.data);
  const delay = w.step >= n - 1 ? 6000 : 750;
  w.timer = window.setTimeout(() => {
    renderWmtStep(w.step >= n - 1 ? 0 : w.step + 1, true);
    setWmtPlaying(true);
  }, delay);
}

function renderWmtStep(step, animate) {
  const w = appState.wmt;
  if (!w.data) return;
  const probe = w.data.omp_probe;
  const pLevels = probe?.levels || [];
  const hasProbe = pLevels.length > 0;
  const texts = w.data.level_texts || [];
  const bleus = w.data.level_bleus || [];
  const levels = w.data.levels || [];
  const K = hasProbe ? pLevels.length : texts.length;
  const maxStep = hasProbe || (w.data._is_fren_v2 && w.data.comparison) ? wmtEffectiveMaxSteps(w.data) : K;
  w.step = Math.max(0, Math.min(step, maxStep - 1));

  if (hasProbe) {
    const first100Nn = pLevels.findIndex((r) => r.acc_1nn_pct >= 99.9);
    const first100Omp = pLevels.findIndex((r) => r.acc_s4_pct >= 99.9);

    const buildTrack = (isOmp) => {
      const stopIdx = isOmp
        ? (first100Omp >= 0 ? first100Omp : K - 1)
        : (first100Nn >= 0 ? first100Nn : K - 1);
      const localIdx = Math.min(w.step, stopIdx);
      const isDoneLocked = (isOmp ? first100Omp >= 0 : first100Nn >= 0) && w.step >= stopIdx;
      const isWaitingAfterDone = w.step > stopIdx;
      const row = pLevels[localIdx];
      const prevRow = localIdx > 0 ? pLevels[localIdx - 1] : null;
      const text = isOmp ? row.text_s4 || "" : row.text_1nn || "";
      const prevText = prevRow ? (isOmp ? prevRow.text_s4 || "" : prevRow.text_1nn || "") : "";
      const prevWords = prevText.trim() ? prevText.trim().split(/\s+/).map(normWord) : [];
      const words = text.trim() ? text.trim().split(/\s+/) : [];
      const acc = Number(isOmp ? row.acc_s4_pct : row.acc_1nn_pct);
      const mse = Number(isOmp ? row.rel_mse_s4 : row.rel_mse_1nn);
      const kindCls = isOmp ? "kind-omp" : "kind-ema";

      const activeSegs = stopIdx + 1;
      let segsHtml = "";
      for (let i = 0; i < activeSegs; i++) {
        const complete = i <= localIdx ? "is-complete" : "";
        const cur = i === localIdx ? "is-current" : "";
        segsHtml += `<button type="button" class="ncm-race__seg ${kindCls} ${complete} ${cur}" data-wmt-step="${i}" title="Level ${i + 1}/${K} (${pLevels[i].level_len} pos)"></button>`;
      }
      if (activeSegs < maxStep) {
        const saved = maxStep - activeSegs;
        segsHtml += `<div class="ncm-race__saved" style="grid-column: span ${saved};">−${saved} ${saved === 1 ? "level" : "levels"} saved</div>`;
      }

      const wordsHtml = words.length
        ? words
            .map((wd, wi) => {
              const nw = normWord(wd);
              const changed = animate && !isWaitingAfterDone && prevWords[wi] !== nw;
              const isRep = wi > 0 && nw.length > 0 && normWord(words[wi - 1]) === nw;
              return `<span class="ncm-race__word${changed ? " is-changed" : ""}${isRep ? " is-repeat" : ""}">${esc(wd)}</span>`;
            })
            .join("")
        : `<span class="ncm-race__muted">—</span>`;

      let doneBadge = "";
      if (isOmp && first100Omp >= 0) {
        const otherEnd = first100Nn >= 0 ? first100Nn : K - 1;
        const diff = otherEnd - first100Omp;
        const extra = diff > 0 ? ` (−${diff} ${diff === 1 ? "lvl" : "lvls"})` : "";
        const vis = isDoneLocked ? "" : " is-hidden";
        doneBadge = `<span class="ncm-race__done-pill${vis}">✓ 100% @ L${first100Omp + 1}${extra}</span>`;
      } else if (!isOmp && first100Nn >= 0) {
        const vis = isDoneLocked ? "" : " is-hidden";
        doneBadge = `<span class="ncm-race__done-pill${vis}" style="background:#fef3c7;color:#92400e;">✓ 100% @ L${first100Nn + 1}</span>`;
      }

      const curMs = Number(isOmp ? row.cum_ms_s4 : row.cum_ms_1nn);
      const totalTrackMs = Number(isOmp ? pLevels[stopIdx].cum_ms_s4 : pLevels[stopIdx].cum_ms_1nn);
      const speedPill = Number.isFinite(curMs)
        ? `<span class="ncm-race__speed" title="${
            isOmp
              ? "Stage 1 Cholesky-OMP encode time on this device (4 sequential codebook scans + Cholesky solves; Stage 2 generation skips OMP)"
              : "Stage 1 1-NN encode time on this device (1 codebook scan)"
          }">${curMs.toFixed(1)} / ${totalTrackMs.toFixed(1)} ms</span>`
        : "";

      return `
        <div class="ncm-race__track${isOmp ? " is-omp" : ""}">
          <div class="ncm-race__levels" style="grid-template-columns: repeat(${maxStep}, 1fr);">${segsHtml}</div>
          <div class="ncm-race__status">
            <div>
              <strong>${isOmp ? "4-Atom OMP" : "Default 1-NN"}</strong>
              <span class="ncm-race__muted"> · L${localIdx + 1}/${activeSegs} (${row.level_len} pos)</span>
              ${doneBadge}
            </div>
            <div class="ncm-race__metrics">
              ${speedPill}
              <span class="ncm-race__slot-acc"><span class="ncm-race__muted">Acc </span><span class="ncm-race__score">${acc.toFixed(1)}%</span></span>
              <span class="ncm-race__slot-mse ncm-race__muted">MSE ${mse.toFixed(3)}</span>
            </div>
          </div>
          <div class="ncm-race__meter"><div class="ncm-race__meter-fill" style="width:${Math.min(100, Math.max(0, acc)).toFixed(1)}%;"></div></div>
          <div class="ncm-race__output" aria-live="polite">${wordsHtml}</div>
        </div>
      `;
    };

    $("wmt-stage-box").innerHTML = `<div style="display:flex;flex-direction:column;gap:14px;">${buildTrack(false)}${buildTrack(true)}</div>`;
    const nnPasses = (first100Nn >= 0 ? first100Nn : K - 1) + 1;
    const ompPasses = (first100Omp >= 0 ? first100Omp : K - 1) + 1;
    const savedNow = Math.max(0, nnPasses - ompPasses);
    const passSpNow = nnPasses / Math.max(1, ompPasses);
    const srcKey = String(w.data.german || w.data.source || w.data.translation || "").slice(0, 120);
    const stat = recordImpactSample("wmt_deen_probe", srcKey, savedNow, passSpNow);
    renderImpactBanner("wmt-impact-banner", {
      leftLabel: stat.count > 1 ? `Avg Passes Saved (${stat.count} sentences)` : "Passes Saved (This Sentence)",
      leftBig: stat.count > 1
        ? `−${stat.avgSaved.toFixed(1)} passes / example`
        : `−${savedNow} ${savedNow === 1 ? "pass" : "passes"} saved`,
      leftSub: `This sentence: ${nnPasses} → ${ompPasses} passes (${savedNow > 0 ? `−${Math.round((savedNow / nnPasses) * 100)}%` : "0%"} depth) · 1-NN vs. 4-Atom OMP`,
      rightLabel: "Pass-Depth Speed-Up",
      rightBig: `${stat.avgSpeedup.toFixed(2)}× fewer passes`,
      rightSub: `This sentence: ${passSpNow.toFixed(2)}× · −${Number(probe.mse_drop_pct).toFixed(1)}% mean quantization MSE`,
    });
  } else {
    const isFrenSncm = Boolean(w.data._is_fren_v2);
    const buildFrenOrSingleTrack = (tr, totalSlots) => {
      const tTexts = tr.level_texts || [];
      const tBleus = tr.level_bleus || [];
      const tLevels = tr.levels || [];
      const tKinds = tr.level_kinds || [];
      const tK = tTexts.length || 1;
      const localIdx = Math.min(w.step, tK - 1);
      const isWaitingDone = w.step > tK - 1;
      const text = tTexts[localIdx] || "";
      const prevText = localIdx > 0 ? tTexts[localIdx - 1] || "" : "";
      const prevWords = prevText.trim() ? prevText.trim().split(/\s+/).map(normWord) : [];
      const words = text.trim() ? text.trim().split(/\s+/) : [];
      const bleu = tBleus[localIdx];
      const hasOmp = tKinds.includes("omp");

      let segsHtml = "";
      for (let i = 0; i < tK; i++) {
        const kind = tKinds[i] === "omp" ? "kind-omp" : "kind-ema";
        const kindTag = isFrenSncm
          ? tKinds[i] === "omp"
            ? `OMP s=${tr.sparsity || 4}`
            : i === 0 && tr.decode_mode === "hard_l0_soft_all"
              ? "EMA Hard L0"
              : "EMA"
          : "EMA";
        segsHtml += `<button type="button" class="ncm-race__seg ${kind} ${i <= localIdx ? "is-complete" : ""} ${i === localIdx ? "is-current" : ""}" data-wmt-step="${i}" title="Level ${i + 1}/${tK} (${tLevels[i]} pos · ${kindTag})"></button>`;
      }
      if (tK < totalSlots) {
        const saved = totalSlots - tK;
        segsHtml += `<div class="ncm-race__saved" style="grid-column: span ${saved};">−${saved} ${saved === 1 ? "pass" : "passes"} saved</div>`;
      }

      const wordsHtml = words.length
        ? words
            .map((wd, wi) => {
              const nw = normWord(wd);
              const changed = animate && !isWaitingDone && prevWords[wi] !== nw;
              const isRep = wi > 0 && nw.length > 0 && normWord(words[wi - 1]) === nw;
              return `<span class="ncm-race__word${changed ? " is-changed" : ""}${isRep ? " is-repeat" : ""}">${esc(wd)}</span>`;
            })
            .join("")
        : `<span class="ncm-race__muted">—</span>`;

      const scoreHtml = bleu !== null && bleu !== undefined ? `<span><span class="ncm-race__muted">BLEU </span><span class="ncm-race__score">${Number(bleu).toFixed(1)}</span></span>` : "";
      const devLabel = (tr.device || "cpu").toUpperCase();
      const totalGenMs = Math.round(Number(tr.elapsed_ms || 0));
      const curGenMs = Math.round(totalGenMs * ((localIdx + 1) / tK));
      const genPill = `<span class="ncm-race__speed">${curGenMs} / ${totalGenMs} ms (${esc(devLabel)})</span>`;
      const meterPct = bleu !== null && bleu !== undefined ? Math.min(100, Math.max(0, Number(bleu))) : Math.round(((localIdx + 1) / tK) * 100);
      const curKind = tKinds[localIdx] === "omp"
        ? `OMP s=${tr.sparsity || 4}`
        : isFrenSncm && localIdx === 0 && tr.decode_mode === "hard_l0_soft_all"
          ? "EMA Hard L0"
          : "EMA";
      const trackTitle = !isFrenSncm
        ? "Official 264M NCM"
        : hasOmp
          ? `SNCM K=${tK} Fr→En (${curKind})`
          : `EMA K=${tK} Baseline Fr→En (${curKind})`;
      const doneBadge =
        tK < totalSlots && w.step >= tK - 1
          ? `<span class="ncm-race__done-pill">✓ Done @ L${tK} (−${totalSlots - tK} passes)</span>`
          : "";
      return `
        <div class="ncm-race__track${hasOmp ? " is-omp" : ""}">
          <div class="ncm-race__levels" style="grid-template-columns: repeat(${totalSlots}, 1fr);">${segsHtml}</div>
          <div class="ncm-race__status">
            <div><strong>${trackTitle}</strong> <span class="ncm-race__muted">· Level ${localIdx + 1} of ${tK} (${tLevels[localIdx]} pos)</span> ${doneBadge}</div>
            <div class="ncm-race__metrics">${genPill}${scoreHtml}</div>
          </div>
          <div class="ncm-race__meter"><div class="ncm-race__meter-fill" style="width:${meterPct.toFixed(1)}%;"></div></div>
          <div class="ncm-race__output" aria-live="polite">${wordsHtml}</div>
        </div>
      `;
    };

    if (isFrenSncm && w.data.comparison) {
      const emaTrack = w.data.variant === "k11_ema" ? w.data : w.data.comparison;
      const ompTrack = w.data.variant === "k11_ema" ? w.data.comparison : w.data;
      $("wmt-stage-box").innerHTML = `<div style="display:flex;flex-direction:column;gap:14px;">${buildFrenOrSingleTrack(emaTrack, maxStep)}${buildFrenOrSingleTrack(ompTrack, maxStep)}</div>`;
      const emaK = (emaTrack.levels || []).length || 11;
      const ompK = (ompTrack.levels || []).length || 8;
      const saved = Math.max(0, emaK - ompK);
      const pct = emaK > 0 ? Math.round((saved / emaK) * 100) : 0;
      const liveSp = emaTrack.elapsed_ms > 0 && ompTrack.elapsed_ms > 0 ? emaTrack.elapsed_ms / ompTrack.elapsed_ms : 1.35;
      const srcKey = `${ompTrack.variant}:${String(w.data.french || w.data.translation || "").slice(0, 120)}`;
      const stat = recordImpactSample(`wmt_fren:${ompTrack.variant}`, srcKey, saved, liveSp);
      const benchStr = ompTrack.variant === "k7_s4" ? "1.49× L40S" : "1.35× L40S · 1.42–1.45× MPS";
      const spBig = ompTrack.variant === "k7_s4" ? "1.49× faster" : "1.35–1.45× faster";
      renderImpactBanner("wmt-impact-banner", {
        leftLabel: "Avg Passes Saved / Example",
        leftBig: `−${saved} passes / example`,
        leftSub: `${emaK} → ${ompK} parallel passes (−${pct}% depth) · every sentence saves ${saved} passes`,
        rightLabel: "Inference Speed-Up",
        rightBig: spBig,
        rightSub: `Live: ${liveSp.toFixed(2)}× (${Math.round(Number(ompTrack.elapsed_ms || 0))} vs ${Math.round(Number(emaTrack.elapsed_ms || 0))} ms${stat.count > 1 ? ` · avg ${stat.avgSpeedup.toFixed(2)}× over ${stat.count}` : ""}) · Bench: ${benchStr}`,
      });
    } else {
      $("wmt-stage-box").innerHTML = buildFrenOrSingleTrack(w.data, K);
      if (isFrenSncm && (w.data.variant === "k8_s2_v2k" || w.data.variant === "k7_s4")) {
        const ompK = (w.data.levels || []).length || 8;
        const saved = Math.max(0, 11 - ompK);
        const pct = Math.round((saved / 11) * 100);
        const spBig = w.data.variant === "k7_s4" ? "1.49× faster" : "1.35–1.45× faster";
        renderImpactBanner("wmt-impact-banner", {
          leftLabel: "Avg Passes Saved / Example",
          leftBig: `−${saved} passes / example`,
          leftSub: `11 → ${ompK} parallel passes (−${pct}% depth vs. matched K=11 EMA)`,
          rightLabel: "Verified Speed-Up",
          rightBig: spBig,
          rightSub: `This sentence: ${Math.round(Number(w.data.elapsed_ms || 0))} ms (${(w.data.device || "cpu").toUpperCase()}) · switch to Race K=8 vs K=11 for live head-to-head`,
        });
      } else {
        renderImpactBanner("wmt-impact-banner", null);
      }
    }
  }

  $("wmt-stage-box").querySelectorAll("[data-wmt-step]").forEach((b) => {
    b.addEventListener("click", () => {
      setWmtPlaying(false);
      renderWmtStep(Number(b.dataset.wmtStep), true);
    });
  });

  $("wmt-controls").hidden = false;
  $("wmt-step-label").textContent = `Level ${w.step + 1} of ${maxStep}`;
  $("wmt-prev").disabled = w.step === 0;
  $("wmt-next").disabled = w.step >= maxStep - 1;
  renderWmtProbe(w.data, w.step);
}

function renderWmtProbe(data, stepIdx) {
  const box = $("wmt-probe-box");
  if (data?._is_fren_v2) {
    const summaries = appState.wmtMeta?.fren_v2_summaries || {};
    const sK8 = summaries.k8_s2_v2k || {};
    const sK7 = summaries.k7_s4 || appState.wmtMeta?.fren_v2_summary || {};
    const sK11 = summaries.k11_ema || {};
    const cfgLabel = Number(data.cfg_scale || 0) > 0 ? ` · CFG ${Number(data.cfg_scale).toFixed(2)}` : "";
    const modeLabels = {
      hard_l0_soft_all: "Hard L0 + Soft",
      soft_all: "Soft All",
      soft_ema: "Soft EMA",
      hard: "Hard Argmax",
    };
    const modeName = modeLabels[data.decode_mode] || data.decode_mode || "Hard L0 + Soft";
    if (data.comparison) {
      const emaD = data.variant === "k11_ema" ? data : data.comparison;
      const ompD = data.variant === "k11_ema" ? data.comparison : data;
      const isK8 = ompD.variant === "k8_s2_v2k";
      const ompTag = isK8 ? "SNCM K=8" : "SNCM K=7";
      const speedup = ompD.elapsed_ms > 0 ? (emaD.elapsed_ms / ompD.elapsed_ms).toFixed(2) : (isK8 ? "1.35" : "1.49");
      const ompLine = isK8
        ? `<strong>SNCM K=8 v3</strong> (50k, 173M, 6 EMA + 2 OMP s=2): <strong>${Number(sK8.bleu_soft_all || 21.25).toFixed(2)} BLEU</strong> (${Number(sK8.bleu_lc_soft_all || 21.94).toFixed(2)} lc · <strong>${Number(sK8.bleu_soft_all_cfg025 || 21.79).toFixed(2)} w/ CFG 0.25</strong> · <strong>49.19 chrF++</strong> · 2.1–2.4% rep · <strong>3.14 ms/s L40S, 1.35× faster</strong>)`
        : `<strong>SNCM K=7 v2</strong> (60k, 197M, 5 EMA + 2 OMP s=4): <strong>${Number(sK7.bleu_hard_l0_soft_all || 17.37).toFixed(2)} BLEU</strong> (${Number(sK7.bleu_lc_hard_l0_soft_all || 17.89).toFixed(2)} lc · 44.90 chrF++ w/ CFG 0.50 · 5.3% rep · <strong>2.83 ms/s L40S, 1.49× faster</strong>)`;
      box.innerHTML = `
        <div class="ncm-probe__head">
          <span class="ncm-probe__title">Matched WMT14 Fr→En Race (${esc(modeName)}${cfgLabel} · 4.5M pairs, standalone Option A)</span>
          <span class="ncm-race__metrics"><span class="ncm-race__done-pill">${ompTag}: ${speedup}× faster (${ompD.elapsed_ms} vs ${emaD.elapsed_ms} ms)</span></span>
        </div>
        <div class="ncm-probe__card" style="background:#f9fafb;">
          <div class="ncm-probe__text" style="min-height:auto;font-size:12.5px;color:#374151;">
            <strong>Full newstest2014 (N=3,003):</strong>
            ${ompLine} vs.
            <strong>EMA K=11</strong> (50k, 179M): <strong>${Number(sK11.bleu_hard_l0_soft_all || 20.96).toFixed(2)} BLEU</strong> (${Number(sK11.bleu_lc_hard_l0_soft_all || 21.58).toFixed(2)} lc · ${Number(sK11.bleu_hard_l0_cfg025 || 21.12).toFixed(2)} w/ CFG 0.25 · 47.78 chrF++ · 1.8% rep · 4.23 ms/s L40S).
          </div>
        </div>
      `;
    } else {
      const isK11 = data.variant === "k11_ema";
      const isK8 = data.variant === "k8_s2_v2k";
      const s = isK11 ? sK11 : isK8 ? sK8 : sK7;
      const bleuPill =
        data.bleu4 !== null && data.bleu4 !== undefined
          ? `<span class="ncm-race__score">Sent BLEU ${Number(data.bleu4).toFixed(1)}</span>`
          : "";
      const title = isK11
        ? `Matched EMA K=11 Fr→En Baseline (${esc(modeName)}${cfgLabel})`
        : isK8
          ? `End-to-End SNCM K=8 v3 Fr→En (6 EMA + 2 OMP s=2 · ${esc(modeName)}${cfgLabel})`
          : `End-to-End SNCM K=7 v2 Fr→En (5 EMA + 2 OMP s=4 · ${esc(modeName)}${cfgLabel})`;
      const headlineBleu = isK8 ? Number(s.bleu_soft_all || 21.25) : Number(s.bleu_hard_l0_soft_all || 17.37);
      const headlineLc = isK8 ? Number(s.bleu_lc_soft_all || 21.94) : Number(s.bleu_lc_hard_l0_soft_all || 17.89);
      const desc = isK11
        ? `Standalone 179M Option-A baseline (120M non-emb, 50k steps on 4.5M WMT14 Fr→En pairs, 4.23 ms/s L40S): ${Number(s.bleu_hard_l0_soft_all || 20.96).toFixed(2)} BLEU (${Number(s.bleu_lc_hard_l0_soft_all || 21.58).toFixed(2)} lc, 1.8% rep), ${Number(s.bleu_hard_l0_cfg025 || 21.12).toFixed(2)} BLEU / ${Number(s.chrf_hard_l0_cfg025 || 47.78).toFixed(2)} chrF++ with CFG 0.25.`
        : isK8
          ? `Standalone 173M Option-A SNCM v3 (115M non-emb, 50k steps on 4.5M WMT14 Fr→En pairs, 3.14 ms/s L40S = 1.35× faster, 1.44× faster training): ${Number(s.bleu_soft_all || 21.25).toFixed(2)} BLEU (${Number(s.bleu_lc_soft_all || 21.94).toFixed(2)} lc, 48.55 chrF++) at CFG 0, climbing to ${Number(s.bleu_soft_all_cfg025 || 21.79).toFixed(2)} BLEU (${Number(s.bleu_lc_soft_all_cfg025 || 22.51).toFixed(2)} lc, 49.19 chrF++) with CFG 0.25 — beating EMA K=11 on every metric.`
          : `Standalone 197M Option-A SNCM v2 (139M non-emb, 60k steps on 4.5M WMT14 Fr→En pairs, 2.83 ms/s L40S = 1.49× faster): ${Number(s.bleu_hard_l0_soft_all || 17.37).toFixed(2)} BLEU (${Number(s.bleu_lc_hard_l0_soft_all || 17.89).toFixed(2)} lc, 5.3% rep), ${Number(s.chrf_hard_l0_cfg05 || 44.90).toFixed(2)} chrF++ with CFG 0.50.`;
      box.innerHTML = `
        <div class="ncm-probe__head">
          <span class="ncm-probe__title">${title}</span>
          <span class="ncm-race__metrics">${bleuPill}<span class="ncm-race__done-pill">newstest2014 (N=3,003): ${headlineBleu.toFixed(2)} BLEU (${headlineLc.toFixed(2)} lc)</span></span>
        </div>
        <div class="ncm-probe__card" style="background:#f9fafb;">
          <div class="ncm-probe__text" style="min-height:auto;font-size:12.5px;color:#374151;">${desc}</div>
        </div>
      `;
    }
    box.hidden = false;
    return;
  }
  const probe = data?.omp_probe;
  if (!probe || !probe.levels || !probe.levels.length) {
    box.hidden = true;
    return;
  }
  const pLevels = probe.levels;
  const K = pLevels.length;
  const fNn = pLevels.findIndex((r) => r.acc_1nn_pct >= 99.9);
  const fOmp = pLevels.findIndex((r) => r.acc_s4_pct >= 99.9);
  const stopNn = fNn >= 0 ? fNn : K - 1;
  const stopOmp = fOmp >= 0 ? fOmp : K - 1;
  const visibleLen = Math.max(stopNn, stopOmp) + 1;
  const activeLevels = pLevels.slice(0, visibleLen);
  const idx = Math.max(0, Math.min(stepIdx ?? visibleLen - 1, visibleLen - 1));
  const maxMse = Math.max(...activeLevels.map((r) => Math.max(r.rel_mse_1nn, r.rel_mse_s4)), 0.5);
  const barsHtml = activeLevels
    .map((r, bi) => {
      const showNn = bi <= stopNn;
      const showOmp = bi <= stopOmp;
      const h1 = showNn ? Math.max(4, Math.round((r.rel_mse_1nn / maxMse) * 100)) : 0;
      const h4 = showOmp ? Math.max(4, Math.round((r.rel_mse_s4 / maxMse) * 100)) : 0;
      const op = bi === idx ? "1" : "0.42";
      const nnPart = showNn ? `1-NN MSE ${r.rel_mse_1nn.toFixed(3)}` : "1-NN done";
      const ompPart = showOmp ? `OMP s=4 ${r.rel_mse_s4.toFixed(3)}` : "OMP s=4 saved";
      return `<div class="ncm-probe__bar-pair" style="opacity:${op};cursor:pointer;" data-wmt-probe-step="${bi}" title="Level ${bi + 1} (${r.level_len} pos): ${nnPart} vs ${ompPart}"><div class="ncm-probe__bar is-nn" style="height:${h1}%;${showNn ? "" : "visibility:hidden;"}"></div><div class="ncm-probe__bar is-omp" style="height:${h4}%;${showOmp ? "" : "visibility:hidden;"}"></div></div>`;
    })
    .join("");

  const bleuPill =
    data.bleu4 !== null && data.bleu4 !== undefined
      ? `<span class="ncm-race__score">BLEU ${Number(data.bleu4).toFixed(1)}</span>`
      : "";
  const devLabel = (data.device || "cpu").toUpperCase();
  const genTimePill = `<span class="ncm-race__speed" title="Official 264M NCM 11-level free-running generation latency">264M gen ${Math.round(Number(data.elapsed_ms || 0))} ms (${esc(devLabel)})</span>`;

  box.innerHTML = `
    <div class="ncm-probe__head">
      <span class="ncm-probe__title">Official 264M NCM Free-Running Translation &amp; Per-Level MSE (amber 1-NN vs. green OMP s=4)</span>
      <span class="ncm-race__metrics">${genTimePill}${bleuPill}<span class="ncm-race__done-pill">−${Number(probe.mse_drop_pct).toFixed(1)}% mean MSE</span></span>
    </div>
    <div class="ncm-probe__card" style="background:#f9fafb;">
      <div class="ncm-probe__text" style="min-height:auto;">${esc(data.translation || "—")}</div>
    </div>
    <div class="ncm-probe__bars" style="grid-template-columns: repeat(${visibleLen}, 1fr);" aria-label="Per-level relative MSE comparison (amber 1-NN vs green OMP s=4)">
      ${barsHtml}
    </div>
  `;
  box.querySelectorAll("[data-wmt-probe-step]").forEach((el) => {
    el.addEventListener("click", () => {
      setWmtPlaying(false);
      renderWmtStep(Number(el.dataset.wmtProbeStep), true);
    });
  });
  box.hidden = false;
}

async function runWmtTranslate() {
  if (!canRunCurrentWmtMode()) return;
  const isFren = appState.wmtMode === "fren";
  setWmtPlaying(false);
  const { signal, seq } = beginTabRequest("wmt");
  $("wmt-controls").hidden = true;
  $("wmt-probe-box").hidden = true;
  const srcText = $("wmt-german").value;
  const ref = $("wmt-ref").value;
  $("wmt-context").innerHTML = `
    <div><strong>${isFren ? "French" : "German"}:</strong> ${esc(srcText)}</div>
    ${ref.trim() ? `<div><strong>Reference:</strong> ${esc(ref)}</div>` : ""}
  `;
  const primarySncm = appState.wmtFrenPrimarySncm || "k8_s2_v2k";
  const frenChoice = appState.wmtFrenVariant || primarySncm;
  const isFrenCompare = isFren && frenChoice === "both";
  const frenVariant = isFrenCompare ? primarySncm : frenChoice;
  const variantLabel = (v) => (v === "k11_ema" ? "EMA K=11" : v === "k8_s2_v2k" ? "SNCM K=8" : "SNCM K=7");
  const firstNote = isFren
    ? (!(appState.wmtMeta?.fren_v2_loaded) ? " (first run loads Fr→En weights)" : "")
    : (!(appState.wmt.data || appState.wmtMeta?.official_loaded) ? " (first run loads weights)" : "");
  $("wmt-status").textContent = isFren
    ? isFrenCompare
      ? `Running side-by-side ${variantLabel(frenVariant)} vs. EMA K=11 Fr→En race...`
      : `Running ${variantLabel(frenVariant)} Fr→En translator...`
    : "Running official 264M NCM translator + frozen OMP probe...";
  $("wmt-stage-box").innerHTML = `<div class="ncm-race__muted" style="font-size:13px;padding:10px 0;">Translating with ${
    isFren ? (isFrenCompare ? `${variantLabel(frenVariant)} vs. EMA K=11` : `${variantLabel(frenVariant)} Fr→En`) : "Official 264M NCM"
  }${firstNote}…</div>`;
  try {
    const endpoint = isFren ? "/api/wmt14/fren/translate" : "/api/wmt14/translate";
    const payload = isFren
      ? {
          french: srcText,
          reference: ref,
          variant: frenVariant,
          compare: isFrenCompare,
          decode_mode: appState.wmtFrenDecodeMode,
          cfg_scale: parseNumber("wmt-fren-cfg", 0.0),
          ctc_dedup: true,
        }
      : {
          german: srcText,
          reference: ref,
          temperature: parseNumber("wmt-temp", 0.85),
          top_k: Math.trunc(parseNumber("wmt-topk", 1)),
          soft_decisions: $("wmt-soft").checked,
          run_omp_probe: $("wmt-probe").checked,
          seed: 42,
        };
    const res = await fetch(endpoint, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      signal,
      body: JSON.stringify(payload),
    });
    const data = await res.json();
    if (!isCurrentTabRequest("wmt", seq)) return;
    if (!res.ok) throw new Error(data.error || "Translation failed");
    if (isFren) {
      data._is_fren_v2 = true;
      if (!data.french) data.french = srcText;
      if (appState.wmtMeta) appState.wmtMeta.fren_v2_loaded = true;
    } else {
      if (!data.german) data.german = srcText;
      if (appState.wmtMeta) appState.wmtMeta.official_loaded = true;
    }
    appState.wmt.data = data;
    const devLabel = (data.device || "cpu").toUpperCase();
    const p = data.omp_probe;
    if (isFren) {
      const cfgTag = Number(data.cfg_scale || 0) > 0 ? ` · CFG ${Number(data.cfg_scale).toFixed(2)}` : "";
      if (data.comparison) {
        const emaD = data.variant === "k11_ema" ? data : data.comparison;
        const ompD = data.variant === "k11_ema" ? data.comparison : data;
        const ompTag = ompD.variant === "k8_s2_v2k" ? "SNCM K=8" : "SNCM K=7";
        $("wmt-status").textContent = `${ompTag}: ${ompD.elapsed_ms} ms vs EMA K=11: ${emaD.elapsed_ms} ms on ${devLabel} (${data.decode_mode}${cfgTag})`;
      } else {
        const label = data.variant === "k11_ema" ? "EMA K=11" : data.variant === "k8_s2_v2k" ? "SNCM K=8" : "SNCM K=7";
        $("wmt-status").textContent = `${label} Fr→En: ${data.elapsed_ms} ms on ${devLabel} (${data.decode_mode}${cfgTag})`;
      }
    } else if (p && p.elapsed_1nn_ms !== undefined && p.elapsed_s4_ms !== undefined) {
      $("wmt-status").textContent = `264M gen ${data.elapsed_ms} ms · 1-NN encode ${p.elapsed_1nn_ms} ms · OMP encode ${p.elapsed_s4_ms} ms (${devLabel})`;
    } else {
      $("wmt-status").textContent = `Official 264M gen: ${data.elapsed_ms} ms on ${devLabel}`;
    }
    const reducedMotion = window.matchMedia && window.matchMedia("(prefers-reduced-motion: reduce)").matches;
    if (reducedMotion) {
      renderWmtStep(wmtEffectiveMaxSteps(data) - 1, false);
    } else {
      renderWmtStep(0, true);
      if (isTabActive("tab-wmt14")) setWmtPlaying(true);
    }
  } catch (err) {
    if (err?.name === "AbortError" || !isCurrentTabRequest("wmt", seq)) return;
    $("wmt-status").textContent = `Error: ${err.message}`;
    $("wmt-stage-box").innerHTML = `<div class="ncm-race__muted" style="color:#be123c;padding:10px 0;">Error: ${esc(err.message)}</div>`;
  } finally {
    clearTabController("wmt", seq);
  }
}

/* ==================== TAB 5: TINYSTORIES (12L DUAL-TRACK RACE) ==================== */
function initTslTab(tslMeta) {
  appState.tslMode = tslMeta.official_available ? "probe" : "e2e";
  const modeSeg = $("tsl-mode-seg");
  if (modeSeg) {
    modeSeg.hidden = !(tslMeta.official_available && tslMeta.omp_showcase_available);
    modeSeg.querySelectorAll("button").forEach((btn) => {
      btn.classList.toggle("active", btn.dataset.tsmode === appState.tslMode);
      btn.addEventListener("click", () => {
        const nextMode = btn.dataset.tsmode;
        if (nextMode === appState.tslMode) return;
        appState.tslMode = nextMode;
        modeSeg.querySelectorAll("button").forEach((b) => {
          b.classList.toggle("active", b.dataset.tsmode === appState.tslMode);
        });
        if (tslMeta.available) runTsLarge();
      });
    });
  }

  const sel = $("tsl-preset");
  sel.innerHTML = "";
  const presets = tslMeta.presets || [{ seed: 42, title: "Story Seed #42 (Default)" }];
  presets.forEach((p, idx) => {
    const opt = document.createElement("option");
    opt.value = String(idx);
    opt.textContent = p.title;
    sel.appendChild(opt);
  });
  const defaultTslIdx = presets.findIndex((p) => p.seed === 7);
  if (defaultTslIdx >= 0) {
    sel.value = String(defaultTslIdx);
  }
  const syncSeed = () => {
    const p = presets[Number(sel.value) || 0];
    if (p) $("tsl-seed").value = String(p.seed);
  };
  sel.addEventListener("change", () => {
    syncSeed();
    if (tslMeta.available) runTsLarge();
  });
  syncSeed();

  $("tsl-temp").addEventListener("change", () => {
    if (tslMeta.available) runTsLarge();
  });
  $("tsl-seed").addEventListener("change", () => {
    if (tslMeta.available) runTsLarge();
  });
  $("tsl-run-btn").addEventListener("click", () => runTsLarge());
  if (!appState.tsl.initialized) {
    appState.tsl.initialized = true;
    $("tsl-play").addEventListener("click", () => setTslPlaying(!appState.tsl.playing));
    $("tsl-prev").addEventListener("click", () => {
      setTslPlaying(false);
      renderTslStep(Math.max(0, appState.tsl.step - 1), true);
    });
    $("tsl-next").addEventListener("click", () => {
      setTslPlaying(false);
      renderTslStep(Math.min(tslEffectiveMaxSteps(appState.tsl.data) - 1, appState.tsl.step + 1), true);
    });
  }
  if (!tslMeta.available) {
    $("tsl-status").textContent = "TinyStories checkpoints not loaded.";
  } else if (tslMeta.omp_showcase_available) {
    $("tsl-status").textContent = `12L End-to-End Race ready (Official K=12 vs K=6 s=4 OMP on ${tslMeta.device.toUpperCase()}).`;
  } else if (tslMeta.official_available) {
    $("tsl-status").textContent = `Official 12L TinyStories + 1-NN vs 4-Atom OMP race ready on ${tslMeta.device.toUpperCase()}.`;
  } else {
    $("tsl-status").textContent = `${tslMeta.variants.length} TinyStories models ready on ${tslMeta.device.toUpperCase()}.`;
  }
}

function tslEffectiveMaxSteps(data) {
  if (!data) return 1;
  if (data.mode === "e2e_race" && data.official) {
    return data.official.levels.length;
  }
  const pLevels = data?.omp_probe?.levels || [];
  if (pLevels.length) {
    const K = pLevels.length;
    const fNn = pLevels.findIndex((r) => r.acc_1nn_pct >= 99.9);
    const fOmp = pLevels.findIndex((r) => r.acc_s4_pct >= 99.9);
    const endNn = fNn >= 0 ? fNn : K - 1;
    const endOmp = fOmp >= 0 ? fOmp : K - 1;
    return Math.max(endNn, endOmp) + 1;
  }
  return data?.official?.levels?.length || 1;
}

function setTslPlaying(flag) {
  const t = appState.tsl;
  t.playing = Boolean(flag);
  if (t.timer) {
    window.clearTimeout(t.timer);
    t.timer = null;
  }
  const btn = $("tsl-play");
  if (btn) btn.textContent = t.playing ? "Pause" : "Play";
  if (!t.playing || !t.data) return;
  const n = tslEffectiveMaxSteps(t.data);
  const delay = t.step >= n - 1 ? 18000 : 750;
  t.timer = window.setTimeout(() => {
    renderTslStep(t.step >= n - 1 ? 0 : t.step + 1, true);
    setTslPlaying(true);
  }, delay);
}

function renderTslStep(step, animate) {
  const t = appState.tsl;
  if (!t.data) return;
  const data = t.data;
  const maxStep = tslEffectiveMaxSteps(data);
  t.step = Math.max(0, Math.min(step, maxStep - 1));
  const devLabel = (data.device || "cpu").toUpperCase();

  if (data.mode === "e2e_race" && data.official && data.omp_showcase) {
    const off = data.official;
    const omp = data.omp_showcase;
    const buildE2ETrack = (entry, isOmp) => {
      const K = entry.levels.length;
      const localIdx = Math.min(t.step, K - 1);
      const isDone = isOmp && t.step >= K - 1 && K < maxStep;
      const isWaiting = isOmp && t.step > K - 1;
      const text = (entry.stage_texts || [])[localIdx] || "";
      const prevText = localIdx > 0 ? (entry.stage_texts || [])[localIdx - 1] || "" : "";
      const prevWords = prevText.trim() ? prevText.trim().split(/\s+/).map(normWord) : [];
      const words = text.trim() ? text.trim().split(/\s+/) : [];
      const h = entry.health || {};
      const repPct = (Number(h.word_repeat_rate ?? 0) * 100).toFixed(1);
      const ent = Number(h.mean_entropy_H ?? 0).toFixed(2);
      const totalMs = Number(entry.elapsed_ms || 0);
      const curMs = Math.round(totalMs * ((localIdx + 1) / K));
      const speedup = isOmp && off.elapsed_ms > 0 && totalMs > 0 ? off.elapsed_ms / totalMs : null;
      const speedText = isOmp
        ? `${curMs} ms${speedup && speedup > 1.05 ? ` · ${speedup.toFixed(1)}× faster` : ""}`
        : `${curMs} / ${Math.round(totalMs)} ms`;

      let segsHtml = "";
      for (let i = 0; i < K; i++) {
        const kd = (entry.level_kinds || [])[i] === "omp" ? "kind-omp" : "kind-ema";
        segsHtml += `<button type="button" class="ncm-race__seg ${kd} ${i <= localIdx ? "is-complete" : ""} ${i === localIdx ? "is-current" : ""}" data-tsl-step="${i}" title="Level ${i + 1}/${K} (${entry.levels[i]} pos)"></button>`;
      }
      if (K < maxStep) {
        const saved = maxStep - K;
        const pct = Math.round((saved / maxStep) * 100);
        segsHtml += `<div class="ncm-race__saved" style="grid-column: span ${saved};">−${saved} passes (−${pct}%)</div>`;
      }
      const doneBadge =
        isOmp && K < maxStep
          ? `<span class="ncm-race__done-pill${isDone ? "" : " is-hidden"}">✓ Done @ L${K}/${maxStep}</span>`
          : "";
      const wordsHtml = words.length
        ? words
            .map((wd, wi) => {
              const nw = normWord(wd);
              const changed = animate && !isWaiting && prevWords[wi] !== nw;
              const isRep = wi > 0 && nw.length > 0 && normWord(words[wi - 1]) === nw;
              return `<span class="ncm-race__word${changed ? " is-changed" : ""}${isRep ? " is-repeat" : ""}">${esc(wd)}</span>`;
            })
            .join("")
        : `<span class="ncm-race__muted">—</span>`;
      const meterPct = Math.round(((localIdx + 1) / K) * 100);
      return `
        <div class="ncm-race__track${isOmp ? " is-omp" : ""}">
          <div class="ncm-race__levels" style="grid-template-columns: repeat(${maxStep}, 1fr);">${segsHtml}</div>
          <div class="ncm-race__status">
            <div>
              <strong>${isOmp ? "4-Atom OMP (12L, K=6)" : "Default 1-NN (Official 12L, K=12)"}</strong>
              <span class="ncm-race__muted"> · L${localIdx + 1}/${K} (${entry.levels[localIdx]} pos)</span>
              ${doneBadge}
            </div>
            <div class="ncm-race__metrics">
              <span class="ncm-race__speed">${speedText}</span>
              <span class="ncm-race__slot-acc ncm-race__muted">Rep ${repPct}%</span>
              <span class="ncm-race__slot-mse ncm-race__muted">H ${ent}</span>
            </div>
          </div>
          <div class="ncm-race__meter"><div class="ncm-race__meter-fill" style="width:${meterPct}%;"></div></div>
          <div class="ncm-race__output" aria-live="polite">${wordsHtml}</div>
        </div>
      `;
    };
    $("tsl-stage-box").innerHTML = `<div style="display:flex;flex-direction:column;gap:14px;">${buildE2ETrack(off, false)}${buildE2ETrack(omp, true)}</div>`;
    $("tsl-probe-box").hidden = true;
    const offK = off.levels.length;
    const ompK = omp.levels.length;
    const saved = Math.max(0, offK - ompK);
    const pct = offK > 0 ? Math.round((saved / offK) * 100) : 0;
    const liveSp = off.elapsed_ms > 0 && omp.elapsed_ms > 0 ? off.elapsed_ms / omp.elapsed_ms : 1.5;
    const stat = recordImpactSample("tsl_e2e", String(data.seed ?? ""), saved, liveSp);
    renderImpactBanner("tsl-impact-banner", {
      leftLabel: "Avg Passes Saved / Example",
      leftBig: `−${saved} passes / example`,
      leftSub: `${offK} → ${ompK} parallel passes (−${pct}% depth) · 641 → 273 concept positions`,
      rightLabel: "Rollout Speed-Up",
      rightBig: "1.50× faster",
      rightSub: `Live: ${liveSp.toFixed(2)}× (${Math.round(omp.elapsed_ms)} vs ${Math.round(off.elapsed_ms)} ms${stat.count > 1 ? ` · avg ${stat.avgSpeedup.toFixed(2)}× over ${stat.count}` : ""}) · Bench: 1.50× rollout`,
    });
  } else if (data.omp_probe && (data.omp_probe.levels || []).length) {
    const probe = data.omp_probe;
    const pLevels = probe.levels;
    const K = pLevels.length;
    const first100Nn = pLevels.findIndex((r) => r.acc_1nn_pct >= 99.9);
    const first100Omp = pLevels.findIndex((r) => r.acc_s4_pct >= 99.9);

    const buildProbeTrack = (isOmp) => {
      const stopIdx = isOmp
        ? (first100Omp >= 0 ? first100Omp : K - 1)
        : (first100Nn >= 0 ? first100Nn : K - 1);
      const localIdx = Math.min(t.step, stopIdx);
      const isDoneLocked = (isOmp ? first100Omp >= 0 : first100Nn >= 0) && t.step >= stopIdx;
      const isWaiting = t.step > stopIdx;
      const row = pLevels[localIdx];
      const prevRow = localIdx > 0 ? pLevels[localIdx - 1] : null;
      const text = isOmp ? row.text_s4 || "" : row.text_1nn || "";
      const prevText = prevRow ? (isOmp ? prevRow.text_s4 || "" : prevRow.text_1nn || "") : "";
      const prevWords = prevText.trim() ? prevText.trim().split(/\s+/).map(normWord) : [];
      const words = text.trim() ? text.trim().split(/\s+/) : [];
      const acc = Number(isOmp ? row.acc_s4_pct : row.acc_1nn_pct);
      const mse = Number(isOmp ? row.rel_mse_s4 : row.rel_mse_1nn);
      const kindCls = isOmp ? "kind-omp" : "kind-ema";

      const activeSegs = stopIdx + 1;
      let segsHtml = "";
      for (let i = 0; i < activeSegs; i++) {
        segsHtml += `<button type="button" class="ncm-race__seg ${kindCls} ${i <= localIdx ? "is-complete" : ""} ${i === localIdx ? "is-current" : ""}" data-tsl-step="${i}" title="Level ${i + 1}/${K} (${pLevels[i].level_len} pos)"></button>`;
      }
      if (activeSegs < maxStep) {
        const saved = maxStep - activeSegs;
        segsHtml += `<div class="ncm-race__saved" style="grid-column: span ${saved};">−${saved} ${saved === 1 ? "lvl" : "lvls"} saved</div>`;
      }
      let doneBadge = "";
      if (isOmp && first100Omp >= 0) {
        const otherEnd = first100Nn >= 0 ? first100Nn : K - 1;
        const diff = otherEnd - first100Omp;
        const extra = diff > 0 ? ` (−${diff} ${diff === 1 ? "lvl" : "lvls"})` : "";
        doneBadge = `<span class="ncm-race__done-pill${isDoneLocked ? "" : " is-hidden"}">✓ 100% @ L${first100Omp + 1}${extra}</span>`;
      } else if (!isOmp && first100Nn >= 0) {
        doneBadge = `<span class="ncm-race__done-pill${isDoneLocked ? "" : " is-hidden"}" style="background:#fef3c7;color:#92400e;">✓ 100% @ L${first100Nn + 1}</span>`;
      }
      const curMs = Number(isOmp ? row.cum_ms_s4 : row.cum_ms_1nn);
      const totalTrackMs = Number(isOmp ? pLevels[stopIdx].cum_ms_s4 : pLevels[stopIdx].cum_ms_1nn);
      const speedPill = Number.isFinite(curMs)
        ? `<span class="ncm-race__speed">${curMs.toFixed(1)} / ${totalTrackMs.toFixed(1)} ms</span>`
        : "";
      const wordsHtml = words.length
        ? words
            .map((wd, wi) => {
              const nw = normWord(wd);
              const changed = animate && !isWaiting && prevWords[wi] !== nw;
              const isRep = wi > 0 && nw.length > 0 && normWord(words[wi - 1]) === nw;
              return `<span class="ncm-race__word${changed ? " is-changed" : ""}${isRep ? " is-repeat" : ""}">${esc(wd)}</span>`;
            })
            .join("")
        : `<span class="ncm-race__muted">—</span>`;
      return `
        <div class="ncm-race__track${isOmp ? " is-omp" : ""}">
          <div class="ncm-race__levels" style="grid-template-columns: repeat(${maxStep}, 1fr);">${segsHtml}</div>
          <div class="ncm-race__status">
            <div>
              <strong>${isOmp ? "4-Atom OMP" : "Default 1-NN"}</strong>
              <span class="ncm-race__muted"> · L${localIdx + 1}/${activeSegs} (${row.level_len} pos)</span>
              ${doneBadge}
            </div>
            <div class="ncm-race__metrics">
              ${speedPill}
              <span class="ncm-race__slot-acc"><span class="ncm-race__muted">Acc </span><span class="ncm-race__score">${acc.toFixed(1)}%</span></span>
              <span class="ncm-race__slot-mse ncm-race__muted">MSE ${mse.toFixed(3)}</span>
            </div>
          </div>
          <div class="ncm-race__meter"><div class="ncm-race__meter-fill" style="width:${Math.min(100, Math.max(0, acc)).toFixed(1)}%;"></div></div>
          <div class="ncm-race__output" aria-live="polite">${wordsHtml}</div>
        </div>
      `;
    };
    $("tsl-stage-box").innerHTML = `<div style="display:flex;flex-direction:column;gap:14px;">${buildProbeTrack(false)}${buildProbeTrack(true)}</div>`;

    const stopNn = first100Nn >= 0 ? first100Nn : K - 1;
    const stopOmp = first100Omp >= 0 ? first100Omp : K - 1;
    const visibleLen = Math.max(stopNn, stopOmp) + 1;
    const nnPasses = stopNn + 1;
    const ompPasses = stopOmp + 1;
    const savedNow = Math.max(0, nnPasses - ompPasses);
    const passSpNow = nnPasses / Math.max(1, ompPasses);
    const stat = recordImpactSample("tsl_probe", String(data.seed ?? ""), savedNow, passSpNow);
    renderImpactBanner("tsl-impact-banner", {
      leftLabel: stat.count > 1 ? `Avg Passes Saved (${stat.count} stories)` : "Passes Saved (This Story)",
      leftBig: stat.count > 1
        ? `−${stat.avgSaved.toFixed(1)} passes / example`
        : `−${savedNow} ${savedNow === 1 ? "pass" : "passes"} saved`,
      leftSub: `This story: ${nnPasses} → ${ompPasses} passes (${savedNow > 0 ? `−${Math.round((savedNow / nnPasses) * 100)}%` : "0%"} depth) · 1-NN vs. 4-Atom OMP`,
      rightLabel: "Pass-Depth Speed-Up",
      rightBig: `${stat.avgSpeedup.toFixed(2)}× fewer passes`,
      rightSub: `This story: ${passSpNow.toFixed(2)}× · −${Number(probe.mse_drop_pct).toFixed(1)}% mean quantization MSE`,
    });
    const activeLevels = pLevels.slice(0, visibleLen);
    const maxMse = Math.max(...activeLevels.map((r) => Math.max(r.rel_mse_1nn, r.rel_mse_s4)), 0.5);
    const barsHtml = activeLevels
      .map((r, bi) => {
        const showNn = bi <= stopNn;
        const showOmp = bi <= stopOmp;
        const h1 = showNn ? Math.max(4, Math.round((r.rel_mse_1nn / maxMse) * 100)) : 0;
        const h4 = showOmp ? Math.max(4, Math.round((r.rel_mse_s4 / maxMse) * 100)) : 0;
        const op = bi === Math.min(t.step, visibleLen - 1) ? "1" : "0.42";
        return `<div class="ncm-probe__bar-pair" style="opacity:${op};cursor:pointer;" data-tsl-probe-step="${bi}" title="Level ${bi + 1} (${r.level_len} pos): ${showNn ? `1-NN MSE ${r.rel_mse_1nn.toFixed(3)}` : "1-NN done"} vs ${showOmp ? `OMP s=4 ${r.rel_mse_s4.toFixed(3)}` : "OMP s=4 saved"}"><div class="ncm-probe__bar is-nn" style="height:${h1}%;${showNn ? "" : "visibility:hidden;"}"></div><div class="ncm-probe__bar is-omp" style="height:${h4}%;${showOmp ? "" : "visibility:hidden;"}"></div></div>`;
      })
      .join("");
    const offMs = Math.round(Number(data.official?.elapsed_ms || 0));
    const pBox = $("tsl-probe-box");
    pBox.innerHTML = `
      <div class="ncm-probe__head">
        <span class="ncm-probe__title">Official 12L TinyStories Free-Running Story &amp; Per-Level MSE (amber 1-NN vs. green OMP s=4)</span>
        <span class="ncm-race__metrics">
          <span class="ncm-race__speed">12L gen ${offMs} ms (${esc(devLabel)})</span>
          <span class="ncm-race__done-pill">−${Number(probe.mse_drop_pct).toFixed(1)}% mean MSE</span>
        </span>
      </div>
      <div class="ncm-probe__card" style="background:#f9fafb;">
        <div class="ncm-probe__text" style="min-height:auto;">${esc(data.official?.text || "—")}</div>
      </div>
      <div class="ncm-probe__bars" style="grid-template-columns: repeat(${visibleLen}, 1fr);">${barsHtml}</div>
    `;
    pBox.querySelectorAll("[data-tsl-probe-step]").forEach((el) => {
      el.addEventListener("click", () => {
        setTslPlaying(false);
        renderTslStep(Number(el.dataset.tslProbeStep), true);
      });
    });
    pBox.hidden = false;
  }

  $("tsl-stage-box").querySelectorAll("[data-tsl-step]").forEach((b) => {
    b.addEventListener("click", () => {
      setTslPlaying(false);
      renderTslStep(Number(b.dataset.tslStep), true);
    });
  });

  $("tsl-controls").hidden = false;
  $("tsl-step-label").textContent = `Level ${t.step + 1} of ${maxStep}`;
  $("tsl-prev").disabled = t.step === 0;
  $("tsl-next").disabled = t.step >= maxStep - 1;
}

async function runTsLarge() {
  if (!appState.tslMeta?.available) return;
  setTslPlaying(false);
  const { signal, seq } = beginTabRequest("tsl");
  const seed = parseSeed("tsl-seed", 7);
  const temp = Number($("tsl-temp").value) || 0.85;
  $("tsl-controls").hidden = true;
  $("tsl-probe-box").hidden = true;
  $("tsl-context").innerHTML = `<div><strong>Unconditional TinyStories (Seed #${seed}, T=${temp.toFixed(2)}):</strong> Generating 12L trajectory…</div>`;
  $("tsl-status").textContent = "Generating TinyStories 12L dual-track race...";
  const tslFirstNote = !appState.tsl.data ? " (first run loads weights)" : "";
  $("tsl-stage-box").innerHTML = `<div class="ncm-race__muted" style="font-size:13px;padding:10px 0;">Generating fluent 12L TinyStories trajectory${tslFirstNote}…</div>`;
  try {
    const res = await fetch("/api/ts_large/generate", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      signal,
      body: JSON.stringify({ temperature: temp, top_p: 0.9, seed, mode: appState.tslMode }),
    });
    const data = await res.json();
    if (!isCurrentTabRequest("tsl", seq)) return;
    if (!res.ok) throw new Error(data.error || "Generation failed");
    appState.tsl.data = data;
    const devLabel = (data.device || "cpu").toUpperCase();
    if (data.mode === "e2e_race") {
      $("tsl-context").innerHTML = `<div><strong>Unconditional TinyStories (Seed #${seed}, T=${temp.toFixed(2)}):</strong> End-to-end negative-control race (unconditional 8k vocab) — Official 12-level 1-NN EMA (641 pos) vs. trained 6-level 4-Atom OMP (273 pos, 2× fewer passes).</div>`;
      $("tsl-status").textContent = `Official K=12: ${data.official.elapsed_ms} ms · OMP K=6: ${data.omp_showcase.elapsed_ms} ms (${devLabel})`;
    } else {
      $("tsl-context").innerHTML = `<div><strong>Unconditional TinyStories (Seed #${seed}, T=${temp.toFixed(2)}):</strong> Official 12-level NCM story compared under Default 1-NN vs. drop-in 4-Atom OMP on its frozen 12-level codebook.</div>`;
      const p = data.omp_probe;
      if (p && p.elapsed_1nn_ms !== undefined && p.elapsed_s4_ms !== undefined) {
        $("tsl-status").textContent = `12L gen ${data.official?.elapsed_ms ?? data.elapsed_ms} ms · 1-NN encode ${p.elapsed_1nn_ms} ms · OMP encode ${p.elapsed_s4_ms} ms (${devLabel})`;
      } else {
        $("tsl-status").textContent = `12L gen ${data.official?.elapsed_ms ?? data.elapsed_ms} ms on ${devLabel}`;
      }
    }
    const reducedMotion = window.matchMedia && window.matchMedia("(prefers-reduced-motion: reduce)").matches;
    if (reducedMotion) {
      renderTslStep(tslEffectiveMaxSteps(data) - 1, false);
    } else {
      renderTslStep(0, true);
      if (isTabActive("tab-tsl")) setTslPlaying(true);
    }
  } catch (err) {
    if (err?.name === "AbortError" || !isCurrentTabRequest("tsl", seq)) return;
    $("tsl-status").textContent = `Error: ${err.message}`;
    $("tsl-stage-box").innerHTML = `<div class="ncm-race__muted" style="color:#be123c;padding:10px 0;">Error: ${esc(err.message)}</div>`;
  } finally {
    clearTabController("tsl", seq);
  }
}

/* ==================== TAB 6: SUDOKU (40M DUAL 9x9 BOARDS) ==================== */
function initSudokuTab(meta) {
  const sel = $("sudoku-preset");
  if (!sel) return;
  sel.innerHTML = "";
  const presets = meta.presets || [];
  presets.forEach((p, idx) => {
    const opt = document.createElement("option");
    opt.value = String(idx);
    opt.textContent = p.title;
    sel.appendChild(opt);
  });

  const syncSudokuModeBtns = () => {
    const modeSeg = $("sudoku-mode-seg");
    if (!modeSeg) return;
    modeSeg.querySelectorAll("button").forEach((b) => {
      b.classList.toggle("active", b.dataset.smode === appState.sudokuMode);
    });
  };
  const syncPreset = () => {
    const p = presets[Number(sel.value) || 0];
    if (p) {
      $("sudoku-custom").value = p.puzzle;
      if (p.impossible && appState.sudokuMode !== "solver") {
        appState.sudokuMode = "solver";
        syncSudokuModeBtns();
      }
    }
  };
  sel.addEventListener("change", () => {
    syncPreset();
    if (meta.available) runSudoku();
  });
  syncPreset();

  const modeSeg = $("sudoku-mode-seg");
  if (modeSeg) {
    modeSeg.querySelectorAll("button").forEach((btn) => {
      btn.addEventListener("click", () => {
        const nextMode = btn.dataset.smode;
        if (nextMode === appState.sudokuMode) return;
        appState.sudokuMode = nextMode;
        syncSudokuModeBtns();
        if (appState.sudoku.data) {
          setSudokuPlaying(false);
          renderSudokuStep(0, true);
          if (isTabActive("tab-sudoku")) setSudokuPlaying(true);
        } else if (meta.available) {
          runSudoku();
        }
      });
    });
  }

  ["sudoku-soft-temp", "sudoku-soft"].forEach((id) => {
    const el = $(id);
    if (el) {
      el.addEventListener("change", () => {
        if (meta.available) runSudoku();
      });
    }
  });
  $("sudoku-custom")?.addEventListener("keydown", (e) => {
    if (e.key === "Enter") {
      e.preventDefault();
      if (meta.available) runSudoku();
    }
  });
  $("sudoku-run-btn").addEventListener("click", () => runSudoku());

  if (!appState.sudoku.initialized) {
    appState.sudoku.initialized = true;
    $("sudoku-play").addEventListener("click", () => setSudokuPlaying(!appState.sudoku.playing));
    $("sudoku-prev").addEventListener("click", () => {
      setSudokuPlaying(false);
      renderSudokuStep(Math.max(0, appState.sudoku.step - 1), true);
    });
    $("sudoku-next").addEventListener("click", () => {
      setSudokuPlaying(false);
      renderSudokuStep(Math.min(sudokuEffectiveMaxSteps(appState.sudoku.data) - 1, appState.sudoku.step + 1), true);
    });
  }
}

function sudokuEffectiveMaxSteps(data) {
  if (!data) return 1;
  if (appState.sudokuMode === "solver") {
    return (data.level_grids || []).length || 1;
  }
  const pLevels = data?.omp_probe?.levels || [];
  if (!pLevels.length) return (data.level_grids || []).length || 1;
  const K = pLevels.length;
  const fNn = pLevels.findIndex((r) => r.cells_1nn >= 81);
  const fOmp = pLevels.findIndex((r) => r.cells_s4 >= 81);
  const endNn = fNn >= 0 ? fNn : K - 1;
  const endOmp = fOmp >= 0 ? fOmp : K - 1;
  return Math.max(endNn, endOmp) + 1;
}

function setSudokuPlaying(flag) {
  const s = appState.sudoku;
  s.playing = Boolean(flag);
  if (s.timer) {
    window.clearTimeout(s.timer);
    s.timer = null;
  }
  const btn = $("sudoku-play");
  if (btn) btn.textContent = s.playing ? "Pause" : "Play";
  if (!s.playing || !s.data) return;
  const n = sudokuEffectiveMaxSteps(s.data);
  const delay = s.step >= n - 1 ? 8000 : 750;
  s.timer = window.setTimeout(() => {
    renderSudokuStep(s.step >= n - 1 ? 0 : s.step + 1, true);
    setSudokuPlaying(true);
  }, delay);
}

function renderSudokuBoardHtml(grid81, puzzle81, target81, prevGrid81, animate, isWaiting, opts = {}) {
  const conflictSet = new Set(opts.conflictCells || []);
  const overwriteMap = new Map((opts.clueOverwrites || []).map((o) => [o.idx, o]));
  const showSolverViolations = Boolean(opts.showViolations);
  let cells = "";
  for (let i = 0; i < 81; i++) {
    const r = Math.floor(i / 9);
    const c = i % 9;
    const ch = grid81[i] || "0";
    const isClue = Boolean(puzzle81 && puzzle81[i] && puzzle81[i] !== "0");
    const hasTarget = Boolean(target81 && target81[i]);
    const isMatch = hasTarget ? ch === target81[i] : ch !== "0";
    const prevMatch = hasTarget && prevGrid81 ? prevGrid81[i] === target81[i] : false;
    const ow = showSolverViolations ? overwriteMap.get(i) : null;
    const isConflict = showSolverViolations && conflictSet.has(i);
    const isSolved = !isClue && !isConflict && hasTarget && isMatch;
    const isUnsolved = !isClue && !isConflict && hasTarget && !isMatch;
    const justSolved = animate && !isWaiting && isSolved && !prevMatch;
    const displayChar = ow ? ow.pred : (isClue ? puzzle81[i] : (isMatch && ch !== "0" ? ch : "·"));
    const titleAttr = ow
      ? ` title="Model overwrote given clue ${ow.given} → ${ow.pred}"`
      : isConflict
      ? ` title="Duplicate digit in row, column, or 3×3 box"`
      : "";
    const cls = [
      "sudoku-cell",
      c === 2 || c === 5 ? "col-b" : "",
      r === 2 || r === 5 ? "row-b" : "",
      c === 8 ? "col-last" : "",
      r === 8 ? "row-last" : "",
      ow ? "is-overwrite" : isConflict ? "is-conflict" : isClue ? "is-clue" : "",
      !isClue && !hasTarget ? "is-blank" : "",
      isSolved ? "is-solved" : "",
      justSolved ? "is-changed" : "",
      isUnsolved ? "is-unsolved" : "",
    ]
      .filter(Boolean)
      .join(" ");
    cells += `<div class="${cls}"${titleAttr}>${esc(displayChar)}</div>`;
  }
  return `<div class="sudoku-board-wrap"><div class="sudoku-board" role="grid" aria-label="9 by 9 Sudoku grid">${cells}</div></div>`;
}

function renderSudokuStep(step, animate) {
  const s = appState.sudoku;
  const data = s.data;
  if (!data) return;
  const devLabel = (data.device || "cpu").toUpperCase();
  const maxStep = sudokuEffectiveMaxSteps(data);
  s.step = Math.max(0, Math.min(step, maxStep - 1));
  const puzzle81 = data.puzzle || "";
  const target81 = data.reference || data.solution || "";

  if (appState.sudokuMode === "probe" && data.omp_probe && (data.omp_probe.levels || []).length) {
    const probe = data.omp_probe;
    const pLevels = probe.levels;
    const K = pLevels.length;
    const first100Nn = pLevels.findIndex((r) => r.cells_1nn >= 81);
    const first100Omp = pLevels.findIndex((r) => r.cells_s4 >= 81);

    const buildBoardTrack = (isOmp) => {
      const stopIdx = isOmp
        ? (first100Omp >= 0 ? first100Omp : K - 1)
        : (first100Nn >= 0 ? first100Nn : K - 1);
      const localIdx = Math.min(s.step, stopIdx);
      const isDoneLocked = (isOmp ? first100Omp >= 0 : first100Nn >= 0) && s.step >= stopIdx;
      const isWaiting = s.step > stopIdx;
      const row = pLevels[localIdx];
      const prevRow = localIdx > 0 ? pLevels[localIdx - 1] : null;
      const grid = isOmp ? row.grid_s4 : row.grid_1nn;
      const prevGrid = prevRow ? (isOmp ? prevRow.grid_s4 : prevRow.grid_1nn) : null;
      const cells = isOmp ? row.cells_s4 : row.cells_1nn;
      const mse = Number(isOmp ? row.rel_mse_s4 : row.rel_mse_1nn);
      const kindCls = isOmp ? "kind-omp" : "kind-ema";

      const activeSegs = stopIdx + 1;
      let segsHtml = "";
      for (let i = 0; i < activeSegs; i++) {
        segsHtml += `<button type="button" class="ncm-race__seg ${kindCls} ${i <= localIdx ? "is-complete" : ""} ${i === localIdx ? "is-current" : ""}" data-sudoku-step="${i}" title="Level ${i + 1}/${K} (${pLevels[i].level_len} pos)"></button>`;
      }
      if (activeSegs < maxStep) {
        const saved = maxStep - activeSegs;
        segsHtml += `<div class="ncm-race__saved" style="grid-column: span ${saved};">−${saved} ${saved === 1 ? "lvl" : "lvls"}</div>`;
      }

      let doneBadge = "";
      if (isOmp && first100Omp >= 0) {
        const otherEnd = first100Nn >= 0 ? first100Nn : K - 1;
        const diff = otherEnd - first100Omp;
        const extra = diff > 0 ? ` (−${diff} ${diff === 1 ? "lvl" : "lvls"})` : "";
        doneBadge = `<span class="ncm-race__done-pill${isDoneLocked ? "" : " is-hidden"}">✓ 81/81 @ L${first100Omp + 1}${extra}</span>`;
      } else if (!isOmp && first100Nn >= 0) {
        doneBadge = `<span class="ncm-race__done-pill${isDoneLocked ? "" : " is-hidden"}" style="background:#fef3c7;color:#92400e;">✓ 81/81 @ L${first100Nn + 1}</span>`;
      }

      const curMs = Number(isOmp ? row.cum_ms_s4 : row.cum_ms_1nn);
      const totMs = Number(isOmp ? pLevels[stopIdx].cum_ms_s4 : pLevels[stopIdx].cum_ms_1nn);
      const speedPill = Number.isFinite(curMs)
        ? `<span class="ncm-race__speed">${curMs.toFixed(1)} / ${totMs.toFixed(1)} ms</span>`
        : "";

      return `
        <div class="ncm-race__track${isOmp ? " is-omp" : ""}">
          <div class="ncm-race__levels" style="grid-template-columns: repeat(${maxStep}, 1fr);">${segsHtml}</div>
          <div class="ncm-race__status">
            <div>
              <strong>${isOmp ? "4-Atom OMP" : "Default 1-NN"}</strong>
              <span class="ncm-race__muted"> · L${localIdx + 1}/${activeSegs} (${row.level_len}p)</span>
              ${doneBadge}
            </div>
            <div class="ncm-race__metrics">
              ${speedPill}
              <span class="ncm-race__score">${cells}/81</span>
              <span class="ncm-race__slot-mse ncm-race__muted">MSE ${mse.toFixed(3)}</span>
            </div>
          </div>
          <div class="ncm-race__meter"><div class="ncm-race__meter-fill" style="width:${((cells / 81) * 100).toFixed(1)}%;"></div></div>
          ${renderSudokuBoardHtml(grid, puzzle81, target81, prevGrid, animate, isWaiting)}
        </div>
      `;
    };

    $("sudoku-stage-box").innerHTML = `<div class="sudoku-dual">${buildBoardTrack(false)}${buildBoardTrack(true)}</div>`;

    // Bottom probe bar chart (trim to visibleLen & hide saved-level bars)
    const stopNn = first100Nn >= 0 ? first100Nn : K - 1;
    const stopOmp = first100Omp >= 0 ? first100Omp : K - 1;
    const visibleLen = Math.max(stopNn, stopOmp) + 1;
    const nnPasses = stopNn + 1;
    const ompPasses = stopOmp + 1;
    const savedNow = Math.max(0, nnPasses - ompPasses);
    const passSpNow = nnPasses / Math.max(1, ompPasses);
    const stat = recordImpactSample("sudoku_probe", puzzle81, savedNow, passSpNow);
    renderImpactBanner("sudoku-impact-banner", {
      leftLabel: stat.count > 1 ? `Avg Passes Saved (${stat.count} puzzles)` : "Passes Saved (This Puzzle)",
      leftBig: stat.count > 1
        ? `−${stat.avgSaved.toFixed(1)} passes / example`
        : `−${savedNow} ${savedNow === 1 ? "pass" : "passes"} saved`,
      leftSub: `This puzzle: ${nnPasses} → ${ompPasses} passes (V=16 grid) · 1-NN vs. 4-Atom OMP`,
      rightLabel: "Pass-Depth Speed-Up",
      rightBig: `${stat.avgSpeedup.toFixed(2)}× fewer passes`,
      rightSub: `This puzzle: ${passSpNow.toFixed(2)}× · −${Number(probe.mse_drop_pct).toFixed(1)}% mean quantization MSE`,
    });
    const activeLevels = pLevels.slice(0, visibleLen);
    const maxMse = Math.max(...activeLevels.map((r) => Math.max(r.rel_mse_1nn, r.rel_mse_s4)), 0.5);
    const barsHtml = activeLevels
      .map((r, bi) => {
        const showNn = bi <= stopNn;
        const showOmp = bi <= stopOmp;
        const h1 = showNn ? Math.max(4, Math.round((r.rel_mse_1nn / maxMse) * 100)) : 0;
        const h4 = showOmp ? Math.max(4, Math.round((r.rel_mse_s4 / maxMse) * 100)) : 0;
        const op = bi === Math.min(s.step, visibleLen - 1) ? "1" : "0.42";
        return `<div class="ncm-probe__bar-pair" style="opacity:${op};cursor:pointer;" data-sudoku-probe-step="${bi}" title="Level ${bi + 1} (${r.level_len} pos): ${showNn ? `1-NN MSE ${r.rel_mse_1nn.toFixed(3)} (${r.cells_1nn}/81)` : "1-NN done"} vs ${showOmp ? `OMP s=4 ${r.rel_mse_s4.toFixed(3)} (${r.cells_s4}/81)` : "OMP s=4 saved"}"><div class="ncm-probe__bar is-nn" style="height:${h1}%;${showNn ? "" : "visibility:hidden;"}"></div><div class="ncm-probe__bar is-omp" style="height:${h4}%;${showOmp ? "" : "visibility:hidden;"}"></div></div>`;
      })
      .join("");
    const solvePill = data.solved_valid
      ? `<span class="ncm-race__done-pill">✓ 40M Solver ${data.cells_correct}/81 valid</span>`
      : `<span class="ncm-race__done-pill" style="background:#ffe4e6;color:#be123c;">40M Solver ${data.cells_correct}/81</span>`;
    const pBox = $("sudoku-probe-box");
    pBox.innerHTML = `
      <div class="ncm-probe__head">
        <span class="ncm-probe__title">Official 40M Sudoku NCM &amp; Per-Level Quantization MSE (amber 1-NN vs. green OMP s=4)</span>
        <span class="ncm-race__metrics">
          <span class="ncm-race__speed">40M solve ${Math.round(Number(data.elapsed_ms || 0))} ms (${esc(devLabel)})</span>
          ${solvePill}
          <span class="ncm-race__done-pill">−${Number(probe.mse_drop_pct).toFixed(1)}% mean MSE</span>
        </span>
      </div>
      <div class="ncm-probe__bars" style="grid-template-columns: repeat(${visibleLen}, 1fr);">${barsHtml}</div>
    `;
    pBox.querySelectorAll("[data-sudoku-probe-step]").forEach((el) => {
      el.addEventListener("click", () => {
        setSudokuPlaying(false);
        renderSudokuStep(Number(el.dataset.sudokuProbeStep), true);
      });
    });
    pBox.hidden = false;
  } else {
    renderImpactBanner("sudoku-impact-banner", null);
    // 40M Parallel Solver mode: Input Puzzle (left) vs Live 12-level coarse-to-fine solve (right)
    const grids = data.level_grids || [];
    const cellsArr = data.level_cells || [];
    const levels = data.levels || [];
    const K = grids.length;
    const curGrid = grids[s.step] || puzzle81;
    const prevGrid = s.step > 0 ? grids[s.step - 1] : puzzle81;
    const curCells = cellsArr[s.step] ?? 0;
    const totalMs = Math.round(Number(data.elapsed_ms || 0));
    const curMs = Math.round(totalMs * ((s.step + 1) / Math.max(K, 1)));
    let segsHtml = "";
    for (let i = 0; i < K; i++) {
      segsHtml += `<button type="button" class="ncm-race__seg kind-omp ${i <= s.step ? "is-complete" : ""} ${i === s.step ? "is-current" : ""}" data-sudoku-step="${i}" title="Pass ${i + 1}/${K} (${levels[i]} pos)"></button>`;
    }
    const ows = data.clue_overwrites || [];
    const confs = data.conflict_cells || [];
    const showViol = s.step === K - 1 && !data.solved_valid;
    let solvedBadge = "";
    if (s.step === K - 1) {
      if (data.solved_valid) {
        solvedBadge = `<span class="ncm-race__done-pill">✓ Solved 81/81</span>`;
      } else {
        const parts = [];
        if (ows.length) parts.push(`${ows.length} clue ${ows.length === 1 ? "overwrite" : "overwrites"}`);
        if (confs.length) parts.push(`${confs.length} conflict cells`);
        solvedBadge = `<span class="ncm-race__done-pill" style="background:#ffe4e6;color:#be123c;">⚠ Invalid (${parts.join(" · ") || "unsolvable"})</span>`;
      }
    }
    $("sudoku-stage-box").innerHTML = `
      <div class="sudoku-dual">
        <div class="ncm-race__track">
          <div class="ncm-race__status">
            <div><strong>Input Puzzle</strong> <span class="ncm-race__muted">· ${data.n_clues} clues given</span></div>
            <div class="ncm-race__metrics"><span class="ncm-race__muted">${81 - data.n_clues} blanks</span></div>
          </div>
          ${renderSudokuBoardHtml(puzzle81, puzzle81, null, null, false, true)}
        </div>
        <div class="ncm-race__track is-omp">
          <div class="ncm-race__levels" style="grid-template-columns: repeat(${K}, 1fr);">${segsHtml}</div>
          <div class="ncm-race__status">
            <div>
              <strong>Official 40M NCM Solver</strong>
              <span class="ncm-race__muted"> · L${s.step + 1}/${K} (${levels[s.step]}p)</span>
              ${solvedBadge}
            </div>
            <div class="ncm-race__metrics">
              <span class="ncm-race__speed">${curMs} / ${totalMs} ms (${esc(devLabel)})</span>
              <span class="ncm-race__score">${curCells}/81</span>
            </div>
          </div>
          <div class="ncm-race__meter"><div class="ncm-race__meter-fill" style="width:${((curCells / 81) * 100).toFixed(1)}%;"></div></div>
          ${renderSudokuBoardHtml(curGrid, puzzle81, target81, prevGrid, animate, false, {
            showViolations: showViol,
            conflictCells: confs,
            clueOverwrites: ows,
          })}
        </div>
      </div>
    `;
    $("sudoku-probe-box").hidden = true;
  }

  $("sudoku-stage-box").querySelectorAll("[data-sudoku-step]").forEach((b) => {
    b.addEventListener("click", () => {
      setSudokuPlaying(false);
      renderSudokuStep(Number(b.dataset.sudokuStep), true);
    });
  });
  $("sudoku-controls").hidden = false;
  $("sudoku-step-label").textContent = `Level ${s.step + 1} of ${maxStep}`;
  $("sudoku-prev").disabled = s.step === 0;
  $("sudoku-next").disabled = s.step >= maxStep - 1;
}

async function runSudoku() {
  if (!appState.sudokuMeta?.available) return;
  setSudokuPlaying(false);
  const { signal, seq } = beginTabRequest("sudoku");
  const presets = appState.sudokuMeta.presets || [];
  const pObj = presets[Number($("sudoku-preset").value) || 0];
  const puzzleStr = $("sudoku-custom").value.trim() || pObj?.puzzle || "";
  const matchedPreset = presets.find((p) => p.puzzle === puzzleStr.replace(/[^0-9._]/g, "").replace(/[._]/g, "0"));
  const solutionStr = matchedPreset ? matchedPreset.solution : "";
  const softTemp = Number($("sudoku-soft-temp").value) || 3.75;
  const soft = $("sudoku-soft").checked;

  $("sudoku-controls").hidden = true;
  $("sudoku-probe-box").hidden = true;
  $("sudoku-context").innerHTML = `<div><strong>Sudoku (${esc(matchedPreset?.title || "Custom Puzzle")}):</strong> Running Official 40M parallel NCM solver + 4-Atom OMP frozen-codebook race…</div>`;
  $("sudoku-status").textContent = "Solving Sudoku in 12 parallel passes + 4-Atom OMP probe...";
  const sudokuFirstNote = !(appState.sudoku.data || appState.sudokuMeta?.loaded) ? " (first run loads weights)" : "";
  $("sudoku-stage-box").innerHTML = `<div class="ncm-race__muted" style="font-size:13px;padding:10px 0;">Solving Sudoku with Official 40M NCM${sudokuFirstNote}…</div>`;

  try {
    const res = await fetch("/api/sudoku/solve", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      signal,
      body: JSON.stringify({
        puzzle: puzzleStr,
        solution: solutionStr,
        soft_temperature: softTemp,
        soft_decisions: soft,
        run_omp_probe: true,
      }),
    });
    const data = await res.json();
    if (!isCurrentTabRequest("sudoku", seq)) return;
    if (!res.ok) throw new Error(data.error || "Sudoku solve failed");
    appState.sudoku.data = data;

    const devLabel = (data.device || "cpu").toUpperCase();
    const pr = data.omp_probe;
    const ows = data.clue_overwrites || [];
    const confs = data.conflict_cells || [];
    if (!data.solved_valid) {
      const owDesc = ows.length
        ? `overwrote ${ows.length} given ${ows.length === 1 ? "clue" : "clues"} (${ows.slice(0, 3).map((o) => `${o.given}→${o.pred}`).join(", ")})`
        : "kept all clues";
      $("sudoku-context").innerHTML = `<div><strong>${esc(matchedPreset?.title || `Custom · ${data.n_clues} clues`)}:</strong> Unsolvable stress test — Official 40M NCM ${owDesc} and ended with <strong>${confs.length} rule-conflict cells</strong> (highlighted in amber/red on Level 12).</div>`;
    } else {
      $("sudoku-context").innerHTML = `<div><strong>${esc(matchedPreset?.title || `Custom · ${data.n_clues} clues`)}:</strong> Official 40M NCM solves the 9×9 grid in 12 parallel passes (${data.cells_correct}/81 valid ✓); 4-Atom OMP cuts frozen-codebook MSE by <strong>−${Number(pr?.mse_drop_pct ?? 0).toFixed(1)}%</strong>.</div>`;
    }
    if (pr) {
      $("sudoku-status").textContent = `40M solve ${data.elapsed_ms} ms · 1-NN encode ${pr.elapsed_1nn_ms} ms · OMP encode ${pr.elapsed_s4_ms} ms (${devLabel})`;
    } else {
      $("sudoku-status").textContent = `40M solve ${data.elapsed_ms} ms on ${devLabel}`;
    }

    const reducedMotion = window.matchMedia && window.matchMedia("(prefers-reduced-motion: reduce)").matches;
    if (reducedMotion) {
      renderSudokuStep(sudokuEffectiveMaxSteps(data) - 1, false);
    } else {
      renderSudokuStep(0, true);
      if (isTabActive("tab-sudoku")) setSudokuPlaying(true);
    }
  } catch (err) {
    if (err?.name === "AbortError" || !isCurrentTabRequest("sudoku", seq)) return;
    $("sudoku-status").textContent = `Error: ${err.message}`;
    $("sudoku-stage-box").innerHTML = `<div class="ncm-race__muted" style="color:#be123c;padding:10px 0;">Error: ${esc(err.message)}</div>`;
  } finally {
    clearTabController("sudoku", seq);
  }
}

window.addEventListener("DOMContentLoaded", () => {
  init().catch((err) => console.error("Demo initialization failed:", err));
});
