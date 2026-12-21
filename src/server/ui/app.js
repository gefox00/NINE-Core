/* NINE-Core Operations Console Frontend (Zero External Dependencies) */

let profilesMap = {};
let localModels = [];
let chatHistory = [];
let chatAbortCtrl = null;
let pollTimer = null;
let currentTab = "dashboard";
let lastStatus = null;
let lastBenchData = null;
let pendingAttachments = [];

function toast(msg, kind = "ok") {
  const c = document.getElementById("toastContainer");
  const el = document.createElement("div");
  el.className = `toast ${kind}`;
  el.textContent = msg;
  c.appendChild(el);
  setTimeout(() => el.remove(), 3800);
}

async function apiJson(url, opts = {}) {
  const r = await fetch(url, opts);
  const data = await r.json();
  if (!r.ok && !data.status) {
    throw new Error(data.error || `HTTP ${r.status}`);
  }
  return data;
}

function copyText(txt) {
  navigator.clipboard?.writeText(txt).then(() => toast("クリップボードへコピーしました")).catch(() => toast("コピーに失敗しました", "bad"));
}

function switchTab(tab) {
  currentTab = tab;
  document.querySelectorAll(".nav-btn").forEach((b) => b.classList.toggle("active", b.dataset.tab === tab));
  document.querySelectorAll(".tab-panel").forEach((p) => p.classList.toggle("active", p.id === `tab-${tab}`));
  if (tab === "benchmarks") loadBenchmarks();
  if (tab === "knowledge") refreshKnowledge();
  if (tab === "autotune") { loadAutotuneHistory(); refreshQuality(); }
  if (tab === "logs") refreshLogs();
  if (tab === "models" && !localModels.length) loadLocalModels(false);
}

/* ---------- Lightweight Offline HTML5 Canvas Charts ---------- */

function drawLineChart(canvasId, seriesList, yMaxFixed, unitLabel) {
  const canvas = document.getElementById(canvasId);
  if (!canvas) return;
  const rect = canvas.getBoundingClientRect();
  if (rect.width < 10 || rect.height < 10) return;
  const dpr = window.devicePixelRatio || 1;
  canvas.width = Math.round(rect.width * dpr);
  canvas.height = Math.round(rect.height * dpr);
  const ctx = canvas.getContext("2d");
  ctx.scale(dpr, dpr);

  const W = rect.width, H = rect.height;
  const padL = 44, padR = 12, padT = 12, padB = 22;
  const plotW = W - padL - padR;
  const plotH = H - padT - padB;

  ctx.clearRect(0, 0, W, H);

  let yMax = yMaxFixed;
  if (!yMax) {
    let mx = 10;
    for (const s of seriesList) for (const v of s.data) if (v > mx) mx = v;
    yMax = Math.ceil(mx * 1.15);
  }

  // Grid lines
  ctx.strokeStyle = "#1d2b44";
  ctx.lineWidth = 1;
  ctx.fillStyle = "#8ea3c4";
  ctx.font = "11px Consolas, monospace";
  ctx.textAlign = "right";
  const steps = 4;
  for (let i = 0; i <= steps; i++) {
    const y = padT + (plotH * i) / steps;
    ctx.beginPath(); ctx.moveTo(padL, y); ctx.lineTo(W - padR, y); ctx.stroke();
    const val = yMax * (1 - i / steps);
    ctx.fillText(val >= 100 ? val.toFixed(0) : val.toFixed(1), padL - 6, y + 4);
  }

  // Unit label
  ctx.textAlign = "left";
  ctx.fillStyle = "#64748b";
  ctx.fillText(unitLabel, padL + 4, padT + 10);

  const n = Math.max(...seriesList.map((s) => s.data.length), 0);
  if (n < 2) {
    ctx.fillStyle = "#64748b";
    ctx.textAlign = "center";
    ctx.fillText("テレメトリ収集中...", W / 2, H / 2);
    return;
  }

  for (const s of seriesList) {
    if (s.data.length < 2) continue;
    ctx.strokeStyle = s.color;
    ctx.lineWidth = 2;
    ctx.beginPath();
    for (let i = 0; i < s.data.length; i++) {
      const x = padL + (plotW * i) / (n - 1);
      const y = padT + plotH * (1 - Math.min(1, Math.max(0, s.data[i] / yMax)));
      if (i === 0) ctx.moveTo(x, y);
      else ctx.lineTo(x, y);
    }
    ctx.stroke();
  }
}

function drawBenchBarChart(canvasId, rows) {
  const canvas = document.getElementById(canvasId);
  if (!canvas || !rows.length) return;
  const rect = canvas.getBoundingClientRect();
  if (rect.width < 10) return;
  const dpr = window.devicePixelRatio || 1;
  canvas.width = Math.round(rect.width * dpr);
  canvas.height = Math.round(rect.height * dpr);
  const ctx = canvas.getContext("2d");
  ctx.scale(dpr, dpr);

  const W = rect.width, H = rect.height;
  const padL = 250, padR = 72, padT = 16, padB = 18;
  const plotW = Math.max(60, W - padL - padR);
  const plotH = H - padT - padB;
  const maxVal = Math.max(...rows.map((r) => r.avg), 70) * 1.1;

  ctx.clearRect(0, 0, W, H);
  // Target 60 tok/s dashed line
  const x60 = padL + (plotW * 60) / maxVal;
  ctx.save();
  ctx.setLineDash([4, 4]);
  ctx.strokeStyle = "#fbbf24";
  ctx.beginPath(); ctx.moveTo(x60, padT); ctx.lineTo(x60, H - padB); ctx.stroke();
  ctx.fillStyle = "#fbbf24";
  ctx.font = "11px Consolas, monospace";
  ctx.fillText("挑戦目標 60 tok/s", x60 + 4, padT + 10);
  ctx.restore();

  const rowH = plotH / rows.length;
  rows.forEach((r, idx) => {
    const y = padT + idx * rowH + rowH * 0.18;
    const bh = Math.max(12, rowH * 0.62);
    const bw = (plotW * r.avg) / maxVal;
    const isBest = idx === 0;
    const isLms = r.label.includes("lms_");

    ctx.fillStyle = isLms ? "#64748b" : (isBest ? "#34d399" : "#38bdf8");
    ctx.fillRect(padL, y, bw, bh);

    ctx.fillStyle = "#e8effa";
    ctx.font = "12px Segoe UI, sans-serif";
    ctx.textAlign = "right";
    const shortName = r.label.length > 34 ? r.label.slice(0, 34) + "…" : r.label;
    ctx.fillText(shortName, padL - 10, y + bh * 0.72);

    ctx.textAlign = "left";
    ctx.font = "bold 12px Consolas, monospace";
    ctx.fillText(`${r.avg.toFixed(1)} t/s`, padL + bw + 8, y + bh * 0.72);
  });
}

/* ---------- Dashboard Rendering ---------- */

function renderGpuCards(gpus) {
  const box = document.getElementById("gpuCardsContainer");
  if (!gpus || !gpus.length) {
    box.innerHTML = `<div class="card muted">GPU テレメトリ取得待機中...</div>`;
    return;
  }
  box.innerHTML = gpus.map((g) => {
    const pct = g.vram_total_mib > 0 ? Math.min(100, (g.vram_used_mib / g.vram_total_mib) * 100) : 0;
    const safePct = g.index === 0 ? (13000 / g.vram_total_mib) * 100 : (11200 / g.vram_total_mib) * 100;
    const fillCls = pct > safePct ? "bar-fill warn" : (g.index === 1 ? "bar-fill gpu1" : "bar-fill");
    const roleTag = g.index === 0 ? "Primary (sm_89)" : "Helper + DFlash-2 (sm_86)";
    const rx = (g.pcie_rx_mbs ?? 0).toFixed(0);
    const tx = (g.pcie_tx_mbs ?? 0).toFixed(0);
    return `
      <div class="card">
        <h2>
          <span>GPU ${g.index}: ${g.name}</span>
          <span class="pill muted">${roleTag} ｜ PCIe Gen${g.pcie_gen} x${g.pcie_width}</span>
        </h2>
        <div style="display:flex;justify-content:space-between;" class="mono">
          <span>VRAM: <b>${(g.vram_used_mib / 1024).toFixed(2)}</b> / ${(g.vram_total_mib / 1024).toFixed(2)} GiB (${pct.toFixed(1)}%)</span>
          <span>空き: ${(g.vram_free_mib / 1024).toFixed(2)} GiB</span>
        </div>
        <div class="bar-wrap" title="黄線: WDDM 安全上限目安">
          <div class="${fillCls}" style="width:${pct.toFixed(1)}%"></div>
          <div class="bar-tick" style="left:${Math.min(98, safePct).toFixed(1)}%"></div>
        </div>
        <div class="grid-4" style="grid-template-columns:repeat(5, minmax(85px, 1fr));gap:8px;">
          <div class="mini-kpi"><div class="label">GPU使用率</div><div class="value">${g.util_pct.toFixed(0)}%</div><div class="sub">演算負荷</div></div>
          <div class="mini-kpi"><div class="label">温度</div><div class="value">${g.temp_c.toFixed(0)}°C</div><div class="sub">熱余裕</div></div>
          <div class="mini-kpi"><div class="label">消費電力</div><div class="value">${g.power_draw_w.toFixed(0)}W</div><div class="sub">上限 ${g.power_limit_w.toFixed(0)}W</div></div>
          <div class="mini-kpi"><div class="label">クロック</div><div class="value">${g.clock_gr_mhz.toFixed(0)}</div><div class="sub">Mem ${g.clock_mem_mhz.toFixed(0)}</div></div>
          <div class="mini-kpi"><div class="label">PCIe 転送</div><div class="value">${rx}/${tx}</div><div class="sub">RX/TX MB/s</div></div>
        </div>
      </div>`;
  }).join("");
}

function renderTopology(st) {
  const cfg = st.active_config || {};
  const pl = cfg.placement || {};
  const meta = document.getElementById("topoMeta");
  const cont = document.getElementById("topoContainer");
  if (!cfg.model_name) {
    meta.textContent = "未ロード";
    cont.innerHTML = `<div class="muted">モデルをロードすると GPU0 / GPU1 / KV Cache / DFlash-2 の配置図が表示されます。</div>`;
    return;
  }
  const splitMode = cfg.split_mode || pl.split_mode || "-";
  const ts = pl.tensor_split || "-";
  const [r0, r1] = ts.includes(",") ? ts.split(",") : ["65", "35"];
  const envFlags = cfg.env_flags || {};
  meta.textContent = `Model=${cfg.model_name} | Mode=${splitMode} (${ts}) | Ctx=${cfg.ctx} | Load=${st.load_duration_s}s`;

  const gpu0Chips = splitMode === "tensor"
    ? [`Tensor Shard ${r0}% (52層並列)`, `Attention Q/K/V/O (${r0}%)`, `FFN Gate/Up/Down (${r0}%)`, `Hybrid KV Global:${cfg.kv_global} / SWA:${cfg.kv_swa}`]
    : [`Layer Split 主担当 (${r0}%)`, `Output Head`, `Hybrid KV Global:${cfg.kv_global} / SWA:${cfg.kv_swa}`];
  if (envFlags.NINE_CORE_G256 === "1") gpu0Chips.push("独自 Q4_G256 SoA ON");

  const gpu1Chips = splitMode === "tensor"
    ? [`Tensor Shard ${r1}% (52層並列)`, `BF16 Pinned-Host AllReduce`]
    : [`Layer Split 補助 (${r1}%)`];
  if (cfg.use_dflash) {
    gpu1Chips.push(`DFlash-2 ドラフタ (n_max=${cfg.draft_n_max})`);
    if (envFlags.NINE_CORE_MIRROR_LM_HEAD === "1") gpu1Chips.push("Mirrored LM Head (Patch 2)");
  }
  if (cfg.use_vision) gpu1Chips.push("Vision mmproj");

  const hostChips = [
    `P-Core固定: ${cfg.p_core_affinity_applied ? cfg.p_core_mask_hex : "OFF"}`,
    `Threads: ${cfg.threads}`,
    `Batch/uBatch: ${cfg.batch}/${cfg.ubatch}`,
    `Intel NPU: 採用候補(未接続)`,
  ];

  cont.innerHTML = `
    <div class="topo-node gpu0">
      <h3>GPU 0: RTX 4070 Ti SUPER (587.1 GB/s, sm_89)</h3>
      <div class="muted">役割: 主演算シャード・WDDM 安全域 (13.0 GiB) 内運用</div>
      <div class="topo-blocks">${gpu0Chips.map((c) => `<span class="chip">${c}</span>`).join("")}</div>
    </div>
    <div class="topo-node gpu1">
      <h3>GPU 1: RTX 3060 (362.6 GB/s, sm_86, PCIe Gen4 x4)</h3>
      <div class="muted">役割: 非対称並列シャード + DFlash-2 投機生成</div>
      <div class="topo-blocks">${gpu1Chips.map((c) => `<span class="chip purple">${c}</span>`).join("")}</div>
    </div>
    <div class="topo-node host">
      <h3>Host: Core Ultra 9 285K + DDR5-4800 + NPU</h3>
      <div class="muted">役割: CUDA Graph 駆動・Pinned-Host AllReduce・NPU 補助</div>
      <div class="topo-blocks">${hostChips.map((c) => `<span class="chip green">${c}</span>`).join("")}</div>
    </div>`;
}

async function refreshLive() {
  try {
    const [st, met, tel] = await Promise.all([
      apiJson("/nine/status"),
      apiJson("/nine/metrics"),
      apiJson("/nine/telemetry"),
    ]);
    lastStatus = st;
    const cfg = st.active_config || {};

    // Top state pill
    const pill = document.getElementById("topStatePill");
    const stateLabel = {
      ready: "稼働中 (READY)",
      loading: "ロード中...",
      autotuning: "Auto-Tune 実行中...",
      unloaded: "未ロード",
      error: "エラー",
      crashed: "異常終了",
    }[st.state] || st.state;
    pill.className = "pill " + (st.state === "ready" ? "ok" : (st.state === "loading" ? "warn" : (st.state === "unloaded" ? "muted" : "bad")));
    pill.innerHTML = `<span class="dot ${st.state === "ready" || st.state === "loading" ? "pulse" : ""}"></span>${stateLabel}`;

    document.getElementById("topProfilePill").textContent = `Profile: ${cfg.profile || st.loading_target?.profile || "-"}`;
    document.getElementById("topPCorePill").textContent = `P-Core固定: ${cfg.p_core_affinity_applied ? "ON (8P)" : "-"}`;

    // Sidebar footer
    document.getElementById("sbVariant").textContent = cfg.engine_variant || "-";
    document.getElementById("sbModel").textContent = cfg.model_name || st.loading_target?.model || "未ロード";
    document.getElementById("sbTotalTok").textContent = `${(st.total_tokens_generated || 0).toLocaleString()} tok`;

    // Global banner
    const ban = document.getElementById("globalBanner");
    const banTxt = document.getElementById("globalBannerText");
    if (st.state === "loading") {
      ban.className = "banner show";
      banTxt.textContent = `⏳ モデルをロード中: ${st.loading_target?.model || ""} (${st.loading_target?.profile || ""}) — 通常 8〜10 秒で完了します`;
    } else if (st.state === "error" || st.state === "crashed") {
      ban.className = "banner error show";
      banTxt.textContent = `❌ エンジン異常: ${st.last_error || "詳細をエンジンログで確認してください"}`;
    } else {
      ban.className = "banner";
    }

    // KPIs (preserve missing timings as '--' instead of 0!)
    document.getElementById("kpiDecode").textContent = met.rolling_avg_decode_tps_opt != null ? met.rolling_avg_decode_tps_opt.toFixed(2) : "--";
    document.getElementById("kpiPrefill").textContent = met.rolling_avg_prefill_tps_opt != null ? met.rolling_avg_prefill_tps_opt.toFixed(1) : "--";
    document.getElementById("kpiTtft").textContent = met.rolling_avg_ttft_ms_opt != null ? met.rolling_avg_ttft_ms_opt.toFixed(0) : "--";

    if (cfg.use_dflash) {
      document.getElementById("kpiDflash").textContent =
        met.rolling_draft_acceptance != null ? `${(met.rolling_draft_acceptance * 100).toFixed(1)}%` : `n=${cfg.draft_n_max}`;
      document.getElementById("kpiDflashSub").textContent = `${cfg.draft_dev} | n_max=${cfg.draft_n_max} | ${met.dflash_controller_advice}`;
    } else {
      document.getElementById("kpiDflash").textContent = "OFF";
      document.getElementById("kpiDflashSub").textContent = "通常デコードモード";
    }

    const gpus = st.gpus || [];
    const totW = gpus.reduce((a, g) => a + (g.power_draw_w || 0), 0);
    const limW = gpus.reduce((a, g) => a + (g.power_limit_w || 0), 0);
    document.getElementById("kpiPower").textContent = `${totW.toFixed(0)} W`;
    const jTok = met.rolling_avg_decode_tps > 0 ? `${(totW / met.rolling_avg_decode_tps).toFixed(2)} J/tok` : `上限 ${limW.toFixed(1)} W`;
    document.getElementById("kpiPowerSub").textContent = jTok;

    const hm = st.host_memory || {};
    const cpuPct = st.cpu_util_pct ?? 0;
    document.getElementById("kpiHost").textContent = `${cpuPct.toFixed(0)}% / ${hm.ram_load_pct || 0}%`;
    document.getElementById("kpiHostSub").textContent = `RAM ${hm.ram_used_gib || 0} / ${hm.ram_total_gib || 64} GiB`;

    // Host bar
    document.getElementById("cpuPctText").textContent = `${cpuPct.toFixed(1)}%`;
    document.getElementById("cpuBar").style.width = `${Math.min(100, cpuPct)}%`;
    document.getElementById("ramPctText").textContent = `${hm.ram_used_gib || 0} / ${hm.ram_total_gib || 64} GiB (${hm.ram_load_pct || 0}%)`;
    document.getElementById("ramBar").style.width = `${hm.ram_load_pct || 0}%`;
    document.getElementById("ramDetailText").textContent = `空きメモリ: ${hm.ram_free_gib || 0} GiB (DDR5-4800 / 実測 63.3 GB/s)`;
    document.getElementById("hostSummaryText").textContent = `CPU ${cpuPct.toFixed(1)}% | RAM ${hm.ram_used_gib || 0} GiB`;

    renderGpuCards(gpus);
    renderTopology(st);

    // Active command line box
    if (cfg.cmd) {
      document.getElementById("activeCmdBox").textContent = cfg.cmd.join(" ");
    } else {
      document.getElementById("activeCmdBox").textContent = "未ロード";
    }

    // Charts
    const hist = tel.history || [];
    if (currentTab === "dashboard") {
      drawLineChart("chartUtil", [
        { color: "#38bdf8", data: hist.map((h) => h.gpus?.[0]?.util_pct ?? 0) },
        { color: "#a78bfa", data: hist.map((h) => h.gpus?.[1]?.util_pct ?? 0) },
        { color: "#34d399", data: hist.map((h) => h.cpu_util_pct ?? 0) },
      ], 100, "%");

      drawLineChart("chartVram", [
        { color: "#38bdf8", data: hist.map((h) => (h.gpus?.[0]?.vram_used_mib ?? 0) / 1024) },
        { color: "#a78bfa", data: hist.map((h) => (h.gpus?.[1]?.vram_used_mib ?? 0) / 1024) },
      ], 16, "GiB");

      drawLineChart("chartPower", [
        { color: "#38bdf8", data: hist.map((h) => h.gpus?.[0]?.power_draw_w ?? 0) },
        { color: "#a78bfa", data: hist.map((h) => h.gpus?.[1]?.power_draw_w ?? 0) },
      ], 240, "W");

      drawLineChart("chartPcie", [
        { color: "#38bdf8", data: hist.map((h) => (h.gpus?.[0]?.pcie_rx_mbs ?? 0) + (h.gpus?.[0]?.pcie_tx_mbs ?? 0)) },
        { color: "#fbbf24", data: hist.map((h) => (h.gpus?.[1]?.pcie_rx_mbs ?? 0) + (h.gpus?.[1]?.pcie_tx_mbs ?? 0)) },
      ], null, "MB/s");
    }

    if (currentTab === "logs") refreshLogs();
  } catch (e) {
    const pill = document.getElementById("topStatePill");
    pill.className = "pill bad";
    pill.innerHTML = `<span class="dot"></span>サーバー未接続`;
  }
}

/* ---------- Models & Profiles Management ---------- */

async function loadProfiles() {
  const data = await apiJson("/nine/profiles");
  profilesMap = data.profiles || {};
  const active = data.active || "BALANCED";
  const grid = document.getElementById("profileCardsGrid");
  const sel = document.getElementById("cfgProfile");
  sel.innerHTML = "";
  grid.innerHTML = "";

  for (const [key, p] of Object.entries(profilesMap)) {
    const opt = document.createElement("option");
    opt.value = key; opt.textContent = key;
    if (key === active) opt.selected = true;
    sel.appendChild(opt);

    const card = document.createElement("div");
    card.className = `pcard ${key === active ? "selected" : ""}`;
    card.dataset.key = key;
    card.innerHTML = `
      <div class="pname"><span>${key}</span><span class="chip">${p.split_mode || "tensor"} ${p.tensor_split || ""}</span></div>
      <div class="pdesc">${p.description}</div>
      <div class="ptags">
        <span class="chip">Ctx ${(p.ctx / 1024).toFixed(0)}K</span>
        <span class="chip purple">KV ${p.kv_global}/${p.kv_swa}</span>
        ${p.use_dflash ? `<span class="chip green">DFlash n=${p.draft_n_max}</span>` : `<span class="chip amber">Draft OFF</span>`}
        ${p.use_g256 ? `<span class="chip amber">Q4_G256</span>` : ""}
      </div>`;
    card.onclick = () => selectProfilePreset(key);
    grid.appendChild(card);
  }
  selectProfilePreset(active, false);
}

function selectProfilePreset(key, showNotice = true) {
  const p = profilesMap[key];
  if (!p) return;
  document.querySelectorAll(".pcard").forEach((c) => c.classList.toggle("selected", c.dataset.key === key));
  document.getElementById("cfgProfile").value = key;
  document.getElementById("cfgSplitMode").value = p.split_mode || "tensor";
  document.getElementById("cfgTensorSplit").value = p.tensor_split || "65,35";
  document.getElementById("cfgCtx").value = String(p.ctx || 32768);
  document.getElementById("cfgKvGlobal").value = p.kv_global || "q4_1";
  document.getElementById("cfgKvSwa").value = p.kv_swa || "f16";
  document.getElementById("cfgDraftLen").value = p.use_dflash ? String(p.draft_n_max || 8) : "0";
  document.getElementById("cfgG256").checked = Boolean(p.use_g256);
  document.getElementById("cfgVision").checked = Boolean(p.use_vision);
  if (showNotice) toast(`プリセット ${key} をフォームへ反映しました（「ロード / 切替」で適用）`);
}

async function loadLocalModels(force = false) {
  const data = await apiJson(`/nine/models/local${force ? "?refresh=1" : ""}`);
  localModels = data.models || [];
  const sel = document.getElementById("modelSelect");
  sel.innerHTML = "";
  for (const m of localModels) {
    const opt = document.createElement("option");
    opt.value = m.path;
    const tag = `${m.name} (${m.size_gib} GiB | ${m.arch_hint}${m.has_dflash ? " | DFlash可" : ""})`;
    opt.textContent = tag;
    if (m.is_default) opt.selected = true;
    sel.appendChild(opt);
  }
  if (force) toast(`${localModels.length} 件のローカル GGUF モデルを検出しました`);
}

async function applyCustomLoad() {
  const draftLen = parseInt(document.getElementById("cfgDraftLen").value, 10);
  const splitModeVal = document.getElementById("cfgSplitMode").value;
  const payload = {
    async: true,
    model: document.getElementById("modelSelect").value,
    profile: document.getElementById("cfgProfile").value,
    ctx: parseInt(document.getElementById("cfgCtx").value, 10),
    kv_global: document.getElementById("cfgKvGlobal").value,
    kv_swa: document.getElementById("cfgKvSwa").value,
    use_dflash: draftLen > 0,
    draft_n_max: draftLen,
    draft_dev: document.getElementById("cfgDraftDev").value,
    use_g256: document.getElementById("cfgG256").checked,
    use_vision: document.getElementById("cfgVision").checked,
  };
  if (splitModeVal !== "auto") {
    payload.split_mode = splitModeVal;
    payload.tensor_split = document.getElementById("cfgTensorSplit").value.trim() || "65,35";
  }

  try {
    await apiJson("/nine/load", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload),
    });
    toast("モデル切替を開始しました（完了まで約 8〜10 秒）");
    refreshLive();
  } catch (e) {
    toast(`ロード開始エラー: ${e.message}`, "bad");
  }
}

async function quickReloadModel() {
  const cfg = lastStatus?.active_config || {};
  const payload = {
    async: true,
    profile: cfg.profile || "BALANCED",
  };
  if (cfg.model) payload.model = cfg.model;
  try {
    await apiJson("/nine/load", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload),
    });
    toast("エンジンを再読込しています...");
    refreshLive();
  } catch (e) {
    toast(`再読込失敗: ${e.message}`, "bad");
  }
}

async function unloadModel() {
  try {
    await apiJson("/nine/unload", { method: "POST" });
    toast("モデルをアンロードし VRAM を解放しました");
    refreshLive();
  } catch (e) {
    toast(`アンロード失敗: ${e.message}`, "bad");
  }
}

function openKillModal() {
  const m = document.getElementById("killModal");
  if (m) m.style.display = "flex";
}

function closeKillModal() {
  const m = document.getElementById("killModal");
  if (m) m.style.display = "none";
}

async function confirmKillServer(fullShutdown) {
  closeKillModal();
  if (!fullShutdown) {
    await unloadModel();
    return;
  }
  try {
    if (chatAbortCtrl) { chatAbortCtrl.abort(); chatAbortCtrl = null; }
    if (pollTimer) { clearInterval(pollTimer); pollTimer = null; }
    await apiJson("/nine/shutdown", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ kill_engine: true }),
    });
    const ov = document.getElementById("killedOverlay");
    if (ov) ov.style.display = "flex";
    const pill = document.getElementById("topStatePill");
    if (pill) { pill.className = "pill bad"; pill.textContent = "停止済み"; }
  } catch (e) {
    toast(`停止要求失敗: ${e.message}`, "bad");
  }
}

/* ---------- Streaming SSE Chat ---------- */

function usePreset(text) {
  document.getElementById("chatInput").value = text;
  sendStreamChat();
}

function clearChat() {
  chatHistory = [];
  document.getElementById("chatMessages").innerHTML = `<div class="muted">会話履歴をクリアしました。</div>`;
  document.getElementById("chatLiveTps").textContent = "待機中";
}

function abortStreamChat() {
  if (chatAbortCtrl) {
    chatAbortCtrl.abort();
    chatAbortCtrl = null;
    toast("生成を中断しました", "bad");
  }
}

function fmtBytes(n) {
  if (!n || n < 1024) return `${n || 0} B`;
  if (n < 1024 * 1024) return `${(n / 1024).toFixed(1)} KiB`;
  return `${(n / (1024 * 1024)).toFixed(2)} MiB`;
}

function fileToBase64(file) {
  return new Promise((resolve, reject) => {
    const reader = new FileReader();
    reader.onload = () => {
      const s = String(reader.result || "");
      const idx = s.indexOf(",");
      resolve(idx >= 0 ? s.slice(idx + 1) : s);
    };
    reader.onerror = () => reject(reader.error || new Error("File read failed"));
    reader.readAsDataURL(file);
  });
}

function escHtml(s) {
  return String(s || "").replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));
}

function renderChatAttachments() {
  const bar = document.getElementById("chatAttachBar");
  const vHint = document.getElementById("chatVisionHint");
  if (!bar) return;
  if (!pendingAttachments.length) {
    bar.style.display = "none";
    bar.innerHTML = "";
    if (vHint) vHint.classList.remove("show");
    return;
  }
  bar.style.display = "flex";
  bar.innerHTML = "";
  let hasImage = false;
  pendingAttachments.forEach((att, idx) => {
    if (att.analysis?.kind === "image" && att.analysis?.image_data_url) hasImage = true;
    const chip = document.createElement("div");
    chip.className = "attach-chip";
    if (att.analysis?.image_data_url) {
      const img = document.createElement("img");
      img.src = att.analysis.image_data_url;
      img.alt = att.filename;
      chip.appendChild(img);
    } else {
      const ico = document.createElement("span");
      ico.textContent = att.analysis?.kind === "pdf" ? "📕" : att.analysis?.kind === "table" ? "📊" : att.analysis?.kind === "model3d" ? "🧊" : "📄";
      chip.appendChild(ico);
    }
    const label = document.createElement("span");
    label.textContent = `${att.filename} (${fmtBytes(att.analysis?.size_bytes)})`;
    chip.appendChild(label);

    const bAna = document.createElement("button");
    bAna.className = "btn secondary sm";
    bAna.textContent = "解析";
    bAna.onclick = () => showAnalysisCard(att.analysis);
    chip.appendChild(bAna);

    if (att.analysis?.text_extracted) {
      const bLearn = document.createElement("button");
      bLearn.className = "btn ok sm";
      bLearn.textContent = att.learned ? "済" : "学習";
      bLearn.disabled = Boolean(att.learned);
      bLearn.onclick = () => learnPendingAttachment(idx);
      chip.appendChild(bLearn);
    }

    const bRm = document.createElement("button");
    bRm.className = "btn danger sm";
    bRm.textContent = "✕";
    bRm.onclick = () => { pendingAttachments.splice(idx, 1); renderChatAttachments(); };
    chip.appendChild(bRm);
    bar.appendChild(chip);
  });
  const visionOn = Boolean(lastStatus?.active_config?.use_vision);
  if (vHint) vHint.classList.toggle("show", hasImage && !visionOn);
}

function showAnalysisCard(analysis) {
  if (!analysis) return;
  const card = document.getElementById("knowAnalysisCard");
  const title = document.getElementById("knowAnalysisTitle");
  const out = document.getElementById("knowAnalysisOut");
  if (!card || !out) return;
  card.style.display = "block";
  title.textContent = `— ${analysis.summary || analysis.filename}`;
  const clean = { ...analysis };
  delete clean.image_data_url;
  delete clean.text_extracted;
  out.textContent = JSON.stringify(clean, null, 2);
  switchTab("knowledge");
}

async function quickSwitchVision() {
  try {
    await apiJson("/nine/load", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ async: true, profile: "VISION" }),
    });
    toast("VISION プロファイル (mmproj) へ切り替え中...");
    refreshLive();
  } catch (e) {
    toast(`VISION 切替失敗: ${e.message}`, "bad");
  }
}

async function handleChatFilesSelected(fileList) {
  const files = Array.from(fileList || []);
  for (const f of files) {
    try {
      const b64 = await fileToBase64(f);
      const res = await apiJson("/nine/files/analyze", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ filename: f.name, content_base64: b64, mime_type: f.type || undefined, save: true }),
      });
      pendingAttachments.push({ filename: f.name, b64, mime_type: f.type || "", analysis: res.analysis, saved: res.saved, learned: false });
      toast(`添付・解析完了: ${f.name}`);
    } catch (e) {
      toast(`添付エラー (${f.name}): ${e.message}`, "bad");
    }
  }
  renderChatAttachments();
}

async function learnPendingAttachment(idx) {
  const att = pendingAttachments[idx];
  if (!att) return;
  try {
    const col = document.getElementById("chatRagCollection")?.value.trim() || "default";
    const res = await apiJson("/nine/knowledge/learn", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        filename: att.filename,
        content_base64: att.b64,
        mime_type: att.mime_type || undefined,
        collection: col,
        save: false,
      }),
    });
    att.learned = true;
    renderChatAttachments();
    toast(`学習完了 (${res.learned.status}): ${att.filename} → ${res.learned.chunk_count} チャンク`);
  } catch (e) {
    toast(`学習エラー: ${e.message}`, "bad");
  }
}

async function sendStreamChat() {
  const inputEl = document.getElementById("chatInput");
  const text = inputEl.value.trim();
  const atts = [...pendingAttachments];
  if (!text && !atts.length) return;

  const box = document.getElementById("chatMessages");
  if (!chatHistory.length) box.innerHTML = "";

  // Build prompt payload combining text, RAG hits, extracted file text, and Vision image_url parts
  let displayPrompt = text || "(添付ファイルを解析してください)";
  let promptParts = [];
  if (atts.length) {
    const attSections = atts.map((a) => {
      const an = a.analysis || {};
      let sec = `### 添付ファイル: ${an.filename || a.filename}\n- 概要: ${an.summary || ""}\n`;
      if (an.extraction_note) sec += `- 注記: ${an.extraction_note}\n`;
      if (an.outline && an.outline.length) sec += `- 構造: ${an.outline.slice(0, 12).join(", ")}\n`;
      if (an.stats?.table?.schema) sec += `- 列スキーマ: ${JSON.stringify(an.stats.table.schema.slice(0, 16))}\n`;
      if (an.text_extracted) {
        const snippet = an.text_extracted.length > 18000 ? an.text_extracted.slice(0, 18000) + "\n...(省略)" : an.text_extracted;
        sec += `\n\`\`\`\n${snippet}\n\`\`\``;
      }
      return sec;
    });
    promptParts.push(attSections.join("\n\n"));
  }
  let ragSources = [];
  if (document.getElementById("chatUseRag")?.checked && text) {
    try {
      const col = encodeURIComponent(document.getElementById("chatRagCollection")?.value.trim() || "");
      const rdata = await apiJson(`/nine/knowledge?q=${encodeURIComponent(text)}&top_k=4${col ? `&collection=${col}` : ""}`);
      if (rdata.hits && rdata.hits.length) {
        ragSources = rdata.hits.map((h) => `${h.title} (${h.score})`);
        const ragTxt = rdata.hits.map((h, i) => `[出典${i + 1}: ${h.title} / ${h.section} | score=${h.score}]\n${h.content}`).join("\n\n");
        promptParts.unshift(`### 参照知識ベース（RAG 学習済み情報）\n${ragTxt}`);
      }
    } catch {}
  }

  const combinedText = (promptParts.length ? promptParts.join("\n\n") + "\n\n---\n\n" : "") + displayPrompt;
  const imgUrls = atts.map((a) => a.analysis?.image_data_url).filter(Boolean);
  const userMsgContent = imgUrls.length
    ? [{ type: "text", text: combinedText }, ...imgUrls.map((u) => ({ type: "image_url", image_url: { url: u } }))]
    : combinedText;

  chatHistory.push({ role: "user", content: userMsgContent });
  inputEl.value = "";
  pendingAttachments = [];
  renderChatAttachments();

  const userDiv = document.createElement("div");
  userDiv.className = "msg user";
  userDiv.textContent = displayPrompt + (atts.length ? `\n📎 添付: ${atts.map((a) => a.filename).join(", ")}` : "") + (ragSources.length ? `\n📚 RAG: ${ragSources.join(", ")}` : "");
  if (imgUrls.length) {
    const imgWrap = document.createElement("div");
    imgWrap.className = "msg-imgs";
    imgUrls.forEach((u) => { const im = document.createElement("img"); im.src = u; imgWrap.appendChild(im); });
    userDiv.appendChild(imgWrap);
  }
  box.appendChild(userDiv);

  const botDiv = document.createElement("div");
  botDiv.className = "msg assistant";
  const reasonDetails = document.createElement("details");
  reasonDetails.style.display = "none";
  reasonDetails.innerHTML = `<summary>思考プロセス (reasoning_content)</summary><div class="rbody"></div>`;
  const contentDiv = document.createElement("div");
  contentDiv.textContent = "生成中...";
  const metaDiv = document.createElement("div");
  metaDiv.className = "mmeta";
  metaDiv.textContent = "計測中...";
  botDiv.appendChild(reasonDetails);
  botDiv.appendChild(contentDiv);
  botDiv.appendChild(metaDiv);
  box.appendChild(botDiv);
  box.scrollTop = box.scrollHeight;

  const btnSend = document.getElementById("btnChatSend");
  const btnStop = document.getElementById("btnChatStop");
  btnSend.disabled = true;
  btnStop.disabled = false;
  chatAbortCtrl = new AbortController();

  const sysMsg = document.getElementById("chatSystem").value.trim();
  const messages = sysMsg ? [{ role: "system", content: sysMsg }, ...chatHistory] : [...chatHistory];

  const payload = {
    messages,
    temperature: parseFloat(document.getElementById("chatTemp").value),
    max_tokens: parseInt(document.getElementById("chatMaxTok").value, 10),
    stream: true,
    stream_options: { include_usage: true },
    chat_template_kwargs: { reasoning_effort: document.getElementById("chatReasoning").value },
  };

  let accContent = "";
  let accReason = "";
  let lastTimings = null;
  let tokCount = 0;
  const t0 = performance.now();
  let tFirst = null;

  try {
    const resp = await fetch("/v1/chat/completions", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload),
      signal: chatAbortCtrl.signal,
    });
    if (!resp.ok) {
      const errTxt = await resp.text();
      throw new Error(`HTTP ${resp.status}: ${errTxt}`);
    }
    const reader = resp.body.getReader();
    const dec = new TextDecoder("utf-8");
    let buf = "";

    while (true) {
      const { value, done } = await reader.read();
      if (done) break;
      buf += dec.decode(value, { stream: true });
      const lines = buf.split("\n");
      buf = lines.pop() || "";

      for (const raw of lines) {
        const ln = raw.trim();
        if (!ln.startsWith("data:")) continue;
        const body = ln.slice(5).trim();
        if (!body || body === "[DONE]") continue;
        try {
          const obj = JSON.parse(body);
          const delta = obj.choices?.[0]?.delta;
          if (delta) {
            if (delta.reasoning_content) {
              if (!tFirst) tFirst = performance.now();
              accReason += delta.reasoning_content;
              reasonDetails.style.display = "block";
              reasonDetails.querySelector(".rbody").textContent = accReason;
              tokCount++;
            }
            if (delta.content) {
              if (!tFirst) tFirst = performance.now();
              accContent += delta.content;
              contentDiv.textContent = accContent;
              tokCount++;
            }
            const elapsed = Math.max(0.05, (performance.now() - (tFirst || t0)) / 1000);
            document.getElementById("chatLiveTps").textContent = `ライブ ${(tokCount / elapsed).toFixed(1)} tok/s`;
            box.scrollTop = box.scrollHeight;
          }
          if (obj.timings) lastTimings = obj.timings;
        } catch {}
      }
    }

    if (!accContent && accReason) contentDiv.textContent = "（思考プロセス内に出力あり）";
    chatHistory.push({ role: "assistant", content: accContent || accReason });

    const totS = (performance.now() - t0) / 1000;
    const ttftMs = tFirst ? (tFirst - t0) : totS * 1000;
    if (lastTimings) {
      const acc = lastTimings.draft_n > 0 ? ` | DFlash ${lastTimings.draft_n_accepted}/${lastTimings.draft_n} (${((lastTimings.draft_n_accepted / lastTimings.draft_n) * 100).toFixed(1)}%)` : "";
      metaDiv.textContent = `TTFT ${ttftMs.toFixed(0)}ms | Prefill ${(lastTimings.prompt_per_second || 0).toFixed(1)} t/s | Decode ${(lastTimings.predicted_per_second || 0).toFixed(2)} t/s${acc} | 合計 ${totS.toFixed(2)}s`;
      document.getElementById("chatLiveTps").textContent = `直近 ${(lastTimings.predicted_per_second || 0).toFixed(2)} tok/s`;
    } else {
      metaDiv.textContent = `TTFT ${ttftMs.toFixed(0)}ms | 合計 ${totS.toFixed(2)}s`;
    }
    refreshLive();
  } catch (e) {
    if (e.name !== "AbortError") {
      contentDiv.textContent = `エラー: ${e.message}`;
      metaDiv.textContent = "失敗";
    } else {
      metaDiv.textContent = "ユーザーにより中断";
    }
  } finally {
    btnSend.disabled = false;
    btnStop.disabled = true;
    chatAbortCtrl = null;
  }
}

/* ---------- File Analysis & Knowledge Learning Tab ---------- */

async function handleKnowledgeFiles(fileList) {
  const files = Array.from(fileList || []);
  const col = document.getElementById("knowCollection")?.value.trim() || "default";
  const tags = (document.getElementById("knowTags")?.value || "").split(",").map((s) => s.trim()).filter(Boolean);
  const autoLearn = Boolean(document.getElementById("knowAutoLearn")?.checked);

  for (const f of files) {
    try {
      const b64 = await fileToBase64(f);
      const anaRes = await apiJson("/nine/files/analyze", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ filename: f.name, content_base64: b64, mime_type: f.type || undefined, save: true }),
      });
      const card = document.getElementById("knowAnalysisCard");
      const title = document.getElementById("knowAnalysisTitle");
      const out = document.getElementById("knowAnalysisOut");
      card.style.display = "block";
      title.textContent = `— ${anaRes.analysis.summary || f.name}`;
      const clean = { ...anaRes.analysis };
      delete clean.image_data_url;
      delete clean.text_extracted;
      out.textContent = JSON.stringify(clean, null, 2);

      if (autoLearn && anaRes.analysis.text_extracted) {
        const lRes = await apiJson("/nine/knowledge/learn", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ filename: f.name, content_base64: b64, mime_type: f.type || undefined, collection: col, tags, save: false }),
        });
        toast(`解析＆学習完了 (${lRes.learned.status}): ${f.name} (${lRes.learned.chunk_count} チャンク)`);
      } else {
        toast(`解析・保存完了: ${f.name}`);
      }
    } catch (e) {
      toast(`処理エラー (${f.name}): ${e.message}`, "bad");
    }
  }
  refreshKnowledge();
}

async function learnKnowledgeNote() {
  const title = document.getElementById("knowNoteTitle").value.trim() || "学習メモ";
  const text = document.getElementById("knowNoteBody").value.trim();
  if (!text) return toast("学習するテキストを入力してください", "bad");
  const col = document.getElementById("knowCollection")?.value.trim() || "default";
  const tags = (document.getElementById("knowTags")?.value || "").split(",").map((s) => s.trim()).filter(Boolean);
  try {
    const res = await apiJson("/nine/knowledge/learn", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ title, text, collection: col, tags }),
    });
    document.getElementById("knowNoteBody").value = "";
    toast(`メモを学習しました (${res.learned.chunk_count} チャンク)`);
    refreshKnowledge();
  } catch (e) {
    toast(`メモ学習失敗: ${e.message}`, "bad");
  }
}

async function refreshKnowledge() {
  try {
    const colSel = document.getElementById("knowFilterCol");
    const curCol = colSel?.value || "";
    const q = document.getElementById("knowSearchInput")?.value.trim() || "";
    const [kData, fData] = await Promise.all([
      apiJson(`/nine/knowledge?${new URLSearchParams({ ...(q ? { q } : {}), ...(curCol ? { collection: curCol } : {}), top_k: "8" })}`),
      apiJson("/nine/files"),
    ]);

    const st = kData.stats || {};
    document.getElementById("knowStatsPill").textContent = `${st.document_count || 0} docs / ${st.chunk_count || 0} chunks`;

    if (colSel) {
      const cols = (st.collections || []).map((c) => c.collection);
      colSel.innerHTML = `<option value="">全コレクション</option>` + cols.map((c) => `<option value="${escHtml(c)}" ${c === curCol ? "selected" : ""}>${escHtml(c)}</option>`).join("");
    }

    const hitsBox = document.getElementById("knowSearchHits");
    if (q && kData.hits && kData.hits.length) {
      hitsBox.innerHTML = kData.hits.map((h) => `<div class="hit-card"><div class="hit-head"><span>${escHtml(h.title)} — ${escHtml(h.section)}</span><span>score ${h.score}</span></div><div>${escHtml(h.content.slice(0, 260))}${h.content.length > 260 ? "..." : ""}</div></div>`).join("");
    } else if (q) {
      hitsBox.innerHTML = `<div class="muted">該当するチャンクがありません。</div>`;
    } else {
      hitsBox.innerHTML = "";
    }

    const docsBody = document.getElementById("knowDocsBody");
    docsBody.innerHTML = (kData.documents || []).map((d) => `
      <tr>
        <td title="${escHtml(d.source_uri)}">${escHtml(d.title)}</td>
        <td class="mono">${escHtml(d.collection)}</td>
        <td class="mono">${d.chunk_count}</td>
        <td class="mono">${d.char_count}</td>
        <td><button class="btn danger sm" onclick="deleteKnowDoc(${d.id})">削除</button></td>
      </tr>`).join("") || `<tr><td colspan="5" class="muted">まだ学習済みドキュメントはありません。</td></tr>`;

    const filesBody = document.getElementById("knowFilesBody");
    filesBody.innerHTML = (fData.files || []).map((f) => `
      <tr>
        <td title="${escHtml(f.summary)}">${escHtml(f.filename)}</td>
        <td class="mono">${escHtml(f.kind)}</td>
        <td class="mono">${fmtBytes(f.size_bytes)}</td>
        <td class="mono">${escHtml(f.extraction_status)}</td>
        <td><button class="btn danger sm" onclick="deleteSavedFile(${f.id})">削除</button></td>
      </tr>`).join("") || `<tr><td colspan="5" class="muted">まだ添付ファイル履歴はありません。</td></tr>`;
  } catch (e) {
    toast(`知識ベース読込失敗: ${e.message}`, "bad");
  }
}

let _knowSearchTimer = null;
function searchKnowledge() {
  clearTimeout(_knowSearchTimer);
  _knowSearchTimer = setTimeout(refreshKnowledge, 180);
}

async function deleteKnowDoc(id) {
  try {
    await apiJson(`/nine/knowledge/${id}`, { method: "DELETE" });
    toast("学習ドキュメントを削除しました");
    refreshKnowledge();
  } catch (e) {
    toast(`削除失敗: ${e.message}`, "bad");
  }
}

async function deleteSavedFile(id) {
  try {
    await apiJson(`/nine/files/${id}`, { method: "DELETE" });
    toast("保存ファイルを削除しました");
    refreshKnowledge();
  } catch (e) {
    toast(`削除失敗: ${e.message}`, "bad");
  }
}

/* ---------- Benchmarks Tab ---------- */

async function loadBenchmarks() {
  const data = await apiJson("/nine/benchmarks");
  lastBenchData = data;

  const chats = (data.chat_benchmarks || []).map((c) => ({
    label: c.label,
    avg: c.decode_tps?.avg || 0,
    med: c.decode_tps?.median || 0,
    max: c.decode_tps?.max || 0,
    ttft: c.ttft_ms?.median || 0,
    acc: c.draft_acceptance_rate?.avg ?? null,
    jtok: c.energy_j_per_decode_token || 0,
    g0: c.telemetry?.gpus?.[0]?.peak_vram_used_mib || 0,
    g1: c.telemetry?.gpus?.[1]?.peak_vram_used_mib || 0,
  })).sort((a, b) => b.avg - a.avg);

  drawBenchBarChart("chartBenchChat", chats);

  document.getElementById("chatBenchBody").innerHTML = chats.length
    ? chats.map((r, i) => `<tr class="${i === 0 ? "highlight" : ""}">
        <td class="mono">${r.label}</td>
        <td><b>${r.avg.toFixed(2)}</b></td>
        <td>${r.med.toFixed(2)}</td>
        <td>${r.max.toFixed(2)}</td>
        <td>${r.ttft.toFixed(0)} ms</td>
        <td>${r.acc != null ? (r.acc * 100).toFixed(1) + "%" : "-"}</td>
        <td>${r.jtok.toFixed(2)}</td>
        <td>${r.g0 ? (r.g0 / 1024).toFixed(2) + " GiB" : "-"}</td>
        <td>${r.g1 ? (r.g1 / 1024).toFixed(2) + " GiB" : "-"}</td>
      </tr>`).join("")
    : `<tr><td colspan="9" class="muted">データなし</td></tr>`;

  const rows = [];
  for (const b of (data.benchmarks || [])) {
    for (const c of (b.cases || [])) {
      const gs = c.telemetry?.gpus || [];
      const acc = c.draft_acceptance_rate?.avg != null ? `${(c.draft_acceptance_rate.avg * 100).toFixed(1)}%` : "-";
      rows.push(`<tr>
        <td class="mono">${b.label}</td>
        <td>${c.actual_prompt_tokens_avg || c.target_prompt_tokens}</td>
        <td>${c.prefill_tps ? c.prefill_tps.median.toFixed(1) : "-"}</td>
        <td><b>${c.decode_tps ? c.decode_tps.median.toFixed(2) : "-"}</b></td>
        <td>${c.ttft_ms ? c.ttft_ms.median.toFixed(0) : "-"}</td>
        <td>${acc}</td>
        <td>${gs[0] ? gs[0].peak_vram_used_mib.toFixed(0) + " MiB" : "-"}</td>
        <td>${gs[1] ? gs[1].peak_vram_used_mib.toFixed(0) + " MiB" : "-"}</td>
        <td>${c.energy_j_per_decode_token != null ? c.energy_j_per_decode_token.toFixed(2) : "-"}</td>
      </tr>`);
    }
  }
  document.getElementById("allBenchBody").innerHTML = rows.length ? rows.join("") : `<tr><td colspan="9" class="muted">データなし</td></tr>`;
}

/* ---------- Auto-Tuning & Quality Tab ---------- */

async function loadAutotuneHistory() {
  const data = await apiJson("/nine/autotune/history");
  const stBox = document.getElementById("atStatusBox");
  const btn = document.getElementById("btnRunAutotune");
  btn.disabled = Boolean(data.running);
  stBox.textContent = data.running
    ? "⏳ Auto-Tuning 実行中..."
    : (data.last_result?.status ? `直近結果: ${data.last_result.status}` : `記録済み試行: ${(data.runs || []).length} 件`);

  const runs = data.runs || [];
  const bestScore = runs.length ? Math.max(...runs.map((r) => r.score || 0)) : -1;
  document.getElementById("autotuneBody").innerHTML = runs.length
    ? runs.map((r) => `<tr class="${r.score === bestScore ? "highlight" : ""}">
        <td>${r.id}</td>
        <td class="mono">${r.timestamp}</td>
        <td>${r.profile}</td>
        <td class="mono">${r.candidate_name}</td>
        <td class="mono">${r.split_mode} ${r.tensor_split}</td>
        <td class="mono">${r.kv_global}/${r.kv_swa}</td>
        <td>${r.prefill_tps.toFixed(1)}</td>
        <td><b>${r.decode_tps.toFixed(2)}</b></td>
        <td>${r.ttft_ms.toFixed(0)}</td>
        <td class="mono">${r.gpu0_peak_vram_mib.toFixed(0)} / ${r.gpu1_peak_vram_mib.toFixed(0)}</td>
        <td><b>${r.score.toFixed(2)}</b></td>
      </tr>`).join("")
    : `<tr><td colspan="11" class="muted">まだ履歴がありません</td></tr>`;
}

async function triggerAutotune() {
  const profile = document.getElementById("atProfile").value;
  try {
    await apiJson("/nine/autotune", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ profile }),
    });
    toast(`Auto-Tuning (${profile}) を開始しました`);
    loadAutotuneHistory();
  } catch (e) {
    toast(`Auto-Tuning 開始失敗: ${e.message}`, "bad");
  }
}

async function refreshQuality() {
  const data = await apiJson("/nine/quality");
  const badge = document.getElementById("qualityStatusBadge");
  document.getElementById("btnRunQualityQuick").disabled = Boolean(data.running);
  document.getElementById("btnRunQualityFull").disabled = Boolean(data.running);
  if (data.running) {
    badge.className = "pill warn";
    badge.textContent = "検証実行中...";
    return;
  }
  const r = data.result || {};
  if (r.checks) {
    const ok = r.passed === r.total;
    badge.className = `pill ${ok ? "ok" : "warn"}`;
    badge.textContent = `${r.passed} / ${r.total} PASS`;
    document.getElementById("qualityResultsList").innerHTML = r.checks.map((c) => `
      <div style="display:flex;justify-content:space-between;padding:5px 0;border-bottom:1px solid var(--border);font-size:0.82rem;">
        <span class="mono">${c.name} <span class="muted">[${c.tier || "check"}]</span></span>
        <span>${c.passed ? "✅ PASS" : "❌ FAIL"} ${c.timings?.predicted_per_second ? `(${c.timings.predicted_per_second.toFixed(1)} t/s)` : ""}</span>
      </div>`).join("");
  } else {
    badge.className = "pill muted";
    badge.textContent = "未実行";
  }
}

async function triggerQuality(quick) {
  try {
    await apiJson("/nine/quality", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ quick }),
    });
    toast(quick ? "クイック品質診断を開始しました" : "フル品質診断（10項目）を開始しました");
    refreshQuality();
  } catch (e) {
    toast(`品質診断エラー: ${e.message}`, "bad");
  }
}

/* ---------- Logs & Hardware Tab ---------- */

async function refreshLogs() {
  const src = document.getElementById("logSource").value;
  const lines = document.getElementById("logLines").value;
  try {
    const data = await apiJson(`/nine/logs?source=${src}&lines=${lines}`);
    const box = document.getElementById("logViewer");
    box.textContent = (data.lines && data.lines.length) ? data.lines.join("\n") : "（ログ出力なし）";
    box.scrollTop = box.scrollHeight;
  } catch {}
}

async function loadHardwareSummary() {
  try {
    const data = await apiJson("/nine/hardware");
    document.getElementById("hwProfileBox").textContent = JSON.stringify(data.profile || {}, null, 2);
  } catch {}
}

/* ---------- Init & Polling ---------- */

function resetPolling() {
  if (pollTimer) clearInterval(pollTimer);
  const ms = parseInt(document.getElementById("pollIntervalSel").value, 10);
  if (ms > 0) pollTimer = setInterval(refreshLive, ms);
}

document.getElementById("pollIntervalSel").addEventListener("change", resetPolling);
document.getElementById("chatInput").addEventListener("keydown", (e) => {
  if (e.ctrlKey && e.key === "Enter") { e.preventDefault(); sendStreamChat(); }
});
document.getElementById("chatInput").addEventListener("paste", (e) => {
  const items = Array.from(e.clipboardData?.items || []);
  const files = items.filter((it) => it.kind === "file").map((it) => it.getAsFile()).filter(Boolean);
  if (files.length) {
    handleChatFilesSelected(files);
  }
});
function wireDropZone(elId, handler) {
  const el = document.getElementById(elId);
  if (!el) return;
  el.addEventListener("dragover", (e) => { e.preventDefault(); el.classList.add("drop-active"); });
  el.addEventListener("dragleave", () => el.classList.remove("drop-active"));
  el.addEventListener("drop", (e) => {
    e.preventDefault();
    el.classList.remove("drop-active");
    if (e.dataTransfer?.files?.length) handler(e.dataTransfer.files);
  });
}
wireDropZone("chatDropZone", handleChatFilesSelected);
wireDropZone("knowDropZone", handleKnowledgeFiles);
window.addEventListener("resize", () => {
  if (currentTab === "dashboard") refreshLive();
  if (currentTab === "benchmarks" && lastBenchData) loadBenchmarks();
});
if (typeof ResizeObserver !== "undefined") {
  let _roTimer = null;
  const ro = new ResizeObserver(() => {
    clearTimeout(_roTimer);
    _roTimer = setTimeout(() => {
      if (currentTab === "dashboard") refreshLive();
      if (currentTab === "benchmarks" && lastBenchData) loadBenchmarks();
    }, 120);
  });
  document.querySelectorAll(".chart-box").forEach((el) => ro.observe(el));
}

(async function init() {
  await Promise.all([loadProfiles(), loadLocalModels(false), loadHardwareSummary()]);
  await refreshLive();
  resetPolling();
})();
