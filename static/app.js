/* ==========================================================================
   LLM Pulse — Real-Time Chat & OpenTelemetry Observability Console
   ========================================================================== */

(() => {
  "use strict";

  const state = {
    mode: "normal",
    stream: true,
    busy: false,
    abortController: null,
    timerHandle: null,
    records: [], // newest-first telemetry records for KPIs, chart, inspector, feed
    selectedTraceId: null,
  };

  // DOM References
  const el = {
    apiStatusPill: document.getElementById("apiStatusPill"),
    apiStatusLabel: document.getElementById("apiStatusLabel"),
    cacheStatusLabel: document.getElementById("cacheStatusLabel"),
    themeToggleBtn: document.getElementById("themeToggleBtn"),
    themeIconSun: document.getElementById("themeIconSun"),
    themeIconMoon: document.getElementById("themeIconMoon"),

    messagesContainer: document.getElementById("messagesContainer"),
    emptyState: document.getElementById("emptyState"),
    messagesList: document.getElementById("messagesList"),
    refreshHistoryBtn: document.getElementById("refreshHistoryBtn"),
    clearChatBtn: document.getElementById("clearChatBtn"),

    chatForm: document.getElementById("chatForm"),
    promptInput: document.getElementById("promptInput"),
    streamToggle: document.getElementById("streamToggle"),
    transportLabel: document.getElementById("transportLabel"),
    sendBtn: document.getElementById("sendBtn"),
    stopBtn: document.getElementById("stopBtn"),
    liveTimer: document.getElementById("liveTimer"),

    kpiRequests: document.getElementById("kpiRequests"),
    kpiRequestsSub: document.getElementById("kpiRequestsSub"),
    kpiAvgLatency: document.getElementById("kpiAvgLatency"),
    kpiAvgTtft: document.getElementById("kpiAvgTtft"),
    kpiTotalTokens: document.getElementById("kpiTotalTokens"),
    kpiTokenSplit: document.getElementById("kpiTokenSplit"),
    kpiSuccessRate: document.getElementById("kpiSuccessRate"),
    kpiFallbacks: document.getElementById("kpiFallbacks"),

    latencyChartWrap: document.getElementById("latencyChartWrap"),
    inspectorStatusBadge: document.getElementById("inspectorStatusBadge"),
    traceInspectorEmpty: document.getElementById("traceInspectorEmpty"),
    traceInspectorBody: document.getElementById("traceInspectorBody"),
    inspTraceId: document.getElementById("inspTraceId"),
    copyTraceBtn: document.getElementById("copyTraceBtn"),
    inspModel: document.getElementById("inspModel"),
    inspRouting: document.getElementById("inspRouting"),
    inspDuration: document.getElementById("inspDuration"),
    inspTtft: document.getElementById("inspTtft"),
    spanReadStep: document.getElementById("spanReadStep"),
    spanReadMeta: document.getElementById("spanReadMeta"),
    spanLlmStep: document.getElementById("spanLlmStep"),
    spanLlmMeta: document.getElementById("spanLlmMeta"),
    spanWriteStep: document.getElementById("spanWriteStep"),
    inspTotalTokens: document.getElementById("inspTotalTokens"),
    barPrompt: document.getElementById("barPrompt"),
    barCompletion: document.getElementById("barCompletion"),
    barThoughts: document.getElementById("barThoughts"),
    inspPromptTok: document.getElementById("inspPromptTok"),
    inspCompTok: document.getElementById("inspCompTok"),
    inspThoughtTok: document.getElementById("inspThoughtTok"),

    circuitList: document.getElementById("circuitList"),
    refreshHealthBtn: document.getElementById("refreshHealthBtn"),
    requestFeed: document.getElementById("requestFeed"),
    feedCount: document.getElementById("feedCount"),
    toast: document.getElementById("toast"),
  };

  // ------------------------------------------------------------------------
  // Utilities
  // ------------------------------------------------------------------------
  let toastTimeout = null;
  function showToast(msg) {
    el.toast.textContent = msg;
    el.toast.classList.add("visible");
    clearTimeout(toastTimeout);
    toastTimeout = setTimeout(() => el.toast.classList.remove("visible"), 2200);
  }

  function escapeHtml(str) {
    return String(str ?? "")
      .replace(/&/g, "&amp;")
      .replace(/</g, "&lt;")
      .replace(/>/g, "&gt;")
      .replace(/"/g, "&quot;")
      .replace(/'/g, "&#39;");
  }

  function renderMarkdown(raw) {
    if (!raw) return "";
    const codeBlocks = [];
    let text = String(raw).replace(/```([\w-]*)\n([\s\S]*?)```/g, (_, _lang, code) => {
      const idx = codeBlocks.length;
      codeBlocks.push(`<pre><code>${escapeHtml(code.trimEnd())}</code></pre>`);
      return `@@CODEBLOCK_${idx}@@`;
    });

    text = escapeHtml(text);

    // Inline code
    text = text.replace(/`([^`\n]+)`/g, "<code>$1</code>");
    // Bold & italic
    text = text.replace(/\*\*([^*\n]+)\*\*/g, "<strong>$1</strong>");
    text = text.replace(/(^|[^*])\*([^*\n]+)\*(?!\*)/g, "$1<em>$2</em>");

    const lines = text.split(/\r?\n/);
    const out = [];
    let inUl = false;
    let inOl = false;

    const closeLists = () => {
      if (inUl) { out.push("</ul>"); inUl = false; }
      if (inOl) { out.push("</ol>"); inOl = false; }
    };

    for (const line of lines) {
      const trimmed = line.trim();
      if (!trimmed) {
        closeLists();
        continue;
      }
      if (/^@@CODEBLOCK_\d+@@$/.test(trimmed)) {
        closeLists();
        out.push(trimmed);
        continue;
      }
      if (/^###\s+/.test(trimmed)) {
        closeLists();
        out.push(`<h4>${trimmed.replace(/^###\s+/, "")}</h4>`);
        continue;
      }
      if (/^##?\s+/.test(trimmed)) {
        closeLists();
        out.push(`<h3>${trimmed.replace(/^##?\s+/, "")}</h3>`);
        continue;
      }
      if (/^[-*•]\s+/.test(trimmed)) {
        if (inOl) { out.push("</ol>"); inOl = false; }
        if (!inUl) { out.push("<ul>"); inUl = true; }
        out.push(`<li>${trimmed.replace(/^[-*•]\s+/, "")}</li>`);
        continue;
      }
      if (/^\d+\.\s+/.test(trimmed)) {
        if (inUl) { out.push("</ul>"); inUl = false; }
        if (!inOl) { out.push("<ol>"); inOl = true; }
        out.push(`<li>${trimmed.replace(/^\d+\.\s+/, "")}</li>`);
        continue;
      }
      closeLists();
      out.push(`<p>${trimmed}</p>`);
    }
    closeLists();

    let html = out.join("");
    codeBlocks.forEach((block, i) => {
      html = html.replace(`@@CODEBLOCK_${i}@@`, block);
    });
    return html;
  }

  function formatSec(val) {
    if (val === null || val === undefined || Number.isNaN(Number(val))) return "—";
    const num = Number(val);
    return num < 1 ? `${Math.round(num * 1000)}ms` : `${num.toFixed(2)}s`;
  }

  function shortTrace(id) {
    if (!id) return "—";
    return id.length > 12 ? `${id.slice(0, 8)}…${id.slice(-4)}` : id;
  }

  function shortModel(name) {
    if (!name) return "—";
    return name.replace(/^gemini-/, "");
  }

  async function copyToClipboard(text, label = "Copied to clipboard") {
    try {
      await navigator.clipboard.writeText(text);
      showToast(label);
    } catch {
      showToast("Copy failed — select manually");
    }
  }

  function scrollToBottom() {
    el.messagesContainer.scrollTop = el.messagesContainer.scrollHeight;
  }

  // ------------------------------------------------------------------------
  // Theme Persistence
  // ------------------------------------------------------------------------
  function applyTheme(theme) {
    document.documentElement.setAttribute("data-theme", theme);
    localStorage.setItem("llm_pulse_theme", theme);
    const isLight = theme === "light";
    el.themeIconSun.classList.toggle("hidden", isLight);
    el.themeIconMoon.classList.toggle("hidden", !isLight);
  }

  const savedTheme = localStorage.getItem("llm_pulse_theme") || "dark";
  applyTheme(savedTheme);

  el.themeToggleBtn.addEventListener("click", () => {
    const current = document.documentElement.getAttribute("data-theme");
    applyTheme(current === "dark" ? "light" : "dark");
  });

  // ------------------------------------------------------------------------
  // Mode & Transport Controls
  // ------------------------------------------------------------------------
  function setMode(mode) {
    state.mode = mode;
    document.querySelectorAll(".seg-btn").forEach((btn) => {
      const isMatch = btn.dataset.mode === mode;
      btn.classList.toggle("active", isMatch);
      btn.setAttribute("aria-pressed", String(isMatch));
    });
  }

  function setStream(enabled) {
    state.stream = Boolean(enabled);
    el.streamToggle.checked = state.stream;
    el.transportLabel.textContent = state.stream ? "POST /chat/stream" : "POST /chat";
  }

  document.querySelectorAll(".seg-btn").forEach((btn) => {
    btn.addEventListener("click", () => setMode(btn.dataset.mode));
  });

  el.streamToggle.addEventListener("change", (e) => setStream(e.target.checked));

  // Auto-resize composer textarea
  function autoResizeTextarea() {
    el.promptInput.style.height = "auto";
    el.promptInput.style.height = `${Math.min(el.promptInput.scrollHeight, 140)}px`;
  }
  el.promptInput.addEventListener("input", autoResizeTextarea);

  el.promptInput.addEventListener("keydown", (e) => {
    if (e.key === "Enter" && !e.shiftKey) {
      e.preventDefault();
      el.chatForm.requestSubmit();
    }
  });

  // Preset cards
  document.querySelectorAll(".preset-card").forEach((card) => {
    card.addEventListener("click", () => {
      setMode(card.dataset.mode || "normal");
      setStream(card.dataset.stream === "true");
      el.promptInput.value = card.dataset.prompt || "";
      autoResizeTextarea();
      el.chatForm.requestSubmit();
    });
  });

  // ------------------------------------------------------------------------
  // Health & Circuit Breaker Polling
  // ------------------------------------------------------------------------
  async function fetchHealth() {
    try {
      const res = await fetch("/health");
      if (!res.ok) throw new Error(`HTTP ${res.status}`);
      const data = await res.json();

      el.apiStatusPill.className = "status-pill status-online";
      el.apiStatusLabel.textContent = "API Online";
      el.cacheStatusLabel.textContent = data.cache_warm ? "Warm" : "Cold";
      el.cacheStatusLabel.style.color = data.cache_warm
        ? "var(--accent-emerald)"
        : "var(--accent-amber)";

      renderCircuitBreaker(data);
    } catch {
      el.apiStatusPill.className = "status-pill status-offline";
      el.apiStatusLabel.textContent = "API Offline";
      el.cacheStatusLabel.textContent = "—";
    }
  }

  function renderCircuitBreaker(health) {
    const chain = [health.model, ...(health.fallback_models || [])].filter(Boolean);
    const cb = health.circuit_breaker || {};

    if (!chain.length) {
      el.circuitList.innerHTML = `<div class="chart-empty">No models configured.</div>`;
      return;
    }

    el.circuitList.innerHTML = chain
      .map((model, idx) => {
        const info = cb[model] || { state: "closed" };
        const isOpen = info.state === "open";
        const pillText = isOpen
          ? `OPEN · ${Math.ceil(info.cooldown_remaining_seconds || 0)}s`
          : "CLOSED";
        const reasonHtml =
          isOpen && info.last_reason
            ? `<span class="circuit-reason mono">${escapeHtml(info.last_reason)}</span>`
            : "";

        return `
          <div class="circuit-row">
            <div class="circuit-model">
              <span class="circuit-rank mono">#${idx + 1}</span>
              <span class="circuit-name mono" title="${escapeHtml(model)}">${escapeHtml(model)}</span>
            </div>
            <div class="circuit-status">
              ${reasonHtml}
              <span class="state-pill ${isOpen ? "state-open" : "state-closed"}">${pillText}</span>
            </div>
          </div>
        `;
      })
      .join("");
  }

  el.refreshHealthBtn.addEventListener("click", () => {
    fetchHealth();
    showToast("Refreshed model circuit status");
  });

  // ------------------------------------------------------------------------
  // Telemetry Rendering (KPIs, Sparkline Chart, Trace Inspector, Feed)
  // ------------------------------------------------------------------------
  function updateTelemetryUI() {
    const recs = state.records;
    const total = recs.length;
    const okRecs = recs.filter((r) => r.status_code >= 200 && r.status_code < 300);
    const errCount = total - okRecs.length;
    const fallbackCount = recs.filter((r) => r.fallback_used).length;

    const durRecs = recs.filter((r) => typeof r.duration_seconds === "number");
    const avgDur = durRecs.length
      ? durRecs.reduce((acc, r) => acc + r.duration_seconds, 0) / durRecs.length
      : null;

    const ttftRecs = recs.filter((r) => typeof r.ttft_seconds === "number");
    const avgTtft = ttftRecs.length
      ? ttftRecs.reduce((acc, r) => acc + r.ttft_seconds, 0) / ttftRecs.length
      : null;

    const promptSum = recs.reduce((a, r) => a + (r.prompt_tokens || 0), 0);
    const compSum = recs.reduce((a, r) => a + (r.completion_tokens || 0), 0);
    const thoughtSum = recs.reduce((a, r) => a + (r.thoughts_tokens || 0), 0);
    const tokenSum = promptSum + compSum + thoughtSum;

    el.kpiRequests.textContent = String(total);
    el.kpiRequestsSub.textContent = `${okRecs.length} ok · ${errCount} err`;
    el.kpiAvgLatency.textContent = formatSec(avgDur);
    el.kpiAvgTtft.textContent = avgTtft !== null ? `TTFT ${formatSec(avgTtft)}` : "TTFT —";
    el.kpiTotalTokens.textContent = tokenSum.toLocaleString();
    el.kpiTokenSplit.textContent = `${promptSum} in · ${compSum} out`;
    el.kpiSuccessRate.textContent = total ? `${Math.round((okRecs.length / total) * 100)}%` : "—";
    el.kpiFallbacks.textContent = `${fallbackCount} fallback${fallbackCount === 1 ? "" : "s"}`;

    renderLatencyChart(recs);
    renderRequestFeed(recs);

    if (state.selectedTraceId) {
      const found = recs.find((r) => r.trace_id === state.selectedTraceId);
      if (found) renderTraceInspector(found);
    } else if (recs.length > 0 && recs[0].trace_id) {
      selectTrace(recs[0].trace_id);
    }
  }

  function renderLatencyChart(recs) {
    const points = recs
      .filter((r) => typeof r.duration_seconds === "number")
      .slice(0, 12)
      .reverse();

    if (!points.length) {
      el.latencyChartWrap.innerHTML = `<div class="chart-empty">Send requests to plot live latency &amp; TTFT.</div>`;
      return;
    }

    const w = 360;
    const h = 94;
    const padL = 8;
    const padR = 8;
    const padT = 12;
    const padB = 18;
    const maxVal = Math.max(1, ...points.map((p) => p.duration_seconds));
    const stepX = points.length > 1 ? (w - padL - padR) / (points.length - 1) : 0;

    const toX = (i) => (points.length === 1 ? w / 2 : padL + i * stepX);
    const toY = (v) => padT + (1 - Math.min(v / maxVal, 1)) * (h - padT - padB);

    const totalCoords = points.map((p, i) => [toX(i), toY(p.duration_seconds), p]);
    const totalPath = totalCoords.map(([x, y], i) => `${i === 0 ? "M" : "L"}${x.toFixed(1)},${y.toFixed(1)}`).join(" ");
    const areaPath =
      points.length > 1
        ? `${totalPath} L${totalCoords[totalCoords.length - 1][0].toFixed(1)},${h - padB} L${totalCoords[0][0].toFixed(1)},${h - padB} Z`
        : "";

    const ttftCoords = points
      .map((p, i) => (typeof p.ttft_seconds === "number" ? [toX(i), toY(p.ttft_seconds), p] : null))
      .filter(Boolean);
    const ttftPath = ttftCoords
      .map(([x, y], i) => `${i === 0 ? "M" : "L"}${x.toFixed(1)},${y.toFixed(1)}`)
      .join(" ");

    const gridLines = [0, 0.5, 1]
      .map((f) => {
        const y = padT + f * (h - padT - padB);
        return `<line x1="${padL}" y1="${y.toFixed(1)}" x2="${w - padR}" y2="${y.toFixed(1)}" stroke="rgba(148,163,184,0.14)" stroke-dasharray="2 3" />`;
      })
      .join("");

    const totalDots = totalCoords
      .map(([x, y, p]) => {
        const fill = p.status_code >= 400 ? "#F43F5E" : "#38BDF8";
        return `<circle cx="${x.toFixed(1)}" cy="${y.toFixed(1)}" r="3.4" fill="${fill}" stroke="#0E121A" stroke-width="1.3"><title>${escapeHtml(shortModel(p.model))} · ${formatSec(p.duration_seconds)} (${p.status_code})</title></circle>`;
      })
      .join("");

    const ttftDots = ttftCoords
      .map(
        ([x, y, p]) =>
          `<circle cx="${x.toFixed(1)}" cy="${y.toFixed(1)}" r="2.8" fill="#10B981" stroke="#0E121A" stroke-width="1.2"><title>TTFT ${formatSec(p.ttft_seconds)}</title></circle>`
      )
      .join("");

    el.latencyChartWrap.innerHTML = `
      <svg class="latency-svg" viewBox="0 0 ${w} ${h}" preserveAspectRatio="none">
        <defs>
          <linearGradient id="areaGrad" x1="0" y1="0" x2="0" y2="1">
            <stop offset="0%" stop-color="#38BDF8" stop-opacity="0.24" />
            <stop offset="100%" stop-color="#38BDF8" stop-opacity="0.0" />
          </linearGradient>
        </defs>
        ${gridLines}
        ${areaPath ? `<path d="${areaPath}" fill="url(#areaGrad)" />` : ""}
        ${points.length > 1 ? `<path d="${totalPath}" fill="none" stroke="#38BDF8" stroke-width="2" stroke-linecap="round" stroke-linejoin="round" />` : ""}
        ${ttftCoords.length > 1 ? `<path d="${ttftPath}" fill="none" stroke="#10B981" stroke-width="1.7" stroke-dasharray="4 3" stroke-linecap="round" />` : ""}
        ${totalDots}
        ${ttftDots}
        <text x="${padL}" y="${h - 4}" fill="#64748b" font-size="9.5" font-family="JetBrains Mono">0s</text>
        <text x="${w - padR}" y="${h - 4}" text-anchor="end" fill="#64748b" font-size="9.5" font-family="JetBrains Mono">max ${formatSec(maxVal)}</text>
      </svg>
    `;
  }

  function renderTraceInspector(rec) {
    el.traceInspectorEmpty.classList.add("hidden");
    el.traceInspectorBody.classList.remove("hidden");

    const isErr = rec.status_code >= 400;
    el.inspectorStatusBadge.textContent = `HTTP ${rec.status_code || 200}`;
    el.inspectorStatusBadge.className = `badge ${isErr ? "badge-error" : "badge-normal"}`;

    el.inspTraceId.textContent = rec.trace_id || "—";
    el.inspModel.textContent = rec.model || "—";
    el.inspRouting.textContent = rec.fallback_used
      ? `Fallback (${shortModel(rec.requested_model)} → ${shortModel(rec.model)})`
      : `Primary (${rec.mode || "normal"})`;
    el.inspDuration.textContent = formatSec(rec.duration_seconds);
    el.inspTtft.textContent = rec.ttft_seconds != null ? formatSec(rec.ttft_seconds) : "N/A (JSON)";

    // Span pipeline pills
    el.spanReadStep.className = "span-step span-ok";
    el.spanReadMeta.textContent =
      rec.firestore_cache_hit === true ? "cache hit" : rec.firestore_cache_hit === false ? "firestore" : "3 msgs";
    el.spanLlmStep.className = `span-step ${isErr ? "span-err" : "span-ok"}`;
    el.spanLlmMeta.textContent = isErr ? `err ${rec.status_code}` : shortModel(rec.model);
    el.spanWriteStep.className = "span-step span-ok";

    // Token bar
    const pTok = rec.prompt_tokens || 0;
    const cTok = rec.completion_tokens || 0;
    const tTok = rec.thoughts_tokens || 0;
    const tot = rec.total_tokens || pTok + cTok + tTok;

    el.inspTotalTokens.textContent = `${tot.toLocaleString()} total`;
    el.inspPromptTok.textContent = String(pTok);
    el.inspCompTok.textContent = String(cTok);
    el.inspThoughtTok.textContent = String(tTok);

    const denom = Math.max(1, pTok + cTok + tTok);
    el.barPrompt.style.width = `${(pTok / denom) * 100}%`;
    el.barCompletion.style.width = `${(cTok / denom) * 100}%`;
    el.barThoughts.style.width = `${(tTok / denom) * 100}%`;
  }

  function selectTrace(traceId) {
    state.selectedTraceId = traceId;
    const rec = state.records.find((r) => r.trace_id === traceId);
    if (rec) renderTraceInspector(rec);

    document.querySelectorAll(".feed-item").forEach((item) => {
      item.classList.toggle("active", item.dataset.traceId === traceId);
    });
    document.querySelectorAll(".msg-row.assistant").forEach((row) => {
      row.classList.toggle("is-selected", row.dataset.traceId === traceId);
    });
  }

  function renderRequestFeed(recs) {
    el.feedCount.textContent = String(recs.length);
    if (!recs.length) {
      el.requestFeed.innerHTML = `<div class="chart-empty">No requests recorded yet.</div>`;
      return;
    }

    el.requestFeed.innerHTML = recs
      .slice(0, 20)
      .map((r) => {
        const ok = r.status_code >= 200 && r.status_code < 300;
        const active = r.trace_id && r.trace_id === state.selectedTraceId ? "active" : "";
        return `
          <button type="button" class="feed-item ${active}" data-trace-id="${escapeHtml(r.trace_id || "")}">
            <span class="feed-status ${ok ? "ok" : "err"}">${r.status_code || 200}</span>
            <div class="feed-mid">
              <div class="feed-prompt">${escapeHtml(r.prompt || "(no prompt)")}</div>
              <div class="feed-sub mono">${escapeHtml(shortModel(r.model))} · ${escapeHtml(r.mode || "normal")}${r.fallback_used ? " · fallback" : ""}</div>
            </div>
            <span class="feed-dur">${formatSec(r.duration_seconds)}</span>
          </button>
        `;
      })
      .join("");

    el.requestFeed.querySelectorAll(".feed-item").forEach((btn) => {
      btn.addEventListener("click", () => {
        if (btn.dataset.traceId) selectTrace(btn.dataset.traceId);
      });
    });
  }

  el.copyTraceBtn.addEventListener("click", () => {
    const id = el.inspTraceId.textContent;
    if (id && id !== "—") {
      copyToClipboard(id, "Copied trace_id for Grafana Tempo / Loki");
    }
  });

  // ------------------------------------------------------------------------
  // Chat DOM Rendering
  // ------------------------------------------------------------------------
  function hideEmptyState() {
    el.emptyState.classList.add("hidden");
  }

  function appendUserBubble(prompt, mode, isStream) {
    hideEmptyState();
    const row = document.createElement("div");
    row.className = "msg-row user";
    const modeClass =
      mode === "heavy" ? "badge-heavy" : mode === "error" ? "badge-error" : "badge-normal";
    row.innerHTML = `
      <div class="msg-bubble">
        <div class="msg-meta-top">
          <span>You</span>
          <span class="badge ${modeClass}">${escapeHtml(mode)}</span>
          <span class="mono">${isStream ? "SSE" : "JSON"}</span>
        </div>
        <div class="msg-content">${escapeHtml(prompt)}</div>
      </div>
    `;
    el.messagesList.appendChild(row);
    scrollToBottom();
  }

  function createAssistantBubble(mode) {
    hideEmptyState();
    const row = document.createElement("div");
    row.className = "msg-row assistant";
    row.innerHTML = `
      <div class="msg-bubble">
        <div class="msg-meta-top">
          <strong>LLM Pulse</strong>
          <span class="badge badge-neutral mono js-model-badge">routing…</span>
          <span class="mono js-live-badge"></span>
        </div>
        <div class="msg-content js-content"><span class="stream-cursor"></span></div>
        <div class="msg-telemetry hidden js-telemetry"></div>
      </div>
    `;
    el.messagesList.appendChild(row);
    scrollToBottom();
    return {
      row,
      modelBadge: row.querySelector(".js-model-badge"),
      liveBadge: row.querySelector(".js-live-badge"),
      contentEl: row.querySelector(".js-content"),
      telemetryEl: row.querySelector(".js-telemetry"),
    };
  }

  function finalizeAssistantBubble(bubble, rec, responseText, errorText = null) {
    bubble.row.dataset.traceId = rec.trace_id || "";
    bubble.modelBadge.textContent = rec.model || "gemini";
    bubble.modelBadge.className = `badge ${rec.status_code >= 400 ? "badge-error" : "badge-json"} mono`;
    bubble.liveBadge.textContent = `HTTP ${rec.status_code}`;

    if (errorText) {
      bubble.row.classList.add("is-error");
      bubble.contentEl.innerHTML = `<p><strong>Request Failed (HTTP ${rec.status_code})</strong></p><p class="mono" style="font-size:12px;color:var(--text-secondary)">${escapeHtml(errorText)}</p>`;
    } else {
      bubble.contentEl.innerHTML = renderMarkdown(responseText || "_Empty response_");
    }

    const chips = [];
    if (rec.fallback_used) {
      chips.push(`<span class="tele-chip tele-chip-fallback">Fallback</span>`);
    }
    chips.push(`<span class="tele-chip mono">${formatSec(rec.duration_seconds)}</span>`);
    if (rec.ttft_seconds != null) {
      chips.push(`<span class="tele-chip mono">TTFT ${formatSec(rec.ttft_seconds)}</span>`);
    }
    if (!errorText) {
      chips.push(
        `<span class="tele-chip mono">${rec.prompt_tokens || 0} in · ${rec.completion_tokens || 0} out · ${rec.thoughts_tokens || 0} think</span>`
      );
    }
    if (rec.trace_id) {
      chips.push(
        `<button type="button" class="tele-chip tele-chip-btn js-inspect-trace" title="Inspect trace & copy ID">trace ${shortTrace(rec.trace_id)}</button>`
      );
    }

    bubble.telemetryEl.innerHTML = chips.join("");
    bubble.telemetryEl.classList.remove("hidden");

    const inspectBtn = bubble.telemetryEl.querySelector(".js-inspect-trace");
    if (inspectBtn) {
      inspectBtn.addEventListener("click", () => {
        selectTrace(rec.trace_id);
        copyToClipboard(rec.trace_id, "Inspecting trace · trace_id copied");
      });
    }
    scrollToBottom();
  }

  // ------------------------------------------------------------------------
  // History Hydration (GET /history)
  // ------------------------------------------------------------------------
  async function loadHistory(renderIntoChat = true) {
    try {
      const res = await fetch("/history?limit=10");
      if (!res.ok) return;
      const data = await res.json();
      const items = data.items || [];
      if (!items.length) return;

      // Merge into telemetry records without duplicating trace_ids
      const seen = new Set(state.records.map((r) => r.trace_id).filter(Boolean));
      for (const item of items) {
        if (item.trace_id && !seen.has(item.trace_id)) {
          state.records.push(item);
          seen.add(item.trace_id);
        }
      }
      updateTelemetryUI();

      if (renderIntoChat && el.messagesList.children.length === 0) {
        hideEmptyState();
        const divider = document.createElement("div");
        divider.className = "history-divider";
        divider.textContent = `Recent Firestore History (${Math.min(items.length, 4)} loaded)`;
        el.messagesList.appendChild(divider);

        // Render oldest -> newest for chat flow
        const recentForChat = items.slice(0, 4).reverse();
        for (const item of recentForChat) {
          appendUserBubble(item.prompt, item.mode || "normal", item.ttft_seconds != null);
          const bubble = createAssistantBubble(item.mode || "normal");
          finalizeAssistantBubble(
            bubble,
            item,
            item.response,
            item.status === "error" ? item.error || `HTTP ${item.status_code}` : null
          );
        }
        if (items[0]?.trace_id) selectTrace(items[0].trace_id);
      }
    } catch {
      // Non-fatal if Firestore history cannot be hydrated immediately
    }
  }

  el.refreshHistoryBtn.addEventListener("click", async () => {
    el.messagesList.innerHTML = "";
    state.records = [];
    await loadHistory(true);
    showToast("Synced recent logs from Firestore");
  });

  el.clearChatBtn.addEventListener("click", () => {
    el.messagesList.innerHTML = "";
    el.emptyState.classList.remove("hidden");
  });

  // ------------------------------------------------------------------------
  // Send Request (Streaming SSE & Standard JSON)
  // ------------------------------------------------------------------------
  function setBusy(busy) {
    state.busy = busy;
    el.sendBtn.disabled = busy;
    el.stopBtn.classList.toggle("hidden", !busy);
    el.liveTimer.classList.toggle("hidden", !busy);

    if (busy) {
      const t0 = performance.now();
      el.liveTimer.textContent = "0.00s";
      state.timerHandle = setInterval(() => {
        el.liveTimer.textContent = `${((performance.now() - t0) / 1000).toFixed(2)}s`;
      }, 60);
    } else {
      clearInterval(state.timerHandle);
      state.timerHandle = null;
      state.abortController = null;
    }
  }

  el.stopBtn.addEventListener("click", () => {
    if (state.abortController) {
      state.abortController.abort();
      showToast("Request aborted");
    }
  });

  async function sendStreamRequest(prompt, mode, bubble, signal) {
    const t0 = performance.now();
    const res = await fetch("/chat/stream", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ prompt, mode }),
      signal,
    });

    const contentType = res.headers.get("content-type") || "";
    if (!res.ok || contentType.includes("application/json")) {
      const errData = await res.json().catch(() => ({}));
      const rec = {
        prompt,
        mode,
        model: errData.model || "gemini",
        requested_model: errData.requested_model || errData.model,
        fallback_used: Boolean(errData.fallback_used),
        status_code: res.status,
        duration_seconds: (performance.now() - t0) / 1000,
        ttft_seconds: null,
        trace_id: errData.trace_id || res.headers.get("X-Trace-Id"),
        prompt_tokens: 0,
        completion_tokens: 0,
        thoughts_tokens: 0,
        total_tokens: 0,
      };
      state.records.unshift(rec);
      finalizeAssistantBubble(bubble, rec, "", errData.error || `HTTP ${res.status}`);
      selectTrace(rec.trace_id);
      updateTelemetryUI();
      return;
    }

    const reader = res.body.getReader();
    const decoder = new TextDecoder();
    let buffer = "";
    let fullText = "";
    let firstTokenTime = null;
    let streamRecord = {
      prompt,
      mode,
      model: "gemini",
      requested_model: "gemini",
      fallback_used: false,
      status_code: 200,
      duration_seconds: 0,
      ttft_seconds: null,
      trace_id: res.headers.get("X-Trace-Id"),
      prompt_tokens: 0,
      completion_tokens: 0,
      thoughts_tokens: 0,
      total_tokens: 0,
    };
    let streamError = null;

    const processFrame = (frame) => {
      let evName = "message";
      let dataStr = "";
      for (const line of frame.split(/\r?\n/)) {
        if (line.startsWith("event:")) evName = line.slice(6).trim();
        else if (line.startsWith("data:")) dataStr += line.slice(5).trim();
      }
      if (!dataStr) return;
      let payload;
      try {
        payload = JSON.parse(dataStr);
      } catch {
        return;
      }

      if (evName === "start") {
        streamRecord.trace_id = payload.trace_id || streamRecord.trace_id;
        streamRecord.model = payload.model || streamRecord.model;
        streamRecord.requested_model = payload.model || streamRecord.requested_model;
        bubble.modelBadge.textContent = streamRecord.model;
        bubble.liveBadge.textContent = "streaming…";
      } else if (evName === "token") {
        if (firstTokenTime === null) {
          firstTokenTime = (performance.now() - t0) / 1000;
          bubble.liveBadge.textContent = `TTFT ${formatSec(firstTokenTime)}`;
        }
        fullText += payload.text || "";
        bubble.contentEl.innerHTML = `${renderMarkdown(fullText)}<span class="stream-cursor"></span>`;
        scrollToBottom();
      } else if (evName === "done") {
        const usage = payload.usage || {};
        streamRecord = {
          ...streamRecord,
          trace_id: payload.trace_id || streamRecord.trace_id,
          model: payload.model || streamRecord.model,
          requested_model: payload.requested_model || streamRecord.requested_model,
          fallback_used: Boolean(payload.fallback_used),
          firestore_cache_hit: payload.firestore_cache_hit,
          status_code: 200,
          ttft_seconds: payload.ttft_seconds ?? firstTokenTime,
          duration_seconds: payload.duration_seconds ?? (performance.now() - t0) / 1000,
          prompt_tokens: usage.prompt_tokens || 0,
          completion_tokens: usage.completion_tokens || 0,
          thoughts_tokens: usage.thoughts_tokens || 0,
          total_tokens: usage.total_tokens || 0,
        };
      } else if (evName === "error") {
        streamError = payload.error || `HTTP ${payload.status_code || 502}`;
        streamRecord = {
          ...streamRecord,
          trace_id: payload.trace_id || streamRecord.trace_id,
          model: payload.model || streamRecord.model,
          requested_model: payload.requested_model || streamRecord.requested_model,
          fallback_used: Boolean(payload.fallback_used),
          status_code: payload.status_code || 502,
          duration_seconds: (performance.now() - t0) / 1000,
        };
      }
    };

    while (true) {
      const { value, done } = await reader.read();
      if (done) break;
      buffer += decoder.decode(value, { stream: true });
      const frames = buffer.split("\n\n");
      buffer = frames.pop() || "";
      for (const frame of frames) {
        if (frame.trim()) processFrame(frame);
      }
    }
    if (buffer.trim()) processFrame(buffer);

    if (!streamRecord.duration_seconds) {
      streamRecord.duration_seconds = (performance.now() - t0) / 1000;
    }

    state.records.unshift(streamRecord);
    finalizeAssistantBubble(bubble, streamRecord, fullText, streamError);
    selectTrace(streamRecord.trace_id);
    updateTelemetryUI();
  }

  async function sendJsonRequest(prompt, mode, bubble, signal) {
    const t0 = performance.now();
    const res = await fetch("/chat", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ prompt, mode }),
      signal,
    });
    const data = await res.json().catch(() => ({}));
    const usage = data.usage || {};

    const rec = {
      prompt,
      mode,
      model: data.model || "gemini",
      requested_model: data.requested_model || data.model,
      fallback_used: Boolean(data.fallback_used),
      firestore_cache_hit: data.firestore_cache_hit,
      status_code: res.status,
      duration_seconds: data.duration_seconds ?? (performance.now() - t0) / 1000,
      ttft_seconds: null,
      trace_id: data.trace_id || res.headers.get("X-Trace-Id"),
      prompt_tokens: usage.prompt_tokens || 0,
      completion_tokens: usage.completion_tokens || 0,
      thoughts_tokens: usage.thoughts_tokens || 0,
      total_tokens: usage.total_tokens || 0,
    };

    state.records.unshift(rec);
    finalizeAssistantBubble(
      bubble,
      rec,
      data.response || "",
      res.ok ? null : data.error || data.detail?.error || `HTTP ${res.status}`
    );
    selectTrace(rec.trace_id);
    updateTelemetryUI();
  }

  el.chatForm.addEventListener("submit", async (e) => {
    e.preventDefault();
    if (state.busy) return;
    const prompt = el.promptInput.value.trim();
    if (!prompt) return;

    const mode = state.mode;
    const useStream = state.stream;

    el.promptInput.value = "";
    autoResizeTextarea();
    appendUserBubble(prompt, mode, useStream);
    const bubble = createAssistantBubble(mode);

    state.abortController = new AbortController();
    setBusy(true);
    const reqStart = performance.now();

    try {
      if (useStream) {
        await sendStreamRequest(prompt, mode, bubble, state.abortController.signal);
      } else {
        await sendJsonRequest(prompt, mode, bubble, state.abortController.signal);
      }
    } catch (err) {
      const isAbort = err?.name === "AbortError";
      const errRec = {
        prompt,
        mode,
        model: "client",
        status_code: isAbort ? 499 : 500,
        duration_seconds: (performance.now() - reqStart) / 1000,
        ttft_seconds: null,
        trace_id: null,
        prompt_tokens: 0,
        completion_tokens: 0,
        thoughts_tokens: 0,
        total_tokens: 0,
      };
      state.records.unshift(errRec);
      finalizeAssistantBubble(
        bubble,
        errRec,
        "",
        isAbort ? "Request cancelled by user." : err?.message || "Network error"
      );
      updateTelemetryUI();
    } finally {
      setBusy(false);
      fetchHealth();
      el.promptInput.focus();
    }
  });

  // ------------------------------------------------------------------------
  // Initial Boot
  // ------------------------------------------------------------------------
  fetchHealth();
  loadHistory(true);
  setInterval(fetchHealth, 5000);
})();
