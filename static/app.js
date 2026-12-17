/**
 * DocuMind AI — Obsidian Instrument SPA Controller
 * Multi-View Routing (Overview / Studio / Index Vault) + Full FastAPI RAG Integration
 */
(() => {
  const savedPrefs = (() => {
    try {
      return JSON.parse(localStorage.getItem("documind_prefs") || "{}");
    } catch {
      return {};
    }
  })();

  const state = {
    view: "overview",
    theme: savedPrefs.theme || "dark",
    topK: savedPrefs.topK ?? 6,
    minScore: savedPrefs.minScore ?? 0.15,
    hybrid: savedPrefs.hybrid ?? true,
    ocr: savedPrefs.ocr ?? true,
    ollamaConnected: false,
    models: [],
    activeDocs: [],
    docFilter: new Set(),
    manifest: [],
    savedIndexes: [],
    savedIndexDetails: [],
    messages: [],
    lastSources: [],
    activeReaderDoc: "",
    activeReaderPage: 1,
    isStreaming: false,
  };

  const $ = (id) => document.getElementById(id);

  function savePrefs() {
    try {
      localStorage.setItem(
        "documind_prefs",
        JSON.stringify({
          theme: state.theme,
          topK: state.topK,
          minScore: state.minScore,
          hybrid: state.hybrid,
          ocr: state.ocr,
        })
      );
    } catch {}
  }

  function escapeHtml(s) {
    return String(s || "").replace(/&/g, "&amp;").replace(/</g, "&lt;").replace(/>/g, "&gt;");
  }

  function toast(message, type = "info") {
    const stack = $("toast-stack");
    if (!stack) return;
    const item = document.createElement("div");
    item.className = `toast ${type}`;
    item.textContent = message;
    stack.appendChild(item);
    window.setTimeout(() => item.remove(), 3400);
  }

  /* ========================================================================
     1. MULTI-VIEW NAVIGATION & SLIDING INDICATOR
     ======================================================================== */
  function updateNavIndicator() {
    const activeTab = document.querySelector(`.nav-tab[data-view="${state.view}"]`);
    const indicator = $("nav-indicator");
    if (!activeTab || !indicator) return;
    indicator.style.width = `${activeTab.offsetWidth}px`;
    indicator.style.transform = `translate3d(${activeTab.offsetLeft - 3}px, 0, 0)`;
  }

  function switchView(nextView, event = null) {
    if (!["overview", "studio", "vault"].includes(nextView)) return;
    const apply = () => {
      state.view = nextView;
      document.querySelectorAll(".view").forEach((v) => v.classList.remove("active"));
      $(`view-${nextView}`)?.classList.add("active");

      document.querySelectorAll(".nav-tab, .m-nav-btn").forEach((btn) => {
        const isCurrent = btn.dataset.view === nextView;
        btn.classList.toggle("active", isCurrent);
        if (btn.hasAttribute("aria-selected")) btn.setAttribute("aria-selected", String(isCurrent));
      });
      updateNavIndicator();
      if (window.location.hash !== `#${nextView}`) {
        history.replaceState(null, "", `#${nextView}`);
      }
    };

    if (event) {
      window.DocuMindFX.triggerClickReveal(event, null, apply);
    } else {
      apply();
    }
  }

  /* ========================================================================
     2. THEME & HARDWARE SWITCHES SYNC
     ======================================================================== */
  function applyTheme(theme) {
    state.theme = theme;
    document.documentElement.setAttribute("data-theme", theme);
    $("btn-theme").textContent = theme === "dark" ? "☾" : "☀";
    savePrefs();
  }

  function syncTuningControls() {
    // Top-K
    $("topk-slider").value = String(state.topK);
    $("topk-readout").textContent = String(state.topK).padStart(2, "0");

    // Floor
    const pct = Math.round(state.minScore * 100);
    $("floor-slider").value = String(pct);
    $("floor-readout").textContent = state.minScore.toFixed(2);
    $("inline-floor-val").textContent = state.minScore.toFixed(2);
    $("meter-rejected").style.width = `${pct}%`;
    $("meter-accepted").style.width = `${100 - pct}%`;

    // Hybrid
    $("rrf-pill").classList.toggle("active", state.hybrid);
    const hybSw = $("vault-hybrid-switch");
    hybSw.classList.toggle("on", state.hybrid);
    hybSw.setAttribute("aria-checked", String(state.hybrid));

    // OCR
    $("ocr-toggle").checked = state.ocr;
    const ocrSw = $("vault-ocr-switch");
    ocrSw.classList.toggle("on", state.ocr);
    ocrSw.setAttribute("aria-checked", String(state.ocr));
  }

  /* ========================================================================
     3. PDF READER & CHUNK FALLBACK VIEWER
     ======================================================================== */
  async function openPdfPage(filename, page = 1, highlightSnippet = "") {
    if (!filename) return;
    state.activeReaderDoc = filename;
    state.activeReaderPage = Math.max(1, Number(page) || 1);

    const sel = $("active-pdf-select");
    if (sel && [...sel.options].some((o) => o.value === filename)) sel.value = filename;
    $("page-indicator").textContent = `P. ${state.activeReaderPage}`;

    const docInfo = state.manifest.find((d) => d.name === filename);
    const emptyEl = $("pdf-viewer-empty");
    const iframe = $("pdf-iframe");
    const fallback = $("chunk-fallback-reader");
    emptyEl.classList.add("hidden");

    if (!docInfo || docInfo.has_pdf_file !== false) {
      fallback.classList.add("hidden");
      iframe.classList.remove("hidden");
      iframe.src = `/api/pdf/${encodeURIComponent(filename)}#page=${state.activeReaderPage}`;
    } else {
      iframe.classList.add("hidden");
      fallback.classList.remove("hidden");
      try {
        const res = await fetch(`/api/docs/${encodeURIComponent(filename)}/chunks`);
        const data = await res.json();
        const chunks = data.chunks || [];
        fallback.innerHTML = chunks.length
          ? chunks
              .map((c) => {
                const match =
                  (highlightSnippet && c.text.includes(highlightSnippet.slice(0, 40))) ||
                  c.page === state.activeReaderPage;
                return `<div class="fallback-chunk-card ${match ? "highlight" : ""}">
                  <div class="mono-label ${match ? "emerald" : ""}">PAGE ${c.page || 1}${c.section ? " • " + escapeHtml(c.section) : ""}</div>
                  <div>${escapeHtml(c.text)}</div>
                </div>`;
              })
              .join("")
          : `<div class="reader-empty"><p>No extracted passages found for ${escapeHtml(filename)}.</p></div>`;
      } catch {
        fallback.innerHTML = `<div class="reader-empty"><p>Loaded from saved index snapshot (raw PDF file not stored on disk).</p></div>`;
      }
    }
  }

  /* ========================================================================
     4. HEALTH, DOCUMENT SCOPE, VAULT & MANIFEST RENDERING
     ======================================================================== */
  async function refreshHealth() {
    try {
      const res = await fetch("/api/health");
      const d = await res.json();
      state.ollamaConnected = Boolean(d.ollama_connected);
      state.models = d.models || [];
      state.activeDocs = d.active_docs || [];
      state.manifest = d.doc_manifest || [];
      state.savedIndexes = d.saved_indexes || [];
      state.savedIndexDetails = d.saved_index_details || [];

      const pill = $("status-pill");
      pill.classList.toggle("online", state.ollamaConnected);
      pill.classList.toggle("offline", !state.ollamaConnected);
      $("status-text").textContent = state.ollamaConnected
        ? `Ollama • ${d.default_model}`
        : "Ollama Offline";

      const ovTelemetry = $("overview-engine-telemetry");
      if (ovTelemetry) {
        ovTelemetry.textContent = state.ollamaConnected
          ? `LOCAL ENGINE: ${d.default_model} • EMBED: ${d.embedding_model || "nomic-embed-text"}`
          : "LOCAL OLLAMA OFFLINE • CLOUD OR FALLBACK READY";
      }

      const provSel = $("provider-select");
      if (!provSel.options.length) {
        for (const p of d.providers || []) {
          const opt = document.createElement("option");
          opt.value = p;
          opt.textContent = p;
          if (p.includes("Ollama")) opt.selected = true;
          provSel.appendChild(opt);
        }
      }

      const modSel = $("model-select");
      const prevMod = modSel.value;
      const list = state.models.length ? state.models : [d.default_model || "llama3.2:1b"];
      modSel.innerHTML = list.map((m) => `<option value="${escapeHtml(m)}">${escapeHtml(m)}</option>`).join("");
      if (list.includes(prevMod)) modSel.value = prevMod;

      renderDocsAndManifest(state.activeDocs, d.total_chunks || 0, state.manifest);
      renderVaultCards(state.savedIndexDetails, state.savedIndexes);
    } catch {}
  }

  function renderDocsAndManifest(docs, totalChunks, manifest) {
    state.activeDocs = docs || [];
    state.manifest = manifest || [];

    // Default any newly added doc into scope filter
    state.activeDocs.forEach((doc) => {
      if (!state.docFilter.has(doc) && state.docFilter.size === 0) {
        state.docFilter.add(doc);
      }
    });
    if (state.activeDocs.length && state.docFilter.size === 0) {
      state.activeDocs.forEach((d) => state.docFilter.add(d));
    }

    $("docs-badge").textContent = `${state.activeDocs.length} DOC${state.activeDocs.length === 1 ? "" : "S"}`;
    $("chunks-badge").textContent = `${totalChunks} CHUNKS`;

    // Reader dropdown
    const sel = $("active-pdf-select");
    const prev = sel.value;
    sel.innerHTML = state.activeDocs.length
      ? state.activeDocs.map((n) => `<option value="${escapeHtml(n)}">${escapeHtml(n)}</option>`).join("")
      : `<option value="">No PDFs loaded</option>`;
    if (state.activeDocs.includes(prev)) sel.value = prev;
    else if (state.activeDocs.length) openPdfPage(state.activeDocs[0], 1);

    // Scope chips
    const scopeList = $("doc-scope-list");
    if (!state.activeDocs.length) {
      scopeList.innerHTML = `<div class="scope-empty">No PDFs indexed yet. Upload a document or load a snapshot from Index Vault.</div>`;
    } else {
      scopeList.innerHTML = "";
      state.activeDocs.forEach((name) => {
        const info = state.manifest.find((m) => m.name === name) || {};
        const checked = state.docFilter.has(name);
        const row = document.createElement("div");
        row.className = `doc-chip ${checked ? "selected" : ""}`;
        row.innerHTML = `
          <label class="doc-chip-left" onclick="event.stopPropagation()">
            <input type="checkbox" ${checked ? "checked" : ""} />
            <span class="doc-chip-name" title="${escapeHtml(name)}">${escapeHtml(name)}</span>
          </label>
          <span class="doc-chip-meta">${info.pages || "?"}p &bull; ${info.chunks || "?"}c</span>
        `;
        row.querySelector("input").addEventListener("change", (e) => {
          if (e.target.checked) state.docFilter.add(name);
          else state.docFilter.delete(name);
          row.classList.toggle("selected", e.target.checked);
        });
        row.addEventListener("click", () => openPdfPage(name, 1));
        scopeList.appendChild(row);
      });
    }

    // Manifest Table
    const tbody = $("manifest-tbody");
    $("manifest-count").textContent = `${state.manifest.length} FILE${state.manifest.length === 1 ? "" : "S"}`;
    if (!state.manifest.length) {
      tbody.innerHTML = `<tr><td colspan="5" class="manifest-empty">No documents currently loaded in memory.</td></tr>`;
    } else {
      tbody.innerHTML = state.manifest
        .map(
          (m) => `<tr>
            <td title="${escapeHtml(m.name)}">${escapeHtml(m.name)}</td>
            <td class="num">${m.pages ?? 1}</td>
            <td class="num">${m.chunks ?? 0}</td>
            <td class="num emerald">${m.tables ?? 0}</td>
            <td class="num">${Number(m.chars || 0).toLocaleString()}</td>
          </tr>`
        )
        .join("");
    }
  }

  function renderVaultCards(details, names) {
    const grid = $("vault-grid");
    const items = details && details.length ? details : (names || []).map((n) => ({ name: n, docs: "?", chunks: "?", embedding_model: "nomic-embed-text" }));
    if (!items.length) {
      grid.innerHTML = `<div class="vault-empty">No saved indexes found yet under <code>data/</code>.</div>`;
      return;
    }
    grid.innerHTML = "";
    items.forEach((item) => {
      const card = document.createElement("article");
      card.className = "vault-card";
      card.innerHTML = `
        <div>
          <div class="vault-card-top">
            <span class="vault-card-name">${escapeHtml(item.name)}</span>
            <span class="mono-tag emerald">SAVED</span>
          </div>
          <div class="vault-card-meta" style="margin-top:6px;">
            ${item.docs} PDFs &bull; ${item.chunks} chunks
          </div>
          <div style="margin-top:10px;">
            <span class="mono-tag">${escapeHtml(item.embedding_model || "nomic-embed-text")}</span>
          </div>
        </div>
        <div class="vault-card-actions">
          <button type="button" class="btn-arch load-btn" style="flex:1; padding:6px 10px;">Load into Studio</button>
          <button type="button" class="btn-micro danger del-btn" style="padding:6px 10px;">Delete</button>
        </div>
      `;
      card.querySelector(".load-btn").addEventListener("click", async (e) => {
        const res = await fetch(`/api/indexes/load/${encodeURIComponent(item.name)}`, { method: "POST" });
        const d = await res.json();
        if (!res.ok) return toast(d.detail || "Failed to load index", "error");
        state.docFilter = new Set(d.active_docs || []);
        renderDocsAndManifest(d.active_docs || [], d.total_chunks || 0, d.doc_manifest || []);
        toast(`Loaded index "${item.name}"`, "success");
        switchView("studio", e);
      });
      card.querySelector(".del-btn").addEventListener("click", async () => {
        window.DocuMindFX.disintegrateElement(card);
        const res = await fetch(`/api/indexes/${encodeURIComponent(item.name)}`, { method: "DELETE" });
        const d = await res.json();
        renderVaultCards(d.details || [], d.indexes || []);
        toast(`Deleted index "${item.name}"`, "info");
      });
      grid.appendChild(card);
    });
  }

  /* ========================================================================
     5. PDF UPLOAD HANDLER (SHARED BY OVERVIEW & STUDIO)
     ======================================================================== */
  async function handlePdfUpload(files, autoEnterStudio = false) {
    if (!files || !files.length) return;
    const heroTitle = $("hero-dropzone-title");
    const heroBadge = $("hero-dropzone-badge");
    const studioLabel = $("studio-upload-label");

    if (heroTitle) heroTitle.textContent = `INDEXING ${files.length} FILE(S)...`;
    if (heroBadge) heroBadge.textContent = "EMBEDDING";
    if (studioLabel) studioLabel.textContent = `Extracting & indexing ${files.length} PDF(s)...`;

    const form = new FormData();
    for (const f of files) form.append("files", f);
    form.append("use_ocr", String(state.ocr));
    form.append("reset_existing", "false");

    try {
      const res = await fetch("/api/upload", { method: "POST", body: form });
      const data = await res.json();
      if (!res.ok) {
        toast(data.detail || "Upload failed", "error");
        return;
      }
      (data.uploaded || []).forEach((u) => state.docFilter.add(u.name));
      renderDocsAndManifest(data.active_docs || [], data.total_chunks || 0, data.doc_manifest || []);
      if (data.uploaded?.length) openPdfPage(data.uploaded[0].name, 1);

      toast(`Indexed ${data.uploaded.length} document(s) • ${data.total_chunks} total chunks`, "success");
      if (autoEnterStudio) switchView("studio");
    } catch (err) {
      toast(`Upload error: ${err.message}`, "error");
    } finally {
      if (heroTitle) heroTitle.textContent = "DROP PDF OR CLICK TO INDEX";
      if (heroBadge) heroBadge.textContent = "READY";
      if (studioLabel) studioLabel.textContent = "Drop PDFs or Click to Add";
    }
  }

  /* ========================================================================
     6. AGENTIC PIPELINE TELEMETRY & STREAMING CHAT
     ======================================================================== */
  function setAgentStage(activeStage, telemetry = null) {
    const order = ["embed", "search", "floor", "stream"];
    const activeIdx = order.indexOf(activeStage);
    document.querySelectorAll(".agent-node").forEach((node) => {
      const idx = order.indexOf(node.dataset.stage);
      node.classList.remove("running", "done");
      if (activeStage === "complete") {
        node.classList.add("done");
      } else if (idx < activeIdx) {
        node.classList.add("done");
      } else if (idx === activeIdx) {
        node.classList.add("running");
      }
    });

    if (telemetry) {
      $("stage-embed-ms").textContent = "local";
      $("stage-search-ms").textContent = `${telemetry.search_ms}ms`;
      $("stage-floor-ms").textContent = `${telemetry.matched} hit${telemetry.matched === 1 ? "" : "s"}`;
    }
  }

  function renderRichResponse(text, sources = []) {
    let safe = escapeHtml(text || "")
      .replace(/\*\*([^*]+)\*\*/g, "<strong>$1</strong>")
      .replace(/`([^`]+)`/g, "<code>$1</code>")
      .replace(/\n/g, "<br>");

    // Make [1], [2] citation markers clickable emerald pills
    safe = safe.replace(/\[(\d+)\]/g, (_, numStr) => {
      const idx = Number(numStr) - 1;
      const src = sources[idx];
      if (!src) return `[${numStr}]`;
      return `<button type="button" class="cite-pill" data-cite-idx="${idx}" title="Jump to ${escapeHtml(src.doc)} p.${src.page || 1}">[${numStr} &bull; p.${src.page || 1}]</button>`;
    });
    return safe;
  }

  function appendMessage(role, content, sources = []) {
    const stream = $("chat-stream");
    const welcome = stream.querySelector(".chat-welcome");
    if (welcome) welcome.remove();

    const div = document.createElement("div");
    div.className = `msg ${role}`;
    if (role === "assistant") {
      div.innerHTML = `
        <div class="msg-header">
          <span class="msg-title">Grounded Synthesis</span>
          <span class="mono-tag emerald" data-meta-badge>SYNTHESIZING</span>
        </div>
        <div class="msg-body">${renderRichResponse(content, sources)}</div>
      `;
    } else {
      div.innerHTML = renderRichResponse(content, []);
    }
    stream.appendChild(div);
    stream.scrollTo({ top: stream.scrollHeight, behavior: "smooth" });
    return div;
  }

  function bindCitationPills(container, sources) {
    container.querySelectorAll(".cite-pill").forEach((pill) => {
      pill.addEventListener("click", () => {
        const idx = Number(pill.dataset.citeIdx);
        const src = sources[idx];
        if (!src) return;
        window.DocuMindFX.renderFlythrough(
          sources,
          (doc, page, text) => openPdfPage(doc, page, text),
          (active) => updateJumpButton(active)
        );
        window.DocuMindFX.setFlyIndex(idx);
        openPdfPage(src.doc, src.page || 1, src.text);
      });
    });
  }

  function updateJumpButton(src) {
    const btn = $("btn-jump-active-source");
    if (!btn) return;
    if (!src) {
      btn.disabled = true;
      btn.querySelector("span").textContent = "Jump to Cited Page in Reader";
      return;
    }
    btn.disabled = false;
    btn.querySelector("span").textContent = `Jump to ${src.doc} • Page ${src.page || 1}`;
  }

  async function sendQuestion(promptText) {
    const prompt = promptText.trim();
    if (!prompt || state.isStreaming) return;
    if (!state.activeDocs.length) {
      toast("Upload a PDF or load a saved index first.", "error");
      return;
    }

    state.isStreaming = true;
    $("chat-input").value = "";
    $("btn-send").disabled = true;
    state.messages.push({ role: "user", content: prompt });
    appendMessage("user", prompt);

    const botEl = appendMessage("assistant", "Running Hybrid FAISS + BM25 RRF retrieval...", []);
    const bodyEl = botEl.querySelector(".msg-body");
    const badgeEl = botEl.querySelector("[data-meta-badge]");
    setAgentStage("embed");

    const tStart = performance.now();
    let full = "";
    let sources = [];
    const docFilter = state.docFilter.size === state.activeDocs.length ? [] : [...state.docFilter];

    try {
      const res = await fetch("/api/chat/stream", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          prompt,
          provider: $("provider-select").value,
          model: $("model-select").value,
          api_key: $("api-key-input").value,
          top_k: state.topK,
          min_score: state.minScore,
          hybrid: state.hybrid,
          doc_filter: docFilter,
        }),
      });

      if (!res.ok) {
        const err = await res.json().catch(() => ({ detail: "Chat request failed" }));
        bodyEl.innerHTML = escapeHtml(err.detail);
        badgeEl.textContent = "ERROR";
        setAgentStage("complete");
        return;
      }

      const reader = res.body.getReader();
      const decoder = new TextDecoder();
      let buf = "";

      while (true) {
        const { done, value } = await reader.read();
        if (done) break;
        buf += decoder.decode(value, { stream: true });
        const parts = buf.split("\n\n");
        buf = parts.pop() || "";

        for (const p of parts) {
          if (!p.startsWith("data: ")) continue;
          const payload = JSON.parse(p.slice(6));

          if (payload.sources) {
            sources = payload.sources;
            state.lastSources = sources;
            setAgentStage("stream", payload.telemetry || null);
            window.DocuMindFX.renderFlythrough(
              sources,
              (doc, page, text) => openPdfPage(doc, page, text),
              (active) => updateJumpButton(active)
            );
            if (badgeEl) {
              badgeEl.textContent = sources.length
                ? `VERIFIED • ${sources.length} SOURCE${sources.length === 1 ? "" : "S"}`
                : "BELOW EVIDENCE FLOOR";
            }
          }

          if (payload.token) {
            full += payload.token;
            bodyEl.innerHTML = renderRichResponse(full, sources);
            $("chat-stream").scrollTop = $("chat-stream").scrollHeight;
          }

          if (payload.error) {
            full = payload.error;
            bodyEl.innerHTML = escapeHtml(full);
            if (badgeEl) badgeEl.textContent = "INFERENCE ERROR";
          }
        }
      }

      bindCitationPills(bodyEl, sources);
      const totalSec = ((performance.now() - tStart) / 1000).toFixed(2);
      $("stage-stream-ms").textContent = `${totalSec}s`;
      setAgentStage("complete");
      state.messages.push({ role: "assistant", content: full });
    } catch (err) {
      bodyEl.innerHTML = escapeHtml(`Error: ${err.message}`);
      setAgentStage("complete");
    } finally {
      state.isStreaming = false;
      $("btn-send").disabled = false;
    }
  }

  /* ========================================================================
     7. DROPZONE WIRING & EVENT BINDINGS
     ======================================================================== */
  function wireDropzone(zoneId, inputId, autoEnterStudio) {
    const zone = $(zoneId);
    const input = $(inputId);
    if (!zone || !input) return;

    zone.addEventListener("click", () => input.click());
    zone.addEventListener("keydown", (e) => {
      if (e.key === "Enter" || e.key === " ") {
        e.preventDefault();
        input.click();
      }
    });
    input.addEventListener("change", (e) => {
      handlePdfUpload(e.target.files, autoEnterStudio);
      input.value = "";
    });
    zone.addEventListener("dragover", (e) => {
      e.preventDefault();
      zone.classList.add("drag-over");
    });
    zone.addEventListener("dragleave", () => zone.classList.remove("drag-over"));
    zone.addEventListener("drop", (e) => {
      e.preventDefault();
      zone.classList.remove("drag-over");
      handlePdfUpload(e.dataTransfer?.files, autoEnterStudio);
    });
  }

  function bindEvents() {
    // View navigation
    document.querySelectorAll("[data-view]").forEach((btn) => {
      btn.addEventListener("click", (e) => switchView(btn.dataset.view, e));
    });
    $("btn-launch-studio")?.addEventListener("click", (e) => switchView("studio", e));
    $("btn-open-vault")?.addEventListener("click", (e) => switchView("vault", e));
    $("btn-tuning-jump")?.addEventListener("click", (e) => switchView("vault", e));

    // Mobile pane switcher
    document.querySelectorAll(".mobile-pane-btn").forEach((btn) => {
      btn.addEventListener("click", () => {
        document.querySelectorAll(".mobile-pane-btn").forEach((b) => b.classList.remove("active"));
        btn.classList.add("active");
        document.querySelectorAll(".studio-pane").forEach((p) => p.classList.remove("active-mobile"));
        $(btn.dataset.pane)?.classList.add("active-mobile");
      });
    });

    // Dropzones
    wireDropzone("hero-dropzone", "hero-pdf-input", true);
    wireDropzone("studio-dropzone", "pdf-upload-input", false);

    // Reader controls
    $("active-pdf-select").addEventListener("change", (e) => {
      if (e.target.value) openPdfPage(e.target.value, 1);
    });
    $("btn-page-prev").addEventListener("click", () => {
      if (state.activeReaderDoc) openPdfPage(state.activeReaderDoc, Math.max(1, state.activeReaderPage - 1));
    });
    $("btn-page-next").addEventListener("click", () => {
      if (state.activeReaderDoc) openPdfPage(state.activeReaderDoc, state.activeReaderPage + 1);
    });
    $("btn-jump-active-source").addEventListener("click", () => {
      const src = window.DocuMindFX.getActiveSource();
      if (src) openPdfPage(src.doc, src.page || 1, src.text);
    });

    // Provider selector
    $("provider-select").addEventListener("change", (e) => {
      const p = e.target.value;
      $("model-select").classList.toggle("hidden", !p.includes("Ollama"));
      $("api-key-input").classList.toggle("hidden", p.includes("Ollama") || p.includes("Simple"));
    });

    // Theme & FX toggles
    $("btn-theme").addEventListener("click", (e) => {
      const next = state.theme === "dark" ? "light" : "dark";
      window.DocuMindFX.triggerClickReveal(e, null, () => applyTheme(next));
    });
    $("btn-fx").addEventListener("click", (e) => {
      const next = !window.DocuMindFX.isEnabled();
      window.DocuMindFX.setEnabled(next);
      e.currentTarget.classList.toggle("active", next);
    });

    // Precision Tuning Sync (Topbar RRF + Vault Lab)
    const toggleHybrid = () => {
      state.hybrid = !state.hybrid;
      syncTuningControls();
      savePrefs();
    };
    $("rrf-pill").addEventListener("click", toggleHybrid);
    $("vault-hybrid-switch").addEventListener("click", toggleHybrid);

    const toggleOcr = () => {
      state.ocr = !state.ocr;
      syncTuningControls();
      savePrefs();
    };
    $("ocr-toggle").addEventListener("change", (e) => {
      state.ocr = e.target.checked;
      syncTuningControls();
      savePrefs();
    });
    $("vault-ocr-switch").addEventListener("click", toggleOcr);

    $("topk-slider").addEventListener("input", (e) => {
      state.topK = Number(e.target.value);
      syncTuningControls();
      savePrefs();
    });
    $("floor-slider").addEventListener("input", (e) => {
      state.minScore = Number(e.target.value) / 100;
      syncTuningControls();
      savePrefs();
    });

    // Vault Save
    $("btn-save-index").addEventListener("click", async () => {
      const name = $("index-name-input").value.trim();
      if (!name) return toast("Enter a snapshot name first.", "error");
      const res = await fetch("/api/indexes/save", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ name }),
      });
      const d = await res.json();
      if (!res.ok) return toast(d.detail || "Save failed", "error");
      $("index-name-input").value = "";
      renderVaultCards(d.details || [], d.indexes || []);
      toast(`Saved snapshot "${name}"`, "success");
    });

    // Chat submission, Enter-to-send, & Ctrl/Cmd+K focus
    $("chat-form").addEventListener("submit", (e) => {
      e.preventDefault();
      sendQuestion($("chat-input").value);
    });
    $("chat-input").addEventListener("keydown", (e) => {
      if (e.key === "Enter" && !e.shiftKey) {
        e.preventDefault();
        sendQuestion($("chat-input").value);
      }
    });
    window.addEventListener("keydown", (e) => {
      if ((e.ctrlKey || e.metaKey) && e.key.toLowerCase() === "k") {
        e.preventDefault();
        if (state.view !== "studio") switchView("studio");
        $("chat-input").focus();
      }
    });

    document.querySelectorAll(".chip").forEach((c) => {
      c.addEventListener("click", () => sendQuestion(c.textContent));
    });

    $("btn-clear-chat").addEventListener("click", () => {
      window.DocuMindFX.disintegrateElement($("chat-stream"));
      state.messages = [];
      $("chat-stream").innerHTML = `
        <div class="chat-welcome">
          <span class="mono-tag emerald">SESSION RESET</span>
          <h2>Ask Grounded Questions</h2>
          <p>Ready for a new grounded synthesis query across your loaded documents.</p>
        </div>`;
    });

    async function exportTranscript(fmt) {
      if (!state.messages.length) return toast("Nothing to export yet.", "error");
      const res = await fetch("/api/transcript", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ messages: state.messages, fmt }),
      });
      const blob = await res.blob();
      const url = URL.createObjectURL(blob);
      const a = document.createElement("a");
      a.href = url;
      a.download = fmt === "pdf" ? "documind_transcript.pdf" : "documind_transcript.md";
      a.click();
      URL.revokeObjectURL(url);
    }
    $("btn-export-md").addEventListener("click", () => exportTranscript("md"));
    $("btn-export-pdf").addEventListener("click", () => exportTranscript("pdf"));

    window.addEventListener("resize", updateNavIndicator);
  }

  async function init() {
    applyTheme(state.theme);
    syncTuningControls();
    bindEvents();
    window.DocuMindFX.init();

    const hashView = window.location.hash.replace("#", "");
    switchView(["overview", "studio", "vault"].includes(hashView) ? hashView : "overview");
    await refreshHealth();
    requestAnimationFrame(updateNavIndicator);
  }

  init();
})();
