/**
 * DocuMind AI — Midnight Violet 3-Pane RAG Studio Frontend
 */
(() => {
  const state = {
    theme: "dark",
    messages: [],
    activeDocs: [],
    ollamaConnected: false,
    models: [],
  };

  const $ = (id) => document.getElementById(id);

  function escapeHtml(s) {
    return String(s || "").replace(/&/g, "&amp;").replace(/</g, "&lt;").replace(/>/g, "&gt;");
  }

  function renderText(text) {
    return escapeHtml(text || "")
      .replace(/\*\*([^*]+)\*\*/g, "<strong>$1</strong>")
      .replace(/`([^`]+)`/g, "<code>$1</code>")
      .replace(/\n/g, "<br>");
  }

  function openPdfPage(filename, page = 1) {
    if (!filename) return;
    $("pdf-viewer-empty").classList.add("hidden");
    const iframe = $("pdf-iframe");
    iframe.classList.remove("hidden");
    iframe.src = `/api/pdf/${encodeURIComponent(filename)}#page=${page}`;
    const sel = $("active-pdf-select");
    if ([...sel.options].some((o) => o.value === filename)) sel.value = filename;
  }

  async function refreshHealth() {
    try {
      const res = await fetch("/api/health");
      const d = await res.json();
      state.ollamaConnected = d.ollama_connected;
      state.models = d.models || [];
      state.activeDocs = d.active_docs || [];

      const pill = $("status-pill");
      pill.classList.toggle("online", d.ollama_connected);
      pill.classList.toggle("offline", !d.ollama_connected);
      $("status-text").textContent = d.ollama_connected ? `Ollama • ${d.default_model}` : "Ollama Offline";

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
      modSel.innerHTML = "";
      const list = state.models.length ? state.models : [d.default_model || "llama3.2:1b"];
      for (const m of list) {
        const opt = document.createElement("option");
        opt.value = m;
        opt.textContent = m;
        modSel.appendChild(opt);
      }

      updateSavedIndexes(d.saved_indexes || []);
      updateActiveDocsUI(d.active_docs || [], d.total_chunks || 0);
    } catch { }
  }

  function updateSavedIndexes(indexes) {
    const sel = $("saved-indexes-select");
    sel.innerHTML = indexes.length
      ? indexes.map((n) => `<option value="${escapeHtml(n)}">${escapeHtml(n)}</option>`).join("")
      : `<option value="">No saved indexes</option>`;
  }

  function updateActiveDocsUI(docs, chunks) {
    $("chunks-badge").textContent = `${chunks} chunks`;
    $("docs-badge").textContent = `${docs.length} docs`;
    const sel = $("active-pdf-select");
    const prev = sel.value;
    sel.innerHTML = docs.length
      ? docs.map((n) => `<option value="${escapeHtml(n)}">${escapeHtml(n)}</option>`).join("")
      : `<option value="">No PDFs loaded</option>`;
    if (docs.includes(prev)) sel.value = prev;
    else if (docs.length) openPdfPage(docs[0], 1);
  }

  async function uploadPDFs(files) {
    if (!files || !files.length) return;
    const form = new FormData();
    for (const f of files) form.append("files", f);
    form.append("use_ocr", String($("ocr-toggle").checked));
    form.append("reset_existing", "false");

    const res = await fetch("/api/upload", { method: "POST", body: form });
    const data = await res.json();
    if (!res.ok) return alert(data.detail || "Upload failed");
    updateActiveDocsUI(data.active_docs || [], data.total_chunks || 0);
    if (data.uploaded?.length) openPdfPage(data.uploaded[0].name, 1);
  }

  function appendMsg(role, content) {
    const stream = $("chat-stream");
    const welcome = stream.querySelector(".chat-welcome");
    if (welcome) welcome.remove();
    const div = document.createElement("div");
    div.className = `msg ${role}`;
    div.innerHTML = renderText(content);
    stream.appendChild(div);
    stream.scrollTop = stream.scrollHeight;
    return div;
  }

  async function sendQuestion(promptText) {
    const prompt = promptText.trim();
    if (!prompt) return;
    $("chat-input").value = "";
    state.messages.push({ role: "user", content: prompt });
    appendMsg("user", prompt);

    const botEl = appendMsg("assistant", "Searching FAISS + BM25 RRF...");
    let full = "";

    try {
      const res = await fetch("/api/chat/stream", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          prompt,
          provider: $("provider-select").value,
          model: $("model-select").value,
          api_key: $("api-key-input").value,
          hybrid: $("hybrid-toggle").checked,
        }),
      });
      if (!res.ok) {
        const err = await res.json().catch(() => ({ detail: "Chat error" }));
        botEl.innerHTML = renderText(err.detail);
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
            window.ChatPDFFX.renderFlythrough(payload.sources, (doc, page) => openPdfPage(doc, page));
          }
          if (payload.token) {
            full += payload.token;
            botEl.innerHTML = renderText(full);
            $("chat-stream").scrollTop = $("chat-stream").scrollHeight;
          }
          if (payload.error) {
            full = payload.error;
            botEl.innerHTML = renderText(full);
          }
        }
      }
      state.messages.push({ role: "assistant", content: full });
    } catch (err) {
      botEl.innerHTML = renderText(`Error: ${err.message}`);
    }
  }

  function bindEvents() {
    $("provider-select").addEventListener("change", (e) => {
      const p = e.target.value;
      $("model-select").classList.toggle("hidden", !p.includes("Ollama"));
      $("api-key-input").classList.toggle("hidden", p.includes("Ollama") || p.includes("Simple"));
    });

    $("pdf-upload-input").addEventListener("change", (e) => uploadPDFs(e.target.files));
    $("active-pdf-select").addEventListener("change", (e) => {
      if (e.target.value) openPdfPage(e.target.value, 1);
    });

    $("btn-save-index").addEventListener("click", async () => {
      const name = $("index-name-input").value.trim();
      if (!name) return alert("Enter an index name first.");
      const res = await fetch("/api/indexes/save", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ name }),
      });
      const d = await res.json();
      if (!res.ok) return alert(d.detail || "Save failed");
      updateSavedIndexes(d.indexes || []);
    });

    $("btn-load-index").addEventListener("click", async () => {
      const name = $("saved-indexes-select").value;
      if (!name) return;
      const res = await fetch(`/api/indexes/load/${encodeURIComponent(name)}`, { method: "POST" });
      const d = await res.json();
      if (!res.ok) return alert(d.detail || "Load failed");
      updateActiveDocsUI(d.active_docs || [], d.total_chunks || 0);
    });

    $("btn-del-index").addEventListener("click", async () => {
      const name = $("saved-indexes-select").value;
      if (!name) return;
      window.ChatPDFFX.disintegrateElement($("saved-indexes-select"));
      const res = await fetch(`/api/indexes/${encodeURIComponent(name)}`, { method: "DELETE" });
      const d = await res.json();
      updateSavedIndexes(d.indexes || []);
    });

    $("chat-form").addEventListener("submit", (e) => {
      e.preventDefault();
      sendQuestion($("chat-input").value);
    });
    document.querySelectorAll(".chip").forEach((c) =>
      c.addEventListener("click", () => sendQuestion(c.textContent))
    );

    $("btn-clear-chat").addEventListener("click", () => {
      window.ChatPDFFX.disintegrateElement($("chat-stream"));
      state.messages = [];
      $("chat-stream").innerHTML = `<div class="chat-welcome"><h2>Chat cleared</h2><p class="muted">Ask another question below.</p></div>`;
    });

    async function exportTranscript(fmt) {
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

    $("btn-theme").addEventListener("click", (e) => {
      const next = state.theme === "dark" ? "light" : "dark";
      window.ChatPDFFX.triggerClickReveal(e, next === "light" ? "rgba(250,246,252,0.9)" : "rgba(15,8,20,0.9)", () => {
        state.theme = next;
        document.documentElement.setAttribute("data-theme", next);
        e.currentTarget.textContent = next === "dark" ? "☀️ Light" : "🌙 Dark";
      });
    });

    $("btn-fx").addEventListener("click", (e) => {
      const next = !window.ChatPDFFX.isEnabled();
      window.ChatPDFFX.setEnabled(next);
      e.currentTarget.classList.toggle("active", next);
    });
  }

  async function init() {
    bindEvents();
    window.ChatPDFFX.initMomentum();
    window.ChatPDFFX.initFlyControls();
    await refreshHealth();
  }

  init();
})();

