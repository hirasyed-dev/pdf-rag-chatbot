(() => {
  const state = {
    documents: [],
    selectedDocIds: new Set(),
    mode: "chat", // "chat" | "search"
    history: [],
    inspector: {
      open: true,
      tab: "text", // "text" | "pdf"
      docId: null,
      filename: "",
      page: 1,
      pageCount: 1,
      highlightText: "",
    },
  };

  const FRIENDLY_NOTE = "The AI service did not respond, so these are the closest passages instead.";

  // DOM refs
  const mainGrid = document.getElementById("mainGrid");
  const sidebar = document.getElementById("sidebar");
  const docList = document.getElementById("docList");
  const docCountBadge = document.getElementById("docCountBadge");
  const docSearchInput = document.getElementById("docSearchInput");
  const clearScopeBtn = document.getElementById("clearScopeBtn");
  const scopeHint = document.getElementById("scopeHint");
  const composerScopeLabel = document.getElementById("composerScopeLabel");

  const statsText = document.getElementById("statsText");
  const backendPill = document.getElementById("backendPill");
  const backendText = document.getElementById("backendText");

  const dropZone = document.getElementById("dropZone");
  const fileInput = document.getElementById("fileInput");
  const indexFolderBtn = document.getElementById("indexFolderBtn");

  const feed = document.getElementById("feed");
  const welcomeCard = document.getElementById("welcomeCard");
  const composerForm = document.getElementById("composerForm");
  const queryInput = document.getElementById("queryInput");
  const sendBtn = document.getElementById("sendBtn");
  const topKSelect = document.getElementById("topKSelect");
  const pageFilterInput = document.getElementById("pageFilterInput");
  const clearChatBtn = document.getElementById("clearChatBtn");
  const exportChatBtn = document.getElementById("exportChatBtn");

  const inspectorDocName = document.getElementById("inspectorDocName");
  const inspectorMeta = document.getElementById("inspectorMeta");
  const inspectorNav = document.getElementById("inspectorNav");
  const inspectorBody = document.getElementById("inspectorBody");
  const pageIndicator = document.getElementById("pageIndicator");
  const prevPageBtn = document.getElementById("prevPageBtn");
  const nextPageBtn = document.getElementById("nextPageBtn");
  const jumpPageInput = document.getElementById("jumpPageInput");
  const citedPagesBar = document.getElementById("citedPagesBar");
  const toastContainer = document.getElementById("toastContainer");

  // Utilities
  function escapeHtml(str) {
    return String(str)
      .replace(/&/g, "&amp;")
      .replace(/</g, "&lt;")
      .replace(/>/g, "&gt;")
      .replace(/"/g, "&quot;")
      .replace(/'/g, "&#39;");
  }

  function showToast(message, type = "info") {
    const el = document.createElement("div");
    el.className = `toast ${type}`;
    el.textContent = message;
    toastContainer.appendChild(el);
    setTimeout(() => {
      el.style.opacity = "0";
      el.style.transition = "opacity 0.25s";
      setTimeout(() => el.remove(), 260);
    }, 3600);
  }

  // <hl-helpers>
  const STOP_WORDS = new Set([
    "the", "and", "for", "are", "was", "were", "what", "when", "where", "which", "who", "why", "how",
    "that", "this", "these", "those", "with", "from", "about", "does", "have", "they", "their",
    "can", "will", "should", "would", "could", "into", "there", "than", "then", "them", "your",
    "you", "its", "not", "but", "any", "all", "is", "of", "to", "in", "on", "a", "an",
  ]);

  function questionKeywords(question) {
    const words = String(question || "").toLowerCase().match(/[a-z0-9]{3,}/g) || [];
    return words.filter((w) => !STOP_WORDS.has(w));
  }

  // Pick the one sentence (or bullet) of a retrieved passage that best matches the question and the answer.
  function bestSentence(chunk, question, answer) {
    const text = String(chunk || "").replace(/\s+/g, " ").trim();
    if (!text) return "";
    const segments = text
      .split(/(?<=[.!?])\s+|\s*[\u25CF\u2022]\s*/)
      .map((s) => s.trim())
      .filter((s) => s.length > 20);
    if (!segments.length) return text;
    const kws = [...new Set(questionKeywords(`${question || ""} ${answer || ""}`))];
    if (!kws.length) return segments[0];
    const stems = kws.map((k) => k.slice(0, 5));
    const lowers = segments.map((s) => s.toLowerCase());
    // Words that appear in many segments count less than rare ones.
    const df = stems.map((st) => lowers.filter((l) => l.includes(st)).length);
    let best = segments[0];
    let bestScore = -1;
    segments.forEach((seg, i) => {
      let score = 0;
      stems.forEach((st, j) => {
        if (lowers[i].includes(st)) score += 1 / df[j];
      });
      if (score > bestScore) {
        best = seg;
        bestScore = score;
      }
    });
    return best;
  }

  // Find a snippet inside the page text, ignoring differences in spaces and line breaks.
  function findRange(pageText, snippet) {
    const words = String(snippet || "").trim().split(/\s+/).filter(Boolean);
    if (!words.length) return null;
    const esc = (w) => w.replace(/[.*+?^${}()|[\]\\]/g, "\\$&");
    let m = new RegExp(words.map(esc).join("\\s+"), "i").exec(pageText);
    if (m) return [m.index, m.index + m[0].length];
    const head = words.slice(0, 8);
    m = new RegExp(head.map(esc).join("\\s+"), "i").exec(pageText);
    if (m) {
      const end = Math.min(pageText.length, m.index + String(snippet).trim().length);
      return [m.index, end];
    }
    return null;
  }
  // </hl-helpers>

  function renderMarkdownWithCitations(text, citations) {
    let html = escapeHtml(text);

    html = html.replace(/`([^`]+)`/g, "<code>$1</code>");
    html = html.replace(/\*\*([^*]+)\*\*/g, "<strong>$1</strong>");
    html = html.replace(/\*([^*]+)\*/g, "<em>$1</em>");

    // Each [1], [2] becomes a small page link such as "p. 2"
    if (citations && citations.length) {
      html = html.replace(/\[(\d+)\]/g, (match, num) => {
        const idx = parseInt(num, 10);
        const cite = citations.find((c) => c.index === idx);
        if (!cite) return match;
        return `<button type="button" class="cite-inline" data-cite-idx="${idx}" title="Open ${escapeHtml(cite.filename)}, page ${cite.page_number}">p. ${cite.page_number}</button>`;
      });
      // Two citations in a row that point to the same page show as one link
      html = html.replace(
        /(<button[^>]*class="cite-inline"[^>]*>p\. (\d+)<\/button>)(?:[\s,]*<button[^>]*class="cite-inline"[^>]*>p\. \2<\/button>)+/g,
        "$1"
      );
    }

    const lines = html.split("\n");
    const out = [];
    let inList = false;
    for (const line of lines) {
      const trimmed = line.trim();
      if (/^[-*]\s+/.test(trimmed)) {
        if (!inList) {
          out.push("<ul>");
          inList = true;
        }
        out.push(`<li>${trimmed.replace(/^[-*]\s+/, "")}</li>`);
      } else {
        if (inList) {
          out.push("</ul>");
          inList = false;
        }
        if (trimmed) {
          out.push(`<p>${trimmed}</p>`);
        }
      }
    }
    if (inList) out.push("</ul>");
    return out.join("");
  }

  // Only the sources the answer actually refers to, one per page.
  function citedSources(answer, citations) {
    const used = new Set();
    for (const m of String(answer).matchAll(/\[(\d+)\]/g)) used.add(parseInt(m[1], 10));
    const seen = new Set();
    return (citations || []).filter((c) => {
      if (!used.has(c.index)) return false;
      const key = `${c.doc_id}:${c.page_number}`;
      if (seen.has(key)) return false;
      seen.add(key);
      return true;
    });
  }

  // Theme (light by default)
  const savedTheme = localStorage.getItem("pdf_chatbot_theme") || "light";
  document.documentElement.setAttribute("data-theme", savedTheme);
  document.getElementById("themeToggleBtn").addEventListener("click", () => {
    const current = document.documentElement.getAttribute("data-theme");
    const next = current === "dark" ? "light" : "dark";
    document.documentElement.setAttribute("data-theme", next);
    localStorage.setItem("pdf_chatbot_theme", next);
  });

  // Status & Documents
  async function refreshStatus() {
    try {
      const res = await fetch("/status");
      if (!res.ok) return;
      const data = await res.json();
      const docs = data.document_count;
      statsText.textContent = `${docs} document${docs === 1 ? "" : "s"} \u00B7 ${data.total_pages} pages`;

      const { mode } = data.backend;
      const names = { openai: "OpenAI", gemini: "Gemini", ollama: "Ollama" };
      if (mode === "extractive") {
        backendPill.classList.remove("llm-active");
        backendText.textContent = "Passage mode (no API key)";
      } else {
        backendPill.classList.add("llm-active");
        backendText.textContent = `Answers by ${names[mode] || mode}`;
      }
    } catch {
      statsText.textContent = "Offline";
    }
  }

  async function loadDocuments() {
    try {
      const res = await fetch("/documents");
      const data = await res.json();
      state.documents = data.documents || [];
      const validIds = new Set(state.documents.map((d) => d.doc_id));
      for (const id of [...state.selectedDocIds]) {
        if (!validIds.has(id)) state.selectedDocIds.delete(id);
      }
      renderDocuments();
      refreshStatus();
    } catch (err) {
      showToast("Could not load your documents", "error");
    }
  }

  function updateScopeLabels() {
    const count = state.selectedDocIds.size;
    clearScopeBtn.hidden = count === 0;
    if (count === 0) {
      scopeHint.textContent = "Searching all documents";
      composerScopeLabel.textContent = "Scope: All documents";
    } else {
      scopeHint.textContent = `Searching ${count} selected document${count > 1 ? "s" : ""}`;
      composerScopeLabel.textContent = `Scope: ${count} selected document${count > 1 ? "s" : ""}`;
    }
  }

  function renderDocuments() {
    const filter = docSearchInput.value.trim().toLowerCase();
    const filtered = state.documents.filter((d) =>
      d.filename.toLowerCase().includes(filter)
    );
    docCountBadge.textContent = String(state.documents.length);
    updateScopeLabels();

    if (filtered.length === 0) {
      docList.innerHTML = `<div class="empty-docs">${
        state.documents.length === 0
          ? "No PDFs yet. Add one to start."
          : "No documents match your filter."
      }</div>`;
      return;
    }

    docList.innerHTML = "";
    for (const doc of filtered) {
      const isSelected = state.selectedDocIds.has(doc.doc_id);
      const card = document.createElement("div");
      card.className = `doc-card ${isSelected ? "selected" : ""}`;
      card.innerHTML = `
        <div class="doc-card-top">
          <input type="checkbox" class="doc-checkbox" ${isSelected ? "checked" : ""} aria-label="Search only ${escapeHtml(doc.filename)}" />
          <div class="doc-info">
            <div class="doc-name" title="${escapeHtml(doc.filename)}">${escapeHtml(doc.filename)}</div>
            <div class="doc-meta"><span>${doc.page_count} page${doc.page_count === 1 ? "" : "s"}</span></div>
          </div>
        </div>
        <div class="doc-card-actions">
          <button class="doc-action-btn summarize-btn" type="button">Summarize</button>
          <button class="doc-action-btn preview-btn" type="button">View</button>
          <button class="doc-action-btn danger delete-btn" type="button">Delete</button>
        </div>
      `;

      card.querySelector(".doc-checkbox").addEventListener("change", (e) => {
        if (e.target.checked) state.selectedDocIds.add(doc.doc_id);
        else state.selectedDocIds.delete(doc.doc_id);
        renderDocuments();
      });

      card.querySelector(".summarize-btn").addEventListener("click", () => {
        state.selectedDocIds = new Set([doc.doc_id]);
        renderDocuments();
        queryInput.value = `Provide a clear executive summary and key takeaways of ${doc.filename}.`;
        composerForm.dispatchEvent(new Event("submit"));
      });

      card.querySelector(".preview-btn").addEventListener("click", () => {
        openInspector(doc.doc_id, doc.filename, 1, "");
      });

      card.querySelector(".delete-btn").addEventListener("click", async () => {
        if (!confirm(`Delete "${doc.filename}"?`)) return;
        try {
          const res = await fetch(`/documents/${doc.doc_id}`, { method: "DELETE" });
          if (!res.ok) throw new Error("Delete failed");
          showToast(`Deleted ${doc.filename}`, "success");
          if (state.inspector.docId === doc.doc_id) resetInspector();
          await loadDocuments();
        } catch (err) {
          showToast(err.message, "error");
        }
      });

      docList.appendChild(card);
    }
  }

  docSearchInput.addEventListener("input", renderDocuments);
  clearScopeBtn.addEventListener("click", () => {
    state.selectedDocIds.clear();
    renderDocuments();
  });

  // Upload & Folder Indexing
  async function uploadFiles(files) {
    for (const file of files) {
      const form = new FormData();
      form.append("file", file);
      showToast(`Adding ${file.name}...`);
      try {
        const res = await fetch("/documents", { method: "POST", body: form });
        const data = await res.json();
        if (!res.ok) throw new Error(data.detail || "Upload failed");
        if (data.status === "already_indexed") {
          showToast(`${file.name} is already added`, "info");
        } else {
          showToast(`Added ${file.name} (${data.page_count} pages)`, "success");
        }
      } catch (err) {
        showToast(`${file.name}: ${err.message}`, "error");
      }
    }
    await loadDocuments();
  }

  dropZone.addEventListener("click", () => fileInput.click());
  dropZone.addEventListener("keydown", (e) => {
    if (e.key === "Enter" || e.key === " ") fileInput.click();
  });
  fileInput.addEventListener("change", () => {
    if (fileInput.files.length) uploadFiles(fileInput.files);
    fileInput.value = "";
  });
  dropZone.addEventListener("dragover", (e) => {
    e.preventDefault();
    dropZone.classList.add("dragover");
  });
  dropZone.addEventListener("dragleave", () => dropZone.classList.remove("dragover"));
  dropZone.addEventListener("drop", (e) => {
    e.preventDefault();
    dropZone.classList.remove("dragover");
    if (e.dataTransfer.files.length) uploadFiles(e.dataTransfer.files);
  });

  indexFolderBtn.addEventListener("click", async () => {
    indexFolderBtn.disabled = true;
    try {
      const res = await fetch("/index-folder", { method: "POST" });
      const data = await res.json();
      const count = (data.results || []).filter((r) => r.status === "indexed").length;
      showToast(`Folder scanned: ${count} new PDF${count === 1 ? "" : "s"} added`, "success");
      await loadDocuments();
    } catch {
      showToast("Could not scan the folder", "error");
    } finally {
      indexFolderBtn.disabled = false;
    }
  });

  // Mode Switching
  document.querySelectorAll(".mode-tab").forEach((btn) => {
    btn.addEventListener("click", () => {
      document.querySelectorAll(".mode-tab").forEach((b) => {
        b.classList.remove("active");
        b.setAttribute("aria-selected", "false");
      });
      btn.classList.add("active");
      btn.setAttribute("aria-selected", "true");
      state.mode = btn.dataset.mode;
      queryInput.placeholder =
        state.mode === "chat"
          ? "Ask a question about your documents"
          : "Search for a passage";
    });
  });

  // Starter prompts
  document.querySelectorAll(".starter-chip").forEach((chip) => {
    chip.addEventListener("click", () => {
      queryInput.value = chip.dataset.prompt;
      composerForm.dispatchEvent(new Event("submit"));
    });
  });

  // Clear & Export feed
  clearChatBtn.addEventListener("click", () => {
    state.history = [];
    feed.innerHTML = "";
    feed.appendChild(welcomeCard);
    welcomeCard.hidden = false;
    renderCitedPagesBar([]);
  });

  exportChatBtn.addEventListener("click", () => {
    if (!state.history.length) {
      showToast("Nothing to export yet", "info");
      return;
    }
    const lines = ["# AI PDF Chatbot, conversation\n"];
    for (const turn of state.history) {
      const label = turn.role === "user" ? "## Question" : "### Answer";
      lines.push(`${label}\n\n${turn.content}\n`);
    }
    const blob = new Blob([lines.join("\n")], { type: "text/markdown;charset=utf-8" });
    const url = URL.createObjectURL(blob);
    const a = document.createElement("a");
    a.href = url;
    a.download = `pdf_chat_${new Date().toISOString().slice(0, 10)}.md`;
    a.click();
    URL.revokeObjectURL(url);
    showToast("Conversation exported", "success");
  });

  // Auto-resize textarea
  queryInput.addEventListener("input", () => {
    queryInput.style.height = "auto";
    queryInput.style.height = Math.min(queryInput.scrollHeight, 140) + "px";
  });
  queryInput.addEventListener("keydown", (e) => {
    if (e.key === "Enter" && !e.shiftKey) {
      e.preventDefault();
      composerForm.dispatchEvent(new Event("submit"));
    }
  });

  // Submit Chat or Search
  composerForm.addEventListener("submit", async (e) => {
    e.preventDefault();
    const query = queryInput.value.trim();
    if (query.length < 2) {
      showToast("Type at least 2 characters", "error");
      return;
    }
    if (welcomeCard) welcomeCard.hidden = true;

    const topK = parseInt(topKSelect.value, 10) || 5;
    const pageVal = pageFilterInput.value ? parseInt(pageFilterInput.value, 10) : null;
    const docIds = state.selectedDocIds.size ? [...state.selectedDocIds] : null;

    appendUserMessage(query);
    queryInput.value = "";
    queryInput.style.height = "auto";
    sendBtn.disabled = true;

    const loadingEl = appendLoadingBubble();

    try {
      if (state.mode === "chat") {
        const res = await fetch("/chat", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({
            question: query,
            top_k: topK,
            doc_ids: docIds,
            page: pageVal,
            history: state.history,
          }),
        });
        const data = await res.json();
        if (!res.ok) throw new Error(data.detail || "Something went wrong. Try again.");
        loadingEl.remove();
        appendAssistantMessage(data, query);
        state.history.push({ role: "user", content: query });
        state.history.push({ role: "assistant", content: data.answer });
      } else {
        const params = new URLSearchParams({ q: query, top_k: String(topK) });
        if (pageVal) params.append("page", String(pageVal));
        if (docIds) docIds.forEach((id) => params.append("doc_id", id));
        const res = await fetch(`/search?${params.toString()}`);
        const data = await res.json();
        if (!res.ok) throw new Error(data.detail || "Search failed. Try again.");
        loadingEl.remove();
        appendSearchResults(data, query);
      }
    } catch (err) {
      loadingEl.remove();
      showToast(err.message, "error");
    } finally {
      sendBtn.disabled = false;
      feed.scrollTop = feed.scrollHeight;
    }
  });

  function appendUserMessage(text) {
    const div = document.createElement("div");
    div.className = "msg msg-user";
    div.innerHTML = `<div class="msg-bubble">${escapeHtml(text)}</div>`;
    feed.appendChild(div);
    feed.scrollTop = feed.scrollHeight;
  }

  function appendLoadingBubble() {
    const div = document.createElement("div");
    div.className = "msg msg-assistant";
    div.innerHTML = `<div class="msg-bubble"><div class="typing-dots"><span></span><span></span><span></span></div></div>`;
    feed.appendChild(div);
    feed.scrollTop = feed.scrollHeight;
    return div;
  }

  function inspectCitation(cite, question, answer) {
    openInspector(
      cite.doc_id,
      cite.filename,
      cite.page_number,
      bestSentence(cite.text, question, answer)
    );
  }

  function appendAssistantMessage(data, question) {
    const div = document.createElement("div");
    div.className = "msg msg-assistant";
    const citations = data.citations || [];
    const sources = citedSources(data.answer, citations);
    renderCitedPagesBar(sources, question, data.answer);

    const formatted = renderMarkdownWithCitations(data.answer, citations);
    const sourcesHtml = sources
      .map(
        (c) =>
          `<button type="button" class="source-pill" data-cite-idx="${c.index}" title="Open this page">${escapeHtml(c.filename)}, page ${c.page_number}</button>`
      )
      .join("");

    div.innerHTML = `
      <div class="msg-bubble">${formatted}</div>
      ${sources.length ? `<div class="sources-strip">${sourcesHtml}</div>` : ""}
      <div class="msg-meta">
        <button type="button" class="btn-link copy-ans-btn">Copy answer</button>
        ${data.note ? `<span>${escapeHtml(FRIENDLY_NOTE)}</span>` : ""}
      </div>
    `;

    div.querySelector(".copy-ans-btn").addEventListener("click", async () => {
      try {
        await navigator.clipboard.writeText(data.answer);
        showToast("Answer copied", "success");
      } catch {
        showToast("Could not copy", "error");
      }
    });

    div.querySelectorAll("[data-cite-idx]").forEach((btn) => {
      btn.addEventListener("click", () => {
        const idx = parseInt(btn.dataset.citeIdx, 10);
        const cite = citations.find((c) => c.index === idx);
        if (cite) inspectCitation(cite, question, data.answer);
      });
    });

    feed.appendChild(div);
    feed.scrollTop = feed.scrollHeight;
  }

  function appendSearchResults(data, question) {
    const results = data.results || [];
    if (results.length === 0) {
      const empty = document.createElement("div");
      empty.className = "search-card";
      empty.innerHTML = `<div class="search-card-text">No matching passages found.</div>`;
      feed.appendChild(empty);
      return;
    }

    results.forEach((hit) => {
      let shown = bestSentence(hit.text, question, "");
      if (shown.length > 420) shown = shown.slice(0, 417).trimEnd() + "...";
      const card = document.createElement("div");
      card.className = "search-card";
      card.innerHTML = `
        <div class="search-card-head">
          <div class="search-card-title">${escapeHtml(hit.filename)}, page ${hit.page_number}</div>
          <button type="button" class="doc-action-btn inspect-hit-btn">View page</button>
        </div>
        <div class="search-card-text">${escapeHtml(shown)}</div>
      `;
      card.querySelector(".inspect-hit-btn").addEventListener("click", () => {
        openInspector(hit.doc_id, hit.filename, hit.page_number, bestSentence(hit.text, question));
      });
      feed.appendChild(card);
    });
  }

  // Right Inspector
  function setInspectorOpen(open) {
    state.inspector.open = open;
    mainGrid.classList.toggle("inspector-closed", !open);
  }

  function resetInspector() {
    state.inspector.docId = null;
    inspectorDocName.textContent = "Page viewer";
    inspectorMeta.textContent = "Click a page number to see the source";
    inspectorNav.hidden = true;
    inspectorBody.innerHTML = `<div class="inspector-empty"><p>Click a page number in an answer to see the source page with the passage highlighted.</p></div>`;
  }

  async function openInspector(docId, filename, page, highlightText) {
    setInspectorOpen(true);
    state.inspector.docId = docId;
    state.inspector.filename = filename;
    state.inspector.page = page || 1;
    state.inspector.highlightText = highlightText || "";
    inspectorNav.hidden = false;
    await renderInspectorPage();
  }

  async function renderInspectorPage() {
    const { docId, filename, page, tab, highlightText } = state.inspector;
    if (!docId) return;

    inspectorDocName.textContent = filename;
    inspectorMeta.textContent = `Page ${page}`;

    if (tab === "pdf") {
      pageIndicator.textContent = `p. ${page} / ${state.inspector.pageCount || "?"}`;
      inspectorBody.innerHTML = `<iframe class="pdf-frame" src="/documents/${docId}/file#page=${page}" title="PDF page"></iframe>`;
      return;
    }

    inspectorBody.innerHTML = `<div class="typing-dots"><span></span><span></span><span></span></div>`;
    try {
      const res = await fetch(`/documents/${docId}/pages/${page}`);
      const data = await res.json();
      if (!res.ok) throw new Error(data.detail || "Could not load this page");

      state.inspector.pageCount = data.page_count;
      inspectorMeta.textContent = `Page ${data.page_number} of ${data.page_count}`;
      pageIndicator.textContent = `p. ${data.page_number} / ${data.page_count}`;
      prevPageBtn.disabled = data.page_number <= 1;
      nextPageBtn.disabled = data.page_number >= data.page_count;

      const rawText = (data.text || "(This page has no text)").replace(/[\u25CF\u2022]\s*\n\s*/g, "\u25CF ");
      let rendered = escapeHtml(rawText);

      if (highlightText) {
        const range = findRange(rawText, highlightText);
        if (range) {
          const [start, end] = range;
          rendered =
            escapeHtml(rawText.slice(0, start)) +
            `<mark class="cite-highlight" id="activeHighlight">${escapeHtml(rawText.slice(start, end))}</mark>` +
            escapeHtml(rawText.slice(end));
        }
      }

      inspectorBody.innerHTML = `<div class="page-text-box">${rendered}</div>`;
      const mark = document.getElementById("activeHighlight");
      if (mark) mark.scrollIntoView({ behavior: "smooth", block: "center" });
    } catch (err) {
      inspectorBody.innerHTML = `<div class="inspector-empty"><p>${escapeHtml(err.message)}</p></div>`;
    }
  }

  document.querySelectorAll(".ins-tab").forEach((btn) => {
    btn.addEventListener("click", () => {
      document.querySelectorAll(".ins-tab").forEach((b) => b.classList.remove("active"));
      btn.classList.add("active");
      state.inspector.tab = btn.dataset.tab;
      renderInspectorPage();
    });
  });

  prevPageBtn.addEventListener("click", () => {
    if (state.inspector.page > 1) {
      state.inspector.page -= 1;
      state.inspector.highlightText = "";
      renderInspectorPage();
    }
  });
  nextPageBtn.addEventListener("click", () => {
    if (state.inspector.page < state.inspector.pageCount) {
      state.inspector.page += 1;
      state.inspector.highlightText = "";
      renderInspectorPage();
    }
  });

  if (jumpPageInput) {
    jumpPageInput.addEventListener("keydown", (e) => {
      if (e.key === "Enter") {
        e.preventDefault();
        const target = parseInt(jumpPageInput.value, 10);
        if (target >= 1 && target <= state.inspector.pageCount) {
          state.inspector.page = target;
          state.inspector.highlightText = "";
          jumpPageInput.value = "";
          renderInspectorPage();
        } else {
          showToast(`Enter a page between 1 and ${state.inspector.pageCount}`, "error");
        }
      }
    });
  }

  function renderCitedPagesBar(sources, question, answer) {
    if (!citedPagesBar) return;
    if (!sources || !sources.length) {
      citedPagesBar.hidden = true;
      citedPagesBar.innerHTML = "";
      return;
    }
    citedPagesBar.hidden = false;
    citedPagesBar.innerHTML =
      `<span>Sources:</span>` +
      sources
        .map(
          (c) =>
            `<button type="button" class="cited-jump-pill" data-jump-idx="${c.index}">page ${c.page_number}</button>`
        )
        .join("");
    citedPagesBar.querySelectorAll(".cited-jump-pill").forEach((btn) => {
      btn.addEventListener("click", () => {
        const idx = parseInt(btn.dataset.jumpIdx, 10);
        const cite = sources.find((c) => c.index === idx);
        if (cite) inspectCitation(cite, question, answer);
      });
    });
  }

  document.getElementById("toggleInspectorBtn").addEventListener("click", () => {
    setInspectorOpen(!state.inspector.open);
  });
  document.getElementById("closeInspectorBtn").addEventListener("click", () => {
    setInspectorOpen(false);
  });
  document.getElementById("toggleSidebarBtn").addEventListener("click", () => {
    sidebar.classList.toggle("open");
  });

  // Initialize
  loadDocuments();
})();
