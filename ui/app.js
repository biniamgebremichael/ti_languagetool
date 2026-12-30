(() => {
  const cfg = window.TI_LT_CONFIG || {
    apiBase: "",
    defaultLanguage: "ti"
  };

  const SAMPLE_HTML = `<h3>ኣስመራ</h3>
<p>ኣስመራ ዝዓበየትን ርእሰ ከተማን ኤርትራ እያ። ኣስታት 579 ሽሕ ዝኸውን ህዝቢውን ይቕመጥዋ። ንሶም ተመሃሮ <b>እዩ</b> ። ገብረረ <i>ሠርሐ</i> <b>ቤት</b> ክርስትያን ኣብ ኣብ ኣስመራ,</p>`;

  const state = {
    editor: null,
    fallbackEl: null,
    matches: [],
    plainText: "",
    filter: "all",
    activeMatchId: null,
    debounceTimer: null,
    busyTimer: null,
    isBusy: false,
    isApplyingDom: false,
    requestSeq: 0,
    abortController: null,
    lastCheckWasManual: false,
    user: loadSavedAuth()
  };

  function loadSavedAuth() {
    const token = localStorage.getItem("ti_lt_token");
    const email = localStorage.getItem("ti_lt_email");
    const username = localStorage.getItem("ti_lt_username");
    const apiKey = localStorage.getItem("ti_lt_apikey");
    const isGuest = localStorage.getItem("ti_lt_is_guest") === "true";
    if (token && !isGuest && email) {
      return { loggedIn: true, isGuest: false, token, email, username: email, apiKey };
    }
    if (token && isGuest) {
      return { loggedIn: false, isGuest: true, token, email: null, username: username || "", apiKey: apiKey || "" };
    }
    return {
      loggedIn: false,
      isGuest: true,
      token: null,
      email: null,
      username: "",
      apiKey: ""
    };
  }

  function authHeaders(extra = {}) {
    const headers = { ...extra };
    if (state.user.token) {
      headers.Authorization = `Bearer ${state.user.token}`;
    }
    return headers;
  }

  function authPayloadFields() {
    if (state.user.token) {
      return {};
    }
    if (state.user.apiKey) {
      return { apiKey: state.user.apiKey };
    }
    return {};
  }

  async function ensureGuestSession(forceNew = false) {
    if (!forceNew && state.user.token) {
      try {
        const meRes = await fetch(`${cfg.apiBase}/v1/auth/me`, { headers: authHeaders() });
        if (meRes.ok) {
          const me = await meRes.json();
          state.user.isGuest = Boolean(me.is_guest);
          state.user.loggedIn = !me.is_guest;
          state.user.email = me.email || null;
          state.user.username = me.username || "";
          state.user.apiKey = me.api_key || state.user.apiKey;
          syncUserUI();
          return;
        }
      } catch (_) {}
      if (state.user.loggedIn) {
        // Stored account token expired; clear and issue guest session below
        localStorage.removeItem("ti_lt_token");
        localStorage.removeItem("ti_lt_email");
        localStorage.removeItem("ti_lt_username");
        localStorage.removeItem("ti_lt_apikey");
        localStorage.removeItem("ti_lt_is_guest");
      }
    }

    try {
      const res = await fetch(`${cfg.apiBase}/v1/auth/guest`, { method: "POST" });
      if (!res.ok) return;
      const data = await res.json();
      localStorage.setItem("ti_lt_token", data.access_token);
      localStorage.removeItem("ti_lt_email");
      localStorage.setItem("ti_lt_username", data.username || "");
      localStorage.setItem("ti_lt_apikey", data.api_key || "");
      localStorage.setItem("ti_lt_is_guest", "true");
      state.user = loadSavedAuth();
      syncUserUI();
    } catch (_) {}
  }

  function authQueryString() {
    if (state.user.token) {
      return "";
    }
    if (state.user.apiKey) {
      return `apiKey=${encodeURIComponent(state.user.apiKey)}`;
    }
    return "";
  }

  function escapeHtml(s) {
    return String(s)
      .replace(/&/g, "&amp;")
      .replace(/</g, "&lt;")
      .replace(/>/g, "&gt;")
      .replace(/"/g, "&quot;");
  }

  function escapeAttr(s) {
    return escapeHtml(s).replace(/'/g, "&#39;");
  }

  function getEditorBody() {
    if (state.editor) return state.editor.getBody();
    return state.fallbackEl;
  }

  function getCleanHtml() {
    if (state.editor) {
      // Clone body and unwrap transient .ti-lt-mark spans without touching user's caret
      const clone = state.editor.getBody().cloneNode(true);
      unwrapMarksInRoot(clone);
      return clone.innerHTML;
    }
    if (state.fallbackEl) {
      const clone = state.fallbackEl.cloneNode(true);
      unwrapMarksInRoot(clone);
      return clone.innerHTML;
    }
    return "";
  }

  function unwrapSpans(spans, root) {
    Array.from(spans).forEach((sp) => {
      const parent = sp.parentNode;
      if (!parent) return;
      while (sp.firstChild) {
        parent.insertBefore(sp.firstChild, sp);
      }
      parent.removeChild(sp);
    });
    if (root) root.normalize();
  }

  function unwrapMarksInRoot(root) {
    unwrapSpans(root.querySelectorAll("span.ti-lt-mark"), root);
  }

  function isAutoCheckEnabled() {
    const toggle = document.getElementById("autoCheckToggle");
    return Boolean(toggle && toggle.checked);
  }

  function setEditorMode(mode) {
    if (state.editor) {
      if (state.editor.mode && typeof state.editor.mode.set === "function") {
        state.editor.mode.set(mode);
      } else if (typeof state.editor.setMode === "function") {
        state.editor.setMode(mode);
      }
    } else if (state.fallbackEl) {
      state.fallbackEl.contentEditable = mode === "readonly" ? "false" : "true";
    }
  }

  function setActionControlsDisabled(disabled) {
    document
      .querySelectorAll('[data-check-lock="1"], .sug-chip, .dict-chip')
      .forEach((el) => {
        el.disabled = disabled;
      });
  }

  function setBusy(busy, message) {
    clearTimeout(state.busyTimer);
    state.busyTimer = null;
    const overlay = document.getElementById("editorBusyOverlay");
    const overlayText = document.getElementById("busyOverlayText");

    if (busy) {
      state.isBusy = true;
      setEditorMode("readonly");
      setActionControlsDisabled(true);
      if (overlay) {
        if (overlayText) overlayText.textContent = message || "Checking document... please wait";
        state.busyTimer = setTimeout(() => {
          if (state.isBusy && overlay) overlay.hidden = false;
        }, 1000);
      }
    } else {
      state.isBusy = false;
      if (overlay) overlay.hidden = true;
      setEditorMode("design");
      setActionControlsDisabled(false);
    }
  }

  function setCleanHtml(html) {
    state.isApplyingDom = true;
    try {
      if (state.editor) {
        state.editor.setContent(html);
      } else if (state.fallbackEl) {
        state.fallbackEl.innerHTML = html;
      }
    } finally {
      state.isApplyingDom = false;
    }
  }

  function setAnnotatedHtml(annotatedHtml) {
    state.isApplyingDom = true;
    try {
      if (state.editor) {
        const win = state.editor.getWin();
        const scrollY = win ? win.scrollY : 0;
        state.editor.undoManager.ignore(() => {
          state.editor.setContent(annotatedHtml, { format: "raw" });
        });
        if (win) win.scrollTo(0, scrollY);
      } else if (state.fallbackEl) {
        state.fallbackEl.innerHTML = annotatedHtml;
      }
    } finally {
      state.isApplyingDom = false;
    }
  }

  function scheduleAutoCheck() {
    if (state.isApplyingDom || state.isBusy) return;
    if (!isAutoCheckEnabled()) return;
    clearTimeout(state.debounceTimer);
    state.debounceTimer = setTimeout(() => runHtmlCheck(false), 750);
  }

  function isContextEnabled() {
    const el = document.getElementById("contextCheckToggle");
    return el ? el.checked : false;
  }

  function updateContextBadge(contextUsed, requested) {
    const badge = document.getElementById("contextBadge");
    if (!badge) return;
    if (!requested) {
      badge.textContent = "Context AI: Off";
      badge.style.color = "#64748b";
    } else if (contextUsed) {
      badge.textContent = "Context AI: Active (TiRoBERTa)";
      badge.style.color = "#059669";
    } else {
      badge.textContent = "Context AI: On (DFA mode)";
      badge.style.color = "#0284c7";
    }
  }

  async function runHtmlCheck(manual) {
    if (!manual && !isAutoCheckEnabled()) return;
    if (state.isBusy) return;

    clearTimeout(state.debounceTimer);
    hidePopover();
    const sentHtml = getCleanHtml();
    const statusEl = document.getElementById("checkStatus");
    if (!sentHtml || !sentHtml.replace(/<[^>]*>/g, "").trim()) {
      state.matches = [];
      renderSidebar();
      statusEl.textContent = "Document is empty.";
      return;
    }

    if (state.abortController) {
      state.abortController.abort();
    }
    const controller = new AbortController();
    state.abortController = controller;
    state.lastCheckWasManual = Boolean(manual);
    const mySeq = ++state.requestSeq;

    const useContext = isContextEnabled();
    const t0 = performance.now();
    statusEl.textContent = "Checking Tigrinya spelling & grammar...";
    setBusy(true, "Checking Tigrinya spelling & grammar...");

    try {
      const res = await fetch(`${cfg.apiBase}/v2/check/html`, {
        method: "POST",
        signal: controller.signal,
        headers: authHeaders({ "Content-Type": "application/json" }),
        body: JSON.stringify({
          html: sentHtml,
          language: cfg.defaultLanguage,
          annotate: true,
          useContext,
          ...authPayloadFields()
        })
      });

      if (mySeq !== state.requestSeq) return;
      if (!manual && !isAutoCheckEnabled()) return;

      if (!res.ok) {
        const err = await res.json().catch(() => ({}));
        statusEl.textContent = `Error (${res.status}): ${err.detail || "Check failed"}`;
        return;
      }

      const data = await res.json();
      if (mySeq !== state.requestSeq) return;
      if (getCleanHtml() !== sentHtml) return;

      state.matches = data.matches || [];
      state.plainText = data.plainText || "";
      state.activeMatchId = null;
      updateContextBadge(Boolean(data.contextAware), useContext);

      if (data.annotatedHtml != null) {
        setBusy(false);
        setAnnotatedHtml(data.annotatedHtml);
      }

      renderSidebar();
      const ms = Math.round(performance.now() - t0);
      statusEl.textContent = `Checked in ${ms} ms — ${state.matches.length} issue(s) found.`;
    } catch (e) {
      if (e && e.name === "AbortError") {
        statusEl.textContent = "Check cancelled.";
        return;
      }
      statusEl.textContent = `Network error: ${e.message}`;
    } finally {
      if (state.abortController === controller) {
        state.abortController = null;
      }
      if (state.isBusy) setBusy(false);
    }
  }

  function classifyMatch(m) {
    const it = (m.rule && m.rule.issueType) || "";
    if (it === "misspelling") return "misspelling";
    if (it === "style" || it === "inconsistency" || it === "non-conformance") return "style";
    return "grammar";
  }

  function getMatchWord(m, idx, chars) {
    const body = getEditorBody();
    if (body) {
      const spans = body.querySelectorAll(`span.ti-lt-mark[data-match-id="${idx}"]`);
      if (spans.length) {
        return Array.from(spans)
          .map((s) => s.textContent || "")
          .join("");
      }
    }
    const list = chars || Array.from(state.plainText || "");
    return list.slice(m.offset, m.offset + m.length).join("");
  }

  function renderSidebar() {
    const activeMatches = state.matches
      .map((m, idx) => ({ m, idx, kind: classifyMatch(m) }))
      .filter((x) => !x.m._dismissed);

    const counts = { all: activeMatches.length, misspelling: 0, grammar: 0, style: 0 };
    activeMatches.forEach((x) => {
      counts[x.kind] += 1;
    });

    document.getElementById("cntAll").textContent = counts.all;
    document.getElementById("cntSpell").textContent = counts.misspelling;
    document.getElementById("cntGram").textContent = counts.grammar;
    document.getElementById("cntStyle").textContent = counts.style;
    document.getElementById("issueCountPill").textContent =
      counts.all === 1 ? "1 issue" : `${counts.all} issues`;

    const listEl = document.getElementById("issuesList");
    const visible = activeMatches.filter((x) => state.filter === "all" || x.kind === state.filter);

    if (!visible.length) {
      listEl.innerHTML = activeMatches.length
        ? `<div class="empty-state">No issues in this category.</div>`
        : `<div class="empty-state">ምንም ጌጋ ኣይተረኽበን! (No issues found.)</div>`;
      return;
    }

    const chars = Array.from(state.plainText);
    listEl.innerHTML = visible
      .map(({ m, idx, kind }) => {
        const spanText = getMatchWord(m, idx, chars) || "(space)";
        const sugs = (m.replacements || [])
          .slice(0, 6)
          .map(
            (r) =>
              `<button class="sug-chip" onclick="event.stopPropagation(); window.__tiApp.applyMatch(${idx}, '${escapeAttr(
                r.value
              ).replace(/\\/g, "\\\\")}')">${escapeHtml(r.value)}</button>`
          )
          .join("");
        const dictBtn =
          m.rule.id === "MORFOLOGIK_RULE_TI"
            ? `<button class="dict-chip" onclick="event.stopPropagation(); window.__tiApp.acceptWord('${escapeAttr(
                spanText
              ).replace(/\\/g, "\\\\")}', ${idx})">+ Accept</button>`
            : "";
        const ignoreBtn = `<button class="dict-chip" onclick="event.stopPropagation(); window.__tiApp.ignoreMatch(${idx})">Ignore</button>`;

        return `
          <div class="issue-card type-${kind} ${state.activeMatchId === idx ? "active" : ""}"
               onclick="window.__tiApp.focusMatch(${idx})">
            <div class="issue-top">
              <span class="issue-cat">${escapeHtml(m.rule.category.name)} &middot; ${escapeHtml(m.rule.id)}</span>
            </div>
            <div class="issue-word">${escapeHtml(spanText)}</div>
            <div class="issue-msg">${escapeHtml(m.message)}</div>
            <div class="chip-row">${sugs}${dictBtn}${ignoreBtn}</div>
          </div>`;
      })
      .join("");
  }

  function focusMatch(matchIdx) {
    state.activeMatchId = matchIdx;
    renderSidebar();
    const body = getEditorBody();
    if (!body) return;
    body.querySelectorAll("span.ti-lt-mark.ti-lt-active").forEach((el) => el.classList.remove("ti-lt-active"));
    const spans = body.querySelectorAll(`span.ti-lt-mark[data-match-id="${matchIdx}"]`);
    if (spans.length) {
      spans.forEach((el) => el.classList.add("ti-lt-active"));
      spans[0].scrollIntoView({ behavior: "smooth", block: "center" });
    }
  }

  function applyMatch(matchIdx, replacement) {
    if (state.isBusy) return;
    hidePopover();
    const m = state.matches[matchIdx];
    const body = getEditorBody();
    state.isApplyingDom = true;
    try {
      if (body) {
        const spans = Array.from(body.querySelectorAll(`span.ti-lt-mark[data-match-id="${matchIdx}"]`));
        if (spans.length) {
          const first = spans[0];
          const textNode = first.ownerDocument.createTextNode(replacement);
          first.parentNode.replaceChild(textNode, first);
          for (let i = 1; i < spans.length; i++) {
            spans[i].parentNode.removeChild(spans[i]);
          }
          body.normalize();
          if (state.editor) state.editor.nodeChanged();
        }
      }
    } finally {
      state.isApplyingDom = false;
    }
    if (m) m._dismissed = true;
    if (state.activeMatchId === matchIdx) state.activeMatchId = null;
    renderSidebar();
  }

  function ignoreMatch(matchIdx) {
    if (state.isBusy) return;
    hidePopover();
    const m = state.matches[matchIdx];
    const body = getEditorBody();
    state.isApplyingDom = true;
    try {
      if (body) {
        const spans = body.querySelectorAll(`span.ti-lt-mark[data-match-id="${matchIdx}"]`);
        unwrapSpans(spans, body);
        if (state.editor) state.editor.nodeChanged();
      }
    } finally {
      state.isApplyingDom = false;
    }
    if (m) m._dismissed = true;
    if (state.activeMatchId === matchIdx) state.activeMatchId = null;
    renderSidebar();
  }

  async function acceptWord(word, matchIdx) {
    if (state.isBusy) return;
    hidePopover();
    const clean = (word || "").trim();
    if (!clean) return;
    const statusEl = document.getElementById("checkStatus");
    setBusy(true, `Adding "${clean}" to personal dictionary...`);
    try {
      const res = await fetch(`${cfg.apiBase}/v2/words/add`, {
        method: "POST",
        headers: authHeaders({ "Content-Type": "application/json" }),
        body: JSON.stringify({ word: clean, ...authPayloadFields() })
      });
      if (!res.ok) {
        statusEl.textContent = `Error (${res.status}): Could not save "${clean}".`;
        return;
      }

      const body = getEditorBody();
      const chars = Array.from(state.plainText || "");
      state.isApplyingDom = true;
      try {
        state.matches.forEach((m, idx) => {
          if (m._dismissed) return;
          const matchWord = getMatchWord(m, idx, chars).trim();
          if (idx === matchIdx || matchWord === clean) {
            m._dismissed = true;
            if (body) {
              unwrapSpans(body.querySelectorAll(`span.ti-lt-mark[data-match-id="${idx}"]`), body);
            }
          }
        });
        if (body && state.editor) state.editor.nodeChanged();
      } finally {
        state.isApplyingDom = false;
      }

      if (state.activeMatchId === matchIdx) state.activeMatchId = null;
      renderSidebar();
      await loadPersonalDictionary();
      statusEl.textContent = `Added "${clean}" to personal dictionary.`;
    } catch (e) {
      statusEl.textContent = `Network error: ${e.message}`;
    } finally {
      if (state.isBusy) setBusy(false);
    }
  }

  function showWordPopover(spanEl, matchIdx, clientX, clientY) {
    const m = state.matches[matchIdx];
    if (!m || m._dismissed) return;
    focusMatch(matchIdx);
    const pop = document.getElementById("wordPopover");
    const spanText = getMatchWord(m, matchIdx) || spanEl.textContent;
    const sugs = (m.replacements || [])
      .slice(0, 6)
      .map(
        (r) =>
          `<button class="sug-chip" onclick="window.__tiApp.applyMatch(${matchIdx}, '${escapeAttr(r.value).replace(
            /\\/g,
            "\\\\"
          )}')">${escapeHtml(r.value)}</button>`
      )
      .join("");
    const dictBtn =
      m.rule.id === "MORFOLOGIK_RULE_TI"
        ? `<button class="dict-chip" onclick="window.__tiApp.acceptWord('${escapeAttr(spanText).replace(
            /\\/g,
            "\\\\"
          )}', ${matchIdx})">+ Add to Dictionary</button>`
        : "";
    const ignoreBtn = `<button class="dict-chip" onclick="window.__tiApp.ignoreMatch(${matchIdx})">Ignore</button>`;

    pop.innerHTML = `
      <div style="font-size:0.75rem;color:#64748b;font-weight:700">${escapeHtml(m.rule.id)}</div>
      <div style="font-weight:700;margin:0.15rem 0">${escapeHtml(spanText)}</div>
      <div style="font-size:0.83rem;color:#334155;margin-bottom:0.5rem">${escapeHtml(m.message)}</div>
      <div class="chip-row">${sugs}${dictBtn}${ignoreBtn}</div>`;

    const left = Math.min(window.innerWidth - 330, Math.max(12, clientX));
    const top = Math.min(window.innerHeight - 210, Math.max(12, clientY + 12));
    pop.style.left = `${left}px`;
    pop.style.top = `${top}px`;
    pop.style.display = "block";
  }

  function hidePopover() {
    const pop = document.getElementById("wordPopover");
    if (pop) pop.style.display = "none";
  }

  function bindMarkInteractions(doc, getFrameOffset) {
    const handler = (ev) => {
      const target = ev.target && ev.target.closest ? ev.target.closest("span.ti-lt-mark") : null;
      if (!target) {
        hidePopover();
        return;
      }
      if (ev.type === "contextmenu") ev.preventDefault();
      const matchId = Number(target.getAttribute("data-match-id"));
      const off = getFrameOffset();
      showWordPopover(target, matchId, off.left + ev.clientX, off.top + ev.clientY);
    };
    doc.addEventListener("click", handler);
    doc.addEventListener("contextmenu", handler);
  }

  // Auth & Accepted Dictionary
  function syncUserUI() {
    const badge = document.getElementById("accountBadge");
    const loginBtn = document.getElementById("authNavBtn");
    const logoutBtn = document.getElementById("logoutBtn");
    const ownerLbl = document.getElementById("dictOwnerLabel");

    if (state.user.loggedIn && state.user.email) {
      badge.textContent = `Signed in: ${state.user.email}`;
      loginBtn.style.display = "none";
      logoutBtn.style.display = "inline-block";
      if (ownerLbl) ownerLbl.textContent = state.user.email;
    } else {
      badge.textContent = "Guest session";
      loginBtn.style.display = "inline-block";
      logoutBtn.style.display = "none";
      if (ownerLbl) ownerLbl.textContent = "Guest (temporary passwordless session)";
    }
  }

  async function loadPersonalDictionary() {
    const qs = authQueryString();
    const url = `${cfg.apiBase}/v2/words?limit=200${qs ? "&" + qs : ""}`;
    try {
      const res = await fetch(url, { headers: authHeaders() });
      if (!res.ok) return;
      const data = await res.json();
      const words = data.words || [];
      document.getElementById("dictCount").textContent = words.length;
      const container = document.getElementById("dictWordsContainer");
      if (container) {
        container.innerHTML = words.length
          ? words
              .map(
                (w) =>
                  `<span class="dict-tag">${escapeHtml(w)} <button title="Remove" onclick="window.__tiApp.deleteDictWord('${escapeAttr(
                    w
                  ).replace(/\\/g, "\\\\")}')">&times;</button></span>`
              )
              .join("")
          : `<span style="color:#64748b;font-size:0.85rem">No accepted words saved yet.</span>`;
      }
    } catch (_) {}
  }

  window.addWordFromModal = async () => {
    const input = document.getElementById("dictNewWord");
    const word = input.value.trim();
    if (!word) return;
    await acceptWord(word);
    input.value = "";
  };

  async function deleteDictWord(word) {
    if (state.isBusy) return;
    setBusy(true, `Removing "${word}" from dictionary...`);
    try {
      await fetch(`${cfg.apiBase}/v2/words/delete`, {
        method: "POST",
        headers: authHeaders({ "Content-Type": "application/json" }),
        body: JSON.stringify({ word, ...authPayloadFields() })
      });
      await loadPersonalDictionary();
    } finally {
      if (state.isBusy) setBusy(false);
    }
    if (isAutoCheckEnabled()) await runHtmlCheck(false);
  }

  window.submitAuth = async (kind) => {
    const email = document.getElementById("authEmail").value.trim();
    const password = document.getElementById("authPassword").value;
    const errEl = document.getElementById("authError");
    const noticeEl = document.getElementById("authNotice");
    const resendBtn = document.getElementById("resendVerifyBtn");
    errEl.textContent = "";
    if (noticeEl) noticeEl.textContent = "";
    if (resendBtn) resendBtn.style.display = "none";

    const headers = { "Content-Type": "application/json" };
    if (kind === "login" && state.user.isGuest && state.user.token) {
      headers["X-Guest-Token"] = state.user.token;
    }

    const res = await fetch(`${cfg.apiBase}/v1/auth/${kind}`, {
      method: "POST",
      headers,
      body: JSON.stringify({ email, password })
    });
    const data = await res.json().catch(() => ({}));
    if (!res.ok) {
      errEl.textContent = data.detail || "Authentication failed";
      if (res.status === 403 && resendBtn) {
        resendBtn.style.display = "inline-block";
      }
      return;
    }

    if (kind === "register" && data.verification_required) {
      if (noticeEl) {
        noticeEl.textContent =
          data.message || "Account created! Please verify your email address before logging in.";
      }
      if (resendBtn) resendBtn.style.display = "inline-block";
      return;
    }

    localStorage.setItem("ti_lt_token", data.access_token);
    localStorage.setItem("ti_lt_email", data.email);
    localStorage.setItem("ti_lt_username", data.username || data.email);
    localStorage.setItem("ti_lt_apikey", data.api_key);
    localStorage.setItem("ti_lt_is_guest", "false");
    state.user = loadSavedAuth();
    syncUserUI();
    closeModal("authModal");
    await loadPersonalDictionary();
    if (isAutoCheckEnabled()) await runHtmlCheck(false);
  };

  window.resendVerificationEmail = async () => {
    const email = document.getElementById("authEmail").value.trim();
    const errEl = document.getElementById("authError");
    const noticeEl = document.getElementById("authNotice");
    errEl.textContent = "";
    if (!email) {
      errEl.textContent = "Enter your email address first.";
      return;
    }
    const res = await fetch(`${cfg.apiBase}/v1/auth/resend-verification`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ email })
    });
    const data = await res.json().catch(() => ({}));
    if (!res.ok) {
      errEl.textContent = data.detail || "Could not resend verification email";
      return;
    }
    if (noticeEl) noticeEl.textContent = data.message || "Verification email sent.";
  };

  window.logoutUser = async () => {
    localStorage.removeItem("ti_lt_token");
    localStorage.removeItem("ti_lt_email");
    localStorage.removeItem("ti_lt_username");
    localStorage.removeItem("ti_lt_apikey");
    localStorage.removeItem("ti_lt_is_guest");
    state.user = loadSavedAuth();
    syncUserUI();
    await ensureGuestSession(true);
    await loadPersonalDictionary();
    if (isAutoCheckEnabled()) await runHtmlCheck(false);
  };

  // Global UI actions
  window.runHtmlCheck = runHtmlCheck;
  window.setFilter = (filter, btn) => {
    state.filter = filter;
    document.querySelectorAll(".tab-btn").forEach((b) => b.classList.remove("active"));
    if (btn) btn.classList.add("active");
    renderSidebar();
  };
  window.loadSampleHtml = () => {
    if (state.isBusy) return;
    setCleanHtml(SAMPLE_HTML);
    if (isAutoCheckEnabled()) {
      runHtmlCheck(false);
    } else {
      state.matches = [];
      state.activeMatchId = null;
      renderSidebar();
      document.getElementById("checkStatus").textContent = "Sample loaded. Click Check Document to spellcheck.";
    }
  };
  window.clearEditor = () => {
    if (state.isBusy) return;
    setCleanHtml("<p></p>");
    state.matches = [];
    state.activeMatchId = null;
    renderSidebar();
    document.getElementById("checkStatus").textContent = "Document cleared.";
  };
  window.copyCleanHtml = async () => {
    const clean = getCleanHtml();
    await navigator.clipboard.writeText(clean);
    document.getElementById("checkStatus").textContent = "Clean formatted HTML copied to clipboard.";
  };
  window.openAuthModal = () => document.getElementById("authModal").classList.add("open");
  window.openDictModal = async () => {
    await loadPersonalDictionary();
    document.getElementById("dictModal").classList.add("open");
  };
  window.openRawHtmlModal = () => {
    document.getElementById("rawHtmlInput").value = getCleanHtml();
    document.getElementById("rawHtmlModal").classList.add("open");
  };
  window.applyRawHtml = () => {
    if (state.isBusy) return;
    const raw = document.getElementById("rawHtmlInput").value;
    setCleanHtml(raw);
    closeModal("rawHtmlModal");
    if (isAutoCheckEnabled()) {
      runHtmlCheck(false);
    } else {
      state.matches = [];
      state.activeMatchId = null;
      renderSidebar();
      document.getElementById("checkStatus").textContent = "HTML loaded. Click Check Document to spellcheck.";
    }
  };
  window.closeModal = (id) => document.getElementById(id).classList.remove("open");

  window.__tiApp = { applyMatch, acceptWord, ignoreMatch, focusMatch, deleteDictWord };

  function initFallbackEditor() {
    const ta = document.getElementById("tiEditor");
    const div = document.createElement("div");
    div.className = "fallback-editor";
    div.contentEditable = "true";
    div.innerHTML = SAMPLE_HTML;
    ta.replaceWith(div);
    state.fallbackEl = div;
    div.addEventListener("input", scheduleAutoCheck);
    div.addEventListener("paste", () => {
      if (isAutoCheckEnabled()) scheduleAutoCheck();
    });
    bindMarkInteractions(div, () => ({ left: 0, top: 0 }));
    if (isAutoCheckEnabled()) {
      runHtmlCheck(false);
    } else {
      document.getElementById("checkStatus").textContent = "Auto-check is off. Click Check Document to spellcheck.";
    }
  }

  function initAutoCheckToggle() {
    const toggle = document.getElementById("autoCheckToggle");
    if (!toggle) return;
    const saved = localStorage.getItem("ti_lt_auto_check");
    toggle.checked = saved === null ? true : saved === "true";
    toggle.addEventListener("change", () => {
      localStorage.setItem("ti_lt_auto_check", String(toggle.checked));
      if (!toggle.checked) {
        clearTimeout(state.debounceTimer);
        if (state.abortController && !state.lastCheckWasManual) {
          state.abortController.abort();
        }
        const statusEl = document.getElementById("checkStatus");
        if (statusEl) statusEl.textContent = "Auto-check is off. Click Check Document to spellcheck.";
      }
    });
  }

  function initContextToggle() {
    const toggle = document.getElementById("contextCheckToggle");
    if (!toggle) return;
    const saved = localStorage.getItem("ti_lt_use_context_v2");
    toggle.checked = saved === null ? false : saved === "true";
    updateContextBadge(false, toggle.checked);
    toggle.addEventListener("change", () => {
      localStorage.setItem("ti_lt_use_context_v2", String(toggle.checked));
      updateContextBadge(false, toggle.checked);
      if (isAutoCheckEnabled()) {
        runHtmlCheck(false);
      } else {
        const statusEl = document.getElementById("checkStatus");
        if (statusEl) statusEl.textContent = "Context AI preference saved. Click Check Document to run.";
      }
    });
  }

  async function initEditor() {
    initAutoCheckToggle();
    initContextToggle();
    syncUserUI();

    const params = new URLSearchParams(window.location.search);
    if (params.get("verified") === "1") {
      if (window.history && window.history.replaceState) {
        window.history.replaceState({}, document.title, window.location.pathname);
      }
      const noticeEl = document.getElementById("authNotice");
      if (noticeEl) noticeEl.textContent = "Your email is verified! Please log in with your email and password.";
      window.openAuthModal();
    }

    await ensureGuestSession();
    await loadPersonalDictionary();

    if (typeof window.tinymce === "undefined") {
      initFallbackEditor();
      return;
    }

    window.tinymce.init({
      selector: "#tiEditor",
      height: 500,
      menubar: "file edit insert format tools table",
      plugins: "lists link table code paste autoresize",
      toolbar:
        "tiCheck | undo redo | blocks formatselect | bold italic underline | alignleft aligncenter alignright | bullist numlist | removeformat code",
      paste_data_images: false,
      content_style: `
        body { font-family: "Noto Sans Ethiopic", "Ebrima", "Nyala", sans-serif; font-size: 16px; line-height: 1.7; padding: 10px 14px; color: #0f172a; }
        .ti-lt-mark { border-radius: 2px; cursor: pointer; }
        .ti-lt-spelling { text-decoration: underline wavy #ef4444; background: rgba(239, 68, 68, 0.08); }
        .ti-lt-grammar { text-decoration: underline wavy #f59e0b; background: rgba(245, 158, 11, 0.1); }
        .ti-lt-style { text-decoration: underline dashed #8b5cf6; background: rgba(139, 92, 246, 0.08); }
        .ti-lt-active { background: rgba(14, 165, 233, 0.22) !important; outline: 1px solid #0ea5e9; }
      `,
      setup(editor) {
        state.editor = editor;
        editor.ui.registry.addButton("tiCheck", {
          text: "✓ Spellcheck",
          tooltip: "Check Tigrinya spelling & grammar",
          onAction: () => runHtmlCheck(true)
        });
        editor.on("init", () => {
          setCleanHtml(SAMPLE_HTML);
          const iframe = editor.getContentAreaContainer().querySelector("iframe");
          bindMarkInteractions(editor.getDoc(), () => {
            if (!iframe) return { left: 0, top: 0 };
            const r = iframe.getBoundingClientRect();
            return { left: r.left, top: r.top };
          });
          if (isAutoCheckEnabled()) {
            runHtmlCheck(false);
          } else {
            document.getElementById("checkStatus").textContent = "Auto-check is off. Click Check Document to spellcheck.";
          }
        });
        editor.on("input", scheduleAutoCheck);
        editor.on("PastePostProcess", () => {
          if (isAutoCheckEnabled()) scheduleAutoCheck();
        });
      }
    });
  }

  document.addEventListener("click", (e) => {
    const pop = document.getElementById("wordPopover");
    if (pop && pop.style.display === "block" && !pop.contains(e.target)) {
      hidePopover();
    }
  });

  window.addEventListener("DOMContentLoaded", initEditor);
})();
