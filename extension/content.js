if (!window.__hebsimpLoaded) {
  window.__hebsimpLoaded = true;

  const api = globalThis.browser ?? globalThis.chrome;
  const HEBREW_RE = /[\u0590-\u05FF]/;
  const MAX_PAGE_BLOCKS = 60;
  let activeBlocks = [];

  const LEGACY_LEVELS = { light: "b2", intermediate: "b1", beginner: "a2" };

  function getSettings() {
    return new Promise((resolve) => {
      api.storage.local.get(
        { level: "b1", wordStyle: "inline" },
        (items) => {
          const raw = items?.level || "b1";
          resolve({
            level: LEGACY_LEVELS[raw] || raw,
            wordStyle: items?.wordStyle || "inline",
          });
        }
      );
    });
  }

  function requestSimplify(payload) {
    return new Promise((resolve, reject) => {
      api.runtime.sendMessage({ type: "FETCH_SIMPLIFY", payload }, (response) => {
        const lastErr = api.runtime.lastError;
        if (lastErr) {
          reject(new Error(lastErr.message));
          return;
        }
        if (!response?.ok) {
          reject(new Error(response?.error || "Simplification failed"));
          return;
        }
        resolve(response.data);
      });
    });
  }

  function ensureStyles() {
    if (document.getElementById("hebsimp-style")) return;
    const style = document.createElement("style");
    style.id = "hebsimp-style";
    style.textContent = `
      @keyframes hebsimp-sweep {
        0% { transform: translateX(-100%); }
        100% { transform: translateX(300%); }
      }
      .hebsimp-indeterminate {
        width: 35% !important;
        animation: hebsimp-sweep 1.1s linear infinite;
      }
    `;
    (document.head || document.documentElement).appendChild(style);
  }

  function showProgress(label, percent = null, isError = false) {
    ensureStyles();
    let card = document.getElementById("hebsimp-progress");
    if (!card) {
      card = document.createElement("div");
      card.id = "hebsimp-progress";
      Object.assign(card.style, {
        position: "fixed",
        bottom: "16px",
        right: "16px",
        zIndex: "2147483647",
        width: "240px",
        padding: "10px 12px",
        background: "#ffffff",
        color: "#111111",
        border: "1px solid #111111",
        borderRadius: "10px",
        boxShadow: "0 2px 10px rgba(0,0,0,0.14)",
        fontFamily: "system-ui, -apple-system, sans-serif",
        fontSize: "12px",
        direction: "ltr",
        textAlign: "left",
      });

      const title = document.createElement("div");
      title.id = "hebsimp-progress-label";
      title.style.marginBottom = "6px";
      title.style.fontWeight = "500";

      const track = document.createElement("div");
      track.id = "hebsimp-progress-track";
      Object.assign(track.style, {
        width: "100%",
        height: "6px",
        background: "#e5e5e5",
        border: "1px solid #111111",
        borderRadius: "999px",
        overflow: "hidden",
      });

      const fill = document.createElement("div");
      fill.id = "hebsimp-progress-fill";
      Object.assign(fill.style, {
        height: "100%",
        width: "0%",
        background: "#111111",
        borderRadius: "999px",
        transition: "width 0.18s ease",
      });

      track.appendChild(fill);
      card.append(title, track);
      document.body.appendChild(card);
    }

    const titleEl = document.getElementById("hebsimp-progress-label");
    const trackEl = document.getElementById("hebsimp-progress-track");
    const fillEl = document.getElementById("hebsimp-progress-fill");
    titleEl.textContent = label;
    card.style.background = isError ? "#111111" : "#ffffff";
    card.style.color = isError ? "#ffffff" : "#111111";

    if (isError) {
      trackEl.style.display = "none";
    } else {
      trackEl.style.display = "block";
      if (percent === null) {
        fillEl.classList.add("hebsimp-indeterminate");
      } else {
        fillEl.classList.remove("hebsimp-indeterminate");
        fillEl.style.width = `${Math.max(0, Math.min(100, percent))}%`;
      }
    }
    clearTimeout(card._timer);
    return card;
  }

  function hideProgressLater(ms = 2000) {
    const card = document.getElementById("hebsimp-progress");
    if (!card) return;
    card._timer = setTimeout(() => card.remove(), ms);
  }

  function flashChanged(el) {
    const prevBg = el.style.backgroundColor;
    el.style.transition = "background-color 0.8s ease";
    el.style.backgroundColor = "#efefef";
    setTimeout(() => {
      el.style.backgroundColor = prevBg || "";
    }, 900);
  }

  function extractSentenceContext(fullText, word) {
    const parts = (fullText || "").split(/(?<=[.!?])\s+/);
    const hit = parts.find((p) => p.includes(word));
    return (hit || fullText || word).trim();
  }

  async function simplifySelection() {
    const { level, wordStyle } = await getSettings();
    const active = document.activeElement;

    if (
      active &&
      (active.tagName === "TEXTAREA" ||
        (active.tagName === "INPUT" &&
          /^(text|search|url)$/i.test(active.type || "text"))) &&
      typeof active.selectionStart === "number" &&
      active.selectionStart !== active.selectionEnd
    ) {
      const start = active.selectionStart;
      const end = active.selectionEnd;
      const selected = active.value.slice(start, end).trim();
      if (!selected) return;
      const words = selected.split(/\s+/).filter(Boolean);
      const pass = Number(active.dataset.hebsimpPass || "0") + 1;
      showProgress(
        words.length === 1 ? "Explaining word..." : `Simplifying (pass ${pass})...`,
        null
      );
      try {
        let replacement = "";
        if (words.length === 1) {
          const ctx = extractSentenceContext(active.value, selected);
          const data = await requestSimplify({
            mode: "word",
            word: selected,
            context: ctx,
            level,
            style: wordStyle,
          });
          replacement = data.text || selected;
        } else {
          const lines = selected.split(/\n+/).map((s) => s.trim()).filter(Boolean);
          const data = await requestSimplify({
            texts: lines,
            level,
            pass,
          });
          replacement = data.texts.join("\n");
          active.dataset.hebsimpPass = String(pass);
        }
        active.setRangeText(replacement, start, end, "select");
        showProgress("Simplified", 100);
        hideProgressLater(1600);
      } catch (err) {
        showProgress(err.message, 0, true);
        hideProgressLater(3800);
      }
      return;
    }

    const sel = window.getSelection();
    if (!sel || sel.rangeCount === 0) return;
    const raw = sel.toString().trim();
    if (!raw) return;

    const range = sel.getRangeAt(0).cloneRange();
    const anchorEl =
      range.commonAncestorContainer.nodeType === Node.ELEMENT_NODE
        ? range.commonAncestorContainer
        : range.commonAncestorContainer.parentElement;
    const prevSpan = anchorEl?.closest?.("span[data-hebsimp-pass]");
    const pass = Number(prevSpan?.dataset?.hebsimpPass || "0") + 1;
    const words = raw.split(/\s+/).filter(Boolean);

    showProgress(
      words.length === 1 ? "Explaining word..." : `Simplifying (pass ${pass})...`,
      null
    );
    try {
      let replacement = "";
      if (words.length === 1) {
        const blockEl =
          anchorEl?.closest?.("p, li, h1, h2, h3, h4, blockquote, div, article") ||
          anchorEl;
        const ctx = extractSentenceContext(blockEl?.innerText || "", raw);
        const data = await requestSimplify({
          mode: "word",
          word: raw,
          context: ctx,
          level,
          style: wordStyle,
        });
        replacement = data.text || raw;
      } else {
        const lines = raw.split(/\n+/).map((s) => s.trim()).filter(Boolean);
        const data = await requestSimplify({
          texts: lines,
          level,
          pass,
        });
        replacement = data.texts.join("\n");
      }

      range.deleteContents();
      const span = document.createElement("span");
      span.dataset.hebsimpPass = String(pass);
      span.textContent = replacement;
      range.insertNode(span);
      flashChanged(span);

      const newRange = document.createRange();
      newRange.selectNodeContents(span);
      sel.removeAllRanges();
      sel.addRange(newRange);

      showProgress("Simplified", 100);
      hideProgressLater(1600);
    } catch (err) {
      showProgress(err.message, 0, true);
      hideProgressLater(3800);
    }
  }

  function extractBlocksFromRoot(root) {
    const candidates = Array.from(root.querySelectorAll("h1, h2, h3, p, li"));
    const selected = [];
    for (const el of candidates) {
      if (el.closest("nav, header, footer, aside, script, style, noscript")) {
        continue;
      }
      if (el.offsetParent === null && getComputedStyle(el).position !== "fixed") {
        continue;
      }
      if (selected.some((parent) => parent.contains(el))) continue;
      const text = (el.innerText || "").trim();
      if (!HEBREW_RE.test(text)) continue;
      if (text.split(/\s+/).length < 4) continue;
      selected.push(el);
      if (selected.length >= MAX_PAGE_BLOCKS) break;
    }
    return selected;
  }

  function findPageBlocks() {
    const containers = [
      ...document.querySelectorAll("article, main, [role='main']"),
      document.body,
    ].filter(Boolean);
    let best = [];
    for (const root of containers) {
      const blocks = extractBlocksFromRoot(root);
      if (blocks.length > best.length) {
        best = blocks;
      }
    }
    return best;
  }

  async function preparePageBlocks() {
    activeBlocks = findPageBlocks();
    const { level } = await getSettings();
    if (activeBlocks.length === 0) {
      showProgress("No Hebrew text blocks found", 0, true);
      hideProgressLater(2500);
      return { ok: true, texts: [], level, pass: 0 };
    }
    const prevPass = Number(document.documentElement.dataset.hebsimpPass || "0");
    const pass = prevPass + 1;
    const texts = activeBlocks.map((el) => (el.innerText || "").trim());
    showProgress(`Simplifying 0/${activeBlocks.length} blocks (pass ${pass})...`, 2);
    return { ok: true, texts, level, pass };
  }

  api.runtime.onMessage.addListener((msg, _sender, sendResponse) => {
    if (!msg || typeof msg !== "object") return false;

    if (msg.type === "SIMPLIFY_SELECTION") {
      simplifySelection()
        .then(() => sendResponse({ ok: true }))
        .catch((err) => sendResponse({ ok: false, error: err.message }));
      return true;
    }

    if (msg.type === "PREPARE_PAGE_BLOCKS") {
      preparePageBlocks()
        .then((res) => sendResponse(res))
        .catch((err) => sendResponse({ ok: false, error: err.message }));
      return true;
    }

    if (msg.type === "PAGE_CHUNK") {
      const el = activeBlocks[msg.index];
      if (el && typeof msg.text === "string" && msg.text.trim()) {
        if (msg.changed) {
          el.textContent = msg.text;
          flashChanged(el);
        }
      }
      const done = msg.doneCount || msg.index + 1;
      const total = msg.total || activeBlocks.length || 1;
      const pct = Math.round((done / total) * 100);
      showProgress(`Simplifying ${done}/${total} (${pct}%)`, pct);
      sendResponse({ ok: true });
      return false;
    }

    if (msg.type === "PAGE_DONE") {
      document.documentElement.dataset.hebsimpPass = String(msg.pass || 1);
      showProgress(
        `Done: updated ${msg.changed}/${msg.count} blocks (pass ${msg.pass})`,
        100
      );
      hideProgressLater(2600);
      sendResponse({ ok: true });
      return false;
    }

    return false;
  });
}
