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
        { level: "b1", wordStyle: "popup", showChanges: false },
        (items) => {
          const raw = items?.level || "b1";
          resolve({
            level: LEGACY_LEVELS[raw] || raw,
            wordStyle: items?.wordStyle || "popup",
            showChanges: Boolean(items?.showChanges),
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
      .hebsimp-del {
        background: #fee2e2;
        color: #991b1b;
        text-decoration: line-through;
        padding: 0 3px;
        border-radius: 4px;
        user-select: none;
        -webkit-user-select: none;
      }
      .hebsimp-add {
        background: #dcfce7;
        color: #14532d;
        text-decoration: none;
        border-bottom: 1.5px solid #14532d;
        padding: 0 3px;
        border-radius: 4px;
      }
      .hebsimp-word-gloss {
        border-bottom: 2px dotted #111827;
        text-decoration: none;
        cursor: pointer;
        border-radius: 2px;
        transition: background-color 0.15s ease;
      }
      .hebsimp-word-gloss:hover {
        background-color: rgba(17, 24, 39, 0.07);
      }
    `;
    (document.head || document.documentElement).appendChild(style);
  }

  let activePopupHideTimer = null;

  function hideWordPopup() {
    const pop = document.getElementById("hebsimp-word-popup");
    if (pop) pop.remove();
  }

  function showWordPopup(targetEl) {
    ensureStyles();
    clearTimeout(activePopupHideTimer);
    hideWordPopup();

    const word = targetEl.dataset.hebsimpWord || targetEl.textContent || "";
    const vocalized = targetEl.dataset.hebsimpVocalized || word;
    const rep = targetEl.dataset.hebsimpReplacement || "";
    const gloss = targetEl.dataset.hebsimpGloss || rep;
    if (!rep && !gloss) return;

    const pop = document.createElement("div");
    pop.id = "hebsimp-word-popup";
    Object.assign(pop.style, {
      position: "fixed",
      zIndex: "2147483647",
      maxWidth: "280px",
      minWidth: "150px",
      padding: "10px 14px",
      background: "#ffffff",
      color: "#111827",
      border: "1px solid #d1d5db",
      borderRadius: "10px",
      boxShadow: "0 6px 20px rgba(0, 0, 0, 0.14)",
      fontFamily: 'system-ui, -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif',
      direction: "rtl",
      textAlign: "right",
      lineHeight: "1.5",
    });

    const header = document.createElement("div");
    Object.assign(header.style, {
      fontSize: "16px",
      fontWeight: "600",
      color: "#111827",
      marginBottom: gloss && gloss !== rep ? "3px" : "0",
    });
    header.textContent = rep && rep !== word ? `${vocalized} ← ${rep}` : vocalized;
    pop.appendChild(header);

    if (gloss && gloss !== rep) {
      const body = document.createElement("div");
      Object.assign(body.style, {
        fontSize: "14.5px",
        color: "#4b5563",
      });
      body.textContent = gloss;
      pop.appendChild(body);
    } else if (gloss && rep === word) {
      const body = document.createElement("div");
      Object.assign(body.style, {
        fontSize: "14.5px",
        color: "#4b5563",
      });
      body.textContent = gloss;
      pop.appendChild(body);
    }

    document.body.appendChild(pop);

    const rect = targetEl.getBoundingClientRect();
    const popRect = pop.getBoundingClientRect();
    let top = rect.top - popRect.height - 8;
    if (top < 8) {
      top = rect.bottom + 8;
    }
    let left = rect.right - popRect.width;
    if (left < 8) left = 8;
    if (left + popRect.width > window.innerWidth - 8) {
      left = window.innerWidth - popRect.width - 8;
    }
    pop.style.top = `${Math.round(top)}px`;
    pop.style.left = `${Math.round(left)}px`;

    pop.addEventListener("mouseenter", () => clearTimeout(activePopupHideTimer));
    pop.addEventListener("mouseleave", () => {
      activePopupHideTimer = setTimeout(hideWordPopup, 220);
    });
  }

  function initWordSpan(span, word, replacement, gloss, vocalized) {
    span.dataset.hebsimpWordItem = "true";
    span.dataset.hebsimpWord = word;
    span.dataset.hebsimpVocalized = vocalized || word;
    span.dataset.hebsimpReplacement = replacement || word;
    span.dataset.hebsimpGloss = gloss || replacement || word;
    if (!span.dataset.hebsimpBound) {
      span.dataset.hebsimpBound = "true";
      span.addEventListener("mouseenter", () => {
        if (span.dataset.hebsimpActiveStyle === "popup") showWordPopup(span);
      });
      span.addEventListener("mouseleave", () => {
        if (span.dataset.hebsimpActiveStyle === "popup") {
          activePopupHideTimer = setTimeout(hideWordPopup, 260);
        }
      });
      span.addEventListener("click", (e) => {
        if (span.dataset.hebsimpActiveStyle === "popup") {
          e.stopPropagation();
          showWordPopup(span);
        }
      });
    }
  }

  function renderWordSpan(span, wordStyle, showChanges) {
    const word = span.dataset.hebsimpWord || "";
    const vocalized = span.dataset.hebsimpVocalized || word;
    const rep = span.dataset.hebsimpReplacement || word;
    const gloss = span.dataset.hebsimpGloss || rep || word;
    span.dataset.hebsimpActiveStyle = wordStyle;

    if (wordStyle === "popup") {
      span.className = "hebsimp-word-gloss";
      delete span.dataset.hebsimpSimplified;
      span.textContent = vocalized;
      return;
    }

    span.className = "";
    const outText =
      wordStyle === "parenthesis" ? `${vocalized} (${gloss})` : rep;
    renderElementContent(span, word, outText, showChanges);
  }

  function refreshAllWordItems(wordStyle, showChanges) {
    if (wordStyle !== "popup") hideWordPopup();
    document.querySelectorAll('[data-hebsimp-word-item="true"]').forEach((span) => {
      renderWordSpan(span, wordStyle, showChanges);
    });
  }

  document.addEventListener("click", (e) => {
    const pop = document.getElementById("hebsimp-word-popup");
    if (!pop) return;
    if (!pop.contains(e.target) && !e.target?.classList?.contains?.("hebsimp-word-gloss")) {
      hideWordPopup();
    }
  });

  function computeWordDiff(src, out) {
    const a = (src || "").trim() ? src.trim().split(/\s+/) : [];
    const b = (out || "").trim() ? out.trim().split(/\s+/) : [];
    const n = a.length;
    const m = b.length;
    if (n * m > 250000) {
      return [{ type: "eq", text: out }];
    }
    const dp = Array.from({ length: n + 1 }, () => new Uint16Array(m + 1));
    for (let i = n - 1; i >= 0; i--) {
      for (let j = m - 1; j >= 0; j--) {
        dp[i][j] = a[i] === b[j]
          ? dp[i + 1][j + 1] + 1
          : Math.max(dp[i + 1][j], dp[i][j + 1]);
      }
    }
    const ops = [];
    let i = 0;
    let j = 0;
    while (i < n && j < m) {
      if (a[i] === b[j]) {
        ops.push({ type: "eq", text: b[j] });
        i++;
        j++;
      } else if (dp[i + 1][j] >= dp[i][j + 1]) {
        ops.push({ type: "del", text: a[i] });
        i++;
      } else {
        ops.push({ type: "add", text: b[j] });
        j++;
      }
    }
    while (i < n) ops.push({ type: "del", text: a[i++] });
    while (j < m) ops.push({ type: "add", text: b[j++] });
    const merged = [];
    for (const op of ops) {
      const prev = merged[merged.length - 1];
      if (prev && prev.type === op.type) {
        prev.text += " " + op.text;
      } else {
        merged.push({ ...op });
      }
    }
    return merged;
  }

  function harvestNestedWords(el) {
    if (el.dataset.hebsimpWordItem === "true") return;
    if (!el._hebsimpWords) el._hebsimpWords = new Map();
    el.querySelectorAll?.('[data-hebsimp-word-item="true"]')?.forEach((child) => {
      const w = child.dataset.hebsimpWord;
      if (w) {
        el._hebsimpWords.set(w, {
          word: w,
          vocalized: child.dataset.hebsimpVocalized || w,
          replacement: child.dataset.hebsimpReplacement || w,
          gloss: child.dataset.hebsimpGloss || w,
          pass: child.dataset.hebsimpPass || "1",
        });
      }
    });
  }

  function wrapWordInContainer(root, item, wordStyle, showChanges) {
    const walker = document.createTreeWalker(root, NodeFilter.SHOW_TEXT);
    const textNodes = [];
    let current = walker.nextNode();
    while (current) {
      const parentEl = current.parentElement;
      if (
        parentEl &&
        !parentEl.closest('.hebsimp-del, [data-hebsimp-word-item="true"]')
      ) {
        textNodes.push(current);
      }
      current = walker.nextNode();
    }
    for (const node of textNodes) {
      const val = node.nodeValue || "";
      let needle = item.word;
      let idx = val.indexOf(needle);
      if (idx === -1 && item.vocalized) {
        needle = item.vocalized;
        idx = val.indexOf(needle);
      }
      if (idx === -1) continue;
      const before = val.slice(0, idx);
      const after = val.slice(idx + needle.length);
      const span = document.createElement("span");
      span.dataset.hebsimpPass = item.pass;
      initWordSpan(span, item.word, item.replacement, item.gloss, item.vocalized);
      renderWordSpan(span, wordStyle, showChanges);
      const frag = document.createDocumentFragment();
      if (before) frag.appendChild(document.createTextNode(before));
      frag.appendChild(span);
      if (after) frag.appendChild(document.createTextNode(after));
      node.parentNode?.replaceChild(frag, node);
      break;
    }
  }

  function rehydrateNestedWords(el, showChanges) {
    if (
      el.dataset.hebsimpWordItem === "true" ||
      !el._hebsimpWords ||
      el._hebsimpWords.size === 0
    ) {
      return;
    }
    getSettings().then(({ wordStyle }) => {
      for (const item of el._hebsimpWords.values()) {
        wrapWordInContainer(el, item, wordStyle, showChanges);
      }
    });
  }

  function renderElementContent(el, srcText, outText, showChanges) {
    ensureStyles();
    harvestNestedWords(el);
    if (!el.dataset.hebsimpSource) {
      el.dataset.hebsimpSource = srcText;
    }
    el.dataset.hebsimpSimplified = outText;
    if (!showChanges) {
      el.textContent = outText;
      rehydrateNestedWords(el, showChanges);
      return;
    }
    const orig = el.dataset.hebsimpSource || srcText;
    const ops = computeWordDiff(orig, outText);
    const frag = document.createDocumentFragment();
    ops.forEach((op, idx) => {
      if (idx > 0) frag.appendChild(document.createTextNode(" "));
      if (op.type === "del") {
        const del = document.createElement("del");
        del.className = "hebsimp-del";
        del.textContent = op.text;
        frag.appendChild(del);
      } else if (op.type === "add") {
        const ins = document.createElement("ins");
        ins.className = "hebsimp-add";
        ins.textContent = op.text;
        frag.appendChild(ins);
      } else {
        frag.appendChild(document.createTextNode(op.text));
      }
    });
    el.replaceChildren(frag);
    rehydrateNestedWords(el, showChanges);
  }

  function refreshAllSimplifiedElements(showChanges) {
    document.querySelectorAll("[data-hebsimp-simplified]").forEach((el) => {
      if (el.dataset.hebsimpWordItem === "true") return;
      renderElementContent(
        el,
        el.dataset.hebsimpSource || "",
        el.dataset.hebsimpSimplified || "",
        showChanges
      );
    });
    getSettings().then(({ wordStyle }) => {
      refreshAllWordItems(wordStyle, showChanges);
    });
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
    const { level, wordStyle, showChanges } = await getSettings();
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
    const range = sel.getRangeAt(0).cloneRange();
    const fragClone = range.cloneContents();
    fragClone.querySelectorAll?.(".hebsimp-del")?.forEach((n) => n.remove());
    const raw = (fragClone.textContent || sel.toString()).trim();
    if (!raw) return;

    const anchorEl =
      range.commonAncestorContainer.nodeType === Node.ELEMENT_NODE
        ? range.commonAncestorContainer
        : range.commonAncestorContainer.parentElement;
    const prevSpan = anchorEl?.closest?.("span[data-hebsimp-pass]");
    const prevPassEl = anchorEl?.closest?.("[data-hebsimp-pass]");
    const elemPass = Number(prevPassEl?.dataset?.hebsimpPass || "0");
    const pagePass = Number(document.documentElement.dataset.hebsimpPass || "0");
    const pass = Math.max(elemPass, pagePass) + 1;
    const words = raw.split(/\s+/).filter(Boolean);

    showProgress(
      words.length === 1 ? "Explaining word..." : `Simplifying (pass ${pass})...`,
      null
    );
    try {
      let replacement = "";
      let wordData = null;
      if (words.length === 1) {
        const blockEl =
          anchorEl?.closest?.("p, li, h1, h2, h3, h4, blockquote, div, article") ||
          anchorEl;
        const ctx = extractSentenceContext(blockEl?.innerText || "", raw);
        const reqStyle = wordStyle === "parenthesis" ? "parenthesis" : "inline";
        wordData = await requestSimplify({
          mode: "word",
          word: raw,
          context: ctx,
          level,
          style: reqStyle,
        });
        replacement = wordData.text || raw;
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
      if (words.length === 1 && wordData) {
        const origWord = prevSpan?.dataset?.hebsimpWord || raw;
        const vocalizedWord =
          wordData.vocalized_word || prevSpan?.dataset?.hebsimpVocalized || origWord;
        const repWord = wordData.replacement || replacement;
        const glossWord = wordData.gloss || wordData.replacement || replacement;
        initWordSpan(span, origWord, repWord, glossWord, vocalizedWord);
        renderWordSpan(span, wordStyle, showChanges);
        range.insertNode(span);
        const parentBlock = span.parentElement?.closest?.("[data-hebsimp-simplified]");
        if (parentBlock) {
          harvestNestedWords(parentBlock);
        }
        sel.removeAllRanges();
        if (wordStyle === "popup") {
          showWordPopup(span);
        } else {
          flashChanged(span);
        }
      } else {
        const origSource = prevSpan?.dataset?.hebsimpSource || raw;
        renderElementContent(span, origSource, replacement, showChanges);
        range.insertNode(span);
        flashChanged(span);

        const newRange = document.createRange();
        newRange.selectNodeContents(span);
        sel.removeAllRanges();
        sel.addRange(newRange);
      }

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
    const texts = activeBlocks.map((el) => {
      const current = (el.dataset.hebsimpSimplified || el.innerText || "").trim();
      if (!el.dataset.hebsimpSource) {
        el.dataset.hebsimpSource = current;
      }
      return current;
    });
    showProgress(`Simplifying 0/${activeBlocks.length} blocks (pass ${pass})...`, 2);
    return { ok: true, texts, level, pass };
  }

  api.runtime.onMessage.addListener((msg, _sender, sendResponse) => {
    if (!msg || typeof msg !== "object") return false;

    if (msg.type === "SET_SHOW_CHANGES") {
      refreshAllSimplifiedElements(Boolean(msg.showChanges));
      sendResponse({ ok: true });
      return false;
    }

    if (msg.type === "SET_WORD_STYLE") {
      const nextStyle = msg.wordStyle || "popup";
      getSettings().then(({ showChanges }) => {
        refreshAllWordItems(nextStyle, showChanges);
      });
      sendResponse({ ok: true });
      return false;
    }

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
      if (el) {
        el.dataset.hebsimpPass = String(msg.pass || 1);
      }
      if (el && typeof msg.text === "string" && msg.text.trim()) {
        if (msg.changed) {
          getSettings().then(({ showChanges }) => {
            renderElementContent(
              el,
              el.dataset.hebsimpSource || "",
              msg.text,
              showChanges
            );
            flashChanged(el);
          });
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
