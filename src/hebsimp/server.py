"""HTTP server, caching, SSE streaming, two-model circumlocution, and web demo."""

from __future__ import annotations

import hmac
import json
import sqlite3
import threading
from collections.abc import Callable
from dataclasses import dataclass, field
from functools import partial
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

from hebsimp.circumlocution import (
    CircumlocutionModel,
    RemoteCircumlocutionModel,
)
from hebsimp.config import (
    A1_C1_RUNG_NAMES,
    CIRCUMLOCUTION_GGUF_DEFAULT_PATH,
    NEWS_GGUF_DEFAULT_PATH,
    SERVE_CACHE_PATH,
)
from hebsimp.device import detect_device
from hebsimp.hebrew_text import count_words, normalize_for_dedup, split_sentences
from hebsimp.local_llm_generator import (
    RemoteLLMGenerator,
    gpu_offload_supported,
    read_supported_levels,
)
from hebsimp.news_pipeline import starts_with_pronoun
from hebsimp.records import AnalyzedSentence, ValidationResult
from hebsimp.simplifier import (
    GENERATOR_NAMES,
    Generator,
    LadderTools,
    SimplifyPath,
    SimplifyResult,
    build_generator,
    real_ladder_tools,
    simplify_many,
)
from hebsimp.substitutor import SubstitutionResult
from hebsimp.validator import (
    ValidationProfile,
    check_pair,
    circumlocution_profile,
    contains_unknown_verb,
    offlist_lemmas,
    profiles_for_level,
)

DEFAULT_SERVER_HOST = "127.0.0.1"
DEFAULT_SERVER_PORT = 8000

DEMO_HTML = """<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="UTF-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1.0" />
  <title>Hebrew Simplifier</title>
  <link rel="preconnect" href="https://fonts.googleapis.com" />
  <link rel="preconnect" href="https://fonts.gstatic.com" crossorigin />
  <link
    href="https://fonts.googleapis.com/css2?family=Frank+Ruhl+Libre:wght@400;500;700&family=Newsreader:opsz,wght@6..72,400;6..72,500;6..72,600&display=swap"
    rel="stylesheet"
  />
  <style>
    :root {
      --bg: #ffffff;
      --surface: #ffffff;
      --surface-border: #e5e7eb;
      --surface-focus: #9ca3af;
      --bar-bg: #f3f4f6;
      --track-bg: #e5e7eb;
      --pill-active: #111827;
      --pill-active-fg: #ffffff;
      --ink: #111827;
      --ink-muted: #6b7280;
      --del-bg: #fee2e2;
      --del-fg: #991b1b;
      --add-bg: #dcfce7;
      --add-fg: #14532d;
      --font-serif:
        "Newsreader", "Frank Ruhl Libre", "David Libre", "Noto Serif Hebrew",
        Georgia, serif;
    }

    * { box-sizing: border-box; }
    body {
      margin: 0;
      padding: 52px 20px 64px;
      background: var(--bg);
      color: var(--ink);
      font-family: var(--font-serif);
      direction: ltr;
    }

    main {
      width: 100%;
      max-width: 760px;
      margin: 0 auto;
    }

    /* --- Compact Top Bar --- */
    .top-nav {
      display: flex;
      flex-wrap: wrap;
      align-items: center;
      justify-content: space-between;
      gap: 12px;
      margin-bottom: 14px;
    }
    .brand {
      font-size: 21px;
      font-weight: 600;
      letter-spacing: -0.015em;
      color: var(--ink);
      user-select: none;
    }

    .config-bar {
      display: inline-flex;
      flex-wrap: wrap;
      align-items: center;
      background: var(--bar-bg);
      padding: 4px 6px;
      border-radius: 11px;
      border: 1px solid var(--surface-border);
      gap: 8px;
    }
    .config-group {
      display: inline-flex;
      align-items: center;
      gap: 5px;
    }
    .config-label {
      font-size: 12px;
      color: var(--ink-muted);
      padding-left: 4px;
      user-select: none;
    }
    .slider-track {
      display: inline-flex;
      align-items: center;
      background: var(--track-bg);
      padding: 2px;
      border-radius: 8px;
      gap: 2px;
    }
    .divider {
      width: 1px;
      height: 16px;
      background: #d1d5db;
    }

    .slider-pill {
      appearance: none;
      border: none;
      background: transparent;
      color: var(--ink-muted);
      font-family: var(--font-serif);
      font-size: 13px;
      font-weight: 500;
      padding: 4px 10px;
      border-radius: 6px;
      cursor: pointer;
      transition: background 0.14s ease, color 0.14s ease, box-shadow 0.14s ease;
    }
    .slider-pill:hover {
      color: var(--ink);
    }
    .slider-pill.active {
      background: var(--pill-active);
      color: var(--pill-active-fg);
      box-shadow: 0 1px 2px rgba(0, 0, 0, 0.12);
    }

    /* Hidden native inputs kept in sync for keyboard/test compatibility */
    .sr-only-control {
      position: absolute;
      width: 1px;
      height: 1px;
      opacity: 0;
      pointer-events: none;
    }

    /* --- Seamless Auto-Resizing Single Text Box --- */
    .stage {
      position: relative;
      background: var(--surface);
      border: 1px solid var(--surface-border);
      border-radius: 12px;
      transition: border-color 0.15s ease;
    }
    .stage:focus-within {
      border-color: var(--surface-focus);
    }

    textarea, .output-box {
      display: block;
      width: 100%;
      min-height: 150px;
      padding: 18px 22px;
      border: none;
      border-radius: 12px;
      background: transparent;
      color: var(--ink);
      font-family: var(--font-serif);
      font-size: 22px;
      line-height: 1.75;
      direction: rtl;
      text-align: right;
      resize: none;
      overflow: hidden;
      outline: none;
    }

    .output-box {
      display: none;
      white-space: pre-wrap;
      cursor: text;
    }
    body[data-view="output"] textarea {
      display: none;
    }
    body[data-view="output"] .output-box {
      display: block;
    }

    /* Inline Diff & Word-by-Word Animation Styling */
    .diff-del {
      background: var(--del-bg);
      color: var(--del-fg);
      text-decoration: line-through;
      padding: 1px 6px;
      border-radius: 5px;
      font-size: 0.92em;
      transition: background 0.22s ease, color 0.22s ease, opacity 0.22s ease;
    }
    .diff-add {
      background: var(--add-bg);
      color: var(--add-fg);
      text-decoration: none;
      border-bottom: 1.5px solid var(--add-fg);
      padding: 1px 6px;
      border-radius: 5px;
      display: inline-block;
      animation: wordIn 0.24s cubic-bezier(0.2, 0.8, 0.2, 1) both;
    }
    .word-clean-add {
      display: inline-block;
      animation: wordIn 0.24s cubic-bezier(0.2, 0.8, 0.2, 1) both;
    }
    .word-pending {
      color: var(--ink-muted);
      animation: pulseInk 1.2s ease-in-out infinite;
      transition: color 0.2s ease, opacity 0.2s ease;
    }
    .word-settled {
      color: var(--ink);
      transition: color 0.2s ease;
    }
    @keyframes pulseInk {
      0%, 100% { opacity: 0.72; }
      50% { opacity: 0.42; }
    }
    @keyframes wordIn {
      from {
        opacity: 0;
        transform: translateY(4px) scale(0.96);
      }
      to {
        opacity: 1;
        transform: translateY(0) scale(1);
      }
    }

    /* --- Tight Bottom Action & Status Row --- */
    .bottom-bar {
      display: flex;
      flex-wrap: wrap;
      align-items: center;
      justify-content: space-between;
      gap: 12px;
      margin-top: 12px;
    }
    .actions {
      display: flex;
      flex-wrap: wrap;
      align-items: center;
      gap: 8px;
    }
    button.action-btn {
      appearance: none;
      border: 1px solid transparent;
      background: var(--pill-active);
      color: var(--pill-active-fg);
      font-family: var(--font-serif);
      font-size: 14px;
      font-weight: 500;
      padding: 7px 16px;
      border-radius: 9px;
      cursor: pointer;
      transition: opacity 0.15s ease, transform 0.08s ease, background 0.15s ease;
    }
    button.action-btn:active:not(:disabled) {
      transform: translateY(1px);
    }
    button.action-btn.ghost {
      background: var(--bar-bg);
      color: var(--ink);
      border-color: var(--surface-border);
    }
    button.action-btn.ghost:hover:not(:disabled) {
      background: var(--track-bg);
    }
    button.action-btn:disabled {
      opacity: 0.38;
      cursor: not-allowed;
    }
    #editBtn, #copyBtn {
      display: none;
    }
    body[data-has-result="true"] #editBtn,
    body[data-view="output"] #copyBtn {
      display: inline-block;
    }

    .meta-row {
      display: flex;
      flex-wrap: wrap;
      align-items: center;
      gap: 12px;
      font-size: 13px;
      color: var(--ink-muted);
    }
    .legend {
      display: none;
      gap: 8px;
      align-items: center;
      font-size: 12.5px;
    }
  </style>
</head>
<body data-view="input">
  <main>
    <nav class="top-nav" aria-label="Simplifier settings">
      <div class="brand">hebrew simplifier</div>

      <div class="config-bar">
        <div class="config-group" role="radiogroup" aria-label="Level">
          <span class="config-label">level</span>
          <div class="slider-track">
            <button type="button" class="slider-pill" data-level="a1">A1</button>
            <button type="button" class="slider-pill" data-level="a2">A2</button>
            <button type="button" class="slider-pill active" data-level="b1">B1</button>
            <button type="button" class="slider-pill" data-level="b2">B2</button>
            <button type="button" class="slider-pill" data-level="c1">C1</button>
          </div>
        </div>

        <div class="divider"></div>

        <div class="config-group" role="radiogroup" aria-label="1-word mode">
          <span class="config-label">1-word</span>
          <div class="slider-track">
            <button type="button" class="slider-pill active" data-style="inline">
              inline
            </button>
            <button type="button" class="slider-pill" data-style="parenthesis">
              parentheses
            </button>
          </div>
        </div>

        <div class="divider"></div>

        <div class="config-group">
          <button
            type="button"
            id="diffPill"
            class="slider-pill active"
            aria-pressed="true"
          >
            show changes
          </button>
        </div>
      </div>

      <!-- Synced native controls for accessibility & tests -->
      <select id="levelSelect" class="sr-only-control" aria-label="Starting level">
        <option value="c1">C1 (Near-native)</option>
        <option value="b2">B2 (Light)</option>
        <option value="b1" selected>B1 (Intermediate)</option>
        <option value="a2">A2 (1-yr Uni / Politics)</option>
        <option value="a1">A1 (Beginner)</option>
      </select>
      <select id="styleSelect" class="sr-only-control" aria-label="Single word mode">
        <option value="inline" selected>Inline</option>
        <option value="parenthesis">Parentheses</option>
      </select>
      <input id="diffToggle" class="sr-only-control" type="checkbox" checked />
    </nav>

    <section class="stage">
      <textarea id="inputText" dir="rtl" rows="3" autofocus></textarea>
      <div
        id="outputBox"
        class="output-box"
        dir="rtl"
        title="Click Edit source to modify text"
      ></div>
    </section>

    <footer class="bottom-bar">
      <div class="actions">
        <button id="simplifyBtn" class="action-btn" type="button">
          Simplify
        </button>
        <button id="againBtn" class="action-btn ghost" type="button" disabled>
          Simplify again
        </button>
        <button id="editBtn" class="action-btn ghost" type="button">
          Edit source
        </button>
        <button id="copyBtn" class="action-btn ghost" type="button">
          Copy
        </button>
        <button id="clearBtn" class="action-btn ghost" type="button">
          Clear
        </button>
      </div>

      <div class="meta-row">
        <div id="diffLegend" class="legend">
          <span><del class="diff-del">removed</del></span>
          <span><ins class="diff-add">added</ins></span>
        </div>
        <span id="meta"></span>
        <span id="status">Ready</span>
      </div>
    </footer>
  </main>

  <script>
    const inputEl = document.getElementById("inputText");
    const outputEl = document.getElementById("outputBox");
    const diffLegendEl = document.getElementById("diffLegend");
    const metaEl = document.getElementById("meta");
    const statusEl = document.getElementById("status");
    const levelEl = document.getElementById("levelSelect");
    const styleEl = document.getElementById("styleSelect");
    const diffToggleEl = document.getElementById("diffToggle");
    const diffPillEl = document.getElementById("diffPill");
    const simplifyBtn = document.getElementById("simplifyBtn");
    const againBtn = document.getElementById("againBtn");
    const editBtn = document.getElementById("editBtn");
    const copyBtn = document.getElementById("copyBtn");
    const clearBtn = document.getElementById("clearBtn");

    let passCount = 0;
    let lastSourceText = "";
    let lastOutputText = "";
    let activeTimers = [];

    function clearAnimTimers() {
      while (activeTimers.length) {
        clearTimeout(activeTimers.pop());
      }
    }

    function wordCount(str) {
      const trimmed = str.trim();
      return trimmed ? trimmed.split(/\\s+/).length : 0;
    }

    function autoResize() {
      inputEl.style.height = "0px";
      inputEl.style.height = Math.max(150, inputEl.scrollHeight) + "px";
    }
    inputEl.addEventListener("input", autoResize);
    window.addEventListener("resize", () => {
      if (document.body.getAttribute("data-view") === "input") autoResize();
    });

    function setView(view) {
      document.body.setAttribute("data-view", view);
      const hasResult = Boolean(lastOutputText.trim());
      document.body.setAttribute("data-has-result", String(hasResult));
      editBtn.textContent = view === "output" ? "Edit source" : "View simplified";
      if (view === "input") {
        diffLegendEl.style.display = "none";
        autoResize();
        requestAnimationFrame(autoResize);
        inputEl.focus();
      } else {
        renderOutput();
      }
    }

    /* --- Top Segmented Slider Controls --- */
    function syncLevel(level) {
      levelEl.value = level;
      document.querySelectorAll("[data-level]").forEach((btn) => {
        btn.classList.toggle("active", btn.getAttribute("data-level") === level);
      });
    }
    document.querySelectorAll("[data-level]").forEach((btn) => {
      btn.addEventListener("click", () => {
        syncLevel(btn.getAttribute("data-level"));
      });
    });
    levelEl.addEventListener("change", () => syncLevel(levelEl.value));

    function syncStyle(style) {
      styleEl.value = style;
      document.querySelectorAll("[data-style]").forEach((btn) => {
        btn.classList.toggle("active", btn.getAttribute("data-style") === style);
      });
    }
    document.querySelectorAll("[data-style]").forEach((btn) => {
      btn.addEventListener("click", () => {
        syncStyle(btn.getAttribute("data-style"));
      });
    });
    styleEl.addEventListener("change", () => syncStyle(styleEl.value));

    function syncDiff(checked) {
      diffToggleEl.checked = checked;
      diffPillEl.classList.toggle("active", checked);
      diffPillEl.setAttribute("aria-pressed", String(checked));
      renderOutput();
    }
    diffPillEl.addEventListener("click", () => {
      syncDiff(!diffToggleEl.checked);
    });
    diffToggleEl.addEventListener("change", () => {
      syncDiff(diffToggleEl.checked);
    });

    editBtn.addEventListener("click", () => {
      const currentView = document.body.getAttribute("data-view");
      setView(currentView === "output" ? "input" : "output");
    });

    copyBtn.addEventListener("click", async () => {
      if (!lastOutputText.trim()) return;
      try {
        await navigator.clipboard.writeText(lastOutputText);
        copyBtn.textContent = "Copied";
        setTimeout(() => { copyBtn.textContent = "Copy"; }, 1200);
      } catch (_) {}
    });

    function computeWordTokens(src, out) {
      const a = src.trim() ? src.trim().split(/\\s+/) : [];
      const b = out.trim() ? out.trim().split(/\\s+/) : [];
      const n = a.length;
      const m = b.length;
      if (n * m > 250000) {
        return b.map((w) => ({ type: "eq", text: w }));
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
      return ops;
    }

    function computeWordDiff(src, out) {
      const ops = computeWordTokens(src, out);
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

    function renderPendingLines(lines) {
      clearAnimTimers();
      const frag = document.createDocumentFragment();
      lines.forEach((line, idx) => {
        if (idx > 0) frag.appendChild(document.createTextNode("\\n"));
        const container = document.createElement("span");
        container.setAttribute("data-line-idx", String(idx));
        const words = line.trim().split(/\\s+/).filter(Boolean);
        words.forEach((w, wIdx) => {
          if (wIdx > 0) container.appendChild(document.createTextNode(" "));
          const span = document.createElement("span");
          span.className = "word-pending";
          span.textContent = w;
          container.appendChild(span);
        });
        frag.appendChild(container);
      });
      outputEl.replaceChildren(frag);
    }

    function animateLineWordByWord(lineIdx, srcLine, outLine) {
      let container = outputEl.querySelector(`[data-line-idx="${lineIdx}"]`);
      if (!container) {
        renderOutput();
        return;
      }
      const tokens = computeWordTokens(srcLine, outLine);
      const showDiff = diffToggleEl.checked;
      if (showDiff) {
        diffLegendEl.style.display = "flex";
      }

      /* Start the line with source words visible; new words wait for the wave */
      container.replaceChildren();
      const nodes = tokens.map((tok) => {
        const el = document.createElement(
          tok.type === "del" ? "del" : (tok.type === "add" ? "ins" : "span")
        );
        el.textContent = tok.text;
        if (tok.type === "add") {
          el.style.display = "none";
        } else {
          el.className = "word-pending";
        }
        return { tok, el };
      });

      nodes.forEach((item, idx) => {
        if (idx > 0) {
          item.spaceNode = document.createTextNode(
            item.tok.type === "add" ? "" : " "
          );
          container.appendChild(item.spaceNode);
        }
        container.appendChild(item.el);
      });

      const rawStep = Math.floor(650 / Math.max(1, nodes.length));
      const stepMs = Math.max(24, Math.min(52, rawStep));
      nodes.forEach((item, idx) => {
        const tid = setTimeout(() => {
          if (item.tok.type === "eq") {
            item.el.className = "word-settled";
          } else if (item.tok.type === "del") {
            if (diffToggleEl.checked) {
              item.el.className = "diff-del";
            } else {
              item.el.style.display = "none";
              if (item.spaceNode) item.spaceNode.textContent = "";
            }
          } else if (item.tok.type === "add") {
            if (item.spaceNode) item.spaceNode.textContent = " ";
            item.el.style.display = "inline-block";
            item.el.className = diffToggleEl.checked ? "diff-add" : "word-clean-add";
          }
        }, idx * stepMs);
        activeTimers.push(tid);
      });
    }

    function renderOutput() {
      clearAnimTimers();
      const hasResult = Boolean(lastOutputText.trim());
      if (!hasResult) {
        if (lastSourceText.trim() && simplifyBtn.disabled) {
          const pending = lastSourceText
            .split(/\\n+/)
            .map((s) => s.trim())
            .filter(Boolean);
          renderPendingLines(pending);
        } else {
          outputEl.textContent = "";
        }
        diffLegendEl.style.display = "none";
        return;
      }
      if (!diffToggleEl.checked) {
        outputEl.textContent = lastOutputText;
        diffLegendEl.style.display = "none";
        return;
      }
      const srcLines = lastSourceText
        .split(/\\n+/)
        .map((s) => s.trim())
        .filter(Boolean);
      const outLines = lastOutputText
        .split(/\\n+/)
        .map((s) => s.trim())
        .filter(Boolean);
      const frag = document.createDocumentFragment();
      const total = Math.max(srcLines.length, outLines.length);
      for (let lineIdx = 0; lineIdx < total; lineIdx++) {
        if (lineIdx > 0) frag.appendChild(document.createTextNode("\\n"));
        const lineContainer = document.createElement("span");
        lineContainer.setAttribute("data-line-idx", String(lineIdx));
        const sLine = srcLines[lineIdx] || "";
        const oLine = outLines[lineIdx] || "";
        const ops = (srcLines.length === outLines.length)
          ? computeWordDiff(sLine, oLine)
          : (lineIdx === 0 ? computeWordDiff(lastSourceText, lastOutputText) : []);
        ops.forEach((op, idx) => {
          if (idx > 0) lineContainer.appendChild(document.createTextNode(" "));
          if (op.type === "del") {
            const el = document.createElement("del");
            el.className = "diff-del";
            el.textContent = op.text;
            lineContainer.appendChild(el);
          } else if (op.type === "add") {
            const el = document.createElement("ins");
            el.className = "diff-add";
            el.textContent = op.text;
            lineContainer.appendChild(el);
          } else {
            lineContainer.appendChild(document.createTextNode(op.text));
          }
        });
        frag.appendChild(lineContainer);
        if (srcLines.length !== outLines.length) break;
      }
      outputEl.replaceChildren(frag);
      diffLegendEl.style.display = "flex";
    }

    async function runStream(text, level, passNum) {
      const lines = text.split(/\\n+/).map((s) => s.trim()).filter(Boolean);
      renderPendingLines(lines);
      const res = await fetch("/simplify/stream", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ texts: lines, level, pass: passNum }),
      });
      if (!res.ok) {
        const err = await res.json().catch(() => ({}));
        throw new Error(err.error || "Request failed");
      }
      const reader = res.body.getReader();
      const decoder = new TextDecoder();
      const results = lines.slice();
      let buf = "";
      while (true) {
        const { done, value } = await reader.read();
        if (done) break;
        buf += decoder.decode(value, { stream: true });
        const events = buf.split("\\n\\n");
        buf = events.pop() || "";
        for (const ev of events) {
          const line = ev.split("\\n").find((l) => l.startsWith("data: "));
          if (!line) continue;
          const payload = JSON.parse(line.slice(6));
          if (typeof payload.index === "number" && payload.result) {
            const outLine = payload.result.text || lines[payload.index];
            results[payload.index] = outLine;
            lastOutputText = results.join("\\n");
            animateLineWordByWord(payload.index, lines[payload.index], outLine);
          }
        }
      }
      return results.join("\\n");
    }

    async function runWord(word, level, style) {
      renderPendingLines([word]);
      const res = await fetch("/simplify", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ mode: "word", word, level, style }),
      });
      const data = await res.json();
      if (!res.ok) throw new Error(data.error || "Request failed");
      lastOutputText = data.text || word;
      animateLineWordByWord(0, word, lastOutputText);
      return lastOutputText;
    }

    async function handleRun(sourceText, passNum) {
      const text = sourceText.trim();
      if (!text) return;
      lastSourceText = text;
      lastOutputText = "";
      const level = levelEl.value;
      const style = styleEl.value;
      simplifyBtn.disabled = true;
      againBtn.disabled = true;
      statusEl.textContent = `Simplifying (pass ${passNum})...`;
      setView("output");
      try {
        let out = "";
        if (wordCount(text) === 1) {
          out = await runWord(text, level, style);
        } else {
          out = await runStream(text, level, passNum);
        }
        lastOutputText = out;
        document.body.setAttribute(
          "data-has-result",
          String(Boolean(out && out.trim()))
        );
        passCount = passNum;
        const srcWords = wordCount(text);
        const outWords = wordCount(out);
        const lv = level.toUpperCase();
        metaEl.textContent =
          `Pass ${passCount} (${lv}) · ${srcWords} -> ${outWords} words`;
        statusEl.textContent = "Done";
        againBtn.disabled = !(out && out.trim());
      } catch (err) {
        statusEl.textContent = err.message || "Error";
        setView("input");
      } finally {
        simplifyBtn.disabled = false;
      }
    }

    simplifyBtn.addEventListener("click", () => {
      if (!inputEl.value.trim()) return;
      passCount = 0;
      handleRun(inputEl.value, 1);
    });

    againBtn.addEventListener("click", () => {
      const current = lastOutputText.trim();
      if (!current) return;
      inputEl.value = current;
      handleRun(current, passCount + 1);
    });

    clearBtn.addEventListener("click", () => {
      inputEl.value = "";
      lastSourceText = "";
      lastOutputText = "";
      renderOutput();
      metaEl.textContent = "";
      statusEl.textContent = "Ready";
      passCount = 0;
      againBtn.disabled = true;
      setView("input");
    });
    autoResize();
  </script>
</body>
</html>
"""


class SentenceCache:
    """Thread-safe in-memory + optional SQLite cache for simplified outputs."""

    def __init__(self, db_path: Path | None = None) -> None:
        self._memory: dict[str, dict[str, Any]] = {}
        self._lock = threading.Lock()
        self._conn: sqlite3.Connection | None = None
        if db_path is not None:
            db_path.parent.mkdir(parents=True, exist_ok=True)
            self._conn = sqlite3.connect(str(db_path), check_same_thread=False)
            self._conn.execute(
                "CREATE TABLE IF NOT EXISTS cache "
                "(cache_key TEXT PRIMARY KEY, value_json TEXT NOT NULL)"
            )
            self._conn.commit()

    def get(self, key: str) -> dict[str, Any] | None:
        with self._lock:
            if key in self._memory:
                return self._memory[key]
            if self._conn is not None:
                row = self._conn.execute(
                    "SELECT value_json FROM cache WHERE cache_key = ?", (key,)
                ).fetchone()
                if row is not None:
                    loaded = json.loads(row[0])
                    self._memory[key] = loaded
                    return loaded
        return None

    def put(self, key: str, value: dict[str, Any]) -> None:
        encoded = json.dumps(value, ensure_ascii=False)
        with self._lock:
            self._memory[key] = value
            if self._conn is not None:
                self._conn.execute(
                    "INSERT OR REPLACE INTO cache (cache_key, value_json) "
                    "VALUES (?, ?)",
                    (key, encoded),
                )
                self._conn.commit()


class _GreedyFirstWrapper:
    """Avoid sampling decode unless caller disables greedy-only pass."""

    def __init__(
        self, inner: Generator, allow_sampling: bool, level: str | None = None
    ) -> None:
        self._inner = inner
        self._allow_sampling = allow_sampling
        self._level = level
        self.name = inner.name

    def generate_candidates(self, sentence: str) -> list[str]:
        if hasattr(self._inner, "generate_candidates"):
            try:
                return self._inner.generate_candidates(
                    sentence, allow_sampling=self._allow_sampling, level=self._level
                )
            except TypeError:
                try:
                    return self._inner.generate_candidates(
                        sentence, allow_sampling=self._allow_sampling
                    )
                except TypeError:
                    return self._inner.generate_candidates(sentence)
        return []


def _split_paragraphs(texts: list[str]) -> tuple[list[str], list[int]]:
    """Split each input block into sentences while tracking sentence counts."""
    flat: list[str] = []
    counts: list[int] = []
    for block in texts:
        lines = [line.strip() for line in block.splitlines() if line.strip()]
        pieces: list[str] = []
        for line in lines:
            pieces.extend(split_sentences(line) or [line])
        if not pieces:
            pieces = [""]
        flat.extend(pieces)
        counts.append(len(pieces))
    return flat, counts


def _verb_lemmas(analyzed: AnalyzedSentence) -> set[str]:
    """Return finite/content verb lemmas in an analyzed sentence."""
    return {
        t.lemma
        for t in analyzed.tokens
        if t.pos in ("VERB", "AUX") and t.lemma is not None
    }


def _effective_level(level: str, pass_num: int) -> str:
    """Escalate one rung simpler per repeated pass (supports A1-C1 and legacy)."""
    key = level.strip().lower()
    if key == "n1":
        key = "c1"
    if key in A1_C1_RUNG_NAMES:
        idx = max(0, A1_C1_RUNG_NAMES.index(key) - max(0, pass_num - 1))
        return A1_C1_RUNG_NAMES[idx]
    ladder = ("light", "intermediate", "beginner")
    if key not in ladder:
        key = "intermediate"
    idx = min(len(ladder) - 1, ladder.index(key) + max(0, pass_num - 1))
    return ladder[idx]


@dataclass
class SimplifierService:
    """Thread-safe service coordinating 1.7B grammar, 7B circumlocution, and cache."""

    generator: Generator
    tools: LadderTools | None = None
    rungs: tuple[ValidationProfile, ...] | None = None
    circumlocution: Any | None = None
    circumlocution_loader: Callable[[], Any] | None = None
    cache_path: Path | None = None
    allow_partial: bool = False
    api_key: str = ""
    ready: bool = False
    _lock: threading.Lock = field(default_factory=threading.Lock, init=False)
    _cache: SentenceCache = field(init=False)

    def __post_init__(self) -> None:
        self._cache = SentenceCache(self.cache_path)

    @property
    def circumlocution_available(self) -> bool:
        return self.circumlocution is not None or self.circumlocution_loader is not None

    def warmup(self, load_circumlocution: bool = False) -> None:
        """Pre-load heavy PyTorch validators (and optional 7B) off the request path."""
        with self._lock:
            if self.tools is not None:
                self.tools.analyze_function(["שלום."])
                if self.tools.similarity_function is not None:
                    self.tools.similarity_function(["שלום."], ["שלום."])
                if self.tools.nli_function is not None:
                    self.tools.nli_function([("שלום.", "שלום.")])
            if load_circumlocution:
                self._get_circumlocution()
            self.ready = True

    def health_payload(self) -> dict[str, Any]:
        return {
            "status": "ok",
            "ready": self.ready,
            "generator": getattr(self.generator, "name", "unknown"),
            "device": detect_device(),
            "gpu_offload": gpu_offload_supported(),
            "circumlocution_available": self.circumlocution_available,
            "auth_required": bool(self.api_key),
        }

    def _get_circumlocution(self) -> CircumlocutionModel | None:
        if self.circumlocution is not None:
            return self.circumlocution
        if self.circumlocution_loader is not None:
            self.circumlocution = self.circumlocution_loader()
            return self.circumlocution
        return None

    def _reject_corrupted_verbs(
        self, originals: list[str], results: list[SimplifyResult]
    ) -> list[SimplifyResult]:
        if self.tools is None:
            return results
        changed_indices = [
            i
            for i, (orig, res) in enumerate(zip(originals, results, strict=True))
            if res.path == SimplifyPath.MODEL and res.text.strip() != orig.strip()
        ]
        if not changed_indices:
            return results
        src_texts = [originals[i] for i in changed_indices]
        out_texts = [results[i].text for i in changed_indices]
        analyzed = self.tools.analyze_function(src_texts + out_texts)
        half = len(changed_indices)
        filtered = list(results)
        for pos, idx in enumerate(changed_indices):
            if contains_unknown_verb(analyzed[pos], analyzed[half + pos]):
                filtered[idx] = SimplifyResult(
                    originals[idx], SimplifyPath.UNCHANGED, []
                )
        return filtered

    def _run_grammar_fast(
        self,
        sentences: list[str],
        rungs: tuple[ValidationProfile, ...],
        always_simplify: bool,
        target_level: str | None = None,
    ) -> list[SimplifyResult]:
        """Run greedy pass first; only retry sampling on unchanged/failed items."""
        greedy_gen: Generator = _GreedyFirstWrapper(
            self.generator, allow_sampling=False, level=target_level
        )
        results = self._reject_corrupted_verbs(
            sentences,
            simplify_many(
                sentences,
                greedy_gen,
                tools=self.tools,
                rungs=rungs,
                always_simplify=always_simplify,
                allow_partial=self.allow_partial,
            ),
        )
        retry_indices = [
            i for i, r in enumerate(results) if r.path == SimplifyPath.UNCHANGED
        ]
        if not retry_indices:
            return results
        sampled_gen: Generator = _GreedyFirstWrapper(
            self.generator, allow_sampling=True, level=target_level
        )
        retry_sources = [sentences[i] for i in retry_indices]
        retried = self._reject_corrupted_verbs(
            retry_sources,
            simplify_many(
                retry_sources,
                sampled_gen,
                tools=self.tools,
                rungs=rungs,
                always_simplify=always_simplify,
                allow_partial=self.allow_partial,
            ),
        )
        merged = list(results)
        for idx, res in zip(retry_indices, retried, strict=True):
            if res.path != SimplifyPath.UNCHANGED:
                merged[idx] = res
        return merged

    def _unpack_and_smooth(
        self,
        sentence: str,
        hard_words: list[str],
        target_level: str,
        rungs: tuple[ValidationProfile, ...],
        prev_context: str = "",
    ) -> SimplifyResult:
        """Stage 1 (7B circumlocution) -> Stage 2 (greedy 1.7B split/trim)."""
        circ = self._get_circumlocution()
        if circ is None or self.tools is None or self.tools.similarity_function is None:
            return self._run_grammar_fast(
                [sentence], rungs, always_simplify=True, target_level=target_level
            )[0]

        ctx = prev_context if starts_with_pronoun(sentence) else ""
        if ctx:
            try:
                unpacked = circ.circumlocute_sentence(
                    sentence,
                    hard_words=hard_words,
                    level=target_level,
                    prev_context=ctx,
                )
            except TypeError:
                unpacked = circ.circumlocute_sentence(
                    sentence, hard_words=hard_words, level=target_level
                )
        else:
            unpacked = circ.circumlocute_sentence(
                sentence, hard_words=hard_words, level=target_level
            )
        analyzed = self.tools.analyze_function([sentence, unpacked])
        src_a, unp_a = analyzed[0], analyzed[1]
        sim = self.tools.similarity_function([sentence], [unpacked])[0]
        stage1_verdict = check_pair(
            src_a,
            unp_a,
            sim,
            profile=circumlocution_profile(),
            nli_function=self.tools.nli_function,
            run_nli=self.tools.run_nli,
        )
        if not stage1_verdict.passed or unpacked.strip() == sentence.strip():
            return self._run_grammar_fast(
                [sentence], rungs, always_simplify=True, target_level=target_level
            )[0]

        # Stage 2 uses greedy (T=0.0) only, and only overrides Stage 1 when it
        # genuinely splits or shortens without corrupting Stage 1's verbs.
        greedy_gen = _GreedyFirstWrapper(
            self.generator, allow_sampling=False, level=target_level
        )
        smoothed_cands = greedy_gen.generate_candidates(unpacked)
        if smoothed_cands:
            cand_analyzed = self.tools.analyze_function(smoothed_cands)
            cand_sims = self.tools.similarity_function(
                [sentence] * len(smoothed_cands), smoothed_cands
            )
            best = _pick_passing_against_original(
                src_a,
                smoothed_cands,
                cand_analyzed,
                cand_sims,
                rungs,
                unp_a,
                nli_function=self.tools.nli_function,
                run_nli=self.tools.run_nli,
            )
            if best is not None:
                return SimplifyResult(best, SimplifyPath.MODEL, [], rung=target_level)
        return SimplifyResult(unpacked, SimplifyPath.MODEL, [], rung="circumlocution")

    def simplify_word(
        self,
        word: str,
        context: str = "",
        level: str = "intermediate",
        style: str = "inline",
    ) -> dict[str, Any]:
        """Explain or replace one selected word/short phrase in context."""
        clean_word = word.strip()
        clean_style = "parenthesis" if style == "parenthesis" else "inline"
        cache_key = json.dumps(
            ["word", clean_word, normalize_for_dedup(context), level, clean_style],
            ensure_ascii=False,
        )
        cached = self._cache.get(cache_key)
        if cached is not None:
            return cached

        with self._lock:
            circ = self._get_circumlocution()
            if circ is not None:
                res = circ.circumlocute_word(
                    clean_word, context=context, style=clean_style
                )
                payload = {
                    "mode": "word",
                    "word": res.word,
                    "replacement": res.replacement,
                    "gloss": res.gloss,
                    "text": res.rendered,
                    "style": res.style,
                    "changed": res.rendered.strip() != clean_word,
                }
            else:
                # Graceful fallback if 7B circumlocution GGUF is not installed.
                cands = self.generator.generate_candidates(clean_word)
                rep = cands[0] if cands else clean_word
                rendered = (
                    f"{clean_word} ({rep})" if clean_style == "parenthesis" else rep
                )
                payload = {
                    "mode": "word",
                    "word": clean_word,
                    "replacement": rep,
                    "gloss": rep,
                    "text": rendered,
                    "style": clean_style,
                    "changed": rendered.strip() != clean_word,
                }
        self._cache.put(cache_key, payload)
        return payload

    def simplify_texts(
        self,
        texts: list[str],
        level: str = "intermediate",
        pass_num: int = 1,
        always_simplify: bool | None = None,
        on_chunk: Callable[[int, dict[str, Any]], None] | None = None,
        should_stop: Callable[[], bool] | None = None,
    ) -> list[dict[str, Any]]:
        """Simplify paragraph strings with caching, escalation, and optional SSE."""
        if not texts:
            return []

        eff_level = _effective_level(level, pass_num)
        force_rewrite = (
            (pass_num >= 2) if always_simplify is None else bool(always_simplify)
        )
        student_levels = getattr(self.generator, "supported_levels", ())
        student_handles_level = eff_level in student_levels
        wants_circumlocution = eff_level in ("beginner", "a1", "a2") or pass_num >= 2
        use_circumlocution = (
            wants_circumlocution
            and self.circumlocution_available
            and not (pass_num == 1 and student_handles_level)
        )
        active_rungs = self.rungs or profiles_for_level(eff_level)
        if self.rungs is None and student_handles_level and eff_level in ("a1", "a2"):
            circ_p = circumlocution_profile()
            distilled_relax = ValidationProfile(
                name=eff_level,
                whitelist=circ_p.whitelist,
                max_words=28,
                max_sentences=5,
                min_length_ratio=0.70,
                max_length_ratio=2.20,
                min_similarity=0.77,
                allow_kept_source_lemmas=True,
                check_offlist=False,
                require_simplification_progress=False,
                forbid_new_pronouns=True,
                min_noun_retention=0.0,
                forbid_tense_shift=True,
            )
            active_rungs = active_rungs + (distilled_relax,)

        results_by_idx: dict[int, dict[str, Any]] = {}
        pending_indices: list[int] = []
        cache_keys: dict[int, str] = {}

        for idx, raw_text in enumerate(texts):
            if not raw_text.strip():
                item = {
                    "input": raw_text,
                    "text": raw_text,
                    "changed": False,
                    "sentences": [],
                }
                results_by_idx[idx] = item
                if on_chunk is not None:
                    on_chunk(idx, item)
                continue
            key = json.dumps(
                [
                    "block",
                    normalize_for_dedup(raw_text),
                    eff_level,
                    int(force_rewrite),
                    int(use_circumlocution),
                ],
                ensure_ascii=False,
            )
            cache_keys[idx] = key
            cached = self._cache.get(key)
            if cached is not None:
                results_by_idx[idx] = cached
                if on_chunk is not None:
                    on_chunk(idx, cached)
            else:
                pending_indices.append(idx)

        last_context = ""
        for idx in pending_indices:
            if should_stop is not None and should_stop():
                break
            orig = texts[idx]
            flat_sentences, _counts = _split_paragraphs([orig])
            with self._lock:
                if use_circumlocution and self.tools is not None:
                    analyzed_src = self.tools.analyze_function(flat_sentences)
                    whitelist = active_rungs[-1].whitelist
                    chunk = []
                    for sent_i, (sent, src_a) in enumerate(
                        zip(flat_sentences, analyzed_src, strict=True)
                    ):
                        prev = (
                            flat_sentences[sent_i - 1] if sent_i > 0 else last_context
                        )
                        chunk.append(
                            self._unpack_and_smooth(
                                sent,
                                offlist_lemmas(src_a, whitelist),
                                eff_level,
                                active_rungs,
                                prev_context=prev,
                            )
                        )
                else:
                    chunk = self._run_grammar_fast(
                        flat_sentences,
                        active_rungs,
                        always_simplify=force_rewrite,
                        target_level=eff_level,
                    )
            if flat_sentences:
                last_context = flat_sentences[-1]
            joined = " ".join(r.text for r in chunk)
            item = {
                "input": orig,
                "text": joined,
                "changed": joined.strip() != orig.strip(),
                "level": eff_level,
                "pass": pass_num,
                "sentences": [
                    {"input": s, "text": r.text, "path": r.path.value, "rung": r.rung}
                    for s, r in zip(flat_sentences, chunk, strict=True)
                ],
            }
            self._cache.put(cache_keys[idx], item)
            results_by_idx[idx] = item
            if on_chunk is not None:
                on_chunk(idx, item)

        return [
            results_by_idx.get(
                i,
                {
                    "input": texts[i],
                    "text": texts[i],
                    "changed": False,
                    "sentences": [],
                },
            )
            for i in range(len(texts))
        ]


def _pick_passing_against_original(
    orig_analyzed: AnalyzedSentence,
    cand_texts: list[str],
    cand_analyzed: list[AnalyzedSentence],
    cand_sims: list[float],
    rungs: tuple[ValidationProfile, ...],
    stage1_analyzed: AnalyzedSentence | None = None,
    nli_function: Any | None = None,
    run_nli: str = "always",
) -> str | None:
    """Return the first candidate passing a relaxed-length target profile."""
    for profile in rungs:
        circ_prof = ValidationProfile(
            name=profile.name,
            whitelist=circumlocution_profile().whitelist,
            max_words=max(profile.max_words, 30),
            max_sentences=5,
            min_length_ratio=0.70,
            max_length_ratio=2.20,
            min_similarity=min(profile.min_similarity, 0.72),
            allow_kept_source_lemmas=True,
            check_offlist=False,
            require_simplification_progress=False,
            forbid_new_pronouns=False,
            min_noun_retention=0.0,
            forbid_tense_shift=True,
        )
        for text, cand_a, sim in zip(cand_texts, cand_analyzed, cand_sims, strict=True):
            if stage1_analyzed is not None:
                s1_text = stage1_analyzed.text
                split_or_trimmed = (
                    len(split_sentences(text)) > len(split_sentences(s1_text))
                    or count_words(text) <= count_words(s1_text) - 2
                )
                if not split_or_trimmed:
                    continue
                if contains_unknown_verb(stage1_analyzed, cand_a):
                    continue
                if not _verb_lemmas(stage1_analyzed).issubset(_verb_lemmas(cand_a)):
                    continue
            verdict: ValidationResult = check_pair(
                orig_analyzed,
                cand_a,
                sim,
                profile=circ_prof,
                nli_function=nli_function,
                run_nli=run_nli,
            )
            if verdict.passed:
                return text
    return None


def load_default_service(
    gguf_path: Path | None = None,
    circumlocution_gguf_path: Path | None = None,
    generator_name: str = "gguf",
    disable_fallback: bool = True,
    cache_path: Path | None = SERVE_CACHE_PATH,
    n_gpu_layers: int | None = None,
    n_ctx: int = 1024,
    llm_url: str = "",
    llm_model: str = "hebsimp-student",
    llm_api_key: str = "",
    llm_levels: tuple[str, ...] | None = None,
    circ_url: str = "",
    circ_model: str = "dictalm2.0-instruct",
    api_key: str = "",
) -> SimplifierService:
    """Load 1.7B grammar + validators once; wire lazy or remote circumlocution."""
    default_rungs = profiles_for_level("light")
    tools = real_ladder_tools(whitelist=default_rungs[-1].whitelist)

    # Share one batched DictaBERT cache so generator hints avoid duplicate inference.
    lemma_cache: dict[str, list[str]] = {}
    base_analyze = tools.analyze_function

    def cached_analyze(texts: list[str]) -> list[AnalyzedSentence]:
        analyzed = base_analyze(texts)
        for item in analyzed:
            lemma_cache[item.text] = offlist_lemmas(item, tools.whitelist)
        return analyzed

    fallback_fn = (
        (lambda sentence: SubstitutionResult(sentence.text, [], []))
        if disable_fallback
        else tools.fallback_function
    )
    wrapped_tools = LadderTools(
        analyze_function=cached_analyze,
        validate_function=tools.validate_function,
        fallback_function=fallback_fn,
        whitelist=tools.whitelist,
        similarity_function=tools.similarity_function,
        lemma_ranks=tools.lemma_ranks,
        nli_function=tools.nli_function,
        run_nli=tools.run_nli,
    )

    def fast_hard_words(sentence: str) -> list[str]:
        if sentence in lemma_cache:
            return lemma_cache[sentence]
        analyzed = cached_analyze([sentence])[0]
        return offlist_lemmas(analyzed, tools.whitelist)

    active_gguf = gguf_path or NEWS_GGUF_DEFAULT_PATH
    if llm_url:
        supported = (
            frozenset(lv.lower() for lv in llm_levels)
            if llm_levels
            else read_supported_levels(active_gguf.with_name("model_meta.json"))
        )
        if supported == frozenset({"intermediate"}):
            supported = frozenset({"a1", "a2", "b1", "b2"})
        generator: Generator = RemoteLLMGenerator(
            base_url=llm_url,
            model=llm_model,
            hard_words_function=fast_hard_words,
            api_key=llm_api_key,
            supported_levels=supported,
        )
    elif generator_name == "gguf":
        from hebsimp.local_llm_generator import LlamaCppGenerator

        generator = LlamaCppGenerator.load(
            active_gguf,
            fast_hard_words,
            n_ctx=n_ctx,
            n_gpu_layers=n_gpu_layers,
        )
    else:
        generator = build_generator(generator_name, gguf_path=active_gguf)

    if circ_url:
        remote_circ = RemoteCircumlocutionModel(
            base_url=circ_url, model=circ_model, api_key=llm_api_key
        )

        def _load_remote_circ() -> Any:
            return remote_circ

        circ_loader: Callable[[], Any] | None = _load_remote_circ
    else:
        circ_path = circumlocution_gguf_path or CIRCUMLOCUTION_GGUF_DEFAULT_PATH
        circ_loader = (
            (
                lambda: CircumlocutionModel.load(
                    circ_path, n_ctx=n_ctx, n_gpu_layers=n_gpu_layers
                )
            )
            if circ_path.exists()
            else None
        )
    return SimplifierService(
        generator=generator,
        tools=wrapped_tools,
        rungs=None,
        circumlocution_loader=circ_loader,
        cache_path=cache_path,
        allow_partial=False,
        api_key=api_key,
    )


class SimplifierRequestHandler(BaseHTTPRequestHandler):
    """HTTP handler exposing demo UI, healthcheck, /simplify, and /simplify/stream."""

    def __init__(self, *args: Any, service: SimplifierService, **kwargs: Any) -> None:
        self.service = service
        super().__init__(*args, **kwargs)

    def _send_cors_headers(self) -> None:
        self.send_header("Access-Control-Allow-Origin", "*")
        self.send_header("Access-Control-Allow-Methods", "GET, POST, OPTIONS")
        self.send_header(
            "Access-Control-Allow-Headers", "Content-Type, Authorization, X-API-Key"
        )

    def _is_authorized(self) -> bool:
        expected = self.service.api_key
        if not expected:
            return True
        auth = self.headers.get("Authorization", "").strip()
        if auth.lower().startswith("bearer "):
            token = auth[7:].strip()
            return hmac.compare_digest(token, expected)
        x_key = self.headers.get("X-API-Key", "").strip()
        return bool(x_key) and hmac.compare_digest(x_key, expected)

    def _write_bytes(self, data: bytes) -> bool:
        try:
            self.wfile.write(data)
            self.wfile.flush()
            return True
        except (BrokenPipeError, ConnectionResetError, OSError):
            return False

    def _send_json(self, status: HTTPStatus, payload: dict[str, Any]) -> None:
        body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        self.send_response(status)
        self._send_cors_headers()
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self._write_bytes(body)

    def _send_html(self, status: HTTPStatus, html: str) -> None:
        body = html.encode("utf-8")
        self.send_response(status)
        self._send_cors_headers()
        self.send_header("Content-Type", "text/html; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self._write_bytes(body)

    def _read_json(self) -> dict[str, Any] | None:
        try:
            length = int(self.headers.get("Content-Length", "0"))
            raw = self.rfile.read(length)
            data = json.loads(raw.decode("utf-8"))
            return data if isinstance(data, dict) else None
        except (ValueError, UnicodeDecodeError):
            return None

    def _extract_texts(self, payload: dict[str, Any]) -> list[str] | None:
        if isinstance(payload.get("texts"), list):
            return [str(item) for item in payload["texts"]]
        if isinstance(payload.get("text"), str):
            lines = [ln for ln in payload["text"].splitlines() if ln.strip()]
            return lines or [payload["text"]]
        return None

    def do_OPTIONS(self) -> None:
        self.send_response(HTTPStatus.NO_CONTENT)
        self._send_cors_headers()
        self.end_headers()

    def do_GET(self) -> None:
        if self.path in ("/", "/index.html"):
            self._send_html(HTTPStatus.OK, DEMO_HTML)
        elif self.path == "/health":
            self._send_json(HTTPStatus.OK, self.service.health_payload())
        else:
            self._send_json(HTTPStatus.NOT_FOUND, {"error": "Not found"})

    def do_POST(self) -> None:
        if self.path not in ("/simplify", "/simplify/stream"):
            self._send_json(HTTPStatus.NOT_FOUND, {"error": "Not found"})
            return
        if not self._is_authorized():
            self._send_json(HTTPStatus.UNAUTHORIZED, {"error": "Unauthorized"})
            return

        payload = self._read_json()
        if payload is None:
            self._send_json(HTTPStatus.BAD_REQUEST, {"error": "Invalid JSON body"})
            return

        level = str(payload.get("level", "intermediate"))
        if payload.get("mode") == "word" or (
            isinstance(payload.get("word"), str) and not payload.get("texts")
        ):
            word = str(payload.get("word") or payload.get("text") or "").strip()
            if not word:
                self._send_json(HTTPStatus.BAD_REQUEST, {"error": "Missing 'word'"})
                return
            result = self.service.simplify_word(
                word=word,
                context=str(payload.get("context") or ""),
                level=level,
                style=str(payload.get("style") or "inline"),
            )
            self._send_json(HTTPStatus.OK, result)
            return

        texts = self._extract_texts(payload)
        if texts is None:
            self._send_json(
                HTTPStatus.BAD_REQUEST,
                {"error": "Provide 'text', 'texts', or 'word'"},
            )
            return

        pass_num = int(payload.get("pass") or payload.get("pass_num") or 1)
        always_simplify = (
            bool(payload["always_simplify"]) if "always_simplify" in payload else None
        )

        if self.path == "/simplify/stream":
            self.send_response(HTTPStatus.OK)
            self._send_cors_headers()
            self.send_header("Content-Type", "text/event-stream; charset=utf-8")
            self.send_header("Cache-Control", "no-cache")
            self.end_headers()

            disconnected = not self._write_bytes(b": keepalive\n\n")

            def emit_chunk(idx: int, item: dict[str, Any]) -> None:
                nonlocal disconnected
                if disconnected:
                    return
                ev = json.dumps({"index": idx, "result": item}, ensure_ascii=False)
                if not self._write_bytes(f"data: {ev}\n\n".encode()):
                    disconnected = True

            results = self.service.simplify_texts(
                texts,
                level=level,
                pass_num=pass_num,
                always_simplify=always_simplify,
                on_chunk=emit_chunk,
                should_stop=lambda: disconnected,
            )
            if not disconnected:
                done_ev = json.dumps(
                    {
                        "done": True,
                        "text": "\n".join(r["text"] for r in results),
                        "texts": [r["text"] for r in results],
                    },
                    ensure_ascii=False,
                )
                self._write_bytes(f"data: {done_ev}\n\n".encode())
            return

        results = self.service.simplify_texts(
            texts,
            level=level,
            pass_num=pass_num,
            always_simplify=always_simplify,
        )
        self._send_json(
            HTTPStatus.OK,
            {
                "text": "\n".join(r["text"] for r in results),
                "texts": [r["text"] for r in results],
                "results": results,
            },
        )

    def log_message(self, format: str, *args: Any) -> None:
        return


class _ProdHTTPServer(ThreadingHTTPServer):
    daemon_threads = True
    allow_reuse_address = True
    request_queue_size = 64


def create_server(
    service: SimplifierService,
    host: str = DEFAULT_SERVER_HOST,
    port: int = DEFAULT_SERVER_PORT,
) -> ThreadingHTTPServer:
    """Create a bound HTTP server without starting the accept loop yet."""
    handler = partial(SimplifierRequestHandler, service=service)
    return _ProdHTTPServer((host, port), handler)


__all__ = [
    "DEFAULT_SERVER_HOST",
    "DEFAULT_SERVER_PORT",
    "DEMO_HTML",
    "GENERATOR_NAMES",
    "SentenceCache",
    "SimplifierRequestHandler",
    "SimplifierService",
    "create_server",
    "load_default_service",
]
