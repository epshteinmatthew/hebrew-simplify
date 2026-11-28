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
<html lang="he">
<head>
  <meta charset="UTF-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1.0" />
  <title>פַּשְׁטָן · Hebrew Simplifier</title>
  <link rel="preconnect" href="https://fonts.googleapis.com" />
  <link rel="preconnect" href="https://fonts.gstatic.com" crossorigin />
  <link
    href="https://fonts.googleapis.com/css2?family=Frank+Ruhl+Libre:wght@400;500;700&family=Heebo:wght@400;500;600;700&family=JetBrains+Mono:wght@400;500&display=swap"
    rel="stylesheet"
  />
  <style>
    :root {
      --font-ui: "Heebo", system-ui, -apple-system, BlinkMacSystemFont, sans-serif;
      --font-reading:
        "Frank Ruhl Libre", "David Libre", "Noto Serif Hebrew", Georgia, serif;
      --font-mono: "JetBrains Mono", ui-monospace, SFMono-Regular, monospace;
    }

    /* --- Mode 2: Ulpan Notebook (Default) --- */
    body[data-mode="notebook"] {
      --bg-page: #f3ede0;
      --bg-card: #fcf9f2;
      --bg-well: #fcf9f2;
      --bg-control: #ebe3d3;
      --ink: #1f1d1a;
      --ink-muted: #6e6659;
      --border: #d8cebc;
      --border-strong: #b8ac96;
      --accent: #b84a27;
      --accent-fg: #fffdf9;
      --rule-line: rgba(164, 180, 198, 0.28);
      --margin-line: rgba(196, 82, 56, 0.35);
      --del-bg: rgba(184, 74, 39, 0.12);
      --del-fg: #962d12;
      --add-bg: rgba(42, 111, 78, 0.14);
      --add-fg: #185436;
      --shadow-card:
        0 10px 30px rgba(45, 35, 20, 0.07),
        0 1px 3px rgba(45, 35, 20, 0.08);
      --btn-shadow: 0 1px 2px rgba(0, 0, 0, 0.08);
    }

    /* --- Mode 3: White City Bauhaus Instrument --- */
    body[data-mode="instrument"] {
      --bg-page: #e5dec9;
      --bg-card: #f2ece1;
      --bg-well: #fbf8f1;
      --bg-control: #dfd7c4;
      --ink: #181715;
      --ink-muted: #5c564b;
      --border: #181715;
      --border-strong: #181715;
      --accent: #c84b31;
      --accent-fg: #fbf8f1;
      --rule-line: transparent;
      --margin-line: transparent;
      --del-bg: #f9d7cf;
      --del-fg: #8c230e;
      --add-bg: #d4eadb;
      --add-fg: #124a2b;
      --shadow-card: 6px 6px 0 #181715;
      --btn-shadow: 0 3px 0 #181715;
    }

    * { box-sizing: border-box; }
    body {
      margin: 0;
      padding: 28px 18px 56px;
      background: var(--bg-page);
      color: var(--ink);
      font-family: var(--font-ui);
      line-height: 1.55;
      transition: background 0.2s ease, color 0.2s ease;
    }
    main {
      max-width: 980px;
      margin: 0 auto;
    }

    /* --- Top Bar & Mode Switcher --- */
    .topbar {
      display: flex;
      flex-wrap: wrap;
      align-items: center;
      justify-content: space-between;
      gap: 14px;
      margin-bottom: 18px;
      padding-bottom: 14px;
      border-bottom: 1px solid var(--border);
    }
    .brand {
      display: flex;
      align-items: baseline;
      gap: 12px;
    }
    .brand h1 {
      margin: 0;
      font-family: var(--font-reading);
      font-size: 28px;
      font-weight: 700;
      letter-spacing: -0.02em;
    }
    .brand .tag {
      font-size: 13px;
      color: var(--ink-muted);
      font-weight: 400;
    }
    .mode-switch {
      display: inline-flex;
      background: var(--bg-control);
      padding: 3px;
      border-radius: 10px;
      border: 1px solid var(--border-strong);
      gap: 3px;
    }
    .mode-btn {
      appearance: none;
      border: none;
      background: transparent;
      color: var(--ink-muted);
      font-family: var(--font-ui);
      font-size: 12.5px;
      font-weight: 600;
      padding: 6px 12px;
      border-radius: 7px;
      cursor: pointer;
      transition: all 0.15s ease;
    }
    .mode-btn.active {
      background: var(--bg-well);
      color: var(--ink);
      box-shadow: 0 1px 3px rgba(0, 0, 0, 0.12);
    }

    /* --- Instrument Control Console --- */
    .console-bar {
      display: flex;
      flex-wrap: wrap;
      align-items: center;
      justify-content: space-between;
      gap: 14px;
      background: var(--bg-card);
      border: 1.5px solid var(--border-strong);
      border-radius: 14px;
      padding: 12px 16px;
      margin-bottom: 16px;
      box-shadow: var(--shadow-card);
    }
    .dial-group {
      display: flex;
      flex-wrap: wrap;
      align-items: center;
      gap: 12px;
    }
    .dial-label {
      font-size: 11px;
      font-weight: 700;
      text-transform: uppercase;
      letter-spacing: 0.07em;
      color: var(--ink-muted);
    }
    .level-dial, .style-dial {
      display: inline-flex;
      background: var(--bg-control);
      padding: 3px;
      border-radius: 10px;
      border: 1px solid var(--border);
      gap: 2px;
    }
    .dial-stop {
      border: none;
      background: transparent;
      color: var(--ink-muted);
      font-family: var(--font-ui);
      font-size: 12.5px;
      font-weight: 600;
      padding: 5px 11px;
      border-radius: 7px;
      cursor: pointer;
      transition: all 0.12s ease;
    }
    .dial-stop:hover { color: var(--ink); }
    .dial-stop.active {
      background: var(--accent);
      color: var(--accent-fg);
      box-shadow: 0 1px 2px rgba(0, 0, 0, 0.18);
    }
    .level-spec {
      font-size: 12px;
      color: var(--ink-muted);
      font-family: var(--font-mono);
    }

    /* Hidden native selects kept in sync for keyboard/test compatibility */
    .sr-only-select {
      position: absolute;
      width: 1px;
      height: 1px;
      opacity: 0;
      pointer-events: none;
    }

    /* --- Sample Chips Bar --- */
    .samples-row {
      display: flex;
      flex-wrap: wrap;
      align-items: center;
      justify-content: space-between;
      gap: 8px;
      margin-bottom: 12px;
    }
    .sample-chips {
      display: flex;
      flex-wrap: wrap;
      align-items: center;
      gap: 6px;
    }
    .sample-chips span {
      font-size: 12px;
      color: var(--ink-muted);
      margin-right: 2px;
    }
    .chip {
      border: 1px solid var(--border-strong);
      background: var(--bg-card);
      color: var(--ink);
      font-family: var(--font-ui);
      font-size: 12px;
      padding: 4px 10px;
      border-radius: 999px;
      cursor: pointer;
      transition: all 0.12s ease;
    }
    .chip:hover {
      border-color: var(--accent);
      color: var(--accent);
    }

    /* --- Action Buttons --- */
    .action-group {
      display: flex;
      flex-wrap: wrap;
      align-items: center;
      gap: 8px;
    }
    button.action-btn {
      padding: 8px 16px;
      font-size: 13.5px;
      font-weight: 600;
      font-family: var(--font-ui);
      cursor: pointer;
      border: 1.5px solid var(--ink);
      border-radius: 9px;
      background: var(--accent);
      color: var(--accent-fg);
      box-shadow: var(--btn-shadow);
      transition: transform 0.08s ease, box-shadow 0.08s ease, opacity 0.15s;
    }
    button.action-btn:active:not(:disabled) {
      transform: translateY(2px);
      box-shadow: none;
    }
    button.action-btn.secondary {
      background: var(--bg-well);
      color: var(--ink);
    }
    button.action-btn:disabled {
      opacity: 0.42;
      cursor: not-allowed;
    }
    .diff-check {
      display: inline-flex;
      align-items: center;
      gap: 6px;
      font-size: 12.5px;
      color: var(--ink-muted);
      cursor: pointer;
      user-select: none;
      padding: 4px 8px;
    }
    .diff-check input { accent-color: var(--accent); }

    /* --- Workspace Surface --- */
    .workspace {
      position: relative;
    }

    /* Notebook Tabs (Visible in Mode 2: Ulpan Notebook) */
    .notebook-tabs {
      display: none;
      gap: 6px;
      padding-left: 14px;
      margin-bottom: -1.5px;
      position: relative;
      z-index: 2;
    }
    body[data-mode="notebook"] .notebook-tabs {
      display: flex;
    }
    .nb-tab {
      border: 1.5px solid var(--border-strong);
      border-bottom: none;
      background: var(--bg-control);
      color: var(--ink-muted);
      font-family: var(--font-ui);
      font-size: 13px;
      font-weight: 600;
      padding: 7px 16px;
      border-radius: 10px 10px 0 0;
      cursor: pointer;
    }
    .nb-tab.active {
      background: var(--bg-card);
      color: var(--ink);
      padding-bottom: 9px;
    }

    /* Panels Grid: Single-sheet in Notebook, RTL Split in Instrument */
    .panels {
      display: grid;
      gap: 18px;
    }
    body[data-mode="notebook"] .panels {
      grid-template-columns: 1fr;
      background: var(--bg-card);
      border: 1.5px solid var(--border-strong);
      border-radius: 14px;
      box-shadow: var(--shadow-card);
      padding: 22px 26px 20px;
      background-image:
        linear-gradient(
          to left,
          transparent 42px,
          var(--margin-line) 42px,
          var(--margin-line) 43.5px,
          transparent 43.5px
        ),
        repeating-linear-gradient(
          to bottom,
          transparent 0px,
          transparent 35px,
          var(--rule-line) 35px,
          var(--rule-line) 36px
        );
      background-attachment: local;
    }
    body[data-mode="instrument"] .panels {
      grid-template-columns: 1fr 1fr;
      direction: rtl;
    }
    @media (max-width: 760px) {
      body[data-mode="instrument"] .panels {
        grid-template-columns: 1fr;
      }
    }

    .pane {
      display: flex;
      flex-direction: column;
      direction: ltr;
    }
    body[data-mode="instrument"] .pane {
      background: var(--bg-card);
      border: 1.5px solid var(--border-strong);
      border-radius: 14px;
      padding: 16px;
      box-shadow: var(--shadow-card);
    }

    /* In Notebook mode, only the active sheet view is shown */
    body[data-mode="notebook"][data-nb-view="output"] .pane-source {
      display: none;
    }
    body[data-mode="notebook"][data-nb-view="source"] .pane-output {
      display: none;
    }

    .pane-header {
      display: flex;
      align-items: center;
      justify-content: space-between;
      margin-bottom: 8px;
      font-size: 11.5px;
      font-weight: 700;
      text-transform: uppercase;
      letter-spacing: 0.06em;
      color: var(--ink-muted);
    }
    body[data-mode="notebook"] .pane-header {
      padding-right: 32px;
    }

    textarea {
      width: 100%;
      min-height: 220px;
      padding: 12px 14px;
      border: 1.5px solid var(--border);
      border-radius: 10px;
      background: var(--bg-well);
      color: var(--ink);
      font-family: var(--font-reading);
      font-size: 20px;
      line-height: 1.8;
      resize: vertical;
    }
    body[data-mode="notebook"] textarea {
      border: none;
      background: transparent;
      padding: 4px 36px 4px 8px;
      line-height: 36px;
      min-height: 216px;
    }
    textarea:focus {
      outline: 2px solid var(--accent);
      outline-offset: 1px;
    }
    body[data-mode="notebook"] textarea:focus {
      outline: none;
    }

    .output-box {
      min-height: 220px;
      padding: 12px 14px;
      border: 1.5px solid var(--border);
      border-radius: 10px;
      background: var(--bg-well);
      font-family: var(--font-reading);
      font-size: 20px;
      line-height: 1.8;
      white-space: pre-wrap;
    }
    body[data-mode="notebook"] .output-box {
      border: none;
      background: transparent;
      padding: 4px 36px 4px 8px;
      line-height: 36px;
      min-height: 216px;
    }
    .output-box:empty::before {
      content: "הטקסט המפושט יופיע כאן...";
      color: var(--ink-muted);
      opacity: 0.55;
    }

    /* Editorial Proofreader Diffs */
    .diff-del {
      background: var(--del-bg);
      color: var(--del-fg);
      text-decoration: line-through;
      padding: 1px 5px;
      border-radius: 5px;
      font-size: 0.92em;
    }
    .diff-add {
      background: var(--add-bg);
      color: var(--add-fg);
      text-decoration: none;
      border-bottom: 2px solid var(--add-fg);
      padding: 1px 5px;
      border-radius: 5px;
    }

    /* Notebook Margin Glosses & Footer Readout */
    .margin-notes {
      display: none;
      margin-top: 12px;
      padding: 10px 36px 4px 8px;
      border-top: 1px dashed var(--border-strong);
      font-size: 13px;
      color: var(--ink-muted);
      direction: rtl;
      gap: 8px;
      flex-wrap: wrap;
    }
    .margin-pill {
      display: inline-flex;
      align-items: center;
      gap: 5px;
      background: var(--bg-control);
      padding: 3px 9px;
      border-radius: 6px;
      font-size: 12px;
      color: var(--ink);
    }

    .footer-bar {
      display: flex;
      flex-wrap: wrap;
      align-items: center;
      justify-content: space-between;
      gap: 10px;
      margin-top: 12px;
      font-size: 12.5px;
      color: var(--ink-muted);
      font-family: var(--font-mono);
    }
    .legend {
      display: none;
      gap: 12px;
      align-items: center;
      font-family: var(--font-ui);
    }
    .copy-btn {
      border: 1px solid var(--border-strong);
      background: var(--bg-card);
      color: var(--ink);
      font-family: var(--font-ui);
      font-size: 11.5px;
      font-weight: 600;
      padding: 3px 9px;
      border-radius: 6px;
      cursor: pointer;
    }
    .copy-btn:hover { border-color: var(--accent); color: var(--accent); }
  </style>
</head>
<body data-mode="notebook" data-nb-view="source">
  <main>
    <header class="topbar">
      <div class="brand">
        <h1>פַּשְׁטָן</h1>
        <span class="tag">Hebrew Text &amp; News Simplifier · A1–C1</span>
      </div>
      <div class="mode-switch" role="group" aria-label="Interface aesthetic">
        <button type="button" class="mode-btn active" data-set-mode="notebook">
          מחברת אולפן · Notebook
        </button>
        <button type="button" class="mode-btn" data-set-mode="instrument">
          העיר הלבנה · White City
        </button>
      </div>
    </header>

    <section class="console-bar">
      <div class="dial-group">
        <span class="dial-label">רמה · Level</span>
        <div class="level-dial" role="radiogroup" aria-label="Proficiency level">
          <button type="button" class="dial-stop" data-level="a1">א1 · A1</button>
          <button type="button" class="dial-stop" data-level="a2">א2 · A2</button>
          <button type="button" class="dial-stop active" data-level="b1">
            ב1 · B1
          </button>
          <button type="button" class="dial-stop" data-level="b2">ב2 · B2</button>
          <button type="button" class="dial-stop" data-level="c1">ג1 · C1</button>
        </div>
        <span id="levelSpec" class="level-spec">4,000 lemmas · ≤20 words/sentence</span>
      </div>

      <div class="dial-group">
        <span class="dial-label">מילה · 1-Word</span>
        <div class="style-dial" role="radiogroup" aria-label="Single word mode">
          <button type="button" class="dial-stop active" data-style="inline">
            Inline
          </button>
          <button type="button" class="dial-stop" data-style="parenthesis">
            (Gloss)
          </button>
        </div>
      </div>

      <!-- Synced native selects for test & accessibility compatibility -->
      <select id="levelSelect" class="sr-only-select" aria-label="Starting level">
        <option value="c1">C1 (Near-native)</option>
        <option value="b2">B2 (Light)</option>
        <option value="b1" selected>B1 (Intermediate)</option>
        <option value="a2">A2 (1-yr Uni / Politics)</option>
        <option value="a1">A1 (Beginner)</option>
      </select>
      <select id="styleSelect" class="sr-only-select" aria-label="Single word mode">
        <option value="inline" selected>Inline</option>
        <option value="parenthesis">Parentheses</option>
      </select>
    </section>

    <div class="samples-row">
      <div class="sample-chips">
        <span>דוגמאות · Try sample:</span>
        <button type="button" class="chip" data-sample-key="news">
          חדשות · News
        </button>
        <button type="button" class="chip" data-sample-key="law">
          משפט · Law
        </button>
        <button type="button" class="chip" data-sample-key="word">
          מילה בודדת · 1-Word
        </button>
      </div>

      <div class="action-group">
        <label class="diff-check">
          <input id="diffToggle" type="checkbox" checked />
          <span>הצג שינויים · Show changes</span>
        </label>
        <button id="simplifyBtn" class="action-btn" type="button">
          פַּשֵּׁט · Simplify
        </button>
        <button id="againBtn" class="action-btn secondary" type="button" disabled>
          פַּשֵּׁט עוד · Deeper pass
        </button>
        <button id="clearBtn" class="action-btn secondary" type="button">
          נקה · Clear
        </button>
      </div>
    </div>

    <div class="workspace">
      <div class="notebook-tabs" role="tablist">
        <button type="button" class="nb-tab active" data-nb-tab="source">
          מקור · Source Sheet
        </button>
        <button type="button" class="nb-tab" data-nb-tab="clean">
          פשוט · Simplified
        </button>
        <button type="button" class="nb-tab" data-nb-tab="diff">
          השוואה · Redline Notes
        </button>
      </div>

      <div class="panels">
        <div class="pane pane-source">
          <div class="pane-header">
            <span>טקסט מקור · Source Hebrew</span>
            <span id="srcWordCount">0 מילים</span>
          </div>
          <textarea
            id="inputText"
            dir="rtl"
            placeholder="הדבק כאן משפט, כתבה או מילה בודדת בעברית..."
          ></textarea>
        </div>

        <div class="pane pane-output">
          <div class="pane-header">
            <span>תוצאה · Simplified Output</span>
            <button id="copyBtn" type="button" class="copy-btn">העתק · Copy</button>
          </div>
          <div id="outputBox" class="output-box" dir="rtl"></div>
          <div id="marginNotes" class="margin-notes"></div>
        </div>
      </div>
    </div>

    <div class="footer-bar">
      <div id="diffLegend" class="legend">
        <span><del class="diff-del">נמחק · removed</del></span>
        <span><ins class="diff-add">נוסף · added</ins></span>
      </div>
      <div id="meta"></div>
      <span id="status">Ready</span>
    </div>
  </main>

  <script>
    const inputEl = document.getElementById("inputText");
    const outputEl = document.getElementById("outputBox");
    const marginNotesEl = document.getElementById("marginNotes");
    const diffLegendEl = document.getElementById("diffLegend");
    const metaEl = document.getElementById("meta");
    const statusEl = document.getElementById("status");
    const levelEl = document.getElementById("levelSelect");
    const styleEl = document.getElementById("styleSelect");
    const levelSpecEl = document.getElementById("levelSpec");
    const srcWordCountEl = document.getElementById("srcWordCount");
    const diffToggleEl = document.getElementById("diffToggle");
    const simplifyBtn = document.getElementById("simplifyBtn");
    const againBtn = document.getElementById("againBtn");
    const clearBtn = document.getElementById("clearBtn");
    const copyBtn = document.getElementById("copyBtn");

    const LEVEL_SPECS = {
      a1: "1,000 lemmas · ≤12 words/sentence",
      a2: "2,000 lemmas · ≤16 words/sentence",
      b1: "4,000 lemmas · ≤20 words/sentence",
      b2: "7,500 lemmas · ≤30 words/sentence",
      c1: "12,000 lemmas · ≤40 words/sentence",
    };

    let passCount = 0;
    let lastSourceText = "";
    let lastOutputText = "";

    function wordCount(str) {
      const trimmed = str.trim();
      return trimmed ? trimmed.split(/\\s+/).length : 0;
    }

    function updateSourceCount() {
      const count = wordCount(inputEl.value);
      srcWordCountEl.textContent =
        count === 1 ? "מילה אחת (Circumlocution)" : `${count} מילים`;
    }
    inputEl.addEventListener("input", updateSourceCount);

    /* --- Mode Switcher (Option 2 Notebook <-> Option 3 White City) --- */
    function setUiMode(mode) {
      document.body.setAttribute("data-mode", mode);
      document.querySelectorAll("[data-set-mode]").forEach((btn) => {
        btn.classList.toggle("active", btn.getAttribute("data-set-mode") === mode);
      });
      try { localStorage.setItem("hebsimp_ui_mode", mode); } catch (_) {}
    }
    document.querySelectorAll("[data-set-mode]").forEach((btn) => {
      btn.addEventListener("click", () => setUiMode(btn.getAttribute("data-set-mode")));
    });
    try {
      const savedMode = localStorage.getItem("hebsimp_ui_mode");
      if (savedMode === "notebook" || savedMode === "instrument") setUiMode(savedMode);
    } catch (_) {}

    /* --- Notebook Sheet Tabs --- */
    function setNotebookTab(tab) {
      document.querySelectorAll("[data-nb-tab]").forEach((btn) => {
        btn.classList.toggle("active", btn.getAttribute("data-nb-tab") === tab);
      });
      if (tab === "source") {
        document.body.setAttribute("data-nb-view", "source");
      } else {
        document.body.setAttribute("data-nb-view", "output");
        diffToggleEl.checked = (tab === "diff");
        renderOutput();
      }
    }
    document.querySelectorAll("[data-nb-tab]").forEach((btn) => {
      btn.addEventListener("click", () => {
        setNotebookTab(btn.getAttribute("data-nb-tab"));
      });
    });

    /* --- Level & 1-Word Segmented Dials --- */
    function syncLevelDial(level) {
      levelEl.value = level;
      levelSpecEl.textContent = LEVEL_SPECS[level] || "";
      document.querySelectorAll("[data-level]").forEach((btn) => {
        btn.classList.toggle("active", btn.getAttribute("data-level") === level);
      });
    }
    document.querySelectorAll("[data-level]").forEach((btn) => {
      btn.addEventListener("click", () => {
        syncLevelDial(btn.getAttribute("data-level"));
      });
    });
    levelEl.addEventListener("change", () => syncLevelDial(levelEl.value));

    function syncStyleDial(style) {
      styleEl.value = style;
      document.querySelectorAll("[data-style]").forEach((btn) => {
        btn.classList.toggle("active", btn.getAttribute("data-style") === style);
      });
    }
    document.querySelectorAll("[data-style]").forEach((btn) => {
      btn.addEventListener("click", () => {
        syncStyleDial(btn.getAttribute("data-style"));
      });
    });
    styleEl.addEventListener("change", () => syncStyleDial(styleEl.value));

    /* --- Sample Chips --- */
    const SAMPLES = {
      news:
        "הוועדה המוניטרית של בנק ישראל החליטה להותיר את הריבית ללא שינוי, " +
        "נוכח אי-הוודאות הגיאופוליטית והתמתנות האינפלציה.",
      law: "נאשמים דרשו תשלומים תוך ניצול מצוקת החברה.",
      word: "התחייבנו",
    };
    document.querySelectorAll("[data-sample-key]").forEach((chip) => {
      chip.addEventListener("click", () => {
        const key = chip.getAttribute("data-sample-key");
        inputEl.value = SAMPLES[key] || "";
        updateSourceCount();
        setNotebookTab("source");
      });
    });

    /* --- Copy Button --- */
    copyBtn.addEventListener("click", async () => {
      if (!lastOutputText.trim()) return;
      try {
        await navigator.clipboard.writeText(lastOutputText);
        copyBtn.textContent = "הועתק ✓";
        setTimeout(() => { copyBtn.textContent = "העתק · Copy"; }, 1400);
      } catch (_) {}
    });

    function computeWordDiff(src, out) {
      const a = src.trim() ? src.trim().split(/\\s+/) : [];
      const b = out.trim() ? out.trim().split(/\\s+/) : [];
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

    function renderMarginNotes(ops) {
      const edits = [];
      for (let i = 0; i < ops.length; i++) {
        if (ops[i].type === "del" && ops[i + 1] && ops[i + 1].type === "add") {
          edits.push({ from: ops[i].text, to: ops[i + 1].text });
          i++;
        }
      }
      if (!edits.length) {
        marginNotesEl.style.display = "none";
        marginNotesEl.replaceChildren();
        return;
      }
      const frag = document.createDocumentFragment();
      edits.slice(0, 6).forEach((item) => {
        const pill = document.createElement("span");
        pill.className = "margin-pill";
        pill.textContent = `${item.from} ← ${item.to}`;
        frag.appendChild(pill);
      });
      marginNotesEl.replaceChildren(frag);
      marginNotesEl.style.display = "flex";
    }

    function renderOutput() {
      const hasResult = Boolean(lastOutputText.trim());
      if (!hasResult || !diffToggleEl.checked) {
        outputEl.textContent = lastOutputText;
        diffLegendEl.style.display = "none";
        marginNotesEl.style.display = "none";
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
      const allOps = [];
      const total = Math.max(srcLines.length, outLines.length);
      for (let lineIdx = 0; lineIdx < total; lineIdx++) {
        if (lineIdx > 0) frag.appendChild(document.createTextNode("\\n"));
        const sLine = srcLines[lineIdx] || "";
        const oLine = outLines[lineIdx] || "";
        const ops = (srcLines.length === outLines.length)
          ? computeWordDiff(sLine, oLine)
          : (lineIdx === 0 ? computeWordDiff(lastSourceText, lastOutputText) : []);
        ops.forEach((op, idx) => {
          allOps.push(op);
          if (idx > 0) frag.appendChild(document.createTextNode(" "));
          if (op.type === "del") {
            const el = document.createElement("del");
            el.className = "diff-del";
            el.textContent = op.text;
            frag.appendChild(el);
          } else if (op.type === "add") {
            const el = document.createElement("ins");
            el.className = "diff-add";
            el.textContent = op.text;
            frag.appendChild(el);
          } else {
            frag.appendChild(document.createTextNode(op.text));
          }
        });
        if (srcLines.length !== outLines.length) break;
      }
      outputEl.replaceChildren(frag);
      diffLegendEl.style.display = "flex";
      renderMarginNotes(allOps);
    }

    async function runStream(text, level, passNum) {
      const lines = text.split(/\\n+/).map((s) => s.trim()).filter(Boolean);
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
      const results = new Array(lines.length).fill("");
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
            results[payload.index] = payload.result.text || "";
            lastOutputText = results.filter(Boolean).join("\\n");
            renderOutput();
          }
        }
      }
      return results.join("\\n");
    }

    async function runWord(word, level, style) {
      const res = await fetch("/simplify", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ mode: "word", word, level, style }),
      });
      const data = await res.json();
      if (!res.ok) throw new Error(data.error || "Request failed");
      lastOutputText = data.text || word;
      renderOutput();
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
      setNotebookTab(diffToggleEl.checked ? "diff" : "clean");
      try {
        let out = "";
        if (wordCount(text) === 1) {
          out = await runWord(text, level, style);
        } else {
          out = await runStream(text, level, passNum);
        }
        lastOutputText = out;
        renderOutput();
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
      } finally {
        simplifyBtn.disabled = false;
      }
    }

    diffToggleEl.addEventListener("change", () => {
      if (document.body.getAttribute("data-nb-view") === "output") {
        setNotebookTab(diffToggleEl.checked ? "diff" : "clean");
      } else {
        renderOutput();
      }
    });

    simplifyBtn.addEventListener("click", () => {
      passCount = 0;
      lastOutputText = "";
      renderOutput();
      handleRun(inputEl.value, 1);
    });

    againBtn.addEventListener("click", () => {
      const current = lastOutputText.trim();
      if (!current) return;
      inputEl.value = current;
      updateSourceCount();
      handleRun(current, passCount + 1);
    });

    clearBtn.addEventListener("click", () => {
      inputEl.value = "";
      lastSourceText = "";
      lastOutputText = "";
      updateSourceCount();
      renderOutput();
      metaEl.textContent = "";
      statusEl.textContent = "Ready";
      passCount = 0;
      againBtn.disabled = true;
      setNotebookTab("source");
    });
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
