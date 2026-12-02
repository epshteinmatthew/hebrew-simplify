# hebrew-simplify

[![Hugging Face Models](https://img.shields.io/badge/%F0%9F%A4%97%20Hugging%20Face-epshteinmatthew%2Fhebrew--simplify-FFD21E)](https://huggingface.co/epshteinmatthew/hebrew-simplify)
[![License: Apache 2.0](https://img.shields.io/badge/License-Apache_2.0-blue.svg)](LICENSE)
[![Python 3.11+](https://img.shields.io/badge/Python-3.11+-3776AB.svg)](pyproject.toml)

An open-weight Hebrew text and news simplifier for learners. It rewrites complex Hebrew into everyday vocabulary and shorter sentences across five proficiency levels (**A1**, **A2**, **B1**, **B2**, **C1**) while preserving names, numbers, tense, and factual meaning.

---

## Features

- **Graded `A1–C1` Proficiency Rungs:**
  - **A1 (Beginner):** Top 1,000 Hebrew lemmas · max 12 words/sentence
  - **A2 (1-yr University / News):** Top 2,000 lemmas · max 16 words/sentence
  - **B1 (Intermediate):** Top 4,000 lemmas · max 20 words/sentence
  - **B2 (Light):** Top 7,500 lemmas · max 30 words/sentence
  - **C1 (Near-native):** Top 12,000 lemmas · max 40 words/sentence
- **Browser Extension (`extension/`):** Manifest V3 Chrome, Edge, and Firefox extension that simplifies entire Hebrew web pages via streaming SSE, escalates highlighted paragraphs directly to **Pass 2+**, toggles live **Show changes** diffs across the page, and explains single words via floating circumlocution popups, inline replacement, or parentheses.
- **Minimalist Single-Canvas Web UI (`scripts/serve.py`):** Clean white serif editor with a top segmented level bar (`A1–C1`), 1-word mode switch (`inline` / `parentheses`), live **Show changes** diff toggle, and multi-pass unpacking (**Simplify again**).
- **Two-Model Local Runtime (`models/`):**
  - **Pass 1 Student (`1.7B`):** [`DictaLM-3.0-1.7B-Instruct`](https://huggingface.co/dicta-il/DictaLM-3.0-1.7B-Instruct) fine-tuned on multi-level (`A1–B2`) Hebrew news & Wikipedia simplification pairs (`Q4_K_M` GGUF, `1.1 GB`).
  - **Circumlocution & Unpacking (`7B`):** [`DictaLM-2.0-Instruct`](https://huggingface.co/dicta-il/dictalm2.0-instruct-GGUF) (`Q4_K_M` GGUF, `4.1 GB`) for Pass 2+ sentence unpacking and 1-word Hebrew learner explanations (`התחייבנו` → `לקחנו על עצמנו`).
- **Multi-Tier Factuality & Morphology Validator (`src/hebsimp/validator.py`, `src/hebsimp/factuality.py`):**
  - Checks every candidate with `dicta-il/dictabert-joint` morphological analysis, lemma frequency whitelists, and `sentence-transformers/LaBSE` semantic similarity.
  - **Tier 0 Structural Guards:** Prevents dropped attributions, flipped negations, altered modality/quantifiers, broken causal/temporal markers, and subject-object role swaps.
  - **Tier 1 NLI Factuality Verifier (`models/factuality_nli/`):** Fine-tuned `NeoDictaBERT` NLI classifier trained on 7,080 Hebrew simplification factuality pairs (auto-detected when present).

---

## Quickstart

### 1. Install Dependencies

```bash
git clone https://github.com/epshteinmatthew/hebrew-simplify.git
cd hebrew-simplify

uv sync                               # CPU build (default for local serving/testing)
uv sync --no-group cpu --group gpu    # or CUDA build (for GPU hosts)
uv pip install llama-cpp-python       # required for local GGUF inference
```

### 2. Download Models from Hugging Face

Pre-trained models are hosted on Hugging Face at **[`epshteinmatthew/hebrew-simplify`](https://huggingface.co/epshteinmatthew/hebrew-simplify)**.

```bash
uv run python scripts/download_models.py
```

**Download options:**
| Command | What it downloads |
| :--- | :--- |
| `uv run python scripts/download_models.py` | Downloads the Pass 1 `1.7B` student (`1.1 GB`), Tier 1 NLI factuality verifier (`1.4 GB`), `7B` circumlocution GGUF (`4.1 GB` from `dicta-il/dictalm2.0-instruct-GGUF`), and caches `dictabert-joint`, `dictabert`, and `LaBSE`. |
| `uv run python scripts/download_models.py --minimal` | Downloads only the `1.1 GB` Pass 1 student GGUF and validator cache (skips the `7B` circumlocution and NLI verifier models). |

Or download directly with the Hugging Face CLI (`hf`):
```bash
uv run hf download epshteinmatthew/hebrew-simplify --local-dir models
uv run hf download dicta-il/dictalm2.0-instruct-GGUF dictalm2.0-instruct.Q4_K_M.gguf --local-dir models/circumlocution
```

### 3. Run the Web UI & API Server

```bash
uv run python scripts/serve.py
```

Open **[http://127.0.0.1:8000](http://127.0.0.1:8000)** in your browser:
- Pick a target proficiency level (`A1`–`C1`), paste Hebrew text, and click **Simplify**.
- Toggle **show changes** in the top bar to inspect word-level additions and removals, or click **Edit source** / **View simplified** to flip between views.
- Click **Simplify again** to run Pass 2+ circumlocution unpacking on dense sentences.
- For GPU servers or remote `vLLM`/`llama-server` backends (`--gpu-layers -1`, `--llm-url`, `--circ-url`, `--api-key`), see [`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md#7-production-deployment).

### 4. Load the Browser Extension

1. Open `chrome://extensions` (Chrome/Edge) and enable **Developer mode**, or open `about:debugging#/runtime/this-firefox` (Firefox).
2. Load the `extension/` folder as an unpacked extension / temporary add-on.
3. Click the extension icon on any Hebrew article to choose a level (`A1–C1`), toggle **Show changes**, switch **1-word mode** (`Popup + underline`, `Inline replace`, `Parentheses`), or click **Simplify page content**.
4. Highlight any single word or paragraph on the page, right-click, and select **Simplify**.

---

## Command-Line Interface & Tests

Run the simplifier directly from the terminal:

```bash
# Multi-rung GGUF simplification with explanation of validation checks
uv run python scripts/simplify.py --generator gguf --rungs --explain --text "<Hebrew sentence or paragraph>"

# Morphology-checked DictaBERT word-swap fallback only (no LLM generator)
uv run python scripts/simplify.py --generator none --explain --text "<Hebrew sentence>"
```

Run tests and linting:

```bash
uv run pytest                         # fast unit test suite
uv run pytest -m slow                 # integration tests with real Hugging Face models
uv run ruff format --check && uv run ruff check
```

---

## Documentation

- **[Architecture & Pipeline (`docs/ARCHITECTURE.md`)](docs/ARCHITECTURE.md)** — Serving flow, validation rules, `A1–C1` proficiency rungs, circumlocution guards, browser extension architecture, open-weight distillation & training scripts, production deployment, and module index.
- **[Glossary (`docs/GLOSSARY.md`)](docs/GLOSSARY.md)** — Linguistics and Hebrew NLP concepts (prefixes, lemmas, construct chains, niqqud, LaBSE, SARI) referenced in module docstrings.

---

## Licenses & Attribution

This repository is licensed under the **[Apache License 2.0](LICENSE)**. Full attribution and modification notices for all base models are in **[`NOTICE`](NOTICE)**:

- **`DictaLM-3.0-1.7B-Instruct` & `DictaLM-2.0-Instruct` ([DICTA](https://dicta.org.il), Apache License 2.0):** `models/news_student/hebsimp-news-q4_k_m.gguf` is a modified derivative of [`dicta-il/DictaLM-3.0-1.7B-Instruct`](https://huggingface.co/dicta-il/DictaLM-3.0-1.7B-Instruct) (LoRA fine-tuned on multi-level `A1–B2` Hebrew simplification pairs and quantized to `Q4_K_M` GGUF). `models/circumlocution/dictalm2.0-instruct.Q4_K_M.gguf` is downloaded unmodified from [`dicta-il/dictalm2.0-instruct-GGUF`](https://huggingface.co/dicta-il/dictalm2.0-instruct-GGUF).
- **`NeoDictaBERT`, `DictaBERT` & `HebNLI-NeoDictaBERT` ([CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)):** `models/factuality_nli/` is a modified derivative of [`ronke21/hebnli-neodictabert`](https://huggingface.co/ronke21/hebnli-neodictabert) (built on [`dicta-il/neodictabert`](https://huggingface.co/dicta-il/neodictabert) by DICTA), further fine-tuned on 7,080 Hebrew simplification factuality NLI pairs and distributed under CC BY 4.0. Runtime morphological analysis and masked-LM fallback use unmodified [`dicta-il/dictabert-joint`](https://huggingface.co/dicta-il/dictabert-joint) and [`dicta-il/dictabert`](https://huggingface.co/dictabert) (CC BY 4.0).
- **Gemma Distillation Notice:** Training pairs for `models/news_student/` were distilled from `google/gemma-3-27b-it`. Gemma is provided under and subject to the [Gemma Terms of Use](https://ai.google.dev/gemma/terms) and the [Gemma Prohibited Use Policy](https://ai.google.dev/gemma/prohibited_use_policy).
- **Blended Vocabulary & Dictionary Grounding ([CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/)):** `scripts/build_blended_whitelist.py` blends spoken Hebrew frequencies from [`hermitdave/FrequencyWords`](https://github.com/hermitdave/FrequencyWords) (`he_50k.txt`, OpenSubtitles, CC BY-SA 4.0) with Hebrew news and Wikipedia counts, and word circumlocution grounding uses [Hebrew Wiktionary](https://he.wiktionary.org) (`CC BY-SA 4.0`).

---

## Screenshots

<table>
  <tr>
    <td align="center" width="50%">
      <strong>Full-Article In-Place Simplification &amp; Diffs</strong><br /><br />
      <img src="docs/assets/article_diff.png" alt="Full Hebrew news article simplified in-place with inline word-level additions and removals" width="100%" />
    </td>
    <td align="center" width="50%">
      <strong>Single-Word Circumlocution Popup</strong><br /><br />
      <img src="docs/assets/circumlocution_popup.png" alt="Floating Hebrew circumlocution popup over an underlined word in a news article" width="100%" />
    </td>
  </tr>
</table>
