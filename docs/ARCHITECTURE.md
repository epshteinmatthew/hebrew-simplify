# How `hebrew-simplify` Works

This document explains how the codebase is structured across the offline serving runtime, safety validation ladder, browser extension, and GPU training pipelines. Terminology (`lemma`, `prefix`, `construct chain`, `LaBSE`, etc.) is defined in [docs/GLOSSARY.md](GLOSSARY.md).

---

## High-Level System Overview

`hebrew-simplify` separates **generation** (rewriting sentences with open-weight LLMs) from **verification** (checking grammar, facts, vocabulary difficulty, and meaning). Nothing reaches the learner unverified unless every guardrail permits relaxing a secondary check on the active rung.

```text
Input text / web page
  |
  v
[scripts/serve.py -> src/hebsimp/server.py]   (SQLite cache + SSE streaming + Web UI)
  |
  +-- Word click / lookup (mode="word")
  |     -> CircumlocutionModel.circumlocute_word()   (DictaLM-2.0-7B GGUF)
  |
  +-- Sentence simplification (Pass 1 vs Pass 2+)
        |
        +-- Pass 1 (level A1/A2/B1/B2/C1):
        |     If model_meta.json lists the level (a1–b2 for distilled 1.7B GGUF):
        |       -> Fast grammar ladder via DictaLM-3.0-1.7B GGUF
        |          (target rung -> relaxed distilled profile on A1/A2 -> DictaBERT fallback)
        |     Otherwise (legacy model without level support on A1/A2/beginner):
        |       -> 7B circumlocution unpack + 1.7B smooth
        |
        +-- Pass 2+ ("Simplify again"):
              -> CircumlocutionModel.circumlocute_sentence() (DictaLM-2.0-7B GGUF)
                 unpacks compressed clauses, then greedy 1.7B lightly smooths Hebrew grammar
```

---

## 1. Proficiency Rungs & Validation (`config.py`, `validator.py`, `whitelist.py`)

Vocabulary and length targets are organized into graded levels defined in `src/hebsimp/config.py` and `src/hebsimp/validator.py`:

| Level | Lemma Whitelist | Max Words / Sentence | Max Sentences | Max Length Ratio | Min LaBSE Sim | Max SubCl / Smix / Pass |
|---|---:|---:|---:|---:|---:|---|
| `a1` | 1,000 | 12 | 5 | 2.20 | 0.75 | 1 / 2 / 0 (no clitics/lit) |
| `a2` | 2,000 | 16 | 4 | 1.90 | 0.77 | 2 / 3 / 1 (no lit) |
| `b1` | 4,000 | 20 | 3 | 1.40 | 0.78 | 3 / 3 / - (train: 2 / 3 / no lit) |
| `b2` | 7,500 | 30 | 3 | 1.30 | 0.80 | 3 / 4 / - |
| `c1` | 12,000 | 40 | 3 | 1.30 | 0.85 | uncapped |

- **Blended Learner Whitelist (`src/hebsimp/whitelist.py`, `scripts/build_blended_whitelist.py`):** `data/lemma_counts.tsv` and `data/whitelist.txt` blend spoken OpenSubtitles (`0.55`), Hebrew news (`0.25`), and Wikipedia (`0.20`) Zipf-log frequencies so everyday words anchor `A1`/`A2` rather than encyclopedic trivia.
- **UD Syntax, Passives & Register (`src/hebsimp/syntax.py`):** Per-sentence analysis (split at terminal punctuation to avoid cross-period `parataxis` inflation) tracks subordinate clauses, `compound:smixut`, passives (`csubj:pass`, `nsubj:pass`, and `"על ידי"` phrases), noun/verb bound clitics (`has_suffix`), and formal literary function words (`אך`, `אולם`, `אשר`, `הללו`, `טרם`, `על מנת`, etc.). Violations emit `TOO_COMPLEX_SYNTAX` or `REGISTER_TOO_FORMAL`, and `simplicity_rank_key()` prefers flatter, active, plain-register candidates.
- `a1` and `a2` set `min_noun_retention = 0.0` so noun-to-verb/clause circumlocution passes cleanly; `b1`, `b2`, and `c1` require `0.60`, `0.70`, and `0.75` noun retention respectively. (Legacy `"n1"` values remain aliased to `"c1"` internally.)
- When Pass 1 serves `a1` or `a2` with a student model declaring those levels in `model_meta.json`, `SimplifierService` appends a `distilled_relax` profile (`max_words=28`, `max_sentences=5`, `max_length_ratio=2.20`, `min_similarity=0.77`, `min_noun_retention=0.0`, `forbid_new_pronouns=True`, `forbid_tense_shift=True`, `max_subclauses_per_sent=2`/`3`).
- Legacy cascade rungs (`strict`, `beginner` 2,500 / 15w, `intermediate` 5,000 / 20w, `light` 5,000 / 35w) are also kept in `validator.py` for CLI cascade compatibility (`--rungs`).

### How `validator.py` Checks Every Candidate (`check_pair`)

1. **Morphology, UD Syntax & NER (`src/hebsimp/analyzer.py`):** Runs `dicta-il/dictabert-joint` to segment prefixes (`ב/ה/ו/ל/מ/ש`) and extract lemmas, POS tags, inflectional features (`Gender`, `Number`, `Tense`, `Person`), Universal Dependencies syntax (`dep_func`, `dep_head_idx`), and NER entities (`ner_entities`) in one pass.
2. **Vocabulary & Length:** Rejects sentences exceeding the level's `max_words_per_sentence`, `max_sentences`, or `max_length_ratio`, or containing off-whitelist `NOUN`/`VERB`/`ADJ`/`ADV` lemmas (proper nouns exempt).
3. **Anti-Omission & Anti-Corruption Guards:**
   - **Names (`NAME_MISSING`):** Proper nouns (`PROPN`) must stay present (with month-name exemptions loaded from `tests/fixtures/hebrew_month_names.txt`, and known legal/institutional descriptors like court titles handled in `check_names_kept`).
   - **Numbers (`NUMBER_MISSING`):** Digits and numeric tokens must survive intact.
   - **Pronoun Drift (`NEW_PRONOUN`):** Prevents introducing ambiguous pronouns not grounded in the source.
   - **Tense & Noun Retention (`TENSE_CHANGED`, `NOUN_DROPPED`):** Ensures verb tenses match and content nouns aren't silently discarded (with optional `min_noun_retention` loosening when circumlocuting).
   - **Corrupted Verbs (`CORRUPTED_VERB`):** `contains_unknown_verb()` catches hallucinated/malformed verbal stems (`lemma == "[BLANK]"` / `None`).
4. **Meaning Preservation (`MEANING_DRIFT`):** Computes cosine similarity with `sentence-transformers/LaBSE` (typically `>= 0.75–0.80` depending on profile).
5. **Tier 0 Structural Factuality (`src/hebsimp/factuality.py`):** Zero-cost structural checks over UD arcs + morphology for dropped/flipped attributions (`ATTRIBUTION_ERROR`), negation/privative mismatches (`NEGATION_MISMATCH`), dropped conditionals & causal shifts (`CAUSAL_OR_CONDITIONAL_ERROR`), modal escalation (`MODALITY_CHANGED`), quantifier scope shifts (`QUANTIFIER_CHANGED`), temporal/comparative reversals (`TEMPORAL_OR_COMPARATIVE_ERROR`), and `nsubj`/`obj` swaps (`ROLE_SWAPPED`).
6. **Tier 1 NLI (`src/hebsimp/nli.py`):** When a fine-tuned NLI model is present at `models/factuality_nli/` (auto-detected by `default_nli_model()`), it replaces the off-the-shelf `ronke21/hebnli-neodictabert` baseline. The verifier scores the **whole cleaned output** as a single hypothesis against the original (not decomposed per-sentence), preserving cross-sentence anaphora and avoiding false rejections on multi-sentence A1/A2 rewrites. Fires `NLI_CONTRADICTION` / `UNSUPPORTED_CLAIM` when triggered (`run_nli="on_alert"` or `"always"`), with optional `prev_context` from adjacent sentences. `simplify_many` threads NLI through `choose_output` with per-call memoization so repeated candidate checks don't re-run inference.
   - **Benchmarks (held-out test, CPU):** F1 = 0.929, Precision = 0.956, Recall = 0.903, FRR = 0.065, ROC-AUC = 0.937, 80 ms/pair. End-to-end NLI overhead: ~128 ms/pair (9% wall-clock increase).
   - **Training:** `scripts/train_factuality_verifier.py` fine-tunes `ronke21/hebnli-neodictabert` (0.4B NeoBERT) on domain-specific Hebrew news NLI examples (7,080 train / 306 dev, 3 epochs). `scripts/eval_factuality.py` evaluates on the held-out factuality benchmark.

---

## 2. Decision Ladder & Safe Fallback (`simplifier.py`, `substitutor.py`)

`src/hebsimp/simplifier.py` walks each sentence down a deterministic 5-rung ladder:

1. `ALREADY_SIMPLE`: Input already passes the active profile -> return unchanged.
2. `MODEL`: Generator candidates are analyzed, scored by LaBSE similarity, and checked against `--rungs` from strictest to lightest; simplest passing rewrite wins (`simplicity_rank_key` prefers fewer hard words, lower lemma rank, shorter sentences).
3. `FALLBACK`: If no full rewrite passes, `substitutor.py` masks each off-list content word (rarest first) and queries `dicta-il/dictabert` for same-POS, same-prefix, agreement-matching, in-whitelist replacements verified by LaBSE.
4. `PARTIAL`: Fallback swapped some hard words even if others remain.
5. `UNCHANGED`: No safe change found -> keep original and report `remaining_hard_words`.

---

## 3. Local Models, Prompts & Routing (`local_llm_generator.py`, `circumlocution.py`)

### Pass 1 Generator (`src/hebsimp/local_llm_generator.py`)

`LlamaCppGenerator` wraps `llama-cpp-python` (with greedy decoding by default, `n_ctx=1024`, and auto-detected `n_gpu_layers` via `resolve_gpu_layers()`) and inspects `models/news_student/model_meta.json`:
- If the active GGUF advertises `levels` (such as `["a1", "a2", "b1", "b2"]`), requests for those levels are automatically formatted with the student SFT prompt (`<level>...</level>\n<sentence>...</sentence>`) so `A1`/`A2`/`B1`/`B2` route directly through the fast distilled `DictaLM-3.0-1.7B` GGUF (`~1.1 GB`).
- Higher/generic levels (`c1`, `light`, etc.) fall back via `resolve_prompt_level()` cleanly, and Hebrew maqaf dashes (`־`) are normalized so multi-word compounds aren't collapsed unpredictably.
- For scaled GPU serving, `RemoteLLMGenerator` speaks the same protocol against an OpenAI-compatible `--llm-url` server (`vLLM` or `llama-server`).

### Circumlocution Engine (`src/hebsimp/circumlocution.py`)

`CircumlocutionModel` loads `DictaLM-2.0-Instruct` (`Q4_K_M` GGUF, with auto `n_gpu_layers` offload) lazily on demand—or connects to a remote endpoint via `RemoteCircumlocutionModel` (`--circ-url`)—for two jobs:
- **1-Word Lookup (`circumlocute_word`):** Given a clicked word plus its surrounding sentence (`WORD_EXPLAIN_PROMPT`, capped at 48 tokens), generates a short plain-Hebrew explanation. `parse_word_circumlocution()` and `_echoes_target()` strip dictionary preamble/quotes (`פירושו`, unmatched quotes), reject geographic confusion or 3-letter consonantal root echoes (`התחייבנו` -> rejected if it echoes ח-י-ב forms -> retried with root avoidance -> produces `לקחנו על עצמנו`), and normalize output for inline or parenthetical display.
- **Sentence Unpacking (`circumlocute_sentence`):** Uses `SENTENCE_UNPACK_PROMPT` (`temperature=0.0`) to break compressed legal/news syntax and abstract nominalizations into clear clauses while keeping `min_noun_retention=0.0` so noun-to-verb paraphrases are accepted when LaBSE similarity and facts hold.

---

## 4. HTTP/SSE Server, GPU Offload & Web Demo (`scripts/serve.py`, `src/hebsimp/server.py`)

`scripts/serve.py` starts `ThreadingHTTPServer` (`daemon_threads = True`, `request_queue_size = 64`), warms `dictabert-joint` + `LaBSE` + the factuality NLI model (when present) in a background thread at boot (so `/health` flips `ready: true`), and sets `HF_HUB_OFFLINE=1` unless `--online` is passed:

- **Endpoints:**
  - `GET /` — Serves `DEMO_HTML` (plain black-on-white RTL demo with level selector `A1–C1`, **Show changes** inline word diff view `.diff-del` / `.diff-add`, **Simplify again** button for Pass 2+, and **Why** breakdown panel).
  - `GET /health` — Reports `status`, `ready`, `generator`, `device` (`cuda`/`cpu`/`mps`), `gpu_offload`, `circumlocution_available`, and `auth_required`.
  - `POST /simplify` and `POST /simplify/stream` — Accepts `{text | texts, level, pass, always_simplify}` for sentence simplification or `{mode: "word", word, context, level, style}` for 1-word circumlocution (optionally guarded by `HEBSIMP_API_KEY` / `--api-key`). `/simplify/stream` streams Server-Sent Events (`text/event-stream`) per sentence so long articles render progressively.
- **Server-side Caching & Pass Handling (`SimplifierService`):**
  - `SentenceCache` persists results in `data/serve_cache.sqlite`.
  - Pass 1 runs `_run_grammar_fast` (trying the strict target profile, then `distilled_relax`, then safe word substitution).
  - Pass 2+ runs `_unpack_and_smooth` (`7B` circumlocution unpacking followed by lightweight grammar smoothing).

---

## 5. Browser Extension (`extension/`)

A single Manifest V3 codebase compatible with Chrome/Edge (`service_worker`) and Firefox (`scripts` background page):
- `extension/manifest.json` — Requests `activeTab`, `storage`, `contextMenus`, `scripting`, `127.0.0.1:8000` / `localhost:8000`, and `optional_host_permissions` (`http://*/*`, `https://*/*`) so users can point it at a production HTTPS deployment.
- `extension/popup.html` & `extension/popup.js` — Level picker (`a1`..`c1`), word explanation display mode (`inline` vs `parenthesis`), optional custom **Server URL** and **API key**, and trigger for page simplification or Pass 2+.
- `extension/background.js` — Coordinates page chunk requests over `/simplify/stream` and right-click / lookup requests (`mode: "word"`).
- `extension/content.js` — Extracts Hebrew text nodes from the active DOM, streams simplified replacements back cleanly into place with a live progress bar, and supports reversible word annotations/tooltips.

---

## 6. Data Collection, Distillation & Training Pipelines (`scripts/`)

The repository contains two complete training tracks.

### Track 2 & Track 3 (Active): Open-Weight Multitask News + Circumlocution Distillation

Produces the unified `A1–C1` `simplify` + `unpack` + `word` student (`models/news_student/hebsimp-news-q4_k_m.gguf` + `model_meta.json`):

1. `scripts/news_1_collect.py` (`src/hebsimp/news_pipeline.py`) — Mixes Hebrew news (`biunlp/HeSum`, `imvladikon/hebrew_news`, optional `.txt`/`.md` files in `data/news_raw/`) with Wikipedia sentences, storing preceding-sentence context (`prev_context`) in `data/news_sources.jsonl`.
2. `scripts/circ_1_collect.py` (`src/hebsimp/circ_pipeline.py`) — Runs locally on CPU using `data/analyzer_cache.jsonl`, blended `data/lemma_counts.tsv`, and Hebrew Wiktionary (`hewiktionary-latest-pages-articles.xml.bz2` -> `data/wiktionary_he.jsonl`) to select `news_c1_sources.jsonl`, `circ_unpack_sources.jsonl`, and `circ_word_sources.jsonl`.
3. **GPU Teacher Generation:** `scripts/news_2_generate.py` (`a1–b2` `simplify`) and `scripts/circ_2_generate.py --task all` (`c1`, `unpack`, `word` across `a1–c1`) run against an open-weight teacher (e.g., `Gemma-3-27B-it` via `--teacher-url` `llama-server` or `DictaLM-3.0-12B`) using `prompts/news_system.md`, `prompts/circ_unpack_system.md`, and `prompts/circ_word_system.md`.
4. **CEFR Filtering & Merge:** `scripts/news_3_filter.py --nli` and `scripts/circ_3_filter.py --nli --force` apply `training_filter_profiles()`, `circumlocution_profile()`, `check_word_circumlocution()`, UD syntax/register limits, and Tier 1 NLI to write `data/multitask_{train,dev,test}.jsonl`.
5. **GPU LoRA Training & GGUF Export:** `scripts/news_4_train_student.py --multitask --max-per-bucket 1000 --export-gguf /opt/llama.cpp` fine-tunes `dicta-il/DictaLM-3.0-1.7B-Instruct`, merges weights, quantizes `Q4_K_M`, and writes `models/news_student/model_meta.json`.

### Track 1 (Earlier): Claude API -> mT5 Seq2Seq Pipeline

Preserved for evaluation comparisons (`reports/`):
- `scripts/00_measure_speed.py` – `scripts/05_filter_pairs.py`: Build `data/whitelist.txt` from Hebrew Wikipedia, collect length-bucketed Wikipedia sentences, run Claude pilot/batch generation (`src/hebsimp/claude_client.py`, `batch_runner.py`, `budget.py`), filter pairs, and generate `data/DATASET.md`.
- `scripts/pack_for_gpu.py`, `scripts/gpu_1_check.py` – `scripts/gpu_5_evaluate.py`, `scripts/pack_results.py`, `scripts/summarize_results.py`: Fine-tune `google/mt5-base` (`src/hebsimp/seq2seq_generator.py`, `training.py`), pick checkpoints by validator pass rate (`models/best/CHOSEN.md`), evaluate systems (`src/hebsimp/systems.py`, `evaluation.py`), and render `reports/SUMMARY.md`.
- `scripts/rehearse.py`: Runs `--rehearsal` end-to-end with deterministic fakes (`src/hebsimp/fakes.py`) in `rehearsal/` without network, API credits, or GPU.

---

## 7. Production Deployment

The full stack (`DictaLM-3.0-1.7B` Q4 `1.1 GB` + `DictaLM-2.0-7B` Q4 `4.1 GB` + `dictabert-joint` + `LaBSE` + optional `factuality_nli` `1.4 GB`) fits comfortably in **12–16 GB VRAM** (or **~14–18 GB** with the NLI verifier; e.g., NVIDIA L4 `24 GB`, T4 `16 GB`, or RTX 4090 `24 GB`):

1. **Single-node GPU container (`Dockerfile`):**
   - `docker build --build-arg USE_GPU=1 -t hebsimp-prod .`
   - Mount `models/` and a persistent `data/` volume for `serve_cache.sqlite`, set `HEBSIMP_API_KEY`, and run behind Caddy/Nginx with HTTPS and SSE proxy buffering disabled (`proxy_buffering off;` / `X-Accel-Buffering: no`) so `/simplify/stream` streams live.
2. **Split API + Continuous-Batching GPU Sidecars (higher concurrency):**
   - Run `llama-server` or `vLLM` on GPU for the `1.7B` student (`--port 8081`) and `7B` circumlocution (`--port 8082`), then point `scripts/serve.py` at them with `--llm-url http://127.0.0.1:8081/v1 --circ-url http://127.0.0.1:8082/v1 --host 0.0.0.0 --port 8000 --api-key "$HEBSIMP_API_KEY"`.

---

## Repository Directory Map

- `src/hebsimp/` — Core library modules (`analyzer.py`, `validator.py`, `simplifier.py`, `substitutor.py`, `local_llm_generator.py`, `circumlocution.py`, `server.py`, `factuality.py`, `nli.py`, `news_pipeline.py`, `config.py`, plus Track 1 dataset/seq2seq/eval helpers).
- `scripts/` — Runnable CLI entrypoints (`serve.py`, `simplify.py`, `news_1..4*.py`, `train_factuality_verifier.py`, `eval_factuality.py`, `00..05*.py`, `gpu_1..5*.py`, `rehearse.py`).
- `extension/` — Cross-browser Manifest V3 extension.
- `prompts/` — System prompts read directly at runtime/generation (`news_system.md`, `system.md`, `fewshot_candidates.md`).
- `tests/` & `tests/fixtures/` — Fast unit test suite (`pytest -m "not slow"` default) + slow HF model integration tests + Hebrew abbreviation/month-name fixtures.
- `docs/` — Documentation (`ARCHITECTURE.md`, `GLOSSARY.md`, `analyzer_raw_example.json`).
- `reports/` — Generated filter and evaluation Markdown/CSV reports written by scripts.
- `models/` & `data/` — Gitignored local weights (`.gguf`, checkpoints) and datasets (`whitelist.txt`, `news_sources.jsonl`, `serve_cache.sqlite`).
