# Hebrew sentence simplifier: build plan

Build a tool that takes a Hebrew sentence and returns a version with
simpler vocabulary and grammar. It runs locally, gives the same output for
the same input, and guarantees the vocabulary level.

**Design (the "hybrid"):**

1. A **generator** proposes a simpler sentence. Two are built: a
   fine-tuned seq2seq model, and an off-the-shelf local Hebrew LLM for
   comparison.
2. A **validator** checks the proposal: only whitelisted vocabulary,
   short sentences, meaning kept.
3. If the proposal fails, a conservative **word-substitution fallback**
   runs instead.

**Who does what**

| Part | Who | What |
|---|---|---|
| **1. One-shot build** | Claude Code | **Everything that does not need a GPU**, in a single uninterrupted run: all the code, the full dataset (using Claude API credits, within a fixed budget), and a tested bundle ready for the GPU machine. |
| **2. GPU runbook** | Matthew | Trains and evaluates during a GPU session, using the finished code and dataset. |

---

# Part 1: One-shot build (instructions for Claude Code)

## How to run this build

**Budget: at most $90 of Claude API credits in total**
(`MAX_TOTAL_SPEND_USD` in `config.py`). Never exceed it. Matthew may
change this number before you start.

**Before starting,** check that `.env` exists and contains
`ANTHROPIC_API_KEY`. If it does not: build and rehearse all the code,
skip every paid step, and say so in the first line of the build report.

- **Do everything in Part 1 in one go. Do not stop between sections and
  do not ask questions.** Matthew will not be available until you finish.
- **When something is unclear, choose the more conservative option,
  record it in `DECISIONS.md` (what, why, the alternative), and
  continue.**
- **Stop early only if** you are truly blocked (a required model cannot
  be downloaded; the analyzer gives no lemmas and the alternative in B1
  does not work), or a spending rule below says to stop paid work. In
  the second case, finish all the code, then write the report.
- **Run nothing from Part 2.** Those commands need a GPU.
- **Long jobs run in the background** (`nohup`, logging to `logs/`).
  Keep building while they run and check on them regularly. Every script
  is resumable, so restart any job that dies.
- Commit after each section with a message naming it. Run `ruff format`,
  `ruff check` and the fast tests before each commit.

### Order of work

1. Build **B0–B5**: everything the dataset needs.
2. Rehearse the data half with fakes:
   `uv run python scripts/rehearse.py --only data`. **Make no real API
   call until this passes.**
3. Do the data run, **D1–D6**, up to submitting the batches.
4. While the batches process, build **B6–B9**.
5. Finish the data run, **D7–D9**.
6. Run the full rehearsal (B9), including the fresh-clone run. Then do
   the real-data checks and build the bundle, **D10**.
7. Write the runbook and the build report, **B10**.

### Decisions you make on Matthew's behalf

No one will review intermediate results, so follow these rules and record
each outcome in `DECISIONS.md`.

- **Whitelist size:** `WHITELIST_SIZE` as configured. Do not tune it.
- **Thresholds:** keep every value in the appendix. Do not tune a
  threshold to make more pairs pass.
- **Few-shot examples:** you write them (D4).
- **Model and prompt variant:** from the pilot, take the combination with
  the highest validator pass rate. When two are within 3 percentage
  points, prefer the cheaper model, then the `plain` variant.
- **CPU time:** if `00_measure_speed.py` projects more than 4 hours for
  the whitelist, lower `WHITELIST_SAMPLE_SENTENCES` (not below 20,000).
  If it projects more than 6 hours for source collection, lower
  `SOURCES_PER_BUCKET` (not below 8,000).

### Spending rules

- Every paid call goes through code that records its actual cost in
  `data/spend_ledger.jsonl`. A paid script refuses to start when the
  ledger total plus its estimate would pass the budget.
- **At most two pilot rounds.**
- **Do not start the full generation if the best pilot pass rate is
  below 50% after the second round.** Stop paid work, finish the code,
  and report.
- **One full generation and one retry round.** Never resubmit a source
  that already has a result.
- **One top-up** of extra sources is allowed if fewer than
  `MIN_VALID_PAIRS` pass the filter and the budget allows (D8).

### Definition of done

1. Fast tests pass. Slow tests pass, or each failure is explained in the
   build report.
2. `uv run python scripts/rehearse.py` runs the whole pipeline end to end
   without error, here and from a fresh clone.
3. The dataset exists (`data/pairs_{train,dev,test}.jsonl`,
   `data/DATASET.md`), or the build report explains exactly why not.
4. `gpu_bundle.tar.gz` is built.
5. `RUNBOOK.md` exists and every command in it has been run in rehearsal
   mode.
6. `reports/BUILD_REPORT.md` is written.

## Ground rules

### Code readability comes first

Matthew will read and maintain this code. When readability and cleverness
or brevity conflict, readability wins.

- **Small functions that do one thing.** Aim for 30 lines or fewer. The
  name says what the function returns or does (`count_content_lemmas`,
  not `process`).
- **Type hints on every function.** Records are frozen `@dataclass`es
  (`SourceSentence`, `Token`, `ValidationResult`), not loose dicts or
  tuples.
- **No clever one-liners.** No nested comprehensions, no chained
  ternaries, no walrus tricks. If a loop has a condition and a side
  effect, write the loop.
- **Every tunable number lives in `config.py`** as a named constant with
  a comment giving its unit and why it has that value. No magic numbers
  elsewhere.
- **Docstrings explain why, not what.** Each module starts with a short
  docstring saying what it is for, with one example input and output.
- **Assume the reader knows no linguistics.** Define each term (lemma,
  content word, construct chain, prefix) once in `docs/GLOSSARY.md` and
  link to it from the module that uses it.
- **Keep Hebrew out of code lines.** Mixed right-to-left and
  left-to-right text is unreadable in most editors. Put Hebrew examples
  in fixture files under `tests/fixtures/`, or alone on their own comment
  line.
- **Scripts are thin.** A script parses arguments, calls functions in
  `src/hebsimp/`, and prints a summary. All logic is in the library,
  where it is testable.
- **Error messages say what to do next**, e.g. "data/whitelist.txt not
  found. Run scripts/01_build_whitelist.py first."

### Scripts must stand on their own

Matthew runs the GPU scripts himself, later, without you, and may rerun
any other script. So:

- **Every script writes its own review report** to `reports/` (and prints
  the path), with the numbers and samples a person needs to judge the
  step. The sections below say what each report must contain.
- **Every script has `--help`** that explains its arguments in plain
  language, and prints an estimated run time before long work starts.
- **Every script has `--rehearsal`**: the real code path on tiny inputs,
  reading and writing under `rehearsal/` instead of `data/`, `models/`
  and `reports/`, finishing on CPU in minutes. Rehearsal mode swaps in
  the fakes described in B9. Sizes for both modes live in `config.py` as
  two presets, `FULL` and `REHEARSAL`.
- **Idempotent and resumable.** Never overwrite an existing output unless
  `--force` is passed. Write to a temp file, then rename. Long scripts
  save progress and continue where they stopped.
- **Paid scripts ask for a typed `yes`** unless `--yes` is passed. You
  pass `--yes`; the budget check is the guard.
- **Device is auto-detected** (`cuda`, `mps`, `cpu`) in one helper.

### Safety and reproducibility

- **Random seed is 42** everywhere, set through one helper.
- **No sampling in any model call** (`do_sample=False`, greedy or beam
  search). This is what makes the tool repeatable.
- **Cache every analysis.** The analyzer and the similarity model store
  results on disk, keyed by a hash of the text and the model revision. A
  sentence is never analyzed twice across steps.
- **API key handling.** Read the key from `.env` with
  `dotenv_values(".env")` and pass it explicitly to
  `anthropic.Anthropic(api_key=...)`. Never read or write
  `ANTHROPIC_API_KEY` in `os.environ`: Claude Code switches to billing
  that key for its own usage when it is exported. `.env`, `data/`,
  `models/` and `rehearsal/` go in `.gitignore`. Provide `.env.example`.
- **Pin model revisions.** Load every Hugging Face model with an explicit
  `revision=<commit hash>` stored in `config.py`. Models needing
  `trust_remote_code=True` run remote code, so the pin also fixes which
  code runs.
- **Save every CSV as `utf-8-sig`**, so Hebrew displays correctly in
  Excel and Google Sheets.

### Resolve these yourself during the build

These points were not confirmed when this plan was written. Check each
one, act on what you find, and record the answer in the build report.

| # | Point to check | Section |
|---|---|---|
| 1 | Exact output structure of `dicta-il/dictabert-joint` | B1 |
| 2 | `dicta-il/dictabert` is the masked-language-model version and works with `fill-mask` | B6 |
| 3 | Name, size, license, login requirement and memory needs of the newest instruct-tuned DictaLM model under the `dicta-il` organization on Hugging Face (read the model card; do not download the model) | B6 |
| 4 | Current Claude model ids (the plan assumes `claude-sonnet-5-5` and `claude-opus-5-5`), and whether they accept `temperature=0`. Read the docs, then confirm with the first real call in D5 | B4, D5 |
| 5 | Minimum prompt length for prompt caching on those models, and the syntax for the 1-hour cache lifetime. Read the docs, then confirm from the usage fields in D6 | B4, D6 |
| 6 | The `sari` metric in the `evaluate` library handles Hebrew text sensibly | B8 |

One point cannot be checked without a GPU: mT5 is known to give NaN
losses under `fp16`. The code avoids `fp16` (B7) and the GPU sanity run
(G3) confirms it.

### Repository layout

```
hebrew-simplify/
  PLAN_FINAL.md
  RUNBOOK.md                  # Part 2 of this file, with verified commands
  DECISIONS.md                # choices you made without asking
  README.md
  pyproject.toml, uv.lock
  .env.example
  docs/GLOSSARY.md
  docs/analyzer_raw_example.json
  prompts/
    system.md
    fewshot.jsonl             # the ~10 example pairs you write in D4
    fewshot_candidates.md     # drafts you rejected, kept for reference
  src/hebsimp/
    config.py                 # every tunable constant, FULL and REHEARSAL
    device.py                 # device detection, seeding
    records.py                # dataclasses shared across steps
    jsonl_io.py               # read/write JSONL, atomic writes
    hebrew_text.py            # sentence splitting, cleaning, normalizing
    analyzer.py               # wrapper around DictaBERT, with disk cache
    whitelist.py              # build and load the lemma whitelist
    validator.py              # is a simplification acceptable?
    sources.py                # collect source sentences, assign splits
    prompt.py                 # system prompt and user message
    claude_client.py          # key loading, one synchronous call
    batch_runner.py           # Message Batches
    pair_filter.py            # clean and filter generated pairs
    substitutor.py            # fallback: replace hard words one at a time
    generators.py             # the Generator interface, fake generator
    seq2seq_generator.py      # the fine-tuned model
    local_llm_generator.py    # the off-the-shelf Hebrew LLM
    simplifier.py             # the hybrid ladder
    seq2seq_data.py           # pairs to model inputs
    training.py               # training loop setup
    evaluation.py             # metrics and system comparison
    fakes.py                  # fake Claude client and friends, for tests
  scripts/
    00_measure_speed.py
    01_build_whitelist.py
    02_collect_sources.py
    03_pilot.py
    04_generate.py
    05_filter_pairs.py
    simplify.py               # the command-line tool
    pack_for_gpu.py
    gpu_1_check.py
    gpu_2_train.py
    gpu_3_pick_checkpoint.py
    gpu_4_eval_fallback.py
    gpu_5_evaluate.py
    pack_results.py
    summarize_results.py
    rehearse.py               # runs everything above in rehearsal mode
  tests/fixtures/
  data/  models/  rehearsal/  logs/   # git-ignored
  reports/
```

---

## B0. Project setup

1. Create the layout. Use `uv` with Python 3.11. Dependencies: `torch`,
   `transformers`, `accelerate`, `sentencepiece`, `protobuf`, `datasets`,
   `sentence-transformers`, `evaluate`, `sacrebleu`, `anthropic`,
   `python-dotenv`, `tqdm`, `pytest`, `ruff`. Commit `uv.lock`; the GPU
   machine installs from it.
2. Write `config.py` (constants from the appendix, with `FULL` and
   `REHEARSAL` size presets), `device.py`, `records.py`, and `jsonl_io.py`
   (`read_jsonl`, `write_jsonl_atomic`, `append_jsonl`) with tests.
3. Register a `slow` pytest marker. `uv run pytest` runs fast tests only;
   `uv run pytest -m slow` runs the ones that load real models.

## B1. Analyzer and text utilities

### Speed script (`scripts/00_measure_speed.py`)

- Load `dicta-il/dictabert-joint` (tokenizer and model, with
  `trust_remote_code=True`). Read its model card for the current way to
  call it.
- Run it on the 3 sentences in `tests/fixtures/smoke_sentences.txt` and
  save the **raw, unmodified** output to
  `docs/analyzer_raw_example.json`.
- Time the analyzer and `sentence-transformers/LaBSE` on 200 sentences
  each. Print sentences per second and a projection table for the
  full-size runs of scripts 01, 02 and 05, using the `FULL` sizes.
- Write `reports/speed.md`.

Run this script now. If the model gives no lemmas, try
`dicta-il/dictabert-lex` for lemmas alongside it; record the choice in
`DECISIONS.md`. Record the model commit hashes in `config.py`.

### Analyzer wrapper (`analyzer.py`)

- Write it against `docs/analyzer_raw_example.json`, not from memory.
- `analyze(sentences: list[str]) -> list[AnalyzedSentence]`, where
  `AnalyzedSentence` holds a list of `Token(surface, lemma, pos,
  is_proper_noun, prefixes, features)`.
- Batch internally (`ANALYZER_BATCH_SIZE`), show a progress bar, use the
  disk cache.
- A token whose lemma is missing or a placeholder gets `lemma=None`.
  Callers must handle `None` explicitly.
- The rest of the code must never touch the raw model output. This
  wrapper is the only place that knows its structure.

### Text utilities (`hebrew_text.py`)

- `split_sentences(paragraph) -> list[str]`: split on `.`, `!`, `?`
  followed by whitespace. Do not split inside decimal numbers or after
  common Hebrew abbreviations. Keep the abbreviation list in a fixture
  file.
- `count_words(sentence) -> int`: whitespace-separated words.
- `hebrew_letter_ratio(text) -> float`: Hebrew letters divided by all
  letters.
- `normalize_for_dedup(text) -> str`: remove niqqud (vowel marks),
  punctuation and extra whitespace.
- `is_clean_sentence(sentence) -> bool`: true when the sentence has
  `SOURCE_MIN_WORDS`–`SOURCE_MAX_WORDS` words, at least
  `MIN_HEBREW_LETTER_RATIO` Hebrew letters, ends with terminal
  punctuation, and has none of the markup characters `= | { } [ ] < >`.
- Unit-test each function with fixtures.

## B2. Whitelist and validator

**Data source:** Hebrew Wikipedia from Hugging Face: dataset
`wikimedia/wikipedia`, config `20231101.he` (about 334k articles, fields
`id`, `url`, `title`, `text`). Use streaming so the whole dump is not
downloaded first.

### Whitelist (`whitelist.py`, `scripts/01_build_whitelist.py`)

1. Stream Wikipedia articles in a seeded shuffled order. Split into
   sentences, keep those passing `is_clean_sentence`, until you have
   `WHITELIST_SAMPLE_SENTENCES`.
2. Analyze them. Count lemmas of **content words** only: part of speech
   is noun, verb, adjective or adverb.
3. Skip tokens that are proper nouns, have `lemma=None`, contain
   non-Hebrew characters, or are a single letter.
4. Write `data/lemma_counts.tsv` (rank, lemma, count), sorted by count.
5. Write `data/whitelist.txt`: the top `WHITELIST_SIZE` lemmas, one per
   line. A `--size` argument rebuilds the whitelist from the saved counts
   without re-analyzing.
6. Write `reports/whitelist_review.md`: ranks 1–50; the 50 ranks on each
   side of the cutoff; the share of content-word tokens the whitelist
   covers; 20 random sentences with their off-list lemmas; the share of
   sampled sentences that need simplifying.

Function words (prepositions, pronouns, conjunctions) are never checked
against the whitelist, so they do not need to be on it.

### Validator (`validator.py`)

Public functions:

- `needs_simplifying(source: AnalyzedSentence) -> bool`: true when the
  sentence has at least one off-whitelist content lemma or is longer than
  `SIMPLE_MAX_WORDS_PER_SENTENCE`.
- `validate(source_text, output_text) -> ValidationResult`, with
  `passed: bool`, `failures: list[Failure]` and `similarity: float`. A
  `Failure` has a `reason` (an enum) and a `detail` string.
- `validate_many(pairs)`: the same, batching the analyzer and embedding
  calls.

Each check is its own small function that returns a `Failure` or `None`.
`validate` runs all of them and collects every failure; it does not stop
at the first one, because the failure histogram is used to improve
prompts and rules.

| Check | Fails when |
|---|---|
| `OUTPUT_NOT_HEBREW` | Hebrew letter ratio of the output is below `MIN_HEBREW_LETTER_RATIO` |
| `UNCHANGED` | Output equals source after `normalize_for_dedup` |
| `OFF_LIST_LEMMA` | A content lemma in the output is not on the whitelist (proper nouns exempt). Detail lists the lemmas |
| `SENTENCE_TOO_LONG` | Any output sentence has more than `SIMPLE_MAX_WORDS_PER_SENTENCE` words |
| `TOO_MANY_SENTENCES` | Output has more than `SIMPLE_MAX_SENTENCES` sentences |
| `TOO_LONG_OVERALL` | Output word count exceeds `MAX_LENGTH_RATIO` × source word count |
| `NUMBER_MISSING` | A digit sequence in the source is absent from the output |
| `NAME_MISSING` | A proper-noun lemma in the source is absent from the output |
| `MEANING_DRIFT` | LaBSE cosine similarity (`sentence-transformers/LaBSE`) is below `MIN_SIMILARITY` |

Load the analyzer and LaBSE lazily and once.

### Tests

- **Logic tests** use a tiny fake analyzer (a dict from sentence to
  tokens), so they run in milliseconds and test each check in isolation.
- **Integration tests** (marked `slow`): write 20 Hebrew pairs in
  `tests/fixtures/validator_cases.jsonl`, each with the result you
  expect and a one-line English note saying why. They run against the
  real models and the real whitelist, so write the cases in D2, once
  that whitelist exists; until then the tests skip with a message. List the
  cases you are unsure of in the build report; Matthew may correct
  them later.

## B3. Source sentences

**Output record** (`data/sources.jsonl`):

```json
{"id": "he-000001", "article_id": "12345", "article_title": "...",
 "split": "train", "text": "...", "n_words": 17,
 "offlist_lemmas": ["...", "..."]}
```

`id` must match `^[a-zA-Z0-9_-]{1,64}$`, because it becomes the batch
`custom_id`.

**`sources.py`, `scripts/02_collect_sources.py`**

1. Stream Wikipedia in a seeded shuffled order, with a **different seed
   offset from the whitelist**, so the two samples are not the same
   sentences.
2. Cheap filters first, in this order:
   - `is_clean_sentence`
   - at most `MAX_SENTENCES_PER_ARTICLE` sentences per article, for topic
     variety
   - not a duplicate under `normalize_for_dedup`
3. Analyze the survivors in chunks. Keep a sentence only if
   `needs_simplifying` is true.
4. Assign each kept sentence to a length bucket (`LENGTH_BUCKETS`: 8–15,
   16–25, 26–40 words). Stop when every bucket has `SOURCES_PER_BUCKET`.
   Skip analysis for sentences whose bucket is already full.
5. If a bucket cannot be filled, **do not top it up from another
   bucket**. Write what you have and report the shortfall.
6. **Assign the split by article.** `split_for_article(article_id)` maps
   a stable hash of the id to train (90%), dev (5%) or test (5%). All
   sentences from one article share a split, and an article's split never
   changes if more data is added later.
7. An `--extend` mode adds new sources with new ids without touching
   existing ones.
8. Write `reports/sources_review.md` (funnel table of counts at each
   filter stage, counts per bucket and split, distinct articles, mean
   off-list lemmas per sentence) and `reports/sources_review.csv` (30
   random records, 10 per bucket).
9. Also write `data/gold_sources.csv`: 200 seeded test-split sources with
   an empty `simple` column, for Matthew's hand-written gold set.

**Tests:** no duplicate ids or normalized texts; no `article_id` in two
splits; the same seed gives the same first 100 ids (with a fake article
stream).

## B4. Claude data generation

Tests for this section use `fakes.py` and make no API calls. Real calls
happen only in the data run (section D).

### Prompt (`prompts/`, `prompt.py`)

1. Write `prompts/system.md` in English, with these rules:
   - Rewrite the Hebrew sentence in simple Hebrew for a learner.
   - Use common everyday words. Replace rare or literary words.
   - Short sentences. You may split one sentence into two.
   - Prefer past and present tense and active verbs.
   - Replace long construct chains with the `shel` form.
   - Keep every fact, name and number. Add nothing.
   - No niqqud. No explanations. Output only the simplified Hebrew.
2. The examples live in `prompts/fewshot.jsonl`
   (`{"source": ..., "simple": ...}`). You write them in D4, once the
   real whitelist exists. Scripts that need that file exit with a clear
   message when it is missing.
3. `build_system_prompt() -> str`: rules, then the examples.
4. `build_user_message(source, hard_words=None) -> str`: the sentence
   inside `<sentence>` tags; when `hard_words` is given, also those words
   inside `<hard_words>` tags, described as words to replace.
5. `clean_output(text) -> str`: strip whitespace and remove wrapping
   quotes or `<sentence>` tags. Nothing else. Never repair an output; the
   validator rejects bad ones.

### Client (`claude_client.py`)

- `load_api_key() -> str` reads `.env` as described in the ground rules,
  with a clear error if the file or key is missing.
- `simplify_once(client, model, system_prompt, user_message) ->
  GenerationResult` with fields `text`, `stop_reason`, `input_tokens`,
  `output_tokens`.
- Parameters: `max_tokens=GENERATION_MAX_TOKENS`; `temperature=0` only if
  the docs say the model accepts it (check item 4).
- Rely on the SDK's built-in retries. Do not write a retry loop.
- `record_spend(step, model, usage)` appends the actual cost of a call or
  batch to `data/spend_ledger.jsonl`; `total_spend()` sums it. Prices
  per model live in `config.py`, taken from the current pricing page.

### Pilot (`scripts/03_pilot.py`)

1. Sample `PILOT_SIZE` (200) **train-split** sources, stratified by
   bucket, seeded.
2. Two models (`PILOT_MODELS`) × two variants: `plain` (no hard words)
   and `with_hints` (hard words listed).
3. Print the call count and estimated cost, check the budget, and
   require typing `yes` (or `--yes`).
4. Run with a thread pool of 4. Save each result to
   `data/pilot_raw.jsonl` as it arrives; a rerun skips finished calls.
5. Treat any `stop_reason` other than `end_turn` as a failed generation.
6. Validate every output with `validate_many`.
7. Write `reports/pilot_review.csv`: one row per source, with the source,
   the four outputs, and for each output the pass flag, failure reasons
   and similarity score.
8. Write `reports/pilot.md`, per combination: pass rate, failure-reason
   histogram, mean similarity, mean length ratio, mean tokens in and out,
   and projected cost for the full run at batch prices. Save the measured
   mean token counts for the full run's estimate.

### Full generation (`batch_runner.py`, `scripts/04_generate.py`)

**Facts about the Batches API** (from the docs, November 2026):

- 50% of standard prices.
- One batch holds at most 100,000 requests or 256 MB.
- Most batches finish within an hour; unfinished requests expire at 24
  hours.
- Results stay downloadable for 29 days after creation.
- Results come back in any order: match on `custom_id`, never position.
- Result types: `succeeded`, `errored`, `canceled`, `expired`. Only
  `succeeded` is billed.
- Requests are validated only when processed, so test the request shape
  with a normal Messages call first.

**Output record** (`data/raw_pairs.jsonl`):

```json
{"id": "he-000001", "source": "...", "output": "...", "model": "...",
 "stop_reason": "end_turn", "input_tokens": 0, "output_tokens": 0}
```

One script with subcommands. Each subcommand is one function. The model
and variant come from `--model` and `--variant` (required for
`freeze-prompt`, then read from the frozen record).

1. `freeze-prompt`: render the system prompt, save it with the model,
   variant and SHA-256 to `data/prompt_frozen.json`. Later subcommands
   refuse to run if the prompt files no longer match the hash.
2. `estimate`: print the request count and projected cost.
3. `check`: send **one** source through the normal Messages API with
   exactly the parameters the batch will use. Print the output and the
   usage fields.
4. `submit`:
   - Leave out any source whose text is used as a few-shot example.
   - Split the remaining sources into chunks of `BATCH_CHUNK_SIZE`.
   - Each request: `custom_id` = source id; `system` = one text block
     with the frozen prompt and `cache_control`; the user message for the
     frozen variant.
   - Print the estimate and require typing `yes` (or `--yes`). Abort if
     the estimate exceeds `--max-cost-usd` (required argument, no
     default) or the remaining budget.
   - After each successful `batches.create`, immediately append
     `{batch_id, source_ids, model, prompt_sha256, submitted_at}` to
     `data/batches.json`.
   - **Refuse to submit any source id already in `data/batches.json`.**
     This is what prevents paying twice after a crash or a rerun.
5. `status`: for each batch in the manifest, print `processing_status`
   and `request_counts`. No looping or sleeping.
6. `fetch`: for each ended batch, stream `batches.results(batch_id)`.
   - `succeeded` → append to `data/raw_pairs.jsonl`.
   - Anything else → append to `data/generation_failures.jsonl` with the
     result type and error type.
   - Skip ids already written, so `fetch` can be rerun.
   - Print counts per result type and the `stop_reason` histogram.
7. `retry`: build one new batch from failures that are `expired`, or
   `errored` with an error type other than `invalid_request_error`. One
   retry round only. Print the invalid requests for a human to look at.
8. `cost`: sum the usage fields in `raw_pairs.jsonl` and print the actual
   cost and the cache-read share of input tokens.

**Prompt caching:** cache hits in batches are best-effort. Use what you
learned in check item 5. If the frozen prompt is below the minimum
cacheable length, `freeze-prompt` prints a note saying caching will not
apply. The run must be correct with zero cache hits.

**Tests** (fake client, no network): chunking; the double-submit guard;
each result type lands in the right file; `fetch` twice writes nothing
new; after `fetch` and `retry` every source id is in exactly one of the
two output files.

## B5. Pair filter

**`pair_filter.py`, `scripts/05_filter_pairs.py`**

1. Clean each output with `clean_output`.
2. Reject pairs whose `stop_reason` is not `end_turn` or whose output is
   empty.
3. Validate the rest with `validate_many`.
4. Drop pairs whose normalized output already appeared.
5. Write passing pairs to `data/pairs_{train,dev,test}.jsonl` by their
   source's `split` (with similarity score), and the rest to
   `data/pairs_rejected.jsonl` (with every failure reason).
6. Write `reports/audit_sample.csv`: 300 random valid pairs with empty
   columns `meaning_ok`, `simple_ok`, `fluent_ok` for y/n.
   `--summarize-audit` reads the filled file and prints each error rate
   with a 95% confidence interval, and whether each is under
   `MAX_AUDIT_ERROR_RATE`.
7. Write `data/DATASET.md`: counts per split and per length bucket,
   generation model, prompt hash, whitelist size, every threshold used,
   the funnel from sources to valid pairs, and the rejection histogram.
   Counts are computed, not typed. If there are fewer than
   `MIN_VALID_PAIRS` (20,000), say how many more sources are needed at
   the observed pass rate.

**Tests:** every written pair passes `validate`; each pair sits in the
split of its source.

## B6. The simplifier

### Fallback (`substitutor.py`)

A simplifier that changes as little as possible: it replaces hard words
with easy ones and leaves everything else alone. It will miss a lot; that
is acceptable. It must almost never damage a sentence. Vocabulary only;
no grammar rules in this version.

For one sentence:

1. Analyze it. Collect the hard words: content words whose lemma is not
   on the whitelist and that are not proper nouns.
2. Order them rarest first, using `data/lemma_counts.tsv`.
3. For each hard word:
   1. Replace the whole word with the mask token and ask the masked
      language model for the top `SUBSTITUTE_TOP_K` candidates.
   2. Put each candidate into the sentence and analyze the new sentence.
   3. Keep a candidate only if **all** of these hold:
      - its lemma is on the whitelist and differs from the original lemma
      - same part of speech
      - same prefixes (the attached letters for "and", "the", "in", "to"
        and so on)
      - same gender, number, person and tense, where the original has
        them. This protects agreement with the words around it.
      - similarity between the new sentence and the **original** sentence
        is at least `MIN_SIMILARITY`
   4. Take the surviving candidate the language model ranked highest. If
      none survives, leave the word unchanged.
4. Return a `SubstitutionResult`: the new text and a list of
   `Change(position, old_word, new_word)`.

Code shape:

- One function per sub-step: `find_hard_words`, `propose_candidates`,
  `candidate_is_acceptable`, `substitute_hard_words`.
- `candidate_is_acceptable` returns a rejection reason, not a bare
  boolean, so rejected candidates can be counted by reason.
- Analyze all candidates for one word in a single analyzer call.
- State this known limit in the module docstring: a single mask can only
  produce words that are one vocabulary entry in the model, so some good
  replacements are unreachable.

### Generator interface (`generators.py`)

```python
class Generator(Protocol):
    name: str

    def generate_candidates(self, sentence: str) -> list[str]:
        """Proposed simplifications, best first. May be empty."""
```

Also provide `FakeGenerator` (returns canned outputs) for tests and
rehearsal. The simplifier knows only this interface.

### Seq2seq generator (`seq2seq_generator.py`)

- Loads a model directory (default `models/best/`).
- `generate_candidates` runs beam search with `NUM_BEAMS` and returns the
  top `NUM_CANDIDATES`, best first. No sampling. Model loaded once, in
  eval mode.

### Local LLM generator (`local_llm_generator.py`)

1. Using check item 3, put the model name and revision in `config.py`,
   and its size, license, login requirement and memory needs (full
   precision and 4-bit) in the build report.
2. `generate_candidates(sentence)` returns up to two candidates:
   - attempt 1: the plain user message;
   - attempt 2: the user message with `hard_words` set to the sentence's
     off-list lemmas.
3. Greedy decoding, `max_new_tokens=GENERATION_MAX_TOKENS`, the model's
   own chat template, then `clean_output`.
4. A `--llm-4bit` option for GPUs with less memory.

Do not download or run this model. Test prompt building and output
handling with a fake model object. It first meets the real model in G7.

### Decision ladder (`simplifier.py`)

`simplify(sentence, generator) -> SimplifyResult`

1. If `needs_simplifying` is false, return the sentence unchanged. Path:
   `ALREADY_SIMPLE`.
2. Ask the generator for candidates. Return the first one that passes the
   validator. Path: `MODEL`.
3. Otherwise run the fallback. If its output passes the validator, return
   it. Path: `FALLBACK`.
4. Otherwise, if the fallback changed at least one word, return its
   output marked as partly simplified. Path: `PARTIAL`. (Every change the
   fallback makes has already passed its own safety rules.)
5. Otherwise return the original. Path: `UNCHANGED`.

`SimplifyResult` fields: `text`, `path`, `remaining_hard_words`,
`failures` (why rejected candidates failed), `changes` (from the
fallback).

Write the ladder as five clearly separated blocks, each with a one-line
comment naming the rung. Someone reading it should see the policy without
opening any other file. Add `simplify_many(sentences, generator)` that
batches model and validator calls.

### Command-line tool (`scripts/simplify.py`)

- `--text "..."` simplifies one sentence and prints the result and path.
- `--input file.txt --output file.jsonl` handles one sentence per line.
- `--explain` also prints rejected candidates and their failure reasons.
- `--generator seq2seq | local_llm | none` (`none` = fallback only).

### Tests

- Fallback logic tests with a fake analyzer and fake candidate proposer:
  each acceptance rule rejects what it should; a word with no acceptable
  candidate is left unchanged; a sentence with no hard words comes back
  identical.
- Ladder tests with fake generator, fallback and validator: one test per
  rung.
- A determinism test (marked `slow`): the same 20 sentences twice through
  `--generator none`, identical results.

## B7. Training code

### Data (`seq2seq_data.py`)

- Input text = source sentence. Target text = simple sentence. No task
  prefix.
- `report_token_lengths()`: tokenize the training set with the model's
  tokenizer and report the 50th, 95th, 99th and maximum token lengths for
  sources and targets.
- Pairs longer than `MAX_SOURCE_TOKENS` or `MAX_TARGET_TOKENS` are
  dropped at load time, never truncated. The count dropped is printed and
  logged, with a warning if it exceeds 1%.

### Training (`training.py`, `scripts/gpu_2_train.py`)

- `Seq2SeqTrainer` on `SEQ2SEQ_MODEL_NAME` (`google/mt5-base`, pinned
  revision). Starting hyperparameters are in the appendix.
- Arguments: `--run-name`, `--data-dir`, `--output-dir`, `--sanity`,
  `--rehearsal`, `--resume`, `--max-epochs` (overrides `MAX_EPOCHS`).
- `--sanity`: train on 100 pairs for 50 epochs, then generate for those
  100 sources and print the final loss and how many targets were
  reproduced exactly. Exit with an error if the loss is NaN or above
  `SANITY_MAX_LOSS`.
- Full run: evaluate dev loss and save a checkpoint every epoch; keep all
  checkpoints; early stopping with `EARLY_STOPPING_PATIENCE`.
- Precision: `bf16` when the GPU supports it, otherwise full precision.
  Never `fp16`.
- **After the first 100 steps, print the projected total training time.**
- `--resume` continues from the last checkpoint after an interruption.
- Log to plain files under `models/<run_name>/` (no external tracking
  service). Save the full config, the token-length report and the git
  commit beside the model.
- Rehearsal mode uses `google/mt5-small`, 20 pairs and 2 steps.

### Checkpoint selection (`scripts/gpu_3_pick_checkpoint.py`)

Lowest loss is not the goal; passing the validator is. For each saved
checkpoint, generate the top beam for `CHECKPOINT_EVAL_SIZE` (500) dev
sources and score validator pass rate, mean similarity and share
unchanged. Pick the highest pass rate, breaking ties by similarity. Copy
it to `models/best/` and write `models/best/CHOSEN.md` with the full
table and the reason.

## B8. Evaluation code

### Fallback evaluation (`scripts/gpu_4_eval_fallback.py`)

Run the fallback on 500 seeded dev sources. Write
`reports/fallback_eval.md` (share of hard words replaced, share of
sentences passing the validator, rejection-reason histogram, seconds per
sentence) and `reports/fallback_review.csv` (50 random before/after
pairs).

### System comparison (`evaluation.py`, `scripts/gpu_5_evaluate.py`)

Arguments: `--systems ...`, `--report path`, `--rehearsal`.

| System | What it is |
|---|---|
| `copy` | Returns the source unchanged. The baseline every system must beat |
| `fallback_only` | The fallback alone |
| `seq2seq_only` | The trained model's top beam, no validator |
| `seq2seq_hybrid` | The ladder with the trained model |
| `llm_only` | The local LLM's first attempt, no validator |
| `llm_hybrid` | The ladder with the local LLM |
| `teacher` | The Claude outputs in `pairs_test.jsonl` (an upper reference) |

Data: dev sources, test sources, and the gold set: the rows of
`data/gold_sources.csv` whose `simple` column Matthew has filled in by
hand. Rows with an empty `simple` are ignored. If none are filled, skip
SARI and say so in the report's first line.

Metrics, each one function with a docstring saying what a high value
means, overall and per length bucket:

- validator pass rate
- mean similarity to the source
- share unchanged
- hard words remaining per sentence
- length ratio
- SARI against gold references
- path distribution (hybrid systems)
- seconds per sentence, model size on disk

Also:

- Save every system's raw outputs to `reports/outputs/<system>.jsonl`.
- `--rescore` recomputes all metrics from those saved outputs without
  loading any generator, so results can be re-scored on CPU later (for
  example after the gold set is written).
- Write a blind human rating sheet, `reports/human_rating.csv`: 60 test
  sources × the hybrid and fallback systems evaluated, rows shuffled,
  system names hidden behind codes, with empty columns `meaning_kept`,
  `simpler`, `fluent` (1–5), and the key in a separate file.
  `--summarize-ratings` prints mean scores per system once it is filled.

### Results summary (`scripts/summarize_results.py`)

Reads everything in `reports/` and writes `reports/SUMMARY.md`: one
side-by-side table of all evaluated systems, the path distribution of
each hybrid, 10 examples where the systems disagree, the human ratings if
filled, and the top three failure reasons of `seq2seq_hybrid` with
examples.

## B9. GPU hand-off scripts and the rehearsal

### Hand-off scripts

1. `scripts/gpu_1_check.py` prints, in plain language with PASS or FAIL
   per line:
   - GPU name and memory, and whether `bf16` is supported
   - that every required file in `data/` and `prompts/` exists, with row
     counts
   - that each Hugging Face model in `config.py` can be downloaded
     (naming any that need a login)
   - whether the local LLM fits in memory at full precision, needs
     `--llm-4bit`, or does not fit
   - free disk space against what checkpoints will need
2. `scripts/pack_for_gpu.py` writes `gpu_bundle.tar.gz` with only what
   the GPU session needs: `data/whitelist.txt`, `data/lemma_counts.tsv`,
   `data/sources.jsonl`, `data/pairs_*.jsonl`, `data/gold_sources.csv`
   and `prompts/`. It prints a warning if the human audit has not
   been summarized, and it never includes `.env`. Print the bundle size.
3. `scripts/pack_results.py` writes `results_bundle.tar.gz` with
   `models/best/`, `reports/` and the training logs, without the
   intermediate checkpoints.

### Fakes for rehearsal (`fakes.py`)

- **Fake Claude client and fake batch service.** Same method names and
  result shapes as the real SDK objects the code uses. The fake "teacher"
  produces its outputs by running the real fallback on each source, so
  some outputs pass the validator and some do not.
- **Fake local LLM.** Returns the fallback output too.
- Rehearsal training needs 20 pairs. If fewer than 20 pass the filter in
  rehearsal, top up from rejected pairs (rehearsal only, with a printed
  note).

### The rehearsal (`scripts/rehearse.py`)

Runs, in order, in rehearsal mode, stopping at the first failure:

```
00_measure_speed → 01_build_whitelist → 02_collect_sources → 03_pilot
→ 04_generate (freeze-prompt, estimate, check, submit, status, fetch,
retry, cost) → 05_filter_pairs → pack_for_gpu → gpu_1_check
→ gpu_2_train --sanity → gpu_2_train → gpu_3_pick_checkpoint
→ gpu_4_eval_fallback → gpu_5_evaluate (all systems) → pack_results
→ summarize_results → simplify (one sentence, each generator)
```

Rehearsal sizes (`REHEARSAL` preset): 2,000 whitelist sentences, 100
sources per bucket, pilot of 20, and a small placeholder few-shot file under
`rehearsal/` (rehearsal only).

Then repeat it from a **fresh clone in a temp directory** (`uv sync`,
unpack the rehearsal bundle, run the GPU-stage commands), to prove the
hand-off works on a machine that has only the repository and the bundle.

Fix whatever breaks and rerun until both pass.

`--only data` runs the steps up to and including `05_filter_pairs`, for
the check before any real API call.

## B10. Runbook and final report

1. Copy Part 2 of this file to `RUNBOOK.md`. Check every command against
   the scripts' real `--help` output and correct any that differ. Replace
   each "(fill in)" with a measured or documented value.
2. Write `README.md`: what the project is, a diagram of the pipeline in
   text, how to run the tests, and a pointer to `RUNBOOK.md`.
3. Write `reports/BUILD_REPORT.md`:
   - what was built, section by section, and test results
   - answers to the six "resolve these yourself" points
   - **total API spend**, by step, against the budget
   - the dataset: the funnel from sources to valid pairs, split sizes,
     the model and variant chosen and why, and the self-audit result
   - the few-shot pairs you wrote, as the first thing for Matthew to
     review
   - the rehearsal result, including the fresh-clone run
   - CPU speed measurements and projected run times for scripts 01, 02
     and 05 at full size
   - recommended minimum GPU memory and disk
   - **everything that has not been run against real models, real data
     sizes or the real API**, as an explicit list
   - the validator test cases you are unsure of
   - anything in `DECISIONS.md` Matthew should look at first
4. Push the repository if a remote is configured; otherwise say so in the
   report.

---

## D. The data run (real sizes, real API)

Follow the order of work at the top: D1–D6 after B5, D7–D9 after the
batches end, D10 after the full rehearsal.

### D1. Speed and sizes

Run `scripts/00_measure_speed.py`. Apply the CPU time rule and record
any reduced size.

### D2. Whitelist

Run `scripts/01_build_whitelist.py`, then `uv run pytest -m slow`. From
here on the whitelist is frozen.

### D3. Source sentences

Run `scripts/02_collect_sources.py`.

### D4. Few-shot examples

Write about 10 pairs to `prompts/fewshot.jsonl`. These set the style of
the whole dataset, so take care:

- Cover all three length buckets. Include two pairs where one sentence
  becomes two.
- Take the source sentences from the **train** split of
  `data/sources.jsonl`, never dev or test. Exclude those ids from the
  generation run.
- Each `simple` must be natural modern Hebrew that keeps every fact,
  name and number.
- Each pair must pass `validate` with the real whitelist. Rewrite until
  it does. Do not change a threshold to make one pass.
- Keep rejected drafts in `prompts/fewshot_candidates.md`.

### D5. Pilot

1. Run `scripts/03_pilot.py --yes`. The first real call confirms the
   model ids and the `temperature` setting (check item 4).
2. Apply the model-and-variant rule.
3. If the best pass rate is below 50%, revise `prompts/system.md` once,
   guided by the failure-reason histogram, and run a second round with
   `--force`. Then apply the spending rule.
4. Read 20 outputs of the chosen combination yourself and write what you
   see (good and bad) in the build report.

### D6. Submit

```
uv run python scripts/04_generate.py freeze-prompt --model <model> --variant <variant>
uv run python scripts/04_generate.py estimate
uv run python scripts/04_generate.py check
uv run python scripts/04_generate.py submit --yes --max-cost-usd <remaining budget>
```

Look at the `check` output before submitting: it must be one clean
simplified sentence. Then build B6–B9, running `status` every 10 minutes
or so.

### D7. Fetch

When every batch has ended (or after 24 hours, when unfinished requests
expire):

```
uv run python scripts/04_generate.py fetch
uv run python scripts/04_generate.py retry --yes     # only if there were failures
uv run python scripts/04_generate.py cost
```

After a retry, wait for it and `fetch` again.

### D8. Filter

Run `scripts/05_filter_pairs.py`. If fewer than `MIN_VALID_PAIRS` pass
and the budget allows, do the one top-up: `02_collect_sources.py
--extend` sized from the observed pass rate, then submit, fetch and
filter again (only the new sources are submitted).

### D9. Self-audit

Read 100 random valid pairs yourself. For each, record `meaning_ok`,
`simple_ok`, `fluent_ok` (y/n) and a short note in
`reports/self_audit.csv`, and summarize the error rates.

- This is a machine audit. It does not replace Matthew's: leave
  `reports/audit_sample.csv` (300 pairs) unfilled for him.
- Do not edit or drop data because of what you find. If an error rate is
  above `MAX_AUDIT_ERROR_RATE`, say so prominently in the build report
  with examples and the likely cause.

### D10. Real-data checks and the bundle

1. Run `report_token_lengths()` on the real training set. Set
   `MAX_SOURCE_TOKENS` and `MAX_TARGET_TOKENS` to the 99th percentile,
   rounded up to a multiple of 8.
2. Run the fallback on 20 real dev sources with the real masked language
   model. Write `reports/fallback_cpu_sample.csv` and note seconds per
   sentence.
3. Run `scripts/simplify.py --generator none --explain` on 3 sentences
   and put the output in the build report.
4. Run `scripts/pack_for_gpu.py`.

---

# Part 2: GPU runbook (for Matthew)

## Before the GPU session

Claude Code has already built the dataset and `gpu_bundle.tar.gz`. GPU
time is the scarce thing, so spend an hour checking the data first:

1. Read `reports/BUILD_REPORT.md`: the spend, the decisions made for
   you, the self-audit, and the list of things never run for real.
2. Read `prompts/fewshot.jsonl`. If the examples are not the style you
   want, the whole dataset inherits that.
3. Fill in `reports/audit_sample.csv` (300 pairs, y/n in three columns;
   even 100 is useful), then:

   ```
   uv run python scripts/05_filter_pairs.py --summarize-audit
   ```

   If an error rate is above 10%, do not train yet. Tell Claude Code
   what is wrong. A threshold change is free (re-filter); a prompt or
   few-shot change means regenerating, which costs credits again.
4. Optional: fill the `simple` column of `data/gold_sources.csv` (200
   sentences) by hand. It adds SARI scores. It can also be done after
   the session; partly filled is fine.
5. If you changed anything in `data/` or `prompts/`:
   `uv run python scripts/pack_for_gpu.py --force`.

## The GPU session

Training comes first because it is the essential job; the local LLM
comparison is last and optional.

**What to book**

- One GPU with **24 GB** covers everything comfortably. 16 GB should be
  enough for training; the local LLM may then need `--llm-4bit`. These
  are estimates: use the minimum in the build report (fill in).
- Disk: about 30 GB free (fill in).
- Time: plan for a half day. G4 prints a training-time projection within
  the first few minutes.
- Internet access, to download models from Hugging Face.

### G1. Set up

```
git clone <repo-url> hebrew-simplify && cd hebrew-simplify
curl -LsSf https://astral.sh/uv/install.sh | sh     # if uv is missing
uv sync
tar -xzf /path/to/gpu_bundle.tar.gz
tmux new -s simp        # so a dropped connection does not kill a run
```

If a model needs a Hugging Face login: `uv run huggingface-cli login`.

### G2. Check the machine

```
uv run python scripts/gpu_1_check.py
```

Every line should say PASS. Note whether the local LLM needs
`--llm-4bit`.

### G3. Sanity run (about 5–10 minutes)

```
uv run python scripts/gpu_2_train.py --sanity
```

**Good:** final loss near zero and most of the 100 targets reproduced.
**Bad:** NaN loss, or loss stuck high. Do not start the full run; save
the output and take it to Claude Code.

### G4. Train (the long one)

```
uv run python scripts/gpu_2_train.py --run-name main
```

- After about 100 steps it prints the projected total time. If that is
  longer than your session, stop it (Ctrl-C) and rerun with
  `--max-epochs 5`.
- If interrupted, rerun the same command with `--resume`.
- Dev loss should fall for the first few epochs. Early stopping ends the
  run on its own.

### G5. Pick the checkpoint (about 10–20 minutes)

```
uv run python scripts/gpu_3_pick_checkpoint.py --run-name main
```

### G6. Evaluate the fallback and the trained model

```
uv run python scripts/gpu_4_eval_fallback.py
uv run python scripts/gpu_5_evaluate.py \
    --systems copy fallback_only seq2seq_only seq2seq_hybrid teacher \
    --report reports/eval_seq2seq.md
uv run python scripts/simplify.py --generator seq2seq --explain --text "<a Hebrew sentence>"
```

### G7. Optional: compare against the local LLM

Only if time remains. Add `--llm-4bit` if G2 said so.

```
uv run python scripts/gpu_5_evaluate.py \
    --systems llm_only llm_hybrid \
    --report reports/eval_llm.md
```

This is the first time this code meets the real model. If it fails, skip
it; nothing else depends on it.

### G8. Pack up

```
uv run python scripts/pack_results.py
```

Copy `results_bundle.tar.gz` off the machine **before the session ends**.
The model alone is over 2 GB.

**If time runs out:** the minimum useful result is G4 + G5 + G8. G6 and
G7 can be rerun in a later session.

## After the session: back on your machine

```
tar -xzf results_bundle.tar.gz
uv run python scripts/simplify.py --generator seq2seq --explain --text "<a Hebrew sentence>"
uv run python scripts/gpu_5_evaluate.py --rescore      # if the gold set was added later
uv run python scripts/summarize_results.py
```

Fill in `reports/human_rating.csv`, then:

```
uv run python scripts/gpu_5_evaluate.py --summarize-ratings
uv run python scripts/summarize_results.py --force
```

`reports/SUMMARY.md` is the result: which generator is better, where the
hybrid fails, and examples.

**Improving it.** Change one thing at a time and re-measure on dev, never
on test or gold:

- **Validator too strict or loose** → adjust a threshold, rerun
  `05_filter_pairs.py --force` and `--rescore`. CPU only.
- **Fallback damages grammar** → tighten `candidate_is_acceptable`. CPU
  only.
- **Model keeps hard words or drifts in meaning** → fix the prompt or
  the data filter, regenerate the affected data, retrain (another GPU
  session). Batch such changes so one session covers several.

---

## Appendix: starting values for `config.py`

These are first guesses. Claude Code uses them as written, apart from
the changes its decision rules allow. Matthew tunes them afterwards.

| Constant | Start value |
| --- | --- |
| `MAX_TOTAL_SPEND_USD` | 90 |
| `RANDOM_SEED` | 42 |
| `WHITELIST_SAMPLE_SENTENCES` | 50,000 |
| `WHITELIST_SIZE` | 3,000 |
| `SOURCE_MIN_WORDS`, `SOURCE_MAX_WORDS` | 8, 40 |
| `MIN_HEBREW_LETTER_RATIO` | 0.7 |
| `MAX_SENTENCES_PER_ARTICLE` | 3 |
| `LENGTH_BUCKETS` | 8–15, 16–25, 26–40 |
| `SOURCES_PER_BUCKET` | 10,000 |
| `PILOT_SIZE` | 200 |
| `PILOT_MODELS` | `claude-sonnet-5-5`, `claude-opus-5-5` |
| `SIMPLE_MAX_WORDS_PER_SENTENCE` | 20 |
| `SIMPLE_MAX_SENTENCES` | 3 |
| `MAX_LENGTH_RATIO` | 1.3 |
| `MIN_SIMILARITY` | 0.75 |
| `GENERATION_MAX_TOKENS` | 400 |
| `BATCH_CHUNK_SIZE` | 10,000 |
| `MAX_AUDIT_ERROR_RATE` | 0.10 |
| `MIN_VALID_PAIRS` | 20,000 |
| `SUBSTITUTE_TOP_K` | 30 |
| `SEQ2SEQ_MODEL_NAME` | `google/mt5-base` |
| `MAX_SOURCE_TOKENS`, `MAX_TARGET_TOKENS` | 128, 128 |
| `LEARNING_RATE` | 3e-4 |
| `TRAIN_BATCH_SIZE` | 16 |
| `MAX_EPOCHS` | 10 |
| `EARLY_STOPPING_PATIENCE` | 2 epochs |
| `SANITY_MAX_LOSS` | 0.5 |
| `CHECKPOINT_EVAL_SIZE` | 500 |
| `NUM_BEAMS` | 5 |
| `NUM_CANDIDATES` | 4 |
