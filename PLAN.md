> **Superseded by PLAN_FINAL.md** (2026-11-21). Kept for history.

# Hebrew simplification: synthetic data pipeline

Build ~20,000 validated (complex → simple) Hebrew sentence pairs for
fine-tuning a seq2seq simplification model.

This file is the full plan. Work through it **one step at a time, in order**.
Every step ends with a **STOP**: print the requested report, then wait for
Matthew's go-ahead. Never start the next step on your own.

| Step | Produces | Spends money? |
|---|---|---|
| 0. Project setup | Repo skeleton, working analyzer smoke test | No |
| 1. Whitelist + validator | `data/whitelist.txt`, `validator.py` | No |
| 2. Source sentences | `data/sources.jsonl` (30k) | No |
| 3. Prompt + pilot | Prompt, pilot report, review CSV | Yes, under ~$10 |
| 4. Full generation | `data/raw_pairs.jsonl` | Yes, ~$25–60 |
| 5. Filter + split | `data/{train,dev,test}.jsonl` | No |

---

## Ground rules (apply to every step)

### Code readability comes first

Matthew will read and maintain this code. When readability and cleverness
or brevity conflict, readability wins.

- **Small functions that do one thing.** Aim for 30 lines or fewer. The name
  says what the function returns or does (`count_content_lemmas`, not
  `process`).
- **Type hints on every function.** Records are frozen `@dataclass`es
  (`SourceSentence`, `Token`, `ValidationResult`), not loose dicts or tuples.
- **No clever one-liners.** No nested comprehensions, no chained ternaries,
  no walrus tricks. If a loop has a condition and a side effect, write the
  loop.
- **Every tunable number lives in `config.py`** as a named constant with a
  comment giving its unit and why it has that value. No magic numbers
  elsewhere.
- **Docstrings explain why, not what.** Each module starts with a short
  docstring saying what it is for, with one example input and output.
- **Assume the reader knows no linguistics.** Define each term (lemma,
  content word, construct chain, prefix) once in `docs/GLOSSARY.md` and link
  to it from the module that uses it.
- **Keep Hebrew out of code lines.** Mixed right-to-left and left-to-right
  text is unreadable in most editors. Put Hebrew examples in fixture files
  under `tests/fixtures/`, or alone on their own comment line.
- **Scripts are thin.** `scripts/NN_name.py` parses arguments, calls
  functions in `src/hebsimp/`, and prints a summary. All logic is in the
  library, where it is testable.
- **Error messages say what to do next**, e.g. "data/whitelist.txt not
  found. Run scripts/01_build_whitelist.py first."
- Run `ruff format` and `ruff check` before finishing a step.

### Safety and reproducibility

- **Random seed is 42** everywhere, set through one helper.
- **Scripts are idempotent and resumable.** Never overwrite an existing
  output unless `--force` is passed. Write to a temp file, then rename.
- **API key handling.** Read the key from `.env` with
  `dotenv_values(".env")` and pass it explicitly to
  `anthropic.Anthropic(api_key=...)`. Do **not** export `ANTHROPIC_API_KEY`
  into the shell or `os.environ`: Claude Code would switch to billing that
  key for its own usage. `.env` and `data/` go in `.gitignore`.
- **Pin model revisions.** Load every Hugging Face model with an explicit
  `revision=<commit hash>` stored in `config.py`. DictaBERT needs
  `trust_remote_code=True`, so the pin also fixes which remote code runs.
- **Commit after each step** with a message naming the step.

### Verify before relying on it

These points were not confirmed when this plan was written. Check each one
at the step where it first matters, and say what you found in that step's
report.

1. The exact output structure of `dicta-il/dictabert-joint` (Step 0).
2. Whether the chosen Claude models accept `temperature=0` (Step 3).
3. The minimum prompt length for prompt caching on the chosen model, and
   the syntax for the 1-hour cache lifetime (Step 4).

### Repository layout

```
hebrew-simplify/
  PLAN.md
  README.md
  pyproject.toml
  .env.example
  docs/GLOSSARY.md
  prompts/
    system.md
    fewshot.jsonl             # written by Matthew
    fewshot_candidates.md     # drafted by Claude Code, for Matthew to edit
  src/hebsimp/
    config.py                 # every tunable constant
    records.py                # dataclasses shared across steps
    jsonl_io.py               # read/write JSONL, atomic writes
    hebrew_text.py            # sentence splitting, cleaning, normalizing
    analyzer.py               # wrapper around DictaBERT
    whitelist.py              # build and load the lemma whitelist
    validator.py              # is a simplification acceptable?
    sources.py                # collect source sentences
    prompt.py                 # build the system prompt and user message
    claude_client.py          # key loading, one synchronous call
    batch_runner.py           # Message Batches: submit, status, fetch
    pair_filter.py            # clean and filter generated pairs
    splits.py                 # train/dev/test split by article
  scripts/
    00_smoke_test.py
    01_build_whitelist.py
    02_collect_sources.py
    03_pilot.py
    04_generate.py
    05_filter_and_split.py
  tests/
    fixtures/
  data/                       # git-ignored
```

---

## Step 0: Project setup

**Goal:** a runnable skeleton and proof that the Hebrew analyzer works on
this machine.

**Tasks**

1. Create the layout above. Use `uv` with Python 3.11. Dependencies:
   `torch`, `transformers`, `datasets`, `sentence-transformers`,
   `anthropic`, `python-dotenv`, `tqdm`, `pytest`, `ruff`.
2. Write `config.py` with the constants from the table in the appendix.
3. Write `jsonl_io.py` (`read_jsonl`, `write_jsonl_atomic`,
   `append_jsonl`) and `records.py`.
4. Detect the device once (`cuda`, `mps` or `cpu`) and report it.
5. `scripts/00_smoke_test.py`:
   - Load `dicta-il/dictabert-joint` (tokenizer and model, with
     `trust_remote_code=True`). Read the model card on Hugging Face for the
     current way to call it.
   - Run it on the 3 sentences in `tests/fixtures/smoke_sentences.txt`.
   - Save the **raw, unmodified** output to
     `docs/analyzer_raw_example.json`.
6. Record the commit hashes of the models you loaded in `config.py`.

**Acceptance**

- `uv run pytest` passes (tests for `jsonl_io`).
- `docs/analyzer_raw_example.json` exists and contains, per token, a lemma,
  a part-of-speech tag and morphological features.

**STOP. Report:** device found, time to analyze 100 sentences, and the raw
output for one sentence with a field-by-field explanation. If the model
does not give lemmas, say so and propose an alternative (for example
`dicta-il/dictabert-lex`) instead of working around it.

---

## Step 1: Whitelist and validator

**Goal:** a testable definition of "simple Hebrew": a list of allowed
lemmas, and a function that says whether a simplification is acceptable.

**Inputs:** Hebrew Wikipedia from Hugging Face: dataset
`wikimedia/wikipedia`, config `20231101.he` (about 334k articles, fields
`id`, `url`, `title`, `text`).

**Outputs:** `data/lemma_counts.tsv`, `data/whitelist.txt`,
`src/hebsimp/validator.py`.

### 1a. Text utilities (`hebrew_text.py`)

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

### 1b. Analyzer wrapper (`analyzer.py`)

- Write the wrapper against `docs/analyzer_raw_example.json` from Step 0,
  not from memory.
- `analyze(sentences: list[str]) -> list[AnalyzedSentence]`, where
  `AnalyzedSentence` holds a list of `Token(surface, lemma, pos,
  is_proper_noun, features)`.
- Batch internally (`ANALYZER_BATCH_SIZE`) and show a progress bar.
- A token whose lemma is missing or a placeholder gets `lemma=None`.
  Callers must handle `None` explicitly.
- The rest of the code must never touch the raw model output. This wrapper
  is the only place that knows its structure.

### 1c. Whitelist (`whitelist.py`, `scripts/01_build_whitelist.py`)

1. Stream Wikipedia articles in a seeded shuffled order. Split into
   sentences, keep those passing `is_clean_sentence`, until you have
   `WHITELIST_SAMPLE_SENTENCES` (200,000 with a GPU; 50,000 without).
2. Analyze them. Count lemmas of **content words** only: part of speech is
   noun, verb, adjective or adverb.
3. Skip tokens that are proper nouns, have `lemma=None`, contain
   non-Hebrew characters, or are a single letter.
4. Write `data/lemma_counts.tsv` (rank, lemma, count), sorted by count.
5. Write `data/whitelist.txt`: the top `WHITELIST_SIZE` lemmas, one per
   line.
6. Cache the analysis to disk so a rerun does not repeat the slow part.

Function words (prepositions, pronouns, conjunctions) are never checked
against the whitelist, so they do not need to be on it.

### 1d. Validator (`validator.py`)

Public functions:

- `needs_simplifying(source: AnalyzedSentence) -> bool`: true when the
  sentence has at least one off-whitelist content lemma or is longer than
  `SIMPLE_MAX_WORDS_PER_SENTENCE`.
- `validate(source_text, output_text) -> ValidationResult`, where
  `ValidationResult` has `passed: bool`, `failures: list[Failure]` and
  `similarity: float`. A `Failure` has a `reason` (an enum) and a `detail`
  string.

Each check is its own small function that returns a `Failure` or `None`.
`validate` runs all of them and collects every failure; it does not stop
at the first one, because the failure histogram is used to improve the
prompt.

| Check | Fails when |
|---|---|
| `OUTPUT_NOT_HEBREW` | Hebrew letter ratio of the output is below `MIN_HEBREW_LETTER_RATIO` |
| `UNCHANGED` | Output equals source after `normalize_for_dedup` |
| `OFF_LIST_LEMMA` | A content lemma in the output is not on the whitelist (proper nouns exempt). Detail lists the lemmas |
| `SENTENCE_TOO_LONG` | Any output sentence has more than `SIMPLE_MAX_WORDS_PER_SENTENCE` words |
| `TOO_MANY_SENTENCES` | Output has more than `SIMPLE_MAX_SENTENCES` sentences |
| `NUMBER_MISSING` | A digit sequence in the source is absent from the output |
| `NAME_MISSING` | A proper-noun lemma in the source is absent from the output |
| `MEANING_DRIFT` | LaBSE cosine similarity (`sentence-transformers/LaBSE`) is below `MIN_SIMILARITY` |

- Load the analyzer and LaBSE lazily and once.
- Add `validate_many(pairs)` that batches the analyzer and embedding calls;
  Steps 3 and 5 validate tens of thousands of pairs.

### 1e. Tests

- **Logic tests** use a tiny fake analyzer (a dict from sentence to
  tokens), so they run in milliseconds and test each check in isolation.
- **Integration tests** (marked `slow`) run 20 hand-made Hebrew pairs from
  `tests/fixtures/validator_cases.jsonl` through the real models. Draft
  these 20 pairs and mark each with the expected result; Matthew will
  correct them.

**STOP. Report:**

- Whitelist ranks 1–50 and ranks 2,950–3,050 (the words at the cutoff show
  whether 3,000 is the right size).
- Share of content-word tokens in the sample covered by the whitelist.
- 20 random sentences with their off-list lemmas listed.
- Share of sampled sentences for which `needs_simplifying` is true.
- Test results, and which of the 20 integration cases you are unsure of.

---

## Step 2: Collect source sentences

**Goal:** 30,000 clean Hebrew sentences that need simplifying, spread
evenly over three length ranges.

**Output:** `data/sources.jsonl`, one record per line:

```json
{"id": "he-000001", "article_id": "12345", "article_title": "...",
 "text": "...", "n_words": 17, "offlist_lemmas": ["...", "..."]}
```

`id` must match `^[a-zA-Z0-9_-]{1,64}$`, because it becomes the batch
`custom_id` in Step 4. `article_id` is needed for the split in Step 5.

**Tasks** (`sources.py`, `scripts/02_collect_sources.py`)

1. Stream Wikipedia in a seeded shuffled order, with a **different seed
   offset from Step 1**, so the whitelist sample and the sources are not
   the same sentences.
2. Cheap filters first, in this order:
   - `is_clean_sentence`
   - at most `MAX_SENTENCES_PER_ARTICLE` sentences per article, for topic
     variety
   - not a duplicate under `normalize_for_dedup`
3. Analyze the survivors in chunks. Keep a sentence only if
   `needs_simplifying` is true.
4. Assign each kept sentence to a length bucket (`LENGTH_BUCKETS`: 8–15,
   16–25, 26–40 words). Stop when every bucket has
   `SOURCES_PER_BUCKET` (10,000).
5. If Wikipedia runs out before a bucket fills, **do not top it up from
   another bucket**. Write what you have and report the shortfall.
6. Save progress after each chunk so an interrupted run resumes.
7. Write `data/sources_review.csv` with 30 random records (10 per bucket).
   Save every CSV in this project as `utf-8-sig`, so Hebrew displays
   correctly in Excel and Google Sheets.

**Acceptance**

- No duplicate `id`, no duplicate normalized `text`.
- Every record passes `is_clean_sentence` and `needs_simplifying`.
- A test checks that the same seed gives the same first 100 ids.

**STOP. Report:** counts at each filter stage (a funnel table), count per
bucket, number of distinct articles, mean number of off-list lemmas per
sentence, and the path to `sources_review.csv`.

---

## Step 3: Prompt and pilot

**Goal:** choose the model and prompt on a small sample before spending on
the full run.

**Cost:** 200 sentences × 2 models × 2 prompt variants = 800 calls,
expected under $10. Print the estimate and ask for confirmation before
calling the API.

### 3a. Prompt (`prompts/`, `prompt.py`)

1. Draft `prompts/system.md` in English, with these rules:
   - Rewrite the Hebrew sentence in simple Hebrew for a learner.
   - Use common everyday words. Replace rare or literary words.
   - Short sentences. You may split one sentence into two.
   - Prefer past and present tense and active verbs.
   - Replace long construct chains with the `shel` form.
   - Keep every fact, name and number. Add nothing.
   - No niqqud. No explanations. Output only the simplified Hebrew.
2. Draft 15 example pairs in `prompts/fewshot_candidates.md`, covering all
   three length buckets and including two cases where the sentence is
   split. **Do not use them.** Matthew edits them and saves the final ~10
   to `prompts/fewshot.jsonl` (`{"source": ..., "simple": ...}`). If that
   file is missing, the pilot script exits with a message saying so.
3. `build_system_prompt() -> str`: rules, then the examples.
4. `build_user_message(source, variant) -> str`, with two variants:
   - `plain`: the sentence inside `<sentence>` tags.
   - `with_hints`: the same, plus the sentence's `offlist_lemmas` inside
     `<hard_words>` tags, described as words to replace.

### 3b. Client (`claude_client.py`)

- `load_api_key() -> str` reads `.env` as described in the ground rules.
- `simplify_once(client, model, system_prompt, user_message) ->
  GenerationResult` with fields `text`, `stop_reason`, `input_tokens`,
  `output_tokens`.
- Parameters: `max_tokens=GENERATION_MAX_TOKENS`. Set `temperature=0` if
  the model accepts it; if the API rejects the parameter, remove it and
  note that in the report.
- Rely on the SDK's built-in retries. Do not write a retry loop.

### 3c. Pilot (`scripts/03_pilot.py`)

1. Sample 200 sources, stratified by bucket, seeded.
2. Models: `claude-sonnet-5-5` and `claude-opus-5-5`. Confirm both ids
   against the current models page before running.
3. Run all four (model, variant) combinations with a thread pool of 4.
   Save each result to `data/pilot_raw.jsonl` as it arrives, so a crash
   loses nothing and a rerun skips finished calls.
4. Treat any `stop_reason` other than `end_turn` as a failed generation.
5. Validate every output with `validate_many`.
6. Write `data/pilot_review.csv`: one row per source, with the source, the
   four outputs, and for each output the pass flag, failure reasons and
   similarity score.
7. Print per combination: pass rate, failure-reason histogram, mean
   similarity, mean output/source length ratio, mean tokens in and out,
   and projected cost for 30,000 requests at batch prices.

**STOP. Report** the table from task 7 and wait. Matthew will:

- read `pilot_review.csv` and pick the model and variant,
- edit `prompts/system.md` and `prompts/fewshot.jsonl`,
- adjust `MIN_SIMILARITY` using the similarity column (look at where
  hand-judged good and bad outputs separate),
- possibly ask for a second pilot round.

Then record the choices in `config.py` as `GENERATION_MODEL` and
`GENERATION_VARIANT`.

---

## Step 4: Full generation

**Goal:** simplify all 30,000 sources through the Message Batches API.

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

**Output:** `data/raw_pairs.jsonl`:

```json
{"id": "he-000001", "source": "...", "output": "...", "model": "...",
 "stop_reason": "end_turn", "input_tokens": 0, "output_tokens": 0}
```

**Tasks** (`batch_runner.py`, `scripts/04_generate.py`)

One script with subcommands. Each subcommand is one function.

1. `freeze-prompt`: render the system prompt, save it to
   `data/prompt_frozen.md`, and store its SHA-256. Later subcommands
   refuse to run if the prompt files no longer match the hash.
2. `estimate`: print the request count and projected cost, using measured
   mean tokens from the pilot.
3. `check`: send **one** source through the normal Messages API with
   exactly the parameters the batch will use. Print the output and the
   usage fields.
4. `submit`:
   - Split the sources into chunks of `BATCH_CHUNK_SIZE` (10,000).
   - Each request: `custom_id` = source id; `system` = one text block with
     the frozen prompt and `cache_control`; the user message from the
     chosen variant.
   - Print the estimate and require typing `yes`. Abort if the estimate
     exceeds `--max-cost-usd` (required argument, no default).
   - After each successful `batches.create`, immediately append
     `{batch_id, source_ids, model, prompt_sha256, submitted_at}` to
     `data/batches.json`.
   - **Refuse to submit any source id already in `data/batches.json`.**
     This is what prevents paying twice after a crash or a rerun.
5. `status`: for each batch in the manifest, print `processing_status` and
   `request_counts`. Do not loop or sleep; Matthew reruns it.
6. `fetch`: for each ended batch, stream `batches.results(batch_id)`.
   - `succeeded` → append to `data/raw_pairs.jsonl`.
   - Anything else → append to `data/generation_failures.jsonl` with the
     result type and error type.
   - Skip ids already written, so `fetch` can be rerun.
7. `retry`: build one new batch from failures that are `expired`, or
   `errored` with an error type other than `invalid_request_error`. One
   retry round only. Print the invalid requests for a human to look at.
8. `cost`: sum the usage fields in `raw_pairs.jsonl` and print the actual
   cost.

**Prompt caching:** cache hits in batches are best-effort. Before `submit`,
read the prompt caching docs to confirm (a) the minimum cacheable prompt
length for the chosen model, and whether the frozen prompt reaches it, and
(b) the syntax for the 1-hour cache lifetime, which the batch docs
recommend. The run must be correct with zero cache hits; caching only
lowers cost.

**Acceptance**

- Tests for chunking, the manifest's double-submit guard, and result
  handling, using fake result objects. No test calls the API.
- After `fetch` and `retry`, every source id is in exactly one of
  `raw_pairs.jsonl` or `generation_failures.jsonl`.

**STOP after `check`** and show the output. **STOP again after `fetch`:**
report counts per result type, `stop_reason` histogram, actual cost, and
the observed cache-read share of input tokens.

---

## Step 5: Filter and split

**Goal:** turn raw outputs into a clean dataset with a measured error
rate.

**Outputs:** `data/pairs_valid.jsonl`, `data/pairs_rejected.jsonl`,
`data/audit_sample.csv`, `data/{train,dev,test}.jsonl`, `data/DATASET.md`.

**Tasks** (`pair_filter.py`, `splits.py`, `scripts/05_filter_and_split.py`)

1. **Clean** each output with `clean_output(text) -> str`: strip
   whitespace, and remove wrapping quotes or `<sentence>` tags. Nothing
   else. Never repair an output: if it contains an explanation, a line of
   Latin text or a list, it is rejected in the next task.
2. **Reject before validating** (cheap checks, each with its own reason):
   - `stop_reason` is not `end_turn`
   - output is empty
   - output word count is more than `MAX_LENGTH_RATIO` × source word count
3. **Validate** the rest with `validate_many`.
4. **Deduplicate**: drop pairs whose normalized output already appeared.
5. Write passing pairs to `pairs_valid.jsonl` (with similarity score) and
   the rest to `pairs_rejected.jsonl` (with every failure reason).
6. **Audit sample:** write 300 random valid pairs to `audit_sample.csv`
   with empty columns `meaning_ok`, `simple_ok`, `fluent_ok` for Matthew
   to fill with y/n. Add a `--summarize-audit` mode that reads the filled
   file and prints each error rate with a 95% confidence interval.
7. **Split by article.** Assign each `article_id` to a split with a
   stable hash of the id (90% train, 5% dev, 5% test). Hashing keeps an
   article's split fixed if more data is added later. All sentences from
   one article go to the same split.
8. Write `data/DATASET.md`: counts per split and per length bucket,
   generation model, prompt hash, whitelist size, every threshold used,
   the rejection histogram and the audit result.

**Acceptance**

- A test asserts no `article_id` appears in two splits.
- A test asserts every pair in the splits passes `validate`.
- Counts in `DATASET.md` are computed, not typed.

**STOP. Report:** the funnel from 30,000 sources to valid pairs, the
failure-reason histogram, split sizes, and the path to
`audit_sample.csv`.

**After Matthew fills in the audit:**

- If any error rate is above `MAX_AUDIT_ERROR_RATE` (10%), do not train on
  this data. Report which failure type dominates and propose one change
  (a threshold, a prompt rule, or a new validator check).
- If there are fewer than 20,000 valid pairs, report how many more sources
  Step 2 must collect at the observed pass rate. Step 2 can extend
  `sources.jsonl` with new ids without touching existing ones.

---

## Appendix: starting values for `config.py`

These are first guesses. Steps 1 and 3 exist partly to correct them.

| Constant | Start value | Revisit at |
|---|---|---|
| `RANDOM_SEED` | 42 | never |
| `WHITELIST_SAMPLE_SENTENCES` | 200,000 (50,000 on CPU) | Step 1 |
| `WHITELIST_SIZE` | 3,000 | Step 1 report |
| `SOURCE_MIN_WORDS`, `SOURCE_MAX_WORDS` | 8, 40 | Step 2 |
| `MIN_HEBREW_LETTER_RATIO` | 0.7 | Step 2 |
| `MAX_SENTENCES_PER_ARTICLE` | 3 | Step 2 |
| `LENGTH_BUCKETS` | 8–15, 16–25, 26–40 | Step 2 |
| `SOURCES_PER_BUCKET` | 10,000 | Step 2 |
| `SIMPLE_MAX_WORDS_PER_SENTENCE` | 20 | Step 3 pilot |
| `SIMPLE_MAX_SENTENCES` | 3 | Step 3 pilot |
| `MIN_SIMILARITY` | 0.75 | Step 3 pilot |
| `GENERATION_MAX_TOKENS` | 400 | Step 3 pilot |
| `BATCH_CHUNK_SIZE` | 10,000 | Step 4 |
| `MAX_LENGTH_RATIO` | 1.3 | Step 5 |
| `MAX_AUDIT_ERROR_RATE` | 0.10 | Step 5 |
