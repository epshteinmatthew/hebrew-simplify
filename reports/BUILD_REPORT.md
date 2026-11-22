# Build report

The one-shot build of PLAN_FINAL.md Part 1, finished 2026-11-22. `.env`
had an API key, so the paid steps ran. **Paid work stopped after pilot
round 2** under the plan's 50% rule; everything else was built.

## Read these first

1. **The fallback changes meaning far too often.** On 20 real dev
   sentences it replaced 25 hard words, and only about 4 kept the meaning
   (seminar → course, bought → purchased). The rest swapped in a plausible
   but different word: Nobel → science, genetics → astronomy, paralysis →
   training, journalism → literature, renovated → donated, limestone →
   sand. Six of those 20 sentences passed the validator anyway, five of
   them with a wrong word, because LaBSE similarity barely moves when one
   word changes. It was built exactly as B6 specifies and not tuned
   (DECISIONS 29). Until `candidate_is_acceptable` is tightened (for
   example a word-level similarity check between the old and new word, or a
   synonym list), the hybrid's FALLBACK and PARTIAL outputs should not be
   trusted. See `reports/fallback_cpu_sample.csv`.
2. **The dataset has 8,410 pairs, not 20,000.** The best pilot pass rate
   after round 2 was 47%, below the plan's 50%, so the top-up was not run
   (DECISIONS 14). Full generation had already run under the earlier plan
   at a 39% pilot rate (DECISIONS 9).
3. **The dataset was generated with the round-1 prompt**, not the revised
   one now in `prompts/` (DECISIONS 15). `04_generate.py` will refuse to run
   until the prompt is re-frozen, which is intended.
4. **The few-shot examples** (below) set the style of all 8,410 pairs.
5. **Self-audit:** 5% meaning and 5% fluency errors, with 95% intervals
   reaching 11%. Your 300-pair audit decides whether to train.

## Definition of done

| # | Item | Status |
|---|---|---|
| 1 | Fast tests pass; slow tests pass or are explained | 125 fast and 22 slow pass |
| 2 | `rehearse.py` end to end, here and from a fresh clone | Both pass |
| 3 | The dataset exists, or the report explains why not | `data/pairs_{train,dev,test}.jsonl` and `data/DATASET.md` exist (8,410 pairs; short of 20,000, see above) |
| 4 | `gpu_bundle.tar.gz` | Built, 12 files, 7.1 MB |
| 5 | `RUNBOOK.md`, every command run in rehearsal | Yes; GPU-machine setup commands checked by resolving the lock only |
| 6 | `reports/BUILD_REPORT.md` | This file |

## What was built

| Section | What | Files |
|---|---|---|
| B0 | Layout, uv (CPU and GPU torch groups), config with `FULL` and `REHEARSAL` presets, device helper, records, JSONL | `config.py`, `device.py`, `records.py`, `jsonl_io.py` |
| B1 | Speed script, analyzer wrapper with disk cache, Hebrew text helpers | `00_measure_speed.py`, `analyzer.py`, `hebrew_text.py` |
| B2 | Whitelist (3,000 lemmas), validator with 9 checks | `01_build_whitelist.py`, `whitelist.py`, `validator.py` |
| B3 | 30,000 sources, splits by article, gold sheet, `--extend` | `02_collect_sources.py`, `sources.py`, `splits.py` |
| B4 | Prompt, client, spend ledger, pilot, Message Batches | `03_pilot.py`, `04_generate.py`, `prompt.py`, `claude_client.py`, `batch_runner.py`, `budget.py`, `pilot.py` |
| B5 | Pair filter, audit sheet, dataset card | `05_filter_pairs.py`, `pair_filter.py`, `dataset_card.py` |
| B6 | Fallback, Generator interface, seq2seq and local LLM generators, decision ladder, CLI | `substitutor.py`, `generators.py`, `seq2seq_generator.py`, `local_llm_generator.py`, `simplifier.py`, `simplify.py` |
| B7 | Training data, training setup, checkpoint selection | `seq2seq_data.py`, `training.py`, `gpu_2_train.py`, `gpu_3_pick_checkpoint.py` |
| B8 | Fallback evaluation, 7-system comparison, rating sheet, summary | `evaluation.py`, `eval_report.py`, `systems.py`, `summary.py`, `gpu_4_eval_fallback.py`, `gpu_5_evaluate.py`, `summarize_results.py` |
| B9 | GPU check, bundles, fakes, rehearsal | `gpu_1_check.py`, `pack_for_gpu.py`, `pack_results.py`, `handoff.py`, `fakes.py`, `rehearse.py` |
| B10 | Runbook, README, this report | `RUNBOOK.md`, `README.md` |

### Tests

- **Fast:** 125 pass (`uv run pytest`), covering:
  - every validator check;
  - each fallback rule;
  - each ladder rung;
  - the batch double-submit guard and the fetch/retry bookkeeping;
  - rehearsal paths, the fakes, bundles never containing `.env`, and the metrics.
- **Slow (real models):** 22 pass (`uv run pytest -m slow`, 2 minutes): the
  validator on 20 Hebrew cases with the real analyzer, LaBSE and whitelist,
  the analyzer wrapper, and checks on the real data files.

## The six points to resolve

| # | Point | Answer |
|---|---|---|
| 1 | Output of `dicta-il/dictabert-joint` | Per sentence: `text` and `tokens`. Each token has `token`, `offsets`, `syntax`, `seg` (prefix letters split off), `lex` (lemma, `[BLANK]` when unknown) and `morph` (`pos`, `feats`, `prefixes`, `suffix`). Punctuation is its own token. Surfaces lose niqqud; Latin is lower-cased; unknown names often get another name's lemma. Saved raw in `docs/analyzer_raw_example.json`. |
| 2 | `dicta-il/dictabert` is a masked LM | Yes: `BertForMaskedLM`, works with `fill-mask` (mask token `[MASK]`). Pinned at `8884c6db`. |
| 3 | Newest instruct DictaLM | `dicta-il/DictaLM-3.0-Nemotron-12B-Instruct` (the newer 24B models are Thinking or Base only). 12.3B parameters in BF16, about 25 GB of weights. NVIDIA Open Model License; not gated, no login. Needs `trust_remote_code` (hybrid Mamba/attention). Memory: about 30 GB at full precision, about 9 GB in 4-bit. Pinned at `d08cd826`. Not downloaded. |
| 4 | Claude model ids, `temperature=0` | `claude-sonnet-5-5` and `claude-opus-5-5` are valid. Sampling parameters are rejected, so `temperature` is not sent (DECISIONS 1). |
| 5 | Prompt caching minimum, 1-hour syntax | The system prompt (2,054 tokens) is above both models' minimum. `cache_control: {"type": "ephemeral", "ttl": "1h"}` works: 94.3% of batch input tokens were cache reads. |
| 6 | SARI on Hebrew | Sensible: copy 42.6, reference 100, half the reference 70.9 on a real dev pair. Words are matched whole, so a changed prefix letter counts as a new word. Needs `sacremoses` (added). |

## API spend

Budget $90. **Total $27.59**, from `data/spend_ledger.jsonl`:

| Step | Model | Requests | USD |
|---|---|---|---|
| Pilot round 1 | Opus | 200 | 0.62 |
| Pilot round 1 | Sonnet | 200 | 0.33 |
| Pilot round 2 | Opus | 200 | 1.40 |
| Pilot round 2 | Sonnet | 200 | 0.34 |
| Request check | Sonnet | 1 | 0.00 |
| 4 batches | Sonnet | 30,000 | 24.89 |

## The dataset

- **Funnel to sources:**
  - 29,031 articles held 1,315,342 sentences.
  - 707,320 were clean, 83,038 were within the per-article cap, and 82,850 were unique.
  - 50,041 were analyzed and 31,030 needed simplifying; 30,000 were kept, 10,000 per length bucket.
- **Generation:** 30,000 pairs, every one succeeded on its first batch, with no retries.
- **Filter:** 8,410 valid (28.0%), split train 7,576 / dev 401 / test 433.
- **Rejection reasons** (a pair can have several):

  | Reason | Pairs |
  |---|---|
  | OFF_LIST_LEMMA | 18,512 |
  | TOO_LONG_OVERALL | 6,702 |
  | TOO_MANY_SENTENCES | 1,338 |
  | NAME_MISSING | 1,202 |
  | SENTENCE_TOO_LONG | 1,018 |
  | MEANING_DRIFT | 666 |
  | OUTPUT_NOT_HEBREW | 160 |
  | UNCHANGED | 37 |
  | NUMBER_MISSING | 9 |

  The main failure is an everyday word that is missing from a 3,000-lemma
  whitelist built from Wikipedia.
- **Model and variant:** `claude-sonnet-5-5` / `with_hints`. This was chosen
  after round 1 under the plan's rule: Sonnet with hints passed 39%, Opus
  with hints 40%, a tie within 3 points, so the cheaper model won.
- **Round 1 re-scored** with the length check in the validator:
  26 / 31 / 33 / 35%.
- **Round 2** (revised prompt): Sonnet plain 27%, Sonnet with hints 37%,
  Opus plain 33%, Opus with hints 47%.
- **Self-audit:** I read 100 random valid pairs (`reports/self_audit.csv`;
  this also covers D5's reading of the chosen combination's outputs).

  | Column | Errors | 95% interval |
  |---|---|---|
  | meaning | 5 / 100 | 2.2–11.2% |
  | simple | 0 / 100 | 0–3.7% |
  | fluent | 5 / 100 | 2.2–11.2% |

  The meaning errors are word-level:
  - medical terms made vague (heart failure → "heart problems");
  - a wrong preposition that flips the sense ("block to the navy" → "close before the navy");
  - "expanded" written as "built";
  - "promo record" → "small record";
  - one fact given to the wrong ship in an ambiguous source.

  On the good side, outputs keep every name, date and number, and they
  split long sentences cleanly. A few sources are themselves broken
  Wikipedia text (missing template words).

## Few-shot pairs (please review)

From `prompts/fewshot.jsonl`, written by Claude (DECISIONS 5, 12). The
dataset was generated with the round-1 version of these; four were later
rewritten (DECISIONS 12), so the frozen prompt in `data/prompt_frozen.json`
holds the exact ones used.

1. **Source:** המבצר נבנה במאה ה-12 על ידי הצלבנים, ושימש כמוצב צבאי חשוב.
   **Simple:** אנשי מסע הצלב בנו את המבצר במאה ה-12. הוא היה מקום צבאי חשוב.

2. **Source:** בשנת 1998 הוענק לו פרס ישראל לספרות עברית.
   **Simple:** בשנת 1998 הוא קיבל את פרס ישראל לספרות עברית.

3. **Source:** האלבום זכה להצלחה מסחרית ניכרת ונמכר ביותר ממיליון עותקים.
   **Simple:** האלבום הצליח מאוד. אנשים קנו יותר ממיליון עותקים שלו.

4. **Source:** לאחר מות אביו בשנת 1832 עבר להתגורר אצל דודו בווינה, שם החל ללמוד נגינה בכינור.
   **Simple:** אביו מת בשנת 1832. אחרי זה הוא עבר לגור אצל הדוד שלו בווינה, ושם הוא התחיל ללמוד לנגן בכינור.

5. **Source:** המין נפוץ בעיקר באזורים הטרופיים של אמריקה הדרומית, ומאכלס יערות גשם לחים בגובה של עד 1,500 מטר.
   **Simple:** המין חי בעיקר באזורים החמים של אמריקה הדרומית. הוא חי ביערות גשם שיש בהם הרבה מים, בגובה של עד 1,500 מטר.

6. **Source:** המשחק פותח על ידי חברה יפנית קטנה, ויצא לשוק בשנת 2004 עבור מספר קונסולות.
   **Simple:** חברה יפנית קטנה פיתחה את המשחק. הוא יצא בשנת 2004 לכמה מכשירים של משחקי מחשב.

7. **Source:** המבנה תוכנן על ידי האדריכל ריכרד קאופמן בסגנון הבינלאומי, ונחנך בשנת 1936 בטקס חגיגי שבו נכחו ראשי היישוב ונציגי השלטון הבריטי.
   **Simple:** האדריכל ריכרד קאופמן תכנן את הבניין בסגנון הבינלאומי. הבניין נפתח בשנת 1936 בטקס גדול, ובאו אליו ראשי היישוב ואנשי השלטון הבריטי.

8. **Source:** יוסף לוי (נולד ב-3 במרץ 1950) הוא עיתונאי וסופר ישראלי, שכתב מספר ספרים העוסקים בתולדות היישוב היהודי בארץ ישראל בתקופת המנדט הבריטי, ושימש במשך שנים רבות כעורך הראשי של עיתון יומי.
   **Simple:** יוסף לוי נולד ב-3 במרץ 1950. הוא עיתונאי וסופר ישראלי. הוא כתב כמה ספרים על היהודים בארץ ישראל בזמן המנדט הבריטי, והיה הרבה שנים העורך הראשי של עיתון יומי.

9. **Source:** הנהר, שאורכו כ-400 קילומטרים, זורם מהרי האלפים דרך מספר מדינות ומשמש מקור מים עיקרי לחקלאות ולתעשייה באזורים שלאורך גדותיו, ובימי קדם היה גם נתיב סחר חשוב.
   **Simple:** אורך הנהר הוא בערך 400 קילומטרים. הוא זורם מהרי האלפים דרך כמה מדינות. האנשים שגרים לידו משתמשים במים שלו לחקלאות ולתעשייה, ובעבר הוא היה דרך חשובה למסחר.

10. **Source:** במהלך מלחמת העולם השנייה הסתתרה המשפחה במרתף של בית חווה בכפר קטן בצפון הולנד, עד שבשנת 1944 הוסגרה לגסטפו על ידי שכן, ונשלחה למחנה ריכוז שבגרמניה.
   **Simple:** במלחמת העולם השנייה המשפחה חיה בסוד בחדר מתחת לבית חווה, בכפר קטן בצפון הולנד. בשנת 1944 אדם מהכפר סיפר עליהם לגסטפו. הגרמנים שלחו את המשפחה למחנה ריכוז בגרמניה.

## Rehearsal

- **`scripts/rehearse.py`:** all 34 steps pass, 00_measure_speed through `simplify.py` with each generator. It runs on 300 sources with the fake Claude client, mT5-small trained for 2 steps, and the fake local LLM.
- **Fresh clone:** the GPU stage passes from a fresh clone under `rehearsal/`, using `uv sync` and the unpacked bundle.
- **Fixed along the way:**
  - the clone used a removed uv flag;
  - `/tmp` is a 6 GB RAM disk here, too small for the clone;
  - the disk check failed on rehearsal sizes;
  - the fake teacher was not thread-safe.

## Speed on this CPU

- **Measured** (`reports/speed.md`): analyzer 6.4 sentences/s, LaBSE 45.7 sentences/s.
- **Projected at full size:** 01 about 2.2 h, 02 about 2.2 h, 05 about 3.0 h.
- **Fallback:** about 5 s per sentence on CPU.
- **Memory:** the analyzer can grow to 11–12 GB over a long run on 22 GB of RAM, so run heavy jobs one at a time (DECISIONS 35).

## GPU recommendation

- **Memory:** 16 GB covers training (estimate). 24 GB is comfortable, with the local LLM in `--llm-4bit`. The LLM at full precision needs about 30 GB.
- **Disk:** about 35 GB for training, about 60 GB with the local LLM.
- **Driver:** CUDA 13.2 build of torch, so an NVIDIA driver of 580 or newer.

## Never run against real models, real sizes or the real API

- Training mT5-base on a GPU:
  - bf16;
  - the time projection after 100 steps;
  - early stopping over real epochs;
  - `--resume`;
  - the optimizer-state pruning on real checkpoints.

  Only mT5-small for 2 steps on CPU ran.
- `gpu_2_train.py --sanity` reaching the loss limit (rehearsal skips the
  limit; its loss after 2 steps was 24).
- `gpu_3_pick_checkpoint.py` on real checkpoints.
- The seq2seq generator with a trained model on real data.
- `LocalLLMGenerator` with the real DictaLM:
  - loading with `trust_remote_code`;
  - the chat template;
  - 4-bit via bitsandbytes;
  - generation.

  Only the fake ran.
- `gpu_5_evaluate.py` at full size, and SARI with gold references (SARI was
  checked on its own).
- `gpu_1_check.py` on a CUDA machine.
- `uv sync --no-group cpu --group gpu` (resolved with `--dry-run`, not
  installed).
- `pack_results.py` with a full-size model.
- `02_collect_sources.py --extend` and the D8 top-up.
- `05_filter_pairs.py --summarize-audit` and
  `gpu_5_evaluate.py --summarize-ratings` on filled sheets (logic
  unit-tested only).

## Validator test cases I am unsure of

In `tests/fixtures/validator_cases.jsonl`. Several notes say whether a word
was expected on the whitelist; the real whitelist settled those, and the
slow tests pass.

Still uncertain:
- **Missed failures** that the validator lets through:
  - the case that adds a fact (2010): the number check only looks for the source's numbers;
  - the case that drops the final and the championship, whose similarity may stay above 0.75;
  - the English output, which LaBSE may still score as similar.
- **"The Mediterranean" shortened to "sea":** whether "התיכון" ("Mediterranean") is tagged as a name decides whether this passes.
- **"250" written out in words:** it counts as missing. That is probably right, but strict.

## DECISIONS.md entries to look at first

- **9 and 14:** full generation at 39%, and the stop after round 2.
- **15:** the dataset uses the round-1 prompt.
- **29:** the fallback.
- **23:** checkpoints keep only the newest optimizer state.
- **32:** the GPU-machine install steps.

## Repository

Pushed to the private GitHub repository `epshteinmatthew/hebrew-simplify`,
branch `step-3-pilot`.
