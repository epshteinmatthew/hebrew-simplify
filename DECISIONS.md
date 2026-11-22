# Decisions made without asking

Each entry: what was decided, why, and the alternative. Entries 1-9 were
made while following the earlier PLAN.md, before PLAN_FINAL.md arrived;
they are recorded here so the build matches the final plan's bookkeeping.

## Made under PLAN.md (Steps 0-4)

1. **`temperature` is not sent.** Current Claude models reject sampling
   parameters with a 400 (check item 4). Alternative: none; the API
   decides.

2. **`GENERATION_MAX_TOKENS` is 2,000, not 400.** Thinking cannot be turned
   off on `claude-opus-5-5`, and thinking tokens count toward the cap. The
   pilot measured about 100 output tokens per call, so the cap is never
   reached and costs nothing. Alternative: 400, which risked cut-off Opus
   outputs in the pilot.

3. **Every request uses `effort: "low"`.** Effort is the only control over
   thinking spend; one sentence is a simple task.

4. **The system prompt is cached for 1 hour** (`cache_control` with
   `ttl: "1h"`). At 2,054 tokens it is above both models' minimum
   cacheable length (check item 5). Measured: 94% of input tokens were
   cache reads in the batches.

5. **Few-shot examples were written by Claude** from sentences that are
   not in `data/sources.jsonl`, so no source had to be excluded from
   generation. PLAN_FINAL D4 asks for train-split sources instead; the
   effect is the same (no example leaks into the generated data).

6. **Pilot of 100 sources, not 200.** Cut to spend about $1 instead of
   about $2 of a $100 balance. It cost $0.95.

7. **Model and variant: `claude-sonnet-5-5`, `with_hints`.** Pass rates:
   sonnet plain 32%, sonnet with_hints 39%, opus plain 35%, opus with_hints
   40%. Opus is within 3 points, so the cheaper model wins (PLAN_FINAL
   rule). `plain` is 7 points behind, so the tie rule does not apply to it.

8. **Name check fixed after the pilot.** DictaBERT gives an unknown name
   the lemma of another known name, lower-cases Latin, and drops niqqud.
   Names are now also matched by surface spelling (with or without a
   one-letter prefix), case- and niqqud-insensitively. `NAME_MISSING` fell
   from about 20% to 4%. No threshold changed.

9. **Full generation ran at a 39% pilot pass rate, after one round.**
   PLAN_FINAL says not to start full generation below 50% after a second
   round; that rule did not exist when it ran. It cost $24.89 (all 30,000
   succeeded, none retried). Total spend so far $25.84. The data is kept.
   Under PLAN_FINAL, the 50% rule is applied from here on to the one
   allowed top-up (D8).

## Made under PLAN_FINAL.md

10. **No repair pass.** PLAN_FINAL B4 says never repair an output; the
    allowed way to get more pairs is the D8 top-up. The repair pass
    proposed earlier is dropped.

11. **The length check moved into the validator** (`TOO_LONG_OVERALL`, as
    PLAN_FINAL B2 lists it). It had only been a Step 5 precheck, so the
    round-1 pilot never counted it. Round 1 re-scored: sonnet plain 26%,
    sonnet with_hints 31%, opus plain 33%, opus with_hints 35%.

12. **Four few-shot examples were rewritten** because they failed
    `validate` themselves (off-list words), as D4 requires. The rejected
    drafts are in `prompts/fewshot_candidates.md`.

13. **Pilot round 2 used a revised `system.md`** (a stricter basic-
    vocabulary rule and an explicit length cap of +25% words), on the same
    100 sources. Pass rates: sonnet plain 27%, sonnet with_hints 37%, opus
    plain 33%, opus with_hints 47%. Cost $1.74.

14. **Paid work stopped after pilot round 2.** The best pass rate, 47%, is
    below the 50% PLAN_FINAL requires after the second round, so the D8
    top-up was not run. Total API spend: $27.59 of $90 (pilot $0.95 +
    $1.74, batches $24.89, one check call under $0.01), as recorded in
    `data/spend_ledger.jsonl`. Alternative: top up anyway with opus/with_hints
    (about $115 for 30,000 sources at the measured round-2 cost, so only
    part would have fit); not allowed by the plan's rule.

15. **The dataset was generated with the round-1 prompt, not the one now in
    `prompts/`.** All 30,000 pairs used the frozen round-1 prompt (SHA-256
    `3746761e...`, saved in `data/prompt_frozen.md`). The
    round-2 prompt and examples now in `prompts/` were never used for
    batch generation; `04_generate.py` will refuse to run until the
    prompt is re-frozen, which is intended.

16. **The spend ledger was backfilled** from the usage saved with every
    pilot call and batch result, because it was added after those calls.
    From now on every paid call records itself as it happens.

17. **The `split` field was added to the existing `data/sources.jsonl`**
    (train 27,028, dev 1,438, test 1,534). It is computed from the article
    id alone, so this changes no source; Step 5 now splits pairs by it.

## Made while building B6-B10

18. **Rehearsal mode is decided in `config.py` at import time**, from the
    `--rehearsal` flag or `HEBSIMP_REHEARSAL=1`, so every path constant in
    every module already points under `rehearsal/`. Alternative: pass a
    run folder through every function; far more code for the same effect.

19. **Review reports (`reports/*.md`) are always rewritten**; they are
    summaries of the data, not data. Data files, bundles, `models/best/`
    and the hand-filled sheets (`audit_sample.csv`, `human_rating.csv`,
    `gold_sources.csv`) still need `--force`. Alternative: `--force` for
    reports too, which would make every rerun fail.

20. **The frozen prompt is now `data/prompt_frozen.json`** with the model,
    variant, SHA-256 and text, as B4 asks. `GENERATION_MODEL` and
    `GENERATION_VARIANT` were removed from `config.py`; the frozen record
    is the one source of truth. The existing record was converted from
    `prompt_frozen.md` and `.sha256` (same text and hash).

21. **Local LLM: `dicta-il/DictaLM-3.0-Nemotron-12B-Instruct`** (check
    item 3). It is the newest instruct-tuned DictaLM; the newer 24B models
    are "Thinking" or "Base" variants, not instruct. Its output cap is 400
    tokens (`LOCAL_LLM_MAX_NEW_TOKENS`, the plan's number) rather than
    `GENERATION_MAX_TOKENS` (2,000, raised for Claude's thinking).

22. **Analysis is cached on disk for every step** (`data/analyzer_cache.jsonl`,
    keyed by analyzer revision and text). Similarity is cached per pair
    (`data/validation_cache.jsonl`), not per embedding: the pair cache
    already existed and covers every repeated use. Alternative: an
    embedding cache, which saves nothing extra here.

23. **Only the newest checkpoint keeps its optimizer state.** Keeping every
    mT5-base checkpoint in full is about 7 GB each (70 GB for 10 epochs);
    the optimizer state only matters for `--resume`, which uses the newest.
    Disk for training falls to about 35 GB. Alternative:
    `save_only_model=True`, which would break `--resume`.

24. **The fallback finds words in the text ignoring niqqud**, because the
    analyzer drops vowel marks from its tokens. If a sentence's analysis
    still does not line up with its text, the fallback changes nothing
    (the safe answer) instead of raising.

25. **Rehearsal checks NaN but not `SANITY_MAX_LOSS`** in the sanity run:
    two training steps cannot reach a low loss. The full sanity run checks
    both.

26. **Rehearsal runs `submit` twice**: the first submit sends only a first
    slice of the sources (`FIRST_BATCH_FRACTION`) until results exist,
    the budget guard added in the data run.

27. **`teacher` is scored only on sources with a valid Claude output**, so
    it is an upper reference, not a like-for-like row. The report says so.

28. **`fallback_only` runs the ladder with no generator.** Its outputs are
    exactly the fallback's (partial changes included), and it gets a path
    distribution like the hybrids.

29. **The fallback was built exactly as B6 specifies, and was not tuned.**
    On real dev sentences it often swaps a word for a plausible but
    different word (limestone to sand, evacuation to dismantling), which
    LaBSE similarity does not catch. See the build report; this is the
    first thing to tighten in `candidate_is_acceptable`.

30. **Source ids used as few-shot examples are excluded at submit**, as B4
    asks. The current examples come from outside `sources.jsonl`
    (entry 5), so this excludes nothing today.

31. **The rating sheet is written from whichever of `fallback_only`,
    `seq2seq_hybrid` and `llm_hybrid` have saved outputs**, and is never
    replaced without `--force` once it exists, since it may be filled in.

32. **torch comes from dependency groups**: `cpu` (the default, so a plain
    `uv sync` on a laptop gets the small CPU build) and `gpu` (CUDA 13.2
    and bitsandbytes). The GPU machine runs `uv sync --no-group cpu --group
    gpu` and sets `UV_NO_SYNC=1`. Alternative: extras, but then a plain
    `uv run` switches torch to the PyPI build on every call.

33. **`MAX_SOURCE_TOKENS` = 96 and `MAX_TARGET_TOKENS` = 104**, the 99th
    percentiles of the real training set (95 and 101 mT5 tokens) rounded up
    to a multiple of 8 (D10). A pair over either limit is dropped, so a
    little over 1% may be dropped and the plan's warning may print.

34. **`sacremoses` was added** because the `evaluate` SARI metric imports
    it. SARI scores Hebrew sensibly (check item 6): copying the source
    scored 42.6, the reference 100, half the reference 70.9, on a real dev
    pair. Words are matched whole, so a changed prefix letter counts as a
    different word.

35. **Heavy jobs run one at a time, each in its own memory-capped systemd
    unit.** The analyzer's memory grows to 11-12 GB over a long CPU run;
    running the filter and the rehearsal together on this 22 GB machine
    triggered the kernel's out-of-memory killer, which also took down the
    Claude app. Alternative: a smaller analyzer batch, slower and not
    needed once jobs are serialized.

36. **In rehearsal the GPU check's disk line is informational**, since the
    full-size need does not apply to tiny runs; and the fresh clone is
    made under `rehearsal/` rather than `/tmp`, which here is a 6 GB RAM
    disk.

## Made after the build (at Matthew's request)

37. **The fallback now also requires the new word to mean nearly the same
    as the old one**: LaBSE similarity of the two words alone at least
    `MIN_WORD_SIMILARITY` = 0.80 (new rejection reason
    `WORD_MEANING_CHANGED`). Measured on real dev sentences:

    | | before | after |
    |---|---|---|
    | hard words replaced (first 20 sentences) | 25 of 36 | 5 of 36 |
    | of those, a different meaning | about 21 | 1 (hearing -> confrontation), plus 2 borderline |

    No cutoff separates good from bad swaps cleanly: on 41 hand-labelled
    swaps a good one scored 0.75 and a bad one 0.87. So 0.80 is the
    conservative side, picked on all labelled swaps, with no held-out
    estimate left. The real fix is a Hebrew synonym resource (or a stronger
    model judging each swap); until then the fallback changes little and
    is still wrong about one time in five.
