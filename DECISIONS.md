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
