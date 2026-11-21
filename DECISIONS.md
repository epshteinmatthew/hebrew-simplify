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
