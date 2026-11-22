# Pilot, round 2

## claude-sonnet-5-5 / plain (100 calls)

- Pass rate: 27.0%
- Failure reasons: OFF_LIST_LEMMA 58, TOO_LONG_OVERALL 14, SENTENCE_TOO_LONG 6, TOO_MANY_SENTENCES 5, NAME_MISSING 3, MEANING_DRIFT 2, UNCHANGED 1
- Mean similarity: 0.927
- Mean length ratio: 1.12 (output/source words)
- Mean tokens: 2,312 in, 95 out
- 30,000 sources at batch prices: $25 ($84 with no cache hits)

## claude-sonnet-5-5 / with_hints (100 calls)

- Pass rate: 37.0%
- Failure reasons: OFF_LIST_LEMMA 46, TOO_LONG_OVERALL 16, SENTENCE_TOO_LONG 7, NAME_MISSING 4, MEANING_DRIFT 3, UNCHANGED 1, TOO_MANY_SENTENCES 1
- Mean similarity: 0.921
- Mean length ratio: 1.17 (output/source words)
- Mean tokens: 2,328 in, 97 out
- 30,000 sources at batch prices: $26 ($84 with no cache hits)

## claude-opus-5-5 / plain (100 calls)

- Pass rate: 33.0%
- Failure reasons: OFF_LIST_LEMMA 61, TOO_LONG_OVERALL 4, SENTENCE_TOO_LONG 4, NAME_MISSING 3
- Mean similarity: 0.940
- Mean length ratio: 1.07 (output/source words)
- Mean tokens: 2,312 in, 268 out
- 30,000 sources at batch prices: $96 ($219 with no cache hits)

## claude-opus-5-5 / with_hints (100 calls)

- Pass rate: 47.0%
- Failure reasons: OFF_LIST_LEMMA 42, TOO_LONG_OVERALL 7, NAME_MISSING 4, SENTENCE_TOO_LONG 3, TOO_MANY_SENTENCES 2, UNCHANGED 1
- Mean similarity: 0.928
- Mean length ratio: 1.11 (output/source words)
- Mean tokens: 2,328 in, 328 out
- 30,000 sources at batch prices: $115 ($238 with no cache hits)

Pilot cost so far (all rounds): $2.70

Best by the plan's rule: claude-opus-5-5 / with_hints (47.0%).
Below 50%: after the last round, stop paid work.
Every output: /home/matthew/Documents/hebrew-simplify/reports/pilot_review_round2.csv
