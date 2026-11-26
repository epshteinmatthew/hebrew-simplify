# System comparison

No gold references are filled in (data/gold_sources.csv), so SARI is skipped.
teacher is scored only on the sources that have a valid Claude output, so it is an upper reference, not a like-for-like comparison.

Model sizes on disk:

- copy: 0.0 GB
- fallback_only: 3.2 GB
- seq2seq_only: 2.2 GB
- seq2seq_hybrid: 5.3 GB
- teacher: 0.0 GB

## dev

| system | n | pass rate | similarity | unchanged | hard words left | length ratio | SARI | s/sentence |
|---|---|---|---|---|---|---|---|---|
| copy | 500 | 0.0% | 1.000 | 100.0% | 1.64 | 1.00 | - | 0.00 |
| fallback_only | 500 | 3.2% | 0.999 | 85.0% | 1.46 | 1.00 | - | 0.21 |
| seq2seq_only | 500 | 27.0% | 0.941 | 2.6% | 1.23 | 1.03 | - | 0.82 |
| seq2seq_hybrid | 500 | 36.8% | 0.977 | 53.4% | 1.22 | 1.01 | - | 0.29 |
| teacher | 139 | 100.0% | 0.937 | 0.0% | 0.00 | 1.11 | - | 0.00 |

Ladder paths:

- fallback_only: FALLBACK 3%, PARTIAL 12%, UNCHANGED 85%
- seq2seq_hybrid: FALLBACK 1%, MODEL 36%, PARTIAL 10%, UNCHANGED 53%

## dev 16-25

| system | n | pass rate | similarity | unchanged | hard words left | length ratio | SARI | s/sentence |
|---|---|---|---|---|---|---|---|---|
| copy | 146 | 0.0% | 1.000 | 100.0% | 1.63 | 1.00 | - | 0.00 |
| fallback_only | 146 | 2.1% | 0.999 | 84.9% | 1.46 | 1.00 | - | 0.21 |
| seq2seq_only | 146 | 28.8% | 0.941 | 0.7% | 1.25 | 1.03 | - | 0.82 |
| seq2seq_hybrid | 146 | 33.6% | 0.982 | 54.1% | 1.29 | 1.01 | - | 0.29 |
| teacher | 43 | 100.0% | 0.933 | 0.0% | 0.00 | 1.11 | - | 0.00 |

Ladder paths:

- fallback_only: FALLBACK 2%, PARTIAL 13%, UNCHANGED 85%
- seq2seq_hybrid: FALLBACK 1%, MODEL 33%, PARTIAL 12%, UNCHANGED 54%

## dev 8-15

| system | n | pass rate | similarity | unchanged | hard words left | length ratio | SARI | s/sentence |
|---|---|---|---|---|---|---|---|---|
| copy | 180 | 0.0% | 1.000 | 100.0% | 1.56 | 1.00 | - | 0.00 |
| fallback_only | 180 | 7.2% | 0.999 | 85.6% | 1.41 | 1.00 | - | 0.21 |
| seq2seq_only | 180 | 23.9% | 0.936 | 6.7% | 1.12 | 1.06 | - | 0.82 |
| seq2seq_hybrid | 180 | 38.9% | 0.968 | 55.6% | 1.04 | 1.02 | - | 0.29 |
| teacher | 43 | 100.0% | 0.916 | 0.0% | 0.00 | 1.16 | - | 0.00 |

Ladder paths:

- fallback_only: FALLBACK 7%, PARTIAL 7%, UNCHANGED 86%
- seq2seq_hybrid: FALLBACK 2%, MODEL 37%, PARTIAL 6%, UNCHANGED 56%

## dev 26-40

| system | n | pass rate | similarity | unchanged | hard words left | length ratio | SARI | s/sentence |
|---|---|---|---|---|---|---|---|---|
| copy | 174 | 0.0% | 1.000 | 100.0% | 1.72 | 1.00 | - | 0.00 |
| fallback_only | 174 | 0.0% | 0.999 | 84.5% | 1.52 | 1.00 | - | 0.21 |
| seq2seq_only | 174 | 28.7% | 0.945 | 0.0% | 1.32 | 1.00 | - | 0.82 |
| seq2seq_hybrid | 174 | 37.4% | 0.982 | 50.6% | 1.35 | 1.01 | - | 0.29 |
| teacher | 53 | 100.0% | 0.957 | 0.0% | 0.00 | 1.08 | - | 0.00 |

Ladder paths:

- fallback_only: PARTIAL 16%, UNCHANGED 84%
- seq2seq_hybrid: MODEL 37%, PARTIAL 12%, UNCHANGED 51%

## test

| system | n | pass rate | similarity | unchanged | hard words left | length ratio | SARI | s/sentence |
|---|---|---|---|---|---|---|---|---|
| copy | 500 | 0.0% | 1.000 | 100.0% | 1.77 | 1.00 | - | 0.00 |
| fallback_only | 500 | 3.8% | 0.999 | 83.6% | 1.58 | 1.00 | - | 0.33 |
| seq2seq_only | 500 | 25.4% | 0.942 | 2.4% | 1.35 | 1.04 | - | 0.81 |
| seq2seq_hybrid | 500 | 34.4% | 0.981 | 54.8% | 1.38 | 1.01 | - | 0.32 |
| teacher | 140 | 100.0% | 0.940 | 0.0% | 0.00 | 1.10 | - | 0.00 |

Ladder paths:

- fallback_only: FALLBACK 4%, PARTIAL 13%, UNCHANGED 84%
- seq2seq_hybrid: FALLBACK 2%, MODEL 33%, PARTIAL 11%, UNCHANGED 55%

## test 26-40

| system | n | pass rate | similarity | unchanged | hard words left | length ratio | SARI | s/sentence |
|---|---|---|---|---|---|---|---|---|
| copy | 161 | 0.0% | 1.000 | 100.0% | 2.09 | 1.00 | - | 0.00 |
| fallback_only | 161 | 0.0% | 1.000 | 87.0% | 1.94 | 1.00 | - | 0.33 |
| seq2seq_only | 161 | 26.1% | 0.944 | 0.0% | 1.56 | 1.01 | - | 0.81 |
| seq2seq_hybrid | 161 | 30.4% | 0.985 | 59.0% | 1.81 | 1.01 | - | 0.32 |
| teacher | 40 | 100.0% | 0.951 | 0.0% | 0.00 | 1.08 | - | 0.00 |

Ladder paths:

- fallback_only: PARTIAL 13%, UNCHANGED 87%
- seq2seq_hybrid: MODEL 30%, PARTIAL 11%, UNCHANGED 59%

## test 8-15

| system | n | pass rate | similarity | unchanged | hard words left | length ratio | SARI | s/sentence |
|---|---|---|---|---|---|---|---|---|
| copy | 162 | 0.0% | 1.000 | 100.0% | 1.61 | 1.00 | - | 0.00 |
| fallback_only | 162 | 9.9% | 0.998 | 82.1% | 1.43 | 1.00 | - | 0.33 |
| seq2seq_only | 162 | 21.0% | 0.936 | 6.2% | 1.20 | 1.06 | - | 0.81 |
| seq2seq_hybrid | 162 | 38.3% | 0.973 | 54.9% | 1.10 | 1.01 | - | 0.32 |
| teacher | 37 | 100.0% | 0.920 | 0.0% | 0.00 | 1.12 | - | 0.00 |

Ladder paths:

- fallback_only: FALLBACK 10%, PARTIAL 8%, UNCHANGED 82%
- seq2seq_hybrid: FALLBACK 4%, MODEL 34%, PARTIAL 7%, UNCHANGED 55%

## test 16-25

| system | n | pass rate | similarity | unchanged | hard words left | length ratio | SARI | s/sentence |
|---|---|---|---|---|---|---|---|---|
| copy | 177 | 0.0% | 1.000 | 100.0% | 1.62 | 1.00 | - | 0.00 |
| fallback_only | 177 | 1.7% | 0.999 | 81.9% | 1.41 | 1.00 | - | 0.33 |
| seq2seq_only | 177 | 28.8% | 0.947 | 1.1% | 1.31 | 1.05 | - | 0.81 |
| seq2seq_hybrid | 177 | 34.5% | 0.984 | 50.8% | 1.24 | 1.02 | - | 0.32 |
| teacher | 63 | 100.0% | 0.945 | 0.0% | 0.00 | 1.09 | - | 0.00 |

Ladder paths:

- fallback_only: FALLBACK 2%, PARTIAL 16%, UNCHANGED 82%
- seq2seq_hybrid: FALLBACK 1%, MODEL 33%, PARTIAL 15%, UNCHANGED 51%

