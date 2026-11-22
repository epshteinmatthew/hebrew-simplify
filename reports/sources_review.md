# Source sentences review

## Funnel

| count | stage |
|---|---|
| 29,031 | articles read |
| 1,315,342 | sentences in those articles |
| 707,320 | pass is_clean_sentence |
| 83,038 | within the per-article cap |
| 82,850 | not a duplicate |
| 50,041 | length bucket not yet full (analyzed) |
| 31,030 | need simplifying |
| 30,000 | kept |

## Per length bucket (words)

| bucket | sources | shortfall |
|---|---|---|
| 8-15 | 10,000 | - |
| 16-25 | 10,000 | - |
| 26-40 | 10,000 | - |

## Per split

- dev: 1,438
- test: 1,534
- train: 27,028

- Distinct articles: 17,116
- Mean off-list lemmas per sentence: 1.67
- Review sample, 10 per bucket: /home/matthew/Documents/hebrew-simplify/reports/sources_review.csv
