# Pair filter

| count | stage |
|---|---|
| 30,000 | raw pairs |
| 8,410 | valid (28.0%) |
| 21,590 | rejected |

Rejection reasons (a pair can have several):

- OFF_LIST_LEMMA: 18,512
- TOO_LONG_OVERALL: 6,702
- TOO_MANY_SENTENCES: 1,338
- NAME_MISSING: 1,202
- SENTENCE_TOO_LONG: 1,018
- MEANING_DRIFT: 666
- OUTPUT_NOT_HEBREW: 160
- UNCHANGED: 37
- NUMBER_MISSING: 9

Splits: train 7,576, dev 401, test 433
Dataset card: /home/matthew/Documents/hebrew-simplify/data/DATASET.md
Audit sample to fill in by hand: /home/matthew/Documents/hebrew-simplify/reports/audit_sample.csv
