# Factuality Verifier Evaluation (`HebSimpFact`)

- Benchmark: `/root/hebrew-simplify/data/hebsimp_fact_dev.jsonl` (162 pairs: 46 consistent, 116 corrupted)

| Mode | Precision | Recall | F1 | FRR (lower=better) | ROC-AUC | ms/pair |
|---|---:|---:|---:|---:|---:|---:|
| baseline_labse | 0.900 | 0.078 | 0.143 | 0.022 | 0.729 | 0.2 |
| tier0_structural | 0.939 | 0.534 | 0.681 | 0.087 | 0.835 | 1.6 |
| nli_only (hebnli-neodictabert) | 0.925 | 0.638 | 0.755 | 0.130 | 0.829 | 15.9 |
| tier0+nli_on_alert (hebnli-neodictabert) | 0.922 | 0.612 | 0.736 | 0.130 | 0.835 | 4.6 |
| tier0+nli_always (hebnli-neodictabert) | 0.924 | 0.836 | 0.878 | 0.174 | 0.869 | 11.2 |
| nli_only (factuality_nli) | 0.912 | 0.897 | 0.904 | 0.217 | 0.865 | 15.5 |
| tier0+nli_on_alert (factuality_nli) | 0.898 | 0.681 | 0.775 | 0.196 | 0.811 | 4.6 |
| tier0+nli_always (factuality_nli) | 0.900 | 0.931 | 0.915 | 0.261 | 0.847 | 11.3 |

## Per-Category Corruption Recall

| Category | baseline_labse | tier0_structural | nli_only (hebnli-neodictabert) | tier0+nli_on_alert (hebnli-neodictabert) | tier0+nli_always (hebnli-neodictabert) | nli_only (factuality_nli) | tier0+nli_on_alert (factuality_nli) | tier0+nli_always (factuality_nli) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 10_omission | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 |
| 1_attribution | 0.20 | 0.40 | 0.30 | 0.50 | 0.50 | 1.00 | 0.80 | 1.00 |
| 2_negation | 0.02 | 0.45 | 0.88 | 0.57 | 0.98 | 0.98 | 0.60 | 0.98 |
| 3_modality | 0.00 | 0.50 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 |
| 4_quantification | 0.08 | 0.58 | 0.67 | 0.67 | 0.75 | 0.92 | 0.67 | 0.92 |
| 5_causality | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 |
| 6_conditionality | 0.00 | 0.60 | 0.10 | 0.60 | 0.70 | 0.30 | 0.60 | 0.70 |
| 7_temporal | 0.12 | 0.76 | 0.52 | 0.76 | 0.92 | 1.00 | 0.84 | 1.00 |
| 8_comparison | 0.10 | 0.40 | 0.80 | 0.50 | 0.80 | 1.00 | 0.70 | 1.00 |
| 9_entity_relationship | 0.00 | 0.50 | 0.50 | 0.50 | 0.50 | 0.50 | 0.50 | 0.50 |
