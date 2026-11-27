# Factuality Verifier Evaluation (`HebSimpFact`)

- Benchmark: `data/hebsimp_fact_test.jsonl` (118 pairs: 46 consistent, 72 corrupted)

| Mode | Precision | Recall | F1 | FRR (lower=better) | ROC-AUC | ms/pair |
|---|---:|---:|---:|---:|---:|---:|
| baseline_labse | 1.000 | 0.083 | 0.154 | 0.000 | 0.666 | 0.1 |
| tier0_structural | 0.927 | 0.528 | 0.673 | 0.065 | 0.806 | 1.1 |
| nli_only (hebnli-neodictabert) | 0.930 | 0.556 | 0.696 | 0.065 | 0.830 | 143.3 |
| tier0+nli_on_alert (hebnli-neodictabert) | 0.922 | 0.653 | 0.764 | 0.087 | 0.854 | 23.4 |
| tier0+nli_always (hebnli-neodictabert) | 0.906 | 0.806 | 0.853 | 0.130 | 0.877 | 81.5 |
| nli_only (factuality_nli) | 0.984 | 0.861 | 0.919 | 0.022 | 0.953 | 123.0 |
| tier0+nli_on_alert (factuality_nli) | 0.941 | 0.667 | 0.780 | 0.065 | 0.871 | 23.3 |
| tier0+nli_always (factuality_nli) | 0.956 | 0.903 | 0.929 | 0.065 | 0.937 | 80.1 |

## Per-Category Corruption Recall

| Category | baseline_labse | tier0_structural | nli_only (hebnli-neodictabert) | tier0+nli_on_alert (hebnli-neodictabert) | tier0+nli_always (hebnli-neodictabert) | nli_only (factuality_nli) | tier0+nli_on_alert (factuality_nli) | tier0+nli_always (factuality_nli) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 10_omission | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 |
| 1_attribution | 0.20 | 0.60 | 0.20 | 0.60 | 0.60 | 0.60 | 0.60 | 0.60 |
| 2_negation | 0.03 | 0.24 | 0.79 | 0.48 | 0.83 | 0.93 | 0.48 | 0.97 |
| 3_modality | 0.00 | 0.50 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 |
| 4_quantification | 0.00 | 0.50 | 0.50 | 0.50 | 0.75 | 1.00 | 0.50 | 1.00 |
| 5_causality | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 |
| 6_conditionality | 0.00 | 1.00 | 0.25 | 1.00 | 1.00 | 0.50 | 1.00 | 1.00 |
| 7_temporal | 0.14 | 0.86 | 0.21 | 0.86 | 0.86 | 0.93 | 0.86 | 0.93 |
| 8_comparison | 0.11 | 0.78 | 0.67 | 0.89 | 0.89 | 1.00 | 1.00 | 1.00 |
| 9_entity_relationship | 0.00 | 0.50 | 0.50 | 0.50 | 0.50 | 0.50 | 0.50 | 0.50 |
