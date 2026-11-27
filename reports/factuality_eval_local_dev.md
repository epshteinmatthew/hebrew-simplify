# Factuality Verifier Evaluation (`HebSimpFact`)

- Benchmark: `/home/matthew/Documents/hebrew-simplify/data/hebsimp_fact_dev.jsonl` (162 pairs: 46 consistent, 116 corrupted)

| Mode | Precision | Recall | F1 | FRR (lower=better) | ROC-AUC | ms/pair |
|---|---:|---:|---:|---:|---:|---:|
| baseline_labse | 0.900 | 0.078 | 0.143 | 0.022 | 0.729 | 0.1 |
| tier0_structural | 0.954 | 0.534 | 0.685 | 0.065 | 0.848 | 0.9 |
| nli_only (hebnli-neodictabert) | 0.955 | 0.543 | 0.692 | 0.065 | 0.848 | 135.9 |
| tier0+nli_on_alert (hebnli-neodictabert) | 0.946 | 0.603 | 0.737 | 0.087 | 0.857 | 29.8 |
| tier0+nli_always (hebnli-neodictabert) | 0.948 | 0.784 | 0.858 | 0.109 | 0.894 | 83.3 |
| nli_only (factuality_nli) | 0.990 | 0.871 | 0.927 | 0.022 | 0.956 | 111.3 |
| tier0+nli_on_alert (factuality_nli) | 0.963 | 0.664 | 0.786 | 0.065 | 0.872 | 24.4 |
| tier0+nli_always (factuality_nli) | 0.972 | 0.905 | 0.938 | 0.065 | 0.936 | 72.1 |

## Per-Category Corruption Recall

| Category | baseline_labse | tier0_structural | nli_only (hebnli-neodictabert) | tier0+nli_on_alert (hebnli-neodictabert) | tier0+nli_always (hebnli-neodictabert) | nli_only (factuality_nli) | tier0+nli_on_alert (factuality_nli) | tier0+nli_always (factuality_nli) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 10_omission | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 |
| 1_attribution | 0.20 | 0.40 | 0.20 | 0.40 | 0.40 | 0.90 | 0.80 | 0.90 |
| 2_negation | 0.02 | 0.45 | 0.76 | 0.57 | 0.90 | 0.98 | 0.60 | 0.98 |
| 3_modality | 0.00 | 0.50 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 |
| 4_quantification | 0.08 | 0.58 | 0.50 | 0.67 | 0.75 | 0.92 | 0.67 | 0.92 |
| 5_causality | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 |
| 6_conditionality | 0.00 | 0.60 | 0.00 | 0.60 | 0.60 | 0.30 | 0.60 | 0.70 |
| 7_temporal | 0.12 | 0.76 | 0.52 | 0.76 | 0.92 | 0.92 | 0.76 | 0.92 |
| 8_comparison | 0.10 | 0.40 | 0.60 | 0.50 | 0.70 | 1.00 | 0.70 | 1.00 |
| 9_entity_relationship | 0.00 | 0.50 | 0.50 | 0.50 | 0.50 | 0.50 | 0.50 | 0.50 |
