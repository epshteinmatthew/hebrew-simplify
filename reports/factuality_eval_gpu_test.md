# Factuality Verifier Evaluation (`HebSimpFact`)

- Benchmark: `data/hebsimp_fact_test.jsonl` (118 pairs: 46 consistent, 72 corrupted)

| Mode | Precision | Recall | F1 | FRR (lower=better) | ROC-AUC | ms/pair |
|---|---:|---:|---:|---:|---:|---:|
| baseline_labse | 1.000 | 0.083 | 0.154 | 0.000 | 0.666 | 0.2 |
| tier0_structural | 0.929 | 0.542 | 0.684 | 0.065 | 0.810 | 1.7 |
| nli_only (hebnli-neodictabert) | 0.857 | 0.750 | 0.800 | 0.196 | 0.821 | 16.0 |
| tier0+nli_on_alert (hebnli-neodictabert) | 0.925 | 0.681 | 0.784 | 0.087 | 0.866 | 4.8 |
| tier0+nli_always (hebnli-neodictabert) | 0.865 | 0.889 | 0.877 | 0.217 | 0.857 | 12.2 |
| nli_only (factuality_nli) | 0.940 | 0.875 | 0.906 | 0.087 | 0.920 | 15.7 |
| tier0+nli_on_alert (factuality_nli) | 0.942 | 0.681 | 0.790 | 0.065 | 0.875 | 4.8 |
| tier0+nli_always (factuality_nli) | 0.943 | 0.917 | 0.930 | 0.087 | 0.927 | 12.2 |

## Per-Category Corruption Recall

| Category | baseline_labse | tier0_structural | nli_only (hebnli-neodictabert) | tier0+nli_on_alert (hebnli-neodictabert) | tier0+nli_always (hebnli-neodictabert) | nli_only (factuality_nli) | tier0+nli_on_alert (factuality_nli) | tier0+nli_always (factuality_nli) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 10_omission | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 |
| 1_attribution | 0.20 | 0.60 | 0.20 | 0.60 | 0.60 | 0.60 | 0.60 | 0.60 |
| 2_negation | 0.03 | 0.28 | 0.93 | 0.52 | 0.93 | 0.93 | 0.52 | 0.97 |
| 3_modality | 0.00 | 0.50 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 |
| 4_quantification | 0.00 | 0.50 | 0.75 | 0.50 | 0.75 | 1.00 | 0.50 | 1.00 |
| 5_causality | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 |
| 6_conditionality | 0.00 | 1.00 | 0.25 | 1.00 | 1.00 | 0.50 | 1.00 | 1.00 |
| 7_temporal | 0.14 | 0.86 | 0.64 | 0.86 | 1.00 | 1.00 | 0.86 | 1.00 |
| 8_comparison | 0.11 | 0.78 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 |
| 9_entity_relationship | 0.00 | 0.50 | 0.50 | 0.50 | 0.50 | 0.50 | 0.50 | 0.50 |
