# Factuality Verifier Evaluation (`HebSimpFact`)

- Benchmark: `/home/matthew/Documents/hebrew-simplify/data/hebsimp_fact_dev.jsonl` (162 pairs: 46 consistent, 116 corrupted)

| Mode | Precision | Recall | F1 | FRR (lower=better) | ROC-AUC | ms/pair |
|---|---:|---:|---:|---:|---:|---:|
| baseline_labse | 0.900 | 0.078 | 0.143 | 0.022 | 0.729 | 0.1 |
| tier0_structural | 0.939 | 0.534 | 0.681 | 0.087 | 0.835 | 0.9 |
| nli_only (hebnli-neodictabert) | 0.925 | 0.638 | 0.755 | 0.130 | 0.829 | 158.9 |
| tier0+nli_on_alert (hebnli-neodictabert) | 0.922 | 0.612 | 0.736 | 0.130 | 0.835 | 34.5 |
| tier0+nli_always (hebnli-neodictabert) | 0.924 | 0.836 | 0.878 | 0.174 | 0.869 | 97.6 |
| nli_only (mDeBERTa-v3-base-xnli-multilingual-nli-2mil7) | 0.920 | 0.793 | 0.852 | 0.174 | 0.838 | 442.2 |
| tier0+nli_on_alert (mDeBERTa-v3-base-xnli-multilingual-nli-2mil7) | 0.937 | 0.638 | 0.759 | 0.109 | 0.847 | 96.7 |
| tier0+nli_always (mDeBERTa-v3-base-xnli-multilingual-nli-2mil7) | 0.909 | 0.862 | 0.885 | 0.217 | 0.846 | 280.1 |

## Per-Category Corruption Recall

| Category | baseline_labse | tier0_structural | nli_only (hebnli-neodictabert) | tier0+nli_on_alert (hebnli-neodictabert) | tier0+nli_always (hebnli-neodictabert) | nli_only (mDeBERTa-v3-base-xnli-multilingual-nli-2mil7) | tier0+nli_on_alert (mDeBERTa-v3-base-xnli-multilingual-nli-2mil7) | tier0+nli_always (mDeBERTa-v3-base-xnli-multilingual-nli-2mil7) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 10_omission | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 |
| 1_attribution | 0.20 | 0.40 | 0.30 | 0.50 | 0.50 | 0.50 | 0.50 | 0.50 |
| 2_negation | 0.02 | 0.45 | 0.88 | 0.57 | 0.98 | 0.83 | 0.57 | 0.95 |
| 3_modality | 0.00 | 0.50 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 |
| 4_quantification | 0.08 | 0.58 | 0.67 | 0.67 | 0.75 | 0.75 | 0.67 | 0.75 |
| 5_causality | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 1.00 | 0.50 | 1.00 |
| 6_conditionality | 0.00 | 0.60 | 0.10 | 0.60 | 0.70 | 0.70 | 0.60 | 0.70 |
| 7_temporal | 0.12 | 0.76 | 0.52 | 0.76 | 0.92 | 0.80 | 0.76 | 0.92 |
| 8_comparison | 0.10 | 0.40 | 0.80 | 0.50 | 0.80 | 1.00 | 0.70 | 1.00 |
| 9_entity_relationship | 0.00 | 0.50 | 0.50 | 0.50 | 0.50 | 0.50 | 0.50 | 0.50 |
