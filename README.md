# Cross-Script Consistency of Nepali Sentiment Models

Do sentiment models give the same prediction when the same Nepali sentence is written in Devanagari, in Romanized Nepali, or in Nepali-English code-mixed form? This repository trains TF-IDF, BiLSTM, XLM-R and MuRIL classifiers (Positive / Neutral / Negative) and measures how consistent their predictions are across the three writing forms.

## Data

| Split | Rows |
|---|---|
| Train | 13,009 |
| Validation | 1,614 |
| Test | 1,623 |

The splits are in `data/splits/` and are rebuilt deterministically by `scripts/rebuild_splits.py` (seed 42). The split unit is the canonical source cluster: one cluster per original NepSee tweet (all of its sentences), one per Romanized/Devanagari pair, one per code-mixed row, and exact-text merged groups are kept together. All clusters touching the 500-group reserved controlled-evaluation source pool are excluded, as are near-duplicates (char 3-5-gram TF-IDF cosine >= 0.85) of that pool or the frozen triplets; the remaining clusters are split 80/10/10 stratified on majority sentiment. Code-mixed rows are stored with the `romanized` script label. The earlier leaky baseline is preserved at tag `old-splits-baseline` (see `reports/old_splits_baseline.md`).

The controlled evaluation set (`data/controlled/cross_script_triplets_final.csv`) has 68 triplets (204 sentences): the same sentence in Devanagari, Romanized and code-mixed form, with one sentiment label. The triplets were drafted with an LLM and then reviewed and edited by the four team members; the 19 post-review wording edits are listed in `data/controlled/review/post_review_edits.csv`. The set is frozen with a SHA-256 hash in `data/controlled/FROZEN.json`, which `src/cross_script_eval.py` checks before every evaluation. It is never used for training or tuning.

## Repository layout

| Path | Contents |
|---|---|
| `data/` | Raw, processed and split data; controlled triplets, freeze record and review records |
| `notebooks/` | `01` data preparation and `02` earlier SVM baseline (archived: do not re-run on the current splits), `03` TF-IDF baselines (Logistic Regression, SVM) and `04` model comparison and error analysis (current pipeline) |
| `scripts/` | Model training, triplet statistics, split rebuilding (`rebuild_splits.py`), data preparation and strict data checks (`check_splits.py`) |
| `src/` | `cross_script_eval.py` (data loading, freeze check, metrics), `split_utils.py` (source-aware split helpers), and `stats.py` (bootstrap intervals, McNemar tests) |
| `results/` | `baselines/`, `dl/`, `comparison/`, `figures/` |
| `tests/` | Unit tests for `src/stats.py`, `src/cross_script_eval.py` and `src/split_utils.py` |

## Setup

```bash
pip install -r requirements.txt
```

## Running

```bash
# Rebuild leak-free grouped splits (dry run by default; --apply writes them)
python scripts/rebuild_splits.py --apply
# TF-IDF baselines: run notebooks/03_baselines_logreg_svm.ipynb
python scripts/train_bilstm.py
python scripts/train_transformer.py --model xlmr      # GPU recommended
python scripts/train_transformer.py --model muril     # GPU recommended
# Comparison and error analysis: run notebooks/04_model_comparison_and_error_analysis.ipynb
python scripts/triplet_stats.py                       # confidence intervals and McNemar tests
```

Checks:

```bash
python scripts/check_splits.py
python scripts/phase1_review.py status
python -m pytest tests
```

All runs use seed 42.

## Metrics

- **Test accuracy, Test macro-F1:** on the held-out test split.
- **3-way agreement (CCR):** share of triplets where all three versions get the same prediction.
- **Flip rate (PFR):** share of triplets where at least one version gets a different prediction.
- **All-3-correct (CCCR):** share of triplets where all three predictions are identical and correct.

## Results

> **Stage 1 note:** the split files were rebuilt to fix tweet-level leakage. The table and artifacts in `results/` are still the frozen pre-rebuild baseline from tag `old-splits-baseline` and have **not** yet been regenerated on the corrected splits (Stage 2). Do not compare them directly with corrected-split experiments.

Percentages. Triplet metrics are over the 68 triplets.

| Model | Test accuracy | Test macro-F1 | 3-way agreement | Flip rate | All-3-correct |
|---|---|---|---|---|---|
| TF-IDF + LogReg | 72.3 | 72.2 | 57.4 | 42.6 | 47.1 |
| TF-IDF + SVM | 72.0 | 71.9 | 55.9 | 44.1 | 47.1 |
| BiLSTM | 66.3 | 66.3 | 32.4 | 67.7 | 27.9 |
| XLM-R | 73.6 | 73.7 | 58.8 | 41.2 | 55.9 |
| MuRIL | 75.2 | 75.2 | 75.0 | 25.0 | 70.6 |

Per-script results are in `results/comparison/model_comparison_per_script.csv`. Bootstrap confidence intervals and McNemar tests (with Holm-adjusted p-values) are in `results/comparison/triplet_ci.csv` and `results/comparison/triplet_mcnemar.csv`.

## Limitations

- There are only 68 triplets, so the intervals are wide (MuRIL 3-way agreement: 75.0%, 95% CI 64.7–85.3).
- Each model was trained once.
- The reported model numbers are still from the pre-rebuild splits (tag `old-splits-baseline`); they will be regenerated after Stage 2. The split files themselves now pass strict tweet/pair/group/text and controlled near-duplicate checks via `scripts/check_splits.py`.