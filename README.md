# Cross-Script Consistency of Nepali Sentiment Models

Do sentiment models give the same prediction when the same Nepali sentence is written in Devanagari, in Romanized Nepali, or in Nepali-English code-mixed form? This repository trains TF-IDF, BiLSTM, XLM-R and MuRIL classifiers (Positive / Neutral / Negative) and measures how consistent their predictions are across the three writing forms.

## Data

| Split | Rows |
|---|---|
| Train | 13,009 |
| Validation | 1,614 |
| Test | 1,623 |

The splits are in `data/splits/` and are rebuilt deterministically by `scripts/rebuild_splits.py` (seed 42). The split unit is the canonical source cluster: one cluster per original NepSee tweet (all of its sentences), one per Romanized/Devanagari pair, one per code-mixed row, and exact-text merged groups are kept together. All clusters touching the 500-group reserved controlled-evaluation source pool are excluded, as are near-duplicates (char 3-5-gram TF-IDF cosine >= 0.85) of that pool or the frozen triplets; the remaining clusters are split 80/10/10 stratified on majority sentiment. Code-mixed rows are stored with the `romanized` script label. The earlier leaky baseline is preserved at tag `old-splits-baseline` (see `reports/old_splits_baseline.md`).

The controlled evaluation set (`data/controlled/cross_script_triplets_final.csv`) has 68 triplets (204 sentences): the same sentence in Devanagari, Romanized and code-mixed form, with one sentiment label. The triplets were drafted with an LLM, then reviewed and edited by four team members; the 19 post-review wording edits are listed in `data/controlled/review/post_review_edits.csv`. The set is frozen with a SHA-256 hash in `data/controlled/FROZEN.json`, which `src/cross_script_eval.py` checks before every evaluation. It is never used for training or tuning.

### Stage 2: Real Romanized/code-mixed data (train-only track)

`data/stage2/` is a separate S2 track built by `scripts/build_stage2_dataset.py` (module `src/stage2_data.py`); it never edits `data/splits/` or the frozen triplets. It adds 953 manually labelled NepEMO Reddit rows and 295 manually reviewed Nepal Border YouTube comments (1,248 real external rows), with silver/weak sources excluded by default and audited in `data/stage2/processed/`. Filtering removes exact/near-duplicates (cosine ≥ 0.85) against validation/test/controlled/triplets and against existing train, plus label conflicts; URLs, handles, emails and 9+ digit phone/order IDs are sanitised. `train_stage2_real.csv` has 14,257 rows; `train_stage2_augmented.csv` has 24,855 rows after train-only augmentation (3,640 Devanagari rows × 2 stochastic transliterations = 7,280; 3,318 Romanized spelling variants with an English loanword guard), with provenance columns `aug_type, base_id, parent_id, variant_index, seed`; `train_stage2_pairs.csv` has 3,640 Devanagari↔Romanized pairs for S3 consistency training. Details, licences, leakage audit and schema (`source_group`, `original_language`, `original_script`) are in `data/stage2/README.md`; counts/hashes are in `reports/stage2_summary.json` and `reports/stage2_source_summary.csv`. External raw downloads are in `data/stage2/raw/` (not committed) with SHA-256 provenance in `data/stage2/processed/raw_manifest.json`.

### Stage 3: Three-way JS consistency training (train-only)

`scripts/train_stage3_consistency.py` (module `src/stage3_consistency.py`) is a separate S3 training track. It reads only the Stage 2 train-only tables and builds 17,650 records: 3,640 paired records with three aligned views `(Devanagari source, paired Romanized text, train-only stochastic transliteration variant)` plus 14,010 unpaired augmented rows (24,930 view-examples), after removing pooled rows used as pair views. The objective applies cross-entropy to every view plus a generalized three-way Jensen–Shannon divergence penalty with `lambda` in `[0.1, 2.0]` (validation grid: 0.1, 0.25, 0.5, 1.0, 1.5, 2.0). Stage 3 writes to `results/stage3/dl/` and `checkpoints/stage3/`, validates provenance and exact eval/triplet isolation before training, early-stops on validation macro-F1, and selects lambda only from validation metrics via `scripts/select_stage3_lambda.py` (test/triplet metrics are never used for tuning). Existing baseline outputs and `scripts/train_transformer.py` are unchanged.

### Stage 5: Independent human-reviewed evaluation set (prepared; pending review)

`scripts/stage5_review.py` (module `src/stage5_eval.py`) builds a new independent evaluation pool under `data/stage5/` from controlled-source groups not used in the frozen 68 triplets, train/validation/test, or Stage 2 external training data. It selects 90 groups (30 per label, seed 42) and writes four label-balanced review sheets. The sheets are **not human verified** and are not frozen (`data/stage5/STATUS.json`: `human_verified: false`). Human annotators must complete all three script forms and checks, then run `scripts/stage5_review.py finalize`; only after that does `data/stage5/FROZEN.json` exist. A provisional machine-drafted set (`scripts/stage5_provisional.py`, outputs under `data/stage5/provisional/`) fills missing forms and flags generated fields in `auto_draft_fields`; it remains **NOT human verified** (`human_verified: false`, `provisional: true`) and does not create `data/stage5/FROZEN.json`. Stage 5 is evaluation-only and is never used for training, augmentation, tuning, calibration or model selection. See `data/stage5/README.md` for the review workflow.

### Stage 6: Final evaluation on the frozen Stage 5 set (script prepared; not run)

`scripts/stage6_evaluate.py` (module `src/stage6_eval.py`) is the final evaluation entry point for the independent Stage 5 set. It **refuses to run** and writes nothing unless `data/stage5/FROZEN.json` exists with `human_verified: true`, is not provisional, has a matching Stage 5 SHA-256, passes Stage 5 triplet validation and leakage checks, and the original controlled frozen triplets SHA-256 is still `90ce57f1cbc4c9802d17e3399931c28bb080abc3f7c98d65ba004f9d2f6d8ab8`. It evaluates saved Stage 5 predictions from `--pred-dir` or runs inference from frozen checkpoints, applies the fixed Stage 4 weights/calibration from `results/stage4/selected_config.json` without any tuning on Stage 5, and writes `results/stage6/` (comparison, per-script/label tables, group-cluster bootstrap CIs, paired McNemar/Holm significance tests, predictions, `metrics.json`, `stage6_config.json`). Not run yet because Stage 5 is still unfrozen.

## Repository layout

| Path | Contents |
|---|---|
| `data/` | Raw, processed and split data; controlled triplets, freeze record and review records |
| `notebooks/` | `01` data preparation and `02` earlier SVM baseline (archived: do not re-run on the current splits), `03` TF-IDF baselines (Logistic Regression, SVM) and `04` model comparison and error analysis (current pipeline) |
| `scripts/` | Model training, triplet statistics, split rebuilding (`rebuild_splits.py`), data preparation and strict data checks (`check_splits.py`) |
| `src/` | `cross_script_eval.py` (data loading, freeze check, metrics), `split_utils.py` (source-aware split helpers), `stats.py` (bootstrap intervals, McNemar tests), `stage2_data.py` (S2 real data + train-only augmentation), `stage3_consistency.py` (S3 three-view JS consistency records/loss and validation-only lambda selection), `stage4_ensemble.py` (validation-only ensemble/calibration helpers), `stage5_eval.py` (S5 independent evaluation-set preparation/review helpers), `stage6_eval.py` (S6 frozen-Stage-5 evaluation helpers) |
| `results/` | `baselines/`, `dl/`, `comparison/`, `stage3/`, `stage4/`, `figures/` (`stage6/` is created only after Stage 5 is frozen) |
| `tests/` | Unit/integration tests for `src/stats.py`, `src/cross_script_eval.py`, `src/split_utils.py`, transliteration, Stage 2 data, Stage 3 consistency, Stage 4 ensemble/calibration, Stage 5 evaluation-set helpers and Stage 6 frozen-set evaluation helpers |

## Setup

```bash
pip install -r requirements.txt
```

## Running

```bash
# Rebuild leak-free grouped splits (dry run by default; --apply writes them)
python scripts/rebuild_splits.py --apply
# Build separate Stage 2 train-only real data + augmentation artifacts
python scripts/build_stage2_dataset.py
# TF-IDF baselines: run notebooks/03_baselines_logreg_svm.ipynb
python scripts/train_bilstm.py
python scripts/train_transformer.py --model xlmr      # GPU recommended
python scripts/train_transformer.py --model muril     # GPU recommended
# Optional cross-script interventions and ensembles
python scripts/train_transformer.py --model muril --translit-aug
python scripts/train_transformer.py --model muril --consistency-lambda 1.0
python scripts/ensemble_models.py --models muril_translit xlmr_translit muril_consistency_l1 \
  --weighting val_f1 --weight-power 2.0 --out-name ensemble_neural
# Stage 3: three-view JS consistency on Stage 2 data (GPU recommended)
# Each pair uses (Devanagari source, paired Romanized, augmented translit variant)
for lam in 0.1 0.25 0.5 1.0 1.5 2.0; do
  python scripts/train_stage3_consistency.py --model muril --consistency-lambda "$lam"
done
python scripts/select_stage3_lambda.py \
  --results-dir results/stage3/dl --out results/stage3/lambda_tuning.csv \
  --best-out results/stage3/best_lambda.json
# Stage 5 independent evaluation set (prepared; pending human review)
python scripts/stage5_review.py prepare                  # build pool + unverified review sheets
python scripts/stage5_provisional.py                     # machine-draft missing forms (provisional, NOT human verified)
python scripts/stage5_review.py status                   # check review progress/errors
python scripts/stage5_review.py revisions                # create round-2 sheets after needs_revision
python scripts/stage5_review.py finalize                 # freeze only after full human review
# Stage 6 final evaluation on frozen human-verified Stage 5 (refuses until FROZEN.json exists)
# Precomputed predictions: --pred-dir with <model>.csv / <model>_stage5.csv (optionally prob_* columns)
python scripts/stage6_evaluate.py --skip-inference --pred-dir path/to/stage5_predictions \
  --models muril_translit xlmr_translit muril_consistency_l1 muril_s3_consistency_l0.5 \
  --out-dir results/stage6
# Or run inference from frozen checkpoints on a machine with the checkpoints (GPU recommended)
python scripts/stage6_evaluate.py --out-dir results/stage6
# Comparison and error analysis: run notebooks/04_model_comparison_and_error_analysis.ipynb
python scripts/triplet_stats.py                       # confidence intervals and McNemar tests
python scripts/generate_paper_tables.py               # full comparison/significance tables
python scripts/generate_paper_figures.py              # paper figures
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

All numbers below are on the leak-free rebuilt splits (13,009 train / 1,614 validation / 1,623 test), not the old pre-rebuild baseline. Percentages; triplet metrics are over the 68 triplets.

| Model | Test accuracy | Test macro-F1 | 3-way agreement | Flip rate | All-3-correct |
|---|---|---|---|---|---|
| TF-IDF + LogReg | 71.0 | 70.8 | 58.8 | 41.2 | 51.5 |
| TF-IDF + SVM | 70.8 | 70.6 | 58.8 | 41.2 | 51.5 |
| BiLSTM | 66.7 | 66.7 | 47.1 | 52.9 | 35.3 |
| BiLSTM-BPE | 66.1 | 66.2 | 44.1 | 55.9 | 32.4 |
| XLM-R | 70.1 | 69.8 | 58.8 | 41.2 | 58.8 |
| XLM-R + Translit | 71.6 | 71.5 | 76.5 | 23.5 | 72.1 |
| XLM-R + Consistency (L1) | 71.7 | 71.4 | 70.6 | 29.4 | 69.1 |
| MuRIL | 68.9 | 68.7 | 72.1 | 27.9 | 67.6 |
| MuRIL + Translit | 72.4 | 72.4 | 77.9 | 22.1 | 73.5 |
| MuRIL + Consistency (L1) | 71.8 | 71.7 | 79.4 | 20.6 | 75.0 |
| MuRIL + Translit (Tuned) | 73.6 | 73.4 | 77.9 | 22.1 | 73.5 |
| Ensemble (Neural) | 75.2 | 75.1 | 83.8 | 16.2 | 77.9 |
| Ensemble (Tier 2 All) | 76.2 | 76.0 | 83.8 | 16.2 | 77.9 |

Per-script results are in `results/comparison/model_comparison_per_script.csv`; disaggregated source results and significance tests are in `results/comparison/test_disaggregated_by_source.csv` and `results/comparison/significance_tests.csv`. Bootstrap confidence intervals and McNemar tests across all 13 models are in `results/comparison/triplet_ci.csv` and `results/comparison/triplet_mcnemar.csv`.

## Limitations

- There are only 68 triplets, so the intervals are wide (MuRIL 3-way agreement: 72.1%, 95% CI 61.8–82.4).
- Each model was trained once.
- The controlled triplet source pool, near-duplicates around it, and all clusters sharing a source identity across splits were removed during the leak-free split rebuild; `scripts/check_splits.py` verifies no shared source tweets/groups/texts and no controlled overlap.
