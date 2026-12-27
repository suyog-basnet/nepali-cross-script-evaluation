# Stage 2: Real Romanized / Code-Mixed Data and Train-Only Augmentation

This directory is a **separate, train-only S2 track**. It does not modify
`data/splits/` or the frozen controlled evaluation set
`data/controlled/cross_script_triplets_final.csv`
(SHA-256 `90ce57f1cbc4c9802d17e3399931c28bb080abc3f7c98d65ba004f9d2f6d8ab8`).
The deterministic builder is `scripts/build_stage2_dataset.py`; all logic lives
in `src/stage2_data.py`.

```bash
.venv/bin/python scripts/build_stage2_dataset.py
# Optional ablation including silver/weak sources:
.venv/bin/python scripts/build_stage2_dataset.py --include-weak
```

## Sources

| Source key | Dataset | Rows used | Labels | License / terms | Role |
|---|---|---|---|---|---|
| `nepemo` | [NepEMO](https://github.com/Sameer67/Nepali-Reddit-NepEMO-) (`labeled_dataset.csv`) | 4,462 Reddit posts total; 955 non-empty non-English `Language` rows loaded; 953 kept | Manual 3-class (0 neutral, 1 positive, 2 negative) | Research/academic use only (no commercial use without permission) | **Default real train** |
| `unicorn_gold` | [Nepal Border Sentiment Dataset](https://huggingface.co/datasets/unicorn-s/nepal-border-sentiment-dataset), `unicorn_comments_manual_review.csv` | 300 manually reviewed comments; 295 kept | Manual 3-class, single annotator | MIT | **Default real train** |
| `unicorn_silver` | Same dataset, `unicorn_nepal_comments_labelled.csv` | 2,145 auto-labelled comments; 1,805 kept | Silver (auto-labelled), ~63% agreement with gold on matched rows | MIT | Excluded by default (`label_quality=silver_auto`) |
| `kaggle_erabhash` | [Romanized Nepali Sentiment Analysis Dataset](https://www.kaggle.com/datasets/erabhash/romanized-nepali-sentiment-analysis-dataset), `augmented_sentiment_data.csv` | 37,809 rows / 4,085 unique texts, mostly English product reviews; 763 unique Nepali-cue rows kept | Weak user/product labels | CC BY 4.0 | Excluded by default (`label_quality=weak`) |

Raw downloads live in `data/stage2/raw/` (not committed; per-file SHA-256
hashes, retrieval date and source metadata are recorded in
`data/stage2/processed/raw_manifest.json`).

Screened and **not** added as new data:

- `nirajpahari/nepali-english-cs-sentiment` (MIT): source of the existing
  `merged_code_mixed_sentiment.csv`; all 10,702 rows match existing corpus
  rows (8,270 train + 2,428 eval), so it would be duplicate data.
- `anynomousresearch/Data`: overlaps the existing Romanized/Devanagari
  transliteration corpus (1,518 rows already present).
- NEmoSen: request-only access, not downloadable.
- Several Devanagari-only sentiment datasets (Titung, Shushant, sand3shog,
  IRIIS, Ajhesh7, Gauurab): no Romanized/code-mixed content, out of primary
  S2 scope.
- `amirpoudel/restaurant-nepali-roman-reviews`: tiny and malformed.

## Cleaning and Leakage Audit

1. **Sanitisation:** strip URLs/`www.`, emails, Reddit `u/` references,
   `@` handles, long digit runs (9+ digits: phone/order IDs) and markdown bold
   markers; unescape HTML; collapse whitespace. Emojis and Devanagari are
   preserved. Short numbers/years (e.g. 2081) are kept.
2. **Validity:** drop empty/non-letter texts, normalised length < 2, invalid
   labels, and texts with no Devanagari/Latin script.
3. **Normalised dedup + conflicts:** deduplicate on `normalize_text` with
   priority `nepemo > unicorn_gold > unicorn_silver > kaggle_erabhash`.
   If the highest-priority tier has conflicting labels for the same normalised
   text, the whole group is dropped (25 rows across NepEMO/gold/silver/Kaggle).
4. **Eval/controlled leakage:** exact normalised overlap and char 3–5-gram
   TF-IDF cosine >= 0.85 against validation + test + controlled source +
   frozen triplets are removed. Result: 1 exact and 2 near-duplicate rows
   dropped (max kept cosine 0.8455).
5. **Existing train overlap:** exact normalised duplicates of existing train
   are removed (0 found) and near-duplicates with cosine >= 0.85 against the
   13,009 existing train texts are removed too (5 rows: 1 Unicorn gold,
   1 silver, 3 Kaggle weak; max kept cosine 0.8219).

Result: **3,816 external rows kept** (953 NepEMO + 295 Unicorn gold + 1,805
Unicorn silver + 763 Kaggle); **1,248 default-included real rows** (953 NepEMO
+ 295 Unicorn gold). Full dropped rows and reasons are in
`data/stage2/processed/external_exclusions.csv`; per-source counts are in
`data/stage2/processed/stage2_source_summary.csv`.

### Kept external data by source

| Source | Loaded | Kept | Romanized | Code-mixed | Devanagari | Negative | Neutral | Positive |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| NepEMO | 955 | 953 | 801 | 145 | 7 | 558 | 221 | 174 |
| Unicorn gold | 300 | 295 | 202 | 15 | 78 | 72 | 155 | 68 |
| Unicorn silver (optional) | 2,145 | 1,805 | 1,133 | 92 | 580 | 1,024 | 446 | 335 |
| Kaggle weak (optional) | 6,174* | 763 | 759 | 4 | 0 | 305 | 49 | 409 |
| **Total** | **9,574** | **3,816** | **2,895** | **256** | **665** | **1,959** | **871** | **986** |

\*Kaggle loaded rows are after keeping valid labels and preferring rows with at
least one Nepali cue token from the 37,809-row file (4,085 unique texts).
Default-included real external label counts: 630 negative, 376 neutral,
242 positive.

## Artifacts

All files are written under `data/stage2/processed/`:

| File | Rows | Purpose |
|---|---:|---|
| `external_real_train.csv` | 3,816 | All cleaned external rows (incl. optional silver/weak) with `default_include` flag, `max_eval_cosine`, `max_train_cosine` |
| `external_exclusions.csv` | 5,758 | Dropped rows with reason (`conflicting_labels_same_source_priority`, duplicates, exact/near eval/controlled overlap, near existing-train overlap, etc.) |
| `stage2_source_summary.csv` | 4 | Per-source counts, script/label distributions, licences and exclusion reasons |
| `train_stage2_real.csv` | 14,257 | 13,009 original train rows + 1,248 default external real rows (no augmentation) |
| `train_stage2_augmented.csv` | 24,855 | Real train + train-only augmented variants (see below) |
| `train_stage2_pairs.csv` | 3,640 | Devanagari↔Romanized pairs for S3 consistency training |
| `stage2_summary.json` | — | Counts, hashes, exclusions, integrity checks |
| `raw_manifest.json` | — | Raw source provenance/hashes |

Columns in `train_stage2_real.csv` / `train_stage2_augmented.csv`:
`id, group_id, text, sentiment, script, source, source_group, source_id,
label_quality, default_include, original_language, original_script,
is_augmented, aug_type, base_id, parent_id, variant_index, seed`.
`source_group` is the dataset family (`nepemo`, `unicorn`, `kaggle_erabhash`,
`original_train`); `original_language` is raw source language metadata where
available (NepEMO `Language`, otherwise blank); `original_script` is script
detected on raw pre-sanitised text. `parent_id` is the source row ID for every
row (equal to `id` for real rows) and `seed` is the RNG seed used for augmented
rows (`-1` for real rows).

## Train-Only Augmentation

All augmentation is fitted on train data only and preserves the parent label.

1. **Stochastic Devanagari→Romanized transliteration** (`aug_type=translit_stochastic`):
   all 3,640 real train Devanagari rows (3,555 original, including the 1,184
   paired Devanagari rows previously skipped by the Tier-1 clean-NEPSEE mask,
   plus 7 NepEMO and 78 Unicorn gold Devanagari rows) × 2 seeded variants
   (`seed` 42/43, `variant_index` 0/1) = **7,280 rows**.
2. **Romanized spelling variants** (`aug_type=spelling_variant`):
   one seeded variant (`seed` 42, token probability 0.5) of real
   Romanized/code-mixed train rows where at least one token changed =
   **3,318 rows**. Rules cover `chh↔ch/x`, `aa↔a`, `ee↔i`, `oo↔u`,
   `sh↔s`, `ph↔f`, `bh↔v`, `v/w/b` and `x→chh/ch`, applied only to tokens
   in a lexicon built from train Devanagari transliterations plus a curated
   Nepali cue list. A static English/loanword guard (319 tokens, e.g. `good`,
   `video`, `love`, `news`, `vote`, `phone`, `live`, `movie`) is excluded from
   both sources and targets to avoid corrupting English tokens.

`train_stage2_augmented.csv` = 14,257 real + 7,280 transliteration +
3,318 spelling = **24,855 rows** (verified: augmented labels match parents,
`parent_id`/`base_id` valid, seeds valid, IDs unique, no exact eval overlap).

## S3 Consumption Notes

- `train_stage2_pairs.csv` contains 1,184 existing real train pairs
  (`pair_type=real_pair`, same `group_id`, same label) plus 2,456 synthetic
  transliteration pairs (`pair_type=synthetic_translit`) for every other
  train Devanagari row (including new NepEMO/Unicorn Devanagari rows). It is
  produced by `build_pair_table()` in `src/stage2_data.py`.
- Pairs cover 3,640 Devanagari rows with labels: 884 negative, 1,198 neutral,
  1,558 positive.
- For consistency training use `text` and `pair_text` with the shared
  `sentiment`; for train-only augmentation use `train_stage2_augmented.csv`
  (default bundle contains only `original_train`, `nepemo` and `unicorn_gold`;
  optional silver/weak rows require rebuilding with `--include-weak`). Keep
  validation/test and the frozen 68 triplets untouched; tune λ and ensembling
  on validation only.
- `scripts/train_stage3_consistency.py` (module `src/stage3_consistency.py`)
  consumes these artifacts. It forms three views per pair: the Devanagari
  source, the paired Romanized text, and a train-only stochastic transliteration
  variant from `train_stage2_augmented.csv`; remaining augmented rows are
  unpaired CE examples. Generalized three-way JS (`lambda` grid 0.1–2.0) is
  selected on validation only via `scripts/select_stage3_lambda.py`; outputs
  live under `results/stage3/` and `checkpoints/stage3/`.

## Caveats

- Unicorn gold is single-annotator and topical (2026 Nepal–India border
  discussion); it is small (295 rows) and included as high-quality but narrow
  data.
- NepEMO labels are Reddit-post level; 145 code-mixed rows and 7 Devanagari
  rows are included alongside 801 Romanized rows. Class balance is skewed
  negative.
- The spelling lexicon is rule-based and can produce plausible but unchecked
  spellings; it never changes sentiment labels. Optional silver/weak sources
  should be used only in ablations with explicit flags.
- This is train-only data for S2; S5 still requires a larger independent
  human-reviewed evaluation set.
