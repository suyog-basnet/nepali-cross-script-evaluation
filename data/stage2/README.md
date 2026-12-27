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
| `unicorn_gold` | [Nepal Border Sentiment Dataset](https://huggingface.co/datasets/unicorn-s/nepal-border-sentiment-dataset), `unicorn_comments_manual_review.csv` | 300 manually reviewed comments; 296 kept | Manual 3-class, single annotator | MIT | **Default real train** |
| `unicorn_silver` | Same dataset, `unicorn_nepal_comments_labelled.csv` | 2,145 auto-labelled comments; 1,806 kept | Silver (auto-labelled), ~63% agreement with gold on matched rows | MIT | Excluded by default (`label_quality=silver_auto`) |
| `kaggle_erabhash` | [Romanized Nepali Sentiment Analysis Dataset](https://www.kaggle.com/datasets/erabhash/romanized-nepali-sentiment-analysis-dataset), `augmented_sentiment_data.csv` | 37,809 rows / 4,085 unique texts, mostly English product reviews; 766 unique Nepali-cue rows kept | Weak user/product labels | CC BY 4.0 | Excluded by default (`label_quality=weak`) |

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
   `@` handles and markdown bold markers; unescape HTML; collapse whitespace.
   Emojis and Devanagari are preserved.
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
   would be removed (0 found).

Result: 3,821 external rows kept (953 NepEMO + 296 Unicorn gold + 1,806
Unicorn silver + 766 Kaggle); **1,249 default-included real rows** (953 NepEMO
+ 296 Unicorn gold). Full dropped rows and reasons are in
`data/stage2/processed/external_exclusions.csv`.

### Kept external data by source, script and sentiment

| Source | Script | Negative | Neutral | Positive | Total |
|---|---|---:|---:|---:|---:|
| NepEMO | romanized | 493 | 178 | 130 | 801 |
| NepEMO | code_mixed | 62 | 40 | 43 | 145 |
| NepEMO | devanagari | 3 | 3 | 1 | 7 |
| Unicorn gold | romanized | 42 | 115 | 46 | 203 |
| Unicorn gold | code_mixed | 5 | 5 | 5 | 15 |
| Unicorn gold | devanagari | 25 | 36 | 17 | 78 |
| Unicorn silver (optional) | romanized / code_mixed / devanagari | 586 / 64 / 374 | 288 / 18 / 141 | 260 / 10 / 65 | 1,134 / 92 / 580 |
| Kaggle weak (optional) | romanized / code_mixed | 303 / 2 | 48 / 1 | 411 / 1 | 762 / 4 |

Default-included real external label counts: 630 negative, 377 neutral,
242 positive.

## Artifacts

All files are written under `data/stage2/processed/`:

| File | Rows | Purpose |
|---|---:|---|
| `external_real_train.csv` | 3,821 | All cleaned external rows (incl. optional silver/weak) with `default_include` flag and `max_eval_cosine` |
| `external_exclusions.csv` | 5,753 | Dropped rows with reason (`conflicting_labels_same_source_priority`, duplicates, exact/near eval overlap, etc.) |
| `train_stage2_real.csv` | 14,258 | 13,009 original train rows + 1,249 default external real rows (no augmentation) |
| `train_stage2_augmented.csv` | 24,856 | Real train + train-only augmented variants (see below) |
| `train_stage2_pairs.csv` | 3,640 | Devanagari↔Romanized pairs for S3 consistency training |
| `stage2_summary.json` | — | Counts, hashes, exclusions, integrity checks |
| `raw_manifest.json` | — | Raw source provenance/hashes |

Columns in `train_stage2_real.csv` / `train_stage2_augmented.csv`:
`id, group_id, text, sentiment, script, source, source_id, label_quality,
default_include, source_language, is_augmented, aug_type, base_id,
variant_index`.

## Train-Only Augmentation

All augmentation is fitted on train data only and preserves the parent label.

1. **Stochastic Devanagari→Romanized transliteration** (`aug_type=translit_stochastic`):
   all 3,640 real train Devanagari rows (3,555 original, including the 1,184
   paired Devanagari rows previously skipped by the Tier-1 clean-NEPSEE mask,
   plus 7 NepEMO and 78 Unicorn gold Devanagari rows) × 2 seeded variants
   (seed 42, `variant_index` 0/1) = **7,280 rows**.
2. **Romanized spelling variants** (`aug_type=spelling_variant`):
   one seeded variant (token probability 0.5) of real Romanized/code-mixed
   train rows where at least one token changed = **3,318 rows**. Rules cover
   `chh↔ch/x`, `aa↔a`, `ee↔i`, `oo↔u`, `sh↔s`, `ph↔f`, `bh↔v`,
   `v/w/b` and `x→chh/ch`, applied only to tokens in a lexicon built from
   train Devanagari transliterations plus a curated Nepali cue list. A static
   English/loanword guard (319 tokens, e.g. `good`, `video`, `love`, `news`,
   `vote`, `phone`, `live`, `movie`) is excluded from both sources and targets
   to avoid corrupting English tokens.

`train_stage2_augmented.csv` = 14,258 real + 7,280 transliteration +
3,318 spelling = **24,856 rows** (verified: augmented labels match parents,
IDs unique, no exact eval overlap).

## S3 Consumption Notes

- `train_stage2_pairs.csv` contains 1,184 existing real train pairs
  (`pair_type=real_pair`, same `group_id`, same label) plus 2,456 synthetic
  transliteration pairs (`pair_type=synthetic_translit`) for every other
  train Devanagari row (including new NepEMO/Unicorn Devanagari rows).
- Pairs cover 3,640 Devanagari rows with labels: 884 negative, 1,198 neutral,
  1,558 positive.
- For consistency training use `text` and `pair_text` with the shared
  `sentiment`; for train-only augmentation use `train_stage2_augmented.csv`
  (default bundle contains only `original_train`, `nepemo` and `unicorn_gold`;
  optional silver/weak rows require rebuilding with `--include-weak`). Keep
  validation/test and the frozen 68 triplets untouched; tune λ and ensembling
  on validation only.

## Caveats

- Unicorn gold is single-annotator and topical (2026 Nepal–India border
  discussion); it is small (296 rows) and included as high-quality but narrow
  data.
- NepEMO labels are Reddit-post level; 145 code-mixed rows and 7 Devanagari
  rows are included alongside 801 Romanized rows. Class balance is skewed
  negative.
- The spelling lexicon is rule-based and can produce plausible but unchecked
  spellings; it never changes sentiment labels. Optional silver/weak sources
  should be used only in ablations with explicit flags.
- This is train-only data for S2; S5 still requires a larger independent
  human-reviewed evaluation set.
