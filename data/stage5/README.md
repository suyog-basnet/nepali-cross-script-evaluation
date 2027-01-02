# Stage 5: Independent human-reviewed evaluation set

**Status: blank review sheets prepared, NOT human verified, NOT frozen.**
These sheets are for human drafting and review and **must not be used for final
evaluation, model selection, calibration, training or tuning** until all rows
are reviewed and `scripts/stage5_review.py finalize` succeeds.

No provisional machine-drafted set is included. Do not paste from
`drafts/machine_drafts.tsv` or any other machine draft into the review sheets.
If anyone has already read the machine drafts, assign them rows where they have
not seen the draft or disclose that drafts were seen. If drafts are used after
all, the paper must state that they were machine-drafted.

## What was prepared

- `candidate_pool.csv`: 431 eligible groups from
  `data/controlled/cross_script_source.csv` that are not in the existing frozen
  68 triplets, train/validation/test, or the Stage 2 external training data.
  Exact-text and near-duplicate (char 3-5-gram TF-IDF cosine >= 0.85) checks were
  run against all of those references. One group with duplicate rows per script
  was excluded.
- `candidate_summary.json`: candidate-pool and selection audit.
- `drafts/drafting_sheet.csv`: 90 selected groups (30 negative / 30 neutral /
  30 positive; seed 42).
- `review/sheets/review_round1_reviewer{1..4}.csv`: the same 90 groups split
  across four reviewers (22-23 groups each, label-balanced) with blank text,
  check and confirmation fields.
- `STATUS.json`: machine-readable status (`human_verified: false`, `frozen: false`).

Selection composition: 60 Romanized-only source groups, 17 Devanagari-only source
groups, and 13 already-paired (Devanagari + Romanized) source groups. For the 17
Devanagari-only groups a deterministic Romanized draft is prefilled by a
transliteration rule and marked in `auto_draft_fields=romanized`; a human must
check it and correct it if needed. All 90 `code_mixed` fields and the missing
Devanagari fields must be written by human reviewers.

The existing frozen `data/controlled/` triplets and `data/splits/` are untouched.

## Review workflow

1. Each reviewer edits only their assigned file under
   `data/stage5/review/sheets/review_round1_reviewer{1..4}.csv`. Do not copy
   provisional files over these sheets and do not paste from
   `drafts/machine_drafts.tsv`.
2. Write the missing forms yourselves: all 90 `code_mixed` sentences, the missing
   Devanagari ones, and check/fix the 17 rule-based `romanized` entries. Write
   `code_mixed` the way you would really type it, with English words inside the
   sentence and the meaning and strength of feeling unchanged.
3. Fill the five checks with your own judgment (`y` or `n`): `meaning_ok`,
   `polarity_ok`, `context_ok`, `intensity_ok`, `label_ok`.
4. Replace `Reviewer N` with your name plus a number (for example `Bigya 1`),
   set `status`, and put your name in `confirmed_by`.
   - `approved`: all three texts present, all five checks are `y`, and both
     `reviewer` and `confirmed_by` are filled with a human name.
   - `needs_revision`: provide `revised_devanagari`, `revised_romanized`,
     `revised_code_mixed` (only changed fields are required), plus `reason` and
     at least one `issue_tags` value. Then run:
     ```bash
     .venv/bin/python scripts/stage5_review.py revisions
     ```
     This creates a round-2 sheet assigned to a different reviewer.
   - `rejected`: provide `reason` and at least one `issue_tags` value.
5. Check progress and validation errors:
   ```bash
   .venv/bin/python scripts/stage5_review.py status
   ```
6. After every row is `approved` or `rejected`, finalize:
   ```bash
   .venv/bin/python scripts/stage5_review.py revisions
   .venv/bin/python scripts/stage5_review.py finalize
   ```
   If `revisions` creates a round-2 sheet, a different person must complete it
   before `finalize`. Finalize checks completeness, human confirmation,
   internal duplicates, leakage against train/validation/test, Stage 2 external
   training data and the existing frozen 68 triplets, and verifies that the
   original controlled frozen SHA-256 is unchanged. It writes
   `stage5_triplets_final.csv`, `FROZEN.json`, `stage5_summary.json` and
   `review/triplet_review.csv`.

Allowed `issue_tags` values (separate multiple tags with `;`):
`MISTRANSLATION`, `UNNATURAL`, `AMBIGUOUS`, `SENTIMENT_SHIFT`, `WRONG_LABEL`,
`SARCASM`, `TOXIC`, `ENGLISH_ONLY`, `INCOMPLETE`, `SOURCE_TYPO`,
`NO_CODE_MIX_SWITCH`, `DUPLICATE`, `UNSUPPORTED_SCRIPT`, `OTHER`.

## Rules

- Never modify `data/controlled/cross_script_triplets_final.csv`,
  `data/controlled/FROZEN.json`, `data/splits/`, or existing seed-42 results.
- Do not edit `FROZEN.json` or the status fields by hand to claim a review that
  did not happen. `human_verified: true` is produced only by completed human
  review followed by `scripts/stage5_review.py finalize`.
- Stage 5 is a final independent evaluation set only. It must never be used for
  training, augmentation, tuning, calibration, weighting or model selection.
- Do not report Stage 5 numbers until `data/stage5/FROZEN.json` exists and
  `human_verified` is `true`.
- Stage 6 final evaluation is prepared in `scripts/stage6_evaluate.py` (module
  `src/stage6_eval.py`). It refuses unfrozen/provisional Stage 5 data and writes
  nothing until the human-verified `FROZEN.json` exists; after finalize, run it
  to produce `results/stage6/` without tuning or calibration on Stage 5.
