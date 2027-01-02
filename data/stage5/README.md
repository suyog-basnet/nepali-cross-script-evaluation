# Stage 5: Independent human-reviewed evaluation set

**Status: prepared, NOT human verified, NOT frozen.**
These sheets are an unverified drafting/review template and **must not be used for
final evaluation, model selection, calibration, training or tuning** until all
rows are reviewed and `scripts/stage5_review.py finalize` succeeds.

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
  across four reviewers (22-23 groups each, label-balanced).
- `STATUS.json`: machine-readable status (`human_verified: false`, `frozen: false`).

Selection composition: 60 Romanized-only source groups, 17 Devanagari-only source
groups, and 13 already-paired (Devanagari + Romanized) source groups. For the 17
Devanagari-only groups a deterministic Romanized draft is prefilled and marked in
`auto_draft_fields=romanized`; it is unverified and must be corrected if needed.
`code_mixed` is always blank and must be drafted by a human.

The existing frozen `data/controlled/` triplets and `data/splits/` are untouched.

## Review workflow

1. Each reviewer opens their assigned file under `data/stage5/review/sheets/`.
   Edit the `devanagari`, `romanized` and `code_mixed` columns so all three forms
   are present, natural and semantically equivalent. Use the `source_*` columns
   for context. Replace `Reviewer N` with your real name or initials.
2. Fill the five checks with `y` or `n`: `meaning_ok`, `polarity_ok`,
   `context_ok`, `intensity_ok`, `label_ok`.
3. Set `status` to one of:
   - `approved`: all three texts present, all five checks are `y`, and both
     `reviewer` and `confirmed_by` are filled with a human name. If
     `auto_draft_fields` is non-empty, check that field carefully before confirming.
   - `needs_revision`: provide `revised_devanagari`, `revised_romanized`,
     `revised_code_mixed` (only changed fields are required), plus `reason` and
     at least one `issue_tags` value. Then run:
     ```bash
     .venv/bin/python scripts/stage5_review.py revisions
     ```
     This creates a round-2 sheet assigned to a different reviewer.
   - `rejected`: provide `reason` and at least one `issue_tags` value.
4. Check progress and validation errors:
   ```bash
   .venv/bin/python scripts/stage5_review.py status
   ```
5. After every row is `approved` or `rejected`, finalize:
   ```bash
   .venv/bin/python scripts/stage5_review.py finalize
   ```
   Finalize checks completeness, human confirmation, internal duplicates, leakage
   against train/validation/test, Stage 2 external training data and the existing
   frozen 68 triplets, and verifies that the original controlled frozen SHA-256 is
   unchanged. It writes `stage5_triplets_final.csv`, `FROZEN.json`,
   `stage5_summary.json` and `review/triplet_review.csv`.

Allowed `issue_tags` values (separate multiple tags with `;`):
`MISTRANSLATION`, `UNNATURAL`, `AMBIGUOUS`, `SENTIMENT_SHIFT`, `WRONG_LABEL`,
`SARCASM`, `TOXIC`, `ENGLISH_ONLY`, `INCOMPLETE`, `SOURCE_TYPO`,
`NO_CODE_MIX_SWITCH`, `DUPLICATE`, `UNSUPPORTED_SCRIPT`, `OTHER`.

## Rules

- Never modify `data/controlled/cross_script_triplets_final.csv`,
  `data/controlled/FROZEN.json`, `data/splits/`, or existing seed-42 results.
- Stage 5 is a final independent evaluation set only. It must never be used for
  training, augmentation, tuning, calibration, weighting or model selection.
- Do not report Stage 5 numbers until `data/stage5/FROZEN.json` exists and
  `human_verified` is `true`.
