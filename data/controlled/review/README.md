# Human review of Nepali sentiment triplets

Start with [current assignments](current_assignments.csv). Filter by reviewer. Each line shows the original source, three proposed versions, the active sheet and its row number. Record decisions in [round 1](sheets/review_round1.csv) or [round 2](sheets/review_round2.csv). Match `group_id` if a spreadsheet has been sorted. The index is regenerated from the sheets.

The current 70 decisions include 66 from the first round and four revisions from the second. The AI suggestions include both approvals and rejections. Only the latest decision for a group counts. Keep the original IDs, labels, round numbers, AI provenance and assigned reviewer columns.

## Reconcile the wording in the two branches

The [19 wording edits](main_wording_changes.csv) from GitHub commit `10a9af3` touch 17 groups. The [source audit](../../../reports/github_main_audit.json) shows why the verification status needs reconciliation. If the team has already reviewed the revised texts elsewhere, use the original review record to identify the exact versions reviewed and the people who reviewed them. The current sheets still refer to the older wording. To adopt a change from the other branch, enter it in the appropriate `revised_*` field and send it through `needs_revision` for a second reviewer. Keep the model results out of wording decisions.

The following language checks are AI suggestions. Each group still requires a person's decision.

| Group | What to check |
| --- | --- |
| `merged_code_mixed_23753` | The newer `halidinus na dai` separates the original `halnunadai`. Check that the polite request and address to an older brother survive. |
| `merged_nepsee_1944367632049737815:0` | The newer version removes a repeated `को`. Confirm the intended reference to Thailand's leadership. |
| `merged_nepsee_1678795612278644738:0` | The source expresses shock and mourning. Check that the negative label reflects expressed emotion and that `gardai` preserves the sequence of the tribute and condolences. |
| `merged_code_mixed_13002` | The revision replaces `intervew` with `antarbarta`. Check that the strong praise for both the interview and the person's speech remains. |
| `merged_code_mixed_12832` | A polite request for a number can be neutral. Check whether `contact number` provides enough of an English contrast to the Romanized version. |
| `merged_code_mixed_12018` | Check `writing` in the Romanized version and the stronger `best` in the mixed comparison. |
| `merged_code_mixed_14664` | The clause about part 3 is incomplete in all versions. Check whether the positive opinion on part 2 can stand without inferring the missing words. |
| `merged_code_mixed_15099`, `merged_code_mixed_19264`, `merged_nepsee_1898195529768878427:0` | The older mixed versions read as English. Inspect the new versions for natural switches. |
| `merged_code_mixed_23781` | The mixed question is largely English apart from names. A candidate to discuss is `Asbina ra Dipendra ko first interview kina delete gariyo?` |
| `merged_code_mixed_25859` | Both Latin versions rely on the same product name and abbreviation. Decide whether the language contrast is meaningful. |
| `merged_code_mixed_13060` | Repeating content may be a complaint or a factual observation. Record any ambiguity. |
| `merged_nepsee_2028284963439955986:0` | Check whether `fire brigade station bhitra` adds a more specific location than `कोठाभित्र`. |

## What to check

Read the source and all three versions before consulting any suggested verdict. Keep model predictions out of the review. Consider whether each version sounds natural in its intended setting. Check spelling, the use of English, and whether English terms in the Romanized version blur the distinction between forms.

| Column | Enter `Y` only if |
| --- | --- |
| `meaning_ok` | The same claim or opinion is expressed, including negation. |
| `polarity_ok` | All three versions convey the same sentiment. |
| `context_ok` | People, times, places, targets and relevant emojis are preserved. |
| `intensity_ok` | The strength of praise, criticism or sarcasm is comparable. |
| `label_ok` | The source label is justified by all three versions. |

Use `N` for any failed check. Enter `approved` only if every check passes and all three versions read naturally. For `rejected` or `needs_revision`, give a reason and at least one tag in `issue_tags`. Allowed tags are `MISTRANSLATION`, `UNNATURAL`, `AMBIGUOUS`, `SENTIMENT_SHIFT`, `WRONG_LABEL`, `SARCASM` and `OTHER`. Separate multiple tags with a semicolon. Reject a wrong source label. For a fixable wording problem, enter corrected text in `revised_devanagari`, `revised_romanized` or `revised_code_mixed`.

The person who actually checks a decision should enter their name or stable reviewer identifier in `confirmed_by`, including for a rejection. Save as UTF-8 CSV. A name in a cell records the reviewer's attestation. The scripts cannot establish semantic equivalence.

## Manage rounds

Run from the project root using the configured Python environment. After corrections, `revisions` sends revised texts to a different reviewer. `index` refreshes row numbers and source text.

```powershell
python scripts/phase1_review.py revisions
python scripts/phase1_review.py index
python scripts/phase1_review.py status
```

For a larger round, `python scripts/expansion.py --assign` adds the [90 extra AI drafts](../expansion/candidates.csv) to the active review cycle with blank decisions. Run `index` again. Every added group needs a decision before a new freeze. These candidates were selected for draftability from unused reserved sources. Their label balance and short examples can affect estimates.

## Publish the reviewed evaluation

Once all decisions are complete, run the following commands. Finalization checks the approved groups and writes the decision log, reasons, controlled rows and freeze record. The second command audits the new freeze, scores changed text, and updates the report.

```powershell
python scripts/phase1_review.py finalize
python scripts/run_experiments.py --rescore
```

The current local `checkpoints/` directory has the additional neural seeds. If new text must be scored on a fresh checkout with only the published seed-42 weights, `python scripts/run_experiments.py --train` recreates all seeds. A confirmation-only freeze reuses existing predictions.
