# Old-splits baseline (pre-Stage-1)

Stage 0 freezes the repository state before the tweet-level split rebuild.

- Git tag: `old-splits-baseline` (annotated), pointing at commit `9e1fc24`.
- Old split files are preserved in that tag:

| Split | Rows | SHA-256 (LF-normalised) |
|---|---|---|
| Train | 13,060 | `602dd34e6688801073ec695affe6344314fc4b8480a6f1bbaacd56352e40477c` |
| Validation | 1,630 | `d5d09108887128a29d2315c9b68cdb6ab459128d21a92e9c949d56c2fa4d199c` |
| Test | 1,637 | `485cfde5d6afe5c382a1f4223cd2e2f389a7dae040bf0a40a656f3f705ef1c57` |

The old splits had known NepSee tweet-level overlap: 114 shared tweet IDs
between train and validation, 103 between train and test, and 15 between
validation and test. The controlled triplet evaluation was still clean of
exact group/text overlap.

The metrics and artifacts stored at `old-splits-baseline` are the pre-rebuild
baseline for comparison after Stage 2 re-runs all models on the corrected
splits:

| Model | Test accuracy | Test macro-F1 | 3-way agreement | Flip rate | All-3-correct |
|---|---|---|---|---|---|
| TF-IDF + LogReg | 72.3 | 72.2 | 57.4 | 42.6 | 47.1 |
| TF-IDF + SVM | 72.0 | 71.9 | 55.9 | 44.1 | 47.1 |
| BiLSTM | 66.3 | 66.3 | 32.4 | 67.7 | 27.9 |
| XLM-R | 73.6 | 73.7 | 58.8 | 41.2 | 55.9 |
| MuRIL | 75.2 | 75.2 | 75.0 | 25.0 | 70.6 |

Inspect any old artifact with, for example:

```bash
git show old-splits-baseline:results/baselines/baseline_comparison.csv
git show old-splits-baseline:results/comparison/model_comparison_overall.csv
```

Do not compare new corrected-split results against the old numbers as if they
were measured on the same test set.
