# Dataset provenance

The project combines three public corpora. Their raw row counts refer to different units. The [membership snapshot](../data/protocol/snapshot_f3958be.csv) records the earlier project cleaning decisions, and the [exclusion log](../data/protocol/exclusions.csv) lists 102 further removals. Source IDs are strings throughout, including long tweet IDs.

| Local file | Rows | Public source and match |
| --- | --- | --- |
| [nepsee.csv](../data/raw/nepsee.csv) | 3,189 sentences | All CSV records matched [the NEPSEE benchmark](https://github.com/Nyvora-Vision-Labs/NEPSEE-A-Nepali-Sentiment-Emotion-and-Explanation-Dataset/blob/c8a2ba07143f2db37eef1398db88440827b5779d/data/benchmark/nepsee_sentiment.csv), including `item_id`, `sentence_text`, `label3`, `tweet_id` and the original assignment. |
| [romanized_sentiment.csv](../data/raw/romanized_sentiment.csv) | 1,518 pairs | All `Comment`, `Devnagri` and label fields matched the [whole NepaliXlit dataset](https://github.com/anynomousresearch/Data/tree/4d67652007b06c4441d1da476a3a9c4ac0431ba3) in row order after mapping labels and normalizing CRLF in two comments. Local IDs run from 1 to 1,518. |
| [merged_code_mixed_sentiment.csv](../data/raw/merged_code_mixed_sentiment.csv) | 10,702 comments | The set of all 10,702 distinct `(id, text, sentiment)` records matched the union of `train.tsv`, `val.tsv` and `test.tsv` in [Pahari and Shimada's release](https://github.com/nirajpahari/nepali-english-cs-sentiment/tree/5237cf1ef935d946e87ef869fa5894196e58d262). Row order differs. |

## Interpreting each source

* [Baral, Nepal and Basnet](https://arxiv.org/abs/2610.19190) published agreed sentiment labels from two annotators. The project uses `label3`. The source release groups its 2,381 tweets correctly. Tweet leakage arose during the earlier combined project split. The new fold assignments serve this merged study, so its scores are specific to this protocol.
* [Patel, Dhami, Sherpa and Khadka](https://aclanthology.org/2026.chipsal-1.12/) collected Romanized social-media comments. The release documents neutral = 0, positive = 1 and negative = 2. NepaliXlit produced the Devanagari transliterations. Both versions inherit the comment label. The ordinary test set has 148 of these pairs after the project split and exclusions.
* [Pahari and Shimada](https://aclanthology.org/2023.calcs-1.3/) describe the Nepali–English YouTube corpus. The public split sizes are 8,561, 1,071 and 1,070. The combined study uses its own partition assignments. The word-list language categories in the report are analysis aids and carry no human validation.

## Local SHA-256 after CRLF to LF conversion

```text
6161448c35d4679f3bdbf2906c80bf98702fa66de5abc779725e8471c3d1ac42  nepsee.csv
a339cab9c3d99b5bd213a543c2cb9c4441c93dd23e6145da87e62bb83f8f58a0  romanized_sentiment.csv
e2ef6d89fb610a57bd4bfb4d664ec590c5433a6d32f1603d9f8154500b873b71  merged_code_mixed_sentiment.csv
```
