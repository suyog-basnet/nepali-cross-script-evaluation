# Does a Nepali sentiment prediction survive a change in writing form?

**Provisional controlled evaluation · 68 opinions · 1,624 ordinary test rows**

Linear SVM had the highest ordinary test Macro-F1 (72.02%). MuRIL + augmentation most often classified all three versions correctly (66.67%). On the 148 pairs within the ordinary test set, Logistic regression classified both versions correctly most often (47.97%). The controlled versions and labels still need human confirmation. Treat all triplet estimates as exploratory.

[Explore each opinion and its predictions](explorer.html)

## Model comparison

We asked whether a model assigns the same sentiment to a Nepali opinion when its spelling, script and use of English vary. [Conneau et al. (2020)](https://aclanthology.org/2020.acl-main.747/) trained XLM-R on a multilingual corpus covering 100 languages. [Khanuja et al. (2021)](https://arxiv.org/abs/2103.10730) used translated and transliterated pairs in MuRIL pretraining. These designs motivate comparing cross-script behavior, although the present experiment cannot isolate the effect of pretraining data.

| Model | Val F1 | Test accuracy | Test F1 | CCR ↑ | PFR ↓ | CCCR ↑ | CCCR 95% CI |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Logistic regression | 72.08% | 72.04% | 71.94% | 47.06% | 52.94% | 39.71% | 27.94% to 51.47% |
| Linear SVM | 71.74% | 72.17% | 72.02% | 45.59% | 54.41% | 41.18% | 29.41% to 52.94% |
| BiLSTM | 68.34% | 67.71% | 67.66% | 37.25% | 62.75% | 31.37% | 22.55% to 40.20% |
| XLM-R | 65.99% | 68.66% | 68.23% | 50.49% | 49.51% | 49.51% | 38.73% to 60.29% |
| MuRIL | 68.76% | 68.99% | 68.71% | 70.59% | 29.41% | 65.20% | 54.90% to 75.00% |
| MuRIL + augmentation | 67.96% | 70.18% | 69.67% | 71.57% | 28.43% | 66.67% | 55.88% to 76.96% |

F1 is the unweighted mean over negative, neutral and positive. Each model's scores are arithmetic means over seeds 42, 43, 44. The linear models use the same validation-selected configuration across seeds. Each neural run uses its best validation epoch. [Per-run counts](../results/comparison/by_run.csv) and [between-seed standard deviations](../results/comparison/models.csv) accompany the means.

* **CCR** counts opinions with identical predictions in all three forms.
* **PFR** counts opinions with at least one change. It equals 1 − CCR.
* **CCCR** counts opinions where every form receives the gold label. The gap between CCR and CCCR measures consistent errors.

All three rates use 68 as the denominator per run. Ordinary accuracy counts individual examples on a different sample. Subtracting CCCR from that accuracy would conflate the change of sample with the requirement to get three examples right.

![Agreement and correct agreement](../results/figures/consistency.png)

### Variation across training seeds

Values are percentages, reported as mean ± sample standard deviation. The first four metrics use the ordinary test set. All runs share the same split, so these deviations measure training variability under that assignment.

| Model | Accuracy | Macro-precision | Macro-recall | Macro-F1 | CCCR |
| --- | --- | --- | --- | --- | --- |
| Logistic regression | 72.04 ± 0.00 | 72.12 ± 0.00 | 71.84 ± 0.00 | 71.94 ± 0.00 | 39.71 ± 0.00 |
| Linear SVM | 72.17 ± 0.00 | 72.16 ± 0.00 | 71.95 ± 0.00 | 72.02 ± 0.00 | 41.18 ± 0.00 |
| BiLSTM | 67.71 ± 0.92 | 67.97 ± 0.90 | 67.54 ± 0.98 | 67.66 ± 0.97 | 31.37 ± 2.25 |
| XLM-R | 68.66 ± 1.48 | 68.84 ± 1.16 | 68.65 ± 1.33 | 68.23 ± 1.84 | 49.51 ± 4.49 |
| MuRIL | 68.99 ± 0.90 | 69.15 ± 0.35 | 68.81 ± 1.12 | 68.71 ± 0.83 | 65.20 ± 2.25 |
| MuRIL + augmentation | 70.18 ± 1.01 | 70.28 ± 0.66 | 69.76 ± 1.21 | 69.67 ± 1.24 | 66.67 ± 2.25 |

## Where predictions change

Each cell below gives accuracy / Macro-F1 on the same 68 opinions.

| Model | Devanagari | Romanized | Code Mixed |
| --- | --- | --- | --- |
| Logistic regression | 69.12% / 67.46% | 63.24% / 63.84% | 66.18% / 66.38% |
| Linear SVM | 69.12% / 67.71% | 64.71% / 64.99% | 66.18% / 66.38% |
| BiLSTM | 61.27% / 60.95% | 58.33% / 58.42% | 65.69% / 65.84% |
| XLM-R | 91.67% / 91.64% | 61.27% / 59.96% | 74.02% / 73.95% |
| MuRIL | 89.71% / 89.40% | 72.06% / 71.98% | 77.45% / 76.68% |
| MuRIL + augmentation | 88.24% / 88.11% | 74.51% / 74.14% | 81.37% / 80.29% |

XLM-R's accuracy differs by 30.39 percentage points between Devanagari and Romanized text. The corresponding difference is 17.65 points for MuRIL. The following table tracks how often each pair of predictions disagrees, including changes between two incorrect labels.

| Model | Dev–Roman | Dev–mixed | Roman–mixed | All agree but wrong |
| --- | --- | --- | --- | --- |
| Logistic regression | 47.06% | 36.76% | 29.41% | 7.35% |
| Linear SVM | 47.06% | 36.76% | 30.88% | 4.41% |
| BiLSTM | 51.47% | 50.49% | 30.39% | 5.88% |
| XLM-R | 43.14% | 23.04% | 37.25% | 0.98% |
| MuRIL | 25.00% | 19.61% | 17.65% | 5.39% |
| MuRIL + augmentation | 21.57% | 16.67% | 20.10% | 4.90% |

Pairwise flips count each disagreement between the two named forms once per opinion. A single opinion can contribute to multiple columns. [Form comparison](../results/figures/forms.png) · [Errors by run and group](../results/comparison/errors.csv)

### Which changes cost a correct prediction?

Reading from Devanagari to Romanized, each model contributes 68 opinions × 3 seeds. Each observation falls in at most one of the three flip columns. The rate divides their sum by 204. The same opinions recur across seeds, so these are descriptive counts.

| Model | Correct → wrong | Wrong → correct | Both wrong, changed | Flip rate |
| --- | --- | --- | --- | --- |
| Logistic regression | 51 | 39 | 6 | 47.06% |
| Linear SVM | 48 | 39 | 9 | 47.06% |
| BiLSTM | 49 | 43 | 13 | 51.47% |
| XLM-R | 73 | 11 | 4 | 43.14% |
| MuRIL | 43 | 7 | 1 | 25.00% |
| MuRIL + augmentation | 36 | 8 | 0 | 21.57% |

The [full breakdown](../results/comparison/flip_summary.csv) covers each pair of forms and gold sentiment. The [individual flips](../results/comparison/flip_events.csv) identify the opinion, seed and two predicted labels. The direction is a reading convention and implies no causal order.

### All three versions correct by gold sentiment

| Model | Negative (22) | Neutral (23) | Positive (23) |
| --- | --- | --- | --- |
| Logistic regression | 22.73% | 39.13% | 56.52% |
| Linear SVM | 22.73% | 43.48% | 56.52% |
| BiLSTM | 21.21% | 31.88% | 40.58% |
| XLM-R | 66.67% | 34.78% | 47.83% |
| MuRIL | 45.45% | 82.61% | 66.67% |
| MuRIL + augmentation | 45.45% | 79.71% | 73.91% |

For one fitted model, a single changed decision moves a class rate by 4.3 to 4.5 percentage points. Interpret the class rankings cautiously. The [controlled subset scores](../results/comparison/controlled_subsets.csv) also show the number of opinions contributed by each source.

## Ordinary test set

The first three score columns are Macro-F1 by source. The final two use only the 148 original Devanagari–Romanized pairs, matched by raw pair ID.

| Model | nepsee (297) | romanized_sentiment (296) | merged_code_mixed (1031) | Pair flip | Both correct |
| --- | --- | --- | --- | --- | --- |
| Logistic regression | 77.70% | 60.86% | 72.66% | 31.76% | 47.97% |
| Linear SVM | 77.77% | 61.44% | 72.69% | 32.43% | 47.30% |
| BiLSTM | 72.98% | 53.45% | 69.56% | 44.82% | 35.81% |
| XLM-R | 82.18% | 54.44% | 67.02% | 45.50% | 37.61% |
| MuRIL | 84.37% | 60.05% | 66.18% | 36.49% | 44.59% |
| MuRIL + augmentation | 84.94% | 62.22% | 67.13% | 39.19% | 45.27% |

The paired comments use machine-generated Devanagari transliterations. An error in that conversion can change a prediction. The separate controlled set also includes newly drafted wording, so the two tests measure different combinations of language variation and conversion quality.

Source, topic and writing style vary together. The merged corpus contains Latin-script text with varying amounts of English. Its source name alone cannot establish language mixing. The [breakdown](../results/comparison/breakdown.csv) also includes writing system, source × script, and exploratory language categories from the project's Nepali and English word lists. The latter are approximate. A code-mixed controlled version intentionally includes English.

![Confusion matrices by true class](../results/figures/test_confusion.png)

## Does training on writing variants help?

MuRIL had the higher mean validation Macro-F1 among the two transformers. The experiment added 2,796 Romanized spelling variants and 900 single code switches derived from 3,239 of the 12,978 training rows. Each variant inherits its parent label. The augmented run used 16,674 rows with the same seeds, optimizer, maximum epochs and evaluation data. More training examples also mean more parameter updates per epoch.

Test Macro-F1 changed by **+0.96 percentage points** and CCCR by **+1.47 points**. The interval includes zero, so these opinions leave the direction of the effect uncertain.

Each row below tracks the same 68 opinions before and after augmentation. A gain means that all three versions became correct. A loss means that at least one previously correct version became wrong on an opinion that had been entirely correct.

| Seed | Correct before | Correct after | Gained | Lost |
| --- | --- | --- | --- | --- |
| 42 | 44 | 44 | 4 | 4 |
| 43 | 46 | 47 | 3 | 2 |
| 44 | 43 | 45 | 6 | 4 |

### Paired comparisons

| Model minus reference | Measure | Change (points) | Paired 95% CI (points) |
| --- | --- | --- | --- |
| MuRIL + augmentation − MuRIL | CCR | +0.98 | -4.90 to +6.86 |
| MuRIL + augmentation − MuRIL | CCCR | +1.47 | -3.92 to +6.86 |
| MuRIL − Logistic regression | CCR | +23.53 | +10.29 to +36.76 |
| MuRIL − Logistic regression | CCCR | +25.49 | +13.73 to +37.75 |
| MuRIL − Linear SVM | CCR | +25.00 | +12.75 to +37.75 |
| MuRIL − Linear SVM | CCCR | +24.02 | +12.25 to +36.27 |

We averaged each opinion's indicator across seeds, then resampled complete opinions with replacement 10,000 times (seed 2026). All models use the same draws. The 2.5th and 97.5th percentiles give paired intervals for differences. These intervals reflect group sampling conditional on these fitted models. Training variability, reviewer uncertainty and sample selection are additional sources of uncertainty. Comparisons are exploratory.

### Statistical tests

We tested model exchangeability with two-sided paired label swaps. Every swap keeps all three seeds together. For test Macro-F1 we swapped all rows from one tweet, transliteration pair or standalone comment together, using 10,000 Monte Carlo draws and a plus-one correction. The paired bootstrap uses these same 1,403 units and recomputes Macro-F1 separately for each seed. For CCR and CCCR we enumerated the exact distribution of the signed difference across 68 whole opinions. PFR is the complement of CCR. We applied Holm correction across all 45 tests. The 95% intervals are pointwise. [All paired tests](../results/comparison/paired_tests.csv)

| Difference | Metric | Points | 95% interval | p | Holm p |
| --- | --- | --- | --- | --- | --- |
| MuRIL − Linear SVM | test_macro_f1 | -3.31 | -5.61 to -1.00 | 0.005 | 0.146 |
| MuRIL − Linear SVM | CCR | +25.00 | +12.75 to +37.75 | <0.001 | 0.010 |
| MuRIL − Linear SVM | CCCR | +24.02 | +12.25 to +36.27 | <0.001 | 0.011 |
| MuRIL − XLM-R | test_macro_f1 | +0.48 | -1.66 to +2.62 | 0.656 | 1.000 |
| MuRIL − XLM-R | CCR | +20.10 | +6.86 to +33.33 | 0.005 | 0.146 |
| MuRIL − XLM-R | CCCR | +15.69 | +2.45 to +28.92 | 0.027 | 0.628 |
| MuRIL + augmentation − MuRIL | test_macro_f1 | +0.96 | -0.23 to +2.16 | 0.107 | 1.000 |
| MuRIL + augmentation − MuRIL | CCR | +0.98 | -4.90 to +6.86 | 0.871 | 1.000 |
| MuRIL + augmentation − MuRIL | CCCR | +1.47 | -3.92 to +6.86 | 0.729 | 1.000 |

### Sensitivity to wording

GitHub revision `10a9af3` edited 19 sentences in 17 opinions. We scored the revised text with the same local checkpoints and labels. Across the edited sentences, 51 of 342 predictions changed. Every unchanged sentence retained its prediction. This paired check uses the corrected local training split throughout.

| Model | Original CCCR | Revised CCCR | Revised CCR |
| --- | --- | --- | --- |
| Logistic regression | 39.71% | 39.71% | 48.53% |
| Linear SVM | 41.18% | 41.18% | 48.53% |
| BiLSTM | 31.37% | 31.86% | 37.75% |
| XLM-R | 49.51% | 48.04% | 49.02% |
| MuRIL | 65.20% | 65.20% | 70.10% |
| MuRIL + augmentation | 66.67% | 65.20% | 70.59% |

The revised wording yields an augmentation difference of +0.00 percentage points on CCCR. These are two versions of the same opinions, so the second version is a sensitivity check. [Edited predictions](../results/sensitivity/edited_predictions.csv) · [Snapshot audit](github_main_audit.json)


## Reading individual predictions

The following examples use seed 42 across architectures. The examples illustrate wording changes and possible label ambiguity. They cannot establish which word caused a prediction.

**`merged_romanized_pair_1177` · positive**

| Form | Text | Logistic regression | Linear SVM | BiLSTM | XLM-R | MuRIL | MuRIL + augmentation |
| --- | --- | --- | --- | --- | --- | --- | --- |
| devanagari | हजुरको त्यो गाना मेरो फेभरेट हो | positive | positive | neutral | positive | positive | positive |
| romanized | hajur ko tyo geet mero manparne ho | neutral | neutral | positive | neutral | positive | positive |
| code_mixed | hajur ko tyo gaana mero favourite ho | positive | positive | positive | negative | positive | positive |

The song example uses both *geet* and *gaana*, and both *manparne* and *favourite*. Vocabulary and script change together.

**`merged_code_mixed_13060` · negative**

| Form | Text | Logistic regression | Linear SVM | BiLSTM | XLM-R | MuRIL | MuRIL + augmentation |
| --- | --- | --- | --- | --- | --- | --- | --- |
| devanagari | हरेक अन्तर्वार्तामा उस्तै कुरा। | neutral | neutral | neutral | neutral | neutral | neutral |
| romanized | harek antarbartama ustai kura. | neutral | positive | positive | negative | neutral | neutral |
| code_mixed | same content harek interview ma | neutral | neutral | neutral | neutral | neutral | neutral |

Repetition can imply criticism. The negative label depends on the reader inferring dissatisfaction from a brief statement.

**`merged_code_mixed_24936` · positive**

| Form | Text | Logistic regression | Linear SVM | BiLSTM | XLM-R | MuRIL | MuRIL + augmentation |
| --- | --- | --- | --- | --- | --- | --- | --- |
| devanagari | खुशी लाग्यो यो अन्तर्वार्ता हेरेर 😊❤ | positive | positive | positive | positive | positive | positive |
| romanized | khusi lageyo yo interview herera 😊❤ | positive | positive | positive | positive | neutral | positive |
| code_mixed | So happy lageyo yo interview herera 😊❤ | positive | positive | positive | positive | positive | positive |

The same emojis appear in all three versions. The wording ranges from *khusi lageyo* to *So happy*.

## Dataset and fitting protocol

We matched the local raw files against their public releases. The [data provenance notes](data_sources.md) give the exact files, label mappings and comparison method. The published NEPSEE split keeps each tweet intact. In the project's earlier [merged split](../data/protocol/snapshot_f3958be.csv), training shared 103 original tweets with test and 114 with validation. We grouped NEPSEE sentences by tweet ID, retained each sentence label and assigned two of ten stratified group folds to validation and test. Other sources kept their earlier merged assignments. We removed 80 rows from reserved clusters and applied the [documented exclusions](../data/protocol/exclusions.csv). The corrected [audit](leakage_report.json) finds zero shared IDs, groups, tweets, pairs or normalized texts across partitions. Character TF-IDF flagged 3 retained near matches at cosine ≥ 0.85. This screen cannot identify every paraphrase.

The splits have 12,978 training, 1,623 validation and 1,624 test rows. All 500 reserved groups are held out of training, tuning and augmentation. The controlled sample has 22 negative, 23 neutral and 23 positive opinions. The [freeze](../data/controlled/FROZEN.json) records its checksum and review status.

* For both linear models we fit TF-IDF on training rows. Validation selected the feature family and regularization from two families and five strengths.
* The BiLSTM uses a training-only 8,000-token BPE vocabulary, 128-dimensional embeddings, 96 recurrent units per direction, mean and maximum pooling, and dropout of 0.3. AdamW used a learning rate of 0.002 with at most 12 epochs and patience 3.
* [XLM-R](https://huggingface.co/FacebookAI/xlm-roberta-base) and [MuRIL](https://huggingface.co/google/muril-base-cased) use the pretrained embeddings and first 11 blocks frozen. We cached their token states in float16. The last block and mean-pooled classification head were trained in float32 for up to three epochs with AdamW at 0.00005 and 0.001 respectively, batch size 48. Neural inputs were capped at 128 tokens.

## Limitations and next study

The controlled sample is small and purposively drafted. Some versions change vocabulary, spelling, or emphasis along with script. These estimates describe that combination. The two-form check has a different source distribution and lacks the third form. Word substitutions can sound unnatural or change nuance. Frozen lower layers limit what these transformer runs can learn. A follow-up should independently validate the triplets, record disagreement between reviewers, and compare full fine-tuning against this protocol. An equal-update control could separate the effect of additional training steps from the wording changes.

## Data references

* Baral, Nepal and Basnet (2026). [NEPSEE](https://arxiv.org/abs/2610.19190), a double-annotated benchmark for Nepali sentiment analysis.
* Patel, Dhami, Sherpa and Khadka (2026). [Enhancing Nepali sentiment analysis with NepaliXlit](https://aclanthology.org/2026.chipsal-1.12/). CHiPSAL, pp. 115–126.
* Pahari and Shimada (2023). [Language preference for expression of sentiment for Nepali-English bilingual speakers on social media](https://aclanthology.org/2023.calcs-1.3/). CALCS, pp. 23–32.

[Reproduction instructions](../README.md) · [Experiment metadata](../results/comparison/protocol.json) · [All paired intervals](../results/comparison/paired_differences.csv)
