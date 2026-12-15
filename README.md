# Cross-script consistency in Nepali sentiment analysis

When an opinion moves between Devanagari, Romanized Nepali and Nepali–English code mixing, does its predicted sentiment stay correct? This study compares Logistic Regression, linear SVM, BiLSTM, XLM-RoBERTa, MuRIL and an augmented transformer on the same held-out data.

Read the **[four-page paper](reports/paper.pdf)** or the **[research report](reports/research_report.md)** for results, intervals, Nepali examples and limitations. Open the **[interactive results](reports/explorer.html)** locally to explore every opinion across models and seeds.

**Linear SVM led on ordinary test Macro-F1 (72.02%).** On 68 provisional opinions, MuRIL classified all three versions correctly 65.20% of the time, compared with 41.18% for SVM. Augmented MuRIL reached 66.67%. Its 1.47 percentage point gain over MuRIL was uncertain (paired 95% interval −3.92 to +6.86 points) and disappeared on revised wording.

[Model means](results/comparison/models.csv) · [Per-run results](results/comparison/by_run.csv) · [Leakage audit](reports/leakage_report.json) · [Review instructions](data/controlled/review/README.md)

![Cross-script agreement and correct agreement](results/figures/consistency.png)

## How to interpret the scores

The ordinary test set has 1,624 labeled sentences. The controlled set measures all three versions of the same opinion. **CCR** measures how often predictions agree. **PFR** is the share of opinions with at least one prediction change. **CCCR** measures how often all three predictions are correct. See [the freeze record](data/controlled/FROZEN.json) for the current verification status.

The initial 68 triplets are provisional. Reviewers have 70 proposed decisions, including two proposed rejections. [Current assignments](data/controlled/review/current_assignments.csv) lists the latest version of each opinion. An additional [90 unreviewed candidates](data/controlled/expansion/candidates.csv) are available for a larger review round. Their draft texts do not contribute to the initial scores.

## Research pipeline on `bigya`

| Phase | Evidence | Status |
| --- | --- | --- |
| 1 · Dataset validation | [Split audit](reports/leakage_report.json) and [review queue](data/controlled/review/current_assignments.csv) | Automated checks passed. Human confirmation pending. |
| 2 · Baselines | [TF-IDF search and fitted models](results/baselines/) | Complete |
| 3 · Neural training | [BiLSTM](results/bilstm/), [XLM-R](results/xlmr/), [MuRIL](results/muril/) | Complete with final-block transformer tuning |
| 4 · Repeated seeds | [18 runs](results/comparison/by_run.csv) on one fixed split | Complete |
| 5 · Matched evaluation | [Per-form scores](results/comparison/breakdown.csv) and [class breakdown](results/comparison/controlled_subsets.csv) | Complete on the provisional freeze |
| 6 · Statistical and error analysis | [45 paired tests](results/comparison/paired_tests.csv) and [directional flip counts](results/comparison/flip_summary.csv) | Complete on the provisional freeze |
| 7 · Augmentation | [Validation selection](results/augmentation_selection.json) and [three augmented runs](results/muril_augmented/) | Complete |
| 8 · Paper | [Manuscript](reports/paper.pdf) and [editable source](reports/paper.html) | Draft pending reviewed results |

### Which split to use

Keep the corrected `bigya` partitions fixed for new experiments. The [pinned audit of GitHub main](reports/github_main_audit.json) found 103 shared original tweets between training and test in `10a9af3`, even though the sentence group IDs and normalized texts were disjoint. Training also included tweets represented by 17 controlled groups. The local audit checks tweet and pair identities explicitly. Keep every controlled version in the evaluation set.

Both snapshots have 68 groups with 23 positive, 23 neutral and 22 negative labels. The remote `reports/dataset_summary.json` describes an earlier distribution and source size. Its freeze declares human verification, but the committed review sheets have zero named confirmations and differ from the revised text in 17 groups. The [wording changes](data/controlled/review/main_wording_changes.csv) are available to reviewers. The repository's comparison tables use one consistent local protocol throughout.

The [wording sensitivity check](results/sensitivity/models.csv) holds the 18 fitted models fixed. MuRIL and augmented MuRIL both score 65.20% all correct on the revised wording. `python scripts/sensitivity.py --audit` reproduces the upstream audit if commit `10a9af3112b7d2a48033bebf2e7ab47b577bae6a` is available in local Git history. `python scripts/limited.py scripts/sensitivity.py` replays the wording check on Windows using the original `bigya` freeze, the saved edits, and all three local checkpoint seeds. Regenerate the comparison afterwards.

The December 15 paper uses the provisional freeze from December 14 with checksum `71b3c8776da8…`. Open `reports/paper.html` in Chrome and print to PDF at A4 size with browser headers and footers disabled. After a new freeze, the experiment runner refreshes the Markdown report, figures and interactive results. Update the manuscript separately before publishing new numbers.

## Reproduce the report

The reference environment uses Python 3.14.10 on Windows x64. From the repository root, create an environment if needed.

```powershell
py -3.14 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

On a configured machine you can use the existing Python 3.14 environment directly. The default command audits the raw-data rebuild, checks every saved prediction against its row and label, recomputes scores and intervals, and refreshes the figures and report. It works offline with the saved results.

```powershell
py -3.14 scripts/run_experiments.py
py -3.14 -m unittest discover -s tests -v
py -3.14 scripts/phase1_review.py status
```

Use `python` in place of `py -3.14` inside the activated environment or on Unix. The pinned Windows CPU-only PyTorch wheel is available through `python scripts/install_cpu.py`. The Windows runner uses it when present. `scripts/limited.py` limits each job to 30% CPU, caps job memory at 4 GiB and disables CUDA. The reference run used `$env:EXPERIMENT_RESERVE_MB = '2560'` on a shared machine. The default reserve is a fraction of total RAM. `EXPERIMENT_MIN_MB` optionally specifies the minimum job budget at launch.

| Command | What it does |
| --- | --- |
| `python scripts/run_experiments.py --train` | Rebuild the split and variant CSVs, retrain all 18 fits, and replace the result files. |
| `python scripts/run_experiments.py --verify-models` | Reload the seed-42 weights, verify all controlled predictions, and reproduce the report. |
| `python scripts/run_experiments.py --verify-all` | With all local seeds available, re-encode the validation, test and controlled texts, then compare every prediction to the saved labels. |
| `python scripts/run_experiments.py --rescore` | After review, score approved changes with the stored models and update the report. |
| `python scripts/expansion.py` | Check the 90 optional AI drafts against the existing data. |
| `python scripts/phase1_review.py index` | Refresh the reviewer index from the active sheets. |

Training or reloading transformers downloads the pinned [Hugging Face revisions](scripts/fetch_models.py) on first use and checks the weight hashes. `models/` stores the base models and cached encoder states. `trained/` holds linear weights, the BiLSTM tokenizer and the seed-42 neural weights. The remaining neural seeds live in the local `checkpoints/` directory. On a fresh checkout, `--train` recreates them for `--verify-all` and for scoring new wording. To predict the three versions of an opinion on Windows, run

```powershell
py -3.14 scripts/limited.py scripts/predict.py muril "हजुरको त्यो गाना मेरो फेभरेट हो" "hajur ko tyo geet mero manparne ho" "hajur ko tyo gaana mero favourite ho"
```

## Study design

1. **Prepare the data.** The [retained membership manifest](data/protocol/snapshot_f3958be.csv) records earlier cleaning decisions. `scripts/prepare_splits.py` joins it to the three raw datasets, removes the reserved source clusters and [documented exclusions](data/protocol/exclusions.csv), then splits NEPSEE by original tweet. Paired transliterations stay together. The [split summary](reports/dataset_summary.json) records 12,978 training, 1,623 validation and 1,624 test rows. Hashes normalize Windows line endings to LF.
2. **Fit and select models.** Linear models use TF-IDF. BiLSTM learns its tokenizer on training text. For each transformer we cache 11 frozen blocks and train the last transformer block and classification head. All configurations use seeds 42, 43 and 44. The two linear models repeat the configuration selected on validation with seed 42. Validation Macro-F1 chooses each neural checkpoint and the transformer for augmentation.
3. **Augment training.** `scripts/augment_training.py` makes one-word edits to Latin-script training examples. Each [variant](data/augmented/train_variants.csv) records its parent and type. The 500 reserved source groups are excluded from fitting and selection.
4. **Evaluate.** [Per-source and per-form scores](results/comparison/breakdown.csv) distinguish source from script. Ordinary Latin-script rows include English and mixed comments. Word-list categories are approximate. The ordinary test set also contains 148 matched two-form pairs. [Paired intervals](results/comparison/paired_differences.csv) resample complete opinions with the same draws for all models.

## Notebook guide

Use the Python 3.14 kernel and run cells from the top. Notebook 02 fits the selected SVM in memory. The other notebooks read checked artifacts by default and offer explicit rebuild or training cells.

| Notebooks | Purpose |
| --- | --- |
| [01](notebooks/01_data_preparation.ipynb) | Reconstruct and validate the splits |
| [02](notebooks/02_traditional_baseline_svm_tfidf.ipynb) · [03](notebooks/03_baselines_logreg_svm.ipynb) | Reproduce SVM predictions and compare linear baselines |
| [04](notebooks/04_bilstm.ipynb) · [05](notebooks/05_xlmr.ipynb) · [06](notebooks/06_muril.ipynb) | Inspect or run BiLSTM, XLM-R and MuRIL training |
| [07](notebooks/07_cross_script_evaluation.ipynb) | Calculate flips, agreement, correct consistency and intervals |
| [08](notebooks/08_script_augmentation.ipynb) · [09](notebooks/09_final_comparison.ipynb) | Inspect training variants and compare all models |

The exact [70-group draft](data/controlled/drafts/cross_script_triplets_draft.csv) supplies the original review roster. `drafts_llm.csv`, `cross_script_triplets_working_draft.csv`, the prepass logs and earlier data preparation scripts are historical material with older group memberships. Use the experiment runner for the current protocol.
