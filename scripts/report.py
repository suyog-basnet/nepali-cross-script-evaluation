"""Render the research report from the same verified tables that drive the figures."""
from collections import Counter
import json

from dataset import DATA, FORMS, LABELS, ROOT, SEEDS, SOURCE, digest, read_csv
from evaluate_consistency import RESULTS, hashes


def table(headers, rows):
    def line(values):
        return '| ' + ' | '.join(str(v).replace('|', r'\|') for v in values) + ' |'
    return '\n'.join([line(headers), line(['---'] * len(headers)), *map(line, rows)])


def pct(x):
    return f'{x:.2%}'


def change(x):
    return f'{100*x:+.2f}'


def augmentation_changes(chosen):
    from compare import runs
    rows = []
    for seed, original, augmented in zip(SEEDS, runs(chosen), runs(chosen+'_augmented'), strict=True):
        a, b = [{g['group_id']: int(g['all_correct']) for g in read_csv(RESULTS / run / 'triplet_groups.csv')}
                for run in (original, augmented)]
        counts = Counter((a[g], b[g]) for g in a)
        rows.append([seed, sum(a.values()), sum(b.values()), counts[0, 1], counts[1, 0]])
    return table(['Seed', 'Correct before', 'Correct after', 'Gained', 'Lost'], rows)


def wording_check(models, chosen):
    from compare import name, runs
    path = RESULTS / 'sensitivity'
    if not (path / 'protocol.json').is_file():
        return ''
    meta = json.loads((path / 'protocol.json').read_text(encoding='utf-8'))
    if meta['local_data'] != hashes() or meta['local_predictions'] != {
            run:digest(RESULTS / run / 'predictions_triplets.csv') for k in models for run in runs(k)}:
        return ''
    rows = {r['model']:r for r in read_csv(path / 'models.csv')}
    revision = meta['comparison_revision'][:7]
    changes = read_csv(path / 'edited_predictions.csv')
    changed = sum(int(r['changed']) for r in changes)
    compare = table(['Model','Original CCCR','Revised CCCR','Revised CCR'],
                    [[name(m), *[pct(float(rows[m][k])) for k in ('original_CCCR','revised_CCCR','revised_CCR')]]
                     for m in models])
    change_revised = float(rows[chosen+'_augmented']['revised_CCCR'])-float(rows[chosen]['revised_CCCR'])
    return f'''### Sensitivity to wording

GitHub revision `{revision}` edited {len({(r['group_id'],r['script']) for r in changes})} sentences in {len({r['group_id'] for r in changes})} opinions. We scored the revised text with the same local checkpoints and labels. Across the edited sentences, {changed} of {len(changes)} predictions changed. Every unchanged sentence retained its prediction. This paired check uses the corrected local training split throughout.

{compare}

The revised wording yields an augmentation difference of {change(change_revised)} percentage points on CCCR. These are two versions of the same opinions, so the second version is a sensitivity check. [Edited predictions](../results/sensitivity/edited_predictions.csv) · [Snapshot audit](github_main_audit.json)
'''


def examples(data, models):
    from compare import name, runs
    groups = {m: {row['group_id']: row for row in read_csv(RESULTS / runs(m)[0] / 'triplet_groups.csv')}
              for m in models}
    output = []
    for g, note in [
        ('merged_romanized_pair_1177', 'The song example uses both *geet* and *gaana*, and both *manparne* and *favourite*. Vocabulary and script change together.'),
        ('merged_code_mixed_13060', 'Repetition can imply criticism. The negative label depends on the reader inferring dissatisfaction from a brief statement.'),
        ('merged_code_mixed_24936', 'The same emojis appear in all three versions. The wording ranges from *khusi lageyo* to *So happy*.')]:
        versions = {r['script']: r for r in data['triplets'] if r['group_id'] == g}
        if not versions:
            continue
        output.append(f"**`{g}` · {versions[FORMS[0]]['sentiment']}**")
        output.append(table(['Form', 'Text', *[name(m) for m in models]],
                            [[form, versions[form]['text'], *[groups[m][g][form] for m in models]] for form in FORMS]))
        output.append(note)
    return '\n\n'.join(output)


def explorer(data, models, freeze, summary, effect):
    from compare import name, runs
    groups = {}
    for row in data['triplets']:
        g = groups.setdefault(row['group_id'], dict(id=row['group_id'], gold=row['sentiment'], text={}, runs=[]))
        g['text'][row['script']] = row['text']
    for key in models:
        for g in groups.values():
            g['runs'].append([])
        for run in runs(key):
            for row in read_csv(RESULTS / run / 'triplet_groups.csv'):
                groups[row['group_id']]['runs'][-1].append([row[f] for f in FORMS])
    for g in groups.values():
        g['text'] = [g['text'][f] for f in FORMS]
    payload = dict(groups=list(groups.values()), seeds=SEEDS, testRows=len(data['test']),
                   provisional=freeze['provisional'], summary=summary, effect=effect,
                   models=[dict(name=name(k), **v) for k, v in models.items()])
    encoded = json.dumps(payload, ensure_ascii=False, allow_nan=False).replace('<', r'\u003c')
    template = (ROOT / 'scripts/explorer.html').read_text(encoding='utf-8')
    (ROOT / 'reports/explorer.html').write_text(template.replace('__EXPERIMENT_DATA__', encoded),
                                                encoding='utf-8', newline='\n')


def write_report(data, models, breakdown, subsets, contrasts, freeze, chosen, tests, flip_summary):
    from compare import BOOTSTRAPS, BOOT_SEED, name
    status = 'Provisional' if freeze['provisional'] else 'Human-verified'
    n = freeze['groups']
    labels = Counter(r['sentiment'] for r in data['triplets'] if r['script'] == FORMS[0])
    pool = read_csv(SOURCE)
    groups = {r['group_id'] for r in pool}
    audit = json.loads((ROOT / 'reports/leakage_report.json').read_text(encoding='utf-8'))
    old = audit['original_f3958be_shared_tweets']
    variants = audit['augmented']
    added = sum(variants.values())
    parents = len({r['parent_id'] for r in read_csv(DATA/'augmented/train_variants.csv')})
    augmented = chosen + '_augmented'
    before, after = models[chosen], models[augmented]
    def mean_sd(row, key):
        return f"{row[key]*100:.2f} ± {row[key+'_sd']*100:.2f}"
    stability = table(['Model', 'Accuracy', 'Macro-precision', 'Macro-recall', 'Macro-F1', 'CCCR'],
                      [[name(k), *[mean_sd(r, field) for field in ('test_accuracy', 'test_macro_precision',
                         'test_macro_recall','test_macro_f1','CCCR')]] for k,r in models.items()])
    direction = table(['Model','Correct → wrong','Wrong → correct','Both wrong, changed','Flip rate'],
                      [[name(r['model']),r['lost'],r['gained'],r['both_wrong'],pct(r['flip_rate'])]
                       for r in flip_summary if r['gold']=='all' and (r['form_a'],r['form_b'])==tuple(FORMS[:2])])
    def pvalue(p):
        return '<0.001' if p < 0.001 else f'{p:.3f}'
    inference_table = table(['Difference','Metric','Points','95% interval','p','Holm p'],
        [[name(t['model'])+' − '+name(t['reference']),t['metric'],change(t['estimate']),
          f"{change(t['low'])} to {change(t['high'])}",pvalue(t['p_raw']),pvalue(t['p_holm'])]
         for t in tests if (t['model'],t['reference']) in {(augmented,chosen),(chosen,'svm'),('muril','xlmr')}])
    pairs = int(before['pairs'])
    best_test = max(models, key=lambda k: models[k]['test_macro_f1'])
    best_correct = max(models, key=lambda k: models[k]['CCCR'])
    best_pair = max(models, key=lambda k: models[k]['pair_both_correct'])
    controlled = {(r['model'], r['category']): r for r in breakdown
                  if r['split'] == 'triplets' and r['dimension'] == 'script'}
    results = table(['Model', 'Val F1', 'Test accuracy', 'Test F1', 'CCR ↑', 'PFR ↓', 'CCCR ↑', 'CCCR 95% CI'],
                    [[name(k), *[pct(r[s]) for s in ['val_macro_f1', 'test_accuracy', 'test_macro_f1', 'CCR', 'PFR', 'CCCR']],
                      f"{pct(r['CCCR_low'])} to {pct(r['CCCR_high'])}"] for k, r in models.items()])
    forms = table(['Model', *[f.replace('_', ' ').title() for f in FORMS]],
                  [[name(k), *[f"{pct(controlled[k, f]['accuracy'])} / {pct(controlled[k, f]['macro_f1'])}" for f in FORMS]]
                   for k in models])
    flips = table(['Model', 'Dev–Roman', 'Dev–mixed', 'Roman–mixed', 'All agree but wrong'],
                  [[name(k), *[pct(r[s]) for s in ['flip_devanagari_romanized', 'flip_devanagari_code_mixed',
                                                   'flip_romanized_code_mixed', 'consistent_wrong']]] for k, r in models.items()])
    by_source = {(r['model'], r['category']): r for r in breakdown if r['dimension'] == 'source'}
    by_label = {(r['model'], r['category']): r['CCCR'] for r in subsets if r['dimension'] == 'sentiment'}
    sentiment = table(['Model', *[f'{label.title()} ({labels[label]})' for label in LABELS]],
                      [[name(k), *[pct(by_label[k, label]) for label in LABELS]] for k in models])
    sources = ['nepsee', 'romanized_sentiment', 'merged_code_mixed']
    paired = table(['Model', *[f"{s} ({by_source[chosen, s]['n']})" for s in sources], 'Pair flip', 'Both correct'],
                   [[name(k), *[pct(by_source[k, s]['macro_f1']) for s in sources], pct(r['pair_flip']), pct(r['pair_both_correct'])]
                    for k, r in models.items()])
    deltas = table(['Model minus reference', 'Measure', 'Change (points)', 'Paired 95% CI (points)'],
                   [[f"{name(r['model'])} − {name(r['reference'])}", r['metric'], change(r['estimate']),
                     f"{change(r['low'])} to {change(r['high'])}"] for r in contrasts if r['metric'] in ('CCR', 'CCCR')])
    effect = next(r for r in contrasts if r['model'] == augmented and r['metric'] == 'CCCR')
    inference = ('The interval includes zero, so these opinions leave the direction of the effect uncertain.'
                 if effect['low'] <= 0 <= effect['high'] else 'The interval excludes zero for this sample and these fixed seeds.')
    caveat = ('The controlled versions and labels still need human confirmation. Treat all triplet estimates as exploratory.'
              if freeze['provisional'] else 'The freeze links each approved decision to a named confirmation in the review log.')
    finding = (f"{name(best_test)} had the highest ordinary test Macro-F1 ({pct(models[best_test]['test_macro_f1'])}). "
               f"{name(best_correct)} most often classified all three versions correctly ({pct(models[best_correct]['CCCR'])}).")
    explorer(data, models, freeze, finding,
             f"Augmenting {name(chosen)} changed the all-correct rate by {change(effect['estimate'])} percentage points "
             f"(paired 95% interval {change(effect['low'])} to {change(effect['high'])} points). {inference}")
    report = f'''# Does a Nepali sentiment prediction survive a change in writing form?

**{status} controlled evaluation · {n} opinions · {len(data['test']):,} ordinary test rows**

{finding} On the {pairs} pairs within the ordinary test set, {name(best_pair)} classified both versions correctly most often ({pct(models[best_pair]['pair_both_correct'])}). {caveat}

[Explore each opinion and its predictions](explorer.html)

## Model comparison

We asked whether a model assigns the same sentiment to a Nepali opinion when its spelling, script and use of English vary. [Conneau et al. (2020)](https://aclanthology.org/2020.acl-main.747/) trained XLM-R on a multilingual corpus covering 100 languages. [Khanuja et al. (2021)](https://arxiv.org/abs/2103.10730) used translated and transliterated pairs in MuRIL pretraining. These designs motivate comparing cross-script behavior, although the present experiment cannot isolate the effect of pretraining data.

{results}

F1 is the unweighted mean over negative, neutral and positive. Each model's scores are arithmetic means over seeds {', '.join(map(str, SEEDS))}. The linear models use the same validation-selected configuration across seeds. Each neural run uses its best validation epoch. [Per-run counts](../results/comparison/by_run.csv) and [between-seed standard deviations](../results/comparison/models.csv) accompany the means.

* **CCR** counts opinions with identical predictions in all three forms.
* **PFR** counts opinions with at least one change. It equals 1 − CCR.
* **CCCR** counts opinions where every form receives the gold label. The gap between CCR and CCCR measures consistent errors.

All three rates use {n} as the denominator per run. Ordinary accuracy counts individual examples on a different sample. Subtracting CCCR from that accuracy would conflate the change of sample with the requirement to get three examples right.

![Agreement and correct agreement](../results/figures/consistency.png)

### Variation across training seeds

Values are percentages, reported as mean ± sample standard deviation. The first four metrics use the ordinary test set. All runs share the same split, so these deviations measure training variability under that assignment.

{stability}

## Where predictions change

Each cell below gives accuracy / Macro-F1 on the same {n} opinions.

{forms}

XLM-R's accuracy differs by {100*(controlled['xlmr','devanagari']['accuracy']-controlled['xlmr','romanized']['accuracy']):.2f} percentage points between Devanagari and Romanized text. The corresponding difference is {100*(controlled['muril','devanagari']['accuracy']-controlled['muril','romanized']['accuracy']):.2f} points for MuRIL. The following table tracks how often each pair of predictions disagrees, including changes between two incorrect labels.

{flips}

Pairwise flips count each disagreement between the two named forms once per opinion. A single opinion can contribute to multiple columns. [Form comparison](../results/figures/forms.png) · [Errors by run and group](../results/comparison/errors.csv)

### Which changes cost a correct prediction?

Reading from Devanagari to Romanized, each model contributes {n} opinions × {len(SEEDS)} seeds. Each observation falls in at most one of the three flip columns. The rate divides their sum by {n * len(SEEDS)}. The same opinions recur across seeds, so these are descriptive counts.

{direction}

The [full breakdown](../results/comparison/flip_summary.csv) covers each pair of forms and gold sentiment. The [individual flips](../results/comparison/flip_events.csv) identify the opinion, seed and two predicted labels. The direction is a reading convention and implies no causal order.

### All three versions correct by gold sentiment

{sentiment}

For one fitted model, a single changed decision moves a class rate by {100/max(labels.values()):.1f} to {100/min(labels.values()):.1f} percentage points. Interpret the class rankings cautiously. The [controlled subset scores](../results/comparison/controlled_subsets.csv) also show the number of opinions contributed by each source.

## Ordinary test set

The first three score columns are Macro-F1 by source. The final two use only the {pairs} original Devanagari–Romanized pairs, matched by raw pair ID.

{paired}

The paired comments use machine-generated Devanagari transliterations. An error in that conversion can change a prediction. The separate controlled set also includes newly drafted wording, so the two tests measure different combinations of language variation and conversion quality.

Source, topic and writing style vary together. The merged corpus contains Latin-script text with varying amounts of English. Its source name alone cannot establish language mixing. The [breakdown](../results/comparison/breakdown.csv) also includes writing system, source × script, and exploratory language categories from the project's Nepali and English word lists. The latter are approximate. A code-mixed controlled version intentionally includes English.

![Confusion matrices by true class](../results/figures/test_confusion.png)

## Does training on writing variants help?

{name(chosen)} had the higher mean validation Macro-F1 among the two transformers. The experiment added {variants['spelling']:,} Romanized spelling variants and {variants['code_switch']:,} single code switches derived from {parents:,} of the {len(data['train']):,} training rows. Each variant inherits its parent label. The augmented run used {len(data['train']) + added:,} rows with the same seeds, optimizer, maximum epochs and evaluation data. More training examples also mean more parameter updates per epoch.

Test Macro-F1 changed by **{change(after['test_macro_f1']-before['test_macro_f1'])} percentage points** and CCCR by **{change(effect['estimate'])} points**. {inference}

Each row below tracks the same {n} opinions before and after augmentation. A gain means that all three versions became correct. A loss means that at least one previously correct version became wrong on an opinion that had been entirely correct.

{augmentation_changes(chosen)}

### Paired comparisons

{deltas}

We averaged each opinion's indicator across seeds, then resampled complete opinions with replacement {BOOTSTRAPS:,} times (seed {BOOT_SEED}). All models use the same draws. The 2.5th and 97.5th percentiles give paired intervals for differences. These intervals reflect group sampling conditional on these fitted models. Training variability, reviewer uncertainty and sample selection are additional sources of uncertainty. Comparisons are exploratory.

### Statistical tests

We tested model exchangeability with two-sided paired label swaps. Every swap keeps all three seeds together. For test Macro-F1 we swapped all rows from one tweet, transliteration pair or standalone comment together, using {BOOTSTRAPS:,} Monte Carlo draws and a plus-one correction. The paired bootstrap uses these same {tests[0]['units']:,} units and recomputes Macro-F1 separately for each seed. For CCR and CCCR we enumerated the exact distribution of the signed difference across {n} whole opinions. PFR is the complement of CCR. We applied Holm correction across all {len(tests)} tests. The 95% intervals are pointwise. [All paired tests](../results/comparison/paired_tests.csv)

{inference_table}

{wording_check(models, chosen)}

## Reading individual predictions

The following examples use seed 42 across architectures. The examples illustrate wording changes and possible label ambiguity. They cannot establish which word caused a prediction.

{examples(data, models)}

## Dataset and fitting protocol

We matched the local raw files against their public releases. The [data provenance notes](data_sources.md) give the exact files, label mappings and comparison method. The published NEPSEE split keeps each tweet intact. In the project's earlier [merged split](../data/protocol/snapshot_f3958be.csv), training shared {old['train/test']} original tweets with test and {old['train/validation']} with validation. We grouped NEPSEE sentences by tweet ID, retained each sentence label and assigned two of ten stratified group folds to validation and test. Other sources kept their earlier merged assignments. We removed {sum(1 for r in read_csv(DATA/'protocol/exclusions.csv') if r['reason']=='reserved source cluster')} rows from reserved clusters and applied the [documented exclusions](../data/protocol/exclusions.csv). The corrected [audit](leakage_report.json) finds zero shared IDs, groups, tweets, pairs or normalized texts across partitions. Character TF-IDF flagged {len(audit['near_matches_cosine_ge_0.85'])} retained near matches at cosine ≥ 0.85. This screen cannot identify every paraphrase.

The splits have {len(data['train']):,} training, {len(data['validation']):,} validation and {len(data['test']):,} test rows. All {len(groups)} reserved groups are held out of training, tuning and augmentation. The controlled sample has {labels['negative']} negative, {labels['neutral']} neutral and {labels['positive']} positive opinions. The [freeze](../data/controlled/FROZEN.json) records its checksum and review status.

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
'''
    (ROOT / 'reports/research_report.md').write_text(report, encoding='utf-8', newline='\n')
