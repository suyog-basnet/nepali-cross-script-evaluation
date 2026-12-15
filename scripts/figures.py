"""Publication figures built from checked prediction tables."""
import json
import shutil

import matplotlib
matplotlib.use('Agg')
from matplotlib import pyplot as plt
from matplotlib.ticker import PercentFormatter
import numpy as np

from dataset import FORMS, LABELS, read_csv
from evaluate_consistency import RESULTS


FIG = RESULTS / 'figures'
COLORS = ('#176789', '#ba5019', '#55925e')


def save(fig, file):
    (FIG / file).parent.mkdir(exist_ok=True, parents=True)
    fig.savefig(FIG / file, dpi=180, bbox_inches='tight', facecolor='white')
    plt.close(fig)


def bars(title, categories, series, path):
    fig, ax = plt.subplots(figsize=(max(6.5, len(categories)*1.8), 4), layout='constrained')
    width = 0.78 / len(series)
    ticks = np.arange(len(categories))
    for i, (key, values) in enumerate(series.items()):
        x = ticks + width * (i - (len(series)-1)/2)
        bar = ax.bar(x, values, width*0.93, color=COLORS[i], label=key)
        ax.bar_label(bar, [f'{v:.1%}' for v in values], padding=3, fontsize=8)
    ax.set_xticks(ticks, categories)
    ax.set_ylim(0, 1)
    ax.yaxis.set_major_formatter(PercentFormatter(1))
    ax.set_title(title, loc='left', weight='bold', pad=32)
    ax.legend(loc='lower left', bbox_to_anchor=(0, 1), ncol=len(series), frameon=False, borderaxespad=0)
    ax.set_axisbelow(True)
    ax.grid(axis='y', alpha=0.2)
    save(fig, path)


def confusion(matrices, names, file):
    count = len(matrices)
    cols = min(3, count)
    rows = (count + cols - 1) // cols
    fig, axes = plt.subplots(rows, cols, figsize=(4.4*cols, 3.8*rows), layout='constrained', squeeze=False)
    title = 'Test errors by true class  ·  % of row' + ('  ·  mean across seeds' if count > 2 else '')
    fig.suptitle(title, weight='bold')
    for ax, (k, matrix) in zip(axes.flat, matrices.items()):
        pct = matrix / matrix.sum(axis=1, keepdims=True)
        ax.imshow(pct, vmin=0, vmax=1, cmap='Blues')
        for (y, x), v in np.ndenumerate(pct):
            ax.text(x, y, f'{v:.1%}', ha='center', va='center', color='white' if v > .52 else '#11273c')
        ax.set_xticks(range(3), [s.title() for s in LABELS], fontsize=9)
        ax.set_yticks(range(3), [s.title() for s in LABELS], fontsize=9)
        ax.set(title=names[k], xlabel='Predicted', ylabel='True')
    save(fig, file)


def baseline_plots(rows, slices, matrices, names):
    base = list(matrices)[:2]
    labels = [names[k] for k in base]
    bars('Ordinary test performance', labels,
         {'Accuracy': [r['test_accuracy'] for r in rows[:2]], 'Macro-F1': [r['test_macro_f1'] for r in rows[:2]]},
         'baselines/fig1_model_comparison.png')
    bars('Test Macro-F1 by writing system', labels,
         {f: [slices[k, 'test', f] for k in base] for f in FORMS[:2]}, 'baselines/fig2_f1_by_script.png')
    by_class = {k: json.loads((RESULTS / 'baselines' / k / 'metrics.json').read_text())['test']['per_class']
                for k in base}
    bars('Test F1 by sentiment', labels, {c: [by_class[k][c]['f1-score'] for k in base] for c in LABELS},
         'baselines/fig3_f1_per_class.png')
    confusion({k: matrices[k] for k in base}, names, 'baselines/fig4_confusion_matrices.png')
    shutil.copyfile(FIG / 'baselines/fig4_confusion_matrices.png', RESULTS / 'baselines/confusion_matrices_test.png')
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.7), sharey=True, layout='constrained')
    for ax, k in zip(axes, base):
        history = read_csv(RESULTS / 'baselines' / k / 'training_history.csv')
        for i, feature in enumerate(sorted({r['features'] for r in history})):
            pts = [(float(r['C']), float(r['val_macro_f1'])) for r in history if r['features'] == feature]
            ax.plot(*zip(*pts), marker='o', color=COLORS[i], label=feature)
        ax.set(title=names[k], xlabel='C', xscale='log')
        ax.grid(alpha=.2)
        ax.legend(frameon=False, fontsize=9)
    axes[0].set_ylabel('Validation Macro-F1')
    save(fig, 'baselines/fig5_validation_curves.png')


def figures(rows, breakdown, matrices):
    from compare import name
    plt.rcParams.update({'axes.spines.right': False, 'axes.spines.top': False,
                         'axes.spines.left': False, 'font.size': 10, 'axes.edgecolor': '#bac7d3'})
    names = {k: name(k) for k in matrices}
    slices = {(r['model'], r['split'], r['category']): r['macro_f1'] for r in breakdown if r['dimension'] == 'script'}
    status = 'Provisional' if rows[0]['provisional'] else 'Reviewed'
    n = rows[0]['groups']
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5), sharey=True, layout='constrained')
    for ax, stat, title, color in zip(axes, ('CCR', 'CCCR'), ('All three agree', 'All three correct'), COLORS):
        for i, row in enumerate(rows):
            score, low, high = (row[stat+tag] for tag in ('', '_low', '_high'))
            ax.errorbar(score, i, xerr=[[score-low], [high-score]], fmt='o', color=color, lw=2.5, capsize=4)
            ax.text(min(high+.025, .94), i, f'{score:.1%}', va='center', fontsize=9)
        ax.set_yticks(range(len(rows)), list(names.values()))
        ax.set_xlim(0, 1.06)
        ax.set_title(title, loc='left', color=color, weight='bold')
        ax.set_ylim(len(rows)-.5, -.5)
        ax.xaxis.set_major_formatter(PercentFormatter(1))
        ax.grid(axis='x', alpha=.2)
    fig.suptitle(f'{status} cross-script consistency  ·  {n} opinions  ·  95% bootstrap intervals', weight='bold')
    save(fig, 'consistency.png')
    ticks = [s.replace(' + ', '\n+ ').replace('Logistic regression', 'Logistic\nregression') for s in names.values()]
    bars(f'{status} triplets  ·  Macro-F1 by form', ticks,
         {f.replace('_', '-'): [slices[k, 'triplets', f] for k in names] for f in FORMS}, 'forms.png')
    confusion(matrices, names, 'test_confusion.png')
    baseline_plots(rows, slices, matrices, names)
