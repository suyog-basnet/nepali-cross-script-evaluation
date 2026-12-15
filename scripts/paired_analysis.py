"""Matched comparisons with one resampling unit per tweet, pair, comment or opinion."""
from collections import Counter, defaultdict
from itertools import combinations

import numpy as np
from threadpoolctl import threadpool_limits

from dataset import FORMS, LABELS, SEEDS


def grouped_confusions(rows, units):
    counts = np.zeros((len(units), len(LABELS), len(LABELS)))
    for r in rows:
        counts[units[r['split_group_id']], LABELS.index(r['true_sentiment']),
               LABELS.index(r['predicted_sentiment'])] += 1
    return counts


def mean_f1(counts):
    """Input ends in (seeds, actual class, predicted class). Score each seed first."""
    diagonal = counts.diagonal(axis1=-2, axis2=-1)
    denominator = counts.sum(axis=-1) + counts.sum(axis=-2)
    return (2 * diagonal / np.maximum(denominator, 1)).mean(axis=(-1, -2))


def exact_flip_pvalue(differences):
    """Exact two-sided model-swap test for integer differences in successes across seeds."""
    # Under the null each opinion's signed difference can independently take either sign.
    distribution = np.ones(1)
    for size in np.abs(differences):
        if size:
            distribution = (np.pad(distribution, (0, 2*size)) + np.pad(distribution, (2*size, 0))) / 2
    distance = np.abs(np.arange(len(distribution)) - len(distribution)//2)
    return float(distribution[distance >= abs(sum(differences))].sum())


def holm(pvalues):
    order = np.argsort(pvalues)
    ranked = np.asarray(pvalues)[order] * np.arange(len(pvalues), 0, -1)
    adjusted = np.empty(len(order))
    adjusted[order] = np.minimum(1., np.maximum.accumulate(ranked))
    return adjusted


def resample_test(counts, draws, seed):
    """Shared bootstrap multiplicities and swap masks for all models and all seeds."""
    # Explicit cluster axis allows multiple sentences and different labels in one tweet.
    # Shape: clusters x model x seed x gold x predicted.
    n = len(counts)
    shape = counts.shape[1:]
    flat = counts.reshape(n, -1)
    bootstrap, swapped = [], []
    rng = np.random.default_rng(seed)
    for offset in range(0, draws, 250):
        batch = min(draws-offset, 250)
        weights = rng.multinomial(n, np.full(n, 1/n), size=batch)
        bootstrap.append(mean_f1((weights @ flat).reshape(batch, *shape)))
        mask = rng.integers(0, 2, size=(batch, n))
        swapped.append((mask @ flat).reshape(batch, *shape))
    return np.concatenate(bootstrap), np.concatenate(swapped)


def comparisons(test_counts, indicators, weights, means, draws, seed):
    names = list(test_counts)
    counts = np.stack([np.stack(test_counts[k], axis=1) for k in names], axis=1)
    totals = counts.sum(axis=0)
    point = mean_f1(totals)
    if not np.allclose(point, [means[k]['test_macro_f1'] for k in names], atol=1e-12, rtol=0):
        raise ValueError('Cluster and row estimates do not agree')
    with threadpool_limits(limits=2):
        samples, subset = resample_test(counts, draws, seed)
    for i,k in enumerate(names):
        lo, hi = np.quantile(samples[:, i], [.025, .975])
        means[k].update(test_macro_f1_low=float(lo), test_macro_f1_high=float(hi))
    tests = []
    for j,i in combinations(range(len(names)), 2):
        a,b = names[i], names[j]
        delta = point[i]-point[j]
        # A receives B's predictions for the selected clusters and vice versa.
        move = subset[:,j]-subset[:,i]
        null = mean_f1(totals[i]+move) - mean_f1(totals[j]-move)
        p = (1 + np.count_nonzero(np.abs(null) >= abs(delta)-1e-12)) / (draws+1)
        lo, hi = np.quantile(samples[:,i]-samples[:,j], [.025,.975])
        tests.append(dict(model=a, reference=b, metric='test_macro_f1', units=len(counts), estimate=delta,
                          low=lo, high=hi, p_raw=p, method='cluster swap Monte Carlo'))
        for col, metric in [(0,'CCR'), (2,'CCCR')]:
            diff = indicators[a][:,col]-indicators[b][:,col]
            integers = np.rint(diff * len(SEEDS)).astype(int)
            lo, hi = np.quantile(weights @ diff, [.025,.975])
            tests.append(dict(model=a, reference=b, metric=metric, units=len(diff), estimate=diff.mean(),
                              low=lo, high=hi, p_raw=exact_flip_pvalue(integers), method='exact opinion swap'))
    for row, value in zip(tests, holm([r['p_raw'] for r in tests]), strict=True):
        row['p_holm'] = value
    return tests


def flip_analysis(all_groups):
    """Decompose each ordered form pair into gains, losses, wrong-to-wrong and agreement."""
    summary, transitions = [], []
    for model, runs in all_groups.items():
        for a,b in combinations(FORMS,2):
            categories = defaultdict(Counter)
            for run, groups in runs.items():
                for g in groups:
                    gold = g['gold']
                    if g[a] == g[b]:
                        outcome = 'same_correct' if g[a] == gold else 'same_wrong'
                    else:
                        outcome = 'lost' if g[a] == gold else 'gained' if g[b] == gold else 'both_wrong'
                        transitions.append(dict(model=model, run=run, group_id=g['group_id'], gold=gold,
                                                form_a=a, form_b=b, prediction_a=g[a], prediction_b=g[b],
                                                outcome=outcome))
                    for key in ('all',gold):
                        categories[key][outcome] += 1
            for label, c in categories.items():
                flips = c['lost'] + c['gained'] + c['both_wrong']
                summary.append(dict(model=model, form_a=a, form_b=b, gold=label,
                                    opinions=c.total()//len(runs), seeds=len(runs), comparisons=c.total(),
                                    lost=c['lost'], gained=c['gained'], both_wrong=c['both_wrong'],
                                    same_correct=c['same_correct'], same_wrong=c['same_wrong'],
                                    flip_rate=flips/c.total(), accuracy_change=(c['gained']-c['lost'])/c.total()))
    return summary, transitions
