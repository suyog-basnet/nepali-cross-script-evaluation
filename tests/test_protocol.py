"""Regression tests for the leakage and consistency errors that can bias this study."""
from pathlib import Path
from itertools import product
import sys
import tempfile
import unittest

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
from compare import indicators, intervals
from dataset import FORMS, SOURCE, digest, load_data, norm, read_csv, validate
from evaluate_consistency import agreement
from phase1_review import load_reviews, validate as check_review
from paired_analysis import exact_flip_pvalue, flip_analysis, grouped_confusions, holm, mean_f1


def opinion(key, labels):
    return [dict(group_id=key, script=form, true_sentiment='positive', predicted_sentiment=label)
            for form, label in zip(FORMS, labels, strict=True)]


class ConsistencyTests(unittest.TestCase):
    def test_wrong_agreement_and_two_distinct_flip_patterns(self):
        a = opinion('a', ['positive'] * 3)
        b = opinion('b', ['negative'] * 3)
        c = opinion('c', ['positive', 'neutral', 'positive'])
        d = opinion('d', ['positive', 'negative', 'neutral'])
        stats, details = agreement([r for version in zip(a, b, c, d) for r in version])
        self.assertEqual((stats['CCR'], stats['PFR'], stats['CCCR']), (.5, .5, .25))
        self.assertEqual(stats['consistent_wrong'], 1)
        self.assertEqual(stats['pairwise_flips'], {'devanagari/romanized': .5,
                         'devanagari/code_mixed': .25, 'romanized/code_mixed': .5})
        # Two runs with identical group outcomes have a zero paired interval.
        values = np.array([indicators(row) for row in details])
        draws = np.eye(4)
        self.assertEqual(intervals(values-values, draws)['CCCR'], dict(estimate=0, low=0, high=0))

    def test_malformed_opinions_are_not_silently_scored(self):
        a = opinion('a', ['positive'] * 3)
        for invalid in (a[:2], a + a[:1], a[:2] + [dict(a[2], true_sentiment='negative')],
                        a[:2] + [dict(a[2], predicted_sentiment='missing')]):
            with self.subTest(rows=invalid), self.assertRaises(ValueError):
                agreement(invalid)


class ProtocolTests(unittest.TestCase):
    def test_different_sentences_same_tweet_are_leakage(self):
        data = load_data()
        controlled = data.pop('triplets')
        train = data['train']
        sentence = next(r for r in train if r['source'] == 'nepsee' and
                        any(s['split_group_id'] == r['split_group_id'] and s['group_id'] != r['group_id'] for s in train))
        train.remove(sentence)
        data['test'].append(sentence)
        with self.assertRaisesRegex(ValueError, "'tweet': 1"):
            validate(data, read_csv(SOURCE), controlled)

    def test_marks_and_windows_line_endings(self):
        self.assertNotEqual(norm('दिन'), norm('दीन'))
        self.assertEqual(norm('कसरी ?'), norm('कसरी'))
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / 'text.csv'
            path.write_bytes(b'a,b\r\n1,2\r\n')
            windows = digest(path)
            path.write_bytes(b'a,b\n1,2\n')
            self.assertEqual(digest(path), windows)

    def test_latest_decisions_require_named_confirmation(self):
        _, latest = load_reviews()
        sample = latest.iloc[:1].copy()
        for status in ('approved', 'rejected'):
            sample['ai_prefilled'] = 'N'
            sample['status'] = status
            sample['confirmed_by'] = '  '
            errors, _ = check_review(sample)
            self.assertTrue(any('missing human confirmation' in e for e in errors))


class PairedTests(unittest.TestCase):
    def test_exact_swap_matches_enumeration_with_ties(self):
        delta = np.array([3, 2, -1, 0, 1, 2])
        signs = np.array(list(product([-1, 1], repeat=len(delta))))
        expected = (np.abs(signs @ delta) >= abs(delta.sum())).mean()
        self.assertEqual(exact_flip_pvalue(delta), expected)
        self.assertEqual(exact_flip_pvalue(np.zeros(5, dtype=int)), 1)
        np.testing.assert_allclose(holm([.05,.003,.04,.001]), [.08,.009,.08,.004])

    def test_cluster_preserves_different_labels_and_averages_seed_scores(self):
        rows = [dict(split_group_id='tweet', true_sentiment=y, predicted_sentiment=y)
                for y in ('negative','neutral','positive')]
        correct = grouped_confusions(rows, {'tweet':0})
        wrong = grouped_confusions([dict(r,predicted_sentiment='positive') for r in rows], {'tweet':0})
        self.assertEqual(correct.shape, (1,3,3))
        # Perfect classification in one seed, only positive correct (F1=1/2) in the other.
        self.assertAlmostEqual(mean_f1(np.stack([correct[0],wrong[0]])), (1 + .5/3)/2)

    def test_flip_counts_distinguish_two_incorrect_predictions(self):
        rows = opinion('a', ['negative','neutral','positive']) + opinion('b', ['positive','neutral','neutral'])
        summary, events = flip_analysis({'example':{'one':agreement(rows)[1]}})
        pair = next(r for r in summary if r['form_a']=='devanagari' and r['form_b']=='romanized' and r['gold']=='all')
        self.assertEqual((pair['both_wrong'],pair['lost'],pair['gained']), (1,1,0))
        self.assertEqual(len(events),5)


if __name__ == '__main__':
    unittest.main()
