"""Regression tests for merging multi-model summary tables."""

import unittest
from copy import deepcopy

from mmengine.config import ConfigDict

from opencompass.summarizers.multi_model import MultiModelSummarizer


class TestMultiModelMerge(unittest.TestCase):

    def summary(self, model, rows):
        config = ConfigDict(work_dir='.',
                            models=[dict(abbr=model)],
                            datasets=[])
        summary = MultiModelSummarizer(config)
        summary.table.extend(deepcopy(rows))
        return summary

    def test_reordered_rows_match_by_metadata(self):
        left = self.summary('A', [
            ['--- Exam ---', '-', '-', '-', '-'],
            ['X', 'v1', 'accuracy', 'gen', '80.00'],
            ['Y', 'v1', 'accuracy', 'gen', '60.00'],
            ['Y', 'v1', 'recall', 'gen', '20.00'],
        ])
        right = self.summary('B', [
            ['--- Exam ---', '-', '-', '-', '-'],
            ['Y', 'v1', 'recall', 'gen', '30.00'],
            ['Y', 'v1', 'accuracy', 'gen', '70.00'],
            ['X', 'v1', 'accuracy', 'gen', '90.00'],
        ])
        left.merge(right)
        self.assertEqual(left.table, [
            ['dataset', 'version', 'metric', 'mode', 'A', 'B'],
            ['--- Exam ---', '-', '-', '-', '-', '-'],
            ['X', 'v1', 'accuracy', 'gen', '80.00', '90.00'],
            ['Y', 'v1', 'accuracy', 'gen', '60.00', '70.00'],
            ['Y', 'v1', 'recall', 'gen', '20.00', '30.00'],
        ])

    def test_incompatible_rows_leave_summary_unchanged(self):
        first = ['X', 'v1', 'accuracy', 'gen', '80.00']
        second = ['Y', 'v1', 'accuracy', 'gen', '60.00']
        for rows in [
            [first],
            [first, ['Z', 'v1', 'accuracy', 'gen', '90.00']],
            [first, ['Y', 'v2', 'accuracy', 'gen', '90.00']],
            [first, ['Y', 'v1', 'recall', 'gen', '90.00']],
            [first, ['Y', 'v1', 'accuracy', 'ppl', '90.00']],
            [first, first],
        ]:
            with self.subTest(rows=rows):
                left = self.summary('A', [first, second])
                before = deepcopy(left.table)
                with self.assertRaises(ValueError):
                    left.merge(self.summary('B', rows))
                self.assertEqual(left.table, before)
                self.assertNotIn('B', left.models_summary_group_metrics)

    def test_duplicate_model_is_rejected_before_merge(self):
        rows = [['X', 'v1', 'accuracy', 'gen', '80.00']]
        left = self.summary('A', rows)
        before = deepcopy(left.table)
        with self.assertRaises(ValueError):
            left.merge(self.summary('A', rows))
        self.assertEqual(left.table, before)

    def test_merge_multiple_models_keeps_left_sections(self):
        row = ['X', 'v1', 'accuracy', 'gen', '80.00']
        section = ['--- Exam ---', '-', '-', '-', '-']
        left = self.summary('A', [section, row])
        right = self.summary('B', [row])
        right.merge(self.summary('C', [row]))
        left.merge(right)
        self.assertEqual(left.table[0][4:], ['A', 'B', 'C'])
        self.assertEqual(left.table[1][4:], ['-', '-', '-'])
        self.assertEqual(left.table[2][4:], ['80.00', '80.00', '80.00'])
        self.assertEqual(set(left.models_summary_group_metrics),
                         {'A', 'B', 'C'})
