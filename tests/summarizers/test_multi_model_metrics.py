"""Regression tests for matching model results by metric name."""

import json
import tempfile
import unittest
from pathlib import Path

from mmengine.config import ConfigDict

from opencompass.summarizers.multi_model import MultiModelSummarizer


class TestMultiModelMetrics(unittest.TestCase):

    def summarize(self, first, second, **kwargs):
        with tempfile.TemporaryDirectory() as work_dir:
            for model, result in [('A', first), ('B', second)]:
                path = Path(work_dir) / 'results' / model / 'exam.json'
                path.parent.mkdir(parents=True)
                path.write_text(json.dumps(result), encoding='utf-8')
            infer_cfg = dict(inferencer=dict(type='GenInferencer'),
                             retriever={})
            config = ConfigDict(
                work_dir=work_dir,
                models=[dict(abbr='A'), dict(abbr='B')],
                datasets=[dict(abbr='exam', infer_cfg=infer_cfg)])
            return MultiModelSummarizer(config, **kwargs)

    def test_custom_metrics_in_different_orders(self):
        summary = self.summarize(
            dict(precision=90, recall=20),
            dict(recall=30, precision=80),
            summary_groups=[dict(name='group', subsets=['exam'])])
        self.assertEqual([row[2:] for row in summary.table[1:]], [
            ['precision', 'gen', '90.00', '80.00'],
            ['recall', 'gen', '20.00', '30.00'],
            ['naive_average', 'gen', '90.00', '80.00'],
        ])

    def test_partial_results_keep_all_metrics_and_zero(self):
        summary = self.summarize(dict(precision=0, bp=1),
                                 dict(recall=30, accuracy=80, details=[]))
        self.assertEqual([row[2:] for row in summary.table[1:]], [
            ['accuracy', 'gen', '-', '80.00'],
            ['precision', 'gen', '0.00', '-'],
            ['recall', 'gen', '-', '30.00'],
        ])

    def test_explicit_selection_and_default_metric(self):
        summary = self.summarize(dict(recall=20, accuracy=90),
                                 dict(accuracy=80),
                                 dataset_abbrs=['exam', ('exam', 'recall')])
        self.assertEqual([row[2:] for row in summary.table[1:]], [
            ['accuracy', 'gen', '90.00', '80.00'],
            ['recall', 'gen', '20.00', '-'],
        ])

    def test_empty_result_does_not_erase_other_models(self):
        summary = self.summarize(dict(accuracy=75), dict(details=[]))
        self.assertEqual(summary.table[1][2:],
                         ['accuracy', 'gen', '75.00', '-'])

    def test_group_does_not_substitute_a_different_metric(self):
        group = dict(name='group', subsets=['exam'], weights={'exam': 1})
        summary = self.summarize(dict(accuracy=70),
                                 dict(recall=90),
                                 summary_groups=[group])
        self.assertEqual(summary.table[-1][2:],
                         ['weighted_average', 'gen', '70.00', '-'])
