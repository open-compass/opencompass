import json
import tempfile
import unittest
from pathlib import Path

from mmengine import ConfigDict

from opencompass.summarizers.default_subjective import \
    DefaultSubjectiveSummarizer


class TestDefaultSubjectiveSummarizer(unittest.TestCase):

    def setUp(self):
        work_dir = tempfile.TemporaryDirectory()
        self.addCleanup(work_dir.cleanup)
        self.config = ConfigDict(
            work_dir=work_dir.name,
            eval=dict(partitioner=dict(models=[dict(abbr='model')])),
            models=[dict(abbr='model')],
            datasets=[dict(abbr='bench')])

    def write_result(self, base, result):
        name = f'{base}_model' if base else 'model'
        folder = Path(self.config.work_dir, 'results',
                      f'{name}_judged-by--judge')
        folder.mkdir(parents=True)
        (folder / 'bench.json').write_text(json.dumps(result))

    def test_average_available_comparisons(self):
        self.write_result('a', dict(score=20, accuracy=0, details=[1]))
        self.write_result('b', dict(score=80, accuracy=90, details=[2]))
        self.write_result('failed', dict(error='judge failed'))
        self.write_result('empty', dict(details=[]))

        cases = [
            ['a', 'b'],
            ['missing', 'a', 'b'],
            ['a', 'missing', 'b'],
            ['failed', 'a', 'empty', 'b'],
            ['b', 'failed', 'a'],
        ]
        for bases in cases:
            with self.subTest(bases=bases):
                self.config.datasets[0]['base_models'] = [
                    dict(abbr=base) for base in bases
                ]
                summarizer = DefaultSubjectiveSummarizer(self.config)
                raw, parsed, metrics, _ = summarizer._pick_up_results('judge')
                expected = dict(score=50, accuracy=45)
                self.assertEqual(raw['model']['bench'], expected)
                self.assertEqual(parsed['model']['bench'], expected)
                self.assertEqual(metrics['bench'], ['score', 'accuracy'])

    def test_zero_score_counts_in_three_way_mean(self):
        self.config.datasets[0]['base_models'] = [
            dict(abbr=base) for base in ('a', 'b', 'c')
        ]
        for base, score in zip(('a', 'b', 'c'), (0, 30, 90)):
            self.write_result(base, dict(score=score, type='pairwise'))
        summarizer = DefaultSubjectiveSummarizer(self.config)
        raw, parsed, _, _ = summarizer._pick_up_results('judge')
        self.assertEqual(raw['model']['bench'], dict(score=40,
                                                     type='pairwise'))
        self.assertEqual(parsed['model']['bench'], dict(score=40))

    def test_single_judge_error_is_preserved_without_a_score(self):
        self.write_result('', dict(error='judge failed'))
        summarizer = DefaultSubjectiveSummarizer(self.config)
        raw, parsed, metrics, _ = summarizer._pick_up_results('judge')
        self.assertEqual(raw['model']['bench'], dict(error='judge failed'))
        self.assertEqual(parsed['model'], {})
        self.assertEqual(metrics, {})
