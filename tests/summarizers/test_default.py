"""Unit tests for DefaultSummarizer."""

import random
import statistics
import tempfile
import unittest
from unittest.mock import MagicMock, patch

from mmengine.config import ConfigDict

from opencompass.configs.summarizers.scireasoner import SciReasonerSummarizer
from opencompass.summarizers.default import DefaultSummarizer


class TestDefaultSummarizer(unittest.TestCase):
    """Test cases for DefaultSummarizer."""

    def setUp(self):
        """Set up test fixtures."""
        self.config = ConfigDict({
            'work_dir':
            tempfile.mkdtemp(),
            'models': [ConfigDict({'abbr': 'test_model'})],
            'datasets': [ConfigDict({'abbr': 'test_dataset'})]
        })

    def test_initialization(self):
        """Test DefaultSummarizer initialization."""
        summarizer = DefaultSummarizer(config=self.config)
        self.assertEqual(summarizer.cfg, self.config)
        self.assertIsNotNone(summarizer.logger)

    def test_initialization_with_dataset_abbrs(self):
        """Test DefaultSummarizer initialization with dataset_abbrs."""
        dataset_abbrs = ['dataset1', 'dataset2']
        summarizer = DefaultSummarizer(config=self.config,
                                       dataset_abbrs=dataset_abbrs)
        self.assertEqual(summarizer.dataset_abbrs, dataset_abbrs)

    def test_initialization_with_summary_groups(self):
        """Test DefaultSummarizer initialization with summary_groups."""
        summary_groups = [{
            'name': 'test_group',
            'subsets': ['dataset1', 'dataset2']
        }]
        summarizer = DefaultSummarizer(config=self.config,
                                       summary_groups=summary_groups)
        self.assertEqual(summarizer.summary_groups, summary_groups)

    def test_initialization_deprecates_prompt_db(self):
        """Test that prompt_db parameter is deprecated."""
        with patch(
                'opencompass.summarizers.default.get_logger') as mock_logger:
            mock_log = MagicMock()
            mock_logger.return_value = mock_log

            DefaultSummarizer(config=self.config, prompt_db='deprecated_value')

            # Should log a warning about prompt_db being deprecated
            mock_log.warning.assert_called()


class TestHarmonicMeanGroup(unittest.TestCase):
    """Test the ``harmonic_mean`` summary group metric (used by BBEH)."""

    summarizer_cls = DefaultSummarizer

    def setUp(self):
        self.config = ConfigDict({
            'work_dir': tempfile.mkdtemp(),
            'models': [ConfigDict({'abbr': 'test_model'})],
            'datasets': []
        })

    def _headline(self, values):
        abbrs = [f'task_{i}' for i in range(len(values))]
        summarizer = self.summarizer_cls(config=self.config)
        summarizer.summary_groups = [{
            'name': 'group',
            'subsets': abbrs,
            'metric': 'harmonic_mean'
        }]
        raw_results = {'test_model': {}}
        parsed_results = {
            'test_model':
            {abbr: {
                'score': value
            }
             for abbr, value in zip(abbrs, values)}
        }
        dataset_metrics = {abbr: ['score'] for abbr in abbrs}
        dataset_eval_mode = {abbr: 'gen' for abbr in abbrs}
        _, parsed_results, _, _ = summarizer._calculate_group_metrics(
            raw_results, parsed_results, dataset_metrics, dataset_eval_mode)
        return parsed_results['test_model']['group']['harmonic_mean']

    @staticmethod
    def _bbeh_adjusted_harmonic_mean(values):
        # BBEH paper (arXiv:2502.19187): add 1 to every accuracy (in %).
        return statistics.harmonic_mean([v + 1 for v in values])

    def test_raising_a_zero_score_does_not_lower_the_result(self):
        before = self._headline([20.0] * 22 + [0.0])
        after = self._headline([20.0] * 22 + [0.4])
        self.assertGreater(after, before)

    def test_monotone_in_every_score(self):
        rng = random.Random(0)
        for _ in range(200):
            values = [
                rng.choice([0.0, 0.5, rng.uniform(0, 100)]) for _ in range(5)
            ]
            base = self._headline(values)
            for i in range(len(values)):
                for delta in (0.1, 0.5, 1.0, 10.0):
                    raised = list(values)
                    raised[i] = min(raised[i] + delta, 100.0)
                    self.assertGreaterEqual(self._headline(raised),
                                            base - 1e-9)

    def test_matches_bbeh_adjusted_harmonic_mean(self):
        for values in ([20.0] * 22 + [0.0], [20.0] * 22 + [0.4],
                       [0.5, 30.0, 70.0], [10.0, 20.0, 40.0]):
            self.assertAlmostEqual(self._headline(values),
                                   self._bbeh_adjusted_harmonic_mean(values))

    def test_reproduces_bbeh_paper_table(self):
        # Per-task accuracies and the reported BBEH score from Table 2 of
        # the BBEH paper (arXiv:2502.19187v2).
        gemini_2_0_flash = [
            42.5, 27.0, 3.5, 52.0, 48.3, 14.0, 35.0, 4.5, 15.5, 59.5, 9.5,
            11.0, 11.0, 1.5, 37.5, 9.0, 18.5, 23.0, 0.5, 48.0, 18.5, 26.0, 44.5
        ]
        o3_mini_high = [
            53.0, 67.0, 59.5, 54.0, 58.3, 55.0, 52.5, 32.0, 17.0, 84.0, 73.0,
            16.0, 90.0, 56.5, 24.0, 49.5, 48.5, 26.5, 68.5, 76.5, 43.0, 77.5,
            67.5
        ]
        self.assertEqual(round(self._headline(gemini_2_0_flash), 1), 9.8)
        self.assertEqual(round(self._headline(o3_mini_high), 1), 44.8)

    def test_all_zero_scores(self):
        self.assertAlmostEqual(self._headline([0.0, 0.0, 0.0]), 1.0)


class TestSciReasonerHarmonicMeanGroup(TestHarmonicMeanGroup):
    """The SciReasoner summarizer carries its own copy of the aggregation."""

    summarizer_cls = SciReasonerSummarizer


if __name__ == '__main__':
    unittest.main()
