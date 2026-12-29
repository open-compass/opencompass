"""Unit tests for SizePartitioner."""

import tempfile
import unittest

from mmengine.config import ConfigDict

from opencompass.partitioners.size import SizePartitioner


class TestSizePartitioner(unittest.TestCase):
    """Test cases for SizePartitioner."""

    def setUp(self):
        """Set up test fixtures."""
        self.temp_dir = tempfile.TemporaryDirectory()
        self.partitioner = SizePartitioner(
            out_dir=self.temp_dir.name,
            dataset_size_path=f'{self.temp_dir.name}/dataset_size.json')
        self.partitioner._dataset_size = {'demo': 1000}

    def tearDown(self):
        """Clean up test fixtures."""
        self.temp_dir.cleanup()

    def _make_dataset_cfg(self, test_range):
        return ConfigDict({
            'abbr': 'demo',
            'reader_cfg': {
                'test_range': test_range
            },
            'infer_cfg': {
                'prompt_template': {
                    'template': '{question}'
                }
            }
        })

    def test_get_actual_size_handles_supported_test_range_types(self):
        """Test actual size calculation for supported test_range types."""
        cases = [
            (None, 1000),
            ('', 1000),
            (0, 1000),
            (-1, 1000),
            (1000, 1000),
            (100, 100),
            (0.5, 500),
            ('[:100]', 100),
            ('[100:200]', 100),
            ('[::2]', 500),
            ('[:100][10:20]', 10),
        ]

        for test_range, expected_size in cases:
            with self.subTest(test_range=test_range):
                self.assertEqual(
                    self.partitioner._get_actual_size(test_range, 1000),
                    expected_size)

    def test_get_cost_handles_non_string_test_range(self):
        """Test get_cost does not fail on non-string test_range values."""
        cases = [
            (None, (1000, 20), 20000),
            (100, (100, 20), 2000),
            (0.5, (500, 20), 10000),
            (0, (1000, 20), 20000),
        ]

        for test_range, raw_factors, expected_cost in cases:
            dataset_cfg = self._make_dataset_cfg(test_range)
            with self.subTest(test_range=test_range):
                self.assertEqual(
                    self.partitioner.get_cost(dataset_cfg,
                                              get_raw_factors=True),
                    raw_factors)
                self.assertEqual(self.partitioner.get_cost(dataset_cfg),
                                 expected_cost)

    def test_partitions_raw_prompt_dataset(self):
        self.partitioner.gen_task_coef = 12
        self.partitioner.max_task_size = 6000
        dataset_cfg = self._make_dataset_cfg('')
        dataset_cfg.infer_cfg.prompt_template = ConfigDict(
            type='RawPromptTemplate',
            messages=[dict(role='user', content='{question}')],
        )
        cfg = ConfigDict(
            models=[dict(abbr='demo-model')],
            datasets=[dataset_cfg],
            work_dir=self.temp_dir.name,
        )

        tasks = self.partitioner(cfg)

        self.assertEqual(len(tasks), 2)
        self.assertEqual(
            [task.datasets[0][0].reader_cfg.test_range for task in tasks],
            ['[0: 500]', '[500: 1000]'],
        )

    def test_get_cost_counts_ppl_labels(self):
        dataset_cfg = self._make_dataset_cfg('')
        template = dict(
            type='PromptTemplate',
            template={
                'A': '{question} A',
                'B': '{question} B',
                'C': '{question} C',
            },
        )
        for key in ('prompt_template', 'ice_template'):
            with self.subTest(template_key=key):
                dataset_cfg.infer_cfg = ConfigDict({key: template})
                self.assertEqual(self.partitioner.get_cost(dataset_cfg), 3000)


if __name__ == '__main__':
    unittest.main()
