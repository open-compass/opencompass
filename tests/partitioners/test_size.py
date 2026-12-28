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

    def test_split_dataset_with_none_test_range(self):
        """Test split_dataset handles None test_range."""
        partitioner = SizePartitioner(
            out_dir=self.temp_dir.name,
            max_task_size=10000,
            dataset_size_path=f'{self.temp_dir.name}/dataset_size.json')
        partitioner._dataset_size = {'demo': 1000}

        splits = partitioner.split_dataset(self._make_dataset_cfg(None))
        self.assertEqual(len(splits), 2)
        self.assertEqual(splits[0]['reader_cfg']['test_range'], '[0: 500]')
        self.assertEqual(splits[1]['reader_cfg']['test_range'], '[500: 1000]')
        total = sum(
            partitioner._get_actual_size(s['reader_cfg']['test_range'], 1000)
            for s in splits)
        self.assertEqual(total, 1000)

    def test_split_dataset_max_task_size_smaller_than_factor(self):
        """Test split_dataset clamps step >= 1 when max_task_size < factor."""
        partitioner = SizePartitioner(
            out_dir=self.temp_dir.name,
            max_task_size=10,
            gen_task_coef=20,
            dataset_size_path=f'{self.temp_dir.name}/dataset_size.json')
        partitioner._dataset_size = {'demo': 3}

        splits = partitioner.split_dataset(self._make_dataset_cfg(''))
        self.assertEqual(len(splits), 3)
        self.assertEqual([s['reader_cfg']['test_range'] for s in splits],
                         ['[0: 1]', '[1: 2]', '[2: 3]'])

    def test_split_dataset_empty_range(self):
        """Test split_dataset returns empty list for zero-length test_range."""
        splits = self.partitioner.split_dataset(
            self._make_dataset_cfg('[0:0]'))
        self.assertEqual(splits, [])

    def test_partition_and_split_preserve_numeric_test_range(self):
        """Test numeric test_range is preserved without slice corruption."""
        partitioner = SizePartitioner(
            out_dir=self.temp_dir.name,
            max_task_size=1000,
            dataset_size_path=f'{self.temp_dir.name}/dataset_size.json')
        partitioner._dataset_size = {'demo': 1000}

        for test_range in (100, 0.5):
            with self.subTest(test_range=test_range):
                dataset_cfg = self._make_dataset_cfg(test_range)
                splits = partitioner.split_dataset(dataset_cfg)
                self.assertEqual(len(splits), 1)
                self.assertEqual(splits[0]['reader_cfg']['test_range'],
                                 test_range)

                tasks = partitioner.partition(
                    model_dataset_combinations=[{
                        'models': [ConfigDict({'abbr': 'm1'})],
                        'datasets': [dataset_cfg],
                    }],
                    work_dir=self.temp_dir.name,
                    out_dir=self.temp_dir.name,
                )
                self.assertEqual(len(tasks), 1)
                task_ds = tasks[0]['datasets'][0][0]
                self.assertEqual(task_ds['abbr'], 'demo')
                self.assertEqual(task_ds['reader_cfg']['test_range'],
                                 test_range)


if __name__ == '__main__':
    unittest.main()
