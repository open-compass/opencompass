"""Unit tests for OpenICLInferTask."""

import tempfile
import unittest
from unittest.mock import MagicMock

from mmengine.config import ConfigDict

from opencompass.tasks.openicl_infer import OpenICLInferTask


class TestOpenICLInferTaskStats(unittest.TestCase):

    def test_log_stats_summary(self):
        with tempfile.TemporaryDirectory() as work_dir:
            task = OpenICLInferTask(
                ConfigDict({
                    'work_dir': work_dir,
                    'models': [ConfigDict({'abbr': 'm'})],
                    'datasets': [[ConfigDict({'abbr': 'd'})]],
                    'max_error_rate': 0.5,
                    'on_infer_error': 'record',
                }))
        task.logger = MagicMock()
        task._dataset_stats = {
            '[m/d1]': {
                'model': 'm',
                'dataset': 'd1',
                'status': 'done',
                'expected_total': 2,
                'stats': {
                    'total': 2,
                    'success': 2,
                    'error': 0,
                    'error_by_type': {},
                    'finish_reason': {
                        'stop': 2
                    },
                },
            },
            '[m/d2]': {
                'model': 'm',
                'dataset': 'd2',
                'status': 'fail',
                'expected_total': 4,
                'stats': {
                    'total': 1,
                    'success': 0,
                    'error': 1,
                    'error_by_type': {
                        'timeout': 1
                    },
                    'finish_reason': {
                        'error': 1
                    },
                },
            },
        }
        task._log_stats_summary()
        messages = [call.args[0] for call in task.logger.info.call_args_list]
        self.assertEqual(messages[0], 'Infer task stats summary:')
        self.assertTrue(any('[m/d1]' in msg for msg in messages))
        self.assertTrue(any('status=fail' in msg for msg in messages))
        self.assertTrue(any(msg.startswith('  [TOTAL]') for msg in messages))
        self.assertTrue(any('max_error_rate=0.5' in msg for msg in messages))


if __name__ == '__main__':
    unittest.main()
