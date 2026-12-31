import json
import os
import tempfile
import unittest
from unittest.mock import MagicMock

from opencompass.tasks.openicl_eval import OpenICLEvalTask
from opencompass.utils.manifest import load_manifest


class TestOpenICLEvalMeta(unittest.TestCase):

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.dir = self.tmp.name
        pred_dir = os.path.join(self.dir, 'predictions', 'm')
        os.makedirs(pred_dir)
        with open(os.path.join(pred_dir, 'ds.json'), 'w',
                  encoding='utf-8') as f:
            json.dump(
                {
                    'meta': {
                        'schema_version': '2.0'
                    },
                    'predictions': {
                        '0': {
                            'idx': 0,
                            'status': 'success',
                            'error': None,
                            'prediction': {
                                'content': 'a',
                                'reasoning': ''
                            }
                        },
                        '1': {
                            'idx': 1,
                            'status': 'error',
                            'error': {
                                'type': 'timeout'
                            },
                            'prediction': {
                                'content': '',
                                'reasoning': ''
                            }
                        },
                    },
                }, f)

    def tearDown(self):
        self.tmp.cleanup()

    def test_save_results_meta_and_manifest_event(self):
        task = object.__new__(OpenICLEvalTask)
        task.work_dir = self.dir
        task.model_cfg = {'abbr': 'm'}
        task.dataset_cfg = {'abbr': 'ds'}
        task.cfg = {
            'config_ref': {
                'file': 'configs/x.py',
                'hash': 'sha256:abc'
            }
        }
        task.logger = MagicMock()
        task._save_results({'accuracy': 0.5})

        result_path = os.path.join(self.dir, 'results', 'm', 'ds.json')
        with open(result_path, encoding='utf-8') as f:
            result = json.load(f)
        self.assertEqual(result['accuracy'], 0.5)
        meta = result['meta']
        self.assertEqual(meta['infer_error_count'], 1)
        self.assertAlmostEqual(meta['infer_error_rate'], 0.5)
        self.assertEqual(meta['prediction_path'], 'predictions/m/ds.json')
        self.assertTrue(meta['prediction_file_hash'].startswith('sha256:'))
        self.assertEqual(meta['config_hash'], 'sha256:abc')

        manifest = load_manifest(self.dir)
        self.assertIn('m/ds', manifest['results'])
        event = manifest['results']['m/ds'][0]
        self.assertEqual(event['kind'], 'eval')
        self.assertEqual(event['prediction_path'], 'predictions/m/ds.json')
        self.assertEqual(event['config_hash'], 'sha256:abc')


if __name__ == '__main__':
    unittest.main()
