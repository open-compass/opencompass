import json
import os
import tempfile
import unittest

from opencompass.utils.manifest import (append_event, load_manifest,
                                        rebuild_manifest)


class TestManifest(unittest.TestCase):

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.dir = self.tmp.name

    def tearDown(self):
        self.tmp.cleanup()

    def test_append_and_fold(self):
        append_event(
            self.dir, {
                'kind': 'infer',
                'model': 'm',
                'dataset': 'd',
                'path': 'predictions/m/d.json',
                'raw': None,
                'config_hash': 'sha256:x',
                'config_path': 'configs/a.py',
                'status': 'success',
                'stats': {
                    'total': 2,
                    'error': 0
                }
            })
        append_event(
            self.dir, {
                'kind': 'eval',
                'model': 'm',
                'dataset': 'd',
                'path': 'results/m/d.json',
                'prediction_path': 'predictions/m/d.json',
                'config_hash': 'sha256:x'
            })
        append_event(
            self.dir, {
                'kind': 'summary',
                'paths':
                ['summary/s.csv', 'summary/s.md', 'summary/s_details.md'],
                'scope': {
                    'models': None,
                    'datasets': None
                },
                'input_digest': 'sha256:y',
                'input_count': 1,
                'summarizer_config_hash': None,
                'status': 'success'
            })
        snap = load_manifest(self.dir)
        self.assertIn('m/d', snap['predictions'])
        self.assertIn('m/d', snap['results'])
        self.assertEqual(len(snap['summaries']), 1)
        self.assertEqual(snap['summaries'][0]['paths'][-1],
                         'summary/s_details.md')
        self.assertIn('configs/a.py', snap['configs'])

    def test_corrupt_last_line_recovered(self):
        append_event(self.dir, {
            'kind': 'summary',
            'paths': [],
            'status': 'success'
        })
        jsonl = os.path.join(self.dir, 'manifest.jsonl')
        with open(jsonl, 'a', encoding='utf-8') as f:
            f.write('{"kind": "summary", "paths": [')
        # only the jsonl event stream is persisted; fold it on load
        self.assertFalse(
            os.path.exists(os.path.join(self.dir, 'manifest.json')))
        snap = load_manifest(self.dir)
        self.assertEqual(len(snap['summaries']), 1)

    def test_removed_event_prunes(self):
        append_event(
            self.dir, {
                'kind': 'infer',
                'model': 'm',
                'dataset': 'd',
                'path': 'predictions/m/d.json'
            })
        append_event(self.dir, {
            'kind': 'removed',
            'force': 'infer',
            'paths': ['predictions/m/d.json']
        })
        snap = load_manifest(self.dir)
        self.assertNotIn('m/d', snap['predictions'])
        self.assertEqual(len(snap['removed']), 1)

    def test_rebuild_manifest_from_disk(self):
        pred_dir = os.path.join(self.dir, 'predictions', 'm')
        os.makedirs(pred_dir)
        with open(os.path.join(pred_dir, 'd.json'), 'w') as f:
            json.dump({'0': {'prediction': 'x'}}, f)
        res_dir = os.path.join(self.dir, 'results', 'm')
        os.makedirs(res_dir)
        with open(os.path.join(res_dir, 'd.json'), 'w') as f:
            json.dump({'accuracy': 1.0}, f)
        snap = rebuild_manifest(self.dir)
        self.assertIn('m/d', snap['predictions'])
        self.assertIn('m/d', snap['results'])
        # old artifacts have no meta: fields are null
        self.assertIsNone(snap['predictions']['m/d']['config_hash'])
        self.assertIsNone(snap['predictions']['m/d']['raw'])


if __name__ == '__main__':
    unittest.main()
