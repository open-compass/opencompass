import json
import os
import tempfile
import unittest

from opencompass.utils.force_rerun import (apply_force, collect_force_paths,
                                           validate_force_args)
from opencompass.utils.manifest import load_manifest


class TestForceRerun(unittest.TestCase):

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.dir = self.tmp.name
        self.model_cfg = {'abbr': 'm'}
        self.ds_cfg = {'abbr': 'gsm8k'}
        self.ds_cfg_v2 = {'abbr': 'gsm8k_v2'}

    def tearDown(self):
        self.tmp.cleanup()

    def _touch(self, *parts):
        path = os.path.join(self.dir, *parts)
        os.makedirs(os.path.dirname(path), exist_ok=True)
        with open(path, 'w') as f:
            f.write('{}')
        return path

    def test_validate_force_args(self):
        self.assertIsNone(validate_force_args(None, 'all', 'latest'))
        self.assertIsNone(validate_force_args('infer', 'all', None))
        with self.assertRaises(ValueError):
            validate_force_args('infer', 'viz', 'latest')
        with self.assertRaises(ValueError):
            validate_force_args('infer', 'eval', 'latest')
        with self.assertRaises(ValueError):
            validate_force_args('error', 'eval', 'latest')
        with self.assertRaises(ValueError):
            validate_force_args('eval', 'infer', 'latest')
        self.assertEqual(validate_force_args('error', 'infer', 'latest'),
                         'error')

    def test_exact_match_does_not_touch_prefix_collision(self):
        pred = self._touch('predictions', 'm', 'gsm8k.json')
        raw = self._touch('predictions', 'm', 'gsm8k.raw.jsonl.gz')
        shard = self._touch('predictions', 'm', 'gsm8k_0.json')
        tmp = self._touch('predictions', 'm', 'tmp_gsm8k.jsonl')
        # different dataset with same prefix
        other = self._touch('predictions', 'm', 'gsm8k_v2.json')
        res = self._touch('results', 'm', 'gsm8k.json')
        res_replica = self._touch('results', 'm', 'gsm8k_replica0.json')
        res_judge = self._touch('results', 'm',
                                'gsm8k_llm_judge_replica0.json')
        res_other = self._touch('results', 'm', 'gsm8k_v2.json')

        paths = collect_force_paths(self.dir, [self.model_cfg], [self.ds_cfg],
                                    'infer')
        self.assertEqual(set(paths),
                         {pred, raw, shard, tmp, res, res_replica, res_judge})
        self.assertNotIn(other, paths)
        self.assertNotIn(res_other, paths)

    def test_apply_force_infer_removes_and_records_event(self):
        pred = self._touch('predictions', 'm', 'gsm8k.json')
        raw = self._touch('predictions', 'm', 'gsm8k.raw.jsonl.gz')
        other = self._touch('predictions', 'm', 'gsm8k_v2.json')
        removed = apply_force(self.dir, [self.model_cfg], [self.ds_cfg],
                              'infer')
        self.assertEqual(set(removed), {pred, raw})
        self.assertFalse(os.path.exists(pred))
        self.assertFalse(os.path.exists(raw))
        self.assertTrue(os.path.exists(other))
        backup_preds = [
            name for name in os.listdir(os.path.dirname(pred))
            if name.startswith('gsm8k.json.bak.')
        ]
        backup_raws = [
            name for name in os.listdir(os.path.dirname(raw))
            if name.startswith('gsm8k.raw.jsonl.gz.bak.')
        ]
        self.assertEqual(len(backup_preds), 1)
        self.assertEqual(len(backup_raws), 1)
        manifest = load_manifest(self.dir)
        self.assertEqual(len(manifest['removed']), 1)
        event = manifest['removed'][0]
        self.assertEqual(event['force'], 'infer')
        self.assertTrue(event['backup'])
        self.assertTrue(event['backup_suffix'].startswith('.bak.'))
        self.assertEqual(len(event['backup_paths']), 2)

    def test_apply_force_backup_collision(self):
        pred = self._touch('predictions', 'm', 'gsm8k.json')
        apply_force(self.dir, [self.model_cfg], [self.ds_cfg], 'infer')
        self._touch('predictions', 'm', 'gsm8k.json')
        apply_force(self.dir, [self.model_cfg], [self.ds_cfg], 'infer')
        backups = [
            name for name in os.listdir(os.path.dirname(pred))
            if 'gsm8k.json.bak.' in name
        ]
        self.assertEqual(len(backups), 2)

    def test_apply_force_error_filters_tmp_without_final(self):
        pred_dir = os.path.join(self.dir, 'predictions', 'm')
        os.makedirs(pred_dir, exist_ok=True)
        tmp_path = os.path.join(pred_dir, 'tmp_gsm8k.jsonl')
        records = [
            {
                'idx': 0,
                'status': 'success',
                'error': None
            },
            {
                'idx': 1,
                'status': 'error',
                'error': {
                    'type': 'timeout'
                }
            },
            {
                'idx': 2,
                'status': 'success',
                'error': None
            },
        ]
        with open(tmp_path, 'w', encoding='utf-8') as f:
            for record in records:
                f.write(json.dumps(record) + '\n')
        apply_force(self.dir, [self.model_cfg], [self.ds_cfg], 'error')
        self.assertTrue(os.path.exists(tmp_path))
        with open(tmp_path, encoding='utf-8') as f:
            kept = [json.loads(line) for line in f if line.strip()]
        self.assertEqual([r['idx'] for r in kept], [0, 2])
        backups = [
            name for name in os.listdir(pred_dir)
            if name.startswith('tmp_gsm8k.jsonl.bak.')
        ]
        self.assertEqual(len(backups), 1)
        with open(os.path.join(pred_dir, backups[0]), encoding='utf-8') as f:
            old = [json.loads(line) for line in f if line.strip()]
        self.assertEqual(len(old), 3)

    def test_apply_force_error_skips_v1_prediction(self):
        pred_dir = os.path.join(self.dir, 'predictions', 'm')
        os.makedirs(pred_dir, exist_ok=True)
        pred_path = os.path.join(pred_dir, 'gsm8k.json')
        with open(pred_path, 'w', encoding='utf-8') as f:
            json.dump(
                {'0': {
                    'origin_prompt': 'p',
                    'prediction': 'x',
                    'gold': 'g'
                }}, f)
        res = self._touch('results', 'm', 'gsm8k.json')

        removed = apply_force(self.dir, [self.model_cfg], [self.ds_cfg],
                              'error')

        self.assertEqual(removed, [])
        self.assertTrue(os.path.exists(pred_path))
        self.assertTrue(os.path.exists(res))
        self.assertFalse(
            any(
                name.startswith('gsm8k.json.bak.')
                for name in os.listdir(pred_dir)))
        self.assertFalse(
            any(
                name.startswith('gsm8k.json.bak.')
                for name in os.listdir(os.path.dirname(res))))
        self.assertFalse(
            os.path.exists(os.path.join(pred_dir, 'tmp_gsm8k.jsonl')))

    def test_apply_force_error_keeps_success_in_tmp(self):
        pred_dir = os.path.join(self.dir, 'predictions', 'm')
        os.makedirs(pred_dir, exist_ok=True)
        pred_path = os.path.join(pred_dir, 'gsm8k.json')
        with open(pred_path, 'w', encoding='utf-8') as f:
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
                                'content': 'ok',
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
        res = self._touch('results', 'm', 'gsm8k.json')
        apply_force(self.dir, [self.model_cfg], [self.ds_cfg], 'error')
        self.assertFalse(os.path.exists(pred_path))
        self.assertFalse(os.path.exists(res))
        self.assertTrue(
            any(
                name.startswith('gsm8k.json.bak.')
                for name in os.listdir(pred_dir)))
        self.assertTrue(
            any(
                name.startswith('gsm8k.json.bak.')
                for name in os.listdir(os.path.dirname(res))))
        tmp_path = os.path.join(pred_dir, 'tmp_gsm8k.jsonl')
        self.assertTrue(os.path.exists(tmp_path))
        with open(tmp_path, encoding='utf-8') as f:
            lines = [json.loads(line) for line in f if line.strip()]
        self.assertEqual(len(lines), 1)
        self.assertEqual(lines[0]['idx'], 0)
        self.assertEqual(lines[0]['status'], 'success')


if __name__ == '__main__':
    unittest.main()
