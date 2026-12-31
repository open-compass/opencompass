import json
import os
import tempfile
import unittest

from opencompass.utils.raw_store import (append_raw_record, build_raw_index,
                                         find_raw_record, get_raw_record,
                                         open_raw_store, raw_path_for)


class TestRawStore(unittest.TestCase):

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.dir = self.tmp.name

    def tearDown(self):
        self.tmp.cleanup()

    def _roundtrip(self, suffix):
        path = os.path.join(self.dir, 'ds.raw.jsonl' + suffix)
        refs = []
        for i in range(5):
            rec = {
                'schema_version': '1',
                'idx': i,
                'response': {
                    'id': f'id-{i}',
                    'text': 'x' * (i + 1)
                }
            }
            refs.append(append_raw_record(path, rec))
        records = list(open_raw_store(path))
        self.assertEqual([r['idx'] for r in records], list(range(5)))
        for i, ref in enumerate(refs):
            self.assertEqual(ref['file'], os.path.basename(path))
            self.assertGreaterEqual(ref['offset'], 0)
            self.assertGreater(ref['length'], 0)
            got = get_raw_record(path, ref)
            self.assertEqual(got['idx'], i)
            self.assertEqual(got['response']['id'], f'id-{i}')

    def test_zst_roundtrip(self):
        try:
            import zstandard  # noqa: F401
        except Exception:
            self.skipTest('zstandard not installed')
        self._roundtrip('.zst')

    def test_gz_roundtrip(self):
        self._roundtrip('.gz')

    def test_plain_roundtrip(self):
        self._roundtrip('')

    def test_truncated_last_frame_discarded(self):
        path = os.path.join(self.dir, 'ds.raw.jsonl.gz')
        for i in range(3):
            append_raw_record(path, {'idx': i})
        with open(path, 'rb') as f:
            data = f.read()
        with open(path, 'wb') as f:
            f.write(data[:-5])
        records = list(open_raw_store(path))
        self.assertEqual(len(records), 2)

    def test_raw_path_for(self):
        p = raw_path_for('/tmp/x/gsm8k.json', use_zstd=True)
        self.assertEqual(p, '/tmp/x/gsm8k.raw.jsonl.zst')
        p2 = raw_path_for('/tmp/x/gsm8k_0.json', use_zstd=False)
        self.assertEqual(p2, '/tmp/x/gsm8k_0.raw.jsonl.gz')

    def test_build_raw_index_and_find(self):
        raw_path = os.path.join(self.dir, 'ds.raw.jsonl.gz')
        ref = append_raw_record(raw_path, {'idx': 0, 'response': {}})
        view_path = os.path.join(self.dir, 'ds.json')
        with open(view_path, 'w', encoding='utf-8') as f:
            json.dump(
                {
                    'meta': {
                        'schema_version': '2.0'
                    },
                    'predictions': {
                        '0': {
                            'idx': 0,
                            'raw_ref': ref
                        }
                    },
                }, f)
        index = build_raw_index(view_path)
        self.assertEqual(index['0'], ref)
        found = find_raw_record(raw_path, 0)
        self.assertEqual(found['idx'], 0)


if __name__ == '__main__':
    unittest.main()
