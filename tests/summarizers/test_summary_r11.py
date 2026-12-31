"""Tests for the R11 summary rework (DefaultSummarizer)."""

import json
import os
import tempfile
import unittest

from mmengine.config import ConfigDict

from opencompass.summarizers.default import DefaultSummarizer
from opencompass.utils.manifest import load_manifest


def _write(path, data):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, 'w', encoding='utf-8') as f:
        json.dump(data, f, ensure_ascii=False)


def _v2_prediction(stats):
    return {
        'meta': {
            'schema_version': '2.0',
            'model': {
                'think_tag': '</think>'
            },
            'stats': stats,
        },
        'predictions': {
            '0': {
                'idx': 0,
                'status': 'success',
                'prediction': {
                    'content': 'x',
                    'reasoning': ''
                },
            }
        },
    }


class TestSummaryR11(unittest.TestCase):

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.dir = self.tmp.name
        self.config = ConfigDict({
            'work_dir':
            self.dir,
            'models': [
                ConfigDict({'abbr': 'model_a'}),
                ConfigDict({'abbr': 'model_b'}),
            ],
            'datasets': [
                ConfigDict({
                    'abbr':
                    'ds1',
                    'infer_cfg':
                    ConfigDict({
                        'prompt_template':
                        ConfigDict({'type': 'PromptTemplate'}),
                        'retriever':
                        ConfigDict({'type': 'ZeroRetriever'}),
                        'inferencer':
                        ConfigDict({'type': 'GenInferencer'}),
                    }),
                }),
                ConfigDict({
                    'abbr':
                    'ds2',
                    'infer_cfg':
                    ConfigDict({
                        'prompt_template':
                        ConfigDict({'type': 'PromptTemplate'}),
                        'retriever':
                        ConfigDict({'type': 'ZeroRetriever'}),
                        'inferencer':
                        ConfigDict({'type': 'GenInferencer'}),
                    }),
                }),
            ],
        })
        # results
        _write(
            os.path.join(self.dir, 'results', 'model_a', 'ds1.json'), {
                'accuracy': 0.9,
                'meta': {
                    'infer_error_count': 0,
                    'infer_error_rate': 0.0
                }
            })
        _write(os.path.join(self.dir, 'results', 'model_a', 'ds2.json'),
               {'accuracy': 0.8})
        _write(os.path.join(self.dir, 'results', 'model_b', 'ds1.json'),
               {'accuracy': 0.7})
        _write(os.path.join(self.dir, 'results', 'model_b', 'ds2.json'),
               {'accuracy': 0.6})

        # predictions: model_a/ds1 v2 with stats; model_a/ds2 v1 (no meta)
        _write(
            os.path.join(self.dir, 'predictions', 'model_a', 'ds1.json'),
            _v2_prediction({
                'total': 10,
                'success': 9,
                'error': 1,
                'error_by_type': {
                    'timeout': 1
                },
                'finish_reason': {
                    'stop': 8,
                    'length': 1,
                    'error': 1,
                    'null': 0
                },
                'tokens': {
                    'input': 1000,
                    'output': 2000,
                    'reasoning': 0,
                    'source': {
                        'response': 9,
                        'local': 0
                    }
                },
                'cost': {
                    'total': 1.23,
                    'currency': 'USD',
                    'basis': 'computed'
                },
                'wall_time_s': 100,
                'latency_ms': None,
            }))
        _write(os.path.join(self.dir, 'predictions', 'model_a', 'ds2.json'),
               {'0': {
                   'origin_prompt': 'p',
                   'prediction': 'x',
                   'gold': 'g'
               }})
        # model_b predictions missing entirely

    def tearDown(self):
        self.tmp.cleanup()

    def _summarize(self, summarizer=None, time_str='20260101_000000'):
        summarizer = summarizer or DefaultSummarizer(config=self.config)
        summarizer.summarize(time_str=time_str)
        return summarizer

    def test_files_and_no_txt(self):
        self._summarize()
        summary_dir = os.path.join(self.dir, 'summary')
        files = set(os.listdir(summary_dir))
        self.assertIn('summary_20260101_000000.csv', files)
        self.assertIn('summary_20260101_000000.md', files)
        self.assertIn('summary_20260101_000000_details.md', files)
        self.assertNotIn('summary_20260101_000000.txt', files)

    def test_details_md_structure(self):
        self._summarize()
        path = os.path.join(self.dir, 'summary',
                            'summary_20260101_000000_details.md')
        content = open(path, encoding='utf-8').read()
        self.assertIn('# Summary Details 20260101_000000', content)
        self.assertIn('## Model details', content)
        self.assertIn('### model_a', content)
        self.assertIn('### model_b', content)
        header = ('| dataset | version | metric | mode | score | n | err | '
                  'trunc% | avg_in_tok | avg_out_tok | total_infer_time_s | '
                  'total_infer_cost |')
        self.assertIn(header, content)
        # model_a/ds1 stats row
        self.assertIn('| ds1 |', content)
        self.assertIn(
            '| 0.90 | 10 | 1 (10.0%) | 10.0% | 100 | 200 | 100 | '
            '1.23 USD |', content)
        # v1 prediction (model_a/ds2) -> all '-'
        self.assertIn('| ds2 |', content)
        # raw results section with fenced json per model
        self.assertIn('## Raw results', content)
        self.assertIn('```json', content)
        self.assertIn('"accuracy": 0.9', content)

    def test_manifest_summary_event(self):
        self._summarize()
        manifest = load_manifest(self.dir)
        self.assertEqual(len(manifest['summaries']), 1)
        event = manifest['summaries'][0]
        self.assertEqual(event['status'], 'success')
        self.assertEqual(len(event['paths']), 3)
        self.assertTrue(event['paths'][0].endswith('.csv'))
        self.assertTrue(event['paths'][1].endswith('.md'))
        self.assertTrue(event['paths'][2].endswith('_details.md'))
        self.assertTrue(event['input_digest'].startswith('sha256:'))
        self.assertEqual(event['input_count'], 4)

    def test_input_digest_changes_with_prediction_meta(self):
        self._summarize(time_str='t1')
        manifest1 = load_manifest(self.dir)
        digest1 = manifest1['summaries'][-1]['input_digest']
        # change prediction meta
        _write(
            os.path.join(self.dir, 'predictions', 'model_a', 'ds1.json'),
            _v2_prediction({
                'total': 20,
                'success': 20,
                'error': 0,
                'error_by_type': {},
                'finish_reason': {
                    'stop': 20
                },
                'tokens': {
                    'input': 1,
                    'output': 2,
                    'reasoning': 0,
                    'source': {
                        'response': 20,
                        'local': 0
                    }
                },
                'cost': None,
                'wall_time_s': 1,
                'latency_ms': None,
            }))
        self._summarize(time_str='t2')
        manifest2 = load_manifest(self.dir)
        digest2 = manifest2['summaries'][-1]['input_digest']
        self.assertNotEqual(digest1, digest2)

    def test_summary_always_regenerated(self):
        self._summarize(time_str='t1')
        # second call with unchanged inputs still writes new files
        summarizer = DefaultSummarizer(config=self.config)
        summarizer.summarize(time_str='t2')
        summary_dir = os.path.join(self.dir, 'summary')
        self.assertTrue(
            os.path.exists(os.path.join(summary_dir, 'summary_t2_details.md')))
        manifest = load_manifest(self.dir)
        self.assertEqual(len(manifest['summaries']), 2)

    def test_missing_prediction_err_fallback(self):
        # model_b has no predictions; add eval meta fallback
        _write(
            os.path.join(self.dir, 'results', 'model_b', 'ds1.json'), {
                'accuracy': 0.7,
                'meta': {
                    'infer_error_count': 2,
                    'infer_error_rate': 0.2
                }
            })
        self._summarize()
        path = os.path.join(self.dir, 'summary',
                            'summary_20260101_000000_details.md')
        content = open(path, encoding='utf-8').read()
        self.assertIn('2 (20.0%)', content)

    def test_group_row_aggregates_stats(self):
        summarizer = DefaultSummarizer(config=self.config,
                                       summary_groups=[{
                                           'name':
                                           'grp',
                                           'subsets': ['ds1', 'ds2']
                                       }])
        self._summarize(summarizer=summarizer)
        path = os.path.join(self.dir, 'summary',
                            'summary_20260101_000000_details.md')
        content = open(path, encoding='utf-8').read()
        self.assertIn('| grp |', content)
        # group row n=10 from ds1 (ds2 has no stats)
        lines = [
            line for line in content.splitlines() if line.startswith('| grp |')
        ]
        self.assertTrue(lines)
        self.assertIn('| 10 |', lines[0])

    def test_detail_table_columns_consistent(self):
        self._summarize()
        path = os.path.join(self.dir, 'summary',
                            'summary_20260101_000000_details.md')
        content = open(path, encoding='utf-8').read()
        table_rows = [
            line for line in content.splitlines()
            if line.startswith('| ') and not line.startswith('| ---')
        ]
        self.assertTrue(table_rows)
        widths = {row.count('|') for row in table_rows}
        self.assertEqual(len(widths), 1, f'ragged table rows: {table_rows}')

    def test_csv_and_md_format_unchanged(self):
        self._summarize()
        md = open(os.path.join(self.dir, 'summary',
                               'summary_20260101_000000.md'),
                  encoding='utf-8').read()
        first_line = md.splitlines()[0]
        self.assertEqual(
            first_line,
            '| dataset | version | metric | mode | model_a | model_b |')
        csv = open(os.path.join(self.dir, 'summary',
                                'summary_20260101_000000.csv'),
                   encoding='utf-8').read()
        self.assertEqual(csv.splitlines()[0],
                         'dataset,version,metric,mode,model_a,model_b')


if __name__ == '__main__':
    unittest.main()
