import json
import os
import tempfile
import unittest

from opencompass.utils.manifest import (compute_config_hash, sanitize_config,
                                        strip_secrets)

from opencompass.utils.prediction import (  # isort: skip
    GenerationResult, build_dataset_meta, build_details, build_model_meta,
    build_record_from_generation_result, compute_cost, compute_prompt_hash,
    compute_sample_uid, compute_stats, legacy_text_from_prediction,
    load_prediction_meta, load_prediction_records, load_predictions,
    merge_stats, normalize_finish_reason, prediction_file_hash)


def _write_json(path, data):
    with open(path, 'w', encoding='utf-8') as f:
        json.dump(data, f, ensure_ascii=False)


def _v2_meta(think_tag='</think>'):
    return {
        'schema_version': '2.0',
        'model': {
            'think_tag': think_tag
        },
        'stats': {
            'total': 2
        },
    }


class TestPredictionLoader(unittest.TestCase):

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.dir = self.tmp.name

    def tearDown(self):
        self.tmp.cleanup()

    def test_v1_passthrough_and_ordering(self):
        path = os.path.join(self.dir, 'ds.json')
        _write_json(
            path, {
                '1': {
                    'origin_prompt': 'p1',
                    'prediction': 'a1',
                    'gold': 'g1'
                },
                '0': {
                    'origin_prompt': 'p0',
                    'prediction': 'a0',
                    'gold': 'g0'
                },
            })
        data = load_predictions(path, view='legacy')
        self.assertEqual(list(data.keys()), ['0', '1'])
        self.assertEqual(data['0']['prediction'], 'a0')
        # v1 legacy view is passed through unchanged
        self.assertIsInstance(data['1']['prediction'], str)

    def test_v1_list_prediction_passthrough(self):
        path = os.path.join(self.dir, 'ds.json')
        _write_json(path, {
            '0': {
                'origin_prompt': 'p',
                'prediction': ['a', 'b'],
                'gold': 'g'
            }
        })
        data = load_predictions(path, view='legacy')
        self.assertEqual(data['0']['prediction'], ['a', 'b'])

    def test_v2_legacy_projection(self):
        path = os.path.join(self.dir, 'ds.json')
        _write_json(
            path, {
                'meta': _v2_meta('</think>'),
                'predictions': {
                    '0': {
                        'idx': 0,
                        'status': 'success',
                        'error': None,
                        'origin_prompt': 'p0',
                        'gold': 'g0',
                        'prediction': {
                            'content': 'ans',
                            'reasoning': 'think'
                        },
                        'finish_reason': 'stop',
                        'details': {
                            'usage': {
                                'response': None,
                                'local': {
                                    'input_tokens': 5,
                                    'output_tokens': 7
                                }
                            }
                        },
                        'raw_ref': {
                            'file': 'ds.raw.jsonl.zst',
                            'offset': 0,
                            'length': 10
                        },
                    },
                    '1': {
                        'idx': 1,
                        'status': 'error',
                        'error': {
                            'type': 'timeout'
                        },
                        'origin_prompt': 'p1',
                        'gold': 'g1',
                        'prediction': {
                            'content': '',
                            'reasoning': ''
                        },
                        'finish_reason': 'error',
                        'details': None,
                        'raw_ref': None,
                    },
                },
            })
        data = load_predictions(path, view='legacy')
        self.assertEqual(list(data.keys()), ['0', '1'])
        self.assertEqual(data['0']['prediction'], 'think</think>ans')
        self.assertEqual(data['0']['res_length'], 7)
        self.assertEqual(data['0']['all_input_length'], 5)
        # error sample projects to empty prediction
        self.assertEqual(data['1']['prediction'], '')
        # all samples share the same key set (idx key etc.)
        self.assertEqual(set(data['0'].keys()), set(data['1'].keys()))

    def test_v2_view_returns_structured_records(self):
        path = os.path.join(self.dir, 'ds.json')
        _write_json(
            path, {
                'meta': _v2_meta(),
                'predictions': {
                    '0': {
                        'idx': 0,
                        'prediction': {
                            'content': 'ans',
                            'reasoning': ''
                        },
                        'status': 'success',
                    }
                },
            })
        data = load_predictions(path, view='v2')
        self.assertIsInstance(data['0']['prediction'], dict)
        self.assertEqual(data['0']['prediction']['content'], 'ans')

    def test_sharded_merge(self):
        base = os.path.join(self.dir, 'ds.json')
        for i, val in enumerate(['a', 'b']):
            _write_json(
                os.path.join(self.dir, f'ds_{i}.json'),
                {'0': {
                    'origin_prompt': 'p',
                    'prediction': val,
                    'gold': 'g'
                }})
        data = load_predictions(base, view='legacy')
        self.assertEqual(len(data), 2)
        self.assertEqual([data[k]['prediction'] for k in ('0', '1')],
                         ['a', 'b'])

    def test_sharded_v2_merge(self):
        base = os.path.join(self.dir, 'ds.json')
        for i in range(2):
            _write_json(
                os.path.join(self.dir, f'ds_{i}.json'), {
                    'meta': {
                        'schema_version': '2.0',
                        'model': {
                            'think_tag': '</think>'
                        },
                        'stats': {
                            'total': 1,
                            'success': 1,
                            'error': 0,
                            'tokens': {
                                'input': 10,
                                'output': 20,
                                'reasoning': 0,
                                'source': {
                                    'response': 1,
                                    'local': 0
                                }
                            },
                            'cost': {
                                'total': 1.0,
                                'currency': 'USD',
                                'basis': 'computed'
                            },
                            'wall_time_s': 5,
                            'finish_reason': {
                                'stop': 1
                            },
                        },
                    },
                    'predictions': {
                        '0': {
                            'idx': 0,
                            'status': 'success',
                            'prediction': {
                                'content': f'c{i}',
                                'reasoning': ''
                            },
                        }
                    },
                })
        meta = load_prediction_meta(base)
        self.assertEqual(meta['stats']['total'], 2)
        self.assertEqual(meta['stats']['tokens']['input'], 20)
        self.assertEqual(meta['stats']['cost']['total'], 2.0)
        data = load_predictions(base, view='legacy')
        self.assertEqual(data['1']['prediction'], 'c1')

    def test_v1_meta_is_none(self):
        path = os.path.join(self.dir, 'ds.json')
        _write_json(path, {'0': {'prediction': 'x'}})
        self.assertIsNone(load_prediction_meta(path))

    def test_load_prediction_records_with_error_first(self):
        path = os.path.join(self.dir, 'ds.json')
        _write_json(
            path, {
                'meta': _v2_meta(),
                'predictions': {
                    '0': {
                        'idx': 0,
                        'status': 'error',
                        'error': {
                            'type': 'timeout'
                        },
                        'prediction': {
                            'content': '',
                            'reasoning': ''
                        }
                    },
                    '1': {
                        'idx': 1,
                        'status': 'success',
                        'error': None,
                        'prediction': {
                            'content': 'x',
                            'reasoning': ''
                        }
                    },
                },
            })
        records = load_prediction_records(path)
        self.assertEqual(records['0']['status'], 'error')

    def test_prediction_file_hash(self):
        path = os.path.join(self.dir, 'ds.json')
        _write_json(path, {'0': {'prediction': 'x'}})
        self.assertTrue(prediction_file_hash(path).startswith('sha256:'))


class TestBuildMeta(unittest.TestCase):

    def test_dataset_meta_keeps_full_sanitized_config(self):
        cfg = {
            'abbr': 'ds',
            'type': 'opencompass.datasets.CustomDataset',
            'path': 'opencompass/ds',
            'reader_cfg': {
                'input_columns': ['q'],
                'output_column': 'a'
            },
            'infer_cfg': {
                'inferencer': {
                    'type': 'GenInferencer'
                }
            },
            'eval_cfg': {
                'evaluator': {
                    'type': 'JudgeEvaluator',
                    'judge_cfg': {
                        'key': 'sk-secret',
                        'model': 'judge'
                    },
                }
            },
            'extra_field': 'kept',
        }
        meta = build_dataset_meta(cfg, num_samples=3)
        self.assertEqual(meta['num_samples'], 3)
        self.assertEqual(meta['config']['extra_field'], 'kept')
        self.assertIn('eval_cfg', meta['config'])
        self.assertEqual(
            meta['config']['eval_cfg']['evaluator']['judge_cfg']['key'], '***')
        self.assertIsInstance(meta['infer_cfg'], dict)
        self.assertIn('eval_cfg', meta)
        self.assertEqual(meta['eval_cfg']['evaluator']['judge_cfg']['key'],
                         '***')

    def test_model_meta_keeps_full_sanitized_config(self):
        cfg = {
            'abbr': 'm',
            'type': 'T',
            'path': 'p',
            'key': 'sk-secret',
            'max_out_len': 128,
            'extra': {
                'api_key': 'k',
                'foo': 1
            },
        }
        meta = build_model_meta(cfg)
        self.assertEqual(meta['config']['extra']['api_key'], '***')
        self.assertEqual(meta['config']['extra']['foo'], 1)
        self.assertEqual(meta['config']['abbr'], 'm')


class TestHashesAndDetails(unittest.TestCase):

    def test_prompt_hash(self):
        h1 = compute_prompt_hash('hello')
        h2 = compute_prompt_hash('hello')
        h3 = compute_prompt_hash('world')
        self.assertEqual(h1, h2)
        self.assertNotEqual(h1, h3)
        self.assertTrue(h1.startswith('sha256:'))

    def test_sample_uid(self):
        row = {'question': 'q', 'answer': 'a', 'extra': 'x'}
        uid1 = compute_sample_uid('gsm8k', row, ['question'], 'answer')
        uid2 = compute_sample_uid('gsm8k', row, ['question'], 'answer')
        uid3 = compute_sample_uid('gsm8k', {
            'question': 'q2',
            'answer': 'a'
        }, ['question'], 'answer')
        self.assertEqual(uid1, uid2)
        self.assertNotEqual(uid1, uid3)
        self.assertTrue(uid1.startswith('gsm8k/'))

    def test_normalize_finish_reason(self):
        self.assertEqual(normalize_finish_reason('openai_chat', 'stop'),
                         'stop')
        self.assertEqual(normalize_finish_reason('openai_chat', 'length'),
                         'length')
        self.assertEqual(
            normalize_finish_reason('anthropic_messages', 'end_turn'), 'stop')
        self.assertEqual(
            normalize_finish_reason('anthropic_messages', 'max_tokens'),
            'length')
        self.assertEqual(
            normalize_finish_reason('gemini_generate_content', 'STOP'), 'stop')
        self.assertEqual(
            normalize_finish_reason('gemini_generate_content', 'SAFETY'),
            'content_filter')
        self.assertIsNone(
            normalize_finish_reason('gemini_generate_content', 'OTHER'))
        self.assertIsNone(
            normalize_finish_reason('openai_chat', 'some_new_enum'))
        self.assertEqual(
            normalize_finish_reason('openai_responses', 'completed'), 'stop')
        self.assertEqual(
            normalize_finish_reason('openai_responses', 'max_output_tokens'),
            'length')

    def test_compute_cost(self):
        usage = {
            'response': {
                'input_tokens': 1000000,
                'output_tokens': 500000
            },
            'local': None
        }
        pricing = {
            'input': 3.0,
            'output': 15.0,
            'currency': 'USD',
            'unit': 'per_1m_tokens'
        }
        cost = compute_cost(usage, pricing)
        self.assertAlmostEqual(cost['total'], 3.0 + 7.5)
        self.assertEqual(cost['basis'], 'response')
        self.assertIsNone(compute_cost(usage, None))
        # basis falls back to local
        cost2 = compute_cost(
            {
                'response': None,
                'local': {
                    'input_tokens': 1000,
                    'output_tokens': 0
                }
            }, pricing)
        self.assertEqual(cost2['basis'], 'local')

    def test_build_details_without_tokenizer(self):

        class Model:
            is_api = True
            tokenizer = None

        result = GenerationResult(content='hi',
                                  reasoning='r',
                                  usage={
                                      'input_tokens': 1,
                                      'output_tokens': 2
                                  })
        details = build_details(result,
                                model=Model(),
                                prompt='p',
                                pricing=None)
        self.assertIsNone(details['usage']['local'])
        self.assertEqual(details['usage']['response']['input_tokens'], 1)
        self.assertIsNone(details['cost']['computed'])

    def test_record_keys_consistent(self):
        ok = build_record_from_generation_result(GenerationResult(content='a'),
                                                 0,
                                                 origin_prompt='p',
                                                 gold='g')
        err = build_record_from_generation_result(
            GenerationResult(error={'type': 'timeout'}),
            1,
            origin_prompt='p',
            gold='g')
        self.assertEqual(set(ok.keys()), set(err.keys()))
        self.assertEqual(err['status'], 'error')
        self.assertEqual(err['finish_reason'], 'error')

    def test_legacy_text_from_prediction(self):
        self.assertEqual(
            legacy_text_from_prediction({
                'content': 'c',
                'reasoning': 'r'
            }), 'r</think>c')
        self.assertEqual(
            legacy_text_from_prediction({
                'content': 'c',
                'reasoning': ''
            }), 'c')
        self.assertEqual(legacy_text_from_prediction(['a']), ['a'])

    def test_compute_stats(self):
        records = [
            build_record_from_generation_result(GenerationResult(
                content='a',
                finish_reason='stop',
                usage={
                    'input_tokens': 10,
                    'output_tokens': 20
                }),
                                                0,
                                                origin_prompt='p',
                                                gold='g',
                                                dump_details=True),
            build_record_from_generation_result(
                GenerationResult(error={'type': 'timeout'}),
                1,
                origin_prompt='p',
                gold='g'),
        ]
        stats = compute_stats(records)
        self.assertEqual(stats['total'], 2)
        self.assertEqual(stats['success'], 1)
        self.assertEqual(stats['error'], 1)
        self.assertEqual(stats['error_by_type'], {'timeout': 1})
        self.assertEqual(stats['finish_reason']['error'], 1)
        self.assertEqual(stats['finish_reason']['stop'], 1)
        self.assertEqual(stats['tokens']['input'], 10)

    def test_merge_stats(self):
        merged = merge_stats([
            {
                'total': 1,
                'success': 1,
                'error': 0,
                'tokens': {
                    'input': 1,
                    'output': 2,
                    'reasoning': 0,
                    'source': {
                        'response': 1,
                        'local': 0
                    }
                },
                'cost': {
                    'total': 0.5,
                    'currency': 'USD',
                    'basis': 'computed'
                },
                'wall_time_s': 3
            },
            {
                'total': 2,
                'success': 1,
                'error': 1,
                'tokens': {
                    'input': 2,
                    'output': 3,
                    'reasoning': 1,
                    'source': {
                        'response': 2,
                        'local': 0
                    }
                },
                'cost': None,
                'wall_time_s': 4
            },
        ])
        self.assertEqual(merged['total'], 3)
        self.assertEqual(merged['error'], 1)
        self.assertEqual(merged['tokens']['input'], 3)
        self.assertEqual(merged['cost']['total'], 0.5)
        self.assertEqual(merged['wall_time_s'], 7)


class TestConfigSanitize(unittest.TestCase):

    def test_sanitize_config_masks_secrets(self):
        cfg = {
            'type': 'opencompass.models.OpenAISDK',
            'key': ['sk-aaa', 'sk-bbb'],
            'openai_api_base': 'https://api.openai.com/v1',
            'headers': {
                'Authorization': 'Bearer x'
            },
            'nested': {
                'api_key': 'abc',
                'password': 'p'
            },
            'tokenizer_path': 'gpt-4',
            'max_tokens': 100,
        }
        sanitized = sanitize_config(cfg)
        self.assertEqual(sanitized['key'], '***')
        self.assertEqual(sanitized['headers'], {'Authorization': '***'})
        self.assertEqual(sanitized['nested']['api_key'], '***')
        self.assertEqual(sanitized['nested']['password'], '***')
        # non-secret keys preserved
        self.assertEqual(sanitized['tokenizer_path'], 'gpt-4')
        self.assertEqual(sanitized['max_tokens'], 100)

    def test_config_hash_excludes_volatile_and_secrets(self):
        base = {
            'models': [{
                'type': 'x',
                'temperature': 0.1,
                'key': 'sk-1'
            }],
            'work_dir': 'outputs/a',
        }
        changed_work_dir = dict(base, work_dir='outputs/b')
        changed_key = {
            'models': [{
                'type': 'x',
                'temperature': 0.1,
                'key': 'sk-2'
            }],
            'work_dir': 'outputs/a',
        }
        changed_temp = {
            'models': [{
                'type': 'x',
                'temperature': 0.9,
                'key': 'sk-1'
            }],
            'work_dir': 'outputs/a',
        }
        h = compute_config_hash(base)
        self.assertEqual(h, compute_config_hash(changed_work_dir))
        self.assertEqual(h, compute_config_hash(changed_key))
        self.assertNotEqual(h, compute_config_hash(changed_temp))

    def test_strip_secrets(self):
        stripped = strip_secrets({'key': 'x', 'a': 1})
        self.assertEqual(stripped, {'a': 1})


if __name__ == '__main__':
    unittest.main()
