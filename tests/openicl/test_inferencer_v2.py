"""End-to-end tests for the v2 prediction pipeline (inferencer level)."""

import json
import os
import tempfile
import unittest

from opencompass.models.base import BaseModel
from opencompass.openicl.icl_inferencer.icl_gen_inferencer_parallel import \
    ParallelGenInferencer
from opencompass.utils.prediction import (GenerationResult, build_error_dict,
                                          build_meta_context,
                                          load_predictions)


class _Split:

    def __init__(self, rows):
        self.rows = rows

    def __getitem__(self, key):
        if isinstance(key, str):
            return [r[key] for r in self.rows]
        return self.rows[key]

    def __len__(self):
        return len(self.rows)


class _DatasetReader:

    def __init__(self, rows):
        self.dataset = {'test': _Split(rows)}
        self.input_columns = ['question']
        self.output_column = 'answer'


class _Retriever:

    def __init__(self, rows):
        self.dataset_reader = _DatasetReader(rows)
        self.rows = rows

    def retrieve(self):
        return [[i] for i in range(len(self.rows))]

    def generate_ice(self, idx, ice_template=None):
        return ''

    def generate_prompt_for_generate_task(self,
                                          idx,
                                          ice,
                                          gen_field_replace_token='',
                                          ice_template=None,
                                          prompt_template=None):
        return self.rows[idx]['question']


class _FakeModel(BaseModel):
    is_api = True

    def __init__(self, fail_questions=None):
        super().__init__(path='fake', generation_kwargs={})
        self.think_tag = '</think>'
        self.fail_questions = set(fail_questions or [])

    def generate(self, inputs, max_out_len, **kwargs):
        return ['answer' for _ in inputs]

    def generate_results(self, inputs, max_out_len, **kwargs):
        results = []
        for inp in inputs:
            if inp in self.fail_questions:
                results.append(
                    GenerationResult(
                        error=build_error_dict(None, error_type='timeout',
                                               message='Request timed out',
                                               attempts=3)))
            else:
                results.append(
                    GenerationResult(
                        content='answer',
                        reasoning='thinking',
                        finish_reason='stop',
                        finish_reason_raw='stop',
                        usage={'input_tokens': 3, 'output_tokens': 4,
                               'reasoning_tokens': 1,
                               'cached_input_tokens': 0},
                        request_id='req-1',
                        timing={'latency_ms': 10.0, 'attempts': 1},
                        provider='openai_chat',
                        api_style='sdk',
                        raw_response={'id': 'req-1'}))
        return results

    def get_ppl(self, inputs, mask_length=None):
        raise NotImplementedError

    def get_ppl_tokenwise(self, inputs, mask_length=None):
        raise NotImplementedError

    def encode(self, prompt):
        raise NotImplementedError

    def decode(self, tokens):
        raise NotImplementedError

    def get_token_len(self, prompt):
        return len(str(prompt).split())


class TestParallelInferencerV2(unittest.TestCase):

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.dir = self.tmp.name
        self.rows = [
            {'question': 'q0', 'answer': 'a0'},
            {'question': 'q1', 'answer': 'a1'},
            {'question': 'q2', 'answer': 'a2'},
        ]

    def tearDown(self):
        self.tmp.cleanup()

    def _build(self, model=None, **kwargs):
        model = model or _FakeModel()
        inferencer = ParallelGenInferencer(
            model=model,
            max_out_len=64,
            output_json_filepath=self.dir,
            output_json_filename='ds.json',
            max_infer_workers=2,
            **kwargs)
        inferencer.meta_context = build_meta_context(
            model_cfg={'abbr': 'm', 'type': 'fake', 'think_tag': '</think>'},
            dataset_cfg={'abbr': 'ds'},
            task_type='OpenICLInferConcurrentTask',
            inferencer_name='ParallelGenInferencer',
            num_samples=len(self.rows),
        )
        return inferencer

    def test_v2_file_meta_stats_and_raw_store(self):
        inferencer = self._build()
        inferencer.inference(_Retriever(self.rows))

        path = os.path.join(self.dir, 'ds.json')
        with open(path, encoding='utf-8') as f:
            data = json.load(f)
        self.assertIn('meta', data)
        self.assertEqual(data['meta']['schema_version'], '2.0')
        self.assertEqual(list(data['predictions'].keys()), ['0', '1', '2'])
        self.assertEqual(data['meta']['stats']['total'], 3)
        self.assertEqual(data['meta']['stats']['success'], 3)
        record = data['predictions']['0']
        self.assertEqual(record['prediction'],
                         {'content': 'answer', 'reasoning': 'thinking'})
        self.assertEqual(record['finish_reason'], 'stop')
        self.assertTrue(record['sample_uid'].startswith('ds/'))
        self.assertTrue(record['prompt_hash'].startswith('sha256:'))
        self.assertEqual(record['details']['usage']['response']
                         ['input_tokens'], 3)
        self.assertIsNotNone(record['raw_ref'])
        raw_path = os.path.join(self.dir, record['raw_ref']['file'])
        self.assertTrue(os.path.exists(raw_path))
        # legacy view reconstructs reasoning + think_tag + content
        legacy = load_predictions(path, view='legacy')
        self.assertEqual(legacy['0']['prediction'],
                         'thinking</think>answer')

    def test_error_record_and_stats(self):
        model = _FakeModel(fail_questions={'q1'})
        inferencer = self._build(model=model)
        inferencer.inference(_Retriever(self.rows))
        path = os.path.join(self.dir, 'ds.json')
        with open(path, encoding='utf-8') as f:
            data = json.load(f)
        self.assertEqual(data['meta']['stats']['error'], 1)
        self.assertEqual(data['meta']['stats']['error_by_type'],
                         {'timeout': 1})
        err_record = data['predictions']['1']
        self.assertEqual(err_record['status'], 'error')
        self.assertEqual(err_record['error']['type'], 'timeout')
        self.assertEqual(err_record['finish_reason'], 'error')
        # legacy view: error sample projects to empty string
        legacy = load_predictions(path, view='legacy')
        self.assertEqual(legacy['1']['prediction'], '')

    def test_legacy_format_is_strict_v1(self):
        inferencer = self._build(prediction_format='legacy')
        inferencer.inference(_Retriever(self.rows))
        path = os.path.join(self.dir, 'ds.json')
        with open(path, encoding='utf-8') as f:
            data = json.load(f)
        self.assertNotIn('meta', data)
        self.assertIsInstance(data['0']['prediction'], str)
        self.assertEqual(data['0']['prediction'], 'thinking</think>answer')
        # raw_ref is kept for legacy records
        self.assertIn('raw_ref', data['0'])

    def test_raw_store_off(self):
        inferencer = self._build(raw_store='off')
        inferencer.inference(_Retriever(self.rows))
        path = os.path.join(self.dir, 'ds.json')
        with open(path, encoding='utf-8') as f:
            data = json.load(f)
        self.assertIsNone(data['predictions']['0']['raw_ref'])

    def test_dump_details_false(self):
        inferencer = self._build(dump_pred_details=False)
        inferencer.inference(_Retriever(self.rows))
        path = os.path.join(self.dir, 'ds.json')
        with open(path, encoding='utf-8') as f:
            data = json.load(f)
        self.assertIsNone(data['predictions']['0']['details'])
        # correctness fields remain
        self.assertIn('status', data['predictions']['0'])
        self.assertIn('sample_uid', data['predictions']['0'])

    def test_old_tmp_backed_up(self):
        tmp_path = os.path.join(self.dir, 'tmp_ds.jsonl')
        with open(tmp_path, 'w', encoding='utf-8') as f:
            f.write(json.dumps({'idx': 0, 'origin_prompt': 'p',
                                'prediction': 'old'}) + '\n')
        inferencer = self._build()
        inferencer.inference(_Retriever(self.rows))
        self.assertTrue(os.path.exists(tmp_path + '.bak'))
        path = os.path.join(self.dir, 'ds.json')
        with open(path, encoding='utf-8') as f:
            data = json.load(f)
        self.assertEqual(len(data['predictions']), 3)

    def test_circuit_breaker(self):
        rows = [{'question': f'q{i}', 'answer': f'a{i}'} for i in range(10)]
        model = _FakeModel(fail_questions={r['question'] for r in rows})
        inferencer = self._build(model=model, max_consecutive_errors=2)
        with self.assertRaises(RuntimeError):
            inferencer.inference(_Retriever(rows))
        path = os.path.join(self.dir, 'ds.json')
        # partial results are still written
        self.assertTrue(os.path.exists(path))

    def test_duplicate_uid_suffix(self):
        rows = [
            {'question': 'same', 'answer': 'a'},
            {'question': 'same', 'answer': 'a'},
        ]
        inferencer = self._build()
        inferencer.inference(_Retriever(rows))
        path = os.path.join(self.dir, 'ds.json')
        with open(path, encoding='utf-8') as f:
            data = json.load(f)
        self.assertTrue(data['predictions']['1']['sample_uid'].endswith('#1'))
        self.assertEqual(data['meta']['stats']['duplicate_uid_count'], 1)


if __name__ == '__main__':
    unittest.main()
