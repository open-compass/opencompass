"""Tests for v2 multi-round prediction output."""

import json
import os
import tempfile
import unittest

from opencompass.models.base import BaseModel
from opencompass.openicl.icl_inferencer.icl_gen_inferencer import GenInferencer
from opencompass.openicl.icl_inferencer.icl_gen_inferencer_parallel import \
    ParallelGenInferencer
from opencompass.utils.prediction import load_predictions


class _Split:

    def __init__(self, rows):
        self.rows = rows

    def __getitem__(self, key):
        if isinstance(key, str):
            return [row[key] for row in self.rows]
        return self.rows[key]

    def __len__(self):
        return len(self.rows)


class _DatasetReader:

    def __init__(self, rows):
        self.dataset = {'test': _Split(rows)}
        self.input_columns = ['dialogue']
        self.output_column = 'reference'


class _Retriever:

    def __init__(self, rows):
        self.rows = rows
        self.dataset_reader = _DatasetReader(rows)
        self.test_ds = rows

    def retrieve(self):
        return [[i] for i in range(len(self.rows))]

    def generate_ice(self, idx, ice_template=None):
        return ''

    def generate_prompt_for_generate_task(self, idx, ice, **kwargs):
        return self.rows[idx]['dialogue']


class _FakeMultiroundModel(BaseModel):
    is_api = True

    def __init__(self):
        super().__init__(path='fake', generation_kwargs={})
        self.think_tag = '</think>'

    def parse_template(self, prompt_template, mode='gen'):
        return prompt_template

    def generate(self, inputs, max_out_len, **kwargs):
        outputs = []
        for messages in inputs:
            turn = sum(
                1 for msg in messages
                if msg.get('role') == 'assistant' and msg.get('content')) + 1
            outputs.append(f'thinking{turn}</think>answer{turn}')
        return outputs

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


def _multi_turn_row():
    return {
        'dialogue': [
            {
                'role': 'user',
                'content': 'u1'
            },
            {
                'role': 'assistant',
                'content': ''
            },
            {
                'role': 'user',
                'content': 'u2'
            },
            {
                'role': 'assistant',
                'content': ''
            },
            {
                'role': 'user',
                'content': 'u3'
            },
            {
                'role': 'assistant',
                'content': ''
            },
        ],
        'reference': {
            'language': 'en'
        },
    }


class TestMultiroundPrediction(unittest.TestCase):

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.dir = self.tmp.name
        self.rows = [_multi_turn_row()]

    def tearDown(self):
        self.tmp.cleanup()

    def _run(self, inferencer_cls):
        kwargs = dict(model=_FakeMultiroundModel(),
                      max_out_len=64,
                      output_json_filepath=self.dir,
                      output_json_filename='Multi-IF.json',
                      multiround=True)
        if inferencer_cls is ParallelGenInferencer:
            kwargs['max_infer_workers'] = 1
        inferencer = inferencer_cls(**kwargs)
        inferencer.inference(_Retriever(self.rows))
        path = os.path.join(self.dir, 'Multi-IF.json')
        with open(path, encoding='utf-8') as f:
            data = json.load(f)
        legacy = load_predictions(path, view='legacy')
        return data, legacy

    def _assert_output(self, data, legacy):
        record = data['predictions']['0']
        self.assertEqual(record['prediction'], [
            {
                'content': 'answer1',
                'reasoning': 'thinking1'
            },
            {
                'content': 'answer2',
                'reasoning': 'thinking2'
            },
            {
                'content': 'answer3',
                'reasoning': 'thinking3'
            },
        ])
        self.assertEqual(legacy['0']['prediction'], [
            'thinking1</think>answer1',
            'thinking2</think>answer2',
            'thinking3</think>answer3',
        ])
        self.assertEqual(record['status'], 'success')

    def test_gen_inferencer_multiround_v2_output(self):
        data, legacy = self._run(GenInferencer)
        self._assert_output(data, legacy)

    def test_parallel_gen_inferencer_multiround_v2_output(self):
        data, legacy = self._run(ParallelGenInferencer)
        self._assert_output(data, legacy)


if __name__ == '__main__':
    unittest.main()
