import hashlib
import json
import math
from unittest.mock import patch

from mmengine.config import Config

from opencompass.datasets.scholarqa_qasa import (
    ScholarQAQASADataset, ScholarQAQASAEvaluator, build_judge_input,
    parse_judge_output, scholarqa_qasa_llmjudge_postprocess)
from opencompass.openicl.icl_raw_prompt_template import RawPromptTemplate
from opencompass.utils.prompt import safe_format

CONFIG = ('opencompass/configs/datasets/ScholarQA_QASA/'
          'scholarqa_qasa_llmjudge_gen.py')
# sha256 of ``system`` / ``user_instruction`` in judge_prompt_v1.2.json of
# ScholarQA-QASA Eval 1.2
OFFICIAL_PROMPT_SHA256 = {
    'system':
    '7699ceed2d4599064d4fd33b062e2885ff4c6fc2607b58813c2cee41c38ac693',
    'user_instruction':
    '9ad5329756fc359f4e295f8abd1e0ca5430bafd726a938b5d32c287635f87410',
}


def _sha256(text):
    return hashlib.sha256(text.encode()).hexdigest()


def _judgement(**overrides):
    value = {
        'correctness_pass':
        True,
        'completeness_pass':
        True,
        'relevance_pass':
        True,
        'clarity_pass':
        True,
        'overall_pass':
        True,
        'required_key_points': [{
            'point': 'The method uses X.',
            'paper_evidence': 'The paper states X.',
            'status': 'covered'
        }],
        'claim_checks': [{
            'claim': 'The method uses X.',
            'paper_evidence': 'The paper states X.',
            'status': 'supported'
        }],
        'rationale':
        'All strict requirements are satisfied.',
    }
    value.update(overrides)
    return value


FAILED_COMPLETENESS = _judgement(completeness_pass=False,
                                 overall_pass=False,
                                 required_key_points=[{
                                     'point': 'X',
                                     'paper_evidence': 'E',
                                     'status': 'partial'
                                 }])

ROWS = [{
    'id': f'qasa_{i}',
    'prompt': f'Read the paper {i} with {{x}}.\n\nQuestion: Why {i}?\n',
    'reference': f'Because {i} [3].',
    'metadata': {
        'subset': 'qasa',
        'arxiv_id': f'2401.0000{i}',
        'question': f'Why {i}?\n',
    },
} for i in range(2)]


def _write_jsonl(path, rows):
    path.write_text(''.join(json.dumps(r) + '\n' for r in rows),
                    encoding='utf-8')


def test_loader_keeps_prompt_verbatim(tmp_path):
    _write_jsonl(tmp_path / 'scholarqa_qasa.jsonl', ROWS)
    ds = ScholarQAQASADataset.load(path=str(tmp_path))
    assert len(ds) == 2
    assert ds[1]['id'] == 'qasa_1'
    assert ds[1]['arxiv_id'] == '2401.00001'
    assert ds[1]['question'] == 'Why 1?'
    assert ds[1]['answer'] == 'Because 1 [3].'
    assert ds[1]['messages'] == [{
        'role': 'user',
        'content': ROWS[1]['prompt']
    }]


def test_loader_resolves_local_path(tmp_path):
    path = tmp_path / 'scholarqa_qasa.jsonl'
    _write_jsonl(path, ROWS[:1])
    with patch('opencompass.datasets.scholarqa_qasa.get_data_path',
               return_value=str(path)) as mocked:
        ds = ScholarQAQASADataset.load()
    mocked.assert_called_once_with(
        './data/scholarqa_qasa/scholarqa_qasa.jsonl', local_mode=True)
    assert len(ds) == 1


def test_judge_input_matches_v1_2_evaluation_item():
    row = {
        'question': 'Q "1"?',
        'answer': 'Ref é',
        'messages': [{
            'role': 'user',
            'content': 'Paper\nQuestion: Q "1"?'
        }],
    }
    assert build_judge_input(
        row,
        'Cand {x}') == ('{"candidate_answer":"Cand {x}",'
                        '"full_paper_and_task":"Paper\\nQuestion: Q \\"1\\"?",'
                        '"question":"Q \\"1\\"?","reference_answer":"Ref é"}')


def test_parse_judge_output_follows_v1_2_schema():
    assert parse_judge_output(json.dumps(_judgement())) == _judgement()
    assert parse_judge_output(
        json.dumps(FAILED_COMPLETENESS)) == FAILED_COMPLETENESS
    fenced = '```json\n' + json.dumps(_judgement()) + '\n```'
    assert parse_judge_output(fenced) == _judgement()
    unsupported = [{
        'claim': 'X',
        'paper_evidence': '',
        'status': 'unsupported'
    }]
    invalid = [
        _judgement(correctness_pass=1),
        _judgement(extra=1),
        _judgement(rationale=' '),
        _judgement(required_key_points=[]),
        _judgement(required_key_points=[{
            'point': 'X',
            'paper_evidence': '',
            'status': 'covered'
        }]),
        _judgement(claim_checks=[{
            'claim': 'X',
            'paper_evidence': 'E',
            'status': 'covered'
        }] * 17),
        # inconsistent completeness / correctness / overall
        dict(FAILED_COMPLETENESS, completeness_pass=True, overall_pass=True),
        _judgement(claim_checks=unsupported),
        _judgement(relevance_pass=False),
    ]
    for value in invalid:
        assert parse_judge_output(json.dumps(value)) is None, value
    for text in ['Here: ' + json.dumps(_judgement()), '[1, 2]', None]:
        assert parse_judge_output(text) is None, text


def test_postprocess_uses_fixed_denominator():
    output = {
        '0': dict(candidate='a', prediction=json.dumps(_judgement())),
        '1': dict(candidate='b', prediction=json.dumps(FAILED_COMPLETENESS)),
        '2': dict(candidate='  ', prediction=None),
        '3': dict(candidate='c', prediction='not json'),
    }
    result = scholarqa_qasa_llmjudge_postprocess(output, 'unused')
    assert result['accuracy'] == 25.0
    assert result['accuracy_resolved'] == 100 / 3
    assert result['overall_pass_count'] == 1
    assert result['source_failed'] == 1
    assert result['judge_failed'] == 1
    assert result['correctness'] == 50.0
    assert result['completeness'] == 25.0
    assert [d['status'] for d in result['details']
            ] == ['succeeded', 'succeeded', 'source_failed', 'judge_failed']
    assert [d['correct']
            for d in result['details']] == [True, False, False, False]

    empty = scholarqa_qasa_llmjudge_postprocess({}, 'unused')
    assert math.isnan(empty['accuracy'])


def _evaluator(tmp_path, max_attempts=5):
    evaluator = ScholarQAQASAEvaluator(
        prompt_template=dict(type=RawPromptTemplate,
                             messages=[
                                 dict(role='user', content='{judge_input}'),
                             ]),
        judge_cfg=dict(type='unused'),
        dict_postprocessor=dict(type=scholarqa_qasa_llmjudge_postprocess),
        max_attempts=max_attempts,
    )
    evaluator._out_dir = str(tmp_path / 'scholarqa_qasa')
    return evaluator


def _test_set(tmp_path, n):
    rows = [dict(ROWS[0], id=f'qasa_{i}') for i in range(n)]
    _write_jsonl(tmp_path / 'scholarqa_qasa.jsonl', rows)
    # built like the eval task does
    return ScholarQAQASADataset(path=str(tmp_path),
                                reader_cfg=dict(input_columns=['messages'],
                                                output_column='answer')).test


def test_evaluator_retries_and_skips_empty_outputs(tmp_path):
    # sample 0 parses at once, 1 on the retry, 2 never; 3 is empty
    replies = {
        'judge': [json.dumps(_judgement()), 'oops', 'oops'],
        'judge_retry1': [json.dumps(FAILED_COMPLETENESS), 'still bad'],
        'judge_retry2': ['still bad'],
    }
    calls = []

    def fake_judge(self, judge_inputs, name):
        calls.append((name, judge_inputs))
        return {
            str(j): {
                'prediction': reply
            }
            for j, reply in enumerate(replies[name])
        }

    test_set = _test_set(tmp_path, 4)
    evaluator = _evaluator(tmp_path, max_attempts=3)
    with patch.object(ScholarQAQASAEvaluator, '_judge', fake_judge):
        result = evaluator.evaluate(k=1,
                                    n=1,
                                    original_dataset=test_set,
                                    predictions=['c0', 'c1', 'c2', '  '],
                                    references=test_set['answer'],
                                    test_set=test_set)

    assert [name
            for name, _ in calls] == ['judge', 'judge_retry1', 'judge_retry2']
    assert calls[0][1] == [
        build_judge_input(test_set[i], f'c{i}') for i in range(3)
    ]
    assert calls[1][1] == [
        build_judge_input(test_set[1], 'c1'),
        build_judge_input(test_set[2], 'c2')
    ]
    assert calls[2][1] == [build_judge_input(test_set[2], 'c2')]
    assert result['accuracy'] == 25.0
    assert result['accuracy_resolved'] == 100 / 3
    assert result['source_failed'] == 1
    assert result['judge_failed'] == 1
    # evaluate() wraps every detail field in a per-replica list
    details = [{
        k: v[0]
        for k, v in d.items() if k != 'example_abbr'
    } for d in result['details']]
    assert [d['id'] for d in details] == [f'qasa_{i}' for i in range(4)]
    assert [d['status'] for d in details
            ] == ['succeeded', 'succeeded', 'judge_failed', 'source_failed']
    assert [d['judge_attempts'] for d in details] == [1, 2, 3, 0]
    assert details[1]['dimension_pass']['completeness'] is False


def test_config_matches_v1_2():
    (dataset, ) = Config.fromfile(CONFIG).scholarqa_qasa_datasets
    assert dataset.path == './data/scholarqa_qasa/scholarqa_qasa.jsonl'

    template = RawPromptTemplate(**{
        k: v
        for k, v in dataset.infer_cfg.prompt_template.items() if k != 'type'
    })
    entry = {'messages': [{'role': 'user', 'content': 'Paper {x}'}]}
    assert template.generate_item(entry) == entry['messages']

    evaluator = dataset.eval_cfg.evaluator
    assert evaluator.type is ScholarQAQASAEvaluator
    assert (evaluator.dict_postprocessor.type
            is scholarqa_qasa_llmjudge_postprocess)
    system, user = evaluator.prompt_template.messages
    assert _sha256(system.content) == OFFICIAL_PROMPT_SHA256['system']
    row = {
        'question': 'Q',
        'answer': 'GOLD',
        'messages': [{
            'role': 'user',
            'content': 'P {x}'
        }]
    }
    judge_input = build_judge_input(row, 'CAND')
    rendered = safe_format(user.content, judge_input=judge_input)
    instruction, tail = rendered.split('\n\n')
    assert _sha256(instruction) == OFFICIAL_PROMPT_SHA256['user_instruction']
    assert tail == judge_input
    assert evaluator.max_attempts == 5
    assert 'judge_cfg' in evaluator
