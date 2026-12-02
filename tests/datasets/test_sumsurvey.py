import hashlib
import json
import math
from unittest.mock import patch

import pytest
from mmengine.config import Config

from opencompass.datasets.sumsurvey import (NO_ISSUE_RE, SUMSURVEY_PROMPT,
                                            SumSurveyDataset,
                                            SumSurveyEvaluator,
                                            aggregate_scores,
                                            build_judge_input, length_factor,
                                            parse_judge_output, parse_scheme_b)
from opencompass.openicl.icl_raw_prompt_template import RawPromptTemplate
from opencompass.utils.prompt import safe_format

CONFIG = 'opencompass/configs/datasets/SumSurvey/sumsurvey_llmjudge_gen.py'
# sha256 of ``SYSTEM_PROMPT`` / ``RUBRIC_PROMPT`` in sumsurvey_judge_b.py
OFFICIAL_PROMPT_SHA256 = {
    'system':
    '18b746620eebc2a1bcfb413c0677aba5561b3bb8812bfcfc6c8eb9c9540677f2',
    'rubric':
    '097f9995432973eff24d064090a4f18e47f3a431a4d64a86063254b95f548b00',
}


def _sha256(text):
    return hashlib.sha256(text.encode()).hexdigest()


def _judgement(statuses=('covered', ), fb=3, sp=3, ap=3, **overrides):
    value = {
        'reference_keypoints': [{
            'point': f'p{i}',
            'role': 'scope_method',
            'importance': 2,
            'status': st
        } for i, st in enumerate(statuses)],
        'claim_audit': {
            'contradictions': [],
            'nuance_drifts': [],
            'compatible_paper_details_count': 0
        },
        'discourse_checks': {
            'focus_balance': fb,
            'specificity': sp,
            'abstract_prose': ap
        },
        'rationale': 'ok',
    }
    value.update(overrides)
    return value


def _write_jsonl(path, rows):
    path.write_text(''.join(json.dumps(r) + '\n' for r in rows),
                    encoding='utf-8')


ROWS = [{
    'id': f'sumsurvey-test-000{i}',
    'prompt': f'Paper body {i} with {{braces}}.',
    'messages': [],
    'reference': f'Author abstract {i}.',
    'metadata': {
        'split': 'test',
        'line_number': i
    },
} for i in (1, 2)]


def test_loader_builds_paper_prompt(tmp_path):
    _write_jsonl(tmp_path / 'sumsurvey.jsonl', ROWS)
    ds = SumSurveyDataset.load(path=str(tmp_path))
    assert len(ds) == 2
    assert ds[0]['id'] == 'sumsurvey-test-0001'
    assert ds[0]['reference'] == 'Author abstract 1.'
    assert ds[0]['messages'] == [{
        'role':
        'user',
        'content': ('Please summarize the following contents with no more '
                    'than 256 words: Paper body 1 with {braces}.'),
    }]


def test_loader_resolves_path_with_get_data_path(tmp_path):
    path = tmp_path / 'sumsurvey.jsonl'
    _write_jsonl(path, ROWS[:1])
    with patch('opencompass.datasets.sumsurvey.get_data_path',
               return_value=str(path)) as mocked:
        ds = SumSurveyDataset.load()
    mocked.assert_called_once_with('opencompass/sumsurvey')
    assert len(ds) == 1


def test_judge_input_matches_scheme_b():
    assert build_judge_input('Gold "abs"', 'Cand é') == (
        '{"author_abstract": "Gold \\"abs\\"", '
        '"candidate_summary": "Cand é"}')


def test_length_factor():
    assert length_factor(256) == 1.0
    assert length_factor(300) == round(256 / 300, 6)
    assert length_factor(1000) == 0.60


def test_parse_scheme_b_scores():
    # kp: (2*1 + 2*0.5 + 1*0) / 5 = 60; fidelity 1 - 0.22 - 0.07 = 0.71;
    # discourse (3+2+1)/9 = 66.67
    value = _judgement(
        reference_keypoints=[
            dict(point='a', role='scope_method', importance=2,
                 status='covered'),
            dict(point='b', role='finding_conclusion', importance=2,
                 status='Partial '),
            dict(point='c', importance=1, status='missing'),
        ],
        claim_audit=dict(contradictions=['c1', 'None.'],
                         nuance_drifts=[{'claim': 'd1'}, 'no drift'],
                         compatible_paper_details_count=3),
        discourse_checks=dict(focus_balance=3, specificity='2',
                              abstract_prose=1),
    )
    raw = 0.70 * 60 * 0.71 + 0.30 * 600 / 9
    r = parse_scheme_b('Sure:\n' + json.dumps(value) + '\nDone', 512)
    assert r['raw_score_B'] == round(raw, 4)
    assert r['length_factor'] == 0.6
    assert r['score_B'] == round(raw * 0.6, 4)
    assert r['subscores']['scope_method_recall'] == 100.0
    assert r['subscores']['finding_conclusion_recall'] == pytest.approx(
        100 / 3, abs=0.01)
    assert r['contradictions'] == ['c1']
    assert r['nuance_drifts'] == ['d1']
    assert r['counts'] == dict(keypoints=3,
                               contradictions=1,
                               nuance_drifts=1,
                               compatible_extra=3)
    # fidelity floor
    many = _judgement(claim_audit=dict(contradictions=['x'] * 5))
    assert parse_scheme_b(json.dumps(many),
                          10)['subscores']['consistency_score'] == 20.0


def test_parse_judge_output_rejects_invalid_replies():
    ok = json.dumps(_judgement())
    assert parse_judge_output(ok, 10)['score_B'] == 100.0
    assert parse_judge_output('```json\n' + ok + '\n```', 10)
    invalid = [
        json.dumps(_judgement(statuses=())),
        json.dumps(_judgement(statuses=('covered', ) * 17)),
        json.dumps(_judgement(statuses=('done', ))),
        json.dumps(_judgement(fb=4)),
        json.dumps(_judgement(sp=-1)),
        json.dumps({
            k: v
            for k, v in _judgement().items() if k != 'claim_audit'
        }),
        'no json',
        None,
    ]
    for text in invalid:
        assert parse_judge_output(text, 10) is None, text


def test_parse_matches_reference_script():
    ref = pytest.importorskip('sumsurvey_judge_b')
    assert NO_ISSUE_RE.pattern == ref.NO_ISSUE_RE.pattern
    cases = [
        json.dumps(_judgement(statuses=('covered', 'partial', 'missing'),
                              fb=1,
                              sp=2,
                              ap=0)),
        '```\n' + json.dumps(_judgement()) + '\n```',
    ]
    for text in cases:
        for words in (10, 256, 257, 900):
            assert parse_scheme_b(text, words) == ref.parse_scheme_b(
                text, words)


def test_aggregate_excludes_failures_and_reports_ratio():
    statuses = ['succeeded', 'succeeded', 'source_failed', 'judge_failed']
    records = [
        parse_scheme_b(json.dumps(_judgement()), 10),
        parse_scheme_b(json.dumps(_judgement(statuses=('missing', ))), 512),
        None,
        None,
    ]
    result = aggregate_scores(statuses, records, [10, 512, 0, 5], 256)
    # 100 and 0.6 * 30
    assert result['score'] == pytest.approx(59.0)
    assert result['raw_score'] == pytest.approx(65.0)
    assert result['kp_recall'] == pytest.approx(50.0)
    assert result['mean_words'] == 261
    assert result['over_budget_words'] == 1
    assert result['score_failures_as_zero'] == pytest.approx(29.5)
    assert result['scored_ratio'] == pytest.approx(0.5)
    assert result['num_scored'] == 2
    assert result['source_failed'] == 1
    assert result['judge_failed'] == 1

    empty = aggregate_scores(['source_failed'], [None], [0], 256)
    assert math.isnan(empty['score'])
    assert math.isnan(empty['discourse_score'])
    assert empty['score_failures_as_zero'] == 0


def _evaluator(tmp_path, max_attempts=4):
    evaluator = SumSurveyEvaluator(
        prompt_template=dict(type=RawPromptTemplate,
                             messages=[
                                 dict(role='user', content='{judge_input}'),
                             ]),
        judge_cfg=dict(type='unused'),
        max_attempts=max_attempts,
    )
    evaluator._out_dir = str(tmp_path / 'sumsurvey')
    return evaluator


def _test_set(tmp_path, n):
    rows = [dict(ROWS[0], id=f'id{i}', reference=f'REF{i}') for i in range(n)]
    _write_jsonl(tmp_path / 'sumsurvey.jsonl', rows)
    # built like the eval task does
    return SumSurveyDataset(path=str(tmp_path),
                            reader_cfg=dict(input_columns=['messages'],
                                            output_column='reference')).test


def test_evaluator_retries_and_skips_empty_outputs(tmp_path):
    # sample 0 parses at once, 1 on the retry, 2 never; 3 is empty
    replies = {
        'judge': [json.dumps(_judgement()), 'oops', 'oops'],
        'judge_retry1': [
            json.dumps(_judgement(statuses=('missing', ))), 'still bad'
        ],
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
    long_pred = ' '.join(['w'] * 512)
    with patch.object(SumSurveyEvaluator, '_judge', fake_judge):
        result = evaluator.evaluate(
            k=1,
            n=1,
            original_dataset=test_set,
            predictions=['c0', long_pred, 'c2', '  '],
            references=test_set['reference'],
            test_set=test_set)

    assert [name
            for name, _ in calls] == ['judge', 'judge_retry1', 'judge_retry2']
    assert calls[0][1] == [
        build_judge_input('REF0', 'c0'),
        build_judge_input('REF1', long_pred),
        build_judge_input('REF2', 'c2'),
    ]
    assert calls[1][1] == [
        build_judge_input('REF1', long_pred),
        build_judge_input('REF2', 'c2')
    ]
    assert calls[2][1] == [build_judge_input('REF2', 'c2')]
    assert result['score'] == pytest.approx(59.0)
    assert result['scored_ratio'] == pytest.approx(0.5)
    assert result['source_failed'] == 1
    assert result['judge_failed'] == 1
    # evaluate() wraps every detail field in a per-replica list
    details = [{
        k: v[0]
        for k, v in d.items() if k != 'example_abbr'
    } for d in result['details']]
    assert [d['status'] for d in details
            ] == ['succeeded', 'succeeded', 'judge_failed', 'source_failed']
    assert [d['judge_attempts'] for d in details] == [1, 2, 3, 0]
    assert details[1]['candidate_words'] == 512
    assert details[1]['length_factor'] == 0.6
    assert details[1]['subscores']['kp_recall'] == 0.0


def test_config_matches_scheme_b():
    (dataset, ) = Config.fromfile(CONFIG).sumsurvey_datasets
    assert dataset.path == 'opencompass/sumsurvey'

    template = RawPromptTemplate(**{
        k: v
        for k, v in dataset.infer_cfg.prompt_template.items() if k != 'type'
    })
    entry = {
        'messages': [{
            'role': 'user',
            'content': SUMSURVEY_PROMPT + 'Body {x}'
        }]
    }
    assert template.generate_item(entry) == entry['messages']

    evaluator = dataset.eval_cfg.evaluator
    assert evaluator.type is SumSurveyEvaluator
    system, user = evaluator.prompt_template.messages
    assert _sha256(system.content) == OFFICIAL_PROMPT_SHA256['system']
    judge_input = build_judge_input('GOLD', 'CAND')
    rendered = safe_format(user.content, judge_input=judge_input)
    rubric, tail = rendered.split('\n\nINPUT JSON:\n')
    assert _sha256(rubric) == OFFICIAL_PROMPT_SHA256['rubric']
    assert tail == judge_input
    assert evaluator.word_budget == 256
    assert evaluator.max_attempts == 4
    assert 'judge_cfg' in evaluator
