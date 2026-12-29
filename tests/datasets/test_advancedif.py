import json

import pytest

from opencompass.datasets.advancedIF import advancedif_rubric_postprocess


def _score(reply):
    return advancedif_rubric_postprocess({'0': {'prediction': reply}}, '')


def test_advancedif_uses_final_judgement_for_both_pass_rates():
    draft = json.dumps({
        'rubrics_check': {
            'question_1': 'Yes'
        },
        'SATISFIED_ALL_REQUIREMENTS': 'YES',
    })
    checks = {'question_1': 'Yes', 'question_2': 'Missing {title}. No'}
    final = json.dumps({
        'rubrics_check': checks,
        'SATISFIED_ALL_REQUIREMENTS': 'No',
    })
    result = _score(f'{draft}\nCorrection:\n```json\n{final}\n```')

    assert result['accuracy'] == 0
    assert result['total_rubrics'] == 2
    assert result['micro_pass_rate'] == 50
    assert result['details'][0]['rubrics_check'] == checks


def test_advancedif_keeps_rubrics_around_unrelated_json():
    reply = ('Input: {"name": "Ada"}\n'
             '{"rubrics_check": {"question_1": "Yes"}, '
             '"SATISFIED_ALL_REQUIREMENTS": "YES"}\n'
             '{"confidence": 0.95}')
    result = _score(reply)
    assert result['accuracy'] == 100
    assert result['micro_pass_rate'] == 100
    assert result['total_rubrics'] == 1


@pytest.mark.parametrize('reply', [
    '"SATISFIED_ALL_REQUIREMENTS": "Yes"',
    '{"SATISFIED_ALL_REQUIREMENTS": "YES", "rubrics_check": null}',
])
def test_advancedif_verdict_without_rubrics(reply):
    result = _score(reply)
    assert result['accuracy'] == 100
    assert result['total_rubrics'] == 0
    assert result['details'][0]['rubrics_check'] == {}
