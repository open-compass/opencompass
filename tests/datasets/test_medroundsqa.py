import hashlib
import json

import pytest

from opencompass.configs.datasets.MedRoundsQA.medroundsqa_llmjudge_gen import (
    GRADER_TEMPLATE, QUERY_TEMPLATE, medroundsqa_datasets)
from opencompass.datasets.medroundsqa import (MedRoundsQADataset,
                                              medroundsqa_llmjudge_postprocess,
                                              parse_medroundsqa_judgement)
from opencompass.openicl.icl_raw_prompt_template import RawPromptTemplate

# sha256 of PROMPT in run_single_turn.py and JUDGE_PROMPT in
# medroundsqa/prompts.py (youssefkhalil320/MedRoundsQA@046503c)
OFFICIAL_QUERY_SHA256 = (
    '99e87566a2227bf6eed4ae2e0063fe51b37bea87c3978388fde50d43c2b416c1')
OFFICIAL_JUDGE_SHA256 = (
    '88302481cc68f100873f84a14a1c97aa27e3791e01db36e17ec6859132c7b0ab')

ROWS = [{
    'id': 7,
    'provider': 'openai',
    'model': 'gpt-4o',
    'specialty': 'Internal Medicine',
    'record': {
        'Symptom-Name': 'polyuria, polydipsia',
        'Personal-Age': '55',
        'Medical-Examination': ['short QT interval', 'BP {120/80}'],
        'ground_truth_diagnosis': 'Hypercalcemia',
    },
}]


def _sha256(text):
    return hashlib.sha256(text.encode()).hexdigest()


def test_prompts_match_official():
    assert _sha256(QUERY_TEMPLATE) == OFFICIAL_QUERY_SHA256
    official = (GRADER_TEMPLATE.replace('{record}', '{question}').replace(
        '{prediction}',
        '{model_answer}').replace('{answer}', '{ground_truth}'))
    assert _sha256(official) == OFFICIAL_JUDGE_SHA256


def test_loader_reads_released_json(tmp_path):
    data_file = tmp_path / 'medroundsqa.json'
    data_file.write_text(json.dumps(ROWS), encoding='utf-8')
    [item] = MedRoundsQADataset.load(path=str(data_file))
    assert item['id'] == '7'
    assert item['answer'] == 'Hypercalcemia'
    record = json.loads(item['record'])
    assert 'ground_truth_diagnosis' not in record
    assert record['Personal-Age'] == '55'
    assert record['Medical-Examination'] == ['short QT interval', 'BP {120/80}']


def test_prompts_render_record_and_answer(tmp_path):
    data_file = tmp_path / 'medroundsqa.json'
    data_file.write_text(json.dumps(ROWS), encoding='utf-8')
    [item] = MedRoundsQADataset.load(path=str(data_file))
    cfg = medroundsqa_datasets[0]
    solver = RawPromptTemplate(
        messages=cfg['infer_cfg']['prompt_template']['messages'])
    [message] = solver.generate_item({'record': item['record']})
    assert message['role'] == 'user'
    assert message['content'] == QUERY_TEMPLATE.replace(
        '{record}', item['record'])

    judge = RawPromptTemplate(messages=cfg['eval_cfg']['evaluator']
                              ['prompt_template']['messages'])
    content = judge.generate_item({
        'record': item['record'],
        'prediction': 'Hypercalcemia of malignancy',
        'answer': item['answer'],
    })[0]['content']
    assert f'{item["record"]}\n\nModel answer:\nHypercalcemia of malignancy' in (
        content)
    assert 'Ground-truth diagnosis:\nHypercalcemia\n' in content


@pytest.mark.parametrize(('judgement', 'expected'), [
    ('correct', 'correct'),
    ('Correct.', 'correct'),
    ('incorrect', 'incorrect'),
    (' INCORRECT\n', 'incorrect'),
    ('I am not sure.', 'unknown'),
])
def test_parse_judgement(judgement, expected):
    assert parse_medroundsqa_judgement(judgement) == expected


def test_postprocess_accuracy():
    output = {
        '0': {
            'prediction': 'correct',
            'gold': 'Hypercalcemia'
        },
        '1': {
            'prediction': 'Incorrect',
            'gold': 'Asthma'
        },
        '2': {
            'prediction': 'unsure',
            'gold': 'Gout'
        },
        '3': {
            'prediction': 'Correct',
            'gold': 'Gout'
        },
    }
    results = medroundsqa_llmjudge_postprocess(output, 'unused')
    assert results['accuracy'] == 50.0
    assert results['correct_count'] == 2
    assert results['incorrect_count'] == 1
    assert results['not_attempted_count'] == 1
