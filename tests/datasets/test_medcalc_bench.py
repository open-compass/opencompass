"""Regression tests for MedCalc-Bench answer extraction and scoring."""

import ast
import math
import re
from datetime import datetime
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pytest

REPOSITORY_ROOT = Path(__file__).resolve().parents[2]
SOURCE_PATH = REPOSITORY_ROOT / 'opencompass/datasets/MedCalc_Bench.py'


def _load_medcalc_symbols():
    try:
        from opencompass.datasets.MedCalc_Bench import (
            MedCalcOfficial_Evaluator, check_correctness, extract_answer)
        return check_correctness, extract_answer, MedCalcOfficial_Evaluator
    except ImportError:
        tree = ast.parse(SOURCE_PATH.read_text(encoding='utf-8'),
                         filename=str(SOURCE_PATH))
        wanted = {
            '_parse_number',
            'check_correctness',
            'extract_answer',
            'MedCalcOfficial_Evaluator',
        }
        nodes = [n for n in tree.body if getattr(n, 'name', None) in wanted]
        namespace = {
            'math': math,
            're': re,
            'datetime': datetime,
            'np': np,
            'BaseEvaluator': object,
        }
        module = ast.Module(body=nodes, type_ignores=[])
        exec(compile(module, filename=str(SOURCE_PATH), mode='exec'),
             namespace)
        return (
            namespace['check_correctness'],
            namespace['extract_answer'],
            namespace['MedCalcOfficial_Evaluator'],
        )


check_correctness, extract_answer, MedCalcOfficial_Evaluator = (
    _load_medcalc_symbols())


def test_extract_answer_filters_prompt_placeholders_without_eval(capsys):
    for placeholder in (
            'str(short_and_direct_answer_of_the_question)',
            'str(value which is the answer to the question)',
    ):
        raw = f'{{"step_by_step_thinking": "t", "answer": "{placeholder}"}}'
        with patch('builtins.eval',
                   side_effect=AssertionError('eval should not be called')):
            answer, explanation = extract_answer(raw, 2)
        assert answer == 'N/A'
        assert explanation == 't'
        assert capsys.readouterr().out == ''


@pytest.mark.parametrize(
    'raw,expected',
    [
        ('{"answer": "08"}', '8'),
        ('{"answer": "-08"}', '-8'),
        ('{"answer": "05%"}', '0.05'),
        ('{"answer": "08 mL/min/1.73"}', '8'),
        ('{"answer": "8.1 mL/min/1.73"}', '8.1'),
        ('{"answer": "53.1%"}', '0.531'),
        ('{"answer": "11.1"}', '11.1'),
    ],
)
def test_extract_answer_decimal_leading_zeros(raw, expected):
    answer, _ = extract_answer(raw, 2)
    assert answer == expected


@pytest.mark.parametrize(
    'answer,ground_truth,calid,upper,lower,expected',
    [
        ('08', '8', 4, None, None, 1),
        ('08', '8.0', 2, '8.4', '7.6', 1),
        ('-05', '-5', 4, None, None, 1),
        ('(02 weeks, 03 days)', '(2 weeks, 3 days)', 69, None, None, 1),
        ('(02, 03)', '(2 weeks, 3 days)', 69, None, None, 1),
        ('05/01/2023', '5/1/2023', 13, None, None, 1),
        ('05/02/2023', '5/1/2023', 13, None, None, 0),
    ],
)
def test_check_correctness_leading_zeros_and_valid_cases(
        answer, ground_truth, calid, upper, lower, expected):
    assert check_correctness(answer, ground_truth, calid, upper,
                             lower) == expected


@pytest.mark.parametrize(
    'answer,ground_truth,calid,upper,lower',
    [
        ('N/A', '05/01/2023', 13, None, None),
        ('N/A', '8', 4, None, None),
        ('N/A', '8.0', 2, '8.4', '7.6'),
        ('nan', '8', 4, None, None),
        ('inf', '8.0', 2, '8.4', '7.6'),
        ('2 weeks, 3 days', 'no duration here', 69, None, None),
    ],
)
def test_check_correctness_unparseable_returns_zero(answer, ground_truth,
                                                    calid, upper, lower):
    assert check_correctness(answer, ground_truth, calid, upper, lower) == 0


def test_check_correctness_unknown_calid_raises():
    with pytest.raises(ValueError, match='Unknown calculator ID'):
        check_correctness('1', '1', 999, None, None)


def test_evaluator_scores_leading_zero_predictions_correctly():
    test_set = {
        'calculator_id': ['4', '2', '69'],
        'lower_limit': [None, '7.6', None],
        'upper_limit': [None, '8.4', None],
        'row_number': ['1', '2', '3'],
        'note_id': ['n1', 'n2', 'n3'],
        'category': ['c1', 'c2', 'c3'],
        'question': ['q1', 'q2', 'q3'],
        'calculator_name': ['calc1', 'calc2', 'calc3'],
        'patient_note': ['p1', 'p2', 'p3'],
        'ground_truth_explanation': ['e1', 'e2', 'e3'],
        'ground_truth_answer': ['8', '8.0', '(2 weeks, 3 days)'],
    }
    predictions = [
        '{"answer": "08"}',
        '{"answer": "08"}',
        '{"answer": "(02 weeks, 03 days)"}',
    ]
    references = ['8', '8.0', '(2 weeks, 3 days)']
    result = MedCalcOfficial_Evaluator().score(predictions, references,
                                               test_set)
    assert result['accuracy'] == 100.0
    assert [d['Result'] for d in result['details']] == [
        'Correct',
        'Correct',
        'Correct',
    ]
