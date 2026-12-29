"""Tests for LongBench v2 dataset configs."""

import ast
from importlib import import_module
from pathlib import Path

import pytest


def _longbenchv2_prompt():
    repo_root = Path(__file__).resolve().parents[2]
    config_path = (
        repo_root /
        'opencompass/configs/datasets/longbenchv2/longbenchv2_gen_bd9437.py'
    )
    tree = ast.parse(config_path.read_text(encoding='utf-8'))
    for node in ast.walk(tree):
        if not isinstance(node, ast.Call):
            continue
        for keyword in node.keywords:
            if keyword.arg != 'prompt':
                continue
            if isinstance(keyword.value, ast.Constant):
                prompt = keyword.value.value
                if 'The correct answer is (insert answer here)' in prompt:
                    return prompt
    raise AssertionError('LongBench v2 prompt not found')


def test_longbenchv2_prompt_has_complete_answer_format():
    """Test LongBench v2 prompt keeps the official answer format."""
    assert _longbenchv2_prompt().endswith(
        'Format your response as follows: '
        '"The correct answer is (insert answer here)".')


@pytest.mark.parametrize('config', [
    'longbenchv2_gen_bd9437', 'longbenchv2_rawprompt_gen_0903e0'
])
def test_longbenchv2_prioritizes_the_requested_answer_format(config):
    module = import_module('opencompass.configs.datasets.longbenchv2.' + config)
    processor = module.LongBenchv2_eval_cfg['pred_postprocessor'].copy()
    extract = processor.pop('type')
    outputs = [
        'At first I thought the answer is (A), but the text contradicts it. '
        'The correct answer is (D).',
        'Option A is ruled out. The correct answer is **(C)**.',
        'The correct answer is B.',
        'A',
    ]
    answers = [extract(text, **processor) for text in outputs]
    assert answers == ['D', 'C', 'B', 'A']
