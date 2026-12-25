"""Tests that LLM judge prompts contain the question and its options."""

from pathlib import Path

import pytest
from mmengine.config import Config

from opencompass.registry import ICL_PROMPT_TEMPLATES

CONFIGS = Path(__file__).resolve().parents[2] / 'opencompass/configs/datasets'


def render_judge_prompt(path, name, row):
    cfg = Config.fromfile(str(CONFIGS / path), format_python_code=False)
    evaluator = cfg[name][0]['eval_cfg']['evaluator']
    template = ICL_PROMPT_TEMPLATES.build(evaluator['prompt_template'])
    return str(template.generate_item(row))


def test_ceval_judge_sees_the_options():
    row = {
        'question': 'Which one is a fruit?',
        'A': 'stone',
        'B': 'apple',
        'C': 'chair',
        'D': 'cloud',
        'answer': 'B',
        'prediction': 'apple',
    }

    prompt = render_judge_prompt('ceval/ceval_llm_judge_gen_a162f0.py',
                                 'ceval_datasets', row)

    assert 'options_str' not in prompt
    for option in ('A. stone', 'B. apple', 'C. chair', 'D. cloud'):
        assert option in prompt


@pytest.mark.parametrize('config', [
    'eese_llm_judge_gen.py',
    'eese_llm_judge_rawprompt_gen.py',
])
def test_eese_judge_sees_the_question(config):
    row = {
        'question': 'Which gas do plants absorb?',
        'final_answer': 'Carbon dioxide',
        'question_type': 'Closed-ended',
        'prediction': 'CO2',
    }

    prompt = render_judge_prompt(f'eese/{config}', 'eese_datasets', row)

    assert '{problem}' not in prompt
    assert 'Which gas do plants absorb?' in prompt
