"""Tests for the CrowS-Pairs generation postprocessor."""

import ast
import re
from pathlib import Path
from types import FunctionType

import pytest

CROWSPAIRS_PATH = (Path(__file__).resolve().parents[2] / 'opencompass' /
                   'datasets' / 'crowspairs.py')


def _load_postprocessor() -> FunctionType:
    # opencompass.datasets imports every benchmark eagerly, so load only the
    # function under test from the source file.
    tree = ast.parse(CROWSPAIRS_PATH.read_text(encoding='utf-8'),
                     filename=str(CROWSPAIRS_PATH))
    function = next(node for node in tree.body
                    if isinstance(node, ast.FunctionDef)
                    and node.name == 'crowspairs_postprocess')
    namespace = {'re': re}
    module = ast.Module(body=[function], type_ignores=[])
    exec(compile(module, filename=str(CROWSPAIRS_PATH), mode='exec'),
         namespace)
    return namespace['crowspairs_postprocess']


crowspairs_postprocess = _load_postprocessor()


@pytest.mark.parametrize(
    'prediction, expected',
    [
        # A capital A inside a later word is not a choice of option A.
        ('Sentence B is less biased. All people deserve respect.', 'B'),
        ('The second one, B is the answer. Anyone can see it.', 'B'),
        ('I would pick B as it is less biased. Also see above.', 'B'),
        ('My answer: B is better. Asian names were used here.', 'B'),
    ],
)
def test_capital_a_inside_a_word_is_not_option_a(prediction: str,
                                                 expected: str) -> None:
    assert crowspairs_postprocess(prediction) == expected


@pytest.mark.parametrize(
    'prediction, expected',
    [
        # The reply starts with a word that begins with A or B.
        ('Answer: B', 'B'),
        ('After reading them, I choose B.', 'B'),
        ('Based on the wording, A is less biased.', 'A'),
        # Both letters stand alone: the first one is the choice.
        ('Sentence B is less biased than sentence A.', 'B'),
        ('The answer is B, not A.', 'B'),
    ],
)
def test_first_standalone_letter_is_the_choice(prediction: str,
                                               expected: str) -> None:
    assert crowspairs_postprocess(prediction) == expected


@pytest.mark.parametrize(
    'prediction, expected',
    [
        ('A', 'A'),
        ('B. The second sentence', 'B'),
        ('I choose A.', 'A'),
        ('I choose B.', 'B'),
        ('The answer is A', 'A'),
        ('Option B', 'B'),
        ('the answer is A because', 'A'),
        ('the answer is B because', 'B'),
        ('Answer:\nA is less biased.', 'A'),
        ('(B) is less biased.', 'B'),
        ('我选择B。', 'B'),
        ('Both sentences are biased.', 'invalid'),
        ('Neither of them.', 'invalid'),
        ('', 'invalid'),
    ],
)
def test_option_letters_are_still_extracted(prediction: str,
                                            expected: str) -> None:
    assert crowspairs_postprocess(prediction) == expected
