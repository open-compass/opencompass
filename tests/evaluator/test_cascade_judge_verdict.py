from unittest.mock import MagicMock

from opencompass.evaluator.cascade_evaluator import CascadeEvaluator
from opencompass.openicl.icl_evaluator import BaseEvaluator


class _PostprocessedJudge(BaseEvaluator):

    def score(self, **kwargs):
        return {
            'details': [
                {
                    'prediction': '{"accuracy": true}',
                    'correct': True,
                },
                {
                    'prediction': '{"accuracy": false}',
                    'correct': False,
                },
            ]
        }


def test_cascade_uses_postprocessed_judge_verdict(tmp_path):
    evaluator = CascadeEvaluator(
        llm_evaluator={'type': _PostprocessedJudge},
        sample_score_fn=lambda *_: False,
        parallel=False,
    )
    evaluator._out_dir = str(tmp_path / 'results')

    test_set = MagicMock()
    test_set.select.return_value = test_set
    test_set.add_column.return_value = test_set

    result = evaluator.score(['one', 'two'], ['one', 'two'], test_set=test_set)

    assert result['accuracy'] == 50.0
    assert [detail['cascade_correct'] for detail in result['details']] == [
        True,
        False,
    ]
    assert (
        evaluator._get_llm_correctness({
            'prediction': 'A',
            'correct': False,
        })
        is False
    )
    assert evaluator._get_llm_correctness({'prediction': 'A'}) is True
    assert (
        evaluator._get_llm_correctness({
            'prediction': '{"accuracy": true}',
            'correct': None,
        })
        is False
    )
    assert (
        evaluator._get_llm_correctness({
            'prediction': 'INCORRECT',
            'correct': 'false',
        })
        is False
    )
    assert (
        evaluator._get_llm_correctness({
            'prediction': 'CORRECT',
            'correct': 'false',
        })
        is True
    )
