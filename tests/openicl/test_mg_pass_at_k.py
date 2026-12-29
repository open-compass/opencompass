from itertools import combinations

import pytest
from datasets import Dataset

from opencompass.openicl.icl_evaluator import EMEvaluator
from opencompass.openicl.icl_evaluator.icl_base_evaluator import \
    compute_mg_pass_at_k


@pytest.mark.parametrize('k', [1, 2, 3, 4, 5])
def test_mg_pass_matches_enumerated_samples(k):
    # Each sample contributes the fraction of [0.5, 1] at or below
    # its accuracy. Enumerate the draws without using the evaluator's CDF.
    n = 5
    for c in range(n + 1):
        answers = [1] * c + [0] * (n - c)
        scores = [
            max(0, 2 * sum(draw) / k - 1) for draw in combinations(answers, k)
        ]
        assert compute_mg_pass_at_k(n, c, k) == pytest.approx(
            sum(scores) / len(scores))


def test_repeated_evaluation_keeps_perfect_scores_for_odd_k():
    dataset = Dataset.from_list([{'subdivision': 'math', 'idx': 0}] * 3)
    result = EMEvaluator().evaluate(k=[1, 2, 3],
                                    n=3,
                                    original_dataset=dataset,
                                    predictions=['42'] * 3,
                                    references=[['42']] * 3)

    for k in (1, 2, 3):
        assert result[f'mG-Pass@{k}'] == pytest.approx(100)
        assert result[f'math/mG-Pass@{k}'] == pytest.approx(100)
