from unittest.mock import patch

import pytest
from datasets import Dataset

from opencompass.openicl.icl_evaluator import EMEvaluator, icl_base_evaluator


def test_repeated_g_pass_reuses_counts_without_sharing_predictions():
    dataset = Dataset.from_dict({
        'subdivision': ['test'] * 12,
        'idx': [0, 1, 2] * 4,
    })
    # The first two examples each have two hits, in opposite replicas.
    predictions = ['yes', 'no', 'yes', 'no', 'yes', 'yes'] * 2
    with patch.object(
            icl_base_evaluator,
            'compute_mg_pass_at_k',
            wraps=icl_base_evaluator.compute_mg_pass_at_k) as compute_mg:
        result = EMEvaluator().evaluate(k=[2, 4],
                                        n=4,
                                        original_dataset=dataset,
                                        predictions=predictions,
                                        references=[['yes']] * 12)

    assert compute_mg.call_count == 4  # two correct counts, two values of k
    first, second, third = result['details']
    assert first['correct'] == [True, False, True, False]
    assert second['correct'] == [False, True, False, True]
    for detail in (first, second):
        assert detail['G-Pass@2_1.0'] == pytest.approx(1 / 6)
        assert detail['mG-Pass@4'] == 0
    assert third['mG-Pass@4'] == 1
    assert result['mG-Pass@4'] == pytest.approx(100 / 3)
