from unittest.mock import Mock

from datasets import Dataset

from opencompass.datasets.ProcessBench import ProcessBenchEvaluator
from opencompass.evaluator.cascade_evaluator import CascadeEvaluator


def test_processbench_detail_verdicts():
    result = ProcessBenchEvaluator().score(
        [r'\boxed{0}', r'\boxed{-1}', r'\boxed{2}', 'no verdict'],
        ['0', -1, -1, 1])

    assert result['error_acc'] == result['correct_acc'] == result['f1'] == 50
    expected = [True, True, False, False]
    assert [d['match'] for d in result['details']] == expected
    assert [d['correct'] for d in result['details']] == expected


def test_processbench_repeated_evaluation():
    dataset = Dataset.from_list([{'subdivision': 'math', 'idx': 0}] * 2)
    result = ProcessBenchEvaluator().evaluate(
        k=2,
        n=2,
        original_dataset=dataset,
        predictions=[r'\boxed{0}', r'\boxed{1}'],
        references=[0, 0],
    )

    assert result['error_acc (2 runs average)'] == 50
    assert result['G-Pass@2_0.5'] == 100
    assert result['G-Pass@2_1.0'] == 0
    assert result['details'][0]['match'] == [True, False]


def test_processbench_cascade_rule_verdict():
    evaluator = CascadeEvaluator(
        llm_evaluator=dict(type=Mock),
        rule_evaluator=dict(type=ProcessBenchEvaluator),
        parallel=False,
    )
    result = evaluator.score([r'\boxed{-1}'], [-1])

    assert result['cascade_stats']['rule_correct'] == 1
    assert result['accuracy'] == 100
