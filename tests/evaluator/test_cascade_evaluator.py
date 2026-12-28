import unittest
from tempfile import TemporaryDirectory
from unittest.mock import Mock

from datasets import Dataset

from opencompass.evaluator.cascade_evaluator import CascadeEvaluator


class RuleEvaluatorWithoutTestSet:

    def __init__(self):
        self.calls = []

    def score(self, predictions, references):
        self.calls.append((predictions, references))
        return {
            'details': [{
                'pred': predictions[0],
                'answer': references[0],
                'correct': True,
            }]
        }


class RuleEvaluatorWithTestSet(RuleEvaluatorWithoutTestSet):

    def score(self, predictions, references, test_set=None):
        self.calls.append((predictions, references, test_set))
        return {
            'details': [{
                'pred': predictions[0],
                'answer': references[0],
                'correct': True,
            }]
        }


class TestCascadeEvaluator(unittest.TestCase):

    def test_rule_details_by_sample_id(self):
        evaluator = CascadeEvaluator(llm_evaluator=dict(type=Mock),
                                     rule_evaluator=dict(type=Mock),
                                     parallel=False)
        rule = evaluator.rule_evaluator
        rule.pred_postprocess.side_effect = lambda preds: preds
        rule.score.return_value = {'details': {'0': {'is_correct': True}}}
        result = evaluator.score(['A'], [['A']], Dataset.from_dict({'x': [1]}))

        self.assertEqual(result['accuracy'], 100)
        self.assertEqual(result['cascade_stats']['rule_correct'], 1)
        self.assertTrue(result['details'][0]['cascade_correct'])
        evaluator.llm_evaluator.score.assert_not_called()

    def test_repeated_rule_and_judge_verdicts(self):
        data = Dataset.from_dict(dict(subdivision=['test'] * 4,
                                      idx=[0, 1] * 2))
        evaluator = CascadeEvaluator(
            llm_evaluator=dict(type=Mock),
            sample_score_fn=lambda pred, ref, item: pred == ref,
            parallel=False)
        judge = evaluator.llm_evaluator
        judge.pred_postprocess.side_effect = lambda preds: preds
        judge.score.return_value = {'details': [{'correct': False}]}

        with TemporaryDirectory() as tmp:
            evaluator._out_dir = tmp + '/scores'
            result = evaluator.evaluate(k=2,
                                        n=2,
                                        original_dataset=data,
                                        test_set=data,
                                        predictions=['A', 'B', 'A', 'C'],
                                        references=['A', 'B'] * 2)

        judge.score.assert_called_once()
        self.assertEqual(judge.score.call_args.kwargs['predictions'], ['C'])
        self.assertEqual(result['accuracy (2 runs average)'], 75)
        self.assertEqual(result['G-Pass@2_0.0'], 100)
        self.assertEqual(result['G-Pass@2_1.0'], 50)
        self.assertEqual([d['cascade_correct'] for d in result['details']],
                         [[True, True], [True, False]])

    def test_parallel_combines_rule_and_judge_verdicts(self):
        evaluator = CascadeEvaluator(
            llm_evaluator=dict(type=Mock),
            sample_score_fn=lambda pred, ref, item: item,
            parallel=True)
        data = Dataset.from_dict({
            'correct': [None, False, False],
            'is_correct': [True, False, True]
        })
        judge = evaluator.llm_evaluator
        judge.pred_postprocess.side_effect = lambda preds: preds
        judge.score.return_value = {
            'details': [{
                'correct': c
            } for c in (False, True, False)]
        }
        with TemporaryDirectory() as tmp:
            evaluator._out_dir = tmp + '/scores'
            result = evaluator.score(['A'] * 3, ['A'] * 3, data)

        self.assertEqual(result['cascade_stats']['rule_correct'], 1)
        self.assertEqual(result['cascade_stats']['final_correct'], 2)
        self.assertEqual([d['cascade_correct'] for d in result['details']],
                         [True, True, False])

    def _make_evaluator(self, rule_evaluator):
        evaluator = CascadeEvaluator.__new__(CascadeEvaluator)
        evaluator.sample_score_fn = None
        evaluator.rule_evaluator = rule_evaluator
        return evaluator

    def test_sample_score_without_test_set_argument(self):
        rule_evaluator = RuleEvaluatorWithoutTestSet()
        evaluator = self._make_evaluator(rule_evaluator)

        result = evaluator.sample_score('prediction', 'reference',
                                        {'input': 'question'})

        self.assertTrue(result['correct'])
        self.assertEqual(rule_evaluator.calls,
                         [(['prediction'], ['reference'])])

    def test_sample_score_with_test_set_argument(self):
        rule_evaluator = RuleEvaluatorWithTestSet()
        evaluator = self._make_evaluator(rule_evaluator)

        test_item = {'input': 'question'}
        result = evaluator.sample_score('prediction', 'reference', test_item)

        self.assertTrue(result['correct'])
        self.assertEqual(rule_evaluator.calls,
                         [(['prediction'], ['reference'], [test_item])])


if __name__ == '__main__':
    unittest.main()
