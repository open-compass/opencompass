"""LV-Eval scoring regressions against the official LV-Eval scorer.

The official scorer (infinigence/LVEval, ``evaluation.py``) takes the maximum
metric over all ground-truth answers of a sample; ``dureader_mixup`` and
``lic_mixup`` have up to three answers per sample.
"""

import unittest

from opencompass.datasets import (LVEvalF1Evaluator, LVEvalOPTF1Evaluator,
                                  LVEvalOPTRougeEvaluator)


class TestLVEvalMultipleAnswers(unittest.TestCase):

    def test_rouge_scores_every_answer(self):
        evaluator = LVEvalOPTRougeEvaluator(language='zh')
        answers = ['北京大学位于海淀区', '清华大学建于一九一一年']
        result = evaluator.score(['清华大学建于一九一一年'], [answers])
        self.assertAlmostEqual(result['LVEval_rouge'], 100.0, places=4)

    def test_rouge_first_answer_unchanged(self):
        evaluator = LVEvalOPTRougeEvaluator(language='zh')
        answers = ['北京大学位于海淀区', '清华大学建于一九一一年']
        result = evaluator.score(['北京大学位于海淀区'], [answers])
        self.assertAlmostEqual(result['LVEval_rouge'], 100.0, places=4)

    def test_opt_f1_zh_scores_every_answer(self):
        # lic_mixup: answers followed by the answer keywords
        evaluator = LVEvalOPTF1Evaluator(language='zh')
        references = ['张三在上海工作', '李四在广州读书', '李四广州']
        result = evaluator.score(['李四在广州读书'], [references])
        self.assertAlmostEqual(result['LVEval_f1'], 100.0, places=4)

    def test_opt_f1_zh_keyword_gate(self):
        evaluator = LVEvalOPTF1Evaluator(language='zh')
        references = ['张三在上海工作', '李四在广州读书', '李四广州']
        result = evaluator.score(['张三在上海工作'], [references])
        self.assertEqual(result['LVEval_f1'], 0.0)

    def test_opt_f1_zh_without_keywords_falls_back_to_answer(self):
        # cmrc_mixup has no answer keywords
        evaluator = LVEvalOPTF1Evaluator(language='zh')
        result = evaluator.score(['李四在广州读书'], [['李四在广州读书', '']])
        self.assertAlmostEqual(result['LVEval_f1'], 100.0, places=4)

    def test_opt_f1_en_scores_every_answer(self):
        evaluator = LVEvalOPTF1Evaluator(language='en')
        references = [
            'the treaty was signed in Paris', 'it was signed in Vienna',
            'Paris Vienna'
        ]
        result = evaluator.score(['it was signed in Vienna'], [references])
        self.assertAlmostEqual(result['LVEval_f1'], 100.0, places=4)

    def test_f1_scores_every_answer(self):
        evaluator = LVEvalF1Evaluator(language='en')
        result = evaluator.score(['Vienna'], [['Paris', 'Vienna']])
        self.assertAlmostEqual(result['f1'], 100.0, places=4)


if __name__ == '__main__':
    unittest.main()
