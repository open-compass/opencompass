import json
import os
import tempfile
import unittest

from opencompass.datasets.livemathbench import (LiveMathBenchDataset,
                                                LiveMathBenchEvaluator)
from opencompass.datasets.livemathbench.prompts import (JUDGE_PROMPT_CN,
                                                        JUDGE_PROMPT_EN)

EXAMPLES = {
    'en': [
        dict(question='What is 1+1?',
             answer='2',
             question_type='Problem-Solving'),
        dict(question='What is 2+3?',
             answer='5',
             question_type='Problem-Solving'),
    ],
    'cn': [
        dict(question='1+2 等于多少？', answer='3',
             question_type='Problem-Solving'),
    ],
}


class TestLiveMathBenchEvaluator(unittest.TestCase):

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        os.makedirs(os.path.join(self.tmp.name, '202412'))
        for language, examples in EXAMPLES.items():
            path = os.path.join(self.tmp.name, '202412',
                                f'AMC_{language}.jsonl')
            with open(path, 'w', encoding='utf-8') as f:
                for example in examples:
                    f.write(json.dumps(example, ensure_ascii=False) + '\n')

    def tearDown(self):
        self.tmp.cleanup()

    def _build(self, n=1):
        dataset = LiveMathBenchDataset(path=self.tmp.name,
                                       dataset_splits=['AMC'],
                                       dataset_languages=['cn', 'en'],
                                       abbr='LiveMathBench-v202412',
                                       k=1,
                                       n=n,
                                       reader_cfg=dict(
                                           input_columns=['prompt'],
                                           output_column='answer'))
        evaluator = LiveMathBenchEvaluator(model_name='', url=[])
        evaluator._out_dir = os.path.join(self.tmp.name, 'results')
        return dataset.test, evaluator

    def test_rule_based_evaluation_runs(self):
        for n in (1, 2):
            test_set, evaluator = self._build(n=n)
            predictions = ['\\boxed{3}', '\\boxed{2}', '\\boxed{4}'] * n
            result = evaluator.evaluate(k=1,
                                        n=n,
                                        original_dataset=test_set,
                                        predictions=predictions,
                                        references=test_set['answer'],
                                        test_set=test_set)
            key = 'accuracy' if n == 1 else f'accuracy ({n} runs average)'
            self.assertAlmostEqual(result[key], 200 / 3)

    def test_judge_prompt_matches_sample_language(self):
        test_set, evaluator = self._build()
        captured = []

        def fake_batch_infer(models, inputs, completed_indexes, output_handler,
                             postprocess):
            captured.extend(inputs)
            return [1] * len(inputs)

        evaluator.judge_models = [object()]
        evaluator.batch_infer = fake_batch_infer
        evaluator.judge(['\\boxed{3}', '\\boxed{2}', '\\boxed{5}'],
                        test_set['answer'], test_set)

        self.assertEqual(test_set['language'], ['cn', 'en', 'en'])
        cn_head = JUDGE_PROMPT_CN.split('{')[0]
        en_head = JUDGE_PROMPT_EN.split('{')[0]
        self.assertTrue(captured[0].startswith(cn_head))
        self.assertTrue(captured[1].startswith(en_head))
        self.assertTrue(captured[2].startswith(en_head))


if __name__ == '__main__':
    unittest.main()
