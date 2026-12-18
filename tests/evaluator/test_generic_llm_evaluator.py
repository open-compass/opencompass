import os.path as osp
import tempfile
import unittest
from unittest.mock import patch

import mmengine
from datasets import Dataset

from opencompass.datasets.lmeval import LMEvalDataset
from opencompass.evaluator.generic_llm_evaluator import GenericLLMEvaluator
from opencompass.openicl.icl_prompt_template import PromptTemplate


class _JudgeStub:
    """Records the predictions put into the judge prompts."""

    def __init__(self, output_path):
        self.output_path = output_path
        self.predictions = None

    def inference(self, retriever, prompt_template):
        test = retriever.dataset_reader.dataset['test']
        self.predictions = test['prediction']
        output = {str(i): {'prediction': 'A'} for i in range(len(test))}
        mmengine.dump(output, self.output_path)


class TestGenericLLMEvaluator(unittest.TestCase):

    @patch('opencompass.evaluator.generic_llm_evaluator.'
           'build_dataset_from_cfg')
    def test_pred_postprocessor_is_applied_once(self, build_dataset):
        build_dataset.return_value = LMEvalDataset(
            reader_cfg=dict(input_columns=['question'],
                            output_column=None,
                            train_split='test'),
            question=['q1', 'q2'])
        evaluator = GenericLLMEvaluator(
            prompt_template=dict(type=PromptTemplate,
                                 template='{prediction} {reference}'),
            judge_cfg=dict(abbr='judge'),
            dataset_cfg=dict(abbr='dataset'),
            pred_postprocessor=dict(type='specific-xml-tag', tag='<conclude>'),
        )
        tmp_dir = tempfile.TemporaryDirectory()
        self.addCleanup(tmp_dir.cleanup)
        inferencer = _JudgeStub(osp.join(tmp_dir.name, 'judge.json'))

        def build_inferencer():
            evaluator.output_path = inferencer.output_path
            evaluator.inferencer = inferencer

        evaluator.build_inferencer = build_inferencer
        test_set = Dataset.from_dict({
            'question': ['q1', 'q2'],
            'answer': ['B', 'D']
        })

        evaluator.evaluate(
            1,
            1,
            test_set,
            predictions=[
                'Thinking. <conclude>B</conclude>',
                'Thinking. <conclude>The answer is D</conclude>',
            ],
            references=['B', 'D'],
            test_set=test_set,
        )

        self.assertEqual(inferencer.predictions, ['B', 'The answer is D'])


if __name__ == '__main__':
    unittest.main()
