import tempfile
import unittest
from unittest.mock import patch

import mmengine
from datasets import Dataset, DatasetDict

from opencompass.evaluator.generic_llm_evaluator import GenericLLMEvaluator
from opencompass.openicl.icl_dataset_reader import DatasetReader
from opencompass.openicl.icl_prompt_template import PromptTemplate


class _Dataset:
    """The parts of BaseDataset the evaluator uses."""

    def __init__(self, data, reader_cfg):
        self.dataset = DatasetDict({
            'test': Dataset.from_dict(data),
            'train': Dataset.from_dict(data),
        })
        self.reader = DatasetReader(self.dataset, **reader_cfg)

    @property
    def test(self):
        return self.reader.dataset['test']

    @property
    def train(self):
        return self.reader.dataset['train']


class _RecordingInferencer:
    """Builds each judge prompt the way GenInferencer does and records it."""

    def __init__(self, output_path):
        self.output_path = output_path
        self.prompts = []

    def inference(self, retriever, prompt_template):
        reader = retriever.dataset_reader
        golds = reader.dataset['test'][reader.output_column]
        output = {}
        for idx, gold in enumerate(golds):
            prompt = retriever.generate_prompt_for_generate_task(
                idx, '', prompt_template=prompt_template)
            self.prompts.append(prompt)
            output[str(idx)] = {'prediction': 'A', 'gold': gold}
        mmengine.dump(output, self.output_path)


class TestGenericLLMEvaluatorJudgePrompt(unittest.TestCase):

    def test_judge_prompt_receives_the_reference(self):
        template = PromptTemplate(template=dict(round=[
            dict(role='HUMAN',
                 prompt='Reference answer: {reference}\n'
                 'Model answer: {prediction}'),
        ]))
        evaluator = GenericLLMEvaluator.__new__(GenericLLMEvaluator)
        evaluator.prompt_template = template
        evaluator.dataset_cfg = dict(type='unused')
        evaluator.pred_postprocessor = None
        evaluator.dict_postprocessor = None

        dataset = _Dataset({'question': ['Is the protein stable?']},
                           dict(input_columns=['question'],
                                output_column=None))
        with tempfile.TemporaryDirectory() as tmp:
            inferencer = _RecordingInferencer(f'{tmp}/judge.json')

            def build_inferencer():
                evaluator.output_path = inferencer.output_path
                evaluator.inferencer = inferencer

            evaluator.build_inferencer = build_inferencer
            with patch(
                    'opencompass.evaluator.generic_llm_evaluator.'
                    'build_dataset_from_cfg',
                    return_value=dataset):
                output = evaluator.score(['Stable'], ['Unstable'])

        self.assertIn('Reference answer: Unstable', str(inferencer.prompts[0]))
        self.assertIn('Model answer: Stable', str(inferencer.prompts[0]))
        self.assertEqual(output['0']['gold'], 'Unstable')


if __name__ == '__main__':
    unittest.main()
