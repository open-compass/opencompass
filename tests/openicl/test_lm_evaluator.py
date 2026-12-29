import pytest
from datasets import Dataset

from opencompass.models.base import BaseModel
from opencompass.openicl import DatasetReader, LMEvaluator, PromptTemplate


class _Questions:
    train = None

    def __init__(self):
        data = Dataset.from_dict({'question': ['Q1', 'Q2']})
        self.reader = DatasetReader(data, ['question'], output_column=None)

    @property
    def test(self):
        return self.reader.dataset['test']


class _EchoJudge(BaseModel):

    def generate(self, inputs, max_out_len):
        return inputs


@pytest.mark.parametrize('first_count', [2, 1])
def test_multi_eval_preserves_question_order(tmp_path, first_count):
    template = dict(type=PromptTemplate, template='{question} {prediction}')
    judge = dict(type=_EchoJudge, path='', batch_size=2)
    evaluator = LMEvaluator(prompt_template=template,
                            judge_cfg=judge,
                            output_path=str(tmp_path / 'judgements.json'),
                            dataset_cfg=dict(type=_Questions),
                            multi_eval=True)
    prompts = ['clarity: {prediction}', 'style: {prediction}']
    references = [
        dict(index=1, judge_prompt_list=prompts[:first_count]),
        dict(index=2, judge_prompt_list=prompts),
    ]

    results = evaluator.score(predictions=dict(model_preds=['A1', 'A2']),
                              references=references)

    rows = [(row['prediction'], row['gold']['index'],
             row['gold']['judge_prompt']) for row in results.values()]
    first = [('Q1 clarity: A1', 1, prompts[0]),
             ('Q1 style: A1', 1, prompts[1])]
    second = [('Q2 clarity: A2', 2, prompts[0]),
              ('Q2 style: A2', 2, prompts[1])]
    assert rows == first[:first_count] + second
