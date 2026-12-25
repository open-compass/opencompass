from datasets import Dataset, load_dataset

from opencompass.registry import LOAD_DATASET, TEXT_POSTPROCESSORS
from opencompass.utils import get_data_path

from ..base import BaseDataset

SCIFI_SYSTEM_PROMPT = (
    'Now you are given a scientific fiction. I will ask you some questions '
    'and the answer should be "True" or "False". Notice that you should '
    'answer the question based on the evidence in the document instead of '
    'your background knowledge.')
FACT_SUBSTITUTION = (
    'based on the world described in the document.',
    'based on the real-world knowledge and facts up until your last training',
)


def _parse_sci_fi_answer(answer: str):
    """Split a raw L-Eval sci_fi answer into loyalty and fact labels."""
    parts = answer.lower().split('[fact:')
    loyalty = parts[0].strip()
    fact = parts[1].strip()[:-1].strip() if len(parts) > 1 else ''
    return loyalty, fact


@TEXT_POSTPROCESSORS.register_module('leval_sci_fi')
def leval_sci_fi_postprocess(text: str) -> str:
    """Extract the True/False verdict following the official L-Eval parser."""
    if not isinstance(text, str):
        text = str(text)
    for word in text.lower().split():
        if 'true' in word:
            return 'true'
        if 'false' in word:
            return 'false'
    return '<error>'


@LOAD_DATASET.register_module()
class LEvalSciFiDataset(BaseDataset):

    @staticmethod
    def load(**kwargs):
        if 'data_files' in kwargs:
            kwargs['data_files'] = get_data_path(kwargs['data_files'],
                                                 local_mode=True)
        dataset = load_dataset(**kwargs)
        split = 'test'
        raw_data = []
        for i in range(len(dataset[split])):
            instructions = dataset[split]['instructions'][i]
            outputs = dataset[split]['outputs'][i]
            context = dataset[split]['input'][i]
            for question, answer in zip(instructions, outputs):
                loyalty, fact = _parse_sci_fi_answer(answer)
                loyalty_prompt = (f'{SCIFI_SYSTEM_PROMPT}'
                                  f'Document is as follows. {context} \n'
                                  f'Question: {question} \nAnswer:')
                fact_question = question.replace(*FACT_SUBSTITUTION)
                fact_prompt = f'{fact_question}\nAnswer:'
                raw_data.append({
                    'prompt': loyalty_prompt,
                    'answer': loyalty,
                    'answer_type': 'loyalty',
                    'context': context,
                    'question': question,
                })
                raw_data.append({
                    'prompt': fact_prompt,
                    'answer': fact,
                    'answer_type': 'fact',
                    'context': '',
                    'question': fact_question,
                })
        dataset[split] = Dataset.from_list(raw_data)
        return dataset
