import csv
import json
import os.path as osp
import re
from os import environ

from datasets import Dataset, DatasetDict

from opencompass.openicl.icl_evaluator import BaseEvaluator
from opencompass.registry import ICL_EVALUATORS, LOAD_DATASET
from opencompass.utils import get_data_path
from opencompass.utils.text_postprocessors import general_postprocess

from .base import BaseDataset


@LOAD_DATASET.register_module()
class TriviaQADataset(BaseDataset):

    @staticmethod
    def load(path: str):
        path = get_data_path(path)
        if environ.get('DATASET_SOURCE') == 'ModelScope':
            from modelscope import MsDataset
            dataset = DatasetDict()
            for split in ['dev', 'test']:
                ms_dataset = MsDataset.load(path,
                                            subset_name='v1',
                                            split=split)
                raw_data = []
                for row in ms_dataset:
                    question = row['question']
                    answers = eval(row['answer'])
                    if split == 'test':
                        answers = answers[0]
                    raw_data.append({'question': question, 'answer': answers})
                dataset[split] = Dataset.from_list(raw_data)
        else:
            dataset = DatasetDict()
            for split in ['dev', 'test']:
                filename = osp.join(path, f'trivia-{split}.qa.csv')
                with open(filename, 'r', encoding='utf-8') as f:
                    reader = csv.reader(f, delimiter='\t')
                    raw_data = []
                    for row in reader:
                        assert len(row) == 2
                        question = row[0]
                        answers = eval(row[1])
                        if split == 'test':
                            answers = answers[0]
                        raw_data.append({
                            'question': question,
                            'answer': answers
                        })
                    dataset[split] = Dataset.from_list(raw_data)
        return dataset


@LOAD_DATASET.register_module()
class TriviaQADatasetV2(BaseDataset):

    @staticmethod
    def load(path: str):
        path = get_data_path(path)
        if environ.get('DATASET_SOURCE') == 'ModelScope':
            from modelscope import MsDataset
            dataset = DatasetDict()
            dataset['train'] = MsDataset.load(path,
                                              subset_name='v2',
                                              split='train')
            # validation
            ms_dataset = MsDataset.load(path,
                                        subset_name='v2',
                                        split='validation')
            raw_data = []
            for row in ms_dataset:
                question = row['question']
                answers = eval(row['answer'])
                raw_data.append({'question': question, 'answer': answers})
            dataset['validation'] = Dataset.from_list(raw_data)
        else:
            dataset = DatasetDict()
            for split in ['validation', 'train']:
                filename = osp.join(path, f'triviaqa-{split}.jsonl')
                raw_data = []
                with open(filename, 'r', encoding='utf-8') as f:
                    for doc in f:
                        doc = json.loads(doc)
                        raw_data.append(doc)
                dataset[split] = Dataset.from_list(raw_data)

        return dataset


@LOAD_DATASET.register_module()
class TriviaQADatasetV3(BaseDataset):

    @staticmethod
    def load(path: str):
        path = get_data_path(path)
        data_list = []
        with open(path, 'r', encoding='utf-8') as f:
            for doc in f:
                data_list.append(json.loads(doc))
        return Dataset.from_list(data_list)


def _join_initials(text: str) -> str:
    """Join initials, so that 'R. E. M.' and 'R.E.M.' both read 'REM.'."""
    return re.sub(r'\b([^\W\d_])\.\s*(?=[^\W\d_]\b)', r'\1', text)


def _normalize_answer(text: str) -> str:
    """Normalize like ``general_postprocess``, without cutting the text at
    its first period or comma."""
    text = re.sub(r'[^\w\s]', '', _join_initials(text))
    text = re.sub(r'\b(a|an|the)\b', '', text, flags=re.IGNORECASE)
    return re.sub(r'\s+', ' ', text).strip().lower()


def _find_words(text: str, words: str) -> int:
    """Return where ``words`` first occur in ``text`` as whole words, or -1,
    so that 'ten' is not found in 'tennessee'."""
    match = re.search(r'(?<!\w)' + re.escape(words) + r'(?!\w)', text)
    return match.start() if match else -1


@ICL_EVALUATORS.register_module()
class TriviaQAEvaluator(BaseEvaluator):
    """Count a prediction as correct when a whole gold answer occurs in it as
    whole words, starting before the prediction's first period or comma.

    A gold answer may run past that period or comma, as 'St. Louis' and
    'Washington, D.C.' do.
    """

    def score(self, predictions, references):
        if len(predictions) != len(references):
            return {'error': 'preds and refrs have different length'}
        processed_predictions = []
        for prediction in predictions:
            prediction = prediction.strip().split('\n')[0].lower()
            prediction = prediction.split('answer is')[-1]
            prediction = prediction.split('a:')[-1]
            prediction = prediction.split('answer:')[-1]
            prediction = prediction.strip()
            first_clause = _normalize_answer(
                general_postprocess(_join_initials(prediction)))
            processed_predictions.append(
                (_normalize_answer(prediction), len(first_clause)))
        # Not general_postprocess: it cuts 'U.S.A.' down to 'u', which matches
        # any prediction that contains the letter.
        processed_answers = [[_normalize_answer(j) for j in i]
                             for i in references]

        details = []
        cnt = 0
        for (pred, first_clause_len), cand_ans in zip(processed_predictions,
                                                      processed_answers):
            detail = {'pred': pred, 'answer': cand_ans, 'correct': False}
            # A gold answer that normalizes to an empty string never matches.
            is_correct = any(
                cand and 0 <= _find_words(pred, cand) < first_clause_len
                for cand in cand_ans)
            cnt += int(is_correct)
            detail['correct'] = is_correct
            details.append(detail)
        score = cnt / len(predictions) * 100

        return {'score': score, 'details': details}
