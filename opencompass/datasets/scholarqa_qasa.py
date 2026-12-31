import copy
import json
import os.path as osp
from typing import Dict, List, Optional

from datasets import Dataset
from mmengine.config import ConfigDict

from opencompass.evaluator import GenericLLMEvaluator
from opencompass.openicl.icl_evaluator import BaseEvaluator
from opencompass.openicl.icl_inferencer import GenInferencer
from opencompass.openicl.icl_retriever import ZeroRetriever
from opencompass.registry import (DICT_POSTPROCESSORS, ICL_EVALUATORS,
                                  ICL_PROMPT_TEMPLATES, LOAD_DATASET)
from opencompass.utils import build_model_from_cfg, get_data_path
from opencompass.utils.logging import get_logger
from opencompass.utils.prediction import load_predictions

from .base import BaseDataset

logger = get_logger()

DEFAULT_PATH = './data/scholarqa_qasa/scholarqa_qasa.jsonl'
NUM_SAMPLES = 1375
DIMENSIONS = ('correctness', 'completeness', 'relevance', 'clarity')
PASS_FIELDS = tuple(f'{key}_pass' for key in DIMENSIONS)
KEY_POINT_STATUSES = {'covered', 'partial', 'missing'}
CLAIM_STATUSES = {'supported', 'unsupported', 'contradicted'}
JUDGE_KEYS = set(PASS_FIELDS) | {
    'overall_pass', 'required_key_points', 'claim_checks', 'rationale'
}


def build_judge_input(row: Dict, candidate: str) -> str:
    # the evaluation item of v1.2, serialized as canonical JSON
    return json.dumps(
        {
            'question': row['question'],
            'reference_answer': row['answer'],
            'candidate_answer': candidate,
            'full_paper_and_task': row['messages'][0]['content'],
        },
        ensure_ascii=False,
        sort_keys=True,
        separators=(',', ':'),
        allow_nan=False)


@LOAD_DATASET.register_module()
class ScholarQAQASADataset(BaseDataset):

    @staticmethod
    def load(path: str = DEFAULT_PATH) -> Dataset:
        path = get_data_path(path, local_mode=True)
        if osp.isdir(path):
            path = osp.join(path, 'scholarqa_qasa.jsonl')
        samples = []
        with open(path, 'r', encoding='utf-8') as f:
            for line in f:
                if not line.strip():
                    continue
                row = json.loads(line)
                metadata = row.get('metadata') or {}
                samples.append({
                    'id':
                    row['id'],
                    'arxiv_id':
                    metadata.get('arxiv_id'),
                    # prompt already holds the instruction, paper and question
                    'messages': [{
                        'role': 'user',
                        'content': row['prompt']
                    }],
                    'question':
                    metadata['question'].strip(),
                    'answer':
                    row['reference'],
                })
        if len(samples) != NUM_SAMPLES:
            logger.warning(f'ScholarQA-QASA: expected {NUM_SAMPLES} rows, '
                           f'got {len(samples)}.')
        return Dataset.from_list(samples)


def parse_judge_output(text: Optional[str]) -> Optional[Dict]:
    """Validate a judge reply against the v1.2 schema and its consistency
    rules; return None if it is invalid."""
    if not isinstance(text, str):
        return None
    text = text.strip()
    if text.startswith('```'):
        lines = text.splitlines()[1:]
        if lines and lines[-1].strip() == '```':
            lines = lines[:-1]
        text = '\n'.join(lines).strip()
    try:
        value = json.loads(text)
    except ValueError:
        return None
    if not isinstance(value, dict) or set(value) != JUDGE_KEYS:
        return None
    for key in PASS_FIELDS + ('overall_pass', ):
        if type(value[key]) is not bool:
            return None

    key_points = value['required_key_points']
    if not isinstance(key_points, list) or not 1 <= len(key_points) <= 8:
        return None
    for item in key_points:
        if (not isinstance(item, dict)
                or set(item) != {'point', 'paper_evidence', 'status'}
                or item['status'] not in KEY_POINT_STATUSES
                or not isinstance(item['point'], str)
                or not item['point'].strip()
                or not isinstance(item['paper_evidence'], str)
                or not item['paper_evidence'].strip()):
            return None

    claims = value['claim_checks']
    if not isinstance(claims, list) or not 1 <= len(claims) <= 16:
        return None
    for item in claims:
        if (not isinstance(item, dict)
                or set(item) != {'claim', 'paper_evidence', 'status'}
                or item['status'] not in CLAIM_STATUSES
                or not isinstance(item['claim'], str)
                or not item['claim'].strip()
                or not isinstance(item['paper_evidence'], str)):
            return None

    if value['completeness_pass'] != all(item['status'] == 'covered'
                                         for item in key_points):
        return None
    if value['correctness_pass'] != all(item['status'] == 'supported'
                                        for item in claims):
        return None
    if value['overall_pass'] != all(value[key] for key in PASS_FIELDS):
        return None
    if not isinstance(value['rationale'],
                      str) or not value['rationale'].strip():
        return None
    return value


@DICT_POSTPROCESSORS.register_module()
def scholarqa_qasa_llmjudge_postprocess(output: Dict,
                                        output_path: str) -> Dict:
    """Aggregate the v1.2 binary judgements.

    Empty candidates fail every dimension without a judge call. Unlike
    v1.2, which withholds the headline while any judge request is
    unresolved, judge failures count as failed here so that ``accuracy``
    keeps the fixed denominator; ``accuracy_resolved`` excludes them.
    """
    details = []
    for key in sorted(output, key=int):
        value = output[key]
        candidate = value.get('candidate')
        judgement = None
        if candidate is not None and not candidate.strip():
            status = 'source_failed'
        else:
            judgement = parse_judge_output(value.get('prediction'))
            status = 'succeeded' if judgement else 'judge_failed'
        judgement = judgement or {}
        passed = judgement.get('overall_pass', False)
        details.append({
            'id':
            value.get('id', key),
            'status':
            status,
            'correct':
            passed,
            'dimension_pass':
            {dim: judgement.get(f'{dim}_pass', False)
             for dim in DIMENSIONS},
            'required_key_points':
            judgement.get('required_key_points', []),
            'claim_checks':
            judgement.get('claim_checks', []),
            'rationale':
            judgement.get('rationale'),
            'candidate':
            candidate,
            'judge_output':
            value.get('prediction'),
            'judge_attempts':
            value.get('judge_attempts', 1),
        })

    n = len(details)
    num_resolved = sum(d['status'] != 'judge_failed' for d in details)
    pass_count = sum(d['correct'] for d in details)
    nan = float('nan')
    results = {
        'accuracy': 100 * pass_count / n if n else nan,
        'accuracy_resolved':
        100 * pass_count / num_resolved if num_resolved else nan,
        'overall_pass_count': pass_count,
        'source_failed': sum(d['status'] == 'source_failed' for d in details),
        'judge_failed': n - num_resolved,
    }
    for dim in DIMENSIONS:
        count = sum(d['dimension_pass'][dim] for d in details)
        results[dim] = 100 * count / n if n else nan
    results['details'] = details
    return results


@ICL_EVALUATORS.register_module()
class ScholarQAQASAEvaluator(GenericLLMEvaluator):
    """GenericLLMEvaluator that re-judges replies failing the v1.2 schema
    or consistency checks, up to ``max_attempts`` judge calls per sample
    (v1.2: 1 call + 4 retries)."""

    def __init__(self,
                 prompt_template: ConfigDict,
                 judge_cfg: ConfigDict,
                 dict_postprocessor: Optional[ConfigDict] = None,
                 max_attempts: int = 5,
                 pred_postprocessor: Optional[ConfigDict] = None) -> None:
        BaseEvaluator.__init__(self, pred_postprocessor=pred_postprocessor)
        self.prompt_template = ICL_PROMPT_TEMPLATES.build(prompt_template)
        self.judge_cfg = judge_cfg
        self.judge_pred_postprocessor = (judge_cfg
                                         or {}).get('pred_postprocessor', None)
        self.dict_postprocessor = dict_postprocessor or dict(
            type=scholarqa_qasa_llmjudge_postprocess)
        self.max_attempts = max_attempts

    def _output_path(self, name: str) -> str:
        return f'{self._out_dir}_replica{self.dataset_replica_idx}_{name}.json'

    def _judge(self, judge_inputs: List[str], name: str) -> Dict:
        output_path = self._output_path(name)
        if not osp.exists(output_path):
            logger.info(f'ScholarQA-QASA judge details will be saved at: '
                        f'{output_path}')
            from opencompass.datasets.lmeval import LMEvalDataset
            dataset = LMEvalDataset(reader_cfg=dict(
                input_columns=['judge_input'],
                output_column=None,
                train_split='test'),
                                    judge_input=judge_inputs)
            judge_cfg = copy.deepcopy(self.judge_cfg or self.default_judge_cfg)
            model = build_model_from_cfg(model_cfg=judge_cfg)
            out_dir, out_name = osp.split(output_path)
            inferencer = GenInferencer(
                model,
                max_out_len=judge_cfg.get('max_out_len', None),
                batch_size=judge_cfg.get('batch_size', None),
                output_json_filepath=out_dir,
                output_json_filename=out_name,
            )
            inferencer.inference(retriever=ZeroRetriever(dataset),
                                 prompt_template=self.prompt_template)
        return self._judge_postprocess(
            load_predictions(output_path, view='legacy'))

    def score(self,
              predictions: List,
              references: Optional[List] = None,
              test_set: Optional[Dataset] = None) -> Dict:
        assert test_set is not None, 'ScholarQAQASAEvaluator needs test_set'
        assert len(predictions) == len(test_set), \
            'predictions and test_set must have the same length'
        predictions = ['' if p is None else str(p) for p in predictions]

        outputs = [None] * len(predictions)
        attempts = [0] * len(predictions)
        # empty candidates never reach the judge
        pending = [i for i, p in enumerate(predictions) if p.strip()]
        for attempt in range(self.max_attempts):
            if not pending:
                break
            name = 'judge' if attempt == 0 else f'judge_retry{attempt}'
            judged = self._judge([
                build_judge_input(test_set[i], predictions[i]) for i in pending
            ], name)
            still_pending = []
            for j, i in enumerate(pending):
                outputs[i] = judged[str(j)]['prediction']
                attempts[i] = attempt + 1
                if parse_judge_output(outputs[i]) is None:
                    still_pending.append(i)
            pending = still_pending

        output = {
            str(i): {
                'id': test_set[i]['id'],
                'candidate': predictions[i],
                'prediction': outputs[i],
                'judge_attempts': attempts[i],
            }
            for i in range(len(predictions))
        }
        kwargs = copy.deepcopy(self.dict_postprocessor)
        proc = kwargs.pop('type')
        if isinstance(proc, str):
            proc = DICT_POSTPROCESSORS.get(proc)
        return proc(output, self._output_path('judge'), **kwargs)


__all__ = [
    'ScholarQAQASADataset',
    'ScholarQAQASAEvaluator',
    'scholarqa_qasa_llmjudge_postprocess',
]
