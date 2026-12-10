"""IMO-ProofBench-Internal: 60 natural-language proof problems judged by an
LLM.

The candidate sees only the problem statement.  The judge receives the
problem, the reference solution, the per-question grading criteria and the
candidate proof wrapped step by step as ``<step0> ... </step0>``, exactly as
in the pinned internal verifier prompt.  Every prediction is graded by a
single judge model ``num_judges`` times; the votes are fused with the local
rule:

* any ``first_error_step != -1`` vote   -> the proof is wrong;
* otherwise any ``first_error_step == -1`` vote -> the proof is correct;
* otherwise (all votes unparsable)      -> the proof is wrong.
"""

import json
import os.path as osp
import re
from typing import Dict, List, Optional

import mmengine
from datasets import Dataset
from mmengine.config import ConfigDict

from opencompass.evaluator import GenericLLMEvaluator
from opencompass.openicl.icl_evaluator import BaseEvaluator
from opencompass.openicl.icl_inferencer import GenInferencer
from opencompass.openicl.icl_retriever import ZeroRetriever
from opencompass.registry import (ICL_EVALUATORS, ICL_PROMPT_TEMPLATES,
                                  LOAD_DATASET)
from opencompass.utils import build_model_from_cfg, get_data_path
from opencompass.utils.logging import get_logger

from .base import BaseDataset

logger = get_logger()

# Verbatim from the pinned internal scoring protocol.
TAG_PATTERN = re.compile(
    r'<(?P<tag>assessment|errors|first_error_step)\s*>'
    r'(?P<content>.*?)</\s*(?P=tag)\s*>',
    re.DOTALL | re.IGNORECASE,
)


def extract_tags(text: str) -> Dict[str, str]:
    out = {}
    for match in TAG_PATTERN.finditer(text):
        out[match.group('tag').lower()] = match.group('content').strip()
    return out


def extract_steps(text: str) -> List[str]:
    """Split a proof into the step blocks fed to the verifier."""
    return [part.strip() for part in text.split('\n\n') if part.strip()]


def wrap_steps(text: str) -> str:
    """Wrap a proof as ``<step0> ... </step0>`` blocks, as the internal
    protocol does."""
    steps = extract_steps(text) or [text]
    return '\n\n'.join(
        f'<step{i}>\n\n{step}\n\n</step{i}>' for i, step in enumerate(steps))


def parse_vote(text: Optional[str]) -> Optional[bool]:
    """Map one verifier reply to ``True`` (correct), ``False`` (wrong) or
    ``None`` (unparsable)."""
    if not isinstance(text, str):
        return None
    tags = extract_tags(text)
    try:
        first_error_step = int(tags['first_error_step'])
    except (KeyError, ValueError):
        return None
    return first_error_step == -1


def fuse_votes(votes: List[Optional[bool]]) -> bool:
    """Any wrong vote fails the proof; unparsable votes are ignored; an
    all-unparsable set also fails."""
    if any(vote is False for vote in votes):
        return False
    if any(vote is True for vote in votes):
        return True
    return False


@LOAD_DATASET.register_module()
class IMOProofBenchInternalDataset(BaseDataset):

    @staticmethod
    def load(path: str) -> Dataset:
        path = get_data_path(path)
        filename = path if osp.isfile(path) else osp.join(
            path, 'imo_proofbench_num60.jsonl')
        rows = []
        with open(filename, 'r', encoding='utf-8') as f:
            for line in f:
                if line.strip():
                    rows.append(json.loads(line))
        samples = [{
            'problem_id': row['problem_id'],
            'problem': row['problem'],
            'solution': row['solution'],
            'evaluation_criteria': row['evaluation_criteria'],
            'answer': row['answer'],
            'category': row['category'],
            'level': row['level'],
            'source': row['source'],
            'split': row['problem_id'].split('-')[1],
        } for row in rows]
        return Dataset.from_list(samples)


@ICL_EVALUATORS.register_module()
class IMOProofBenchInternalEvaluator(GenericLLMEvaluator):

    def __init__(self,
                 prompt_template: ConfigDict,
                 judge_cfg: ConfigDict,
                 num_judges: int,
                 pred_postprocessor: Optional[ConfigDict] = None) -> None:
        BaseEvaluator.__init__(self, pred_postprocessor=pred_postprocessor)
        self.prompt_template = ICL_PROMPT_TEMPLATES.build(prompt_template)
        self.judge_cfg = judge_cfg
        self.judge_pred_postprocessor = (judge_cfg
                                         or {}).get('pred_postprocessor', None)
        if num_judges < 1:
            raise ValueError('num_judges must be a positive integer')
        self.num_judges = num_judges

    def _judge(self, entries: List[Dict], name: str) -> Dict:
        output_path = (f'{self._out_dir}_replica{self.dataset_replica_idx}'
                       f'_{name}.json')
        if not osp.exists(output_path):
            logger.info('IMO-ProofBench-Internal judge details will be saved '
                        f'at: {output_path}')
            from opencompass.datasets.lmeval import LMEvalDataset
            dataset = LMEvalDataset(
                reader_cfg=dict(input_columns=[
                    'problem', 'human_solution', 'evaluation_criteria',
                    'solution'
                ],
                                output_column=None,
                                train_split='test'),
                **{
                    key: [entry[key] for entry in entries]
                    for key in ('problem', 'human_solution',
                                'evaluation_criteria', 'solution')
                })
            judge_cfg = ConfigDict(self.judge_cfg or self.default_judge_cfg)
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
        return self._judge_postprocess(mmengine.load(output_path))

    def score(self,
              predictions: List,
              references: Optional[List] = None,
              test_set: Optional[Dataset] = None) -> Dict:
        assert test_set is not None, \
            'IMOProofBenchInternalEvaluator needs test_set'
        assert len(predictions) == len(test_set), \
            'predictions and test_set must have the same length'
        predictions = ['' if p is None else str(p) for p in predictions]

        entries = []
        for row, pred in zip(test_set, predictions):
            proof = wrap_steps(pred)
            for _ in range(self.num_judges):
                entries.append({
                    'problem': row['problem'],
                    'human_solution': row['solution'],
                    'evaluation_criteria': row['evaluation_criteria'],
                    'solution': proof,
                })

        outputs = self._judge(entries, 'judge')
        judge_outputs = [
            outputs[str(idx)]['prediction'] for idx in range(len(entries))
        ]

        details = []
        correct_total = 0
        for idx, (row, pred) in enumerate(zip(test_set, predictions)):
            start = idx * self.num_judges
            votes = [
                parse_vote(judge_outputs[start + offset])
                for offset in range(self.num_judges)
            ]
            correct = fuse_votes(votes)
            correct_total += int(correct)
            details.append({
                'problem_id': row['problem_id'],
                'split': row['split'],
                'pred': pred,
                'judge_votes': [
                    'none' if vote is None else
                    ('correct' if vote else 'incorrect') for vote in votes
                ],
                'judge_outputs': judge_outputs[start:start +
                                               self.num_judges],
                'correct': correct,
            })

        total = len(predictions)
        return {
            'accuracy': 100 * correct_total / total if total else 0.0,
            'details': details,
        }
