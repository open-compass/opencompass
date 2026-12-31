import json
import os.path as osp
import re
from copy import deepcopy
from typing import Dict, List, Optional

from datasets import Dataset
from mmengine.config import ConfigDict

from opencompass.evaluator import GenericLLMEvaluator
from opencompass.openicl.icl_evaluator import BaseEvaluator
from opencompass.openicl.icl_inferencer import GenInferencer
from opencompass.openicl.icl_raw_prompt_template import RawPromptTemplate
from opencompass.openicl.icl_retriever import ZeroRetriever
from opencompass.registry import (ICL_EVALUATORS, ICL_PROMPT_TEMPLATES,
                                  LOAD_DATASET)
from opencompass.utils import build_model_from_cfg, get_data_path
from opencompass.utils.logging import get_logger
from opencompass.utils.prediction import load_predictions

from .base import BaseDataset

logger = get_logger(__name__)

SCORE_KEYS = ('avg.', 'pessimistic', 'pessimistic (threshold: 1/16)')

STEP_OPEN_PATTERN = re.compile(r'<step\b[^>]*>', re.I)
STEP_CLOSE_TAIL_PATTERN = re.compile(
    r'(?:</step\s*>|\\end\s*\{?\s*step\s*\}?\s*>|\\endstep\s*>)\s*\Z',
    re.I | re.S)
FIRST_ERROR_STEP_PATTERN = re.compile(
    r'<first_error_step\s*>\s*(-?\d+)\s*</first_error_step\s*>', re.I)


def extract_steps(text: str) -> List[str]:
    """Split a proof into ``<step>`` chunks.

    Verbatim port of ``extract_steps`` from the reference
    ``mathproofbench_eval.py``.
    """
    starts = list(STEP_OPEN_PATTERN.finditer(text))
    steps = []
    for i, match in enumerate(starts):
        chunk = text[match.start() +
                     len(match.group(0)):starts[i + 1].start() if i +
                     1 < len(starts) else len(text)].strip()
        while STEP_CLOSE_TAIL_PATTERN.search(chunk):
            chunk = STEP_CLOSE_TAIL_PATTERN.sub('', chunk).rstrip()
        if chunk:
            steps.append(chunk)
    return steps


def wrap_steps(steps: List[str]) -> str:
    """Format extracted steps as 0-based ``<step{i}>`` blocks for the judge."""
    return '\n\n'.join(f'<step{i}>\n\n{step}\n\n</step{i}>'
                       for i, step in enumerate(steps))


def parse_first_error_step(text: Optional[str], step_count: int) -> int:
    """Parse the single ``<first_error_step>`` value of one judge reply.

    Raises ``ValueError`` when the reply is unusable (no tag, more than one
    tag, non-integer value, or an index outside the proof).
    """
    if not isinstance(text, str):
        raise ValueError('judge returned no string content')
    matches = FIRST_ERROR_STEP_PATTERN.findall(text)
    if len(matches) != 1:
        raise ValueError('judge must return one first_error_step')
    value = int(matches[0])
    if value != -1 and not 0 <= value < step_count:
        raise ValueError(f'first_error_step outside proof: {value}')
    return value


def group_scores(groups: List[List[int]]) -> Dict[str, float]:
    """Score one problem from its rollout vote groups.

    Empty groups (a rollout without any valid judge vote) are skipped, while
    a problem with no valid group at all scores zero.
    """
    scores = []
    for values in groups:
        if not values:
            continue
        passed = [int(v == -1) for v in values]
        scores.append((sum(passed) / len(passed), float(all(passed)),
                       float(passed.count(0) / len(passed) < 1 / 16)))
    if not scores:
        return {key: 0.0 for key in SCORE_KEYS}
    return {
        key: sum(score[i] for score in scores) / len(scores)
        for i, key in enumerate(SCORE_KEYS)
    }


@LOAD_DATASET.register_module()
class AdvancedMathBenchDataset(BaseDataset):
    """AdvancedMathBench-ProverBench: 245 proof problems (ugd 200, qe 45)."""

    @staticmethod
    def load(path: str) -> Dataset:
        path = get_data_path(path)
        with open(path, 'r', encoding='utf-8') as handle:
            rows = [json.loads(line) for line in handle if line.strip()]

        samples = []
        for row in rows:
            solution = row.get('solution', 'None')
            samples.append({
                'problem':
                row['problem'],
                'human_solution':
                'None' if solution is None else str(solution),
                'domain':
                row.get('domain', 'unknown'),
                'subject':
                row.get('subject', ''),
                'source':
                row.get('source', ''),
            })
        return Dataset.from_list(samples)


@ICL_EVALUATORS.register_module()
class AdvancedMathBenchEvaluator(GenericLLMEvaluator):
    """LLM-judged proof verification for AdvancedMathBench-ProverBench.

    Args:
        prompt_template (ConfigDict): judge prompt template.  The content is
            rendered with ``problem``, ``human_solution`` and ``solution``.
        judge_cfg (ConfigDict): judge model config, including the generation
            parameters; ``pred_postprocessor`` there is applied to every raw
            judge reply.
        judge_repeats (int): independent verifier requests per proof.
        pred_postprocessor (ConfigDict): postprocessor for model predictions.
    """

    def __init__(self,
                 prompt_template: ConfigDict,
                 judge_cfg: ConfigDict,
                 judge_repeats: int,
                 pred_postprocessor: Optional[ConfigDict] = None) -> None:
        BaseEvaluator.__init__(self, pred_postprocessor=pred_postprocessor)
        self.prompt_template = ICL_PROMPT_TEMPLATES.build(prompt_template)
        self.judge_cfg = judge_cfg
        self.judge_pred_postprocessor = (judge_cfg
                                         or {}).get('pred_postprocessor', None)
        if judge_repeats < 1:
            raise ValueError('judge_repeats must be a positive integer')
        self.judge_repeats = judge_repeats

    def _render_judge_messages(self, problem: str, human_solution: str,
                               proof: str) -> List[Dict[str, str]]:
        """Render the judge prompt exactly as ``str.format`` does upstream."""
        messages = []
        for message in self.prompt_template.messages:
            message = deepcopy(message)
            content = message.get('content')
            if isinstance(content, str):
                message['content'] = content.format(
                    problem=problem,
                    human_solution=human_solution,
                    solution=proof)
            messages.append(message)
        return messages

    def _judge(self,
               judge_messages: List[List[Dict[str, str]]],
               name: str = 'judge') -> Dict:
        output_dir = getattr(self, '_out_dir', None)
        if output_dir is None:
            output_dir = osp.join('./icl_inference_output',
                                  'advancedmathbench')
        output_path = (f'{output_dir}_replica{self.dataset_replica_idx}'
                       f'_{name}.json')

        cached = None
        if osp.exists(output_path):
            cached = load_predictions(output_path, view='legacy')
            if len(cached) != len(judge_messages):
                logger.warning('AdvancedMathBench: cached judge output does '
                               'not match the current run, re-judging.')
                cached = None
        if cached is None:
            logger.info('AdvancedMathBench judge details will be saved at: '
                        f'{output_path}')
            from opencompass.datasets.lmeval import LMEvalDataset
            dataset = LMEvalDataset(reader_cfg=dict(
                input_columns=['judge_messages'],
                output_column=None,
                train_split='test'),
                                    judge_messages=judge_messages)
            judge_cfg = self.judge_cfg
            model = build_model_from_cfg(model_cfg=judge_cfg)
            out_dir, out_name = osp.split(output_path)
            inferencer = GenInferencer(
                model,
                max_out_len=judge_cfg.get('max_out_len', None),
                batch_size=judge_cfg.get('batch_size', None),
                output_json_filepath=out_dir,
                output_json_filename=out_name,
            )
            inferencer.inference(
                retriever=ZeroRetriever(dataset),
                prompt_template=RawPromptTemplate(
                    messages=[dict(expand_column='judge_messages')]))
            cached = load_predictions(output_path, view='legacy')
        return self._judge_postprocess(cached)

    def evaluate(self,
                 k,
                 n,
                 original_dataset: Dataset,
                 predictions: Optional[List] = None,
                 references: Optional[List] = None,
                 test_set: Optional[Dataset] = None,
                 **kwargs) -> Dict:
        """Score every rollout of every problem in one pass.

        ``n`` is the number of independent rollouts produced by the dataset
        config (``n=4`` for the official avg@4 setting).  The per-problem
        groups therefore hold ``n`` vote lists, matching the reference
        ``RepeatDatasetWrapper(repeat=4)`` layout.
        """
        if test_set is None:
            test_set = original_dataset
        assert predictions is not None, 'predictions are required'
        assert test_set is not None, 'test_set is required'
        if len(predictions) != len(test_set):
            raise ValueError('predictions and test_set must have the same '
                             'length')
        if n < 1:
            raise ValueError('n must be a positive integer')

        preds = []
        for pred in predictions:
            if isinstance(pred, list):
                if len(pred) != 1:
                    raise ValueError(
                        'AdvancedMathBench expects one prediction per row; '
                        'use dataset n for repeated rollouts instead of '
                        'num_return_sequences.')
                pred = pred[0]
            preds.append('' if pred is None else str(pred))

        total = len(preds)
        if total % n != 0:
            raise ValueError(f'{total} predictions cannot be split into '
                             f'{n} rollouts')
        real_size = total // n
        row_idx = [int(row['idx']) for row in test_set]
        expected_idx = [i % real_size for i in range(total)]
        if row_idx != expected_idx:
            raise ValueError(
                'AdvancedMathBench expects the dataset loader to repeat rows '
                'n times in cycle order (set n on the dataset config).')

        states = []
        for i, pred in enumerate(preds):
            steps = extract_steps(pred)
            states.append({
                'idx': row_idx[i],
                'steps': steps,
                'votes': [],
            })

        eligible = [i for i, state in enumerate(states) if state['steps']]
        judge_messages = []
        owners = []
        for i in eligible:
            state = states[i]
            row = test_set[i]
            proof = wrap_steps(state['steps'])
            messages = self._render_judge_messages(
                row['problem'], row.get('human_solution', 'None'), proof)
            judge_messages.extend([messages] * self.judge_repeats)
            owners.extend([i] * self.judge_repeats)

        outputs = {}
        if judge_messages:
            outputs = self._judge(judge_messages)

        judge_failed = 0
        for position, owner in enumerate(owners):
            try:
                raw = outputs[str(position)]['prediction']
            except (KeyError, TypeError):
                judge_failed += 1
                continue
            try:
                value = parse_first_error_step(raw,
                                               len(states[owner]['steps']))
            except ValueError:
                judge_failed += 1
                continue
            states[owner]['votes'].append(value)

        groups: Dict[int,
                     List[List[int]]] = {idx: []
                                         for idx in range(real_size)}
        domains = {}
        for i, row in enumerate(test_set):
            if row_idx[i] == i % real_size:
                domains.setdefault(int(row['idx']),
                                   row.get('domain', 'unknown'))
        for state in states:
            groups[state['idx']].append(state['votes'])

        problem_scores = [{
            key: value * 100
            for key, value in group_scores(groups[idx]).items()
        } for idx in range(real_size)]

        results = {}
        for domain in ['all'] + sorted(set(domains.values())):
            subset = [
                problem_scores[idx] for idx in range(real_size)
                if domain == 'all' or domains.get(idx) == domain
            ]
            if not subset:
                continue
            for key in SCORE_KEYS:
                value = sum(score[key] for score in subset) / len(subset)
                results[key if domain == 'all' else f'{domain}/{key}'] = value

        invalid_policy = sum(1 for pred, state in zip(preds, states)
                             if pred.strip() and not state['steps'])
        failed_policy = sum(1 for pred in preds if not pred.strip())
        results.update({
            'invalid_policy_samples': invalid_policy,
            'failed_policy_samples': failed_policy,
            'judge_failed_votes': judge_failed,
            'num_problems': real_size,
            'num_rollouts': total,
        })
        if judge_failed:
            logger.warning(
                f'AdvancedMathBench: {judge_failed} judge replies could not '
                'be parsed; the official runner marks such runs as partial.')
        results['details'] = [{
            'idx': idx,
            'domain': domains.get(idx, 'unknown'),
            **problem_scores[idx],
        } for idx in range(real_size)]
        return results


__all__ = [
    'AdvancedMathBenchDataset',
    'AdvancedMathBenchEvaluator',
    'extract_steps',
    'group_scores',
    'parse_first_error_step',
    'wrap_steps',
]
