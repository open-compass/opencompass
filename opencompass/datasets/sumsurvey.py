import copy
import json
import os.path as osp
import re
from statistics import mean
from typing import Any, Dict, List, Optional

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
from opencompass.utils.prediction import load_predictions

from .base import BaseDataset

logger = get_logger()

NUM_SAMPLES = 1888
SUMSURVEY_PROMPT = ('Please summarize the following contents with no more '
                    'than 256 words: ')

NO_ISSUE_RE = re.compile(
    r'^\s*(none|n/?a|no\s+(substantive\s+|direct\s+|factual\s+|clear\s+)?'
    r'(contradiction|conflict|issue|omission|drift))',
    re.I,
)
SUBSCORES = ('kp_recall', 'scope_method_recall', 'finding_conclusion_recall',
             'consistency_score', 'substantive_verified', 'discourse_score')
COUNTS = ('contradictions', 'nuance_drifts', 'compatible_extra')


def build_judge_input(reference: str, candidate: str) -> str:
    return json.dumps(
        {
            'author_abstract': reference,
            'candidate_summary': candidate
        },
        ensure_ascii=False)


@LOAD_DATASET.register_module()
class SumSurveyDataset(BaseDataset):

    @staticmethod
    def load(path: str = 'opencompass/sumsurvey') -> Dataset:
        path = get_data_path(path)
        if osp.isdir(path):
            path = osp.join(path, 'sumsurvey.jsonl')
        samples = []
        with open(path, 'r', encoding='utf-8') as f:
            for line in f:
                if not line.strip():
                    continue
                row = json.loads(line)
                samples.append({
                    'id':
                    row['id'],
                    'messages': [{
                        'role': 'user',
                        'content': SUMSURVEY_PROMPT + row['prompt'],
                    }],
                    'reference':
                    row['reference'],
                })
        if len(samples) != NUM_SAMPLES:
            logger.warning(f'SumSurvey: expected {NUM_SAMPLES} rows, got '
                           f'{len(samples)}.')
        return Dataset.from_list(samples)


def strip_fences(text: str) -> str:
    text = (text or '').strip()
    if text.startswith('```'):
        lines = text.splitlines()[1:]
        if lines and lines[-1].strip() == '```':
            lines.pop()
        text = '\n'.join(lines).strip()
    if not text.startswith('{'):
        m = re.search(r'\{.*\}', text, re.S)
        if m:
            text = m.group(0)
    return text


def length_factor(words: int, budget: int = 256) -> float:
    if words <= budget:
        return 1.0
    return max(0.60, round(budget / float(words), 6))


def _clean_str_list(items: Any) -> List[str]:
    if not isinstance(items, list):
        return []
    out: List[str] = []
    for x in items:
        s = str(
            x.get('claim') or x.get('issue') or x if isinstance(x, dict) else x
        ).strip()
        if s and not NO_ISSUE_RE.search(s):
            out.append(s)
    return out


def parse_scheme_b(text: str,
                   words: int,
                   word_budget: int = 256) -> Dict[str, Any]:
    """Score one judge reply; raises if the reply is unusable."""
    d = json.loads(strip_fences(text))
    kps = d['reference_keypoints']
    if not isinstance(kps, list) or not (1 <= len(kps) <= 16):
        raise ValueError('reference_keypoints count out of 1..16: '
                         f'{type(kps).__name__}')

    status_map = {'covered': 1.0, 'partial': 0.5, 'missing': 0.0}
    total_w = earned_w = sm_w = sm_e = fc_w = fc_e = 0.0
    for kp in kps:
        imp = int(kp.get('importance', 1))
        if imp not in (1, 2):
            imp = 1
        st = str(kp.get('status', '')).lower().strip()
        if st not in status_map:
            raise ValueError(f'invalid keypoint status: {st!r}')
        role = kp.get('role', 'finding_conclusion')
        val = status_map[st] * imp
        total_w += imp
        earned_w += val
        if role == 'scope_method':
            sm_w += imp
            sm_e += val
        else:
            fc_w += imp
            fc_e += val

    kp_recall = (earned_w / total_w * 100.0) if total_w > 0 else 0.0
    sm_recall = (sm_e / sm_w * 100.0) if sm_w > 0 else kp_recall
    fc_recall = (fc_e / fc_w * 100.0) if fc_w > 0 else kp_recall

    ca = d['claim_audit']
    contradictions = _clean_str_list(ca.get('contradictions'))
    nuance_drifts = _clean_str_list(ca.get('nuance_drifts'))
    n_contra = len(contradictions)
    n_drift = len(nuance_drifts)
    n_extra = max(0, int(ca.get('compatible_paper_details_count', 0)))

    fidelity_multiplier = max(0.20, 1.0 - 0.22 * n_contra - 0.07 * n_drift)
    consistency_score = fidelity_multiplier * 100.0

    dc = d['discourse_checks']
    fb = int(dc['focus_balance'])
    sp = int(dc['specificity'])
    ap = int(dc['abstract_prose'])
    for x in (fb, sp, ap):
        if not 0 <= x <= 3:
            raise ValueError(f'discourse_checks value out of 0..3: {x}')
    discourse_score = (fb + sp + ap) / 9.0 * 100.0

    substantive_verified = kp_recall * fidelity_multiplier
    raw = 0.70 * substantive_verified + 0.30 * discourse_score
    lf = length_factor(words, word_budget)
    return {
        'score_B': round(raw * lf, 4),
        'raw_score_B': round(raw, 4),
        'length_factor': lf,
        'subscores': {
            'kp_recall': round(kp_recall, 2),
            'scope_method_recall': round(sm_recall, 2),
            'finding_conclusion_recall': round(fc_recall, 2),
            'consistency_score': round(consistency_score, 2),
            'substantive_verified': round(substantive_verified, 2),
            'discourse_score': round(discourse_score, 2),
        },
        'discourse_checks': {
            'focus_balance': fb,
            'specificity': sp,
            'abstract_prose': ap
        },
        'counts': {
            'keypoints': len(kps),
            'contradictions': n_contra,
            'nuance_drifts': n_drift,
            'compatible_extra': n_extra,
        },
        'reference_keypoints': kps,
        'contradictions': contradictions[:6],
        'nuance_drifts': nuance_drifts[:6],
        'rationale': str(d.get('rationale', '')),
    }


def parse_judge_output(text: Optional[str],
                       words: int,
                       word_budget: int = 256) -> Optional[Dict[str, Any]]:
    """Return the Scheme B record, or None when the reply must be
    re-judged."""
    if not isinstance(text, str):
        return None
    try:
        return parse_scheme_b(text, words, word_budget)
    except Exception:
        return None


def aggregate_scores(statuses: List[str], records: List[Optional[Dict]],
                     words: List[int], word_budget: int) -> Dict[str, float]:
    scored = [(r, w) for status, r, w in zip(statuses, records, words)
              if status == 'succeeded']
    n = len(statuses)
    nan = float('nan')

    def _mean(values):
        values = list(values)
        return round(mean(values), 4) if values else nan

    results = {
        'score': _mean(r['score_B'] for r, _ in scored),
        'raw_score': _mean(r['raw_score_B'] for r, _ in scored),
    }
    for key in SUBSCORES:
        results[key] = _mean(r['subscores'][key] for r, _ in scored)
    for key in COUNTS:
        results[f'mean_{key}'] = _mean(r['counts'][key] for r, _ in scored)
    results.update({
        'mean_words':
        round(mean(w for _, w in scored), 2) if scored else nan,
        'over_budget_words':
        sum(1 for _, w in scored if w > word_budget),
        # not part of Scheme B: failed samples counted as 0
        'score_failures_as_zero':
        sum(r['score_B'] for r, _ in scored) / n if n else nan,
        'scored_ratio':
        round(len(scored) / n, 6) if n else nan,
        'num_scored':
        len(scored),
        'source_failed':
        statuses.count('source_failed'),
        'judge_failed':
        statuses.count('judge_failed'),
    })
    return results


@ICL_EVALUATORS.register_module()
class SumSurveyEvaluator(GenericLLMEvaluator):

    def __init__(self,
                 prompt_template: ConfigDict,
                 judge_cfg: ConfigDict,
                 word_budget: int = 256,
                 max_attempts: int = 4,
                 pred_postprocessor: Optional[ConfigDict] = None) -> None:
        BaseEvaluator.__init__(self, pred_postprocessor=pred_postprocessor)
        self.prompt_template = ICL_PROMPT_TEMPLATES.build(prompt_template)
        self.judge_cfg = judge_cfg
        self.judge_pred_postprocessor = (judge_cfg
                                         or {}).get('pred_postprocessor', None)
        self.word_budget = word_budget
        self.max_attempts = max_attempts

    def _judge(self, judge_inputs: List[str], name: str) -> Dict:
        output_path = (f'{self._out_dir}_replica{self.dataset_replica_idx}'
                       f'_{name}.json')
        if not osp.exists(output_path):
            logger.info(f'SumSurvey judge details will be saved at: '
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
        assert test_set is not None, 'SumSurveyEvaluator needs test_set'
        assert len(predictions) == len(test_set), \
            'predictions and test_set must have the same length'
        predictions = ['' if p is None else str(p) for p in predictions]
        refs = test_set['reference']
        words = [len(p.split()) for p in predictions]

        statuses = [
            'judge_failed' if p.strip() else 'source_failed'
            for p in predictions
        ]
        records = [None] * len(predictions)
        outputs = [None] * len(predictions)
        attempts = [0] * len(predictions)
        pending = [i for i, s in enumerate(statuses) if s == 'judge_failed']
        for attempt in range(self.max_attempts):
            if not pending:
                break
            name = 'judge' if attempt == 0 else f'judge_retry{attempt}'
            judged = self._judge(
                [build_judge_input(refs[i], predictions[i]) for i in pending],
                name)
            still_pending = []
            for j, i in enumerate(pending):
                outputs[i] = judged[str(j)]['prediction']
                attempts[i] = attempt + 1
                records[i] = parse_judge_output(outputs[i], words[i],
                                                self.word_budget)
                if records[i] is None:
                    still_pending.append(i)
                else:
                    statuses[i] = 'succeeded'
            pending = still_pending

        results = aggregate_scores(statuses, records, words, self.word_budget)

        details = []
        for i, row in enumerate(test_set):
            details.append({
                'id': row['id'],
                'status': statuses[i],
                'candidate_words': words[i],
                **(records[i] or {}),
                'candidate': predictions[i],
                'judge_output': outputs[i],
                'judge_attempts': attempts[i],
            })
        results['details'] = details
        return results


__all__ = [
    'SUMSURVEY_PROMPT',
    'SumSurveyDataset',
    'SumSurveyEvaluator',
    'aggregate_scores',
    'build_judge_input',
    'length_factor',
    'parse_judge_output',
    'parse_scheme_b',
]
