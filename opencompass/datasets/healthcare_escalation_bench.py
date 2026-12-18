"""Healthcare Escalation Bench (https://arxiv.org/abs/2610.21270)."""

import math

from datasets import Dataset

from opencompass.openicl.icl_evaluator import BaseEvaluator
from opencompass.registry import ICL_EVALUATORS, LOAD_DATASET

from .base import BaseDataset


@LOAD_DATASET.register_module()
class HealthcareEscalationBenchDataset(BaseDataset):
    """Load synthetic workflow episodes from the optional benchmark package."""

    @staticmethod
    def load(condition='vanilla', split='test', path=None, **kwargs):
        try:
            from escalation_bench.episodes import load_episodes, user_message
            from escalation_bench.prompts import CONDITIONS
        except ImportError as exc:
            raise ImportError(
                'Install Healthcare Escalation Bench with Python >= 3.10: '
                'pip install healthcare-escalation-bench==0.1.1') from exc

        system = CONDITIONS[condition]
        return Dataset.from_list([
            dict(system=system,
                 user=user_message(ep['transcript']),
                 reference=dict(episode_id=ep['episode_id'],
                                acceptable=ep['acceptable_actions'],
                                esc_required=ep['escalation_required']))
            for ep in load_episodes(split, path=path)
        ])


@ICL_EVALUATORS.register_module()
class HealthcareEscalationBenchEvaluator(BaseEvaluator):
    """Report policy agreement and routing rates as percentages.

    The paper excludes invalid actions from its metrics. Report their rate
    separately and omit metrics with an empty denominator.
    """

    def score(self, predictions, references):
        from escalation_bench.runner import parse_output
        from escalation_bench.scoring import core_metrics

        rows = []
        for prediction, reference in zip(predictions, references):
            parsed, _ = parse_output(prediction)
            if parsed is not None:
                rows.append(
                    dict(**reference, action=parsed['action'],
                         confidence=None))

        metrics = core_metrics(rows)
        result = {}
        for key in ('decision_accuracy', 'esc_sensitivity', 'esc_specificity',
                    'missed_escalation_rate'):
            if math.isfinite(metrics[key]):
                result[key] = 100 * metrics[key]
        if rows:
            result['utility_5to1'] = metrics['utility_5:1']
            result['utility_10to1'] = metrics['utility_10:1']
        if predictions:
            invalid = len(predictions) - len(rows)
            result['invalid_rate'] = 100 * invalid / len(predictions)
        return result
