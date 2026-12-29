"""Tests for SciBench answer scoring."""

import copy
import unittest
from pathlib import Path

from mmengine.config import Config

from opencompass.registry import ICL_EVALUATORS, TEXT_POSTPROCESSORS

CONFIG = (Path(__file__).resolve().parents[2] / 'opencompass' / 'configs' /
          'datasets' / 'scibench' / 'scibench_gen_2b21f3.py')

# Gold `answer_number` values from the official SciBench data and replies in
# the format the config's prompt asks for (three decimals, boxed).
CASES = [
    ('Therefore, the answer is \\boxed{50.700}.', '50.7', True),
    ('Therefore, the answer is \\boxed{-2.000}.', '−2', True),
    ('Therefore, the answer is \\boxed{89034.790}.', '89,034.79', True),
    ('Therefore, the answer is \\boxed{0.172}.', '0.17', True),
    ('Therefore, the answer is \\boxed{3.5 atm}.', '3.45', True),
    ('Therefore, the answer is \\boxed{0.190}.', '0.17', False),
    ('Therefore, the answer is \\boxed{None}.', '0.17', False),
]

# Unboxed replies in scientific notation: the exponent must survive
# extraction, so `1.2e-3` matches 0.0012 and never the bare exponent -3.
SCI_NOTATION_CASES = [
    ('The answer is 1.2e-3', '0.0012', True),
    ('The answer is 1.2e-3', '-3', False),
    ('The answer is 1.2E+5 Pa.', '1.2E+5', True),
    ('The answer is 1.2E+5 Pa.', '5', False),
    ('The answer is -2.5e-3 J.', '-0.0025', True),
    ('The answer is 6.02e23 molecules.', '6.022e23', True),
    ('Therefore, the answer is \\boxed{1.2e-3}.', '0.0012', True),
    ('The answer is 1,234.5 J', '1234.5', True),
]


def _run_configured_pipeline(dataset, cases):
    """Postprocess and score as the eval task does for this config."""
    eval_cfg = dataset['eval_cfg']
    kwargs = copy.deepcopy(eval_cfg['pred_postprocessor'])
    proc = kwargs.pop('type')
    if isinstance(proc, str):
        proc = TEXT_POSTPROCESSORS.get(proc)
    evaluator = ICL_EVALUATORS.build(eval_cfg['evaluator'])
    predictions = [proc(p, **kwargs) for p, _, _ in cases]
    references = [r for _, r, _ in cases]
    return evaluator.score(predictions, references)


class TestScibenchEvaluator(unittest.TestCase):

    def test_config_scores_with_relative_tolerance(self):
        cfg = Config.fromfile(str(CONFIG))
        for dataset in cfg['scibench_datasets']:
            result = _run_configured_pipeline(dataset, CASES)
            self.assertAlmostEqual(result['accuracy'], 500 / 7)
            self.assertEqual([d['correct'] for d in result['details']],
                             [c for _, _, c in CASES])

    def test_config_keeps_unboxed_scientific_notation(self):
        cfg = Config.fromfile(str(CONFIG))
        for dataset in cfg['scibench_datasets']:
            result = _run_configured_pipeline(dataset, SCI_NOTATION_CASES)
            self.assertEqual([d['correct'] for d in result['details']],
                             [c for _, _, c in SCI_NOTATION_CASES])


if __name__ == '__main__':
    unittest.main()
