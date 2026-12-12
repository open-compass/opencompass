"""Tests for SciBench answer scoring."""

import unittest
from pathlib import Path

from mmengine.config import Config

from opencompass.datasets import scibench_postprocess
from opencompass.registry import ICL_EVALUATORS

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


class TestScibenchEvaluator(unittest.TestCase):

    def test_config_scores_with_relative_tolerance(self):
        cfg = Config.fromfile(str(CONFIG))
        for dataset in cfg['scibench_datasets']:
            evaluator = ICL_EVALUATORS.build(dataset['eval_cfg']['evaluator'])
            predictions = [scibench_postprocess(p) for p, _, _ in CASES]
            references = [r for _, r, _ in CASES]
            result = evaluator.score(predictions, references)
            self.assertAlmostEqual(result['accuracy'], 500 / 7)
            self.assertEqual([d['correct'] for d in result['details']],
                             [c for _, _, c in CASES])


if __name__ == '__main__':
    unittest.main()
