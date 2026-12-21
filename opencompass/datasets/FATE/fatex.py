"""FATE-X: Formal Algebra Theorem Evaluation - Extra Hard.

100 Lean 4 theorem-proving problems in abstract / commutative algebra at
PhD qualifying exam level and beyond.

Dataset repo : https://github.com/frenzymath/FATE-X
Official eval: https://github.com/frenzymath/FATE-Eval
Paper        : https://arxiv.org/abs/2511.02872

The protocol (prompt, verification, pass@k) is shared with FATE-H and lives
in :mod:`opencompass.datasets.FATE.fate_common`.
"""

from opencompass.registry import ICL_EVALUATORS, LOAD_DATASET

from .fate_common import FateDatasetBase, FateEvaluatorBase


@LOAD_DATASET.register_module()
class FateXDataset(FateDatasetBase):
    """Loads FATE-X.json from the OpenCompass data cache."""

    FILENAME = 'FATE-X.json'
    NUM_PROBLEMS = 100
    BENCHMARK = 'FATE-X'


@ICL_EVALUATORS.register_module()
class FateXEvaluator(FateEvaluatorBase):
    """Official FATE-X verification and pass@k scoring."""

    BENCHMARK = 'FATE-X'
