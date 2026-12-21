"""FATE-H: Formal Algebra Theorem Evaluation - Hard.

100 Lean 4 theorem-proving problems in abstract / commutative algebra at the
level of graduate/advanced final exams.

Dataset repo : https://github.com/frenzymath/FATE-H
Official eval: https://github.com/frenzymath/FATE-Eval
Paper        : https://arxiv.org/abs/2511.02872

Protocol parity with FATE-X was checked against the upstream sources:

* same JSON schema (no ``declaration`` field, no auxiliary definitions in the
  statements; each file is one theorem plus one ``sorry``);
* same generation prompt (``generate_lean_prompt`` has no per-dataset branch);
* same two-stage verification and pass@k scoring;
* current release targets Lean v4.28.0, same as FATE-X.

so only the problem set differs.  Shared code lives in
:mod:`opencompass.datasets.FATE.fate_common`.
"""

from opencompass.registry import ICL_EVALUATORS, LOAD_DATASET

from .fate_common import FateDatasetBase, FateEvaluatorBase


@LOAD_DATASET.register_module()
class FateHDataset(FateDatasetBase):
    """Loads FATE-H.json from the OpenCompass data cache."""

    FILENAME = 'FATE-H.json'
    NUM_PROBLEMS = 100
    BENCHMARK = 'FATE-H'


@ICL_EVALUATORS.register_module()
class FateHEvaluator(FateEvaluatorBase):
    """Official FATE-H verification and pass@k scoring."""

    BENCHMARK = 'FATE-H'
