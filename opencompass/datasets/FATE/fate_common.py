"""Shared implementation for the FATE benchmark series (FATE-H / FATE-X).

The FATE benchmarks differ only in their problem sets: same whole-proof
generation prompt, same two-stage verification, same pass@k scoring, same
Lean toolchain pin.  Everything protocol-related therefore lives here and the
per-benchmark modules are thin subclasses.

Official sources:

* eval code : https://github.com/frenzymath/FATE-Eval
* paper     : https://arxiv.org/abs/2511.02872
* FATE-X    : https://github.com/frenzymath/FATE-X  (100 problems)
* FATE-H    : https://github.com/frenzymath/FATE-H  (100 problems)
"""

import json
import os
import os.path as osp
from collections import OrderedDict
from typing import Any, Dict, List, Optional

from datasets import Dataset

from opencompass.openicl.icl_evaluator import BaseEvaluator
from opencompass.utils import get_data_path
from opencompass.utils.logging import get_logger

from ..base import BaseDataset
from .fate_lean import (CodeUtil, LeanVerifier, code_fingerprint,
                        estimate_pass_at_k, schedule_k_values)

logger = get_logger(__name__)


class FateDatasetBase(BaseDataset):
    """Loads ``<benchmark>.json`` from the OpenCompass data cache.

    Subclasses set ``FILENAME``, ``NUM_PROBLEMS`` and ``BENCHMARK``.
    """

    FILENAME = ''
    NUM_PROBLEMS = 100
    BENCHMARK = 'FATE'

    @classmethod
    def load(cls, path: str = 'opencompass/FATE') -> Dataset:
        path = get_data_path(path)
        if osp.isdir(path):
            path = osp.join(path, cls.FILENAME)
        with open(path, encoding='utf-8') as f:
            rows = json.load(f)
        if len(rows) != cls.NUM_PROBLEMS:
            logger.warning(f'{cls.BENCHMARK}: expected '
                           f'{cls.NUM_PROBLEMS} problems, got {len(rows)}.')

        samples = []
        for row in rows:
            samples.append({
                'problem_id':
                str(row['id']),
                'formal_statement':
                row['formal_statement'],
                'informal_statement':
                row.get('informal_statement', ''),
                'tag':
                ','.join(row.get('tag') or []),
                'lean_version':
                row.get('version', ''),
            })
        return Dataset.from_list(samples)


class FateEvaluatorBase(BaseEvaluator):
    """Official FATE verification and pass@k scoring.

    Args:
        timeout (int): per-attempt Lean timeout in seconds (official: 300).
        max_workers (int): concurrent Lean processes.
        lean_home (str, optional): shared Lean asset root; defaults to
            ``$COMPASS_DATA_CACHE/Lean``.
        workspace (str, optional): built Mathlib lake workspace.
        lean_path (str, optional): explicit LEAN_PATH for the workspace.
        verifier: injection point for tests; must expose ``batch_verify``.
        strict_statement (bool): additionally require the full theorem
            statement to match.  Off by default to stay identical to the
            official name-only precheck.
    """

    BENCHMARK = 'FATE'

    def __init__(self,
                 timeout: Optional[int] = None,
                 max_workers: Optional[int] = None,
                 lean_home: Optional[str] = None,
                 workspace: Optional[str] = None,
                 lean_path: Optional[str] = None,
                 verifier=None,
                 strict_statement: bool = False,
                 **kwargs):
        super().__init__(**kwargs)
        self.strict_statement = strict_statement
        self.timeout = int(timeout if timeout is not None else os.environ.
                           get('FATE_LEAN_TIMEOUT', 300))
        self.max_workers = int(max_workers if max_workers is not None else os.
                               environ.get('FATE_LEAN_WORKERS', 8))
        self._lean_home = lean_home
        self._workspace = workspace
        self._lean_path = lean_path
        self._verifier = verifier
        self._verifier_cache: Dict[Any, Any] = {}

    @property
    def verifier(self) -> LeanVerifier:
        if self._verifier is None:
            if 'default' not in self._verifier_cache:
                self._verifier_cache['default'] = LeanVerifier(
                    lean_home=self._lean_home,
                    workspace=self._workspace,
                    lean_path=self._lean_path)
            return self._verifier_cache['default']
        return self._verifier

    @staticmethod
    def _to_attempts(prediction) -> List[str]:
        if isinstance(prediction, (list, tuple)):
            return list(prediction)
        return [prediction]

    def score(self, predictions, references, test_set=None) -> Dict[str, Any]:
        if references is None:
            raise ValueError(f'{self.BENCHMARK} evaluator requires references '
                             '(problem_id); set output_column="problem_id".')

        formal_by_id = {}
        if test_set is not None:
            for row in test_set:
                formal_by_id[str(row['problem_id'])] = row['formal_statement']

        groups: 'OrderedDict[str, List[str]]' = OrderedDict()
        for ref, pred in zip(references, predictions):
            pid = str(ref)
            groups.setdefault(pid, []).extend(self._to_attempts(pred))

        # Stage 1 -- static precheck, identical rules to the official code.
        candidates: List[str] = []
        meta: List[Dict[str, Any]] = []
        for pid, attempts in groups.items():
            formal = formal_by_id.get(pid, '')
            for output in attempts:
                code = CodeUtil.match_last_lean_code(output or '')
                ok, reason, normalized = CodeUtil.static_precheck(code, formal)
                if ok and self.strict_statement:
                    ok, extra_reason = CodeUtil.strict_statement_check(
                        normalized, formal)
                    if not ok:
                        reason = extra_reason
                meta.append({
                    'problem_id': pid,
                    'code': code,
                    'normalized': normalized,
                    'precheck_ok': ok,
                    'precheck_reason': reason,
                })
                candidates.append(normalized if ok else '')

        # Stage 2 -- Lean kernel; identical codes are verified once.
        uniq: Dict[str, str] = {}
        for entry, code in zip(meta, candidates):
            if entry['precheck_ok']:
                uniq.setdefault(code_fingerprint(code), code)
        fingerprints = list(uniq)
        verify_results = (self.verifier.batch_verify(
            [uniq[fp] for fp in fingerprints],
            timeout=self.timeout,
            max_workers=self.max_workers) if fingerprints else [])
        result_by_fp = dict(zip(fingerprints, verify_results))

        # Stage 3 -- per-problem correctness counts.
        totals: List[int] = []
        correct: List[int] = []
        per_problem: Dict[str, Dict[str, int]] = OrderedDict()
        for entry in meta:
            pid = entry['problem_id']
            stats = per_problem.setdefault(pid, {'n': 0, 'c': 0})
            stats['n'] += 1
            if not entry['precheck_ok']:
                continue
            vr = result_by_fp[code_fingerprint(entry['normalized'])]
            # Official definition: pass_ AND complete AND no system_errors.
            if (vr['pass'] and vr['complete'] and not vr.get('system_errors')):
                stats['c'] += 1

        for stats in per_problem.values():
            totals.append(stats['n'])
            correct.append(stats['c'])

        n = min(totals) if totals else 0
        metrics: Dict[str, Any] = {
            'num_problems': len(per_problem),
            'samples_per_problem': n,
        }
        if n > 0:
            for k in schedule_k_values(n):
                values = [
                    estimate_pass_at_k(t, c, k)
                    for t, c in zip(totals, correct)
                ]
                metrics[f'pass@{k}'] = 100.0 * sum(values) / len(values)
        return metrics
