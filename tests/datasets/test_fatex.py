import hashlib
import json
import os.path as osp

import pytest
from datasets import Dataset

from opencompass.datasets.FATE.fate_lean import (CodeUtil, LeanVerifier,
                                                 estimate_pass_at_k,
                                                 schedule_k_values)
from opencompass.datasets.FATE import FateXDataset, FateXEvaluator

# Verbatim from FATE-Eval src/generate.py::generate_lean_prompt.
# Built from explicit string literals so the trailing spaces (which the
# upstream f-string really contains) survive source formatting.
OFFICIAL_PROMPT_PREFIX = (
    'You are an expert in Lean 4 and Mathematics. Please finish the '
    'following proof in Lean4 code. \n'
    '        Do not change the original statement. Copy the final statement '
    'to prove exactly. \n'
    '        Please include the complete header (including imports and '
    'namespaces) so that your code can \n'
    '        pass the Lean4 compiler. Please solve the statement step by step '
    'and provide your complete \n'
    '        Lean4 code between ```lean4 and ``` after careful reasoning. \n'
    '    The statement for you to complete is: \n'
    '\n'
    '    ```lean4\n'
    '        {formal_statement}\n'
    '    ```')


def generate_lean_prompt(formal_statement: str) -> str:
    if not formal_statement:
        raise ValueError('Formal statement cannot be empty')
    return OFFICIAL_PROMPT_PREFIX.replace('{formal_statement}',
                                          formal_statement)


FORMAL = '''import Mathlib

namespace Problem1

/--
Let $R$ be a UFD. Prove that $R$ is a PID.
-/
theorem isPrincipalIdealRing_of_associated_or_associated {R : Type}
    [CommRing R] [IsDomain R] [UniqueFactorizationMonoid R] :
    IsPrincipalIdealRing R := by
  sorry

end Problem1'''

GOOD_CODE = FORMAL.replace('sorry', 'inferInstance')
# The evaluator hands the *normalized* code to Lean, so the fake verifier
# must key on that form as well.
GOOD_NORMALIZED = CodeUtil.static_precheck(GOOD_CODE, FORMAL)[2]


def _official_prompt(formal_statement):
    return generate_lean_prompt(formal_statement)


def _render(formal_statement):
    return OFFICIAL_PROMPT_PREFIX.replace('{formal_statement}',
                                          str(formal_statement))


class FakeVerifier:
    """Marks exactly ``good_code`` as solved, everything else as failed."""

    def __init__(self, good_code=GOOD_NORMALIZED, system_error=False):
        self.good_code = good_code
        self.system_error = system_error
        self.calls = []

    def batch_verify(self, codes, timeout=300, max_workers=8):
        self.calls.extend(codes)
        out = []
        for code in codes:
            ok = code == self.good_code and not self.system_error
            out.append({
                'pass': ok,
                'complete': ok,
                'system_errors': 'boom' if self.system_error else None,
                'is_timeout': False,
                'verify_time': 0.0,
            })
        return out


def _fenced(code):
    return 'some reasoning\n```lean4\n' + code + '\n```\n'


# ---------------------------------------------------------------------------
# Prompt fidelity
# ---------------------------------------------------------------------------


def test_prompt_matches_official_bytes():
    ours = _render(FORMAL)
    official = _official_prompt(FORMAL)
    assert ours == official
    # Guard against silent whitespace edits by formatters.
    assert hashlib.sha256(ours.encode()).hexdigest() == hashlib.sha256(
        official.encode()).hexdigest()
    # The upstream prompt really does have trailing spaces on these lines.
    assert 'Lean4 code. \n' in ours
    assert 'prove exactly. \n' in ours


def test_prompt_keeps_lean_braces():
    rendered = _render('theorem foo {R : Type} : R = R := by sorry')
    assert '{R : Type}' in rendered
    assert '{formal_statement}' not in rendered


# ---------------------------------------------------------------------------
# Code extraction / static precheck
# ---------------------------------------------------------------------------


def test_match_last_lean_code():
    text = ('reasoning\n```lean4\ntheorem a : True := trivial\n```\n'
            'more\n```lean\ntheorem b : True := trivial\n```\n'
            '```python\nprint(1)\n```\n')
    assert CodeUtil.match_last_lean_code(text) == \
        'theorem b : True := trivial'
    assert CodeUtil.match_last_lean_code('no code here') is None


def test_static_precheck_accepts_official_skeleton():
    ok, reason, normalized = CodeUtil.static_precheck(GOOD_CODE, FORMAL)
    assert ok, reason
    assert normalized.startswith('import Mathlib')


def test_official_precheck_only_matches_theorem_name():
    # Upstream `static_precheck` checks the *name* of the last theorem, not
    # its full statement.  Weakening the conclusion therefore passes the
    # string stage (Lean compilation is the semantic gate).
    tampered = FORMAL.replace('IsPrincipalIdealRing R := by',
                              'True := by').replace('sorry', 'trivial')
    ok, reason, _ = CodeUtil.static_precheck(tampered, FORMAL)
    assert ok, reason


def test_strict_statement_check_rejects_tampered_theorem():
    tampered = FORMAL.replace('IsPrincipalIdealRing R := by',
                              'True := by').replace('sorry', 'trivial')
    ok, reason = CodeUtil.strict_statement_check(tampered, FORMAL)
    assert not ok
    assert 'mismatch' in reason
    ok, _ = CodeUtil.strict_statement_check(GOOD_CODE, FORMAL)
    assert ok


def test_static_precheck_rejects_forbidden_keywords():
    code = 'axiom cheat : False\n' + GOOD_CODE
    ok, reason, _ = CodeUtil.static_precheck(code, FORMAL)
    assert not ok
    assert 'forbidden' in reason


def test_missing_premise_is_caught_only_by_strict_check():
    # Dropping a binder is not a `def`/`lemma`/`instance`, so the official
    # string stage does not notice it; the strict statement check does.
    code = GOOD_CODE.replace('[IsDomain R] ', '')
    assert CodeUtil.static_precheck(code, FORMAL)[0]
    assert not CodeUtil.strict_statement_check(code, FORMAL)[0]


def test_static_precheck_empty_inputs():
    assert CodeUtil.static_precheck('', FORMAL)[0] is False
    assert CodeUtil.static_precheck(GOOD_CODE, '')[0] is False


# ---------------------------------------------------------------------------
# Scoring
# ---------------------------------------------------------------------------


def _test_set(n=100):
    return Dataset.from_list([{
        'problem_id': str(i),
        'formal_statement': FORMAL,
        'informal_statement': 'Prove it.',
        'tag': 'Abstract Algebra',
        'lean_version': 'v4.28.0',
    } for i in range(1, n + 1)])


def _score(predictions, n=100, verifier=None):
    evaluator = FateXEvaluator(verifier=verifier or FakeVerifier())
    return evaluator.score(predictions=list(predictions),
                           references=[str(i) for i in range(1, n + 1)],
                           test_set=_test_set(n))


def test_score_all_correct_single_sample():
    metrics = _score([_fenced(GOOD_CODE)] * 100)
    assert metrics['num_problems'] == 100
    assert metrics['samples_per_problem'] == 1
    assert metrics['pass@1'] == pytest.approx(100.0)


def test_score_half_correct_two_samples():
    good = _fenced(GOOD_CODE)
    bad = _fenced(FORMAL)  # still has sorry -> verifier says fail
    # 50 problems solve 1 of 2 samples, 50 solve none.
    # pass@1 = 25%, pass@2 = 50% (every first-half problem has a hit).
    predictions = [
        [good, bad] if i < 50 else [bad, bad] for i in range(100)
    ]
    metrics = _score(predictions)
    assert metrics['samples_per_problem'] == 2
    assert metrics['pass@1'] == pytest.approx(25.0)
    assert metrics['pass@2'] == pytest.approx(50.0)


def test_score_counts_system_errors_as_failure():
    metrics = _score([_fenced(GOOD_CODE)] * 100,
                     verifier=FakeVerifier(system_error=True))
    assert metrics['pass@1'] == pytest.approx(0.0)


def test_score_missing_code_block_is_failure():
    metrics = _score(['no lean block at all'] * 100)
    assert metrics['pass@1'] == pytest.approx(0.0)


def test_score_requires_references():
    evaluator = FateXEvaluator(verifier=FakeVerifier())
    with pytest.raises(ValueError):
        evaluator.score(predictions=[], references=None)


def test_estimate_pass_at_k_matches_binomial():
    # 1 - C(4-2, 2)/C(4, 2) = 1 - 1/6
    assert estimate_pass_at_k(4, 2, 2) == pytest.approx(5 / 6)
    assert estimate_pass_at_k(4, 0, 2) == pytest.approx(0.0)
    assert estimate_pass_at_k(4, 4, 4) == pytest.approx(1.0)
    assert estimate_pass_at_k(4, 1, 5) == pytest.approx(0.0)


def test_schedule_k_values():
    assert schedule_k_values(64) == [1, 2, 4, 8, 16, 32, 64]
    assert schedule_k_values(10) == [1, 2, 4, 8, 10]
    assert schedule_k_values(0) == []


def test_sorry_detection_across_lean_versions():
    # Lean <= 4.19: single quotes; Lean 4.28: backticks + kind=hasSorry.
    messages = [
        {
            'severity': 'warning',
            'kind': 'hasSorry',
            'data': 'declaration uses `sorry`'
        },
        {
            'severity': 'warning',
            'data': "declaration uses 'sorry'"
        },
        {
            'severity': 'sorry',
            'data': ''
        },
        {
            'severity': 'warning',
            'data': 'unused variable `x`'
        },
        {
            'severity': 'error',
            'data': 'unknown identifier'
        },
    ]
    errors, sorries, warnings = LeanVerifier._classify_messages(messages)
    assert len(errors) == 1
    assert len(sorries) == 3
    assert len(warnings) == 1


# ---------------------------------------------------------------------------
# Dataset loading
# ---------------------------------------------------------------------------


def test_dataset_load(tmp_path):
    rows = [{
        'id': i,
        'formal_statement': FORMAL,
        'informal_statement': 'Prove it.',
        'source': 'FATE-X',
        'tag': ['Abstract Algebra', 'Ring Theory'],
        'declaration': [],
        'version': 'v4.28.0',
    } for i in range(1, 101)]
    with open(tmp_path / 'FATE-X.json', 'w', encoding='utf-8') as f:
        json.dump(rows, f)

    ds = FateXDataset.load(str(tmp_path))
    assert len(ds) == 100
    assert ds[0]['problem_id'] == '1'
    assert ds[0]['tag'] == 'Abstract Algebra,Ring Theory'
    assert ds[0]['formal_statement'] == FORMAL


@pytest.mark.skipif(not osp.isdir(
    osp.join(osp.expanduser('~'), '.cache/opencompass/data/fatex')),
                    reason='FATE-X data not downloaded')
def test_real_data_optional():
    path = osp.join(osp.expanduser('~'),
                    '.cache/opencompass/data/fatex/FATE-X.json')
    if not osp.exists(path):
        pytest.skip('real FATE-X data not present')
    ds = FateXDataset.load(path)
    assert len(ds) == 100


def test_config_prompt_is_inlined_and_official():
    """Regression: the run config must carry the prompt text, not its name.

    A validation run sent the literal string
    "opencompass.datasets.FATE.FATEX_PROMPT_TEMPLATE" to the model because the
    config generator serialized the imported name.  The config therefore
    inlines the template and must stay byte-identical to the package constant.
    """
    from mmengine.config import Config

    from opencompass.openicl.icl_raw_prompt_template import RawPromptTemplate

    cfg = Config.fromfile(
        'opencompass/configs/datasets/FATE/fatex_100_gen.py')
    messages = cfg.fatex_datasets[0]['infer_cfg']['prompt_template'][
        'messages']
    content = messages[0]['content']
    assert not content.startswith('opencompass.')
    assert content == OFFICIAL_PROMPT_PREFIX

    rendered = RawPromptTemplate(messages=messages).generate_item(
        {'formal_statement': FORMAL})[0]['content']
    assert rendered == generate_lean_prompt(FORMAL)
    assert FORMAL in rendered
