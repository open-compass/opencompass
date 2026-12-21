import hashlib
import json

import pytest
from datasets import Dataset

from opencompass.datasets.FATE import (FateHDataset, FateHEvaluator,
                                       FateXEvaluator)
from opencompass.datasets.FATE.fate_common import (FateDatasetBase,
                                                   FateEvaluatorBase)

# sha256 of the official FATE prompt template (with the
# ``{formal_statement}`` placeholder), from FATE-Eval src/generate.py.
EXPECTED_PROMPT_SHA256 = (
    '0ede496123aec3b8c4deed923db97ea09bda3c393433eb3fb5c0dc2ca62506f4')

FORMAL_H = '''import Mathlib

/--
Prove that if $H$ is a subgroup of $G$ of index $n$, then there is a normal
subgroup $K$ of $G$ such that $K\\leq H$ and $[G:K]\\leq n!$
-/
theorem subgroup_normal_index_le_factorial {G : Type} [Group G] {n : ℕ}
    (hn : n ≠ 0) (H : Subgroup G) (hH : H.index = n) :
    ∃ K : Subgroup G, K.Normal ∧ K ≤ H ∧ K.index ≠ 0 ∧
      K.index ≤ n.factorial := by
  sorry'''


class FakeVerifier:

    def __init__(self, good_code):
        self.good_code = good_code
        self.calls = []

    def batch_verify(self, codes, timeout=300, max_workers=8):
        self.calls.extend(codes)
        out = []
        for code in codes:
            ok = code == self.good_code
            out.append({
                'pass': ok,
                'complete': ok,
                'system_errors': None,
                'is_timeout': False,
                'verify_time': 0.0,
            })
        return out


def _test_set(n=100):
    return Dataset.from_list([{
        'problem_id': str(i),
        'formal_statement': FORMAL_H,
        'informal_statement': 'Prove it.',
        'tag': 'Abstract Algebra',
        'lean_version': 'v4.28.0',
    } for i in range(1, n + 1)])


def test_prompt_is_shared_with_fatex():
    from mmengine.config import Config

    for name, key in (('fatex_100_gen.py', 'fatex_datasets'),
                      ('fateh_100_gen.py', 'fateh_datasets')):
        cfg = Config.fromfile(f'opencompass/configs/datasets/FATE/{name}')
        content = cfg[key][0]['infer_cfg']['prompt_template']['messages'][0][
            'content']
        assert hashlib.sha256(
            content.encode()).hexdigest() == EXPECTED_PROMPT_SHA256
        assert content.count('{formal_statement}') == 1


def test_evaluators_share_the_same_base():
    assert issubclass(FateHEvaluator, FateEvaluatorBase)
    assert issubclass(FateXEvaluator, FateEvaluatorBase)
    assert issubclass(FateHDataset, FateDatasetBase)


def test_config_prompt_is_inlined_and_official():
    from mmengine.config import Config

    from opencompass.openicl.icl_raw_prompt_template import RawPromptTemplate

    cfg = Config.fromfile(
        'opencompass/configs/datasets/FATE/fateh_100_gen.py')
    messages = cfg.fateh_datasets[0]['infer_cfg']['prompt_template'][
        'messages']
    content = messages[0]['content']
    assert not content.startswith('opencompass.')
    assert hashlib.sha256(
        content.encode()).hexdigest() == EXPECTED_PROMPT_SHA256

    rendered = RawPromptTemplate(messages=messages).generate_item(
        {'formal_statement': FORMAL_H})[0]['content']
    assert FORMAL_H in rendered
    assert '{formal_statement}' not in rendered


def test_config_wiring():
    from mmengine.config import Config

    cfg = Config.fromfile(
        'opencompass/configs/datasets/FATE/fateh_100_gen.py')
    ds = cfg.fateh_datasets[0]
    assert ds['abbr'] == 'fateh'
    assert ds['path'] == 'opencompass/FATE-H'
    assert ds['reader_cfg']['output_column'] == 'problem_id'
    assert ds['eval_cfg']['evaluator']['type'] is FateHEvaluator


def test_dataset_load(tmp_path):
    rows = [{
        'id': i,
        'formal_statement': FORMAL_H,
        'informal_statement': 'Prove it.',
        'source': 'FATE-H',
        'tag': ['Abstract Algebra', 'Group Theory'],
        'version': 'v4.28.0',
    } for i in range(1, 101)]
    with open(tmp_path / 'FATE-H.json', 'w', encoding='utf-8') as f:
        json.dump(rows, f)

    ds = FateHDataset.load(str(tmp_path))
    assert len(ds) == 100
    assert ds[0]['problem_id'] == '1'
    assert ds[0]['tag'] == 'Abstract Algebra,Group Theory'
    assert ds[0]['formal_statement'] == FORMAL_H


def test_score_counts_and_metric_names():
    good = '```lean4\n' + FORMAL_H.replace('sorry', 'inferInstance') + '\n```'
    bad = '```lean4\n' + FORMAL_H + '\n```'
    from opencompass.datasets.FATE.fate_lean import CodeUtil
    good_norm = CodeUtil.static_precheck(
        FORMAL_H.replace('sorry', 'inferInstance'), FORMAL_H)[2]

    ev = FateHEvaluator(verifier=FakeVerifier(good_norm))
    metrics = ev.score(
        predictions=[[good, bad] if i < 50 else [bad, bad]
                     for i in range(100)],
        references=[str(i) for i in range(1, 101)],
        test_set=_test_set(),
    )
    assert metrics['num_problems'] == 100
    assert metrics['samples_per_problem'] == 2
    assert metrics['pass@1'] == pytest.approx(25.0)
    assert metrics['pass@2'] == pytest.approx(50.0)


def test_requires_references():
    ev = FateHEvaluator(verifier=FakeVerifier(''))
    with pytest.raises(ValueError, match='FATE-H'):
        ev.score(predictions=[], references=None)
