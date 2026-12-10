import hashlib
import json
from unittest.mock import patch

import pytest
from datasets import Dataset
from mmengine.config import Config

from opencompass.datasets.imo_proofbench_internal import (
    IMOProofBenchInternalDataset, IMOProofBenchInternalEvaluator,
    extract_steps, fuse_votes, parse_vote, wrap_steps)
from opencompass.openicl.icl_raw_prompt_template import RawPromptTemplate

CONFIG_PATH = ('opencompass/configs/datasets/IMO_ProofBench_Internal/'
               'imo_proofbench_internal_gen.py')
# sha256 of the pinned verifier prompt used by the internal protocol.
OFFICIAL_VERIFIER_SHA256 = (
    '5f2c0161bf897928070bcda25026dc306a604403cce7207c5093b9b6817c4f5e')

ROW = {
    'problem_id': 'PB-Basic-001',
    'problem': 'PROBLEM TEXT',
    'solution': 'REFERENCE SOLUTION',
    'evaluation_criteria': 'CRITERIA',
    'answer': 'ANSWER',
    'category': 'Algebra',
    'level': 'IMO-easy',
    'source': 'IMO 2019, P1',
}


def _sha256(text):
    return hashlib.sha256(text.encode()).hexdigest()


def test_loader_resolves_path_with_get_data_path(tmp_path):
    (tmp_path / 'imo_proofbench_num60.jsonl').write_text(
        json.dumps(ROW) + '\n', encoding='utf-8')
    with patch('opencompass.datasets.imo_proofbench_internal.get_data_path',
               return_value=str(tmp_path)) as mocked:
        ds = IMOProofBenchInternalDataset.load(
            'opencompass/IMO-ProofBench-Internal')
    mocked.assert_called_once_with('opencompass/IMO-ProofBench-Internal')
    assert ds[0]['problem'] == 'PROBLEM TEXT'
    assert ds[0]['solution'] == 'REFERENCE SOLUTION'
    assert ds[0]['evaluation_criteria'] == 'CRITERIA'
    assert ds[0]['split'] == 'Basic'


def test_extract_and_wrap_steps_match_protocol():
    assert extract_steps('a\n\nb\n\n') == ['a', 'b']
    assert wrap_steps('a\n\nb') == '<step0>\n\na\n\n</step0>\n\n' \
                                   '<step1>\n\nb\n\n</step1>'
    # a proof with no blank lines is one block, never empty
    assert wrap_steps('single line') == '<step0>\n\nsingle line\n\n</step0>'
    assert wrap_steps('') == '<step0>\n\n\n\n</step0>'


def test_parse_vote_reads_first_error_step():
    assert parse_vote(
        '<assessment>ok</assessment><errors></errors>'
        '<first_error_step>-1</first_error_step>') is True
    assert parse_vote(
        '<assessment>bad</assessment><errors>1. x</errors>'
        '<first_error_step>2</first_error_step>') is False
    # unparsable -> None
    assert parse_vote('no tags') is None
    assert parse_vote('<first_error_step>abc</first_error_step>') is None
    assert parse_vote(None) is None
    assert parse_vote('') is None
    # tags are located even when other text precedes them
    assert parse_vote('analysis ...\n'
                      '<first_error_step>-1</first_error_step>') is True


def test_fuse_votes_rule():
    # any incorrect vote fails the proof
    assert fuse_votes([True, False, None, None]) is False
    assert fuse_votes([False, None, None, None]) is False
    # none does not count, one correct is enough
    assert fuse_votes([True, None, None, None]) is True
    assert fuse_votes([True, True, None, None]) is True
    # all none also fails
    assert fuse_votes([None, None, None, None]) is False


def _evaluator(tmp_path, num_judges=4):
    evaluator = IMOProofBenchInternalEvaluator(
        prompt_template=dict(type=RawPromptTemplate,
                             messages=[dict(role='user',
                                            content='{problem}')]),
        judge_cfg=dict(type='unused'),
        num_judges=num_judges,
    )
    evaluator._out_dir = str(tmp_path / 'imo_proofbench_internal')
    return evaluator


def _test_set():
    rows = []
    for i in range(3):
        row = dict(ROW)
        row['problem_id'] = f'PB-Basic-00{i + 1}'
        row['problem'] = f'PROBLEM{i}'
        row['split'] = 'Basic'
        rows.append(row)
    return Dataset.from_list(rows)


def _ok(step=-1):
    return ('<assessment>ok</assessment><errors></errors>'
            f'<first_error_step>{step}</first_error_step>')


def test_evaluator_judges_each_prediction_four_times(tmp_path):
    entries = []

    def fake_judge(self, judge_entries, name):
        entries.extend(judge_entries)
        return {
            str(j): {
                'prediction': _ok()
            }
            for j in range(len(judge_entries))
        }

    evaluator = _evaluator(tmp_path)
    with patch.object(IMOProofBenchInternalEvaluator, '_judge', fake_judge):
        result = evaluator.score(['proof 0', 'proof 1', 'proof 2'],
                                 test_set=_test_set())

    assert len(entries) == 3 * 4
    assert entries[0]['problem'] == 'PROBLEM0'
    assert entries[0]['human_solution'] == 'REFERENCE SOLUTION'
    assert entries[0]['evaluation_criteria'] == 'CRITERIA'
    assert entries[0]['solution'] == '<step0>\n\nproof 0\n\n</step0>'
    assert result['accuracy'] == pytest.approx(100.0)
    assert [d['judge_votes'] for d in result['details']] == [
        ['correct'] * 4
    ] * 3


def test_evaluator_one_incorrect_vote_fails_the_proof(tmp_path):
    def fake_judge(self, judge_entries, name):
        # prediction 0: one wrong vote -> fail
        # prediction 1: one correct vote, three unparsable -> pass
        # prediction 2: all unparsable -> fail
        replies = [
            _ok(), _ok(-1), _ok(3), _ok(),
            _ok(), 'garbage', 'garbage', 'garbage',
            'garbage', 'garbage', 'garbage', 'garbage',
        ]
        return {str(j): {'prediction': reply}
                for j, reply in enumerate(replies)}

    evaluator = _evaluator(tmp_path)
    with patch.object(IMOProofBenchInternalEvaluator, '_judge', fake_judge):
        result = evaluator.score(['p0', 'p1', 'p2'], test_set=_test_set())

    assert result['accuracy'] == pytest.approx(100.0 / 3)
    assert [d['correct'] for d in result['details']] == [False, True, False]
    assert result['details'][0]['judge_votes'] == [
        'correct', 'correct', 'incorrect', 'correct'
    ]
    assert result['details'][1]['judge_votes'] == [
        'correct', 'none', 'none', 'none'
    ]
    assert result['details'][2]['judge_votes'] == ['none'] * 4


def test_config_matches_official_prompt_and_uses_n_one():
    dataset, = Config.fromfile(CONFIG_PATH).imo_proofbench_internal_datasets
    assert dataset.type is IMOProofBenchInternalDataset
    assert dataset.path == 'opencompass/IMO-ProofBench-Internal'
    assert dataset.n == 1
    infer = dataset.infer_cfg.prompt_template.messages
    assert infer == [dict(role='user', content='{problem}')]
    evaluator = dataset.eval_cfg.evaluator
    assert evaluator.type is IMOProofBenchInternalEvaluator
    assert evaluator.num_judges == 4
    judge, = evaluator.prompt_template.messages
    assert judge.role == 'user'
    # judge prompt is byte-identical to the pinned verifier prompt
    assert _sha256(judge.content) == OFFICIAL_VERIFIER_SHA256
    for placeholder in ('{problem}', '{human_solution}',
                        '{evaluation_criteria}', '{solution}'):
        assert placeholder in judge.content
