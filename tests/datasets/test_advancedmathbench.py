import hashlib
import json
from unittest.mock import patch

import pytest
from datasets import Dataset
from mmengine.config import Config

from opencompass.datasets.advancedmathbench import (
    AdvancedMathBenchDataset, AdvancedMathBenchEvaluator, extract_steps,
    group_scores, parse_first_error_step, wrap_steps)
from opencompass.openicl.icl_raw_prompt_template import RawPromptTemplate

CONFIG_PATH = ('opencompass/configs/datasets/AdvancedMathBench/'
               'advancedmathbench_proverbench_gen.py')

OFFICIAL_POLICY_SHA256 = (
    '8084e1f2063f38bb480fd27cdb069e2b3bfa650eca3c2c088f2c42d8fa50165f')
OFFICIAL_JUDGE_SHA256 = (
    'ab7ca1cd4d8719ad3313ef32caaf8a05d778cce7e218e13be7c0f7b9a817f4f4')

UGD_ROW = {
    'problem': 'PROBLEM UGD',
    'solution': 'REFERENCE UGD',
    'answer': '42',
    'subject': 'Advanced Algebra',
    'source': 'PKU',
    'type': 'Proof',
    'domain': 'ugd',
}
QE_ROW = {
    'problem': 'PROBLEM QE',
    'answer': '',
    'solutions': ['REFERENCE LIST'],
    'subject': 'Graph Theory',
    'source': 'book',
    'domain': 'qe',
}


def _sha256(text):
    return hashlib.sha256(text.encode()).hexdigest()


def _write_dataset(root, rows):
    path = root / 'mathproofbench_proverbench_num245_0928rc1.jsonl'
    path.write_text('\n'.join(json.dumps(row) for row in rows) + '\n',
                    encoding='utf-8')
    return path


def test_loader_reads_both_row_schemas(tmp_path):
    path = _write_dataset(tmp_path, [UGD_ROW, QE_ROW])
    with patch('opencompass.datasets.advancedmathbench.get_data_path',
               return_value=str(path)):
        dataset = AdvancedMathBenchDataset.load(
            'opencompass/AdvancedMathBench')
    assert len(dataset) == 2
    assert dataset[0]['human_solution'] == 'REFERENCE UGD'
    assert dataset[0]['domain'] == 'ugd'
    # ``qe`` rows have no ``solution`` key; the reference passes 'None'
    assert dataset[1]['human_solution'] == 'None'
    assert dataset[1]['domain'] == 'qe'


def test_loader_repeats_in_cycle_order_via_n(tmp_path):
    rows = [dict(UGD_ROW, problem=f'P{i}') for i in range(3)]
    path = _write_dataset(tmp_path, rows)
    with patch('opencompass.datasets.advancedmathbench.get_data_path',
               return_value=str(path)):
        dataset = AdvancedMathBenchDataset(
            path='opencompass/AdvancedMathBench',
            n=2,
            reader_cfg=dict(input_columns=['problem'],
                            output_column='idx')).test
    assert list(dataset['idx']) == [0, 1, 2, 0, 1, 2]
    assert [row['problem']
            for row in dataset] == ['P0', 'P1', 'P2', 'P0', 'P1', 'P2']


def test_extract_steps_like_reference():
    proof = ('<step>first</step>\n\n'
             '<step idx="1">second</step>\n\n'
             '<step>third</step>')
    assert extract_steps(proof) == ['first', 'second', 'third']
    # trailing LaTeX \end{step}> closures are removed
    assert extract_steps('prefix <step>a \\end{step}>') == ['a']
    # text after the final opening tag is taken as the last step
    assert extract_steps('<step>only') == ['only']
    # no step tags -> no steps
    assert extract_steps('a plain proof') == []
    # empty chunks are dropped
    assert extract_steps('<step></step><step>kept</step>') == ['kept']


def test_wrap_steps_uses_zero_based_labels():
    assert wrap_steps(['a', 'b']) == ('<step0>\n\na\n\n</step0>\n\n'
                                      '<step1>\n\nb\n\n</step1>')


def test_parse_first_error_step():
    assert parse_first_error_step('<first_error_step>-1</first_error_step>',
                                  3) == -1
    assert parse_first_error_step(
        'junk <first_error_step> 2 '
        '</first_error_step>', 3) == 2
    with pytest.raises(ValueError):
        parse_first_error_step('no tag', 3)
    with pytest.raises(ValueError):
        parse_first_error_step(
            '<first_error_step>-1</first_error_step>'
            '<first_error_step>0</first_error_step>', 3)
    with pytest.raises(ValueError):
        parse_first_error_step('<first_error_step>3</first_error_step>', 3)
    with pytest.raises(ValueError):
        parse_first_error_step(None, 3)


def test_group_scores_follow_reference():
    assert group_scores([[-1, -1], [-1, -1]]) == {
        'avg.': 1.0,
        'pessimistic': 1.0,
        'pessimistic (threshold: 1/16)': 1.0,
    }
    scores = group_scores([[-1, -1], [0, -1]])
    assert scores['avg.'] == pytest.approx(0.75)
    assert scores['pessimistic'] == pytest.approx(0.5)
    assert scores['pessimistic (threshold: 1/16)'] == pytest.approx(0.5)
    # empty rollouts are skipped, an all-empty problem scores zero
    assert group_scores([[], [-1, -1]])['avg.'] == 1.0
    assert group_scores([[], []]) == {key: 0.0 for key in scores}


def _evaluator(tmp_path, judge_repeats=2):
    evaluator = AdvancedMathBenchEvaluator(
        prompt_template=dict(
            type=RawPromptTemplate,
            messages=[
                dict(role='user',
                     content='P:{problem}\nR:{human_solution}\nS:{solution}')
            ],
        ),
        judge_cfg=dict(type='unused'),
        judge_repeats=judge_repeats,
    )
    evaluator._out_dir = str(tmp_path / 'advancedmathbench')
    return evaluator


def _test_set(n=2):
    rows = []
    for _ in range(n):
        rows.append({
            'problem': 'P0',
            'human_solution': 'R0',
            'domain': 'ugd',
            'idx': 0
        })
        rows.append({
            'problem': 'P1',
            'human_solution': 'None',
            'domain': 'qe',
            'idx': 1
        })
    return Dataset.from_list(rows)


def _proof(text='a'):
    return f'<step>{text}</step>'


def _ok(step=-1):
    return ('<assessment>ok</assessment><errors></errors>'
            f'<first_error_step>{step}</first_error_step>')


def test_evaluator_aggregates_rollouts_like_reference(tmp_path):
    seen = []

    def fake_judge(self, judge_messages, name='judge'):
        seen.append(judge_messages)
        replies = [_ok(), _ok(), _ok(), _ok(), _ok(), _ok(), _ok(), _ok(0)]
        return {
            str(i): {
                'prediction': reply
            }
            for i, reply in enumerate(replies)
        }

    evaluator = _evaluator(tmp_path)
    test_set = _test_set()
    predictions = [_proof('p0'), _proof('p1'), _proof('p2'), _proof('p3')]
    with patch.object(AdvancedMathBenchEvaluator, '_judge', fake_judge):
        result = evaluator.evaluate(k=1,
                                    n=2,
                                    original_dataset=test_set,
                                    predictions=predictions,
                                    test_set=test_set)

    assert len(seen[0]) == 4 * 2
    assert seen[0][0][0]['content'] == (
        'P:P0\nR:R0\nS:<step0>\n\np0\n\n</step0>')
    # problem 0 is fully correct; problem 1 has one wrong vote
    assert result['avg.'] == pytest.approx(0.875)
    assert result['pessimistic'] == pytest.approx(0.75)
    assert result['pessimistic (threshold: 1/16)'] == pytest.approx(0.75)
    assert result['ugd/avg.'] == pytest.approx(1.0)
    assert result['qe/avg.'] == pytest.approx(0.75)
    assert result['num_problems'] == 2
    assert result['num_rollouts'] == 4
    assert result['details'][0]['avg.'] == pytest.approx(1.0)
    assert result['details'][1]['avg.'] == pytest.approx(0.75)


def test_evaluator_skips_unparsable_policy_output(tmp_path):

    def fake_judge(self, judge_messages, name='judge'):
        return {
            str(i): {
                'prediction': _ok()
            }
            for i in range(len(judge_messages))
        }

    evaluator = _evaluator(tmp_path)
    test_set = _test_set()
    predictions = [_proof('p0'), 'no steps here', _proof('p2'), _proof('p3')]
    with patch.object(AdvancedMathBenchEvaluator, '_judge', fake_judge):
        result = evaluator.evaluate(k=1,
                                    n=2,
                                    original_dataset=test_set,
                                    predictions=predictions,
                                    test_set=test_set)
    # only three eligible rollouts, 2 judge replies each; the empty rollout of
    # problem 1 is skipped, so the remaining answers are all fully correct
    assert result['invalid_policy_samples'] == 1
    assert result['avg.'] == pytest.approx(1.0)


def test_evaluator_rejects_wrong_repetition_layout(tmp_path):
    evaluator = _evaluator(tmp_path)
    test_set = Dataset.from_list([
        {
            'problem': 'P0',
            'human_solution': 'R0',
            'domain': 'ugd',
            'idx': 0
        },
        {
            'problem': 'P1',
            'human_solution': 'R1',
            'domain': 'qe',
            'idx': 1
        },
        {
            'problem': 'P2',
            'human_solution': 'R2',
            'domain': 'qe',
            'idx': 2
        },
    ])
    with pytest.raises(ValueError):
        evaluator.evaluate(k=1,
                           n=2,
                           original_dataset=test_set,
                           predictions=['p0', 'p1', 'p2'],
                           test_set=test_set)


def test_config_matches_reference_protocol():
    cfg = Config.fromfile(CONFIG_PATH)
    assert _sha256(cfg.ADVANCEDMATHBENCH_POLICY_PROMPT) == \
        OFFICIAL_POLICY_SHA256
    assert _sha256(cfg.ADVANCEDMATHBENCH_JUDGE_PROMPT) == \
        OFFICIAL_JUDGE_SHA256
    dataset, = cfg.advancedmathbench_datasets
    assert dataset.type is AdvancedMathBenchDataset
    assert dataset.abbr == 'advancedmathbench'
    assert dataset.path == 'opencompass/AdvancedMathBench'
    assert dataset.n == 4
    evaluator = dataset.eval_cfg.evaluator
    assert evaluator.type is AdvancedMathBenchEvaluator
    assert evaluator.judge_repeats == 4
    assert evaluator.judge_cfg == dict()
    for placeholder in ('{problem}', '{human_solution}', '{solution}'):
        assert placeholder in cfg.ADVANCEDMATHBENCH_JUDGE_PROMPT
