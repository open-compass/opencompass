from opencompass.datasets.moleculariq.moleculariq import (
    MoleculariqCountEvaluator,
    MoleculariqIndexEvaluator,
    extract_json,
)


def test_extract_json_strips_think_and_uses_last_answer():
    pred = (
        '<think>Drafting <answer>{"ring_count": 99}</answer></think>\n'
        'Wait, check again: <answer>{"ring_count": 1}</answer>\n'
        'Final: <answer>{"ring_count": 2}</answer>'
    )
    assert extract_json(pred) == {'ring_count': 2}

    orphan_close = (
        'Draft <answer>{"ring_count": 0}</answer></think>\n'
        '<answer>{"ring_count": 3}</answer>'
    )
    assert extract_json(orphan_close) == {'ring_count': 3}

    unclosed_think = '<think>still thinking <answer>{"ring_count": 2}</answer>'
    assert extract_json(unclosed_think) is None


def test_extract_json_rejects_duplicate_keys():
    dup_obj = '<answer>{"ring_count": 1, "ring_count": 2}</answer>'
    assert extract_json(dup_obj) is None

    dup_bare = '<answer>"ring_count": 1, "ring_count": 2</answer>'
    assert extract_json(dup_bare) is None

    dup_nested = '<answer>{"outer": {"a": 1, "a": 2}}</answer>'
    assert extract_json(dup_nested) is None

    ev = MoleculariqCountEvaluator()
    res = ev.score([dup_obj], [{'ring_count': 2}])
    assert res['score'] == 0.0
    assert res['valid'] == 0.0


def test_count_and_index_valid_metric_excludes_non_json_text():
    count_ev = MoleculariqCountEvaluator()
    count_res = count_ev.score(
        [
            '<answer>Unable to determine the count.</answer>',
            '<answer>{"ring_count": 2}</answer>',
        ],
        [{'ring_count': 2}, {'ring_count': 2}],
    )
    assert count_res['score'] == 50.0
    assert count_res['valid'] == 50.0

    index_ev = MoleculariqIndexEvaluator()
    index_res = index_ev.score(
        [
            '<answer>Cannot locate atoms.</answer>',
            '<answer>{"halogen_index": [0, 2]}</answer>',
        ],
        [{'halogen_index': [0, 2]}, {'halogen_index': [0, 2]}],
    )
    assert index_res['score'] == 50.0
    assert index_res['valid'] == 50.0


def test_index_reward_rejects_bools_and_non_integer_floats():
    index_ev = MoleculariqIndexEvaluator()
    ref = {'halogen_index': [0, 1]}

    res_bool = index_ev.score(
        ['<answer>{"halogen_index": [false, true]}</answer>'], [ref])
    assert res_bool['score'] == 0.0

    res_float = index_ev.score(
        ['<answer>{"halogen_index": [0, 1.9]}</answer>'], [ref])
    assert res_float['score'] == 0.0

    res_int_float = index_ev.score(
        ['<answer>{"halogen_index": [0.0, 1.0]}</answer>'], [ref])
    assert res_int_float['score'] == 100.0

    # Multi-index task with invalid bool / float entries
    multi_ref = {'halogen_index': [0, 1], 'heterocycle_index': [2, 3]}
    res_multi_bad = index_ev.score(
        ['<answer>{"halogen_index": [false, true], '
         '"heterocycle_index": [2, 3.7]}</answer>'],
        [multi_ref],
    )
    assert res_multi_bad['score'] == 0.0

    # Non-finite floats should return 0.0 instead of raising OverflowError
    from moleculariq_core.rewards.index_reward import (
        multi_index_identification_reward,
    )
    assert multi_index_identification_reward(
        {'halogen_index': [float('inf')]}, ref) == 0.0
    assert multi_index_identification_reward(
        {'halogen_index': [float('nan')]}, ref) == 0.0


def test_extract_json_preserves_bare_smiles_fallback():
    pred = '<think>try <answer>CCC</answer></think><answer>CCO</answer>'
    assert extract_json(pred) == 'CCO'
