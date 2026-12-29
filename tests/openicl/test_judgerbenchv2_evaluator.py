import pytest

from opencompass.openicl.icl_evaluator import Judgerbenchv2Evaluator
from opencompass.openicl.icl_evaluator.icl_judge_evaluator import R1_Score_MAP


@pytest.fixture
def references(monkeypatch):
    anchor = 'gpt-4o-mini-2024-07-18'
    monkeypatch.setitem(R1_Score_MAP, 'test', {'beta': 2, 'delta': 1})

    def pair(a, b, winner):
        return dict(ModelA=a,
                    ModelB=b,
                    r1_gt=winner,
                    category='test',
                    lan='en')

    return [
        pair('beta', anchor, 'beta'),
        pair('beta', anchor, 'beta'),
        pair(anchor, 'delta', 'delta'),
        pair(anchor, 'delta', anchor),
    ]


@pytest.mark.parametrize(
    'choices, accuracy, rank_diff, score_diff, normalized_diff, final_score',
    [
        ('AABA', 100, 0, 0, 0, 100),  # Exact agreement.
        ('AAAB', 50, 0, 0, 0, 75),  # Same wins, different verdicts.
        ('BBBA', 50, 2, 2, 150, 0),  # Only delta wins.
        ('BBAA', 25, 0, 3, 75, 25),  # Only the anchor wins.
        ('ABBA', 75, 0, 1, 50, 62.5),  # Both candidates win.
    ])
def test_judgerbenchv2_scores(references, choices, accuracy, rank_diff,
                              score_diff, normalized_diff, final_score):
    predictions = ['{"winner": "%s"}' % choice for choice in choices]
    result = Judgerbenchv2Evaluator().score(predictions, references)
    assert result['accuracy'] == accuracy
    assert result['rank_diff'] == rank_diff
    assert result['score_diff'] == score_diff
    assert result['normalized_diff'] == normalized_diff
    assert result['final_score'] == final_score


def test_judgerbenchv2_zero_wins_with_multiple_winners(references):
    # Reference wins (2, 1, 1) vs predicted wins (0, 1, 2).
    R1_Score_MAP['test']['gamma'] = 1
    references.append(dict(references[2], ModelB='gamma', r1_gt='gamma'))
    references.append(dict(references[3], ModelB='gamma'))
    predictions = ['{"winner": "%s"}' % choice for choice in 'BBBABB']
    result = Judgerbenchv2Evaluator().score(predictions, references)
    assert result['accuracy'] == 50
    assert result['score_diff'] == 3
    assert result['rank_diff'] == 4
    assert result['normalized_diff'] == pytest.approx(350 / 3)
    assert result['final_score'] == pytest.approx(50 / 3)


def test_judgerbenchv2_single_candidate(references):
    predictions = ['{"winner": "B"}', '{"winner": "B"}']
    result = Judgerbenchv2Evaluator().score(predictions, references[2:])
    assert result['accuracy'] == 50
    assert result['rank_diff'] == 0
    assert result['score_diff'] == 1
    assert result['normalized_diff'] == 100


def test_judgerbenchv2_missing_verdicts_keep_candidate(references):
    predictions = ['', '', '{"winner": "B"}', '{"winner": "A"}']
    result = Judgerbenchv2Evaluator().score(predictions, references)
    assert result['accuracy'] == 100
    assert result['score_diff'] == 2
    assert result['rank_diff'] == 2
    assert result['final_score'] == 25


@pytest.mark.parametrize('prediction', ['', '{"winner": "C"}'])
def test_judgerbenchv2_no_verdicts(references, prediction):
    result = Judgerbenchv2Evaluator().score([prediction] * len(references),
                                            references)
    assert 'error' in result
    assert len(result['details']) == len(references)


def test_judgerbenchv2_unknown_candidate(references):
    references[0]['ModelA'] = 'unknown'
    references[0]['r1_gt'] = references[0]['ModelB']
    result = Judgerbenchv2Evaluator().score(['{"winner": "B"}'] * 4,
                                            references)
    assert 'unknown' in result['error']
    assert len(result['details']) == len(references)
