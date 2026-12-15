from itertools import permutations

from opencompass.openicl.icl_evaluator import CircularEvaluator


def test_circular_evaluator_vote_4_tie_is_order_invariant():
    evaluator = CircularEvaluator()
    rows = [
        ('A', '0--A--ABCD'),  # maps back to A (correct)
        ('D', '0--D--BCDA'),  # maps back to A (correct)
        ('D', '0--C--CDAB'),  # maps back to B (wrong)
        ('C', '0--B--DABC'),  # maps back to B (wrong)
    ]

    scores = set()
    for perm in permutations(rows):
        preds, refs = zip(*perm)
        scores.add(evaluator.score(list(preds), list(refs))['vote_4'])

    assert scores == {0.0}


def test_circular_evaluator_vote_4_unique_winner():
    evaluator = CircularEvaluator()
    rows = [
        ('A', '0--A--ABCD'),  # maps back to A (correct)
        ('D', '0--D--BCDA'),  # maps back to A (correct)
        ('C', '0--C--CDAB'),  # maps back to A (correct)
        ('C', '0--B--DABC'),  # maps back to B (wrong)
    ]

    preds, refs = zip(*rows)
    result = evaluator.score(list(preds), list(refs))
    assert result['vote_4'] == 100.0
    assert result['vote_1'] == 100.0
