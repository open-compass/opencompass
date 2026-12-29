from opencompass.openicl.icl_evaluator import CircularEvaluator


def test_circular_accuracy_on_partial_question():
    # test_range='[:5]' keeps all rotations of one question but only the
    # original ordering of the next. Both original predictions are correct.
    references = [
        '0--A--ABCD', '0--D--BCDA', '0--C--CDAB', '0--B--DABC', '1--B--ABCD'
    ]
    scores = CircularEvaluator().score(['A', 'D', 'C', 'A', 'B'], references)

    assert scores['acc_1'] == 100
    assert scores['acc_4'] == 80
    assert scores['perf_4'] == 0


def test_circular_slice_starting_after_original():
    references = ['0--B--DABC', '1--B--ABCD']
    scores = CircularEvaluator().score(['A', 'B'], references)

    assert scores['acc_1'] == 100
    assert scores['acc_4'] == 50
    assert scores['vote_1'] == 100
    assert scores['perf_1'] == 100


def test_circular_slice_without_originals():
    scores = CircularEvaluator().score(['D', 'C'],
                                       ['0--D--BCDA', '0--C--CDAB'])

    assert scores['acc_4'] == scores['vote_4'] == 100
    assert 'acc_1' not in scores
    assert 'vote_1' not in scores
    assert 'perf_1' not in scores


def test_circular_complete_question():
    references = ['0--A--ABCD', '0--D--BCDA', '0--C--CDAB', '0--B--DABC']
    scores = CircularEvaluator().score(['B', 'D', 'C', 'B'], references)

    assert scores['acc_1'] == 0
    assert scores['acc_4'] == 75
    assert scores['vote_4'] == 100
    assert scores['vote_1'] == 0
