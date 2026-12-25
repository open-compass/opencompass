import random

from opencompass.openicl.icl_evaluator import RougeEvaluator


def test_rouge_score_does_not_depend_on_example_order():
    words = 'a b c d e f g h i j k l'.split()
    refs = [' '.join(words) for _ in range(12)]
    # Example i shares i + 1 of 12 words with its reference.
    preds = [' '.join(words[:i + 1] + ['x'] * (11 - i)) for i in range(12)]
    ev = RougeEvaluator()
    base = ev.score(preds, refs)['rouge1']
    order = list(range(12))
    rng = random.Random(1)
    seen = set()
    for _ in range(20):
        rng.shuffle(order)
        score = ev.score([preds[i] for i in order],
                         [refs[i] for i in order])['rouge1']
        seen.add(round(score, 9))
    assert seen == {round(base, 9)}
