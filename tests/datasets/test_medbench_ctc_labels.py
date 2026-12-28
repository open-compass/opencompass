"""Regression tests for the CHIP-CTC classification metric.

Empty ground-truth labels are expected to be normalized to the default
category (``list_labels[0]``), mirroring how empty predictions are handled.
A variable-name typo previously left the ground truth as ``""``, so such
samples could never match and the macro average was polluted by a spurious
empty-label class.
"""

from opencompass.datasets.medbench.medbench import calc_cls_task_scores

DEFAULT_LABEL = 'none_of_the_above'
LABELS = [DEFAULT_LABEL, 'disease', 'symptom']


def test_empty_gold_and_empty_prediction_are_normalized():
    precision, recall, f1 = calc_cls_task_scores([''], [''],
                                                 list_labels=LABELS,
                                                 return_macro=True)
    assert precision == 1.0
    assert recall == 1.0
    assert f1 == 1.0


def test_empty_gold_matches_default_prediction():
    _, _, f1 = calc_cls_task_scores([''], [DEFAULT_LABEL],
                                    list_labels=LABELS,
                                    return_macro=True)
    assert f1 == 1.0


def test_non_empty_labels_keep_exact_match_behavior():
    _, _, correct_f1 = calc_cls_task_scores(['disease'], ['disease'],
                                            list_labels=LABELS,
                                            return_macro=True)
    assert correct_f1 == 1.0

    _, _, wrong_f1 = calc_cls_task_scores(['disease'], ['symptom'],
                                          list_labels=LABELS,
                                          return_macro=True)
    assert wrong_f1 == 0.0
