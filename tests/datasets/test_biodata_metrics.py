import warnings

import pytest
import torch

from opencompass.datasets.biodata import (
    BiodataAucEvaluator,
    BiodataECNumberEvaluator,
    count_f1_max,
)


def test_count_f1_max_zero_and_tied_predictions():
    # All-zero predictions must score 0.0 (not non-zero from tie ordering)
    target = torch.tensor([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]])
    zeros = torch.zeros_like(target)
    zero_score = count_f1_max(zeros, target)
    assert isinstance(zero_score, torch.Tensor)
    assert zero_score.item() == 0.0

    # Empty and NaN tensors return a 0-d Tensor so callers can call .item()
    empty_score = count_f1_max(torch.empty(0, 3), torch.empty(0, 3))
    assert isinstance(empty_score, torch.Tensor)
    assert empty_score.item() == 0.0

    nan_pred = torch.tensor([[float('nan'), 1.0]])
    nan_score = count_f1_max(nan_pred, torch.tensor([[1.0, 0.0]]))
    assert isinstance(nan_score, torch.Tensor)
    assert nan_score.item() == 0.0

    # Tied binary predictions [1, 1] against [1, 0] must give F1 = 2/3, not 1.0
    tied_pred = torch.tensor([[1.0, 1.0, 0.0]])
    tied_target = torch.tensor([[1.0, 0.0, 0.0]])
    assert count_f1_max(tied_pred, tied_target).item() == pytest.approx(
        2.0 / 3.0, abs=1e-5)

    # Exact match gives 1.0
    assert count_f1_max(target, target).item() == pytest.approx(1.0, abs=1e-5)


def test_ec_number_evaluator_handles_empty_and_n_suffix():
    ev = BiodataECNumberEvaluator()

    assert ev.score([], []) == {'score': 0.0, 'details': []}

    # Empty predictions must get 0.0 even when target is index 0 ('1.4.3.-')
    res_empty = ev.score(['', ''], ['1.4.3.-', '4.2.1.1'])
    assert res_empty['score'] == 0.0
    assert all(d['score'] == 0.0 for d in res_empty['details'])

    # Preliminary EC numbers with 'n' prefix (e.g., 2.7.7.n1) must be matched
    res_n = ev.score([r'\boxed{2.7.7.n1}'], ['2.7.7.n1'])
    assert res_n['score'] == pytest.approx(100.0, abs=1e-4)


def test_biodata_auc_evaluator_encoding_empty_pred_and_dynamic_labels():
    labels = ['m6a', 'm5c', 'none']
    ev = BiodataAucEvaluator(predefined_labels=labels)

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter('always')
        # Correct predictions -> 100% AUC
        res_perfect = ev.score(
            [r'\boxed{m6A}', r'\boxed{m5C}', r'\boxed{none}'],
            ['m6A', 'm5C', 'none'],
        )
        # Empty predictions for positive rows must NOT act as all-positive!
        res_empty_pos = ev.score(
            ['', '', r'\boxed{none}'],
            ['m6A', 'm5C', 'none'],
        )

    assert not any('Mean of empty slice' in str(w.message) for w in caught)
    assert res_perfect['auc'] == pytest.approx(100.0, abs=1e-4)
    assert all(d['auc'] is None for d in res_perfect['details'])
    # Empty predictions on m6A & m5C yield 0.5 AUC on those two classes and
    # 1.0 on 'none' -> macro AUC = (0.5 + 0.5 + 1.0) / 3 = 66.67%, whereas
    # inverted 0/1 encoding falsely predicted all-present on empty rows.
    assert res_empty_pos['auc'] == pytest.approx(200.0 / 3.0, abs=1e-4)

    # Dynamic label discovery works without mutating self.predefined_labels
    dyn_ev = BiodataAucEvaluator()
    res_dyn = dyn_ev.score(
        [r'\boxed{m6A}', r'\boxed{m5C}'], ['m6A', 'm5C'])
    assert res_dyn['auc'] == pytest.approx(100.0, abs=1e-4)
    assert dyn_ev.predefined_labels is None
