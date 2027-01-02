from opencompass.datasets.biodata import (
    BiodataAccEvaluator,
    BiodataClsEvaluator,
    BiodataStringEvaluator,
    extract_boxed_text,
    extract_number,
)


def test_extract_boxed_text_unwraps_latex_font_macros_and_nesting():
    assert extract_boxed_text(r'\boxed{\mathrm{m6A}}') == 'm6A'
    assert extract_boxed_text(r'\boxed{\textbf{\mathrm{m5C}}}') == 'm5C'
    assert extract_boxed_text(r'\boxed{\operatorname{EC}\ 2.7.7.n1}') == (
        'EC 2.7.7.n1'
    )
    assert extract_boxed_text(r'\boxed{\text{a {b} c}}') == 'a {b} c'
    assert extract_boxed_text(r'\boxed{m6A\_site}') == 'm6A_site'
    assert extract_boxed_text(None) is None


def test_extract_boxed_text_and_number_strip_think_tags():
    pred = r'<think>draft \boxed{no}</think> Final: \boxed{\mathrm{yes}}'
    assert extract_boxed_text(pred) == 'yes'

    orphan = r'draft \boxed{no}</think> \boxed{yes}'
    assert extract_boxed_text(orphan) == 'yes'

    unclosed = r'<think>still thinking \boxed{yes}'
    assert extract_boxed_text(unclosed) is None
    assert extract_number(r'<think>try \boxed{42}') is None
    assert extract_number(r'<think>try \boxed{42}</think>\boxed{3.5}') == 3.5


def test_cls_and_acc_evaluators_handle_think_and_mathrm():
    cls_ev = BiodataClsEvaluator()
    res = cls_ev.score(
        [r'<think>maybe \boxed{no}</think>\boxed{\mathrm{yes}}'], ['positive'])
    assert res['score'] == 100.0

    acc_ev = BiodataAccEvaluator()
    res_acc = acc_ev.score(
        [r'<think>maybe \boxed{no}</think>\boxed{\mathrm{yes}}'], ['positive'])
    assert res_acc['acc'] == 100.0


def test_biodata_string_evaluator_keeps_details_aligned_on_empty_pred():
    ev = BiodataStringEvaluator()
    res = ev.score(
        ['no boxed answer', r'\boxed{\mathrm{m6A}, \mathrm{m5C}}'],
        ['m6A', 'm6A, m5C'],
    )
    assert len(res['details']) == 2
    assert res['details'][0]['f1'] == 0
    assert res['details'][1]['f1'] == 100.0
    assert res['f1'] == 50.0
