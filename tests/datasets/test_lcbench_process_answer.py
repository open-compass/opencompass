from opencompass.datasets.LCBench import LCEvaluator


def test_process_answer_keeps_backslash_escapes():
    pred = "```python\ndef join_lines(xs):\n    return '\\n'.join(xs)\n```"
    code = LCEvaluator()._process_answer(pred)[0]
    ns = {}
    exec(code, ns)
    assert ns['join_lines'](['a', 'b']) == 'a\nb'


def test_process_answer_unescapes_markdown_underscore():
    pred = '```python\ndef my\\_func():\n    return 1\n```'
    assert 'def my_func()' in LCEvaluator()._process_answer(pred)[0]
