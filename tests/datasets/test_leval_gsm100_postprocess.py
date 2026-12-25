"""Tests for the LEval GSM100 answer postprocessor.

``opencompass.datasets.__init__`` pulls in heavy optional dependencies, so the
two postprocessors are loaded straight from the source file via AST, as in
``test_followbench_postprocess.py``.
"""

import ast
import unittest
from pathlib import Path

REPOSITORY_ROOT = Path(__file__).resolve().parents[2]
SOURCE_PATH = REPOSITORY_ROOT / 'opencompass/datasets/leval/leval_gsm100.py'


def _load_functions():
    tree = ast.parse(SOURCE_PATH.read_text(encoding='utf-8'),
                     filename=str(SOURCE_PATH))
    wanted = {'gsm100_postprocess', 'gsm100_dataset_postprocess'}
    nodes = []
    for node in tree.body:
        if isinstance(node, ast.FunctionDef) and node.name in wanted:
            node.decorator_list = []
            nodes.append(node)
    assert {node.name for node in nodes} == wanted
    namespace = {}
    exec(
        compile(ast.Module(body=nodes, type_ignores=[]), str(SOURCE_PATH),
                'exec'), namespace)
    return (namespace['gsm100_postprocess'],
            namespace['gsm100_dataset_postprocess'])


gsm100_postprocess, gsm100_dataset_postprocess = _load_functions()


class TestGSM100Postprocess(unittest.TestCase):

    def test_integer_answers(self):
        self.assertEqual(gsm100_postprocess('The answer is 18.'), '18')
        self.assertEqual(gsm100_postprocess('The answer is $70,000.'), '70000')

    def test_decimal_part_is_not_appended(self):
        # The gold answers are integers ('18', '70000'); a prediction
        # written with cents must not turn into 1800 or 7000000.
        self.assertEqual(gsm100_postprocess('The answer is 18.00'), '18')
        self.assertEqual(gsm100_postprocess('The answer is $70,000.00.'),
                         '70000')

    def test_non_integer_answer_matches_leval(self):
        # LEval's process_math also keeps only the integer part.
        self.assertEqual(gsm100_postprocess('The answer is 1.5 hours.'), '1')

    def test_prediction_matches_reference(self):
        pred = gsm100_postprocess('She earns $18.00 a day. The answer is '
                                  '$18.00.')
        self.assertEqual(pred, gsm100_dataset_postprocess('18'))

    def test_missing_marker_returns_empty(self):
        self.assertEqual(gsm100_postprocess('She earns 18 dollars.'), '')


if __name__ == '__main__':
    unittest.main()
