import os
import pickle
import shutil
import tempfile
import unittest

from opencompass.datasets.ds1000 import DS1000Evaluator

CODE_CONTEXT = """\
import argparse
import pickle
parser = argparse.ArgumentParser()
parser.add_argument('--test_case', type=int)
args = parser.parse_args()
[insert]
with open(f'result/result_{args.test_case}.pkl', 'wb') as f:
    pickle.dump(result, f)
"""

# DS-1000 test modules return 1 on success and 0 on mismatch.
TEST_CODE = """\
def test(result, ans):
    return 1 if result == ans else 0
"""


class TestDS1000Evaluator(unittest.TestCase):

    def _score(self, answers, code='result = args.test_case'):
        problem_path = tempfile.mkdtemp()
        self.addCleanup(shutil.rmtree, problem_path, True)
        os.mkdir(os.path.join(problem_path, 'ans'))
        for i, ans in enumerate(answers, 1):
            with open(os.path.join(problem_path, 'ans', f'ans{i}.pkl'),
                      'wb') as f:
                pickle.dump(ans, f)
        with open(os.path.join(problem_path, 'test_code.py'), 'w') as f:
            f.write(TEST_CODE)
        refer = dict(problem_path=problem_path,
                     code_context=CODE_CONTEXT,
                     test_case_cnt=len(answers),
                     test_type=0)
        return DS1000Evaluator().score_single(code, refer)

    def test_all_cases_pass(self):
        self.assertTrue(self._score([1, 2]))

    def test_last_case_pass_does_not_mask_earlier_failure(self):
        # case 1 produces 1 but the reference is 99; case 2 matches.
        self.assertFalse(self._score([99, 2]))

    def test_last_case_failure(self):
        self.assertFalse(self._score([1, 99]))


if __name__ == '__main__':
    unittest.main()
