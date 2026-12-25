import json
import os
import tempfile
import unittest

from opencompass.datasets.scicode import SciCodeEvaluator


class TestSciCodeEvaluator(unittest.TestCase):

    def _score(self, verdicts):
        """Score problems whose step verdicts (0 means pass) are known."""

        def run_script(script_path):
            name = os.path.splitext(os.path.basename(script_path))[0]
            problem_id, step = name.split('-')
            return verdicts[problem_id][int(step) - 1]

        with tempfile.TemporaryDirectory() as data_dir, \
                tempfile.TemporaryDirectory() as out_dir:
            problems = [{
                'id': problem_id,
                'import': '',
                'test': [['assert True']] * len(steps),
            } for problem_id, steps in verdicts.items()]
            with open(os.path.join(data_dir, 'SciCode_datasets.json'),
                      'w',
                      encoding='utf-8') as f:
                json.dump(problems, f)

            evaluator = SciCodeEvaluator(data_dir, with_bg=False)
            evaluator._out_dir = out_dir
            evaluator.run_script = run_script
            predictions = [['```python\npass\n```'] * len(steps)
                           for steps in verdicts.values()]
            return evaluator.score(predictions, None)

    def test_problem_with_one_failed_step_is_not_solved(self):
        # Every problem fails its last step, so no problem is solved.
        result = self._score({str(100 + i): [0, 0, 1] for i in range(20)})
        self.assertEqual(result['accuracy'], 0)
        self.assertAlmostEqual(result['sub_accuracy'], 200 / 3)

    def test_failed_steps_stay_with_their_problem(self):
        # Ten problems pass every step and ten problems fail every step.
        result = self._score({
            str(100 + i): [0, 0, 0] if i < 10 else [1, 1, 1]
            for i in range(20)
        })
        self.assertEqual(result['accuracy'], 50)
        self.assertEqual(result['sub_accuracy'], 50)


if __name__ == '__main__':
    unittest.main()
