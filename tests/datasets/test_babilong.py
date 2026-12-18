"""BABILong scoring regressions against the official BABILong metric.

The official metric (booydar/babilong, ``babilong/metrics.py``, used by
``collect_results.py`` for the leaderboard) counts an answer as correct only
if the target is the single task label in the first sentence of the output,
ignoring labels that are already mentioned in the question.
"""

import json
import tempfile
import unittest
from inspect import signature
from pathlib import Path

from opencompass.datasets.babilong.babilong import (BabiLongDataset,
                                                    BabiLongEvaluator)

SAMPLES = {
    'qa4': [
        ('bedroom', 'What is the bathroom east of?',
         'The bathroom is east of the bedroom.', True),
        ('bedroom', 'What is the bathroom east of?',
         'Options: (A) The hallway (B) The bedroom (C) The kitchen', False),
        ('kitchen', 'What is west of the garden?', 'kitchen', True),
        ('kitchen', 'What is west of the garden?', 'The office.', False),
    ],
    'qa6': [
        ('no', 'Is Mary in the kitchen?', 'Yes, she is not there.', False),
        ('no', 'Is Mary in the kitchen?', 'No', True),
        ('yes', 'Is John in the office?', 'yes', True),
    ],
    'qa8': [
        ('apple,milk', 'What is Mary carrying?', 'apple,milk', True),
        ('apple,milk', 'What is Mary carrying?', 'apple,milk,football', False),
    ],
}


class TestBabiLongEvaluator(unittest.TestCase):

    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        for task, cases in SAMPLES.items():
            task_dir = Path(cls.tmp.name) / task
            task_dir.mkdir()
            (task_dir / '0k.json').write_text(
                json.dumps([{
                    'target': target,
                    'input': 'Synthetic context.',
                    'question': question,
                } for target, question, _, _ in cases]))

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def test_matches_official_metric(self):
        evaluator = BabiLongEvaluator()
        for task, cases in SAMPLES.items():
            test_set = BabiLongDataset.load(path=self.tmp.name,
                                            task=task,
                                            split_name='0k')
            for i, (_, _, output, expected) in enumerate(cases):
                with self.subTest(task=task, output=output):
                    sample = test_set.select([i])
                    # Pass inputs the way OpenICLEvalTask does.
                    inputs = dict(predictions=[output],
                                  gold=sample['answer'],
                                  test_set=sample)
                    params = signature(evaluator.score).parameters
                    result = evaluator.score(**{k: inputs[k] for k in params})
                    self.assertEqual(result['score'],
                                     100.0 if expected else 0.0)


if __name__ == '__main__':
    unittest.main()
