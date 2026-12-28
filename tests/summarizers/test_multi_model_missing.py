"""Regression tests for missing scores in multi-model summaries."""

import unittest

from opencompass.summarizers.multi_model import (average_rows, create_win_row,
                                                 green_bold, highlight)


class TestMultiModelMissingScores(unittest.TestCase):

    def test_missing_scores_cannot_tie_zero_or_beat_negative_scores(self):
        rows = [
            ['X', 'v1', 'accuracy', 'gen', '0.00', '-'],
            ['Y', 'v1', 'score', 'gen', '-0.30', '-'],
        ]
        self.assertEqual(create_win_row(rows)[4:], ['2', '-'])
        for row in rows:
            self.assertEqual(highlight(row)[4:], [green_bold(row[4]), '-'])

    def test_average_skips_missing_scores_per_model(self):
        rows = [
            ['X', 'v1', 'accuracy', 'gen', '-', '0.00', '60.00'],
            ['Y', 'v1', 'accuracy', 'gen', '-', '80.00', '-'],
        ]
        self.assertEqual(
            average_rows('Exam', rows)[4:], ['-', '40.00', '60.00'])

    def test_no_valid_scores(self):
        row = ['X', 'v1', 'score', 'gen', '-', '-', '-']
        self.assertEqual(highlight(row), row)
        self.assertEqual(create_win_row([row])[4:], ['-', '-', '-'])
        self.assertEqual(average_rows('Exam', [row])[4:], ['-', '-', '-'])

    def test_finite_ties_and_group_highlighting(self):
        row = ['X', 'v1', 'score', 'gen', 'nan', 'inf', '1', '1', '0']
        self.assertEqual(create_win_row([row])[4:], ['-', '-', '1', '1', '-'])
        self.assertEqual(
            average_rows('Exam', [row])[4:],
            ['-', '-', '1.00', '1.00', '0.00'])
        self.assertEqual(
            highlight(['X', '-', '1', '1', '0'], meta_col_count=1),
            ['X', '-', green_bold('1'),
             green_bold('1'), '0'])

    def test_near_ties_keep_the_original_column_positions(self):
        row = ['X', 'v1', 'score', 'gen', '0', '-', '0.0000005', '-1']
        self.assertEqual(create_win_row([row])[4:], ['1', '-', '1', '-'])
        self.assertEqual(
            highlight(row)[4:],
            [green_bold('0'), '-',
             green_bold('0.0000005'), '-1'])
