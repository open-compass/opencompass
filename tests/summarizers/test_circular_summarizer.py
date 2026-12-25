import csv
import json
import tempfile
import unittest
from pathlib import Path

from mmengine.config import ConfigDict

from opencompass.summarizers import CircularSummarizer


def _build_summarizer(dataset_abbrs=None):
    dataset_cfg = ConfigDict(
        abbr='demo',
        infer_cfg=dict(
            prompt_template=dict(type='PromptTemplate', template='{input}'),
            retriever=dict(type='ZeroRetriever'),
            inferencer=dict(type='GenInferencer'),
        ),
    )
    cfg = ConfigDict(
        models=[dict(abbr='model-a')],
        datasets=[dataset_cfg],
        work_dir='.',
    )
    return CircularSummarizer(config=cfg,
                              dataset_abbrs=dataset_abbrs,
                              metric_types=['acc_1', 'perf_4'])


class TestCircularSummarizer(unittest.TestCase):

    def setUp(self):
        self.parsed_results = {
            'model-a': {
                'demo': {
                    'acc_1': 50.0,
                    'perf_4': 25.0
                }
            }
        }
        self.dataset_metrics = {'demo': ['acc_1', 'perf_4']}
        self.dataset_eval_mode = {'demo': 'gen'}

    def test_summarize_writes_circular_scores_to_csv(self):
        summarizer = _build_summarizer(dataset_abbrs=['demo'])
        with tempfile.TemporaryDirectory() as tmp:
            summarizer.work_dir = tmp
            result = Path(tmp) / 'results' / 'model-a' / 'demo.json'
            result.parent.mkdir(parents=True)
            result.write_text(
                json.dumps(self.parsed_results['model-a']['demo']))
            summarizer.summarize(output_path=str(Path(tmp) / 'table.txt'))
            with (Path(tmp) / 'table.csv').open() as file:
                table = list(csv.reader(file))

        self.assertEqual(table[0][:3], ['dataset', 'version', 'mode'])
        self.assertEqual(table[-1][0], 'demo')
        self.assertEqual(table[-1][-2:], ['50.00', '25.00'])

    def test_format_table_lists_every_dataset_when_none_is_required(self):
        summarizer = _build_summarizer(dataset_abbrs=None)

        table = summarizer._format_table(self.parsed_results,
                                         self.dataset_metrics,
                                         self.dataset_eval_mode)

        self.assertEqual([row[0] for row in table[2:]], ['demo'])

    def test_configured_subset_and_unavailable_metrics(self):
        summarizer = _build_summarizer(dataset_abbrs=[('demo', 'acc_1')])
        table = summarizer._format_table(self.parsed_results,
                                         self.dataset_metrics,
                                         self.dataset_eval_mode)
        self.assertEqual(table[-1][-2:], ['50.00', '25.00'])

        table = summarizer._format_table({'model-a': {
            'demo': {
                'other': 1
            }
        }}, {'demo': ['other']},
                                         self.dataset_eval_mode,
                                         skip_all_slash=True)
        self.assertEqual(len(table), 2)

    def test_format_table_skips_missing_rows_when_requested(self):
        summarizer = _build_summarizer(dataset_abbrs=['demo', 'absent'])

        kept = summarizer._format_table(
            self.parsed_results,
            self.dataset_metrics,
            self.dataset_eval_mode,
            required_dataset_abbrs=['demo', 'absent'])
        skipped = summarizer._format_table(
            self.parsed_results,
            self.dataset_metrics,
            self.dataset_eval_mode,
            required_dataset_abbrs=['demo', 'absent'],
            skip_all_slash=True)

        self.assertEqual([row[0] for row in kept[2:]], ['demo', 'absent'])
        self.assertEqual([row[0] for row in skipped[2:]], ['demo'])


if __name__ == '__main__':
    unittest.main()
