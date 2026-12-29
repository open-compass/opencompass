import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import MagicMock

from opencompass.openicl.icl_inferencer import ChatMLInferencer, GenInferencer
from opencompass.openicl.icl_inferencer.icl_base_inferencer import \
    GenInferencerOutputHandler


class TestGenerationResume(unittest.TestCase):

    def _check_resume(self, cls, completed, expected_batches):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        prompts = [f'q{i}' for i in range(5)]
        golds = [f'g{i}' for i in range(5)]
        handler = GenInferencerOutputHandler()
        for i in completed:
            handler.save_results(prompts[i], f'old-q{i}', i, gold=golds[i])
        handler.write_to_jsonl(directory.name, 'tmp_results.jsonl')

        model = MagicMock(is_api=True, generation_kwargs={})
        model.parse_template.side_effect = lambda items, mode: items
        model.generate_from_template.side_effect = lambda items, **kwargs: [
            'new-' + item for item in items
        ]
        inferencer = cls(model=model,
                         max_out_len=16,
                         batch_size=2,
                         output_json_filepath=directory.name,
                         output_json_filename='results.json')
        retriever = MagicMock()
        retriever.dataset_reader.output_column = 'gold'
        retriever.dataset_reader.dataset = {'test': {'gold': golds}}
        if cls is GenInferencer:
            inferencer.get_generation_prompt_list_from_retriever_indices = (
                MagicMock(return_value=prompts))
        else:
            inferencer._get_prompt_list_and_gold_ans = MagicMock(
                return_value=(prompts, golds))

        predictions = inferencer.inference(retriever)
        calls = model.generate_from_template.call_args_list
        self.assertEqual([list(call.args[0]) for call in calls],
                         expected_batches)
        expected = [('old-' if i in completed else 'new-') + prompt
                    for i, prompt in enumerate(prompts)]
        self.assertEqual(predictions, expected)
        path = Path(directory.name, 'results.json')
        saved = json.loads(path.read_text(encoding='utf-8'))
        self.assertEqual(
            saved, {
                str(i): dict(origin_prompt=prompts[i],
                             prediction=expected[i],
                             gold=golds[i])
                for i in range(len(prompts))
            })
        self.assertFalse(path.with_name('tmp_results.jsonl').exists())

    def test_resume_sparse_checkpoint_across_batches(self):
        for cls in (GenInferencer, ChatMLInferencer):
            with self.subTest(inferencer=cls):
                self._check_resume(cls, [3, 1], [['q0', 'q2'], ['q4']])

    def test_resume_complete_checkpoint_in_dataset_order(self):
        for cls in (GenInferencer, ChatMLInferencer):
            with self.subTest(inferencer=cls):
                self._check_resume(cls, [3, 1, 0, 4, 2], [])

    def test_second_interruption_saves_by_completed_count(self):
        with tempfile.TemporaryDirectory() as directory:
            handler = GenInferencerOutputHandler()
            handler.save_results('q2', 'old-q2', 2)
            handler.write_to_jsonl(directory, 'tmp_results.jsonl')

            model = MagicMock(is_api=True, generation_kwargs={})
            model.parse_template.side_effect = lambda items, mode: items
            error = RuntimeError('interrupted')
            model.generate_from_template.side_effect = [['new-q0'], error]
            inferencer = GenInferencer(model=model,
                                       max_out_len=16,
                                       save_every=2,
                                       output_json_filepath=directory,
                                       output_json_filename='results.json')
            inferencer.get_generation_prompt_list_from_retriever_indices = (
                MagicMock(return_value=['q0', 'q1', 'q2']))
            retriever = MagicMock()
            retriever.dataset_reader.output_column = None
            with self.assertRaisesRegex(RuntimeError, 'interrupted'):
                inferencer.inference(retriever)

            checkpoint = Path(directory, 'tmp_results.jsonl')
            with checkpoint.open(encoding='utf-8') as stream:
                rows = [json.loads(line) for line in stream]
            self.assertEqual([row['idx'] for row in rows], ['2', '0'])
            self.assertEqual(rows[1]['origin_prompt'], 'q0')
            self.assertNotIn('gold', rows[1])
