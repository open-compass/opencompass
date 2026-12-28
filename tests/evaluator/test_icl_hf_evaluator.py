import importlib.util
import sys
import unittest
from pathlib import Path
from types import ModuleType, SimpleNamespace
from unittest.mock import patch


class FakeRegistry:

    def register_module(self, *args, **kwargs):
        return lambda x: x


class TestAccwithDetailsEvaluator(unittest.TestCase):

    def setUp(self):
        evaluator_dir = (Path(__file__).resolve().parents[2] / 'opencompass' /
                         'openicl' / 'icl_evaluator')
        package_name = 'opencompass.openicl.icl_evaluator'
        package = ModuleType(package_name)
        package.__path__ = [str(evaluator_dir)]
        logger = SimpleNamespace(
            **{name: lambda *args, **kwargs: None
               for name in ('debug', 'info', 'warning', 'error')})
        modules = {
            'numpy': SimpleNamespace(),
            'evaluate': SimpleNamespace(),
            'datasets': SimpleNamespace(Dataset=object),
            'mmengine': ModuleType('mmengine'),
            'mmengine.config': SimpleNamespace(ConfigDict=dict),
            'scipy': ModuleType('scipy'),
            'scipy.stats': SimpleNamespace(hypergeom=object()),
            'opencompass.registry': SimpleNamespace(
                ICL_EVALUATORS=FakeRegistry(),
                TEXT_POSTPROCESSORS=FakeRegistry()),
            'opencompass.utils.logging': SimpleNamespace(
                get_logger=lambda name: logger),
            package_name: package,
        }
        self.module_patch = patch.dict(sys.modules, modules)
        self.module_patch.start()
        self.addCleanup(self.module_patch.stop)

        base_name = package_name + '.icl_base_evaluator'
        base_spec = importlib.util.spec_from_file_location(
            base_name, evaluator_dir / 'icl_base_evaluator.py')
        base_module = importlib.util.module_from_spec(base_spec)
        sys.modules[base_name] = base_module
        base_spec.loader.exec_module(base_module)

        spec = importlib.util.spec_from_file_location(
            'icl_hf_evaluator', evaluator_dir / 'icl_hf_evaluator.py')
        module = importlib.util.module_from_spec(spec)
        module.__package__ = package_name
        sys.modules['icl_hf_evaluator'] = module
        spec.loader.exec_module(module)
        self.evaluator = module.AccwithDetailsEvaluator()
        self.acc_evaluator = module.AccEvaluator()

    def test_mixed_string_int_labels_match_accuratevaluator(self):
        predictions, references = [1, 2], ['1', '2']
        labels = self.acc_evaluator._preprocess(predictions, references)
        self.assertEqual(labels['predictions'], labels['references'])
        result = self.evaluator.score(predictions, references, ['p1', 'p2'])
        self.assertEqual(result['accuracy'], 100.0)

    def test_string_labels_still_work(self):
        result = self.evaluator.score(['1', '2'], ['1', '2'], ['p1', 'p2'])
        self.assertEqual(result['accuracy'], 100.0)

    def test_empty_input_no_zero_division(self):
        result = self.evaluator.score([], [], [])
        self.assertEqual(result, {'accuracy': 0.0, 'details': {}})

    def test_details_preserve_original_values(self):
        predictions, references = [1], ['1']
        result = self.evaluator.score(predictions, references, ['p1'])
        detail = result['details']['0']
        self.assertIs(detail['pred'], predictions[0])
        self.assertIs(type(detail['pred']), int)
        self.assertIs(detail['refr'], references[0])
        self.assertEqual(detail['prompt'], 'p1')
        self.assertIs(detail['is_correct'], True)

    def test_mixed_matches_and_mismatches(self):
        result = self.evaluator.score(['1', 2], [1, '3'], ['p1', 'p2'])
        self.assertEqual(result['accuracy'], 50.0)
        self.assertIs(result['details']['0']['is_correct'], True)
        self.assertIs(result['details']['1']['is_correct'], False)

    def test_different_lengths_still_return_error(self):
        result = self.evaluator.score([1], [], ['p1'])
        self.assertEqual(result,
                         {'error': 'preds and refrs have different length.'})


if __name__ == '__main__':
    unittest.main()
