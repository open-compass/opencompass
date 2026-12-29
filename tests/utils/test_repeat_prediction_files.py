"""Prediction file selection for repeat analysis."""

import json

from mmengine.config import ConfigDict

from opencompass.utils.repeat_analysis import _collect_predictions_by_benchmark


def _collect(tmp_path, benchmarks, stems):
    directory = tmp_path / 'predictions' / 'model'
    directory.mkdir(parents=True)
    for stem in stems:
        data = {'0': {'prediction': stem}}
        (directory / f'{stem}.json').write_text(json.dumps(data),
                                                encoding='utf-8')
    config = ConfigDict(work_dir=str(tmp_path),
                        models=[dict(abbr='model')],
                        datasets=[dict(abbr=name) for name in benchmarks])
    return _collect_predictions_by_benchmark(config)


def test_only_numbered_shards_of_the_requested_benchmark(tmp_path):
    grouped, missing = _collect(tmp_path, ['math'],
                                ['math_0', 'math_10', 'math_en', 'math_en_0'])
    assert not missing
    assert [r['text'] for r in grouped['math']] == ['math_0', 'math_10']


def test_sibling_benchmark_does_not_hide_missing_predictions(tmp_path):
    grouped, missing = _collect(tmp_path, ['math'], ['math_en_0'])
    assert not grouped
    assert [record['benchmark'] for record in missing] == ['math']


def test_shard_prefix_is_literal(tmp_path):
    grouped, missing = _collect(tmp_path, ['qa[en]'], ['qa[en]_0', 'qae_0'])
    assert not missing
    assert [r['text'] for r in grouped['qa[en]']] == ['qa[en]_0']


def test_unsharded_results_still_take_precedence(tmp_path):
    grouped, missing = _collect(tmp_path, ['math'], ['math', 'math_0'])
    assert not missing
    assert [r['text'] for r in grouped['math']] == ['math']


def test_configured_numeric_sibling_owns_its_exact_file(tmp_path):
    grouped, missing = _collect(tmp_path, ['math', 'math_10'],
                                ['math_0', 'math_10', 'math_10_0'])
    assert not missing
    assert [r['text'] for r in grouped['math']] == ['math_0']
    assert [r['text'] for r in grouped['math_10']] == ['math_10']


def test_numeric_sibling_does_not_hide_missing_base(tmp_path):
    grouped, missing = _collect(tmp_path, ['math_10', 'math'], ['math_10'])
    assert set(grouped) == {'math_10'}
    assert [record['benchmark'] for record in missing] == ['math']
