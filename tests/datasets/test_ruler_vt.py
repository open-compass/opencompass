"""Length budgeting in the RULER variable tracking generator."""

from unittest.mock import patch

import pytest

from opencompass.datasets.ruler.ruler_vt import RulerVtDataset


def _generate(lengths):
    # The first calls size the prompt, then the generator samples new chains.
    # A short fallback keeps the test finite even if a retry is unexpected.
    lengths = iter(lengths)
    with patch('tiktoken.encoding_for_model') as get_tokenizer:
        get_tokenizer.return_value.encode.side_effect = lambda _: range(
            next(lengths, 1))
        return RulerVtDataset.load(num_samples=1,
                                   tokens_to_generate=5,
                                   max_seq_length=30)


def test_retry_shortens_the_generated_prompt():
    # The 20-noise probe fits, but the new sample is one token too long.
    dataset = _generate([10, 20, 30, 26, 10])
    assert dataset[0]['prompt'].count('The grass is green.') == 10
    assert len(dataset[0]['answer']) == 5


def test_exact_fit_keeps_the_probed_noise_count():
    dataset = _generate([25, 25])
    assert dataset[0]['prompt'].count('The grass is green.') == 10


def test_oversized_minimum_prompt_fails():
    with pytest.raises(ValueError, match='max_seq_length'):
        _generate([10, 30, 26])
