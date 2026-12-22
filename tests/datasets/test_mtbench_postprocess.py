import pytest

from opencompass.datasets.subjective.mtbench import post_process_mtbench
from opencompass.summarizers.subjective.mtbench import \
    post_process_mtbench_single

CASES = [
    ('The answer is accurate.\n\nRating: [[8]]', 8.0),
    ('The answer is accurate and well organised. [[8]]', 8.0),
    ('The answer is accurate.\n\n**Rating:** [[8]]', 8.0),
    ('The answer is accurate.\n\nRating: **[[8]]**', 8.0),
    ('Rating: [[ 7.5 ]]', 7.5),
    ('Rating: [[7]]\n\nThe second turn has an error, so I revise my rating.'
     '\nRating: [[4]]', 4.0),
    # a bracketed number in later text does not replace a labeled rating
    ('Rating: [[8]]\nExample output uses [[5]].', 8.0),
    ('_Rating:_ [[8]]\nExample output uses [[5]].', 8.0),
    ('**Rating**: [[8]]\nExample output uses [[5]].', 8.0),
    ('Rating: [[7]]\nI revise it.\nFinal rating: [[4]]\nSee [[9]].', 4.0),
    # without a label, a rating inside a sentence is still read
    ("Therefore, I would rate the assistant's response as a [[10]].", 10.0),
    ('Therefore, the rating is: [[2]].', 2.0),
    ('The answer does not follow the format.', None),
]


@pytest.mark.parametrize('judgement, expected', CASES)
def test_post_process_mtbench(judgement, expected):
    result = post_process_mtbench({'prediction': judgement})
    assert (result and result['score']) == expected


@pytest.mark.parametrize('judgement, expected', CASES)
def test_post_process_mtbench_single(judgement, expected):
    result = post_process_mtbench_single(judgement)
    assert (result and result['score']) == expected
