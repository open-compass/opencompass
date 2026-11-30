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
