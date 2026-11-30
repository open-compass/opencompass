"""Unit tests for the Gemini REST API wrapper."""

import json
from unittest.mock import patch

from opencompass.models.gemini_api import Gemini


@patch('opencompass.models.gemini_api.requests.post')
def test_generate_forwards_max_out_len(mock_post):
    mock_post.return_value.status_code = 200
    mock_post.return_value.json.return_value = {
        'candidates': [{
            'content': {
                'parts': [{'text': 'OK'}],
            },
        }],
    }
    model = Gemini(key='test-key', path='gemini-test', retry=1)

    assert model.generate(['Hello'], max_out_len=100) == ['OK']

    mock_post.assert_called_once()
    request_body = json.loads(mock_post.call_args.kwargs['data'])
    assert request_body['generationConfig']['maxOutputTokens'] == 100
