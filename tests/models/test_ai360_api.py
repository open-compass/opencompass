"""Unit tests for the AI360GPT API wrapper."""

from unittest.mock import patch

from opencompass.models.ai360_api import AI360GPT


@patch('opencompass.models.ai360_api.requests.request')
def test_generate_forwards_max_out_len(mock_request):
    mock_request.return_value.status_code = 200
    mock_request.return_value.json.return_value = {
        'choices': [{'message': {'content': 'OK'}}],
    }
    model = AI360GPT(path='360gpt-test', key='test-key', retry=1)

    assert model.generate(['ping'], max_out_len=100) == ['OK']

    mock_request.assert_called_once()
    assert mock_request.call_args.kwargs['json']['max_tokens'] == 100
