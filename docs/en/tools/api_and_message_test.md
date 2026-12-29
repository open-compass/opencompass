# Testing APIs and Message Formats

## API Model Tester

```bash
python tools/test_api_model.py path/to/model_config.py -n
```

The `-n` flag skips the selection menu and tests only the first model in the config. The tester runs two prompts with each of three message templates. With `OpenAISDK`, that adds up to six Chat Completions requests, plus any retries. A hosted service may charge for each request.

For example, save this as `hosted_chat.py` to test a SpicyAPI text model. Set `SPICY_MODEL` to its full API model ID and `TOKENIZER_PATH` to a matching local tokenizer directory. The tester uses the tokenizer to measure prompt lengths, even when generation runs remotely.

```python
import os

from opencompass.models import OpenAISDK

models = [
    dict(
        type=OpenAISDK,
        abbr='hosted-chat',
        path=os.environ['SPICY_MODEL'],
        tokenizer_path=os.environ['TOKENIZER_PATH'],
        openai_api_base='https://api.spicyapi.ai/v1',
        key='ENV',
        max_workers=1,
    ),
]
```

Once you set `SPICY_API_KEY`, the following command sets `OPENAI_API_KEY` for the tester process only.

```bash
OPENAI_API_KEY="$SPICY_API_KEY" python tools/test_api_model.py hosted_chat.py -n
```

Check both responses for each template. The built-in prompts do not test the actual dataset prompt or concurrency limits.

## ChatML Format Check

The repository's `tools/chatml_format_test.py` checks the relevant message format. Inspect its current arguments before running it:

```bash
python tools/chatml_format_test.py --help
```

## Recommended Test Order

1. Make one direct request to verify the endpoint, model ID, and key before running the tester.
2. Inspect the actual Dataset input with [Prompt Viewer](../prompt/debugging.md).
3. Run inference and evaluation end to end on a small sample.
4. Gradually increase the internal `max_workers` and Runner concurrency.
5. Record 429 responses, timeouts, empty replies, retry counts, and actual cost.

Provide keys through environment variables or a controlled secrets file. Do not write them to test output or Git configuration.
