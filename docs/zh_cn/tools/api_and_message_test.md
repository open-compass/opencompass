# 接口与消息格式测试

## API Model Tester

```bash
python tools/test_api_model.py path/to/model_config.py -n
```

`-n` 会跳过选择菜单，只测试配置中的第一个模型。它不限制请求数。工具用三种消息模板分别测试两条提示词。使用 `OpenAISDK` 时，顺利跑完一轮会发送 6 次 Chat Completions 请求，重试另计。托管服务可能对每次请求收费。

例如，测试 SpicyAPI 上的文本模型时，可将以下配置保存为 `hosted_chat.py`。将 `SPICY_MODEL` 设为完整的 API 模型 ID，`TOKENIZER_PATH` 设为与模型匹配的本地分词器目录。即使模型在远端运行，工具也需要在本地计算提示词长度。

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

设置好 `SPICY_API_KEY` 后，下面的命令只为本次测试指定 `OPENAI_API_KEY`。

```bash
OPENAI_API_KEY="$SPICY_API_KEY" python tools/test_api_model.py hosted_chat.py -n
```

请检查每种模板下的两条回复。内置提示词不能代替正式数据集的输入检查或并发测试。

## ChatML 格式检查

仓库的 `tools/chatml_format_test.py` 用于检查相关消息格式。运行前先查看当前参数：

```bash
python tools/chatml_format_test.py --help
```

## 测试顺序

1. 先直接调用一次接口，确认地址、模型 ID 和密钥，再运行测试工具。
2. 用 [Prompt Viewer](../prompt/debugging.md) 检查正式 Dataset 输入；
3. 小样本完整执行推理与评测；
4. 逐步增加内部 `max_workers` 和 Runner 并发；
5. 记录 429、超时、空回复、重试次数与实际费用。

密钥应通过环境变量或受控密钥文件提供，不要写入测试输出和 Git 配置。
