from opencompass.models import MiniMaxChatCompletionV2

models = [
    dict(
        type=MiniMaxChatCompletionV2,
        abbr='minimax-m4',
        path='MiniMax-M4',
        key='ENV',
        url='https://api.minimax.io/v1/chat/completions',
        max_seq_len=1000000,
        max_out_len=262144,
        query_per_second=1,
        retry=10,
        batch_size=8,
    )
]
