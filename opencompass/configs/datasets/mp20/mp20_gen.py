from mmengine.config import read_base

with read_base():
    from .mp20_rawprompt_gen import mp20_datasets  # noqa: F401, F403
