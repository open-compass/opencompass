from mmengine.config import read_base

with read_base():
    from .flores_gen_a4d080 import flores_datasets  # noqa: F401, F403
