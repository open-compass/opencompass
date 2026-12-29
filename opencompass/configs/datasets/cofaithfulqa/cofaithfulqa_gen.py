from mmengine.config import read_base

with read_base():
    from .cofaithfulqa_hotpotqa_gen import cofaithfulqa_hotpotqa_datasets
    from .cofaithfulqa_natural_questions_gen import (
        cofaithfulqa_natural_questions_datasets,
    )
    from .cofaithfulqa_newsqa_gen import cofaithfulqa_newsqa_datasets
    from .cofaithfulqa_searchqa_gen import cofaithfulqa_searchqa_datasets
    from .cofaithfulqa_squad_gen import cofaithfulqa_squad_datasets
    from .cofaithfulqa_triviaqa_gen import cofaithfulqa_triviaqa_datasets

cofaithfulqa_datasets = (
    cofaithfulqa_hotpotqa_datasets
    + cofaithfulqa_newsqa_datasets
    + cofaithfulqa_natural_questions_datasets
    + cofaithfulqa_searchqa_datasets
    + cofaithfulqa_squad_datasets
    + cofaithfulqa_triviaqa_datasets
)
