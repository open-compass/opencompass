_cofaithfulqa_subsets = [
    'cofaithfulqa_hotpotqa',
    'cofaithfulqa_newsqa',
    'cofaithfulqa_natural_questions',
    'cofaithfulqa_searchqa',
    'cofaithfulqa_squad',
    'cofaithfulqa_triviaqa',
]

_cofaithfulqa_metrics = ['ConR', 'MemR', 'MR']

# Equal-weight macro average across all 6 subsets for ConR, MemR, and MR
# (matching ParamMute NeurIPS 2025 Table 2, where MR is averaged across
# subsets rather than computed from the macro means).
cofaithfulqa_summary_groups = [
    dict(
        name='cofaithfulqa',
        subsets=[[subset, metric] for subset in _cofaithfulqa_subsets],
        metric=metric,
    ) for metric in _cofaithfulqa_metrics
]
