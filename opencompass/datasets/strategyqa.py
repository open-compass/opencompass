import json
import re
from os import environ

from datasets import Dataset

from opencompass.registry import LOAD_DATASET, TEXT_POSTPROCESSORS
from opencompass.utils import get_data_path

from .base import BaseDataset

# A verdict normally ends its phrase: `no.` is a verdict, while
# `no longer clear` is not. Besides sentence punctuation, a closing bracket,
# quote or backtick, a slash, a dash or an explanatory continuation can follow
# the verdict: `yes (because ...)`, `yes [because ...]`, `` `yes` ``,
# `yes - because ...`, `yes since cats have fur.`, `yes or no`.
# The continuations are `because`, `since`, `as`, `for`, `due to`, `indeed`,
# `and`, `or` and `given`. A number after whitespace ends the phrase too, so
# `yes 100%` is a verdict: the digit is the separator, not the `%`. Curly
# quotes and the full-width punctuation produced by Chinese and Japanese models
# end a phrase too: `The answer is “yes”.`, `yes。`, `yes，because ...`,
# `（yes）`, `「yes」`.
_VERDICT_SEPARATOR = (
    r"[.,!?;:/)\]}\"'`*(\[。！？；：、…“”‘’，）】」』》]"
    r"|[-\u2010\u2011\u2012\u2013\u2014\u2212]"
    r"|(?i:because|since|as|for|due\s+to|indeed|and|or|given)\b"
    r"|(?<=\s)\d|$")
# After an `answer is` marker the verdict is the answer even when a reason
# follows (`The answer is yes since cats have fur.`). Only a continuation that
# turns the phrase into uncertainty (`no longer clear`, `no doubt`,
# `no matter`, `no more`, `no one`) is not a verdict. "answer is not yes" is a
# negative verdict, so the marker carries the negation instead of being a
# separate early return. The phrase starts with `no`, so the guard sits on the
# `no` alternative: `yes-one` is still a verdict. The phrase may be hyphenated
# (`no-one`, `no‑one`), as in the guards below.
_ANSWER_MARKER = re.compile(
    r'answer\s+is\s*(not\s+)?(?:[:,]\s*)?'
    r'(yes\b|no\b(?![\s\-\u2010\u2011\u2012\u2212]+'
    r'(?:longer|doubt|matter|more|one)\b))', re.IGNORECASE)
# A verdict is a whole word: the lookbehind keeps the `no` in `not` or `known`
# out, and the lookahead keeps the `No` in `Not`, `Nothing` or `Yesterday` out
# even when the sentence-opening rule would accept the verdict.
_VERDICT_WORD = re.compile(r'(?<![A-Za-z])(?i:yes|no)(?![A-Za-z])')
# `no doubt`, `no matter` and `no one` are idioms that start a longer phrase
# instead of answering the question. The guard runs before the sentence-opening
# rule, so `no doubt` and `No doubt.` stay non-verdicts, and the hyphenated
# `No-one knows.` reads like `No one knows.` in every hyphen spelling
# (`No‑one`, `No−one`).
_NON_VERDICT_FOLLOW = re.compile(
    r'(?:\s+|[-\u2010\u2011\u2012\u2212])(?:doubt|matter|one)\b',
    re.IGNORECASE)
# `no longer ...` and `no more ...` carry the phrase on (`no longer clear`),
# but `No longer.` and `No more.` on their own are answers, so the guard only
# holds while the phrase does not end where it starts.
_NON_VERDICT_CARRY_ON = re.compile(
    r'(?:\s+|[-\u2010\u2011\u2012\u2212])(?:longer|more)\b', re.IGNORECASE)
# A verdict that opens a sentence can be followed by ordinary words, whatever
# its case: `Yes indeed.`, `YES IT IS.`, `No way.`, `No it is not.` and
# `yes it is possible` are answers, not phrases such as `no longer clear`. A
# verdict inside a sentence keeps needing a separator. `_opens_sentence` below
# reads the boundary directly instead of re-running this test with a regex.
_SENTENCE_SEPARATORS = frozenset('.!?;:。！？；：')
# A verdict negated in the same sentence states the opposite: `The answer
# cannot be yes.`, `This is not a yes, ...` and `I cannot say yes.` all mean
# no. Only a negator that directly scopes the verdict, possibly through a
# short gap, counts, so `not necessarily yes` keeps its `yes` reading. The gap
# holds a reporting verb (`I cannot confirm that yes.`), a `that`, an adverb
# that keeps the negation strong (`I cannot really say yes.`), a comma
# (`I cannot, honestly, say yes.`) or a quote (`The answer is not "yes".`).
# `necessarily` is deliberately absent: it weakens the negation instead of
# carrying it.
_NEGATION_FILLER = (
    r'be|a|an|the|that|say|confirm|claim|state|tell|answer|really|possibly|'
    r'honestly|actually|truly|certainly|probably|definitely|clearly|'
    r'obviously|simply|even|ever')
# The gap is bounded: an unbounded `[\s,，]+ ... [\s,，]*` repeated by `*`
# splits a run of spaces or commas in exponentially many ways, so a model
# output such as `not` + 20 spaces + `sure it is yes.` takes tens of seconds
# and blocks the evaluation. Three bounded gaps keep the reach short
# without the backtracking, and `{1,3}`/`{0,4}` work on Python 3.9 (no
# possessive quantifiers).
_NEGATION_SCOPE = re.compile(
    r"(?:\b(?:cannot|can['’]t|not|never|isn['’]t|aren['’]t|wasn['’]t|"
    r"weren['’]t|don['’]t|doesn['’]t|didn['’]t|couldn['’]t|wouldn['’]t|"
    r"shouldn['’]t|won['’]t)"
    r'(?:[\s,，]{1,3}(?:[“”‘’"\'`]?(?:' + _NEGATION_FILLER + r')\b)?'
    r'[\s,，]{0,4}){0,3}'
    r'[“”‘’"\'`]?\s*)$', re.IGNORECASE)
# A text with no verdict word still answers no when it negates a predicate.
# main reaches that through the `no` inside `not` and `cannot` (`That's not
# true.`, `Cats cannot fly.`) and through `there is no ...`, but it returns ''
# for the contracted negators and `never` (`It isn't true.`, `It won't work.`),
# which this rule now reads as no. That widening is listed in the BC table of
# the PR rather than described as matching main. Only whole negators count,
# and the `no <phrase>` idioms stay out, so `No one knows.` and `no doubt` keep
# their empty reading while `There is no evidence ...` is no.
_NEGATED_PREDICATE = re.compile(
    r"\b(?:not|never|cannot|can['’]t|isn['’]t|aren['’]t|wasn['’]t|"
    r"weren['’]t|don['’]t|doesn['’]t|didn['’]t|couldn['’]t|wouldn['’]t|"
    r"shouldn['’]t|won['’]t)\b", re.IGNORECASE)
_THERE_IS_NO = re.compile(
    r'\bthere\s+(?:is|are|was|were)\s+no\b'
    r'(?![\s\-\u2010\u2011\u2012\u2212]+(?:longer|doubt|matter|more|one)\b)',
    re.IGNORECASE)


def _closes_phrase(rest: str) -> bool:
    """Whether the text starting at ``rest`` ends a verdict's phrase."""
    return re.match(r'\s*(?:' + _VERDICT_SEPARATOR + r')', rest) is not None


# The bounded gap above spans at most about 60 characters: three repetitions
# of up to 3 separators, a filler of at most 10 characters and 4 separators,
# plus the negator and a quote. A negator further back cannot scope the
# verdict, so `_is_negated` only looks at this window. Slicing `text[:start]`
# and splitting it into sentences instead made a long output with many
# negated verdicts quadratic (`'not yes, ' * 4000` took about 11 s), because
# every verdict copied and rescanned the whole prefix.
_NEGATION_LOOKBACK = 96


def _opens_sentence(text: str, start: int, blank: bool = False) -> bool:
    """Whether ``start`` follows a sentence boundary.

    ``blank`` also accepts a prefix that holds only whitespace, which is what
    the clause check below needs. The check walks back over the whitespace
    run instead of matching a ``$``-anchored regex against ``text[:start]``:
    the slice and the search scan the whole prefix for every verdict, so a
    long output with many verdicts is quadratic
    (``'x yes cats can fly.' * 5000`` takes about 5 s).
    """
    index = start - 1
    newline = False
    while index >= 0 and text[index].isspace():
        if text[index] == '\n':
            newline = True
        index -= 1
    if index < 0:
        return blank or start == 0 or newline
    return text[index] in _SENTENCE_SEPARATORS or newline


def _ends_phrase(text: str, start: int, end: int) -> bool:
    """Whether the verdict spanning ``start``-``end`` closes its phrase."""
    rest = text[end:]
    # The phrases below all start with `no`, so the guards only apply there.
    if text[start:end].lower() == 'no':
        if _NON_VERDICT_FOLLOW.match(rest):
            return False
        carry_on = _NON_VERDICT_CARRY_ON.match(rest)
        if carry_on and not _closes_phrase(rest[carry_on.end():]):
            return False
    if _closes_phrase(rest):
        return True
    # A verdict that opens a sentence is an answer even when an ordinary word
    # follows it (`Yes indeed.`, `YES IT IS.`, `Answer: yes it is possible.`),
    # while the same words after a verdict inside a sentence still have to end
    # its phrase so `no longer clear` is not a verdict.
    if _opens_sentence(text, start):
        return True
    # A wrapped line is normally a continuation (`There is no\ndoubt.`), so it
    # only ends the phrase when the next line starts a new sentence or when
    # the verdict itself opens a clause (`yes\nThe reason ...`).
    if not re.match(r'[ \t]*\r?\n', rest):
        return False
    next_line = re.sub(r'^[ \t]*\r?\n', '', rest)
    if re.match(r'[ \t]*(?:[A-Z0-9]|\r?\n|$)', next_line):
        return True
    return _opens_sentence(text, start, blank=True)


def _is_negated(text: str, start: int) -> bool:
    """Whether a negator directly scopes the verdict at ``start``."""
    index = start - 1
    while index >= 0 and text[index].isspace():
        index -= 1
    window_start = max(0, index + 1 - _NEGATION_LOOKBACK)
    return _NEGATION_SCOPE.search(text[window_start:start]) is not None


@TEXT_POSTPROCESSORS.register_module('strategyqa')
def strategyqa_pred_postprocess(text: str) -> str:
    # An explicit "answer is yes/no" is the verdict, and the last one wins: a
    # model that corrects itself ends with the answer it wants. Without a
    # marker, the first plain verdict is, since later ones sit in the
    # reasoning. A negated verdict only holds while no plain verdict follows.
    markers = list(_ANSWER_MARKER.finditer(text))
    if markers:
        marker = markers[-1]
        verdict = marker.group(2).lower()
        if marker.group(1):
            verdict = 'no' if verdict == 'yes' else 'yes'
        return verdict
    negated_verdict = ''
    for match in _VERDICT_WORD.finditer(text):
        if not _ends_phrase(text, match.start(), match.end()):
            continue
        verdict = match.group(0).lower()
        if _is_negated(text, match.start()):
            # A negated verdict can be corrected by a later sentence:
            # `It is not no. It is no.` means no. Keep the negated reading as
            # a fallback and let a later plain verdict win.
            if not negated_verdict:
                negated_verdict = 'no' if verdict == 'yes' else 'yes'
            continue
        return verdict
    if negated_verdict:
        return negated_verdict
    # A negated predicate with no verdict word answers no: `That's not true.`,
    # `Cats cannot fly.`, `It is not possible.` and `There is no evidence ...`
    # match main, while `It isn't true.` and `It never happened.` change main's
    # '' to no (see the BC table in the PR).
    if _NEGATED_PREDICATE.search(text) or _THERE_IS_NO.search(text):
        return 'no'
    return ''


@TEXT_POSTPROCESSORS.register_module('strategyqa_dataset')
def strategyqa_dataset_postprocess(text: str) -> str:
    return 'yes' if str(text) == 'True' else 'no'


@LOAD_DATASET.register_module()
class StrategyQADataset(BaseDataset):

    @staticmethod
    def load(path):
        path = get_data_path(path)

        if environ.get('DATASET_SOURCE') == 'ModelScope':
            from modelscope import MsDataset
            dataset = MsDataset.load(path, split='train')
        else:
            with open(path, 'r', encoding='utf-8') as f:
                dataset = json.load(f)
            dataset = Dataset.from_list(dataset)
        return dataset
