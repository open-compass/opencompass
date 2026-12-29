import time
import unittest

from opencompass.datasets.strategyqa import strategyqa_pred_postprocess

MULTI_PARAGRAPH = (
    'Genghis Khan and his descendants had a large number of children, which '
    'expanded his lineage. Julius Caesar had fewer known descendants.\n\n'
    'Estimates put his direct descendants at around 16 million.\n\n'
    'So the answer is yes')


class TestStrategyqaPredPostprocess(unittest.TestCase):

    def test_reads_the_verdict_from_the_last_paragraph(self):
        self.assertEqual(strategyqa_pred_postprocess(MULTI_PARAGRAPH), 'yes')

    def test_does_not_match_a_verdict_inside_a_word(self):
        # A word-boundary lookbehind keeps the "no" in "known" and the "yes" in
        # "eyes" from being read as verdicts.
        self.assertEqual(
            strategyqa_pred_postprocess(
                'Julius Caesar had fewer known descendants.'), '')
        self.assertEqual(strategyqa_pred_postprocess('Everyone has eyes.'), '')

    def test_does_not_match_a_verdict_at_the_start_of_a_longer_word(self):
        # The right-hand word boundary keeps the capitalised "No"/"Yes" that
        # opens "Not", "Nothing" or "Yesterday" out, even though the
        # sentence-opening rule accepts a capitalised verdict.
        for text, expected in (
            ('Not enough evidence, so yes.', 'yes'),
            ('Yesterday is irrelevant here. The answer is unclear.', ''),
            ('Nothing in the evidence supports it. '
             'The answer is unclear.', ''),
        ):
            with self.subTest(text=text):
                self.assertEqual(strategyqa_pred_postprocess(text), expected)

    def test_does_not_treat_no_one_as_a_verdict(self):
        # "no one" is a phrase, not an answer, with or without a marker.
        for text in ('No one knows.', 'There is no one here.',
                     'The answer is no one knows.'):
            with self.subTest(text=text):
                self.assertEqual(strategyqa_pred_postprocess(text), '')

    def test_does_not_treat_a_hyphenated_no_phrase_as_a_verdict(self):
        # The hyphenated form is guarded like the spaced form, with a plain
        # hyphen and with the Unicode hyphens a model may emit. The marker path
        # needs the same guard, since it does not go through the phrase check.
        for text in ('The answer is no-one knows.',
                     'The answer is no\u2010one knows.',
                     'The answer is no\u2011one knows.',
                     'The answer is no\u2212one knows.',
                     'The answer is no-longer clear.',
                     'The answer is no-more than that.'):
            with self.subTest(text=text):
                self.assertEqual(strategyqa_pred_postprocess(text), '')

    def test_reads_an_upper_case_sentence_opening_verdict(self):
        # An all-caps verdict is a capitalised verdict: main reads it too.
        for text, expected in (('YES IT IS.', 'yes'), ('YES.', 'yes'),
                               ('NO IT IS NOT.', 'no')):
            with self.subTest(text=text):
                self.assertEqual(strategyqa_pred_postprocess(text), expected)

    def test_no_doubt_is_not_a_verdict_in_either_case(self):
        # The guard applies before the sentence-opening rule, so the lower-case
        # phrase and the capitalised sentence agree.
        for text in ('no doubt', 'No doubt.', 'NO DOUBT.', 'no matter',
                     'No matter.'):
            with self.subTest(text=text):
                self.assertEqual(strategyqa_pred_postprocess(text), '')

    def test_reads_a_single_paragraph_verdict(self):
        self.assertEqual(strategyqa_pred_postprocess('The answer is no.'),
                         'no')

    def test_reads_a_verdict_followed_by_a_because_clause(self):
        self.assertEqual(
            strategyqa_pred_postprocess(
                'The answer is yes because cats have fur.'), 'yes')

    def test_reads_a_verdict_followed_by_an_explanatory_continuation(self):
        # A reason can follow the verdict without punctuation. The marker
        # accepts `The answer is yes since ...`, and the marker-less fallback
        # accepts the same continuations after a plain verdict.
        for text, expected in (
            ('The answer is yes since cats have fur.', 'yes'),
            ('The answer is yes as cats have fur.', 'yes'),
            ('The answer is yes for cats have fur.', 'yes'),
            ('The answer is yes due to their fur.', 'yes'),
            ('yes since cats have fur.', 'yes'),
            ('no as cats cannot fly.', 'no'),
            ('yes for cats have fur.', 'yes'),
            ('no due to their fur.', 'no'),
        ):
            with self.subTest(text=text):
                self.assertEqual(strategyqa_pred_postprocess(text), expected)

    def test_reads_a_verdict_followed_by_a_bare_continuation(self):
        # `indeed`, `and`, `given` and a percentage continue a verdict, while a
        # continuation that turns the phrase into uncertainty does not.
        for text, expected in (
            ('yes indeed.', 'yes'),
            ('no indeed.', 'no'),
            ('yes and cats have fur.', 'yes'),
            ('yes 100%.', 'yes'),
            ('no given the evidence.', 'no'),
            ('The answer is Yes indeed.', 'yes'),
        ):
            with self.subTest(text=text):
                self.assertEqual(strategyqa_pred_postprocess(text), expected)

    def test_reads_the_first_verdict_of_a_disjunction(self):
        # `yes or no` reads like `yes/no`: the first verdict is the answer.
        self.assertEqual(strategyqa_pred_postprocess('It could be yes or no.'),
                         'yes')
        self.assertEqual(
            strategyqa_pred_postprocess('The answer is yes or no.'), 'yes')
        self.assertEqual(strategyqa_pred_postprocess('It could be no or yes.'),
                         'no')

    def test_reads_a_verdict_followed_by_a_dash(self):
        for text in ('The answer is yes - because cats have fur.',
                     'The answer is yes — because cats have fur.',
                     'yes - because cats have fur.',
                     'yes — because cats have fur.'):
            with self.subTest(text=text):
                self.assertEqual(strategyqa_pred_postprocess(text), 'yes')

    def test_reads_a_verdict_followed_by_a_parenthetical(self):
        self.assertEqual(
            strategyqa_pred_postprocess(
                'The answer is yes (because cats have fur).'), 'yes')

    def test_reads_a_verdict_followed_by_a_bracketed_clause(self):
        self.assertEqual(
            strategyqa_pred_postprocess('yes [because cats have fur]'), 'yes')

    def test_reads_a_verdict_wrapped_in_backticks(self):
        self.assertEqual(strategyqa_pred_postprocess('`yes`'), 'yes')

    def test_reads_a_negated_verdict(self):
        self.assertEqual(strategyqa_pred_postprocess('The answer is not yes.'),
                         'no')

    def test_a_later_verdict_overrides_a_negated_one(self):
        text = 'The answer is not yes. The answer is yes.'
        self.assertEqual(strategyqa_pred_postprocess(text), 'yes')

    def test_a_later_negated_verdict_overrides_an_earlier_one(self):
        text = 'The answer is yes. The answer is not yes.'
        self.assertEqual(strategyqa_pred_postprocess(text), 'no')

    def test_reads_a_verdict_wrapped_in_curly_quotes(self):
        for text, expected in (('The answer is “yes”.',
                                'yes'), ('The answer is ‘no’.', 'no'),
                               ('“no”', 'no'), ('‘yes’', 'yes')):
            with self.subTest(text=text):
                self.assertEqual(strategyqa_pred_postprocess(text), expected)

    def test_reads_a_verdict_followed_by_full_width_punctuation(self):
        for text, expected in (('yes。', 'yes'), ('no！', 'no'), ('yes？', 'yes'),
                               ('yes；', 'yes'), ('yes：', 'yes'),
                               ('yes、', 'yes'), ('yes…', 'yes')):
            with self.subTest(text=text):
                self.assertEqual(strategyqa_pred_postprocess(text), expected)

    def test_reads_a_verdict_followed_by_a_full_width_separator(self):
        # Chinese and Japanese models write `yes，because ...`, wrap the
        # verdict in full-width brackets or quotes, or close a sentence with
        # `）` after a plain word.
        for text, expected in (
            ('yes，because cats have fur.', 'yes'),
            ('no，because cats have fur.', 'no'),
            ('（yes）', 'yes'),
            ('（no）', 'no'),
            ('「yes」', 'yes'),
            ('【yes】', 'yes'),
            ('『no』', 'no'),
            ('《yes》', 'yes'),
            ('yes）', 'yes'),
            ('yes】', 'yes'),
            ('yes」', 'yes'),
            ('yes』', 'yes'),
            ('yes》', 'yes'),
        ):
            with self.subTest(text=text):
                self.assertEqual(strategyqa_pred_postprocess(text), expected)

    def test_reads_a_sentence_opening_verdict_before_a_word(self):
        # main reads the first yes/no wherever it appears, so a capitalised
        # verdict that opens a sentence and is followed by an ordinary word is
        # an answer. A lower-case verdict still has to end its phrase, which
        # keeps `no longer clear` out.
        for text, expected in (('Yes indeed.', 'yes'), ('Yes it is.', 'yes'),
                               ('Yes of course.', 'yes'), ('No way.', 'no'),
                               ('No it is not.', 'no'), ('No sir.', 'no'),
                               ('So. Yes indeed.',
                                'yes'), ('Yes\ncats can fly.', 'yes')):
            with self.subTest(text=text):
                self.assertEqual(strategyqa_pred_postprocess(text), expected)
        self.assertEqual(
            strategyqa_pred_postprocess('The answer is no longer clear.'), '')

    def test_reads_a_lower_case_verdict_that_opens_a_sentence(self):
        # The sentence-opening rule does not depend on the case: `Answer: ...`
        # is not an `answer is` marker, so `Answer: yes it is possible.` has to
        # be read by the fallback, and main returns `yes` for it.
        for text, expected in (
            ('Answer: yes it is possible.', 'yes'),
            ('Answer: no it is not possible.', 'no'),
            ('yes it is possible', 'yes'),
            ('Question: does it fly? Answer: no it does not.', 'no'),
        ):
            with self.subTest(text=text):
                self.assertEqual(strategyqa_pred_postprocess(text), expected)

    def test_keeps_the_no_phrases_out_when_the_verdict_opens_a_sentence(self):
        # The phrase guard runs before the sentence-opening rule, so a
        # lower-case `no` that opens the text is not a verdict either.
        for text in ('no longer clear', 'No longer clear.', 'no doubt',
                     'No doubt.', 'no matter', 'No matter.',
                     'no more than that', 'No more than that.', 'no one knows',
                     'No one knows.'):
            with self.subTest(text=text):
                self.assertEqual(strategyqa_pred_postprocess(text), '')

    def test_reads_a_standalone_no_longer_or_no_more(self):
        # `No longer.` and `No more.` answer the question with no, as on main,
        # while the same words inside a phrase still do not.
        for text, expected in (('No longer.', 'no'), ('No more.', 'no'),
                               ('no more.', 'no'), ('No longer clear.', ''),
                               ('No more nonsense.', '')):
            with self.subTest(text=text):
                self.assertEqual(strategyqa_pred_postprocess(text), expected)

    def test_treats_a_hyphenated_no_one_like_no_one(self):
        for text in ('No-one knows.', 'no-one knows', 'There is no-one here.',
                     'No\u2010one knows.', 'No\u2011one knows.',
                     'No\u2212one knows.', 'There is no\u2011one here.'):
            with self.subTest(text=text):
                self.assertEqual(strategyqa_pred_postprocess(text), '')

    def test_keeps_a_hyphenated_yes_one_as_a_verdict(self):
        # The `no` phrase guards only apply to `no`, so a hyphenated `yes-one`
        # is a verdict with and without the marker. Both spellings agree.
        for text in ('yes-one of them.', 'The answer is yes-one of them.',
                     'yes\u2011one of them.'):
            with self.subTest(text=text):
                self.assertEqual(strategyqa_pred_postprocess(text), 'yes')

    def test_reads_no_way_with_and_without_the_marker(self):
        # `no way.` is a sentence-opening verdict whatever its case, so the
        # marker form and the bare form agree, and `No way to know.` reads like
        # `no way.`.
        for text in ('no way.', 'No way.', 'The answer is no way.',
                     'No way to know.'):
            with self.subTest(text=text):
                self.assertEqual(strategyqa_pred_postprocess(text), 'no')

    def test_reads_a_negated_verdict_through_a_reporting_verb(self):
        # A reporting verb between the negator and the verdict keeps the
        # negation in scope: `I cannot say yes.` states no.
        for text, expected in (
            ('I cannot say yes.', 'no'),
            ("I can't say yes.", 'no'),
            ('I cannot confirm yes.', 'no'),
            ('I cannot claim yes.', 'no'),
            ('I cannot state yes.', 'no'),
            ('I cannot tell yes.', 'no'),
            ('The answer is not yes.', 'no'),
            ('I cannot say no.', 'yes'),
            ('I can say yes.', 'yes'),
            ('The answer is not necessarily yes.', 'yes'),
        ):
            with self.subTest(text=text):
                self.assertEqual(strategyqa_pred_postprocess(text), expected)

    def test_reads_a_negated_verdict_across_a_short_gap(self):
        # The negator reaches the verdict through an adverb, a `that`, a comma
        # or a quote, so these read as no. A curly apostrophe counts like a
        # straight one, and `necessarily` still keeps the yes reading.
        for text, expected in (
            ('The answer is not "yes".', 'no'),
            ('I cannot really say yes.', 'no'),
            ('I cannot possibly say yes.', 'no'),
            ('I cannot confirm that yes.', 'no'),
            ('I cannot, honestly, say yes.', 'no'),
            ('I cannot say "yes".', 'no'),
            ('I cannot really say no.', 'yes'),
            ('I can\u2019t say yes.', 'no'),
            ('I can\u2019t really say yes.', 'no'),
            ('The answer is not necessarily yes.', 'yes'),
            ('It is not true that yes.', 'yes'),
        ):
            with self.subTest(text=text):
                self.assertEqual(strategyqa_pred_postprocess(text), expected)

    def test_reads_a_negated_predicate_as_no(self):
        # main reads the `no` inside `not` and `cannot`, so a negated predicate
        # with no verdict word answers no. The contracted negators and `never`
        # are no here too, although main returns '' for them (BC change). The
        # `no <phrase>` idioms and a verdict inside a longer word stay out.
        for text, expected in (
            ("That's not true.", 'no'),
            ('Cats cannot fly.', 'no'),
            ('It is not possible.', 'no'),
            ('There is no evidence that cats can fly.', 'no'),
            ('There is no way to know.', 'no'),
            ('Hamsters are not prey.', 'no'),
            ("It isn't true.", 'no'),
            ("It doesn't work that way.", 'no'),
            ("I didn't find any evidence.", 'no'),
            ("It won't work.", 'no'),
            ('It never happened.', 'no'),
            ('No one knows.', ''),
            ('There is no one here.', ''),
            ('No longer clear.', ''),
            ('No more than that.', ''),
            ('Everyone has eyes.', ''),
        ):
            with self.subTest(text=text):
                self.assertEqual(strategyqa_pred_postprocess(text), expected)

    def test_a_long_run_of_separators_returns_quickly(self):
        # The negation gap used to split a run of spaces in exponentially many
        # ways: 20 spaces took about 27 s, so one model output could stall the
        # whole evaluation. Both lengths must now return in milliseconds, and
        # the bounded gap covers commas and newlines too.
        for size in (20, 2000):
            gaps = (('spaces', ' '), ('commas', ','), ('newlines', '\n'))
            for label, gap in gaps:
                text = 'not' + gap * size + 'sure it is yes.'
                start = time.perf_counter()
                verdict = strategyqa_pred_postprocess(text)
                elapsed = time.perf_counter() - start
                self.assertEqual(verdict, 'yes')
                message = ('{} x {} took {:.3f} s, so the negation gap is '
                           'backtracking again').format(label, size, elapsed)
                self.assertLess(elapsed, 0.5, message)

    def test_a_long_gap_after_the_answer_marker_returns_quickly(self):
        # `answer\s+is\s*` used to be followed by a second `\s*`, so a long run
        # of spaces or newlines with no verdict after it split in quadratically
        # many ways: 32 KB took about 11 s, and 64 KB did not finish within
        # 15 s. The gap is a single run now, and a comma already splits it.
        for size in (2000, 32768):
            for label, text in (
                ('spaces', 'The answer is' + ' ' * size),
                ('newlines', 'The answer is' + '\n' * size),
                ('comma', 'The answer is,' + ' ' * size),
            ):
                start = time.perf_counter()
                verdict = strategyqa_pred_postprocess(text)
                elapsed = time.perf_counter() - start
                self.assertEqual(verdict, '')
                message = ('{} ({} bytes) took {:.3f} s, so the answer marker '
                           'is backtracking again').format(
                               label, size, elapsed)
                self.assertLess(elapsed, 0.5, message)

    def test_a_long_repeated_verdict_text_returns_quickly(self):
        # Every rejected verdict used to copy the whole prefix and search it
        # again, so `'x yes cats can fly.' * 5000` (95 KB) took about 5 s. The
        # sentence check now walks back over the whitespace run, and the
        # negation check only looks back over its bounded gap window, so a run
        # of negated verdicts in one sentence is linear too:
        # `'not yes, ' * 4000` used to take about 11 s.
        cases = (('x yes cats can fly.', ''), ('not yes, ', 'no'))
        for size in (1000, 5000):
            for unit, expected in cases:
                text = unit * size
                start = time.perf_counter()
                verdict = strategyqa_pred_postprocess(text)
                elapsed = time.perf_counter() - start
                self.assertEqual(verdict, expected)
                message = ('{!r} x {} ({} bytes) took {:.3f} s, so the '
                           'fallback is scanning the whole prefix '
                           'again').format(unit, size, len(text), elapsed)
                self.assertLess(elapsed, 0.5, message)

    def test_reads_a_negated_verdict_without_the_marker(self):
        # `cannot` is not a marker phrase, so the fallback has to read the
        # negation instead of returning the first `yes` it sees.
        text = 'The answer cannot be yes. It is no.'
        self.assertEqual(strategyqa_pred_postprocess(text), 'no')
        text = 'This is not a yes, it is a no.'
        self.assertEqual(strategyqa_pred_postprocess(text), 'no')

    def test_a_plain_verdict_after_a_negated_one_wins(self):
        # `not no` on its own reads as yes, but a model that restates the
        # answer in the next sentence means the restated verdict.
        self.assertEqual(
            strategyqa_pred_postprocess('It is not no. It is no.'), 'no')
        self.assertEqual(
            strategyqa_pred_postprocess('It is not yes. It is yes.'), 'yes')
        # Without a correction the negated reading still holds.
        self.assertEqual(strategyqa_pred_postprocess('It is not yes.'), 'no')
        self.assertEqual(strategyqa_pred_postprocess('It is not no.'), 'yes')

    def test_reads_a_verdict_followed_by_a_reason_on_the_next_line(self):
        # The marker path accepts a single newline, so the fallback does too
        # when the next line starts a new sentence.
        for text in ('yes\nThe reason is that cats have fur.',
                     'The answer is yes\nThe reason is that cats have fur.'):
            with self.subTest(text=text):
                self.assertEqual(strategyqa_pred_postprocess(text), 'yes')

    def test_does_not_end_a_phrase_at_a_wrapped_line(self):
        text = 'There is no\ndoubt. So yes.'
        self.assertEqual(strategyqa_pred_postprocess(text), 'yes')

    def test_reads_the_first_verdict_of_a_slashed_answer(self):
        self.assertEqual(strategyqa_pred_postprocess('yes/no'), 'yes')

    def test_ignores_a_longer_phrase_that_starts_with_no(self):
        text = ('The answer is yes.\n\n'
                'The answer is no longer clear.')
        self.assertEqual(strategyqa_pred_postprocess(text), 'yes')

    def test_does_not_treat_no_longer_as_a_verdict(self):
        self.assertEqual(
            strategyqa_pred_postprocess('The answer is no longer clear.'), '')

    def test_a_later_verdict_overrides_an_earlier_one(self):
        text = 'The answer is yes.\n\nThe answer is no.'
        self.assertEqual(strategyqa_pred_postprocess(text), 'no')

    def test_keeps_the_verdict_when_meta_text_follows(self):
        text = ('The answer is yes.\n\nThe answer is not obvious; '
                'it could be no.')
        self.assertEqual(strategyqa_pred_postprocess(text), 'yes')

    def test_uses_the_last_answer_marker(self):
        text = 'The answer is no.\n\nThe answer is yes.'
        self.assertEqual(strategyqa_pred_postprocess(text), 'yes')

    def test_does_not_let_reasoning_override_the_verdict(self):
        self.assertEqual(
            strategyqa_pred_postprocess('Yes. There is no doubt.'), 'yes')

    def test_reads_a_verdict_without_the_marker(self):
        text = 'Cats cannot fly.\n\nSo yes, they stay grounded.'
        self.assertEqual(strategyqa_pred_postprocess(text), 'yes')


if __name__ == '__main__':
    unittest.main()
