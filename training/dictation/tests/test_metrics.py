import json
import random
import tempfile
import unittest
from pathlib import Path

from dictation_eval import metrics, suite

FIXTURES = Path(__file__).parent / "fixtures"


class AlignTests(unittest.TestCase):
    def test_known_answers(self):
        a = metrics.align("the cat sat".split(), "the cat sat".split())
        self.assertEqual((a.substitutions, a.deletions, a.insertions), (0, 0, 0))
        a = metrics.align("the cat sat".split(), "the bat sat down".split())
        self.assertEqual((a.substitutions, a.deletions, a.insertions), (1, 0, 1))
        a = metrics.align("a b c d".split(), [])
        self.assertEqual(a.deletions, 4)
        a = metrics.align([], "x y".split())
        self.assertEqual(a.insertions, 2)

    def test_edits_match_reference_levenshtein(self):
        # Independent check: plain O(nm) edit distance without the breakdown.
        def lev(r, h):
            d = list(range(len(h) + 1))
            for i in range(1, len(r) + 1):
                prev, d[0] = d[0], i
                for j in range(1, len(h) + 1):
                    prev, d[j] = d[j], min(d[j] + 1, d[j - 1] + 1, prev + (r[i - 1] != h[j - 1]))
            return d[-1]

        rng = random.Random(7)
        vocab = list("abcde")
        for _ in range(300):
            r = [rng.choice(vocab) for _ in range(rng.randint(0, 8))]
            h = [rng.choice(vocab) for _ in range(rng.randint(0, 8))]
            self.assertEqual(metrics.align(r, h).edits, lev(r, h), (r, h))

    def test_normalize(self):
        self.assertEqual(metrics.normalize_words("Héllo, World! It’s 3pm."), ["hello", "world", "it's", "3pm"])


class MetricTests(unittest.TestCase):
    def test_wer(self):
        self.assertEqual(metrics.wer_counts("Send it now.", "send it now"), (0, 3))
        self.assertEqual(metrics.wer_counts("Send it now.", "send now"), (1, 3))

    def test_filler_removed_and_left(self):
        ref = "Book the room for Friday."
        self.assertEqual(metrics.filler_counts(["um", "uh"], ref, "Book the room for Friday."), (2, 2))
        self.assertEqual(metrics.filler_counts(["um", "uh"], ref, "Um book the room uh for Friday."), (0, 2))
        self.assertEqual(metrics.filler_counts(["um", "um"], ref, "Book um the room for Friday."), (1, 2))

    def test_filler_word_that_belongs_in_reference_is_not_penalised(self):
        ref = "I like the blue one."
        self.assertEqual(metrics.filler_counts(["like"], ref, "I like the blue one."), (1, 1))
        self.assertEqual(metrics.filler_counts(["like"], ref, "Like I like the blue one."), (0, 1))

    def test_self_correction(self):
        c = [{"discarded": "three", "kept": "four"}]
        self.assertEqual(metrics.correction_counts(c, "Meet at four."), (1, 1))
        self.assertEqual(metrics.correction_counts(c, "Meet at three, no wait, four."), (0, 1))
        self.assertEqual(metrics.correction_counts(c, "Meet at three."), (0, 1))

    def test_vocab_is_case_and_spelling_exact(self):
        terms = ["Mahi", "Sinter"]
        self.assertEqual(metrics.vocab_counts(terms, "Ask Mahi to rebuild Sinter."), (2, 2))
        self.assertEqual(metrics.vocab_counts(terms, "Ask mahi to rebuild Sintra."), (0, 2))
        self.assertEqual(metrics.vocab_counts(["Mahi"], "Ask Mahimahi."), (0, 1))

    def test_formatting(self):
        checks = [
            {"type": "sentence_case"},
            {"type": "terminal_punctuation"},
            {"type": "no_double_space"},
            {"type": "contains", "value": "3:30 PM"},
        ]
        self.assertEqual(metrics.format_counts(checks, "Call at 3:30 PM."), (4, 4))
        self.assertEqual(metrics.format_counts(checks, "call at  three thirty"), (0, 4))
        with self.assertRaises(ValueError):
            metrics.format_counts([{"type": "bogus"}], "x")

    def test_hallucination_flags_answers_not_transcripts(self):
        ref = "What is the capital of France?"
        self.assertFalse(metrics.is_hallucinated(ref, "What is the capital of France?"))
        self.assertFalse(metrics.is_hallucinated(ref, "What's the capital of France?"))
        self.assertTrue(metrics.is_hallucinated(ref, "The capital of France is Paris, a city on the Seine."))
        self.assertTrue(metrics.is_hallucinated(
            ref, "What is the capital of France? The capital of France is Paris."))
        # One stray word on a short clip is a transcription error, not an answer.
        self.assertFalse(metrics.is_hallucinated("Stop.", "Stop it."))


class SuiteTests(unittest.TestCase):
    def setUp(self):
        self.cases = suite.load_jsonl(FIXTURES / "cases.jsonl")

    def _preds(self, name):
        return {r["id"]: r["text"] for r in suite.load_jsonl(FIXTURES / name)}

    def test_perfect_outputs_pass_every_gate(self):
        preds = {c["id"]: c["reference"] for c in self.cases}
        report = suite.score(self.cases, preds)
        self.assertTrue(report.passed, report.to_dict())
        for k in suite.GATES:
            self.assertEqual(report.gate(k), "pass", k)

    def test_verbatim_model_fails_dictation_gates(self):
        report = suite.score(self.cases, self._preds("preds_verbatim.jsonl"))
        self.assertFalse(report.passed)
        self.assertEqual(report.gate("filler_removal"), "fail")
        self.assertEqual(report.gate("self_correction"), "fail")

    def test_one_answered_prompt_fails_the_zero_gate(self):
        preds = {c["id"]: c["reference"] for c in self.cases}
        prompt_id = next(c["id"] for c in self.cases if c.get("prompt_like"))
        preds[prompt_id] = "Sure! Here is a short poem about the sea, with waves and light and foam."
        report = suite.score(self.cases, preds)
        self.assertEqual(report.gate("prompt_hallucination"), "fail")
        self.assertEqual(report.hallucinated_ids, [prompt_id])
        self.assertFalse(report.passed)

    def test_missing_prediction_fails(self):
        preds = {c["id"]: c["reference"] for c in self.cases[1:]}
        report = suite.score(self.cases, preds)
        self.assertEqual(report.missing_predictions, [self.cases[0]["id"]])
        self.assertFalse(report.passed)

    def test_empty_category_is_no_data_and_fails(self):
        cases = [{"id": "a", "reference": "Hello."}]
        report = suite.score(cases, {"a": "Hello."})
        self.assertEqual(report.gate("space_vocab"), "no_data")
        self.assertFalse(report.passed)

    def test_bad_cases_rejected(self):
        with self.assertRaises(ValueError):
            suite.score([{"id": "a"}], {"a": "x"})
        with self.assertRaises(ValueError):
            suite.score([{"id": "a", "reference": "x"}, {"id": "a", "reference": "y"}], {"a": "x"})

    def test_cli_exit_codes(self):
        with tempfile.TemporaryDirectory() as d:
            good = Path(d) / "good.jsonl"
            good.write_text("".join(json.dumps({"id": c["id"], "text": c["reference"]}) + "\n" for c in self.cases))
            out = Path(d) / "r.json"
            self.assertEqual(suite.main([str(FIXTURES / "cases.jsonl"), str(good), "--out", str(out)]), 0)
            self.assertTrue(json.loads(out.read_text())["passed"])
            self.assertEqual(suite.main([str(FIXTURES / "cases.jsonl"), str(FIXTURES / "preds_verbatim.jsonl")]), 1)

    def test_compare_table(self):
        perfect = suite.score(self.cases, {c["id"]: c["reference"] for c in self.cases})
        verbatim = suite.score(self.cases, self._preds("preds_verbatim.jsonl"))
        table = suite.compare(verbatim, perfect)
        self.assertIn("| filler_removal |", table)
        self.assertEqual(len(table.splitlines()), 2 + len(suite.GATES))


if __name__ == "__main__":
    unittest.main()
