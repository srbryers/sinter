import random
import unittest

from dictation_data import build
from dictation_eval import metrics


def real_rows(n):
    return [{"id": f"r{i}", "audio": f"real/{i}.wav", "target": f"Real sentence number {i}.", "source": "test"}
            for i in range(n)]


def clean_rows(n):
    return [{"text": f"Please schedule the planning meeting for slot {i} tomorrow."} for i in range(n)]


class MessifyTests(unittest.TestCase):
    def test_annotations_match_script_and_target_stays_clean(self):
        rng = random.Random(1)
        text = "Please schedule the planning meeting tomorrow morning."
        for _ in range(200):
            m = build.messify(text, rng, filler_rate=0.3, correction_rate=1.0)
            self.assertEqual(m["target"], text)
            spoken = metrics.normalize_words(m["spoken"])
            for f in m["fillers"]:
                self.assertIn(" ".join(metrics.normalize_words(f)), " ".join(spoken))
            for c in m["corrections"]:
                self.assertIn(" ".join(metrics.normalize_words(c["discarded"])), " ".join(spoken))
            # The clean target scores as a perfect dictation of its own script.
            self.assertEqual(metrics.correction_counts(m["corrections"], text)[0], len(m["corrections"]))
            removed, total = metrics.filler_counts(m["fillers"], text, text)
            self.assertEqual(removed, total)

    def test_deterministic_for_seed(self):
        a = build.build(real_rows(10), clean_rows(20), [], seed=3)
        b = build.build(real_rows(10), clean_rows(20), [], seed=3)
        self.assertEqual(a, b)


class MixTests(unittest.TestCase):
    def test_real_fraction_never_below_half(self):
        for n_real, n_clean in [(1, 100), (10, 3), (7, 7), (13, 1000)]:
            rows = build.build(real_rows(n_real), clean_rows(n_clean), [])
            self.assertGreaterEqual(build.check_mix(rows), build.MIN_REAL_FRACTION)

    def test_synthetic_capped_to_real_count(self):
        rows = build.build(real_rows(10), clean_rows(100), [])
        self.assertEqual(sum(r["kind"] == "synthetic" for r in rows), 10)

    def test_check_mix_rejects_low_real(self):
        rows = [{"kind": "real"}] + [{"kind": "synthetic"}] * 2
        with self.assertRaises(build.MixError):
            build.check_mix(rows)
        with self.assertRaises(build.MixError):
            build.check_mix([])

    def test_no_real_speech_is_an_error(self):
        with self.assertRaises(build.MixError):
            build.build([], clean_rows(10), [])

    def test_eval_leak_by_text_rejected(self):
        eval_cases = [{"id": "e", "reference": "real sentence number 2"}]
        with self.assertRaises(build.MixError):
            build.build(real_rows(5), [], eval_cases)

    def test_eval_leak_by_audio_rejected(self):
        eval_cases = [{"id": "e", "audio": "real/0.wav", "reference": "Something else."}]
        with self.assertRaises(build.MixError):
            build.build(real_rows(5), [], eval_cases)

    def test_real_row_missing_source_rejected(self):
        with self.assertRaises(build.MixError):
            build.build([{"audio": "a.wav", "target": "x"}], [], [])


if __name__ == "__main__":
    unittest.main()
