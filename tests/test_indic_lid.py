"""Optional indic LID pre-router: fallback-safe, romanized only."""
import os
import unittest
from unittest import mock

from rag.languages import (detect_language, resolve_reply_language,
                           resolve_reply_language_detail,
                           script_instruction)
from rag.lid import _Head, lid_status, route_language


def scores(**kw):
    base = {label: 0.0 for label in
            ("te-Latn", "hi-Latn", "ur-Latn", "bn-Latn", "sd-Latn",
             "en", "other")}
    base.update(kw)
    return lambda text: dict(base)


class RouteLanguageTests(unittest.TestCase):
    def test_explicit_wins(self):
        r = route_language("meeru ela unnaru", detect_language,
                           explicit="de",
                           scores_fn=scores(**{"te-Latn": 0.99}))
        self.assertEqual((r.code, r.source), ("de", "explicit"))

    def test_romanized_telugu_accepted_with_script(self):
        r = route_language("meeru ela unnaru bagunnara",
                           detect_language,
                           scores_fn=scores(**{"te-Latn": 0.9}))
        self.assertEqual((r.code, r.script, r.source),
                         ("te", "Latn", "indic-lid"))

    def test_hi_ur_latn_merged(self):
        r = route_language("aap kaise hain dost",
                           detect_language,
                           scores_fn=scores(**{"hi-Latn": 0.3,
                                               "ur-Latn": 0.3}))
        self.assertEqual(r.code, "hi")

    def test_low_confidence_falls_back(self):
        r = route_language("kemon achen apni", detect_language,
                           scores_fn=scores(**{"bn-Latn": 0.4,
                                               "en": 0.35}))
        self.assertEqual(r.source, "fallback-lowconf")
        self.assertEqual(r.code, detect_language("kemon achen apni"))

    def test_unsupported_sd_falls_back(self):
        r = route_language("tavhan kiyan aahiyo", detect_language,
                           scores_fn=scores(**{"sd-Latn": 0.95}))
        self.assertEqual(r.source, "fallback-lowconf")

    def test_native_script_never_calls_model(self):
        def boom(text):
            raise AssertionError("model must not be called")
        r = route_language("మీరు ఎలా ఉన్నారు", detect_language,
                           scores_fn=boom)
        self.assertEqual((r.code, r.script), ("te", "native"))

    def test_short_never_calls_model(self):
        def boom(text):
            raise AssertionError("model must not be called")
        r = route_language("hi", detect_language, scores_fn=boom)
        self.assertEqual(r.source, "fallback-short")

    def test_model_error_falls_back(self):
        def boom(text):
            raise TimeoutError
        r = route_language("meeru ela unnaru", detect_language,
                           scores_fn=boom)
        self.assertEqual((r.code, r.source),
                         ("te", "fallback-error"))

    def test_no_sidecar_unchanged(self):
        with mock.patch.dict(os.environ, {}, clear=False):
            os.environ.pop("KNOV_LID_URL", None)
            r = route_language("meeru ela unnaru", detect_language)
        self.assertEqual((r.code, r.source),
                         ("te", "fallback-no-model"))


class ResolveTests(unittest.TestCase):
    def test_unconfigured_matches_detector(self):
        with mock.patch.dict(os.environ, {}, clear=False):
            os.environ.pop("KNOV_LID_URL", None)
            self.assertEqual(
                resolve_reply_language("meeru ela unnaru"), "te")
            self.assertEqual(
                resolve_reply_language_detail("What is UPI?"),
                ("en", None))

    def test_picker_and_mention_still_win(self):
        self.assertEqual(
            resolve_reply_language_detail("meeru ela unnaru", "de"),
            ("de", None))
        self.assertEqual(
            resolve_reply_language("answer in Telugu please"), "te")

    def test_romanized_script_instruction(self):
        text = script_instruction("te", "Latn")
        self.assertIn("romanized Telugu", text)
        self.assertIn("Latin", text)
        self.assertIn("Telugu script", script_instruction("te"))


class HeadTests(unittest.TestCase):
    def test_head_probabilities(self):
        import rag.lid as lid
        head = _Head(os.path.join(os.path.dirname(lid.__file__),
                                  "lid_head.bin"))
        probs = head.scores([0.01] * 384)
        self.assertEqual(len(probs), 26)
        self.assertAlmostEqual(sum(probs.values()), 1.0, places=5)

    def test_head_rejects_bad_embedding(self):
        import rag.lid as lid
        head = _Head(os.path.join(os.path.dirname(lid.__file__),
                                  "lid_head.bin"))
        with self.assertRaises(ValueError):
            head.scores([0.0] * 10)

    def test_model_scores_accepts_nested_embedding(self):
        # Real llama-server (b13731) returns [[...384...]]; a flat
        # parser silently fell back on every call (found 2026-12-27
        # in sidecar end-to-end testing).
        import io
        import json
        import rag.lid as lid
        payload = json.dumps(
            [{"index": 0, "embedding": [[0.01] * 384]}]).encode()
        fake = io.BytesIO(payload)
        fake.__enter__ = lambda s: s
        fake.__exit__ = lambda s, *a: False
        with mock.patch.dict(
                os.environ, {"KNOV_LID_URL": "http://127.0.0.1:9"}), \
                mock.patch.object(lid.urllib.request, "urlopen",
                                  return_value=fake):
            probs = lid._model_scores("meeru ela unnaru")
        self.assertEqual(len(probs), 26)
        self.assertAlmostEqual(sum(probs.values()), 1.0, places=5)

    def test_status_hides_url(self):
        with mock.patch.dict(
                os.environ, {"KNOV_LID_URL": "http://127.0.0.1:9"}):
            status = lid_status()
        self.assertTrue(status["indic_lid_configured"])
        self.assertNotIn("127.0.0.1", str(status))


if __name__ == "__main__":
    unittest.main()
