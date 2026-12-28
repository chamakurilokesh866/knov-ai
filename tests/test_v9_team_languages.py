"""v9: Agent Team, Compare, Trust Panel, Export, Indian languages."""

from __future__ import annotations

import base64
import os
import unittest

for _key in list(os.environ):
    if "API_KEY" in _key or _key.startswith(
            ("SUPABASE", "PERPLEXITY", "DECIDER", "WHATSAPP")):
        del os.environ[_key]
os.environ.setdefault("WISENTRY_DB_PATH", "/tmp/knov-v9-test.db")

from rag.features import (  # noqa: E402
    export_markdown, export_pdf, export_share_card, trust_panel,
    truth_score)
from rag.languages import (  # noqa: E402
    INDIAN_LANGUAGE_CODES, LANGUAGE_CODES, detect_language,
    public_languages, suggestions_for, template, tts_locale)
from rag.router import classify  # noqa: E402
from rag.ui import INDEX_HTML  # noqa: E402
from rag.web import RagWebApp  # noqa: E402


class LanguageDetectionTests(unittest.TestCase):
    def test_all_languages_registered(self):
        self.assertEqual(
            set(LANGUAGE_CODES),
            {"en", "de", "hi", "te", "ta", "kn", "ml", "mr", "bn",
             "gu", "pa", "or", "as", "ur", "sa", "mai", "ks",
             "sat", "ne", "doi", "kok", "mni", "sd", "brx"})
        self.assertEqual(len(INDIAN_LANGUAGE_CODES), 22)
        self.assertEqual(len(public_languages()), 24)
        for code in LANGUAGE_CODES:
            self.assertTrue(tts_locale(code))
            self.assertTrue(template(code, "greeting"))
            self.assertGreaterEqual(len(suggestions_for(code)), 4)

    def test_script_detection(self):
        cases = {
            "नमस्ते आप कैसे हैं": "hi",
            "नमस्कार तुम्ही कसे आहात": "mr",
            "संस्कृतम् भवति कथम्": "sa",
            "నేను బాగున్నాను": "te",
            "நான் நன்றாக இருக்கிறேன்": "ta",
            "ನಾನು ಚೆನ್ನಾಗಿದ್ದೇನೆ": "kn",
            "ഞാൻ സുഖമായിരിക്കുന്നു": "ml",
            "আমি কেমন আছি": "bn",
            "હું કેમ છું": "gu",
            "ਮੈਂ ਕਿਵੇਂ ਹਾਂ": "pa",
            "ମୁଁ କେମିତି ଅଛି": "or",
            "মই কেনে আছোঁ": "as",
            "اردو میں جواب دیں": "ur",
            "Wie geht es dir heute": "de",
            "How are you today": "en",
        }
        for text, expected in cases.items():
            self.assertEqual(detect_language(text), expected, text)

    def test_transliteration_detection(self):
        cases = {
            "ela unnaru meeru": "te",
            "kaise ho aap": "hi",
            "eppadi irukkinga": "ta",
            "hegiddira neevu": "kn",
            "sukhamano ningal": "ml",
            "kemon achen apni": "bn",
            "kem cho tame": "gu",
        }
        for text, expected in cases.items():
            self.assertEqual(detect_language(text), expected, text)

    def test_native_greeting_routing(self):
        for text, lang in [("నమస్కారం", "te"), ("வணக்கம்", "ta"),
                           ("नमस्ते", "hi"), ("السلام علیکم", "ur")]:
            route = classify(text)
            self.assertEqual(route.intent, "greeting", text)
            self.assertEqual(route.language, lang, text)


class TrustExportTests(unittest.TestCase):
    def test_trust_panel_combines_scores(self):
        truth = truth_score(
            mode="extractive", confidence=0.9,
            citations=[{"source": "checked"}], abstained=False,
            answer="Paris is the capital.")
        panel = trust_panel(truth, decision_confidence=0.8,
                            memory_used=["fact"],
                            active_agent="WiseNtry-1B")
        self.assertEqual(panel["level"], "cited")
        self.assertEqual(panel["decision_confidence_pct"], 80)
        self.assertEqual(panel["memory_count"], 1)
        self.assertIn("1 citation(s)", panel["summary"])
        self.assertIn("Routing confidence 80%", panel["summary"])
        self.assertNotIn(".md", panel["summary"])

    def test_exports(self):
        md = export_markdown("Q?", "Answer.", trust={
            "summary": "1 citation(s)", "verdict": "Grounded"})
        self.assertIn("# Q?", md)
        self.assertIn("1 citation(s)", md)
        pdf = export_pdf("Q?", "Hello (world) " * 60)
        self.assertTrue(pdf.startswith(b"%PDF-1.4"))
        self.assertIn(b"%%EOF", pdf)
        card = export_share_card("<script>", "<b>x</b>")
        self.assertNotIn("<script>", card)
        self.assertIn("&lt;b&gt;", card)


class WebV9Tests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = RagWebApp.from_directories(
            "data/corpus", "data/datasets")

    def test_health_languages_and_features(self):
        features = self.app.health()["features"]
        self.assertEqual(features["languages"], list(LANGUAGE_CODES))
        self.assertTrue(features["agent_team"])
        self.assertTrue(features["compare_agents"])
        self.assertTrue(features["trust_panel"])
        self.assertIn("pdf", features["export_answer"])

    def test_reply_language_all_codes(self):
        for code in LANGUAGE_CODES:
            status, body = self.app.ask({
                "question": "hi", "reply_language": code,
                "images": False})
            self.assertEqual(status, 200, code)
            self.assertEqual(body["reply_language"], code)
            self.assertIn("trust_panel", body)
        status, _ = self.app.ask({
            "question": "hi", "reply_language": "xx"})
        self.assertEqual(status, 400)

    def test_native_greeting_answer_localised(self):
        status, body = self.app.ask(
            {"question": "నమస్కారం", "images": False})
        self.assertEqual(status, 200)
        self.assertEqual(body["reply_language"], "te")
        self.assertIn("WiseNtry-1B", body["answer"])
        self.assertTrue(body["suggestions"])

    def test_team_steps_visible(self):
        status, body = self.app.team(None, {
            "task": "Build a Python expense tracker app with a poster"})
        self.assertEqual(status, 200)
        steps = body["team"]["steps"]
        self.assertEqual(len(steps), 4)
        self.assertEqual(
            [s["agent"] for s in steps],
            ["ResearchMind-1B", "WiseNtry-1B", "CodeMind-1B",
             "VisionMind-1B"])
        # No image engine in tests: honest fallback, not "done".
        self.assertIn(steps[3]["status"], ("fallback", "done"))
        if not steps[3].get("generated_images"):
            self.assertEqual(steps[3]["status"], "fallback")
        self.assertTrue(body["team"]["final_answer"])

    def test_team_skips_unneeded_agents(self):
        status, body = self.app.team(None, {
            "task": "Plan my Berlin Anmeldung appointment"})
        self.assertEqual(status, 200)
        statuses = [s["status"] for s in body["team"]["steps"]]
        self.assertEqual(statuses[2], "skipped")
        self.assertEqual(statuses[3], "skipped")

    def test_compare_side_by_side(self):
        status, body = self.app.compare(None, {
            "question": "What is photosynthesis?",
            "agents": ["knov-1b", "researchmind-1b", "bogus"]})
        self.assertEqual(status, 200)
        results = body["compare"]["results"]
        self.assertEqual(len(results), 2)
        self.assertTrue(all(r["trust_panel"] for r in results))
        self.assertIn(body["compare"]["best_trust_agent"],
                      ("WiseNtry-1B", "ResearchMind-1B"))
        status, _ = self.app.compare(None, {"question": ""})
        self.assertEqual(status, 400)

    def test_export_endpoint(self):
        for fmt in ("markdown", "share_card"):
            status, body = self.app.export(None, {
                "format": fmt, "question": "Q?", "answer": "A."})
            self.assertEqual(status, 200, fmt)
            self.assertTrue(body["export"]["content"])
        status, body = self.app.export(None, {
            "format": "pdf", "question": "Q?", "answer": "A."})
        self.assertEqual(status, 200)
        raw = base64.b64decode(body["export"]["content_base64"])
        self.assertTrue(raw.startswith(b"%PDF"))
        status, _ = self.app.export(None, {
            "format": "docx", "question": "Q?", "answer": "A."})
        self.assertEqual(status, 400)

    def test_personalization_field_present(self):
        status, body = self.app.ask(
            {"question": "What is the capital of France?",
             "images": False})
        self.assertEqual(status, 200)
        self.assertIn("personalization", body)
        self.assertIn("trust_panel", body)
        # Backend datasets stay hidden.
        self.assertNotIn(".md", body["trust_panel"]["summary"])


class UiV9Tests(unittest.TestCase):
    def test_ui_markers(self):
        for marker in (
                "Agent Team", "Compare Agents", "Trust Panel",
                "chip-team", "chip-compare", "reply-language-quick",
                "हिन्दी", "தமிழ்", "ಕನ್ನಡ", "മലയാളം", "मराठी",
                "বাংলা", "ગુજરાતી", "ਪੰਜਾਬੀ", "ଓଡ଼ିଆ", "অসমীয়া",
                "اردو", "संस्कृतम्", "personal-banner",
                "exportAnswer", "doc-actions", "TTS_LOCALES"):
            self.assertIn(marker, INDEX_HTML, marker)
        # No API-key input anywhere (password field is auth only).
        self.assertNotIn("api-key", INDEX_HTML.lower()
                         .replace("no api key", ""))


if __name__ == "__main__":
    unittest.main()
