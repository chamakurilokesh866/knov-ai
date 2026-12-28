"""WiseNtry v7: Truth Score, X-Ray, CV Match, tri-lingual,
Agent Team poster, Memory Timeline, Exam Mode, WhatsApp stub,
Privacy Mode, Citation Graph."""

import json
import os
import unittest
from unittest import mock

from rag.db import SqliteStore
from rag.features import (
    cv_job_match,
    detect_language,
    document_xray,
    exam_cards,
    parse_whatsapp_payload,
    truth_score,
)
from rag.ingest import Chunk
from rag.retrieval import HybridRetriever
from rag.web import RagWebApp


def small_app():
    chunks = [Chunk("c1", "berlin.md", "Berlin", "Capital",
                    "Berlin is the capital of Germany. "
                    "The River Spree flows through Berlin.", 0, {})]
    return RagWebApp(HybridRetriever(chunks),
                     db_store=SqliteStore(":memory:"))


class TestFeatures(unittest.TestCase):
    def test_truth_score_grounded_and_abstention(self):
        grounded = truth_score(
            mode="extractive", confidence=0.9,
            citations=[{"source": "a.md"}], abstained=False,
            answer="Berlin is the capital.")
        self.assertIsNone(grounded["score"])  # v14: no fabricated %
        self.assertEqual(grounded["metrics"]["grounding"]["status"],
                         "pass")
        self.assertEqual(grounded["source_count"], 1)
        abstained = truth_score(
            mode="extractive", confidence=0.0, citations=[],
            abstained=True, answer="I don't know.")
        self.assertIn("abstention", abstained["verdict"].lower())
        general = truth_score(
            mode="general-ai", confidence=1.0, citations=[],
            abstained=False, answer="Something.")
        self.assertIsNone(general["grounded_pct"])
        self.assertEqual(general["metrics"]["grounding"]["status"],
                         "unknown")

    def test_xray(self):
        x = document_xray(
            "Contract",
            "# Terms\nThe deadline is 12.03.2027 and the fee is "
            "€500 per month. Contact admin@example.com for help. "
            "A penalty applies if payment is overdue.")
        self.assertIn("12.03.2027", x["dates"])
        self.assertTrue(x["risks"])
        self.assertTrue(x["answerable_questions"])
        self.assertTrue(x["summary"])

    def test_cv_match(self):
        m = cv_job_match(
            "Built dashboards with Python and SQL for two years. "
            "Used pandas daily for data analysis work.",
            "We need Python, SQL, Power BI and Docker experience.")
        self.assertEqual(m["match_pct"], 50)
        self.assertIn("power bi", m["missing_skills"])
        self.assertTrue(m["interview_prep"])

    def test_tri_lingual(self):
        self.assertEqual(detect_language("నేను బాగున్నాను"), "te")
        self.assertEqual(
            detect_language("nenu bagunnanu meeru ela unnaru"), "te")
        self.assertEqual(
            detect_language("Wie geht es dir und was machst du"), "de")
        self.assertEqual(detect_language("How are you today?"), "en")

    def test_exam_cards(self):
        exam = exam_cards(
            "Bio",
            "Photosynthesis converts sunlight into energy in "
            "plants. Chlorophyll absorbs light inside green leaves.")
        self.assertTrue(exam["flashcards"])
        self.assertTrue(exam["quiz"])
        q = exam["quiz"][0]
        self.assertIn(q["answer"], q["options"])

    def test_whatsapp_parse(self):
        payload = {"entry": [{"changes": [{"value": {"messages": [
            {"from": "49123", "id": "w1",
             "text": {"body": "Hello WiseNtry"}}]}}]}]}
        msgs = parse_whatsapp_payload(payload)
        self.assertEqual(msgs[0]["text"], "Hello WiseNtry")


class TestV7Endpoints(unittest.TestCase):
    def setUp(self):
        self.app = small_app()
        self._saved = {k: os.environ.get(k) for k in
                       ("NVIDIA_API_KEY", "IMAGE_API_KEY",
                        "WHATSAPP_VERIFY_TOKEN")}
        for k in self._saved:
            os.environ.pop(k, None)

    def tearDown(self):
        for k, v in self._saved.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v

    def test_ask_includes_truth_score(self):
        status, body = self.app.ask(
            {"question": "What is the capital of Germany?",
             "images": False})
        self.assertEqual(status, 200)
        self.assertIn("truth_score", body)
        self.assertIn("score", body["truth_score"])

    def test_xray_cv_exam_endpoints(self):
        status, body = self.app.xray(None, {
            "text": "The deadline is 01.01.2027. Fee €100 applies "
                    "for late payment every single month."})
        self.assertEqual(status, 200)
        self.assertTrue(body["xray"]["dates"])
        status, body = self.app.cv_match(None, {
            "cv_text": "Python and SQL developer with pandas.",
            "job_text": "Need Python, SQL and Docker."})
        self.assertGreater(body["match"]["match_pct"], 0)
        status, body = self.app.exam(None, {
            "text": "Berlin is the capital city of Germany. "
                    "The Spree river flows through Berlin city."})
        self.assertTrue(body["exam"]["flashcards"])
        # v10: built-in corpus is not extractable via tools.
        status, body = self.app.xray(None, {"source": "berlin.md"})
        self.assertEqual(status, 400)

    def test_poster_pipeline_honest_without_image_key(self):
        status, body = self.app.poster(
            None, {"topic": "Kidney health camp"})
        self.assertEqual(status, 200)
        poster = body["poster"]
        self.assertEqual(poster["agents"],
                         ["WiseNtry-1B", "VisionMind-1B"])
        self.assertIsNone(poster["image"])
        self.assertEqual(poster["image_error"], "not_configured")
        self.assertTrue(poster["headline"])

    def test_poster_with_mocked_visionmind(self):
        os.environ["NVIDIA_API_KEY"] = "nvapi-secret"

        def fake_urlopen(request, timeout=None):
            class R:
                def read(self, _n=-1):
                    return json.dumps(
                        {"artifacts": [{"base64": "iVBORw0KGgoAAAANSUhEUgAAAAgAAAAICAIAAABLbSncAAAA00lEQVR42gHIADf/AAAAACUNW0oatm8nEZQ0bLlBx95OIgNbfQALNQcwQmJVT716XBifaXPEds7pgykOkIQAFmoOO3dpYITEhZEfqp56z6vV9LgwGcWLACGfFUascGu5y5DGJrXTgdrg3P/tNyT6kgAs1BxR4Xd27tKb+y3ACIjlFeMKIj4vL5kANwkjXBZ+gSPZpjA0yz2P8ErqFVdFOmSgAEI+KmdLhYxY4LFlO9Zylvt/8SCMTEWZpwBNczFygIyXjee8mkLhp50GtPgrwVNQzq5PCFiBWWfbXgAAAABJRU5ErkJggg=="}]}).encode()
                def __enter__(self):
                    return self
                def __exit__(self, *a):
                    return False
            return R()

        with mock.patch("rag.imagegen.urllib.request.urlopen",
                        fake_urlopen):
            status, body = self.app.poster(None, {"topic": "Berlin"})
        self.assertTrue(body["poster"]["image"]["generated"])

    def test_timeline_guest_and_user(self):
        status, body = self.app.timeline(None)
        self.assertEqual(body["events"], [])
        self.assertIn("Sign in", body["note"])

    def test_whatsapp_stub(self):
        status, body = self.app.whatsapp_verify(
            {"hub.mode": "subscribe", "hub.verify_token": "x",
             "hub.challenge": "42"})
        self.assertEqual(status, 503)  # not configured, honest
        os.environ["WHATSAPP_VERIFY_TOKEN"] = "tok"
        status, body = self.app.whatsapp_verify(
            {"hub.mode": "subscribe", "hub.verify_token": "tok",
             "hub.challenge": "42"})
        self.assertEqual((status, body["challenge"]), (200, "42"))
        status, body = self.app.whatsapp_webhook({"entry": []})
        self.assertEqual(body["received"], 0)
        self.assertFalse(body["reply_configured"])

    def test_privacy_mode_no_persistence(self):
        # Signed-in user + privacy mode -> treated as guest:
        # memory statement must not be saved.
        status, body, token = self.app.auth_signup(
            {"email": "a@b.com", "password": "password123",
             "name": "A"})
        self.assertIn(status, (200, 201))
        user = self.app._user_from_token(token) \
            if hasattr(self.app, "_user_from_token") else None
        if user is None:
            # Fall back: fetch via db session hash path used by web.
            from rag.db import hash_token
            session = self.app.db.get_session(hash_token(token))
            user = self.app.db.get_user_by_id(session["user_id"])
        status, body = self.app.ask(
            {"question": "remember that I prefer short answers",
             "privacy_mode": True, "images": False}, user)
        self.assertTrue(body["privacy_mode"])
        self.assertEqual(self.app.db.list_memories(user["id"]), [])

    def test_health_v7_features(self):
        features = self.app.health()["features"]
        for key in ("truth_score", "document_xray", "cv_job_match",
                    "exam_mode", "agent_team_poster",
                    "memory_timeline", "citation_graph",
                    "privacy_mode"):
            self.assertIs(features[key], True, key)
        self.assertEqual(features["languages"],
                         ["en", "hi", "te", "ta", "kn", "ml", "mr",
                          "bn", "gu", "pa", "or", "as", "ur", "mai",
                          "ks", "sat", "ne", "doi", "kok", "mni",
                          "sd", "brx", "sa",
                          "de"])  # 22 scheduled Indian, German last
        self.assertIs(features["whatsapp_webhook"], False)

    def test_ui_markers(self):
        from rag.ui import INDEX_HTML
        for marker in ("view-tools", "Document X-Ray",
                       "CV-to-Job Match", "Exam Mode",
                       "Agent Team Poster", "Memory Timeline",
                       "Trust Panel", "Citation Graph",
                       "Offline Privacy Mode", "reply-language",
                       "తెలుగు", "SpeechRecognition",
                       "speechSynthesis", "wisentry_srs",
                       "whatsapp-status"):
            self.assertIn(marker, INDEX_HTML, marker)


if __name__ == "__main__":
    unittest.main()
