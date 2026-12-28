"""Backend-only specialist router: hidden registry, fast, abstains."""
import json
import pathlib
import unittest

from rag.specialist_tools import (abstain_message, public_view,
                                  registry_summary_internal,
                                  route_benchmark_ms, route_specialist,
                                  specialist_status, validate_prediction)

ROOT = pathlib.Path(__file__).resolve().parent.parent
# Training-source identifiers must never reach the client.
FORBIDDEN = ("plantvillage", "plantdoc", "gtsrb", "doclaynet",
             "kaggle", "dataset", "licence", "license", "cc0",
             "cc by", "registry_v")


class SpecialistRouterTests(unittest.TestCase):
    def test_planned_prediction_abstains(self):
        r = route_specialist(
            "identify this leaf disease from my photo", ["leaf.jpg"])
        self.assertIsNotNone(r)
        self.assertEqual(r["action"], "abstain")
        self.assertIn("won't guess", abstain_message(r))

    def test_general_topic_not_hijacked(self):
        self.assertIsNone(route_specialist("what is photosynthesis"))
        self.assertIsNone(route_specialist("hello, how are you"))
        r = route_specialist("explain leaf disease causes in general")
        self.assertTrue(r is None or r["action"] != "abstain")

    def test_ready_handler_routes(self):
        r = route_specialist("extract invoice fields", ["inv.pdf"])
        self.assertEqual(r["action"], "run")
        self.assertEqual(r["backend_tool"], "extract_fields")

    def test_model_topic_falls_through(self):
        r = route_specialist("contract clause review please")
        self.assertEqual(r["action"], "model")

    def test_public_view_hides_registry(self):
        for prompt, files in (
                ("identify this leaf disease", ["a.jpg"]),
                ("extract invoice fields", ["a.pdf"]),
                ("detect pothole in this photo", ["a.jpg"])):
            view = public_view(route_specialist(prompt, files))
            blob = json.dumps(view).lower()
            for word in FORBIDDEN:
                self.assertNotIn(word, blob)
            self.assertNotIn("tool", view)

    def test_health_status_boolean_only(self):
        self.assertEqual(specialist_status(),
                         {"specialist_tools": True})

    def test_client_code_has_no_registry(self):
        for name in ("rag/ui.py", "rag/advanced_ui.py",
                     "rag/task_ui.py", "rag/voice_ui.py",
                     "rag/image_ui.py"):
            text = (ROOT / name).read_text(errors="ignore").lower()
            for word in ("plantvillage", "gtsrb", "doclaynet",
                         "dataset_registry", "specialist_tools"):
                self.assertNotIn(word, text, f"{word} in {name}")

    def test_prediction_gate_abstains_low_confidence(self):
        low = validate_prediction({"predictions": [
            {"label": "x", "confidence": 0.59}]})
        self.assertTrue(low["abstained"])
        ok = validate_prediction({"predictions": [
            {"label": "a", "confidence": 0.9},
            {"label": "b", "confidence": 0.05}]})
        self.assertFalse(ok["abstained"])
        self.assertTrue(validate_prediction({})["abstained"])
        self.assertTrue(validate_prediction(
            {"predictions": [{"label": "x",
                              "confidence": "bad"}]})["abstained"])

    def test_routing_is_fast(self):
        prompts = ["identify this leaf disease", "hello there",
                   "extract invoice fields", "what is 25*16",
                   "detect pothole in photo"] * 40
        self.assertLess(route_benchmark_ms(prompts), 5.0)

    def test_registry_coverage(self):
        s = registry_summary_internal()
        self.assertGreaterEqual(s["tools"], 40)
        self.assertGreater(s["by_readiness"]["ready"], 0)
        self.assertGreater(s["by_readiness"]["planned"], 0)


if __name__ == "__main__":
    unittest.main()
