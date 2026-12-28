import os, tempfile, unittest
from rag.feedback import record_feedback, record_preference, export_training
from rag.images import filter_relevant
from rag.ui import INDEX_HTML
from rag.web import RagWebApp

class V13(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        os.environ["WISENTRY_FEEDBACK_PATH"] = self.tmp.name + "/fb.jsonl"
    def tearDown(self):
        os.environ.pop("WISENTRY_FEEDBACK_PATH", None); self.tmp.cleanup()
    def test_feedback_and_export(self):
        self.assertEqual(record_feedback(
            {"rating":"like","reason":"helpful","question":"q","answer":"a"}, 7)[0], 200)
        self.assertEqual(record_feedback({"rating":"bad"}, 7)[0], 400)
        self.assertEqual(record_preference(
            {"prompt":"q","chosen":"good","rejected":"bad"}, 7)[0], 200)
        ex = export_training(7)
        self.assertEqual((ex["dpo_pairs"], ex["sft_rows"]), (1, 1))
        self.assertIn('"chosen": "good"', ex["dpo_jsonl"])
        self.assertEqual(export_training(99)["dpo_pairs"], 0)
    def test_image_relevance(self):
        imgs = [{"title":"Barefoot karateka"},{"title":"Cat in Berlin"},
                {"title":"Vintage hi fi"}]
        out = filter_relevant(imgs, "cat Berlin")
        self.assertEqual([i["title"] for i in out], ["Cat in Berlin"])
        self.assertEqual(filter_relevant(imgs, "elephant"), [])
    def test_ui_markers(self):
        for m in ["chip-ab","askAB","/api/preference","/api/feedback",
                  "feedback-reasons","figure.expanded","width:92px",
                  "Which answer is better"]:
            self.assertIn(m, INDEX_HTML)
    def test_health_flags(self):
        app = RagWebApp.from_directories("data/corpus", "data/datasets")
        f = app.health()["features"]
        self.assertTrue(f["feedback_training"] and f["ab_preference"]
                        and f["compact_images"])
if __name__ == "__main__":
    unittest.main()

class ScriptFix(unittest.TestCase):
    def test_telugu_not_devanagari(self):
        from rag.languages import script_ok, transliterate_name
        self.assertEqual(transliterate_name("Lokesh", "te"), "లోకేష్")
        self.assertTrue(script_ok("లోకేష్", "te"))
        self.assertFalse(script_ok("लोकेश", "te"))
        self.assertTrue(script_ok("लोकेश", "hi"))
    def test_training_examples_all_scripts(self):
        import json, pathlib
        rows = [json.loads(l) for l in pathlib.Path(
            "training/data/indian_script_examples.jsonl")
            .read_text(encoding="utf-8").splitlines() if l.strip()]
        self.assertGreaterEqual(len(rows), 50)
        self.assertGreaterEqual(len({r["language"] for r in rows}), 12)
