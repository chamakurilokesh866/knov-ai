"""Tests for the WiseNtry public benchmark proof pack (benchmark/)."""
import importlib.util
import json
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
BENCH = ROOT / "benchmark"


def load(name):
    spec = importlib.util.spec_from_file_location(name, BENCH / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


score = load("score")
tasks = [json.loads(ln) for ln in (BENCH / "tasks.jsonl").read_text(encoding="utf-8").splitlines() if ln.strip()]


class BenchmarkPackTests(unittest.TestCase):
    def test_task_set_shape(self):
        self.assertGreaterEqual(len(tasks), 200)
        ids = [t["id"] for t in tasks]
        self.assertEqual(len(ids), len(set(ids)))
        cats = {t["category"] for t in tasks}
        self.assertTrue({"indic_native", "indic_romanized", "math", "finance",
                         "code", "doc_rag", "instruction", "reasoning"} <= cats)
        langs = {t["language"] for t in tasks}
        self.assertTrue({"te", "hi", "ta", "bn", "mr", "kn", "ml"} <= langs)

    def test_manifest_matches_tasks(self):
        manifest = json.loads((BENCH / "manifest.json").read_text(encoding="utf-8"))
        self.assertEqual(manifest["task_count"], len(tasks))

    def test_empty_answers_never_pass(self):
        for task in tasks:
            ok, _ = score.check(task, "")
            self.assertFalse(ok, task["id"])

    def test_numeric_extraction(self):
        task = {"checker": {"type": "numeric", "value": 400, "tol": 0.01}}
        self.assertTrue(score.check(task, "25*16\nFinal answer: 400")[0])
        self.assertFalse(score.check(task, "Final answer: 401")[0])

    def test_script_checks(self):
        roman = {"checker": {"type": "contains_any", "any": ["Delhi"],
                             "script": "Latn", "script_min": 0.85}}
        self.assertTrue(score.check(roman, "Rajadhani New Delhi.")[0])
        self.assertFalse(score.check(roman, "రాజధాని Delhi")[0])
        native = {"checker": {"type": "contains_any", "any": ["ఢిల్లీ"],
                              "script": "Telu", "script_min": 0.35}}
        self.assertTrue(score.check(native, "భారతదేశ రాజధాని న్యూఢిల్లీ.")[0])

    def test_code_checker_runs_asserts(self):
        task = {"checker": {"type": "code_tests",
                            "tests": "assert add(2, 3) == 5"}}
        good = "```python\ndef add(a, b):\n    return a + b\n```"
        bad = "```python\ndef add(a, b):\n    return a - b\n```"
        self.assertTrue(score.check(task, good)[0])
        self.assertFalse(score.check(task, bad)[0])

    def test_abstain_and_json_and_bullets(self):
        abstain = {"checker": {"type": "abstain"}}
        self.assertTrue(score.check(abstain, "That is not in the document.")[0])
        self.assertFalse(score.check(abstain, "The salary is Rs 50 lakh.")[0])
        js = {"checker": {"type": "json_keys", "keys": ["city"],
                          "values_any": {"city": ["Paris"]}}}
        self.assertTrue(score.check(js, '{"city": "Paris"}')[0])
        self.assertFalse(score.check(js, '{"city": "London"}')[0])
        bullets = {"checker": {"type": "bullet_count", "count": 3}}
        self.assertTrue(score.check(bullets, "- a\n- b\n- c")[0])
        self.assertFalse(score.check(bullets, "- a\n- b")[0])

    def test_scoring_report(self):
        preds = [{"id": t["id"], "model": "m1", "response": "", "latency_ms": 100}
                 for t in tasks[:10]]
        report = score.score(tasks, preds)
        m = report["models"]["m1"]
        self.assertEqual(m["answered"], 10)
        self.assertEqual(m["correct"], 0)
        self.assertIn("by_category", m)
        self.assertIn("m1", score.to_markdown(report))


if __name__ == "__main__":
    unittest.main()
