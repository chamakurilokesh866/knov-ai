"""WiseNtry v12.1: model audit, registries, own-models-first,
training dashboard, master prompt spec."""
import json
import os
import pathlib
import unittest
from unittest import mock

from rag.answer import ai_status, env_llm_config
from rag.ingest import Chunk
from rag.model_registry import load_model_registry, model_registry_summary
from rag.retrieval import HybridRetriever
from rag.ui import INDEX_HTML
from rag.web import RagWebApp

ROOT = pathlib.Path(__file__).resolve().parent.parent


class TestV121ModelAudit(unittest.TestCase):
    def test_registry_accurate_base(self):
        reg = load_model_registry()
        models = {m["id"]: m for m in reg["models"]}
        doc = models["knov-1b"]
        self.assertEqual(doc["base_model"], "Qwen/Qwen2.5-1.5B-Instruct")
        self.assertEqual(doc["base_parameters"], "1.5B")
        self.assertIn("NOT a Qwen 3B", doc["parameter_note"])
        self.assertEqual(doc["training"]["examples"], 28150)
        vis = models["visionmind-1b"]
        self.assertEqual(vis["training"]["final_loss"], 0.2168)
        self.assertEqual(vis["training"]["eval"]["clipscore_lora"], 0.3354)
        self.assertEqual(
            [p["provider"] for p in reg["provider_priority"]],
            ["wisentry", "llm", "nvidia", "openai", "deepseek-hf", "gpt-oss-hf"])

    def test_dataset_registry(self):
        data = json.loads((ROOT / "training" / "dataset_registry.json")
                          .read_text(encoding="utf-8"))
        by_id = {d["id"]: d for d in data["datasets"]}
        self.assertEqual(by_id["knov-instruction"]["examples"], 1361)
        self.assertEqual(by_id["squad-v2-subset"]["examples"], 20000)
        self.assertIn("never train", by_id["held-out-eval"]["used_in"])

    def test_docs(self):
        audit = (ROOT / "docs" / "MODEL_AUDIT.md").read_text("utf-8")
        for marker in ("1.5B parameters", "not** a Qwen 3B", "28,150",
                       "0.2168", "0.3354", "1,361", "never overwrite"):
            self.assertIn(marker, audit, marker)
        master = (ROOT / "docs" / "MASTER_PROMPT.md").read_text("utf-8")
        for marker in ("governing spec", "preserve the",
                       "Qwen/Qwen2.5-1.5B-Instruct", "model selector on",
                       "held-out", "€0", "never fake"):
            self.assertIn(marker, master, marker)
        ev = (ROOT / "docs" / "EVALUATION_PLAN.md").read_text("utf-8")
        self.assertIn("never train on evaluation data", ev)

    def test_own_model_provider_priority(self):
        env = {"WISENTRY_BASE_URL": "https://models.example.com/v1",
               "NVIDIA_API_KEY": "nv-key", "OPENAI_API_KEY": "oa-key"}
        with mock.patch.dict(os.environ, env, clear=True):
            config = env_llm_config()
            status = ai_status()
        self.assertEqual(config.provider, "wisentry")
        self.assertEqual(config.model, "knov-1b")
        self.assertTrue(status["own_model"])
        self.assertEqual(status["ai_provider"], "wisentry")
        # Local Ollama: no key needed.
        with mock.patch.dict(os.environ,
                             {"WISENTRY_BASE_URL":
                              "http://localhost:11434/v1"}, clear=True):
            self.assertEqual(env_llm_config().provider, "wisentry")
        # Stray WISENTRY key alone must not hijack external fallback.
        with mock.patch.dict(os.environ,
                             {"WISENTRY_API_KEY": "k",
                              "NVIDIA_API_KEY": "nv"}, clear=True):
            self.assertEqual(env_llm_config().provider, "nvidia")
        # Generic own-hosted LLM_* beats external too.
        with mock.patch.dict(os.environ,
                             {"LLM_API_KEY": "k",
                              "LLM_BASE_URL": "https://llm.example.com/v1",
                              "NVIDIA_API_KEY": "nv"}, clear=True):
            self.assertEqual(env_llm_config().provider, "llm")

    def test_training_dashboard_ui(self):
        self.assertIn('data-view="training"', INDEX_HTML)
        self.assertIn('id="view-training"', INDEX_HTML)
        self.assertIn("Training Dashboard", INDEX_HTML)
        self.assertIn("live training telemetry is not connected yet",
                      INDEX_HTML)
        self.assertIn("1.5B parameters", INDEX_HTML)
        self.assertIn('"training"]', INDEX_HTML)  # VIEW_IDS
        script = INDEX_HTML.split("<script>", 2)[-1]
        self.assertNotIn("<!--", script)

    def test_health_model_registry(self):
        chunks = [Chunk("c1", "india.md", "India", "UPI",
                        "UPI is an instant payment system in India.",
                        0, {})]
        health = RagWebApp(HybridRetriever(chunks)).health()
        features = health["features"]
        self.assertTrue(features["training_dashboard"])
        self.assertTrue(features["own_models_first"])
        summary = features["model_registry"]
        self.assertFalse(summary["live_telemetry"])
        self.assertEqual(summary["provider_priority"][0], "wisentry")
        ids = {m["id"] for m in summary["models"]}
        self.assertIn("knov-1b", ids)
        self.assertIn("visionmind-1b", ids)
        self.assertEqual(model_registry_summary()["models"][0]
                         ["base_parameters"], "1.5B")


if __name__ == "__main__":
    unittest.main()
