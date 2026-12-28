"""v14.2: DeepSeek third-party provider + v2 training package."""
import json
import os
import unittest
from pathlib import Path
from unittest import mock

from rag.answer import (DEEPSEEK_HF_DEFAULT_MODEL, DEEPSEEK_NVIDIA_MODEL,
                        AIError, call_ai, deepseek_config, deepseek_status,
                        env_llm_config, set_requested_provider,
                        reset_requested_provider)
from rag.router import is_complex_reasoning, resolve_agent
from rag.ui import INDEX_HTML
from rag.web import RagWebApp, validate_model

ROOT = Path(__file__).resolve().parent.parent
CLEAN = {k: "" for k in ("HF_TOKEN", "HUGGINGFACE_API_KEY",
                         "DEEPSEEK_MODEL", "HF_DEEPSEEK_MODEL",
                         "DEEPSEEK_BASE_URL", "NVIDIA_API_KEY")}


class DeepSeekProviderTests(unittest.TestCase):
    def test_hf_config_default_model(self):
        with mock.patch.dict(os.environ, {**CLEAN, "HF_TOKEN": "hf-test"}):
            config = deepseek_config()
            self.assertEqual(config.provider, "deepseek-hf")
            self.assertEqual(config.base_url,
                             "https://router.huggingface.co/v1")
            self.assertEqual(config.model, DEEPSEEK_HF_DEFAULT_MODEL)
            self.assertIn("DeepSeek-V4.1-Flash-1214", config.model)
            status = deepseek_status()
            self.assertTrue(status["deepseek_configured"])
            self.assertTrue(status["deepseek_third_party"])
            self.assertNotIn("hf-test", json.dumps(status))

    def test_hf_model_configurable(self):
        env = {**CLEAN, "HF_TOKEN": "x",
               "DEEPSEEK_MODEL": "deepseek-ai/DeepSeek-V3-0324"}
        with mock.patch.dict(os.environ, env):
            self.assertEqual(deepseek_config().model,
                             "deepseek-ai/DeepSeek-V3-0324")

    def test_nvidia_fallback_config(self):
        with mock.patch.dict(os.environ,
                             {**CLEAN, "NVIDIA_API_KEY": "nv-test"}):
            config = deepseek_config()
            self.assertEqual(config.provider, "deepseek-nvidia")
            self.assertEqual(config.model, DEEPSEEK_NVIDIA_MODEL)
            self.assertEqual(config.model,
                             "deepseek-ai/deepseek-v4.1-flash")

    def test_unconfigured(self):
        with mock.patch.dict(os.environ, CLEAN):
            self.assertIsNone(deepseek_config())
            self.assertFalse(deepseek_status()["deepseek_configured"])

    def test_requested_provider_override(self):
        env = {**CLEAN, "HF_TOKEN": "x", "NVIDIA_API_KEY": "y"}
        with mock.patch.dict(os.environ, env):
            token = set_requested_provider("deepseek")
            try:
                self.assertEqual(env_llm_config().provider, "deepseek-hf")
            finally:
                reset_requested_provider(token)
            self.assertNotEqual(env_llm_config().provider, "deepseek-hf")

    def test_hf_failure_falls_back_to_nvidia_deepseek(self):
        env = {**CLEAN, "HF_TOKEN": "x", "NVIDIA_API_KEY": "y"}
        calls = []

        def fake_once(config, payload, *, timeout):
            calls.append((config.provider, payload["model"]))
            if config.provider == "deepseek-hf":
                raise AIError("model_not_found", 404)
            return "fallback answer", False, "stop"

        with mock.patch.dict(os.environ, env), \
                mock.patch("rag.answer._chat_completion_once", fake_once):
            text = call_ai(deepseek_config(),
                           [{"role": "user", "content": "hi"}])
        self.assertEqual(text, "fallback answer")
        self.assertEqual(calls[-1],
                         ("deepseek-nvidia", DEEPSEEK_NVIDIA_MODEL))

    def test_selector_and_router(self):
        self.assertEqual(validate_model({"model": "deepseek"})[0],
                         "deepseek")
        name, switched = resolve_agent("deepseek", "general")
        self.assertEqual(name, "DeepSeek (third-party)")
        self.assertFalse(switched)
        self.assertIn('data-model="deepseek"', INDEX_HTML)
        self.assertIn("Third-party", INDEX_HTML)

    def test_complex_reasoning_gate(self):
        self.assertFalse(is_complex_reasoning("hi"))
        self.assertFalse(is_complex_reasoning(
            "Write Lokesh name in Telugu text please"))
        self.assertTrue(is_complex_reasoning(
            "Prove step by step reasoning for this logic puzzle about "
            "probability and combinatorics with a detailed derivation "
            "and explain every assumption carefully please"))

    def test_health_discloses_deepseek(self):
        with mock.patch.dict(os.environ, {**CLEAN, "HF_TOKEN": "x"}):
            health = RagWebApp.from_directories("data/corpus", "data/datasets").health()
        self.assertEqual(health["version"], "v15.19")
        features = health["features"]
        # v15.14: health is generic — no provider/model traces.
        self.assertTrue(features["third_party_model_a_configured"])
        self.assertTrue(features["third_party_model_a_third_party"])
        self.assertIn("third-party model", features["agents"])
        self.assertNotIn("deepseek", json.dumps(features).lower())


class DeepSeekTrainingPackageTests(unittest.TestCase):
    def test_notebook_and_plan(self):
        nb = json.loads((ROOT / "training" /
                         "kaggle_finetune_knov_v2_deepseek.ipynb"
                         ).read_text(encoding="utf-8"))
        src = "\n".join("".join(c.get("source", []))
                        for c in nb["cells"])
        self.assertIn("DeepSeek-R1-Distill-Qwen-1.5B", src)
        self.assertIn("indian_script_examples.jsonl", src)
        self.assertIn("feedback_sft.jsonl", src)
        self.assertIn("teacher_distillation.jsonl", src)
        plan = (ROOT / "training" / "DEEPSEEK_V2.md").read_text(
            encoding="utf-8")
        self.assertIn("MIT", plan)
        self.assertIn("Provider/teacher only", plan)
        self.assertIn("DeepSeek-V4.1-Flash-1214", plan)

    def test_teacher_dataset_validated(self):
        rows = [json.loads(line) for line in
                (ROOT / "training" / "data" /
                 "teacher_distillation.jsonl").read_text(
                     encoding="utf-8").splitlines() if line.strip()]
        self.assertGreaterEqual(len(rows), 150)
        kinds = {r["kind"] for r in rows}
        self.assertTrue({"script_transliteration", "correction_apology",
                         "coding", "reasoning", "simple_explanation",
                         "document_qa", "abstention",
                         "feedback_style"} <= kinds)
        for row in rows:
            self.assertEqual(row["source"], "authored-teacher-style")
            self.assertNotIn("<think>",
                             row["messages"][1]["content"])


if __name__ == "__main__":
    unittest.main()
