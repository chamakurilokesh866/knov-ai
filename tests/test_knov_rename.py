"""WiseNtry AI branding: model name/id, specialist agents, env, assets."""
import os
import unittest
from pathlib import Path
from unittest import mock

from rag.model import MODEL_ID, MODEL_NAME
from rag.router import WISENTRY_NAME, normalize_agent_mode, resolve_agent
from rag.web import validate_model

ROOT = Path(__file__).resolve().parent.parent


class TestWiseNtryBranding(unittest.TestCase):
    def test_model_branding(self):
        self.assertEqual(MODEL_NAME, "WiseNtry-1B")
        self.assertEqual(MODEL_ID, "knov-1b")
        self.assertEqual(WISENTRY_NAME, "WiseNtry-1B")
        self.assertEqual(normalize_agent_mode("knov-1b"), "knov-1b")
        self.assertEqual(validate_model({"model": "knov-1b"})[0], "knov-1b")

    def test_specialist_agents_kept(self):
        self.assertEqual(resolve_agent("codemind-1b", "coding")[0], "CodeMind-1B")
        self.assertEqual(resolve_agent("visionmind-1b", "image_generate")[0],
                         "VisionMind-1B")
        self.assertEqual(resolve_agent("researchmind-1b", "research")[0],
                         "ResearchMind-1B")

    def test_env_configures_own_model(self):
        from rag.answer import env_llm_config
        env = {"WISENTRY_BASE_URL": "https://example.com/v1",
               "WISENTRY_MODEL": "knov-1b"}
        with mock.patch.dict(os.environ, env, clear=True):
            config = env_llm_config()
        self.assertIsNotNone(config)
        self.assertEqual(config.provider, "wisentry")
        self.assertEqual(config.base_url, "https://example.com/v1")

    def test_logo_assets_exist(self):
        for rel in ("assets/knov-logo.png", "assets/knov-icon.png",
                    "flutter_app/assets/knov-logo.png",
                    "flutter_app/assets/knov-icon.png",
                    "data/model/knov-1b.json"):
            self.assertTrue((ROOT / rel).exists(), rel)


if __name__ == "__main__":
    unittest.main()
