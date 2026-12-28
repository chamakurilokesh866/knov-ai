"""WiseNtry AI rename (2026-12-28): display renamed, compat kept.

Backend model id (knov-1b), legacy KNOV_* env vars, knov_-prefixed
API keys, knov_* localStorage keys and the knov_session cookie must
all keep working until the external rename is approved and done.
"""
import hashlib
import os
import unittest
from unittest import mock
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

from rag.envcompat import env_get, sync_env
from rag.router import normalize_agent_mode
from rag.ui import INDEX_HTML
from rag.web import LEGACY_SESSION_COOKIE, SESSION_COOKIE, validate_model


class TestEnvCompat(unittest.TestCase):
    def test_new_wins_legacy_fallback(self):
        env = {"KNOV_BASE_URL": "https://legacy.example/v1"}
        self.assertEqual(env_get("WISENTRY_BASE_URL", env=env),
                         "https://legacy.example/v1")
        env["WISENTRY_BASE_URL"] = "https://new.example/v1"
        self.assertEqual(env_get("WISENTRY_BASE_URL", env=env),
                         "https://new.example/v1")
        self.assertEqual(env_get("WISENTRY_MISSING", "d", env=env), "d")

    def test_sync_env_mirrors_both_ways(self):
        env = {"KNOV_LID_URL": "http://127.0.0.1:18080",
               "WISENTRY_DB_PATH": "/tmp/x.db"}
        sync_env(env)
        self.assertEqual(env["WISENTRY_LID_URL"], "http://127.0.0.1:18080")
        self.assertEqual(env["KNOV_DB_PATH"], "/tmp/x.db")

    def test_legacy_env_configures_own_model(self):
        from rag.answer import env_llm_config
        env = {"KNOV_BASE_URL": "https://example.com/v1",
               "KNOV_MODEL": "knov-1b"}
        with mock.patch.dict(os.environ, env, clear=True):
            config = env_llm_config()
        self.assertIsNotNone(config)
        self.assertEqual(config.provider, "wisentry")
        self.assertEqual(config.model, "knov-1b")  # backend id unchanged


class TestModelAlias(unittest.TestCase):
    def test_wisentry_alias_maps_to_backend_id(self):
        self.assertEqual(normalize_agent_mode("wisentry-1b"), "knov-1b")
        self.assertEqual(validate_model({"model": "wisentry-1b"})[0],
                         "knov-1b")
        self.assertEqual(validate_model({"model": "WiseNtry-1B"})[0],
                         "knov-1b")
        _id, err = validate_model({"model": "wisentry-2b"})
        self.assertIsNotNone(err)
        self.assertIn("WiseNtry-2B", err[1]["error"])


class TestApiKeyPrefixes(unittest.TestCase):
    def test_new_prefix_issued_legacy_prefix_accepted(self):
        from rag.enterprise import EnterpriseStore
        store = EnterpriseStore(":memory:")
        row, err = store.create_key("owner1", "test", ["ask"])
        self.assertIsNone(err)
        self.assertTrue(row["key"].startswith("wisentry_"))
        key, status = store.authenticate(row["key"], "ask")
        self.assertIsNone(status)
        # Simulate a pre-rename key already in the database.
        legacy_raw = "knov_legacytestkey1234567890"
        store._exec(
            "INSERT INTO api_keys VALUES (?,?,?,?,?,?,?,?,?)",
            ("legacy1", "owner1", "old", legacy_raw[:12],
             hashlib.sha256(legacy_raw.encode()).hexdigest(),
             '["ask"]', "2026-01-01", None, None))
        key, status = store.authenticate(legacy_raw, "ask")
        self.assertIsNone(status)


class TestClientCompat(unittest.TestCase):
    def test_wordmark_and_localstorage_migration(self):
        self.assertIn('<span class="wm-wise">Wise</span>'
                      '<span class="wm-ntry">Ntry</span> AI', INDEX_HTML)
        self.assertIn("migrate pre-rename knov_* localStorage keys",
                      INDEX_HTML)
        self.assertIn('"wisentry_" + suffix', INDEX_HTML)
        self.assertIn("Welcome to WiseNtry AI", INDEX_HTML)
        self.assertNotIn("Welcome to Knov", INDEX_HTML)

    def test_session_cookie_names(self):
        self.assertEqual(SESSION_COOKIE, "wisentry_session")
        self.assertEqual(LEGACY_SESSION_COOKIE, "knov_session")



    def test_wordmark_text_not_logo_image_in_ui(self):
        # User correction 2026-12-28: product UI/headers use the text
        # wordmark Wise (blue) + Ntry (teal) + AI, not the logo image.
        # The cropped icon is only for favicon/app icon.
        self.assertNotIn("logo-mark", INDEX_HTML)
        self.assertNotIn("knov-logo", INDEX_HTML)
        self.assertNotIn("knov-icon", INDEX_HTML)
        main = (ROOT / "flutter_app/lib/main.dart").read_text()
        self.assertIn("WiseNtryWordmark", main)
        self.assertNotIn("knov-logo.png", main)
        self.assertNotIn("knov-icon.png", main)
        for rel in ("assets/wisentry-logo.jpg", "assets/wisentry-icon.png",
                    "assets/banner.png", "flutter_app/assets/wisentry-icon.png"):
            self.assertTrue((ROOT / rel).exists(), rel)

if __name__ == "__main__":
    unittest.main()
