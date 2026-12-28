"""Enterprise: keys, KB ingestion, cited RAG, webhooks, analytics."""
import hashlib
import hmac
import json
import os
import unittest

os.environ["WISENTRY_ENTERPRISE_DB_PATH"] = ":memory:"

from rag.enterprise import (EnterpriseStore, chunk_text,
                            webhook_url_error)
from rag.ingest import Chunk
from rag.retrieval import HybridRetriever
from rag.web import RagWebApp

BANNED = tuple(bytes.fromhex(h).decode() for h in (
    "67656d696e69", "6f70656e6169", "63686174677074",
    "706572706c6578697479", "676f6f676c65"))


def make_app():
    chunk = Chunk("c1", "seed.md", "Seed", "", "Seed text.", 0, {})
    app = RagWebApp(HybridRetriever([chunk]))
    app.enterprise = EnterpriseStore(":memory:")
    return app


class EnterpriseStoreTests(unittest.TestCase):
    def setUp(self):
        self.ent = EnterpriseStore(":memory:")
        self.kb, _ = self.ent.create_kb("u1", "Support")
        self.ent.add_document(
            "u1", self.kb["id"], "Refunds",
            "The refund window is 30 days from delivery. "
            "Refunds go to the original payment method.",
            source="policy.md")

    def test_key_shown_once_scoped_and_revocable(self):
        row, err = self.ent.create_key("u1", "crm", ["ask"])
        self.assertIsNone(err)
        self.assertTrue(row["key"].startswith("wisentry_"))
        listed = self.ent.list_keys("u1")
        self.assertNotIn("key", listed[0])
        self.assertNotIn(row["key"], json.dumps(listed))
        key, status = self.ent.authenticate(row["key"], "ask")
        self.assertIsNotNone(key)
        _key, status = self.ent.authenticate(row["key"], "search")
        self.assertEqual(status, 403)
        _key, status = self.ent.authenticate("wisentry_wrong", "ask")
        self.assertEqual(status, 401)
        self.assertTrue(self.ent.revoke_key("u1", row["id"]))
        _key, status = self.ent.authenticate(row["key"], "ask")
        self.assertEqual(status, 401)

    def test_owner_isolation(self):
        self.assertEqual(self.ent.list_kbs("u2"), [])
        self.assertIsNone(self.ent.get_kb("u2", self.kb["id"]))
        _hits, err = self.ent.search("u2", self.kb["id"], "refund")
        self.assertIn("not found", err)
        self.assertFalse(self.ent.delete_kb("u2", self.kb["id"]))

    def test_cited_ask_and_abstention(self):
        body, err = self.ent.ask("u1", self.kb["id"],
                                 "What is the refund window?")
        self.assertIsNone(err)
        self.assertTrue(body["grounded"])
        self.assertIn("30 days", body["answer"])
        self.assertIn("[1]", body["answer"])
        self.assertEqual(body["citations"][0]["source"], "policy.md")
        body, _ = self.ent.ask("u1", self.kb["id"],
                               "quantum chromodynamics lattice gauge")
        self.assertFalse(body["grounded"])
        self.assertEqual(body["citations"], [])

    def test_chunking(self):
        pieces = chunk_text(("Sentence one. " * 200))
        self.assertGreater(len(pieces), 1)
        self.assertTrue(all(len(p) <= 1300 for p in pieces))

    def test_webhook_ssrf_guard(self):
        self.assertIsNotNone(webhook_url_error("http://example.com/x"))
        self.assertIsNotNone(webhook_url_error("https://127.0.0.1/x"))
        self.assertIsNotNone(webhook_url_error("https://10.0.0.5/x"))
        self.assertIsNotNone(webhook_url_error("https://localhost/x"))

    def test_webhook_signed_delivery_and_retry(self):
        os.environ["WISENTRY_WEBHOOK_ALLOW_LOCAL"] = "1"
        try:
            hook, err = self.ent.create_webhook(
                "u1", "http://127.0.0.1:9/hook", ["kb.document.added"])
            self.assertIsNone(err)
            seen = []

            def deliver(url, body, headers):
                seen.append((body, headers))
                return 500 if len(seen) == 1 else 200

            results = self.ent.emit(
                "u1", "kb.document.added", {"kb_id": self.kb["id"]},
                deliver=deliver)
            self.assertEqual(results[0]["status"], 200)
            self.assertEqual(results[0]["attempts"], 2)
            body, headers = seen[-1]
            expected = hmac.new(hook["secret"].encode(), body,
                                hashlib.sha256).hexdigest()
            self.assertEqual(headers["X-WiseNtry-Signature"],
                             f"sha256={expected}")
            self.assertEqual(json.loads(body)["event"],
                             "kb.document.added")
        finally:
            os.environ.pop("WISENTRY_WEBHOOK_ALLOW_LOCAL", None)

    def test_analytics_owner_and_admin(self):
        self.ent.record("u1", "api.ask", self.kb["id"], 200, 12.0)
        self.ent.record("u2", "api.ask", None, 500, 30.0)
        mine = self.ent.analytics("u1")
        self.assertEqual(mine["requests"], 1)
        self.assertEqual(mine["knowledge_bases"], 1)
        glob = self.ent.analytics("u1", admin=True)
        self.assertEqual(glob["requests"], 2)
        self.assertEqual(glob["errors"], 1)


class EnterpriseWebTests(unittest.TestCase):
    def setUp(self):
        self.app = make_app()
        self.user = {"id": "u1", "email": "owner@example.com"}

    def test_full_flow(self):
        status, kb = self.app.ent_create_kb(
            self.user, {"name": "Support"})
        self.assertEqual(status, 201)
        status, added = self.app.ent_add_documents(
            self.user, kb["id"],
            {"documents": [{"title": "Refunds",
                            "text": "Refund window is 30 days.",
                            "source": "policy.md"}]})
        self.assertEqual(status, 201)
        self.assertEqual(added["documents"][0]["chunks"], 1)
        status, key = self.app.ent_create_key(
            self.user, {"name": "crm", "scopes": ["ask"]})
        self.assertEqual(status, 201)
        status, body = self.app.v1(
            key["key"], "ask",
            {"kb_id": kb["id"], "question": "refund window?"})
        self.assertEqual(status, 200)
        self.assertTrue(body["grounded"])
        status, _ = self.app.v1(
            key["key"], "search",
            {"kb_id": kb["id"], "question": "refund"})
        self.assertEqual(status, 403)
        status, _ = self.app.v1("wisentry_bad", "ask",
                                {"kb_id": kb["id"], "question": "x"})
        self.assertEqual(status, 401)
        status, analytics = self.app.ent_analytics(self.user)
        self.assertEqual(status, 200)
        self.assertGreaterEqual(analytics["requests"], 1)

    def test_guest_blocked_and_health_flag(self):
        status, _ = self.app.ent_create_kb(None, {"name": "X"})
        self.assertEqual(status, 401)
        health = self.app.health()
        self.assertTrue(health["features"]["enterprise"])

    def test_no_provider_names_in_enterprise_files(self):
        import pathlib
        root = pathlib.Path(__file__).resolve().parent.parent
        for rel in ("rag/enterprise.py", "docs/ENTERPRISE.md",
                    "docker-compose.yml", ".env.example"):
            text = (root / rel).read_text().lower()
            for banned in BANNED:
                self.assertNotIn(banned, text, f"{banned} in {rel}")


if __name__ == "__main__":
    unittest.main()
