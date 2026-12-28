"""WiseNtry v6 backend: auth, dashboard CRUD, memory, image generation.

Covers the API contract the UI builds against: cookie-session auth
with CSRF header, chats/documents/memory/stats, auto-memory +
saved-context retrieval with per-user isolation, image_generate vs
image retrieval, Supabase PostgREST (mocked REST) as primary DB and
the SQLite fallback behind the same store interface.
"""

import json
import os
import threading
import unittest
import urllib.error
import urllib.parse
import urllib.request
from http.server import ThreadingHTTPServer
from unittest import mock

from rag.db import (
    DbError,
    SqliteStore,
    SupabaseStore,
    hash_password,
    hash_token,
    store_from_env,
    verify_password,
)
from rag.imagegen import (ImageGenError, generate_image,
                          reset_image_slug_state)
from rag.ingest import Chunk
from rag.retrieval import HybridRetriever
from rag.router import classify
from rag.web import RagWebApp, make_handler

ENV_KEYS = [
    "NVIDIA_API_KEY", "OPENAI_API_KEY", "LLM_API_KEY",
    "IMAGE_API_KEY", "IMAGE_BASE_URL", "IMAGE_MODEL",
    "IMAGE_PROVIDER",
    "SUPABASE_URL", "SUPABASE_SERVICE_ROLE_KEY",
]


def small_chunks():
    return [
        Chunk("c1", "berlin.md", "Berlin", "Capital",
              "Berlin is the capital of Germany. "
              "The River Spree flows through Berlin.", 0, {}),
        Chunk("c2", "python.md", "Python", "Basics",
              "Python is a programming language used for data "
              "analysis and web development.", 0, {}),
    ]


def small_app(store=None):
    return RagWebApp(
        HybridRetriever(small_chunks()),
        db_store=store if store is not None else SqliteStore(":memory:"),
    )


class V6Base(unittest.TestCase):
    def setUp(self):
        self._env = mock.patch.dict(os.environ)
        self._env.start()
        for key in ENV_KEYS:
            os.environ.pop(key, None)
        reset_image_slug_state()
        self.app = small_app()

    def tearDown(self):
        self._env.stop()

    def signup(self, app=None, email="a@example.com",
               password="password1", name="User A"):
        app = app or self.app
        status, body, token = app.auth_signup(
            {"email": email, "password": password, "name": name})
        self.assertEqual(status, 201, body)
        self.assertTrue(token)
        return app.user_from_token(token), token


class TestAuthApp(V6Base):
    def test_signup_login_me_logout(self):
        user, token = self.signup()
        self.assertEqual(user["email"], "a@example.com")
        status, body = self.app.auth_me(user)
        self.assertEqual(body["user"]["name"], "User A")
        status, body = self.app.auth_me(None)
        self.assertIsNone(body["user"])
        # Duplicate signup -> 409, wrong password -> 401 generic.
        status, body, _ = self.app.auth_signup(
            {"email": "A@example.com", "password": "password2"})
        self.assertEqual(status, 409)
        status, body, token2 = self.app.auth_login(
            {"email": "a@example.com", "password": "wrong-password"})
        self.assertEqual(status, 401)
        self.assertIsNone(token2)
        status, body, token2 = self.app.auth_login(
            {"email": "a@example.com", "password": "password1"})
        self.assertEqual(status, 200)
        self.assertTrue(token2)
        # Logout invalidates that session token server-side.
        self.app.auth_logout(token2)
        self.assertIsNone(self.app.user_from_token(token2))

    def test_validation_and_password_storage(self):
        for payload in (
            {"email": "not-an-email", "password": "password1"},
            {"email": "a@example.com", "password": "short"},
            {"email": "a@example.com"},
            {"password": "password1"},
        ):
            status, _body, token = self.app.auth_signup(payload)
            self.assertEqual(status, 400, payload)
            self.assertIsNone(token)
        user, token = self.signup()
        stored = self.app.db.get_user_by_email("a@example.com")
        self.assertNotIn("password1", stored["password_hash"])
        self.assertTrue(stored["password_hash"].startswith("pbkdf2_sha256$"))
        self.assertTrue(verify_password("password1", stored["password_hash"]))
        # Session token stored only as its SHA-256 hash.
        self.assertIsNone(self.app.db.get_session(token))
        self.assertIsNotNone(self.app.db.get_session(hash_token(token)))

    def test_health_features(self):
        features = self.app.health()["features"]
        self.assertEqual(features["db"], "sqlite")
        self.assertEqual(features["db_status"], "ok")
        self.assertIs(features["auth"], True)
        self.assertIs(features["memory"], True)
        self.assertIs(features["image_generation"], False)


class TestDashboardCrud(V6Base):
    def test_chats_crud_and_ask_persistence(self):
        user, _ = self.signup()
        status, body = self.app.create_chat(user, {})
        self.assertEqual(status, 201)
        chat_id = body["chat"]["id"]
        status, body = self.app.ask(
            {"question": "What is the capital of Germany?",
             "chat_id": chat_id, "images": False}, user)
        self.assertEqual(status, 200)
        self.assertEqual(body["chat_id"], chat_id)
        self.assertIn("Berlin", body["answer"])
        status, body = self.app.get_chat(user, chat_id)
        self.assertEqual([m["role"] for m in body["messages"]],
                         ["user", "assistant"])
        self.assertEqual(body["chat"]["message_count"], 2)
        # Default title becomes the first question.
        self.assertIn("capital", body["chat"]["title"])
        status, body = self.app.list_chats(user)
        self.assertEqual(body["chats"][0]["message_count"], 2)
        # Streamed asks persist too and return chat_id in done.
        events = list(self.app.ask_stream(
            {"question": "What is Python used for?",
             "chat_id": chat_id, "images": False}, user))
        self.assertEqual(events[0]["event"], "meta")
        self.assertEqual(events[-1]["event"], "done")
        self.assertEqual(events[-1]["data"]["chat_id"], chat_id)
        _status, body = self.app.get_chat(user, chat_id)
        self.assertEqual(len(body["messages"]), 4)
        status, _ = self.app.delete_chat(user, chat_id)
        self.assertEqual(status, 200)
        status, _ = self.app.get_chat(user, chat_id)
        self.assertEqual(status, 404)

    def test_guest_dashboard_requires_auth_but_stats_ok(self):
        for call in (
            lambda: self.app.list_chats(None),
            lambda: self.app.create_chat(None, {}),
            lambda: self.app.list_documents(None),
            lambda: self.app.list_memories(None),
            lambda: self.app.create_memory(None, {"text": "x"}),
        ):
            self.assertEqual(call()[0], 401)
        status, body = self.app.stats(None)
        self.assertEqual(status, 200)
        self.assertEqual(body["chats"], 0)
        # v8: stats are user counts only, no backend corpus size.
        self.assertNotIn("sources", body)
        self.assertNotIn("chunks", body)
        self.assertEqual(body["documents"], 0)
        self.assertEqual(body["memories"], 0)
        self.assertEqual(body["recent"], [])
        # Guest ask with a chat_id is refused, guest ask alone works.
        status, _ = self.app.ask(
            {"question": "hi", "chat_id": 1, "images": False})
        self.assertEqual(status, 401)
        status, body = self.app.ask({"question": "hi", "images": False})
        self.assertEqual(status, 200)
        self.assertIsNone(body["chat_id"])

    def test_documents_persist_and_reload(self):
        user, _ = self.signup()
        status, body = self.app.upload(
            {"session_id": "sess1234", "filename": "notes.txt",
             "text": "The secret project codename is BlueFalcon "
                     "and it launches in March."}, user)
        self.assertEqual(status, 200, body)
        self.assertTrue(body["persisted"])
        doc_id = body["document"]["id"]
        status, body = self.app.list_documents(user)
        self.assertEqual(body["documents"][0]["filename"], "notes.txt")
        self.assertGreater(body["documents"][0]["chunks"], 0)
        # A fresh app instance over the same DB reloads the document
        # into the user's retriever (restart survival).
        app2 = small_app(store=self.app.db)
        status, body = app2.ask(
            {"question": "What is the secret project codename in my "
                         "document?", "images": False}, user)
        self.assertIn("BlueFalcon", body["answer"])
        # Delete removes it from DB and retriever.
        status, _ = self.app.delete_document(user, doc_id)
        self.assertEqual(status, 200)
        self.assertEqual(self.app.list_documents(user)[1]["documents"], [])
        status, body = self.app.ask(
            {"question": "What is the secret project codename in my "
                         "document?", "images": False}, user)
        self.assertNotIn("BlueFalcon", body["answer"])

    def test_memory_crud_and_stats(self):
        user, _ = self.signup()
        status, body = self.app.create_memory(
            user, {"text": "User prefers Python"})
        self.assertEqual(status, 201)
        memory_id = body["memory"]["id"]
        self.assertEqual(
            self.app.list_memories(user)[1]["memories"][0]["text"],
            "User prefers Python")
        self.app.create_chat(user, {"title": "Trip"})
        status, body = self.app.stats(user)
        self.assertEqual(body["chats"], 1)
        self.assertEqual(body["memories"], 1)
        self.assertTrue(body["recent"])
        status, _ = self.app.delete_memory(user, memory_id)
        self.assertEqual(status, 200)
        status, _ = self.app.delete_memory(user, memory_id)
        self.assertEqual(status, 404)


class TestMemoryRetrieval(V6Base):
    def test_auto_memory_and_recall(self):
        user, _ = self.signup()
        status, body = self.app.ask(
            {"question": "remember that my favourite colour is blue",
             "images": False}, user)
        self.assertEqual(body["memory_saved"],
                         "My favourite colour is blue")
        self.assertIn("Saved to your memory", body["answer"])
        status, body = self.app.ask(
            {"question": "my name is Lokesh", "images": False}, user)
        self.assertEqual(body["memory_saved"], "User's name is Lokesh")
        status, body = self.app.ask(
            {"question": "I prefer tea over coffee", "images": False}, user)
        self.assertEqual(body["memory_saved"],
                         "User prefers tea over coffee")
        status, body = self.app.ask(
            {"question": "what is my name?", "images": False}, user)
        self.assertIn("Lokesh", body["answer"])
        self.assertTrue(body["memory_used"])
        status, body = self.app.ask(
            {"question": "what is my favourite colour?",
             "images": False}, user)
        self.assertIn("blue", body["answer"])

    def test_guest_remember_asks_to_sign_in(self):
        status, body = self.app.ask(
            {"question": "remember that I like tea", "images": False})
        self.assertIsNone(body["memory_saved"])
        self.assertIn("sign in", body["answer"])

    def test_memory_in_extractive_fallback_note(self):
        user, _ = self.signup()
        self.app.create_memory(
            user, {"text": "User is studying Python data analysis"})
        status, body = self.app.ask(
            {"question": "What is Python used for in data analysis?",
             "images": False}, user)
        self.assertEqual(body["memory_used"],
                         ["User is studying Python data analysis"])
        self.assertIn("Used your saved context", body["answer"])

    def test_memory_injected_into_ai_prompt(self):
        user, _ = self.signup()
        self.app.create_memory(
            user, {"text": "User prefers Python for data analysis"})
        os.environ["NVIDIA_API_KEY"] = "test-key"
        seen = {}

        def fake_urlopen(request, timeout=None):
            seen["payload"] = json.loads(request.data.decode())
            payload = {"choices": [{"message": {"content": "Use Python."}}]}
            return _FakeResponse(payload)

        with mock.patch("rag.answer.urllib.request.urlopen", fake_urlopen):
            status, body = self.app.ask(
                {"question": "Which language should I use for data "
                             "analysis projects?", "images": False}, user)
        self.assertEqual(status, 200)
        prompt_text = json.dumps(seen["payload"])
        self.assertIn("Saved user context", prompt_text)
        self.assertIn("User prefers Python", prompt_text)
        self.assertNotIn("test-key", prompt_text)

    def test_past_messages_context(self):
        user, _ = self.signup()
        _s, body = self.app.create_chat(user, {})
        chat1 = body["chat"]["id"]
        self.app.ask(
            {"question": "What is the capital of Germany and the Spree?",
             "chat_id": chat1, "images": False}, user)
        _s, body = self.app.create_chat(user, {})
        chat2 = body["chat"]["id"]
        status, body = self.app.ask(
            {"question": "Tell me about the capital of Germany",
             "chat_id": chat2, "images": False}, user)
        self.assertGreaterEqual(body["context_used"]["past_messages"], 1)


class TestIsolation(V6Base):
    def test_users_cannot_see_each_others_data(self):
        user_a, _ = self.signup(email="a@example.com")
        user_b, _ = self.signup(email="b@example.com", name="User B")
        _s, body = self.app.create_chat(user_a, {"title": "A chat"})
        chat_id = body["chat"]["id"]
        self.app.ask({"question": "remember that my secret is Falcon",
                      "chat_id": chat_id, "images": False}, user_a)
        _s, body = self.app.upload(
            {"session_id": "sess1234", "filename": "a.txt",
             "text": "AlphaSecret document about falcons."}, user_a)
        doc_id = body["document"]["id"]
        memory_id = self.app.list_memories(user_a)[1]["memories"][0]["id"]

        self.assertEqual(self.app.list_chats(user_b)[1]["chats"], [])
        self.assertEqual(self.app.get_chat(user_b, chat_id)[0], 404)
        self.assertEqual(self.app.delete_chat(user_b, chat_id)[0], 404)
        self.assertEqual(
            self.app.list_documents(user_b)[1]["documents"], [])
        self.assertEqual(self.app.delete_document(user_b, doc_id)[0], 404)
        self.assertEqual(self.app.list_memories(user_b)[1]["memories"], [])
        self.assertEqual(self.app.delete_memory(user_b, memory_id)[0], 404)
        # B cannot post into A's chat, and B's answers never contain
        # A's memory/document content.
        status, _ = self.app.ask(
            {"question": "hi", "chat_id": chat_id, "images": False}, user_b)
        self.assertEqual(status, 404)
        status, body = self.app.ask(
            {"question": "what do you remember about me?",
             "images": False}, user_b)
        self.assertNotIn("Falcon", body["answer"])
        status, body = self.app.ask(
            {"question": "What does my document say about falcons?",
             "images": False}, user_b)
        self.assertNotIn("AlphaSecret", body["answer"])


class _FakeResponse:
    def __init__(self, payload, headers=None):
        self._data = payload if isinstance(payload, bytes) \
            else json.dumps(payload).encode()
        self.headers = headers or {"Content-Type": "application/json"}

    def read(self, size=-1):
        return self._data if size is None or size < 0 \
            else self._data[:size]

    def __enter__(self):
        return self

    def __exit__(self, *args):
        return False


class TestImageGeneration(V6Base):
    def test_router_generate_vs_retrieve(self):
        for question in (
            "Generate an image of a cat in Berlin",
            "draw a cat",
            "create a picture of a robot",
            "paint an image of the sea",
            "make image of a house",
            "Erstelle ein Bild von einer Katze",
        ):
            route = classify(question)
            self.assertEqual(route.intent, "image_generate", question)
            self.assertTrue(route.image_prompt, question)
        for question in (
            "Show me pictures of Berlin",
            "find images of Paris",
        ):
            self.assertEqual(classify(question).intent, "image", question)
        self.assertEqual(
            classify("create a Python function to sort a list").intent,
            "coding")

    def test_unconfigured_fallback_labels_retrieved(self):
        fake = [{"title": "Cat", "thumbnail": "https://x/cat.jpg",
                 "image": "https://x/cat.jpg", "source_page": "https://x",
                 "license": "CC BY", "attribution": "A",
                 "provider": "Wikimedia Commons"}]
        with mock.patch("rag.web.search_images", return_value=fake):
            status, body = self.app.ask(
                {"question": "generate an image of a cat",
                 "images": False})
        self.assertEqual(status, 200)
        self.assertIn("not configured", body["answer"])
        self.assertEqual(body["generated_images"], [])
        self.assertEqual(body["image_generation"],
                         {"configured": False,
                          "status": "not_configured",
                          "provider": None, "model": None,
                          "working_model": None,
                          "attempted_models": [],
                          "candidate_models": [],
                          "key_source": None})
        self.assertEqual(body["images"][0]["generated"], False)
        self.assertEqual(body["images"][0]["retrieved"], True)
        self.assertIn("not AI-generated", body["answer"])

    def test_generate_image_mock_provider(self):
        # v8: IMAGE_API_KEY alone = NVIDIA; OpenAI needs provider.
        os.environ["IMAGE_API_KEY"] = "img-secret"
        os.environ["IMAGE_PROVIDER"] = "openai"
        seen = {}

        def fake_urlopen(request, timeout=None):
            seen["url"] = request.full_url
            seen["auth"] = request.get_header("Authorization")
            seen["payload"] = json.loads(request.data.decode())
            return _FakeResponse(
                {"data": [{"b64_json": "iVBORw0KGgoAAAANSUhEUgAAAAgAAAAICAIAAABLbSncAAAA00lEQVR42gHIADf/AAAAACUNW0oatm8nEZQ0bLlBx95OIgNbfQALNQcwQmJVT716XBifaXPEds7pgykOkIQAFmoOO3dpYITEhZEfqp56z6vV9LgwGcWLACGfFUascGu5y5DGJrXTgdrg3P/tNyT6kgAs1BxR4Xd27tKb+y3ACIjlFeMKIj4vL5kANwkjXBZ+gSPZpjA0yz2P8ErqFVdFOmSgAEI+KmdLhYxY4LFlO9Zylvt/8SCMTEWZpwBNczFygIyXjee8mkLhp50GtPgrwVNQzq5PCFiBWWfbXgAAAABJRU5ErkJggg=="}]})

        with mock.patch("rag.imagegen.urllib.request.urlopen",
                        fake_urlopen):
            result = generate_image("a cat in Berlin")
        self.assertEqual(seen["url"],
                         "https://api.openai.com/v1/images/generations")
        self.assertEqual(seen["auth"], "Bearer img-secret")
        self.assertEqual(seen["payload"]["model"], "gpt-image-1")
        self.assertEqual(seen["payload"]["n"], 1)
        self.assertTrue(result["generated"])
        self.assertTrue(result["url"].startswith(
            "data:image/png;base64,"))
        self.assertNotIn("img-secret", json.dumps(result))

    def test_generate_via_ask_and_error_category(self):
        os.environ["IMAGE_API_KEY"] = "img-secret"
        os.environ["IMAGE_BASE_URL"] = "https://images.example.com/v1"
        os.environ["IMAGE_MODEL"] = "test-image-1"

        def ok_urlopen(request, timeout=None):
            return _FakeResponse(
                {"data": [{"url": "https://cdn.example.com/cat.png"}]})

        with mock.patch("rag.imagegen.urllib.request.urlopen", ok_urlopen):
            status, body = self.app.ask(
                {"question": "draw a cat", "images": False})
        self.assertEqual(body["generated_images"][0]["url"],
                         "https://cdn.example.com/cat.png")
        self.assertTrue(body["generated_images"][0]["generated"])
        self.assertEqual(body["image_generation"]["status"], "generated")
        self.assertIs(self.app.health()["features"]["image_generation"],
                      True)

        def auth_error(request, timeout=None):
            raise urllib.error.HTTPError(
                request.full_url, 401, "unauthorized", {}, None)

        with mock.patch("rag.imagegen.urllib.request.urlopen", auth_error), \
                mock.patch("rag.web.search_images", return_value=[]):
            status, body = self.app.ask(
                {"question": "draw a dog", "images": False})
        self.assertEqual(body["image_generation"]["status"], "auth")
        self.assertEqual(body["generated_images"], [])
        self.assertNotIn("img-secret", json.dumps(body))

    def test_imagegen_unconfigured_raises(self):
        with self.assertRaises(ImageGenError) as ctx:
            generate_image("a cat")
        self.assertEqual(ctx.exception.category, "not_configured")


class TestSupabaseStore(V6Base):
    USER_ID = "11111111-1111-1111-1111-111111111111"
    CHAT_ID = "22222222-2222-2222-2222-222222222222"

    def make_store(self, responder):
        store = SupabaseStore(
            "https://proj.supabase.co", "service-role-secret")
        calls = []

        def fake_urlopen(request, timeout=None):
            calls.append(request)
            return responder(request)

        patcher = mock.patch(
            "rag.db.urllib.request.urlopen", fake_urlopen)
        patcher.start()
        self.addCleanup(patcher.stop)
        return store, calls

    def test_headers_prefer_and_user_filters(self):
        def responder(request):
            url = request.full_url
            if request.get_method() == "POST" and "/chats" in url:
                return _FakeResponse([{
                    "id": self.CHAT_ID, "user_id": self.USER_ID,
                    "title": "Trip", "created_at": "2026-12-15T00:00:00Z",
                    "updated_at": "2026-12-15T00:00:00Z"}])
            if "/chats" in url:
                return _FakeResponse([{
                    "id": self.CHAT_ID, "title": "Trip",
                    "created_at": "2026-12-15T00:00:00Z",
                    "updated_at": "2026-12-15T00:00:00Z",
                    "messages": [{"count": 4}]}])
            return _FakeResponse([])

        store, calls = self.make_store(responder)
        chat = store.create_chat(self.USER_ID, "Trip")
        self.assertEqual(chat["id"], self.CHAT_ID)
        request = calls[0]
        self.assertEqual(request.get_header("Apikey"),
                         "service-role-secret")
        self.assertEqual(request.get_header("Authorization"),
                         "Bearer service-role-secret")
        self.assertEqual(request.get_header("Prefer"),
                         "return=representation")
        self.assertEqual(json.loads(request.data.decode())["user_id"],
                         self.USER_ID)
        self.assertTrue(request.full_url.startswith(
            "https://proj.supabase.co/rest/v1/chats"))

        chats = store.list_chats(self.USER_ID)
        self.assertEqual(chats[0]["message_count"], 4)
        query = urllib.parse.unquote(calls[1].full_url)
        self.assertIn(f"user_id=eq.{self.USER_ID}", query)

        store.get_chat(self.USER_ID, self.CHAT_ID)
        query = urllib.parse.unquote(calls[2].full_url)
        self.assertIn(f"id=eq.{self.CHAT_ID}", query)
        self.assertIn(f"user_id=eq.{self.USER_ID}", query)

        store.delete_memory(self.USER_ID, self.CHAT_ID)
        query = urllib.parse.unquote(calls[3].full_url)
        self.assertIn("/memories?", query)
        self.assertIn(f"user_id=eq.{self.USER_ID}", query)
        self.assertEqual(calls[3].get_method(), "DELETE")

    def test_stats_counts_via_content_range(self):
        def responder(request):
            if request.get_method() == "HEAD":
                return _FakeResponse(
                    b"", headers={"Content-Range": "0-0/3"})
            return _FakeResponse([])

        store, calls = self.make_store(responder)
        stats = store.stats(self.USER_ID)
        self.assertEqual(stats["chats"], 3)
        self.assertEqual(stats["messages"], 3)
        head_calls = [c for c in calls if c.get_method() == "HEAD"]
        self.assertTrue(head_calls)
        self.assertEqual(head_calls[0].get_header("Prefer"), "count=exact")
        self.assertIn(f"user_id=eq.{self.USER_ID}",
                      urllib.parse.unquote(head_calls[0].full_url))

    def test_unreachable_supabase_graceful(self):
        def responder(request):
            raise urllib.error.URLError("connection refused")

        store, _calls = self.make_store(responder)
        self.assertFalse(store.ping())
        with self.assertRaises(DbError) as ctx:
            store.list_chats(self.USER_ID)
        self.assertEqual(ctx.exception.category, "unavailable")
        # Health still answers, reporting the backend + status only.
        app = small_app(store=store)
        features = app.health()["features"]
        self.assertEqual(features["db"], "supabase")
        self.assertEqual(features["db_status"], "unavailable")
        self.assertNotIn("supabase.co", json.dumps(features))
        self.assertNotIn("service-role-secret", json.dumps(features))
        # Auth fails gracefully with a category, not a crash.
        status, body, token = app.auth_login(
            {"email": "a@example.com", "password": "password1"})
        self.assertEqual(status, 503)
        self.assertEqual(body["code"], "db_unavailable")
        self.assertIsNone(token)

    def test_store_from_env_selection(self):
        store = store_from_env({
            "SUPABASE_URL": "https://proj.supabase.co",
            "SUPABASE_SERVICE_ROLE_KEY": "key",
        })
        self.assertEqual(store.kind, "supabase")
        with self.assertRaises(DbError):
            store_from_env({"SUPABASE_URL": "https://proj.supabase.co"})
        store = store_from_env({"WISENTRY_DB_PATH": ":memory:"})
        self.assertEqual(store.kind, "sqlite")
        with self.assertRaises(DbError):
            store_from_env({"WISENTRY_DB_PATH": "none"})


class LiveServer:
    def __init__(self, app):
        self.app = app

    def __enter__(self):
        self.server = ThreadingHTTPServer(
            ("127.0.0.1", 0), make_handler(self.app))
        self.thread = threading.Thread(
            target=self.server.serve_forever, daemon=True)
        self.thread.start()
        self.base = f"http://127.0.0.1:{self.server.server_address[1]}"
        return self

    def __exit__(self, *args):
        self.server.shutdown()
        self.server.server_close()

    def request(self, path, *, method="GET", payload=None, headers=None):
        data = json.dumps(payload).encode() if payload is not None else None
        request = urllib.request.Request(
            self.base + path, data=data, method=method,
            headers={"Content-Type": "application/json", **(headers or {})},
        )
        try:
            with urllib.request.urlopen(request, timeout=5) as response:
                return response.status, response.headers, \
                    json.loads(response.read().decode() or "{}")
        except urllib.error.HTTPError as exc:
            raw = exc.read().decode()
            return exc.code, exc.headers, json.loads(raw or "{}")


class TestHandlerAuthCsrf(V6Base):
    def test_cookie_csrf_flow(self):
        with LiveServer(self.app) as server:
            # Guest dashboard + guest ask behaviour.
            status, _h, _b = server.request("/api/chats")
            self.assertEqual(status, 401)
            status, _h, body = server.request("/api/auth/me")
            self.assertEqual(status, 200)
            self.assertIsNone(body["user"])
            status, _h, body = server.request(
                "/api/ask", method="POST",
                payload={"question": "hi", "images": False})
            self.assertEqual(status, 200)

            # Signup sets an HttpOnly SameSite=Lax cookie (no Secure
            # on plain http), no CSRF header needed.
            status, headers, body = server.request(
                "/api/auth/signup", method="POST",
                payload={"email": "a@example.com",
                         "password": "password1", "name": "A"})
            self.assertEqual(status, 201)
            cookie = headers.get("Set-Cookie")
            self.assertIn("wisentry_session=", cookie)
            self.assertIn("HttpOnly", cookie)
            self.assertIn("SameSite=Lax", cookie)
            self.assertIn("Path=/", cookie)
            self.assertIn("Max-Age=", cookie)
            self.assertNotIn("Secure", cookie)
            session = cookie.split(";")[0]

            status, _h, body = server.request(
                "/api/auth/me", headers={"Cookie": session})
            self.assertEqual(body["user"]["email"], "a@example.com")

            # Authed mutations without the CSRF header -> 403.
            status, _h, body = server.request(
                "/api/chats", method="POST", payload={},
                headers={"Cookie": session})
            self.assertEqual(status, 403)
            self.assertEqual(body["code"], "csrf_required")
            status, _h, _b = server.request(
                "/api/ask", method="POST",
                payload={"question": "hi", "images": False},
                headers={"Cookie": session})
            self.assertEqual(status, 403)

            csrf = {"Cookie": session, "X-WiseNtry-Request": "1"}
            status, _h, body = server.request(
                "/api/chats", method="POST", payload={}, headers=csrf)
            self.assertEqual(status, 201)
            chat_id = body["chat"]["id"]
            status, _h, body = server.request(
                "/api/ask", method="POST",
                payload={"question": "What is the capital of Germany?",
                         "chat_id": chat_id, "images": False},
                headers=csrf)
            self.assertEqual(status, 200)
            self.assertEqual(body["chat_id"], chat_id)
            status, _h, body = server.request(
                f"/api/chats/{chat_id}", headers={"Cookie": session})
            self.assertEqual(len(body["messages"]), 2)
            status, _h, body = server.request(
                "/api/stats", headers={"Cookie": session})
            self.assertEqual(body["chats"], 1)
            self.assertEqual(body["messages"], 2)

            # Memory via API + DELETE with CSRF.
            status, _h, body = server.request(
                "/api/memory", method="POST",
                payload={"text": "User likes Berlin"}, headers=csrf)
            self.assertEqual(status, 201)
            memory_id = body["memory"]["id"]
            status, _h, _b = server.request(
                f"/api/memory/{memory_id}", method="DELETE",
                headers={"Cookie": session})
            self.assertEqual(status, 403)
            status, _h, _b = server.request(
                f"/api/memory/{memory_id}", method="DELETE", headers=csrf)
            self.assertEqual(status, 200)

            # Secure cookie behind an https proxy; logout clears it.
            status, headers, _b = server.request(
                "/api/auth/login", method="POST",
                payload={"email": "a@example.com",
                         "password": "password1"},
                headers={"X-Forwarded-Proto": "https"})
            self.assertEqual(status, 200)
            self.assertIn("Secure", headers.get("Set-Cookie"))
            status, headers, body = server.request(
                "/api/auth/logout", method="POST", payload={},
                headers=csrf)
            self.assertEqual(status, 200)
            self.assertIn("Max-Age=0", headers.get("Set-Cookie"))
            status, _h, body = server.request(
                "/api/auth/me", headers={"Cookie": session})
            self.assertIsNone(body["user"])

    def test_auth_rate_limit_bucket(self):
        self.app.rate_limiter.limits["auth"] = 2
        with LiveServer(self.app) as server:
            for _ in range(2):
                status, _h, _b = server.request(
                    "/api/auth/login", method="POST",
                    payload={"email": "a@example.com",
                             "password": "password1"})
                self.assertEqual(status, 401)
            status, headers, body = server.request(
                "/api/auth/login", method="POST",
                payload={"email": "a@example.com",
                         "password": "password1"})
            self.assertEqual(status, 429)
            self.assertEqual(body["code"], "rate_limited")


if __name__ == "__main__":
    unittest.main()
