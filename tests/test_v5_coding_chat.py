"""WiseNtry v5: coding + conversation + creative intents, persona,
CodeMind-1B coding agent with Auto switching, code-block UI."""

import json
import os
import unittest
from unittest import mock

from rag.answer import (
    CODING_SYSTEM_PROMPT,
    CONVERSATION_SYSTEM_PROMPT,
    CREATIVE_SYSTEM_PROMPT,
    PERSONA_SYSTEM_PROMPT,
    general_messages,
    reset_ai_state,
)
from rag.router import (
    CODEMIND_NAME,
    CODEMIND_SYSTEM_PROMPT,
    classify,
    resolve_agent,
    system_prompt_for,
)
from rag.ui import INDEX_HTML
from rag.web import RagWebApp, validate_model

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def full_app():
    return RagWebApp.from_directories(
        os.path.join(ROOT, "data", "corpus"),
        os.path.join(ROOT, "data", "datasets"),
    )


class FakeResponse:
    def __init__(self, payload, content_type="application/json"):
        self._data = payload if isinstance(payload, bytes) \
            else json.dumps(payload).encode()
        self.headers = {"Content-Type": content_type}

    def read(self):
        return self._data

    def __iter__(self):
        return iter(self._data.splitlines(keepends=True))

    def __enter__(self):
        return self

    def __exit__(self, *args):
        return False


class V5Base(unittest.TestCase):
    def setUp(self):
        reset_ai_state()
        self.app = full_app()

    def tearDown(self):
        reset_ai_state()

    def mock_ai(self, text="```python\ndef f():\n    return 1\n```\nDone."):
        seen = {}

        def fake_urlopen(request, timeout=None):
            payload = json.loads(request.data.decode())
            # v8 AI suggestions make a second call; keep the main
            # answer payload first for prompt assertions.
            seen.setdefault("payload", payload)
            seen.setdefault("payloads", []).append(payload)
            if payload.get("stream"):
                sse = (
                    'data: {"choices":[{"delta":{"content":'
                    + json.dumps(text) + "}}]}\n\ndata: [DONE]\n\n"
                ).encode()
                return FakeResponse(sse, "text/event-stream")
            return FakeResponse(
                {"choices": [{"message": {"content": text}}]})

        return fake_urlopen, seen


class TestCodingIntent(V5Base):
    def test_coding_detection_en(self):
        for q in (
            "Write a Python function to check for prime numbers",
            "Debug my code: it crashes on empty input",
            "Explain this code: def f(x): return x * 2",
            "Write a SQL query to count users per city",
            "Traceback (most recent call last): ValueError: bad",
            "```python\nprint(1)\n``` why does this fail?",
            "Implement a binary search algorithm for a sorted list",
        ):
            self.assertEqual(classify(q).intent, "coding", q)

    def test_coding_detection_de(self):
        for q in (
            "Schreib eine Python-Funktion für Primzahlen",
            "Schreibe ein Programm, das Dateien sortiert",
            "Ich habe einen Fehler im Code, kannst du helfen?",
            "Erkläre diesen Code: print('hallo')",
            "Schreib eine SQL-Abfrage für alle Nutzer",
        ):
            route = classify(q)
            self.assertEqual(route.intent, "coding", q)
            self.assertEqual(route.language, "de", q)

    def test_knowledge_question_not_coding(self):
        self.assertNotEqual(
            classify("What is Python used for?").intent, "coding")
        self.assertNotEqual(
            classify("What is the capital of France?").intent, "coding")
        # Document-only phrasing wins over coding.
        self.assertNotEqual(
            classify("What code is in my document?").intent, "coding")

    def test_coding_offline_fallback_has_code_block(self):
        with mock.patch.dict(os.environ, {}, clear=True):
            _, body = self.app.ask({
                "question": "Write a Python function to check primes",
                "model": "auto", "images": False,
            })
        self.assertEqual(body["route"]["intent"], "coding")
        self.assertFalse(body["abstained"])
        self.assertIn("```python", body["answer"])
        self.assertIn("server AI", body["answer"])

    def test_coding_with_ai_uses_codemind_prompt_in_auto(self):
        fake, seen = self.mock_ai()
        env = {"NVIDIA_API_KEY": "test-key"}
        with mock.patch.dict(os.environ, env, clear=True), \
                mock.patch("rag.answer.urllib.request.urlopen", fake):
            _, body = self.app.ask({
                "question": "Write a Python function to check primes",
                "model": "auto", "images": False,
                "history": [
                    {"role": "user", "content": "I like Python"},
                    {"role": "assistant", "content": "Great choice!"},
                ],
            })
        self.assertEqual(body["mode"], "general-ai")
        self.assertIn("```python", body["answer"])
        system = seen["payload"]["messages"][0]["content"]
        self.assertIn("CodeMind-1B", system)
        self.assertIn("only do coding", system)
        # History is carried for follow-up context.
        contents = [m["content"] for m in seen["payload"]["messages"]]
        self.assertIn("I like Python", contents)
        self.assertNotIn("test-key", json.dumps(body))


class TestConversationCreative(V5Base):
    def test_conversation_detection_en_de(self):
        for q in ("Tell me a joke", "What do you think about Berlin?",
                  "I feel sad today", "Let's talk about life",
                  "Do you have feelings?"):
            self.assertEqual(classify(q).intent, "conversation", q)
        for q in ("Erzähl einen Witz", "Was denkst du über Berlin?",
                  "Ich fühle mich traurig", "Lass uns reden"):
            route = classify(q)
            self.assertEqual(route.intent, "conversation", q)
            self.assertEqual(route.language, "de", q)

    def test_creative_detection_en_de(self):
        self.assertEqual(
            classify("Write a poem about Berlin").intent, "creative")
        self.assertEqual(
            classify("Tell me a story about a robot").intent, "creative")
        route = classify("Schreib ein Gedicht über Berlin")
        self.assertEqual(route.intent, "creative")
        self.assertEqual(route.language, "de")

    def test_joke_offline_never_abstains(self):
        with mock.patch.dict(os.environ, {}, clear=True):
            _, body = self.app.ask(
                {"question": "Tell me a joke", "images": False})
            _, de = self.app.ask(
                {"question": "Erzähl einen Witz", "images": False})
        self.assertEqual(body["mode"], "chat")
        self.assertFalse(body["abstained"])
        self.assertEqual(de["route"]["language"], "de")
        self.assertFalse(de["abstained"])

    def test_conversation_with_ai_persona(self):
        fake, seen = self.mock_ai("Ha! Good one — tell me more?")
        with mock.patch.dict(os.environ, {"NVIDIA_API_KEY": "k"},
                             clear=True), \
                mock.patch("rag.answer.urllib.request.urlopen", fake):
            _, body = self.app.ask({
                "question": "What do you think about living in Berlin?",
                "model": "auto", "images": False,
            })
        self.assertEqual(body["mode"], "general-ai")
        self.assertEqual(body["label"],
                         "AI conversation — not from documents")
        system = seen["payload"]["messages"][0]["content"]
        self.assertIn("WiseNtry-1B", system)
        self.assertIn("Lokesh Chamakuri", system)


class TestPersonaPrompts(unittest.TestCase):
    def test_persona_shared_and_identity(self):
        for prompt in (CODING_SYSTEM_PROMPT, CONVERSATION_SYSTEM_PROMPT,
                       CREATIVE_SYSTEM_PROMPT):
            self.assertIn("WiseNtry-1B", prompt)
            self.assertIn("Lokesh Chamakuri", prompt)
            self.assertIn("India", prompt)  # v11 worldwide/India-first
            self.assertIn("Simple mode", prompt)
        self.assertIn("pretending to be human", PERSONA_SYSTEM_PROMPT)
        self.assertIn("emergency", CONVERSATION_SYSTEM_PROMPT)
        self.assertIn("complexity", CODING_SYSTEM_PROMPT)
        self.assertIn("CodeMind-1B", CODEMIND_SYSTEM_PROMPT)
        self.assertEqual(system_prompt_for("codemind"),
                         CODEMIND_SYSTEM_PROMPT)
        msgs = general_messages("hi", intent="coding")
        self.assertEqual(msgs[0]["content"], CODING_SYSTEM_PROMPT)


class TestCodeMindAgent(V5Base):
    def test_validate_model_auto_and_codemind(self):
        self.assertEqual(validate_model({"model": "auto"})[0], "auto")
        self.assertEqual(
            validate_model({"model": "CodeMind-1B"})[0], "codemind-1b")
        self.assertEqual(
            validate_model({"mode": "auto"})[0], "auto")
        self.assertEqual(validate_model({})[0], "knov-1b")
        self.assertIsNotNone(validate_model({"model": "knov-2b"})[1])

    def test_resolve_agent(self):
        self.assertEqual(resolve_agent("auto", "coding"),
                         (CODEMIND_NAME, True))
        self.assertEqual(resolve_agent("auto", "document"),
                         ("WiseNtry-1B", False))
        self.assertEqual(resolve_agent("codemind-1b", "document"),
                         (CODEMIND_NAME, False))
        self.assertEqual(resolve_agent("knov-1b", "coding"),
                         ("WiseNtry-1B", False))

    def test_auto_switch_coding_vs_document(self):
        with mock.patch.dict(os.environ, {}, clear=True):
            _, code = self.app.ask({
                "question": "Write a Python function to sort a list",
                "model": "auto", "images": False,
            })
            _, doc = self.app.ask({
                "question": "What is the capital of France?",
                "model": "auto", "images": False,
            })
        self.assertEqual(code["active_agent"], "CodeMind-1B")
        self.assertTrue(code["auto_switched"])
        self.assertEqual(code["agent_mode"], "auto")
        self.assertEqual(doc["active_agent"], "WiseNtry-1B")
        self.assertFalse(doc["auto_switched"])

    def test_manual_codemind_redirects_non_coding(self):
        with mock.patch.dict(os.environ, {}, clear=True):
            _, body = self.app.ask({
                "question": "What is the capital of France?",
                "model": "codemind-1b", "images": False,
            })
        self.assertEqual(body["active_agent"], "CodeMind-1B")
        self.assertFalse(body["auto_switched"])
        self.assertIn("I'm CodeMind-1B, I only do coding", body["answer"])
        self.assertIn("switch to WiseNtry-1B", body["answer"])
        self.assertIn("Paris", body["answer"])  # still helpful, short

    def test_manual_codemind_coding_and_wisentry_coding(self):
        with mock.patch.dict(os.environ, {}, clear=True):
            _, cm = self.app.ask({
                "question": "Write a SQL query to count users per city",
                "model": "codemind-1b", "images": False,
            })
            _, dm = self.app.ask({
                "question": "Write a SQL query to count users per city",
                "model": "knov-1b", "images": False,
            })
        self.assertEqual(cm["active_agent"], "CodeMind-1B")
        self.assertIn("```sql", cm["answer"])
        self.assertEqual(dm["active_agent"], "WiseNtry-1B")
        self.assertFalse(dm["auto_switched"])

    def test_stream_auto_switch_meta_and_done(self):
        fake, _seen = self.mock_ai("```python\nprint(1)\n```")
        with mock.patch.dict(os.environ, {"NVIDIA_API_KEY": "k"},
                             clear=True), \
                mock.patch("rag.answer.urllib.request.urlopen", fake):
            events = list(self.app.ask_stream({
                "question": "Write Python code to print hello",
                "model": "auto", "images": False,
            }))
        meta = events[0]["data"]
        self.assertEqual(meta["active_agent"], "CodeMind-1B")
        self.assertTrue(meta["auto_switched"])
        done = events[-1]["data"]
        self.assertEqual(done["active_agent"], "CodeMind-1B")
        self.assertTrue(done["auto_switched"])
        self.assertIn("CodeMind-1B", done["label"])

    def test_health_agents(self):
        features = self.app.health()["features"]
        self.assertIn("CodeMind-1B", features["agents"])
        self.assertIn("auto", features["agents"])
        self.assertTrue(features["auto_switch"])


class TestV5Ui(unittest.TestCase):
    def test_selector_auto_wisentry_codemind_coming_soon(self):
        for marker in (
            'data-model="auto"', 'data-model="knov-1b"',
            'data-model="codemind-1b"', 'data-model="knov-2b"',
            'data-model="knov-3b"', "CodeMind-1B",
            "Coding Agent", "Auto-switches WiseNtry / CodeMind / VisionMind",
            "Ask CodeMind-1B to code...",
            "Auto-switched to ",
            'agentMode', '"auto"',
        ):
            self.assertIn(marker, INDEX_HTML, marker)

    def test_code_block_rendering(self):
        for marker in (
            "code-block", "code-head", "code-lang", "copy-code",
            "Download", "Wrap", "Run", "code-lines", "highlightCode",
            "tok-kw", "tok-str",
            "tok-com", "language-", ".badge.codemind",
            "agent-codemind",
        ):
            self.assertIn(marker, INDEX_HTML, marker)
        # Highlighting builds DOM text nodes, never innerHTML.
        self.assertNotIn("innerHTML", INDEX_HTML)

    def test_cards_and_coding_templates(self):
        for marker in (
            'data-action="code"', "Write code",
            'data-action="chat"', "Just chat",
            'data-template="debug-code"', "Debug my code",
            'data-template="explain-code"', "Explain code",
            'data-template="sql-query"', "SQL query",
            'data-template="python-function"', "Python function",
        ):
            self.assertIn(marker, INDEX_HTML, marker)

    def test_no_key_input_still(self):
        # v6: only password field is the auth modal account password.
        self.assertEqual(INDEX_HTML.count('type="password"'), 1)
        self.assertIn('id="auth-password"', INDEX_HTML)
        self.assertNotIn('id="api-key"', INDEX_HTML)
        self.assertIn("AI: server-configured", INDEX_HTML)


if __name__ == "__main__":
    unittest.main()
