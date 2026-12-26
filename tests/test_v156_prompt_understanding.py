"""v15.6: prompt understanding — 100-prompt eval + pipeline."""
import unittest

from rag.answer import general_messages, _offline_chat_fallback
from rag.instructions import extract_instructions
from rag.router import classify
from rag.taskflow import detect_task
from rag.tools import route_prompt
from tests.prompt_eval_cases import CASES


class Eval100(unittest.TestCase):
    def test_100_prompts(self):
        self.assertEqual(len(CASES), 100)
        failures = []
        for cat, prompt, intents, extra in CASES:
            hist = extra.get("history") or []
            route = classify(prompt, has_uploads=bool(extra.get("uploads")),
                             has_history=bool(hist))
            if route.intent not in intents:
                failures.append(f"{prompt!r}: {route.intent} not in {intents}")
            if "lang" in extra and route.language != extra["lang"]:
                failures.append(f"{prompt!r}: lang {route.language}")
            if "needs_upload" in extra and \
                    route.needs_upload != extra["needs_upload"]:
                failures.append(f"{prompt!r}: needs_upload")
            if extra.get("doc_only") and not route.document_only:
                failures.append(f"{prompt!r}: not document_only")
            if extra.get("task") and not detect_task(prompt) \
                    and not route_prompt(prompt):
                failures.append(f"{prompt!r}: no task/tool")
            if extra.get("tool"):
                r = route_prompt(prompt)
                if not r or extra["tool"] not in r["tool_id"]:
                    failures.append(f"{prompt!r}: tool {r}")
            for k, v in (extra.get("ins") or {}).items():
                if extract_instructions(prompt).to_dict().get(k) != v:
                    failures.append(f"{prompt!r}: ins {k}")
        self.assertEqual(failures, [])


class InstructionPipeline(unittest.TestCase):
    def test_instruction_block_outranks_depth(self):
        msgs = general_messages(
            "Explain UPI in a table, no headings, in one sentence",
            [], "general", language="en")
        system = msgs[0]["content"]
        self.assertIn("explicit instructions for THIS reply", system)
        self.assertIn("markdown table", system)
        self.assertIn("do not use headings", system)
        self.assertIn("exactly 1 sentence", system)

    def test_code_only_and_json_only(self):
        self.assertEqual(
            extract_instructions("write code only, no explanation").format,
            "code_only")
        ins = extract_instructions("Answer only in JSON: capital of India")
        self.assertEqual((ins.format, ins.only), ("json", True))

    def test_negations_cancel_format(self):
        ins = extract_instructions("Don't use a table, explain in paragraphs")
        self.assertTrue(ins.no_table)
        self.assertEqual(ins.format, "paragraphs")

    def test_clarify_friendly(self):
        route = classify("make it better")
        ans = _offline_chat_fallback("make it better", route)
        self.assertIn("😊", ans.text)
        self.assertIn("what exactly", ans.text)

    def test_math_offline_steps(self):
        route = classify("15% of 200 is how much")
        ans = _offline_chat_fallback("15% of 200 is how much", route)
        self.assertIn("Final answer:** 30", ans.text)
        self.assertIn("Check", ans.text)

    def test_writing_offline_template(self):
        q = "help me write a leave application for tomorrow"
        ans = _offline_chat_fallback(q, classify(q))
        self.assertIn("leave", ans.text.lower())
        self.assertNotIn("upload", ans.text.lower())

    def test_greeting_with_request_not_hijacked(self):
        self.assertNotEqual(
            classify("good morning, what is the capital of France?").intent,
            "greeting")
        self.assertEqual(classify("hi").intent, "greeting")

    def test_research_not_hijacked(self):
        self.assertNotEqual(classify("What is electric current?").intent,
                            "research")
        self.assertEqual(
            classify("What are the latest news about ISRO today?").intent,
            "research")


if __name__ == "__main__":
    unittest.main()
