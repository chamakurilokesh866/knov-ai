"""v15 ChatGPT-style conversation experience (patterns only)."""
import unittest

from rag.router import CODEMIND_SYSTEM_PROMPT, system_prompt_for
from rag.ui import INDEX_HTML


class TestV15ChatStyle(unittest.TestCase):
    def test_layout_patterns(self):
        for marker in ("v15 ChatGPT-style", "chat-group-label",
                       "Previous 7 days", "userMsgEl", "Edit and resend",
                       "streaming", "wisentry-cursor", "max-width:768px",
                       "border-radius:26px"):
            self.assertIn(marker, INDEX_HTML)

    def test_rich_markdown(self):
        for marker in ("md-table-wrap", "isTableSep", "math-block",
                       "task-check", "blockquote", '"del"'):
            self.assertIn(marker, INDEX_HTML)

    def test_wisentry_branding_preserved_no_chatgpt_copy(self):
        self.assertIn("WiseNtry", INDEX_HTML)
        # Only pre-existing honest labelling may mention ChatGPT.
        self.assertNotIn("ChatGPT-style", INDEX_HTML.split("</style>")[1])

    def test_svg_icons_no_emoji_and_mobile_nav(self):
        import unicodedata
        emoji = [c for c in INDEX_HTML if ord(c) >= 0x1F000]
        self.assertEqual(emoji, [])
        for marker in ("v15.1 professional SVG icons", "iconEl", "ICON_PATHS",
                       'class="mobile-nav"', "env(safe-area-inset-bottom)",
                       "min-height:52px", "position:sticky"):
            self.assertIn(marker, INDEX_HTML)
        self.assertGreater(INDEX_HTML.count('class="icon"'), 40)

    def test_answer_style_prompts(self):
        for intent in ("general", "coding", "conversation", "creative"):
            prompt = system_prompt_for(intent)
            self.assertIn("Answer style", prompt)
            self.assertIn("LaTeX", prompt)
            self.assertIn("markdown", prompt)
        self.assertIn("Answer style", CODEMIND_SYSTEM_PROMPT)


if __name__ == "__main__":
    unittest.main()
