"""v15.5: clean ChatGPT-style replies — clutter behind More."""
import unittest
from rag.ui import INDEX_HTML

class CleanReply(unittest.TestCase):
    def test_clutter_behind_more(self):
        self.assertIn("function replyMore()", INDEX_HTML)
        self.assertIn("more.appendChild(meta)", INDEX_HTML)
        self.assertIn("if (panelEl) more.appendChild(panelEl)", INDEX_HTML)
        self.assertIn('addGallery(more, data.images, "retrieved")', INDEX_HTML)
        self.assertIn("more.appendChild(det)", INDEX_HTML)
        self.assertNotIn("col.appendChild(meta)", INDEX_HTML)
        self.assertNotIn("if (panelEl) col.appendChild(panelEl)", INDEX_HTML)
        self.assertNotIn('addGallery(col, data.images, "retrieved")', INDEX_HTML)
        self.assertNotIn('addGallery(shell.col, turn.images, "retrieved")', INDEX_HTML)
    def test_sources_collapsed_and_more_after_actions(self):
        self.assertNotIn("det.open = true;\n    det.appendChild(el(\"summary\", \"\", \"Sources (\"", INDEX_HTML)
        self.assertLess(INDEX_HTML.index("col.appendChild(actions);"),
                        INDEX_HTML.index("if (more.childElementCount > 1) col.appendChild(more);"))
    def test_no_followup_chips_or_bot_name(self):
        self.assertIn('if (false && data.mode !== "error")', INDEX_HTML)
        self.assertIn(".msg.bot .bot-name{display:none}", INDEX_HTML)
    def test_unknown_pass_not_vertical(self):
        self.assertIn(".tm-mark{flex:0 0 auto;min-width:56px;white-space:nowrap", INDEX_HTML)
        self.assertNotIn(".tm-mark{width:14px", INDEX_HTML)
    def test_generated_images_still_visible(self):
        self.assertIn('addGallery(col, data.generated_images, "generated")', INDEX_HTML)

if __name__ == "__main__":
    unittest.main()

class FriendlyReplies(unittest.TestCase):
    def test_short_warm_greeting(self):
        from rag.answer import _CHAT_TEXTS
        from rag.languages import template
        for text in (_CHAT_TEXTS[("greeting", "en")],
                     template("en", "greeting"),
                     template("te", "greeting")):
            self.assertLess(len(text), 90)
            self.assertIn("😊", text)
    def test_occasional_emoji_in_answer_text_only(self):
        from rag.router import ANSWER_STYLE_PROMPT
        self.assertIn("friendly, warm and conversational", ANSWER_STYLE_PROMPT)
        self.assertIn("emoji occasionally in the answer text", ANSWER_STYLE_PROMPT)
        self.assertIn("never in code, maths working", ANSWER_STYLE_PROMPT)
        # UI itself stays SVG-icon only (existing no-emoji UI tests cover it)
        self.assertNotIn("😊", INDEX_HTML)
