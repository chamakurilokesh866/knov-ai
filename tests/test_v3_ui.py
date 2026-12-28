"""WiseNtry v3 UI tests: ChatGPT-style layout, model selector, labels.

The UI is the embedded ``INDEX_HTML`` served by ``rag.web``; these
tests assert the served markup/JS contract without a browser.
"""

import re
import unittest

from rag.ui import INDEX_HTML


class TestV3ModelSelector(unittest.TestCase):
    def test_model_selector_present(self):
        # v5.1: model chooser lives inside the composer, not the top bar.
        self.assertIn('id="model-pill"', INDEX_HTML)
        self.assertIn('id="model-menu"', INDEX_HTML)
        self.assertIn("Model selector", INDEX_HTML)
        self.assertNotIn('id="model-btn"', INDEX_HTML)
        self.assertIn('aria-haspopup="menu"', INDEX_HTML)

    def test_wisentry_1b_selected_with_subtitle(self):
        self.assertIn("WiseNtry-1B", INDEX_HTML)
        self.assertIn("Fast · documents + world knowledge", INDEX_HTML)
        self.assertIn('aria-checked="true"', INDEX_HTML)
        self.assertIn('data-model="knov-1b"', INDEX_HTML)

    def test_2b_3b_coming_soon_disabled(self):
        for name in ("WiseNtry-2B", "WiseNtry-3B"):
            self.assertIn(name, INDEX_HTML)
        self.assertGreaterEqual(INDEX_HTML.count("Coming soon"), 2)
        self.assertGreaterEqual(INDEX_HTML.count('aria-disabled="true"'), 2)
        self.assertIn("Larger model, in training", INDEX_HTML)

    def test_honest_engine_footnote_no_parameter_claim(self):
        self.assertIn(
            "WiseNtry-1B is our retrieval + server AI engine", INDEX_HTML
        )
        self.assertNotIn("1 billion parameter", INDEX_HTML.lower())
        self.assertNotIn("1b parameters", INDEX_HTML.lower())

    def test_ask_payload_carries_model_id(self):
        self.assertIn('const MODEL_ID = "knov-1b"', INDEX_HTML)
        self.assertIn("model: agentMode", INDEX_HTML)


class TestV3Layout(unittest.TestCase):
    def test_sidebar_new_chat_history_documents(self):
        self.assertIn('id="sidebar"', INDEX_HTML)
        self.assertIn("New chat", INDEX_HTML)
        self.assertIn('id="chat-list"', INDEX_HTML)
        self.assertIn("Your documents", INDEX_HTML)
        self.assertIn("Your Library", INDEX_HTML)
        self.assertNotIn("Built-in sources", INDEX_HTML)
        self.assertIn("wisentry_chats", INDEX_HTML)  # localStorage history

    def test_empty_state_and_suggestion_cards(self):
        self.assertIn("How can I help?", INDEX_HTML)
        for label in (
            "Ask about the world",
            "Upload your CV",
            "Summarise a PDF",
            "Find images",
        ):
            self.assertIn(label, INDEX_HTML)

    def test_composer_and_attach_menu_labels(self):
        self.assertIn("Message WiseNtry-1B…", INDEX_HTML)
        self.assertIn('id="attach-btn"', INDEX_HTML)
        for label in (
            "Upload CV / PDF / DOCX",
            "Upload image for OCR",
            "Paste job description",
        ):
            self.assertIn(label, INDEX_HTML)
        self.assertIn('id="chip-voice"', INDEX_HTML)  # v10: voice wired to mic
        self.assertIn('aria-label="Send message"', INDEX_HTML)

    def test_labelled_toggles(self):
        self.assertIn('id="images"', INDEX_HTML)
        self.assertIn("Source filter", INDEX_HTML)
        self.assertIn('id="source"', INDEX_HTML)
        self.assertIn('id="lang-en"', INDEX_HTML)
        self.assertIn('id="lang-de"', INDEX_HTML)
        self.assertIn("Language", INDEX_HTML)

    def test_drag_drop_overlay_and_progress(self):
        self.assertIn("Drop to upload", INDEX_HTML)
        self.assertIn('id="progress"', INDEX_HTML)
        self.assertIn('role="progressbar"', INDEX_HTML)

    def test_mobile_bottom_nav_no_sidebar_toggle(self):
        # v10 audit: sidebar was unreachable on mobile (no touch
        # path to history/profile/Tools), so a menu button returns;
        # bottom nav remains the primary mobile navigation.
        self.assertIn('id="menu-btn"', INDEX_HTML)
        self.assertIn('data-view="tools"', INDEX_HTML)
        self.assertIn('class="mobile-nav"', INDEX_HTML)
        self.assertIn("max-width:860px", INDEX_HTML)

    def test_keyboard_contract(self):
        self.assertIn("Shift+Enter", INDEX_HTML)
        self.assertIn('e.key === "Escape"', INDEX_HTML)
        self.assertIn('e.key === "Enter" && !e.shiftKey', INDEX_HTML)


class TestV3SafetyAndFeatures(unittest.TestCase):
    def test_no_api_key_input_auth_password_only(self):
        # v6: the only password field is the account auth modal;
        # no API key is ever asked for in the browser.
        self.assertNotIn("Bring Your Own", INDEX_HTML)
        self.assertNotIn('id="api-key"', INDEX_HTML)
        self.assertIn('id="auth-password"', INDEX_HTML)
        self.assertEqual(INDEX_HTML.count('type="password"'), 1)
        self.assertNotIn("/api/test-key", INDEX_HTML)
        self.assertNotIn("payload.llm", INDEX_HTML)
        # No input element may ask for a key/secret; password is
        # only the auth-modal account password.
        for tag in re.findall(r"<input[^>]*>", INDEX_HTML):
            self.assertNotRegex(tag.lower(), r"api[-_ ]?key|secret")
            if "password" in tag.lower():
                self.assertIn('id="auth-password"', tag)
        self.assertIn("AI: server-configured", INDEX_HTML)
        self.assertIn("ai_configured", INDEX_HTML)

    def test_xss_safe_rendering(self):
        self.assertNotIn(".innerHTML", INDEX_HTML)
        self.assertIn("textContent", INDEX_HTML)

    def test_existing_functionality_kept(self):
        for marker in (
            "/api/health",
            "/api/sources?session_id=",
            "/api/ask/stream",
            '"/api/ask"',
            "/api/upload",
            "/api/session/clear",
            "content_base64",
            "tesseract.js",
            "pdfjs-dist",
            "Copy answer",
            "Regenerate",
            "Confidence",
            "Sources (",
            "attribution",
            "Summarise my CV",
            "Match my CV to this job",
        ):
            self.assertIn(marker, INDEX_HTML, marker)

    def test_aria_labels_present(self):
        self.assertGreaterEqual(INDEX_HTML.count("aria-label="), 20)
        for label in (
            'aria-label="Attach or add a document"',
            'aria-label="Message WiseNtry-1B"',
            'aria-label="New chat',
            '"Delete chat: "',  # set via setAttribute in renderChatList
        ):
            self.assertIn(label, INDEX_HTML)


if __name__ == "__main__":
    unittest.main()
