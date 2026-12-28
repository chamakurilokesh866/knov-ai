"""WiseNtry UI polish: accessibility, 360px overflow, states, copy, keyboard.

Static checks over the embedded page (rag/ui.py INDEX_HTML) so the
polish cannot silently regress: skip link + landmarks, focus ring,
touch targets, light-theme contrast overrides, reduced motion,
aria-busy / assertive error toast, copy fallback for non-secure
contexts, and IME-safe Enter-to-send.
"""

import re
import unittest

from rag.ui import INDEX_HTML


def _lum(hex6):
    chans = [int(hex6[i:i + 2], 16) / 255 for i in (0, 2, 4)]
    chans = [c / 12.92 if c <= 0.03928 else ((c + 0.055) / 1.055) ** 2.4
             for c in chans]
    return 0.2126 * chans[0] + 0.7152 * chans[1] + 0.0722 * chans[2]


def _ratio(fg, bg):
    hi, lo = sorted((_lum(fg), _lum(bg)), reverse=True)
    return (hi + 0.05) / (lo + 0.05)


class TestAccessibility(unittest.TestCase):
    def test_skip_link_and_main_landmark(self):
        self.assertIn('class="skip-link" href="#main-content"', INDEX_HTML)
        self.assertIn('<main class="main" id="main-content"', INDEX_HTML)

    def test_chat_region_and_composer_description(self):
        self.assertIn('role="region" aria-label="Conversation"', INDEX_HTML)
        self.assertIn('aria-describedby="composer-hint"', INDEX_HTML)
        self.assertIn('id="composer-hint"', INDEX_HTML)

    def test_menu_buttons_control_their_menus(self):
        self.assertIn('aria-controls="attach-menu"', INDEX_HTML)
        self.assertIn('aria-controls="model-menu"', INDEX_HTML)

    def test_focus_visible_and_composer_ring(self):
        self.assertIn(":focus-visible{outline:3px solid var(--teal)",
                      INDEX_HTML)
        self.assertIn(".composer-box:focus-within{border-color:var(--teal)",
                      INDEX_HTML)

    def test_touch_targets(self):
        self.assertIn(".icon-btn,#send-btn,#stop-btn{width:40px;height:40px}",
                      INDEX_HTML)
        self.assertIn(".answer-actions button{height:auto;min-height:36px",
                      INDEX_HTML)
        self.assertIn(".mobile-nav button{min-height:48px}", INDEX_HTML)

    def test_reduced_motion_css_and_js(self):
        self.assertIn("@media(prefers-reduced-motion:reduce)", INDEX_HTML)
        self.assertIn("function reducedMotion()", INDEX_HTML)
        # No unconditional smooth scrolling left.
        self.assertNotIn('behavior: "smooth"', INDEX_HTML)

    def test_forced_colors(self):
        self.assertIn("@media(forced-colors:active)", INDEX_HTML)


class TestContrast(unittest.TestCase):
    def test_user_bubble_white_text_passes_aa(self):
        # Darker gradient end so white normal text clears 4.5:1.
        self.assertIn("linear-gradient(120deg,#6d28d9,#9333ea)", INDEX_HTML)
        self.assertGreaterEqual(_ratio("ffffff", "9333ea"), 4.5)
        self.assertGreaterEqual(_ratio("ffffff", "6d28d9"), 4.5)

    def test_muted_text_passes_aa_dark_and_light(self):
        self.assertGreaterEqual(_ratio("a7a3bd", "17171f"), 4.5)
        self.assertGreaterEqual(_ratio("5f5a75", "f4f2fa"), 4.5)

    def test_light_theme_status_overrides(self):
        for rule in ("body.light .status.ok{color:#047857}",
                     "body.light .status.err{color:#b91c1c}",
                     "body.light .notice{color:#92400e"):
            self.assertIn(rule, INDEX_HTML)
        self.assertGreaterEqual(_ratio("047857", "f4f2fa"), 4.5)
        self.assertGreaterEqual(_ratio("b91c1c", "f4f2fa"), 4.5)


class TestMobile360(unittest.TestCase):
    def test_no_fixed_minimum_grids(self):
        self.assertIn(
            ".compare-grid{grid-template-columns:"
            "repeat(auto-fit,minmax(min(260px,100%),1fr))}", INDEX_HTML)
        self.assertIn("grid-template-columns:repeat(2,minmax(0,1fr))",
                      INDEX_HTML)
        self.assertIn("img,video,canvas,table,pre{max-width:100%}",
                      INDEX_HTML)
        self.assertIn(".menu{width:min(340px,calc(100vw - 16px))}",
                      INDEX_HTML)

    def test_mobile_app_grid_single_column(self):
        # Regression: a later 272px+1fr .app rule squeezed main to
        # 272px on 360px phones.
        self.assertIn(".app{grid-template-columns:minmax(0,1fr)}",
                      INDEX_HTML)

    def test_safe_area_and_long_word_wrap(self):
        self.assertIn("env(safe-area-inset-bottom)", INDEX_HTML)
        self.assertIn("overflow-wrap:anywhere", INDEX_HTML)


class TestStatesAndKeyboard(unittest.TestCase):
    def test_loading_state_aria_busy(self):
        self.assertIn('aria-busy="false"', INDEX_HTML)
        self.assertIn('chat.setAttribute("aria-busy", String(asking))',
                      INDEX_HTML)
        self.assertIn('aria-valuenow="0"', INDEX_HTML)

    def test_error_state_is_assertive_and_honest(self):
        self.assertIn('t.setAttribute("role", ok === false ? "alert"',
                      INDEX_HTML)
        self.assertIn('errBox.setAttribute("role", "alert")', INDEX_HTML)
        # A failed ask must not announce "Answer ready".
        self.assertIn('announce(failed ?', INDEX_HTML)

    def test_empty_states_present(self):
        for text in ("No chats yet", "No documents yet",
                     "How can I help?"):
            self.assertIn(text, INDEX_HTML)

    def test_enter_to_send_ime_safe(self):
        self.assertIn(
            'e.key === "Enter" && !e.shiftKey && !e.isComposing '
            '&& e.keyCode !== 229', INDEX_HTML)

    def test_escape_closes_modal_and_returns_focus(self):
        self.assertIn('if (modal && !modal.hidden) { closeAuth(); return; }',
                      INDEX_HTML)
        self.assertIn('else if (inSidebar && $("menu-btn"))', INDEX_HTML)


class TestCopyButtons(unittest.TestCase):
    def test_copy_fallback_for_insecure_contexts(self):
        self.assertIn("async function copyText(text)", INDEX_HTML)
        self.assertIn("window.isSecureContext", INDEX_HTML)
        self.assertIn('document.execCommand("copy")', INDEX_HTML)

    def test_both_copy_buttons_use_helper_and_reset(self):
        self.assertIn("flashCopyLabel(b, await copyText(code)", INDEX_HTML)
        self.assertIn("await copyText(data.answer_full || data.answer)",
                      INDEX_HTML)
        # Failure label resets too (no stuck "Copy failed").
        self.assertIn("btn._copyTimer = setTimeout", INDEX_HTML)
        self.assertIn('announce(ok ? "Copied to clipboard" : "Copy failed")',
                      INDEX_HTML)
        # No bare clipboard call left outside the helper.
        self.assertEqual(INDEX_HTML.count("navigator.clipboard.writeText"), 1)


class TestNoOldTraces(unittest.TestCase):
    def test_zero_old_brand_traces(self):
        old = "docu" + "mind"
        for word in (old, old.title(), old.capitalize()):
            self.assertNotIn(word, INDEX_HTML)
        self.assertIn("WiseNtry", INDEX_HTML)


if __name__ == "__main__":
    unittest.main()
