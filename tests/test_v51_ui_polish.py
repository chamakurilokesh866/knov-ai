"""WiseNtry v5.1 UI polish: compact footer, in-composer model chooser.

User feedback: answer chips / like-dislike / copy / regenerate /
follow-ups were too big; the model chooser should sit inside the
input field like ChatGPT, Auto should be a toggle, and the overall
look should be professional with less styling.
"""

import unittest
from html.parser import HTMLParser

from rag.ui import INDEX_HTML


class _ComposerTree(HTMLParser):
    """Record the ancestor chain of every id inside the composer."""

    VOID = {"input", "br", "img", "hr", "meta", "link"}

    def __init__(self):
        super().__init__()
        self.stack = []          # (tag, class, id)
        self.ancestors = {}      # id -> list of ancestor classes

    def handle_starttag(self, tag, attrs):
        attr = dict(attrs)
        if attr.get("id"):
            self.ancestors[attr["id"]] = [c for _, c, _ in self.stack]
        if tag not in self.VOID:
            self.stack.append((tag, attr.get("class", ""), attr.get("id", "")))

    def handle_endtag(self, tag):
        for i in range(len(self.stack) - 1, -1, -1):
            if self.stack[i][0] == tag:
                del self.stack[i:]
                break


class TestComposerModelChooser(unittest.TestCase):
    def test_model_pill_inside_composer_bottom_row(self):
        # Order inside the composer: textarea, attach, model pill,
        # Auto toggle, send — the chooser is in the input field.
        order = [
            INDEX_HTML.index('id="q"'),
            INDEX_HTML.index('class="composer-row"'),
            INDEX_HTML.index('id="attach-btn"'),
            INDEX_HTML.index('id="model-pill"'),
            INDEX_HTML.index('id="mic-btn"'),
            INDEX_HTML.index('id="send-btn"'),
        ]
        self.assertEqual(order, sorted(order))

    def test_all_controls_inside_single_composer_row(self):
        # v5.2 regression: a stray </div> closed .composer-row after
        # the model pill, so spacer/Auto/mic/gear/send became children
        # of the column-flex .composer-box and stacked vertically.
        tree = _ComposerTree()
        tree.feed(INDEX_HTML)
        for control in ("attach-btn", "model-pill",
                        "mic-btn", "send-btn"):
            self.assertIn("composer-row", tree.ancestors[control],
                          f"{control} must be inside .composer-row")
            self.assertIn("composer-box", tree.ancestors[control])
        # Textarea sits above the row, inside the box only.
        self.assertIn("composer-box", tree.ancestors["q"])
        self.assertNotIn("composer-row", tree.ancestors["q"])

    def test_composer_toolbar_row_css(self):
        self.assertIn(".composer-box{display:flex;flex-direction:column",
                      INDEX_HTML)
        self.assertIn(".composer-row{display:flex;flex-direction:row;"
                      "flex-wrap:nowrap;align-items:center", INDEX_HTML)
        self.assertIn(".composer-spacer{flex:1 1 auto;min-width:8px}",
                      INDEX_HTML)
        self.assertIn("#q{width:100%", INDEX_HTML)
        self.assertIn("max-height:180px;overflow-y:auto", INDEX_HTML)
        # Mobile: row may wrap instead of overflowing.
        self.assertIn("@media(max-width:480px)", INDEX_HTML)
        self.assertIn(".composer-row{flex-wrap:wrap", INDEX_HTML)

    def test_no_top_bar_model_selector(self):
        self.assertNotIn('id="model-btn"', INDEX_HTML)
        # Minimal top header only: small agent name, no selector.
        self.assertIn('id="top-agent-name"', INDEX_HTML)

    def test_dropdown_opens_upward_from_pill(self):
        self.assertIn("#model-menu{top:auto;bottom:calc(100% + 8px)",
                      INDEX_HTML)
        for model in ("auto", "knov-1b", "codemind-1b",
                      "knov-2b", "knov-3b"):
            self.assertIn(f'data-model="{model}"', INDEX_HTML)
        self.assertGreaterEqual(INDEX_HTML.count("Coming soon"), 2)

    def test_auto_toggle_persisted_and_locks_when_off(self):
        self.assertIn('id="auto-toggle"', INDEX_HTML)
        self.assertIn('aria-label="Auto switch agents"', INDEX_HTML)
        self.assertIn("wisentry_auto_switch", INDEX_HTML)
        self.assertIn("wisentry_selected_agent", INDEX_HTML)
        # Effective payload model derives from toggle + selection.
        self.assertIn('agentMode = autoSwitch ? "auto" : selectedAgent',
                      INDEX_HTML)
        self.assertIn("model: agentMode", INDEX_HTML)
        # Picking a model from the pill locks to it (Auto off).
        self.assertIn("autoSwitch = false; /* picking a model locks to it */",
                      INDEX_HTML)


class TestCompactAnswerFooter(unittest.TestCase):
    def test_tiny_chips(self):
        self.assertIn(".badge,.route-chip{border-radius:999px;"
                      "padding:1px 7px;font-size:11px", INDEX_HTML)
        self.assertIn(".meta{gap:5px;margin-top:8px;font-size:11px}",
                      INDEX_HTML)

    def test_single_compact_action_row(self):
        self.assertIn('"answer-actions"', INDEX_HTML)
        self.assertIn(".answer-actions button{height:26px", INDEX_HTML)
        self.assertIn("font-size:11.5px", INDEX_HTML)
        # v15.4: copy/regenerate are SVG icon + text label via
        # setIconLabel, not symbol glyphs.
        for marker in ("Like this answer", "Dislike this answer",
                       'setIconLabel(copyBtn,"copy","Copy")',
                       'setIconLabel(regen,"refresh","Regenerate")',
                       'aria-label", "Copy answer"',
                       'aria-label", "Regenerate answer"'):
            self.assertIn(marker, INDEX_HTML, marker)

    def test_small_followup_chips(self):
        self.assertIn(".followups .chip{padding:3px 9px;font-size:11.5px",
                      INDEX_HTML)


class TestProfessionalLessStyle(unittest.TestCase):
    def test_neutral_palette_no_glow(self):
        self.assertIn("--bg:#212121", INDEX_HTML)
        self.assertIn("body{background:var(--bg)}", INDEX_HTML)
        self.assertIn("--shadow:none", INDEX_HTML)

    def test_functionality_kept_no_key_input(self):
        for marker in ("/api/ask/stream", "code-block", "Copy code",
                       "Prompt Templates", "Discover", "Settings",
                       "Sources (", "wisentry_feedback"):
            self.assertIn(marker, INDEX_HTML, marker)
        self.assertEqual(INDEX_HTML.count('type="password"'), 1)  # auth only
        self.assertNotIn("innerHTML", INDEX_HTML)
        self.assertGreaterEqual(INDEX_HTML.count("aria-label="), 20)


if __name__ == "__main__":
    unittest.main()
