"""v10.3: inline-script HTML-parser trap regression.

A literal HTML comment opener inside the inline <script>, followed
later by a script-tag string, puts the HTML parser into
script-data-double-escaped state: the final closing tag then only
exits the escape instead of closing the script, so the whole page
JS becomes inert text (dead nav, form reloads, stuck hints).
"""
import unittest

from rag.ui import INDEX_HTML


class TestJsInitTrap(unittest.TestCase):
    def test_no_comment_opener_anywhere(self):
        self.assertNotIn("<" + "!--", INDEX_HTML)

    def test_no_nested_script_tag_string(self):
        # Only the two real script blocks may contain a script opener.
        self.assertEqual(INDEX_HTML.count("<script>"), 2)
        self.assertEqual(INDEX_HTML.count("</" + "script>"), 2)

    def test_forms_never_reload_page(self):
        self.assertIn('<form id="form" onsubmit="return false">',
                      INDEX_HTML)
        self.assertIn('<form id="auth-form" onsubmit="return false">',
                      INDEX_HTML)

    def test_error_boundary_and_ready_flag(self):
        self.assertIn("window.__dmReady", INDEX_HTML)
        self.assertIn("Something failed to load", INDEX_HTML)
        # Boundary registered before the main script body.
        self.assertLess(INDEX_HTML.index("__dmReady"),
                        INDEX_HTML.index('"use strict"'))


if __name__ == "__main__":
    unittest.main()
