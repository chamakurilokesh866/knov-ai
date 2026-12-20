"""v9.1: AI pill must never stick on checking; Send never stuck disabled."""
import unittest

from rag.ui import INDEX_HTML as HTML


class TestHealthSendFix(unittest.TestCase):
    def test_health_fetch_has_timeout_and_retry(self):
        self.assertIn("fetchHealthWithTimeout", HTML)
        self.assertIn("AbortController", HTML)
        self.assertIn("controller.abort(), 3000", HTML)
        self.assertIn('cache: "no-store"', HTML)

    def test_health_error_state_not_checking(self):
        self.assertIn("AI: status unknown — chat works", HTML)
        self.assertIn("Status check failed — chat still works.", HTML)

    def test_send_watchdog_and_listeners(self):
        self.assertIn("setInterval(updateSend, 1000)", HTML)
        self.assertIn('q.addEventListener("keyup", updateSend)', HTML)
        self.assertIn('q.addEventListener("paste"', HTML)

    def test_health_finally_updates_send(self):
        self.assertIn('if (typeof updateSend === "function") updateSend();', HTML)

    def test_ai_pills_null_guarded(self):
        self.assertIn("if (!pill) return;", HTML)


if __name__ == "__main__":
    unittest.main()
