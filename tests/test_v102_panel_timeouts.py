import inspect, unittest
from rag import answer, db, decider, imagegen, research
from rag.ui import INDEX_HTML

class V102(unittest.TestCase):
    def test_right_panel_hidden_drawer(self):
        for m in ['id="right-panel"','id="right-panel-toggle"','id="right-panel-close"',
                  'id="right-panel-backdrop"','wisentry_right_panel',
                  'translateX(105%)','aria-expanded="false"','inert']:
            self.assertIn(m, INDEX_HTML)
        self.assertIn('.home-grid{display:grid;grid-template-columns:minmax(0,1fr)', INDEX_HTML)
    def test_timeouts_bounded(self):
        self.assertLessEqual(answer.AI_TIMEOUT_SECONDS, 18)
        self.assertEqual(inspect.signature(decider.decide).parameters['timeout'].default, 4.0)
        self.assertEqual(inspect.signature(db.SupabaseStore.__init__).parameters['timeout'].default, 3.5)
        self.assertLessEqual(imagegen.TIMEOUT_SECONDS, 45)
        src = inspect.getsource(answer._call_ai_one)
        self.assertIn('deadline', src)
        self.assertIn('deadline', inspect.getsource(decider.decide))
if __name__ == '__main__':
    unittest.main()
