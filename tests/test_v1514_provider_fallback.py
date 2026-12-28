import json, os, unittest, urllib.error
from unittest import mock
from rag import answer

def _ok(text="fallback answer"):
    class R:
        def __enter__(self): return self
        def __exit__(self,*a): return False
        def read(self): return json.dumps({"choices":[{"message":{"content":text}}]}).encode()
    return R()

class ProviderFallback(unittest.TestCase):
    def setUp(self):
        answer.reset_ai_state()
        self.env=mock.patch.dict(os.environ,{
            "WISENTRY_BASE_URL":"https://own.example/v1","WISENTRY_MODEL":"knov-1b",
            "NVIDIA_API_KEY":"test-key"},clear=False)
        self.env.start()
        for k in ("LLM_API_KEY","OPENAI_API_KEY","HF_TOKEN"):
            os.environ.pop(k,None)
    def tearDown(self): self.env.stop(); answer.reset_ai_state()

    def test_dead_own_endpoint_falls_through(self):
        calls=[]
        def fake(req,timeout=None):
            calls.append(req.full_url)
            if "own.example" in req.full_url:
                raise urllib.error.HTTPError(req.full_url,500,"err",{},None)
            return _ok()
        with mock.patch("urllib.request.urlopen",fake):
            cfg=answer.env_llm_config(); self.assertEqual(cfg.provider,"wisentry")
            self.assertEqual(answer.call_ai(cfg,[{"role":"user","content":"hi"}]),"fallback answer")
            # second call skips cooled-down own endpoint entirely
            calls.clear()
            self.assertEqual(answer.call_ai(cfg,[{"role":"user","content":"hi"}]),"fallback answer")
            self.assertFalse(any("own.example" in u for u in calls),calls)
        st=answer.ai_status()
        self.assertTrue(st["ai_fallback_configured"])
        self.assertEqual(st["ai_provider_effective"],"third-party")
        blob=json.dumps(st).lower()
        for name in ("nvidia","deepseek-ai","gpt-oss","nemotron","glm"):
            self.assertNotIn(name,blob)

    def test_health_generic(self):
        from rag.web import RagWebApp
        app=RagWebApp.__new__(RagWebApp)
        # minimal attrs health() touches
        app._sources={}
        app.retriever=type("R",(),{"chunks":[]})()
        app.db=None; app._db_ping_lock=__import__("threading").Lock()
        app._db_ping=(0,True); app._db_ping_thread=None
        blob=json.dumps(app.health()).lower()
        for name in ("nvidia","perplexity","deepseek-ai","gpt-oss-20b",
                     "flux","nemotron","black-forest"):
            self.assertNotIn(name,blob,name)
if __name__=="__main__": unittest.main()
