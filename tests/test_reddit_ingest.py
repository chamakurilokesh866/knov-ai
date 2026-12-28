import importlib.util, json, unittest
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location(
    "ingest_reddit", ROOT / "training" / "reddit_ingest" / "ingest_reddit.py")
ing = importlib.util.module_from_spec(spec); spec.loader.exec_module(ing)

GOOD = {"id": "abc123", "subreddit": "learnpython", "title": "How do I read a CSV file in Python?",
        "selftext": "I have a CSV with names and marks. What is the cleanest way to read it and compute averages?",
        "author": "some_user", "created_utc": 1700000000, "score": 12,
        "permalink": "/r/learnpython/comments/abc123/x/", "over_18": False, "stickied": False}

class RedditIngest(unittest.TestCase):
    def test_no_credentials_no_network(self):
        calls = []
        def opener(req, timeout=30):
            calls.append(req); raise AssertionError("network must not be touched")
        rc = ing.main(["--fetch", "--subreddit", "learnpython"], env={}, opener=opener)
        self.assertEqual(rc, 2); self.assertEqual(calls, [])

    def test_check_config_leaks_no_secret(self):
        env = {"REDDIT_CLIENT_ID": "cid", "REDDIT_CLIENT_SECRET": "s3cr3t-value",
               "REDDIT_USER_AGENT": "wisentry-test/0.1"}
        status = ing.config_status(env)
        self.assertTrue(status["credentials_present"])
        self.assertNotIn("s3cr3t-value", json.dumps(status))

    def test_clean_record_labels_and_drops_author(self):
        rec = ing.clean_record(dict(GOOD))
        self.assertEqual(rec["source"], "reddit_official_api_unreviewed")
        self.assertNotIn("author", rec); self.assertNotIn("some_user", json.dumps(rec))

    def test_pii_and_toxic_filtered(self):
        for bad in ("mail me at a.b@example.com please help with this long question text",
                    "call me on 98765 43210 for details about this long question here",
                    "my aadhaar is 1234 5678 9012 and I need help with this form",
                    "you should kill yourself, this is a long enough body text here"):
            post = dict(GOOD, selftext=bad)
            self.assertIsNone(ing.clean_record(post), bad)
        self.assertIsNone(ing.clean_record(dict(GOOD, over_18=True)))
        self.assertIsNone(ing.clean_record(dict(GOOD, selftext="[deleted]")))

    def test_fetch_uses_official_api_only(self):
        urls = []
        class Resp:
            def __init__(self, payload): self.payload = payload
            def read(self): return json.dumps(self.payload).encode()
            def __enter__(self): return self
            def __exit__(self, *a): return False
        def opener(req, timeout=30):
            urls.append(req.full_url)
            if "access_token" in req.full_url:
                return Resp({"access_token": "tok"})
            return Resp({"data": {"children": [{"data": dict(GOOD)},
                                               {"data": dict(GOOD, id="x", over_18=True)}]}})
        config, missing = ing.load_config(
            {"REDDIT_CLIENT_ID": "c", "REDDIT_CLIENT_SECRET": "s",
             "REDDIT_USER_AGENT": "wisentry-test/0.1"})
        self.assertEqual(missing, [])
        records, stats = ing.fetch_posts(config, ["learnpython"], 25, opener=opener)
        self.assertEqual((stats["fetched"], stats["kept"], stats["filtered"]), (2, 1, 1))
        self.assertTrue(all(u.startswith(("https://www.reddit.com/api/v1/",
                                           "https://oauth.reddit.com/")) for u in urls), urls)

    def test_sft_conversion_separate_label(self):
        rows = ing.to_sft_rows([ing.clean_record(dict(GOOD))])
        self.assertEqual(rows[0]["source"], "reddit_official_api_reviewed")
        self.assertIn("WiseNtry", rows[0]["messages"][0]["content"])

if __name__ == "__main__":
    unittest.main()
