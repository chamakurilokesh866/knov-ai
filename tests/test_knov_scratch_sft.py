import json, subprocess, sys, unittest
from collections import Counter
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "training" / "data" / "wisentry_scratch"

def load(name):
    return [json.loads(l) for l in (DATA / name).read_text(encoding="utf-8").splitlines() if l.strip()]

# The scratch dataset (~100 MB) is local/unpublished and excluded
# from the publish zip, so CI checkouts do not have it. Skip (do
# not fail) when absent; run the full checks wherever it exists.
_REQUIRED = ("train.jsonl", "eval_heldout.jsonl", "manifest.json")
_MISSING = [n for n in _REQUIRED if not (DATA / n).is_file()]

@unittest.skipIf(
    _MISSING,
    "wisentry_scratch dataset absent (local/unpublished, excluded "
    f"from publish zip): missing {_MISSING} under {DATA}",
)
class WiseNtryScratchSFT(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.train = load("train.jsonl"); cls.held = load("eval_heldout.jsonl")
    def test_sizes(self):
        self.assertGreaterEqual(len(self.train), 100000)
        self.assertGreaterEqual(len(self.held), 10000)
    def test_categories_and_languages(self):
        cats = Counter(r["category"] for r in self.train)
        for c in ("indian_languages","documents","coding","reasoning","correction_abstention","detailed_answers",
                  "conversation","study_help","career_jobs","research_sources","tools_agents","safety_privacy",
                  "natural_conversation","finance_money","data_analytics","health_wellness",
                  "creative_writing","government_services","world_languages",
                  "science_general","geography","technology_basics","math_practice"):
            self.assertGreaterEqual(cats[c], 100, c)
        self.assertGreaterEqual(len(Counter(r["language"] for r in self.train)), 32)
        langs = Counter(r["language"] for r in self.train)
        for code in ("kok", "doi", "ar", "fr", "es", "ru", "it", "pt", "nl", "ja", "ko", "th", "vi", "id"):
            self.assertGreaterEqual(langs[code], 100, code)
    def test_honest_source_and_wisentry_system(self):
        for r in self.train + self.held:
            self.assertEqual(r["source"], "templated_authored_seed")
            self.assertTrue(any(n in r["messages"][0]["content"] for n in ("WiseNtry", "Knov")))  # historical dataset identity
            roles = [m["role"] for m in r["messages"]]
            self.assertEqual(roles[0], "system")
            self.assertEqual(roles[-1], "assistant")
            for j, role in enumerate(roles[1:], start=1):
                self.assertEqual(role, "user" if j % 2 == 1 else "assistant")
    def test_natural_multi_turn_conversations(self):
        nat_train = [r for r in self.train if r["category"] == "natural_conversation"]
        nat_held = [r for r in self.held if r["category"] == "natural_conversation"]
        self.assertGreaterEqual(len(nat_train), 40000)
        self.assertGreaterEqual(len(nat_held), 4000)
        for r in nat_train + nat_held:
            # at least 3 full exchanges, tagged as multi-turn follow-ups
            self.assertGreaterEqual(len(r["messages"]), 7)
            self.assertIn("multi_turn", r["tags"])
            self.assertIn("follow_up", r["tags"])
        tags = Counter(t for r in nat_train for t in r["tags"])
        for t in ("correction", "casual", "code_mixed", "clarification",
                  "native_script", "hinglish", "tenglish"):
            self.assertGreater(tags[t], 100, t)
        self.assertGreaterEqual(len(Counter(r["language"] for r in nat_train)), 8)
    def test_no_eval_leakage_or_dupes(self):
        prompts = [r["messages"][1]["content"] for r in self.train + self.held]
        self.assertEqual(len(prompts), len(set(prompts)))
        convos = [tuple(m["content"] for m in r["messages"][1:])
                  for r in self.train + self.held]
        self.assertEqual(len(convos), len(set(convos)))
    def test_no_old_brand_traces(self):
        for name in ("train.jsonl","eval_heldout.jsonl","manifest.json"):
            self.assertNotIn("docu" + "mind", (DATA/name).read_text(encoding="utf-8").lower())
    def test_manifest_matches(self):
        import hashlib
        m = json.loads((DATA/"manifest.json").read_text(encoding="utf-8"))
        self.assertEqual(m["version"], "0.5.0")
        self.assertEqual(m["train_rows"], len(self.train))
        self.assertEqual(m["eval_heldout_rows"], len(self.held))
        self.assertEqual(m["multi_turn_train_rows"],
                         sum(1 for r in self.train if len(r["messages"]) > 3))
        self.assertEqual(m["multi_turn_eval_rows"],
                         sum(1 for r in self.held if len(r["messages"]) > 3))
        self.assertEqual(m["sha256_train"], hashlib.sha256((DATA/"train.jsonl").read_bytes()).hexdigest())
        self.assertEqual(m["sha256_eval"], hashlib.sha256((DATA/"eval_heldout.jsonl").read_bytes()).hexdigest())
    def test_validator_passes(self):
        p = subprocess.run([sys.executable, str(ROOT/"training"/"scratch_sft"/"validate_wisentry_scratch_sft.py")],
                           capture_output=True, text=True)
        self.assertEqual(p.returncode, 0, p.stdout + p.stderr)
        self.assertTrue(json.loads(p.stdout)["ok"])

if __name__ == "__main__":
    unittest.main()
