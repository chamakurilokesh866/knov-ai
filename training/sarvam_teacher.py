"""Sarvam-105B teacher data for WiseNtry — budget-capped, checkpointed.

Third-party teacher data (source="sarvam_teacher"), never own-model output.
Key from env TEACHER_API_KEY only (Render env / Colab secret). No key in code.

Budget: HARD_CAP_INR=90 default. Prices (intro, checked 2026-12-27):
input Rs10 / output Rs25 per 1M tokens, excl. GST -> cost calc applies
1.18 GST safety factor. Before every call the worst-case cost
(prompt estimate + max_tokens) is reserved; call is skipped if it would
cross the cap. Actual usage from the API response settles the ledger in
state.json, so pilot + full runs share one cap. Never auto top-up.

Run:  TEACHER_API_KEY=... python training/sarvam_teacher.py --out DIR [--pilot 5]
Resume: rerun same command; done ids in train/heldout/rejected are skipped.
"""
from __future__ import annotations
import argparse, hashlib, json, os, re, sys, threading, time, urllib.request, urllib.error
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

API_URL = "https://api.sarvam.ai/v2/chat/completions"
MODEL = "sarvam-105b"
PRICE_IN, PRICE_OUT, GST = 10.0, 25.0, 1.18  # Rs per 1M tokens
MAX_TOKENS = 1100

LANGS = [  # code, name, script range (None=Latin), weight repeats
    ("te", "Telugu", (0x0C00, 0x0C7F), 3), ("hi", "Hindi", (0x0900, 0x097F), 3),
    ("ta", "Tamil", (0x0B80, 0x0BFF), 2), ("bn", "Bengali", (0x0980, 0x09FF), 2),
    ("mr", "Marathi", (0x0900, 0x097F), 2), ("kn", "Kannada", (0x0C80, 0x0CFF), 2),
    ("ml", "Malayalam", (0x0D00, 0x0D7F), 2), ("gu", "Gujarati", (0x0A80, 0x0AFF), 1),
    ("pa", "Punjabi", (0x0A00, 0x0A7F), 1), ("or", "Odia", (0x0B00, 0x0B7F), 1),
    ("ur", "Urdu", (0x0600, 0x06FF), 1),
    ("te-Latn", "romanized Telugu (Latin letters)", None, 2),
    ("hi-Latn", "romanized Hindi (Latin letters)", None, 1),
    ("en", "English", None, 1),
]
TOPICS = {
 "math": ["percentages and discount", "simple and compound interest", "fractions and decimals",
   "ratio and proportion", "algebraic equations", "geometry: area and perimeter",
   "trigonometry basics", "probability with coins and dice", "speed distance time",
   "profit and loss", "GST calculation on a bill", "EMI calculation", "averages",
   "number series patterns", "LCM and HCF", "squares cubes and roots"],
 "science": ["photosynthesis", "human digestive system", "electric circuits",
   "acids bases and salts", "heat transfer", "gravity and motion", "water cycle",
   "atoms and molecules", "light reflection and refraction", "sound waves",
   "microorganisms and disease", "solar system", "force and pressure", "chemical reactions"],
 "coding": ["Python loops with examples", "Python functions", "lists vs tuples in Python",
   "debugging a program step by step", "what is an API", "SQL SELECT and WHERE",
   "HTML form basics", "variables and data types", "recursion explained simply",
   "sorting algorithms compared"],
 "general": ["how UPI payments work", "how to write a formal leave application",
   "preparing for a job interview", "saving money as a student", "using a smartphone safely",
   "reading a train timetable", "healthy daily routine", "how banks and interest work",
   "voting in Indian elections", "applying for a PAN card", "digital safety and OTP fraud",
   "study timetable for board exams"],
 "language": ["common grammar mistakes", "formal vs informal speech", "writing a short paragraph",
   "synonyms and antonyms practice", "letter writing format", "story writing with a moral"],
}
LEVELS = ["Class 6", "Class 8", "Class 10", "beginner adult", "college first year"]

def tasks():
    out, seen = [], set()
    cats = list(TOPICS)
    i = 0
    while len(out) < 6000:
        for code, name, rng, w in LANGS:
            for _ in range(w):
                cat = cats[i % len(cats)]; topic = TOPICS[cat][(i // len(cats)) % len(TOPICS[cat])]
                level = LEVELS[i % len(LEVELS)]; i += 1
                key = f"{code}|{cat}|{topic}|{level}|{i//97}"
                tid = "sarvam_" + hashlib.sha1(key.encode()).hexdigest()[:12]
                if tid in seen: continue
                seen.add(tid)
                out.append({"id": tid, "language": code, "lang_name": name,
                            "script": rng, "category": cat, "topic": topic, "level": level})
    return out

def prompt(t):
    math_rule = ("Show formula, substitution, calculation steps, a check, then 'Final answer:'."
                 if t["category"] in ("math",) else
                 "Use clear headings/steps, one worked example, common mistakes, and a self-check question with answer.")
    return (f"Write one detailed teaching answer in {t['lang_name']} only"
            f"{' using its native script' if t['script'] else ''}, for a {t['level']} learner, "
            f"on: {t['topic']}. 260-380 words. {math_rule} "
            "Start with the core idea in 2 lines. Use simple correct language, Indian examples, "
            "exact numbers. No mention of AI, models, or yourself. No placeholders.")

def script_ratio(text, rng):
    if not rng: return 1.0
    letters = [c for c in text if c.isalpha()]
    if not letters: return 0.0
    return sum(1 for c in letters if rng[0] <= ord(c) <= rng[1]) / len(letters)

def validate(text, t):
    words = len(text.split())
    if not 170 <= words <= 520: return f"words={words}"
    if script_ratio(text, t["script"]) < 0.55: return "script"
    low = text.lower()
    for bad in ("as an ai", "language model", "sarvam", "placeholder", "lorem", "[insert"):
        if bad in low: return f"boilerplate:{bad}"
    if t["category"] == "math" and "final answer" not in low and not re.search(r"\d", text):
        return "math_no_answer"
    if len(set(text.split())) < 60: return "repetition"
    return None

class Ledger:
    def __init__(self, out: Path, cap: float):
        self.out, self.cap, self.lock = out, cap, threading.Lock()
        self.state_f = out / "state.json"
        self.spent = json.loads(self.state_f.read_text())["spent_inr"] if self.state_f.exists() else 0.0
        self.reserved = 0.0
    def reserve(self, worst):
        with self.lock:
            if self.spent + self.reserved + worst > self.cap: return False
            self.reserved += worst; return True
    def settle(self, worst, actual):
        with self.lock:
            self.reserved -= worst; self.spent += actual
            self.state_f.write_text(json.dumps(
                {"spent_inr": round(self.spent, 4), "cap_inr": self.cap,
                 "updated": time.strftime("%Y-%m-%dT%H:%M:%S")}, indent=1))

def cost(tok_in, tok_out):
    return (tok_in * PRICE_IN + tok_out * PRICE_OUT) / 1e6 * GST

def call(key, t):
    body = json.dumps({"model": MODEL, "max_tokens": MAX_TOKENS, "temperature": 0.6,
        "reasoning_effort": None,  # thinking OFF: reasoning tokens bill + eat cap
        "messages": [{"role": "user", "content": prompt(t)}]}).encode()
    req = urllib.request.Request(API_URL, data=body, headers={
        "Content-Type": "application/json", "api-subscription-key": key})
    with urllib.request.urlopen(req, timeout=120) as r:
        data = json.loads(r.read())
    text = (data["choices"][0]["message"].get("content") or "").strip()
    u = data.get("usage") or {}
    return text, u.get("prompt_tokens", 400), u.get("completion_tokens", MAX_TOKENS)

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="wisentry-sarvam-teacher")
    ap.add_argument("--cap", type=float, default=90.0, help="hard cap Rs (default 90)")
    ap.add_argument("--pilot", type=int, default=0, help="only N rows this run")
    ap.add_argument("--workers", type=int, default=4)
    a = ap.parse_args()
    key = os.environ.get("TEACHER_API_KEY", "").strip()
    if not key: sys.exit("TEACHER_API_KEY env not set (Colab secret / Render env only)")
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    done = set()
    for name in ("train.jsonl", "heldout.jsonl", "rejected.jsonl"):
        f = out / name
        if f.exists():
            for line in f.read_text(encoding="utf-8").splitlines():
                if line.strip(): done.add(json.loads(line)["id"])
    ledger = Ledger(out, a.cap)
    print(f"cap=Rs{a.cap} already_spent=Rs{ledger.spent:.2f} done={len(done)}")
    todo = [t for t in tasks() if t["id"] not in done]
    if a.pilot: todo = todo[:a.pilot]
    files = {n: open(out / n, "a", encoding="utf-8") for n in
             ("train.jsonl", "heldout.jsonl", "rejected.jsonl")}
    lock, stats = threading.Lock(), {"ok": 0, "rej": 0, "err": 0}
    def work(t):
        worst = cost(600, MAX_TOKENS)
        if not ledger.reserve(worst): return "budget"
        try:
            text, ti, to = call(key, t)
        except Exception as e:  # 403=bad key, 429/503 retry next run; never loop-spend
            ledger.settle(worst, 0)
            with lock: stats["err"] += 1
            print("ERR", t["id"], type(e).__name__, str(e)[:120]); return "err"
        ledger.settle(worst, cost(ti, to))
        why = validate(text, t)
        row = {"id": t["id"], "language": t["language"], "category": t["category"],
               "topic": t["topic"], "source": "sarvam_teacher",
               "messages": [{"role": "user", "content":
                   f"Explain {t['topic']} in detail for a {t['level']} learner."},
                            {"role": "assistant", "content": text}]}
        with lock:
            if why:
                row["reject_reason"] = why
                files["rejected.jsonl"].write(json.dumps(row, ensure_ascii=False) + "\n")
                stats["rej"] += 1
            else:
                split = "heldout.jsonl" if int(t["id"][-2:], 16) % 10 == 0 else "train.jsonl"
                files[split].write(json.dumps(row, ensure_ascii=False) + "\n")
                stats["ok"] += 1
            for f in files.values(): f.flush(); os.fsync(f.fileno())
            if (stats["ok"] + stats["rej"]) % 25 == 0:
                print(f"ok={stats['ok']} rej={stats['rej']} err={stats['err']} "
                      f"spent=Rs{ledger.spent:.2f}/Rs{a.cap}", flush=True)
        return "ok"
    with ThreadPoolExecutor(a.workers) as ex:
        for r in ex.map(work, todo):
            if r == "budget": break
    for f in files.values(): f.close()
    print(f"DONE ok={stats['ok']} rej={stats['rej']} err={stats['err']} "
          f"spent_total=Rs{ledger.spent:.2f} cap=Rs{a.cap} out={out}")
    print("Check Sarvam balance now; keep >=Rs9.96 reserve. No auto top-up.")

if __name__ == "__main__":
    main()
