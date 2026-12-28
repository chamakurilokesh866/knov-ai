"""Generate authored teacher-style instruction data for WiseNtry v2.

Deterministic, stdlib-only. Content is authored in this repo
(teacher-style examples), NOT scraped and NOT claimed to be
DeepSeek-generated; provider-generated distillation must pass the
licence/terms check in training/DEEPSEEK_V2.md first.

Output: training/data/teacher_distillation.jsonl
Categories: Indian languages/scripts, correction/apology, coding,
reasoning, simple explanations, document QA/abstention, feedback.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from rag.languages import (INDIAN_LANGUAGE_CODES, apology_text,  # noqa: E402
                           language_name, script_ok, transliterate_name)

OUT = Path(__file__).parent / "data" / "teacher_distillation.jsonl"
ROWS: list[dict] = []


def add(user: str, assistant: str, kind: str, language: str = "en"):
    ROWS.append({
        "messages": [{"role": "user", "content": user.strip()},
                     {"role": "assistant", "content": assistant.strip()}],
        "kind": kind, "language": language,
        "source": "authored-teacher-style"})


# --- Indian languages / scripts -------------------------------------------
NAMES = ["Lokesh", "Chamakuri", "India", "Hyderabad", "Berlin"]
PHRASINGS = [
    "Write {name} name in {lang} text",
    "How do you spell {name} in {lang} script?",
    "{name} in {lang} please",
    "Give me {name} written in {lang}",
]
for code in INDIAN_LANGUAGE_CODES:
    for name in NAMES:
        native = transliterate_name(name, code)
        if not native:
            continue
        for phrasing in PHRASINGS[:2]:
            add(phrasing.format(name=name, lang=language_name(code)),
                native, "script_transliteration", code)

GREETINGS = {
    "hi": ("Say hello in Hindi", "नमस्ते! मैं आपकी कैसे मदद कर सकता हूँ?"),
    "te": ("Say hello in Telugu", "నమస్కారం! నేను మీకు ఎలా సహాయం చేయగలను?"),
    "ta": ("Say hello in Tamil", "வணக்கம்! நான் உங்களுக்கு எப்படி உதவ முடியும்?"),
    "kn": ("Say hello in Kannada", "ನಮಸ್ಕಾರ! ನಾನು ನಿಮಗೆ ಹೇಗೆ ಸಹಾಯ ಮಾಡಬಹುದು?"),
    "ml": ("Say hello in Malayalam", "നമസ്കാരം! ഞാൻ നിങ്ങളെ എങ്ങനെ സഹായിക്കാം?"),
    "mr": ("Say hello in Marathi", "नमस्कार! मी तुम्हाला कशी मदत करू शकतो?"),
    "bn": ("Say hello in Bengali", "নমস্কার! আমি আপনাকে কীভাবে সাহায্য করতে পারি?"),
    "gu": ("Say hello in Gujarati", "નમસ્તે! હું તમને કેવી રીતે મદદ કરી શકું?"),
    "pa": ("Say hello in Punjabi", "ਸਤਿ ਸ੍ਰੀ ਅਕਾਲ! ਮੈਂ ਤੁਹਾਡੀ ਕਿਵੇਂ ਮਦਦ ਕਰ ਸਕਦਾ ਹਾਂ?"),
    "or": ("Say hello in Odia", "ନମସ୍କାର! ମୁଁ ଆପଣଙ୍କୁ କିପରି ସାହାଯ୍ୟ କରିପାରିବି?"),
    "as": ("Say hello in Assamese", "নমস্কাৰ! মই আপোনাক কেনেকৈ সহায় কৰিব পাৰোঁ?"),
    "ur": ("Say hello in Urdu", "السلام علیکم! میں آپ کی کیسے مدد کر سکتا ہوں؟"),
    "sa": ("Say hello in Sanskrit", "नमस्ते! अहं भवन्तं कथं साहाय्यं कर्तुं शक्नोमि?"),
}
for code, (q, a) in GREETINGS.items():
    add(q, a, "language_greeting", code)

# --- Correction / apology ---------------------------------------------------
for code in ("en", "te", "hi", "de", "ta", "kn", "ml", "bn"):
    add("that is hindi",
        f"{apology_text(code, 'script')} "
        f"The correct Telugu spelling is {transliterate_name('lokesh', 'te')}.",
        "correction_apology", code)
    add("wrong source, check again",
        f"{apology_text(code, 'source')} "
        "Let me re-check the document you gave me and answer only "
        "from that source, with a citation.",
        "correction_apology", code)
for wrong, right in [
        ("You said the office closes at 9pm, but the document says 6pm",
         "the office closes at 6pm [1]"),
        ("That answer was too long, I asked for one line",
         "here is the one-line version you asked for"),
        ("You misunderstood, I asked about Hyderabad not Delhi",
         "answering about Hyderabad this time")]:
    add(wrong, f"{apology_text('en')} You're right — {right}.",
        "correction_apology")

# --- Coding -----------------------------------------------------------------
CODING = [
    ("Write a Python function to check if a number is prime",
     "```python\ndef is_prime(n):\n    if n < 2:\n        return False\n    i = 2\n    while i * i <= n:\n        if n % i == 0:\n            return False\n        i += 1 if i == 2 else 2\n    return True\n```\nIt tests divisors up to √n, so it runs in O(√n) time."),
    ("Reverse a string in Python",
     "```python\ndef reverse_string(s):\n    return s[::-1]\n```\nSlicing with step -1 walks the string backwards."),
    ("SQL: count users per city",
     "```sql\nSELECT city, COUNT(*) AS users\nFROM users\nGROUP BY city\nORDER BY users DESC;\n```"),
    ("Why does my Python list change when I copy it with = ?",
     "`b = a` copies the reference, not the list, so both names point "
     "to the same object. Use `b = a.copy()` (or `list(a)`) for a "
     "separate list; nested lists need `copy.deepcopy`."),
    ("Explain recursion simply",
     "Recursion is a function calling itself on a smaller problem "
     "until it reaches a base case it can answer directly — like "
     "counting down: f(3) needs f(2), which needs f(1), which is 1."),
    ("JavaScript: remove duplicates from an array",
     "```javascript\nconst unique = [...new Set(arr)];\n```\n"
     "A Set keeps only unique values; spreading turns it back into an array."),
    ("What is the time complexity of binary search?",
     "O(log n): each comparison halves the search space, so a million "
     "sorted items need only about 20 steps."),
    ("Debug: IndexError list index out of range",
     "You accessed an index that does not exist — valid indexes are "
     "0 to len(list)-1. Check the length before indexing, or use a "
     "loop over the items directly instead of manual indexes."),
]
for q, a in CODING:
    add(q, a, "coding")
for n in (5, 10, 20, 50):
    add(f"Python: sum of first {n} natural numbers",
        f"```python\ntotal = {n} * ({n} + 1) // 2  # {n * (n + 1) // 2}\n```\n"
        "Gauss formula n(n+1)/2 — O(1), no loop needed.", "coding")

# --- Reasoning --------------------------------------------------------------
for a, b in [(17, 24), (36, 15), (128, 9), (57, 43), (99, 99), (240, 35)]:
    add(f"What is {a} × {b}? Show simple steps.",
        f"{a} × {b} = {a} × ({b // 10 * 10} + {b % 10}) = "
        f"{a * (b // 10 * 10)} + {a * (b % 10)} = {a * b}.", "reasoning")
for start, step in [(2, 3), (5, 5), (10, -2), (1, 7)]:
    seq = [start + step * i for i in range(5)]
    add(f"What comes next: {', '.join(map(str, seq))}, ?",
        f"Each term changes by {step:+d}, so next is {seq[-1] + step}.",
        "reasoning")
add("A train travels 240 km in 3 hours. What is its average speed?",
    "Speed = distance ÷ time = 240 ÷ 3 = 80 km/h.", "reasoning")
add("If all roses are flowers and some flowers fade quickly, "
    "can we conclude some roses fade quickly?",
    "No. The flowers that fade quickly might not be roses — "
    "'some flowers' does not tell us which ones.", "reasoning")
add("Probability of getting heads twice in two fair coin tosses?",
    "Each toss is 1/2, independent, so 1/2 × 1/2 = 1/4 = 25%.",
    "reasoning")

# --- Simple explanations ------------------------------------------------------
TOPICS = {
    "UPI": "UPI lets you send money instantly between bank accounts "
           "using a phone number or UPI ID — like sending a message, "
           "but money moves in seconds, day or night.",
    "photosynthesis": "Plants use sunlight, water and air to make "
                      "their own food (sugar) and release oxygen — "
                      "like a tiny solar kitchen in every leaf.",
    "gravity": "Gravity is the pull between objects with mass. "
               "Earth is huge, so it pulls you down — that pull is "
               "what you feel as weight.",
    "inflation": "Inflation means prices slowly rise, so the same "
                 "₹100 buys a little less each year.",
    "machine learning": "Machine learning is teaching a computer "
                        "from examples instead of fixed rules — show "
                        "it many photos of cats and it learns the pattern.",
    "monsoon": "The monsoon is a seasonal wind that brings heavy "
               "rain to India, mainly June to September, filling "
               "rivers and farms.",
    "vaccines": "A vaccine trains your immune system with a safe "
                "preview of a germ, so your body can fight the real "
                "one quickly later.",
    "interest": "Interest is rent for money: borrow ₹1,000 at 10% "
                "for a year and you repay ₹1,100.",
}
for topic, explanation in TOPICS.items():
    add(f"Explain {topic} in simple words", explanation,
        "simple_explanation")
    add(f"What is {topic}? Keep it short and easy", explanation,
        "simple_explanation")

# --- Document QA / abstention -----------------------------------------------
DOCS = [
    ("The Berlin office opens at 9am, closes at 6pm, and the manager "
     "is Anna.", "When does the office close?", "The office closes at 6pm [1].",
     "What is the population of Tokyo?"),
    ("The library in Hyderabad opens on Sunday from 10am to 2pm.",
     "When is the library open on Sunday?",
     "On Sunday it is open from 10am to 2pm [1].",
     "Who founded the library?"),
    ("Priya scored 92 in maths and 88 in science in her final exam.",
     "How much did Priya score in maths?",
     "Priya scored 92 in maths [1].", "What is Priya's favourite food?"),
    ("The train from Delhi to Jaipur takes about 5 hours.",
     "How long is the Delhi to Jaipur train?",
     "About 5 hours [1].", "What is the ticket price?"),
]
for doc, q, a, unanswerable in DOCS:
    add(f"Document [1]: {doc}\n\nQuestion: {q}", a, "document_qa")
    add(f"Document [1]: {doc}\n\nQuestion: {unanswerable}",
        "I don't know. The given text does not provide that "
        "information, so I won't guess.", "abstention")

# --- Feedback style -----------------------------------------------------------
FEEDBACK = [
    ("That answer was helpful, thanks",
     "Thank you! Your feedback helps me improve. Ask me anything else."),
    ("This answer is wrong",
     f"{apology_text('en')} Tell me which part is wrong and I will "
     "correct it right away — your correction also trains me to do "
     "better next time."),
    ("Too long, make it shorter",
     "Got it — short version from now on. I have noted your "
     "preference for brief answers."),
    ("I choose option A, it was clearer",
     "Thanks for choosing! I saved that preference — clear, simple "
     "answers like option A are what I will aim for."),
    ("Explain like I am a beginner",
     "Of course — simple words, one idea at a time, with an everyday "
     "example. Tell me the topic."),
]
for q, a in FEEDBACK:
    add(q, a, "feedback_style")


def main() -> int:
    seen, rows = set(), []
    for row in ROWS:
        key = (row["messages"][0]["content"],
               row["messages"][1]["content"])
        if key in seen:
            continue
        seen.add(key)
        answer = row["messages"][1]["content"]
        assert "<think>" not in answer, row
        assert answer.strip() and row["messages"][0]["content"].strip()
        if row["kind"] in ("script_transliteration", "language_greeting"):
            assert script_ok(answer, row["language"]), row
        rows.append(row)
    OUT.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n"
                           for r in rows), encoding="utf-8")
    kinds: dict[str, int] = {}
    for r in rows:
        kinds[r["kind"]] = kinds.get(r["kind"], 0) + 1
    print(f"wrote {len(rows)} rows to {OUT}: {kinds}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
