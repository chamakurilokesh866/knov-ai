#!/usr/bin/env python3
"""Generate WiseNtry-1B v2 instruction data from this repo's own corpus + datasets.

Stdlib only. Reads data/corpus/*.md and data/datasets/* and writes
training/data/knov_instruction.jsonl with one JSON object per line:

    {"instruction": ..., "input": ..., "output": ...,
     "type": ..., "lang": "en"|"de", "source": ...}

Example types
-------------
grounded_qa     answer a question using only a supplied document chunk, cite [1]
summarise       summarise a document section, cite [1]
explain         explain a section heading simply, grounded in the chunk
abstention      question the supplied document cannot answer -> say so (EN + DE)
dataset_qa      repo QA pairs, plain and document-grounded variants
german_vocab    DE<->EN translation + example-sentence tasks from vocab CSVs
job_skills      CV guidance from the synthetic job-skills rows
cv_keywords     keyword advice per role from cv_keywords.json
cv_guidance     synthetic CV profile -> summarise / improve / match-a-JD tasks

Everything is derived from files already in this repo (authored/synthetic
sample content, MIT) -- no external download, no real personal data.
Deterministic: fixed seed, sorted inputs, de-duplicated by instruction text.

Usage:
    python3 training/make_instruction_data.py [--out PATH] [--seed 42]
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import random
import re
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
CORPUS = REPO / "data" / "corpus"
DATASETS = REPO / "data" / "datasets"
DEFAULT_OUT = REPO / "training" / "data" / "knov_instruction.jsonl"

ABSTAIN_EN = [
    "I don't have that in the documents I can search, so I won't guess. "
    "Try asking about the topics in the document, or upload a document that covers it.",
    "The document provided does not contain that information, so I can't answer "
    "from it. I would rather say I don't know than make something up.",
    "That isn't covered in the document I was given. If you upload a document "
    "about it, I can answer with citations.",
]
ABSTAIN_DE = [
    "Dazu steht nichts in den Dokumenten, die ich durchsuchen kann, also rate ich "
    "nicht. Fragen Sie gern zu den Themen im Dokument oder laden Sie ein passendes "
    "Dokument hoch.",
    "Das bereitgestellte Dokument enthält diese Information nicht, daher kann ich "
    "daraus nicht antworten. Ich sage lieber, dass ich es nicht weiß, als etwas zu erfinden.",
]

# Synthetic CV profiles for guidance tasks (invented people, no real data).
CV_PROFILES = [
    ("Data Analyst (working student)",
     "M.Sc. Data Science student in Berlin. Skills: Python, SQL, Power BI, Excel. "
     "Built a retail sales dashboard and a RAG chatbot project. B.Tech in Computer Science. "
     "English fluent, German A1.",
     "Working Student Data Analyst: Python, SQL, dashboards, data cleaning, German B1 preferred."),
    ("Software Developer (working student)",
     "M.Sc. student, Berlin. Skills: TypeScript, Next.js, PostgreSQL, REST APIs. "
     "Built a hospital appointment booking portal and a video chat app. English fluent, German A2.",
     "Working Student Full-Stack Developer: React/Next.js, TypeScript, APIs, testing."),
    ("Machine Learning Intern",
     "Data Science master's student. Skills: Python, scikit-learn, NLP, BM25/TF-IDF retrieval, "
     "evaluation. Published a bilingual RAG assistant with citations and abstention. German A1.",
     "ML Intern: Python, NLP, retrieval, model evaluation, English fluent."),
    ("Business Analyst (mini-job)",
     "Student with Excel, Power BI and SQL. Experience in sales support and reporting. "
     "English fluent, German B1.",
     "Mini-job Business Analyst: reporting, KPI dashboards, stakeholder communication."),
]

# --- coding + conversation (v2 expansion) -----------------------------------
CODING = [
 ("Write a Python function to check if a string is a palindrome.",
  "```python\ndef is_palindrome(s: str) -> bool:\n    t = ''.join(c.lower() for c in s if c.isalnum())\n    return t == t[::-1]\n```\nIt normalises case and ignores punctuation, then compares with the reverse."),
 ("Write a Python function for Fibonacci with memoisation.",
  "```python\nfrom functools import lru_cache\n\n@lru_cache(maxsize=None)\ndef fib(n: int) -> int:\n    return n if n < 2 else fib(n - 1) + fib(n - 2)\n```\nCaching makes it O(n) instead of exponential."),
 ("Explain this Python code: [x*x for x in range(10) if x % 2 == 0]",
  "It is a list comprehension: for each x in 0..9, keep only even x, and collect x squared. Result: [0, 4, 16, 36, 64]."),
 ("Debug: my Python loop never ends. while i < 10: print(i)",
  "i never changes inside the loop, so the condition stays true forever. Add `i += 1` inside the loop, or use `for i in range(10): print(i)`."),
 ("Write SQL to find the second highest salary from employees.",
  "```sql\nSELECT MAX(salary) AS second_highest\nFROM employees\nWHERE salary < (SELECT MAX(salary) FROM employees);\n```"),
 ("Write SQL to count orders per customer, only customers with more than 5 orders.",
  "```sql\nSELECT customer_id, COUNT(*) AS orders\nFROM orders\nGROUP BY customer_id\nHAVING COUNT(*) > 5\nORDER BY orders DESC;\n```"),
 ("Explain SQL JOIN types simply.",
  "INNER JOIN keeps rows matching in both tables. LEFT JOIN keeps all left rows, filling missing right values with NULL. RIGHT JOIN is the mirror. FULL JOIN keeps everything from both sides."),
 ("Write a JavaScript debounce function.",
  "```js\nfunction debounce(fn, ms) {\n  let t;\n  return (...args) => { clearTimeout(t); t = setTimeout(() => fn(...args), ms); };\n}\n```\nIt delays fn until calls stop for ms milliseconds - useful for search inputs."),
 ("TypeScript: type a function that takes a user object and returns a greeting.",
  "```ts\ninterface User { name: string; age?: number }\nfunction greet(user: User): string {\n  return `Hello, ${user.name}!`;\n}\n```"),
 ("Explain the difference between let, const and var in JavaScript.",
  "var is function-scoped and hoisted. let is block-scoped and reassignable. const is block-scoped and cannot be reassigned (but object contents can change). Prefer const, then let; avoid var."),
 ("Python: read a CSV with pandas and show average sales per city.",
  "```python\nimport pandas as pd\ndf = pd.read_csv('sales.csv')\nprint(df.groupby('city')['sales'].mean().sort_values(ascending=False))\n```"),
 ("Explain overfitting and how to prevent it.",
  "Overfitting is when a model memorises training data and fails on new data. Prevent it with more data, simpler models, regularisation, cross-validation, early stopping and feature selection."),
 ("What is the time complexity of binary search and why?",
  "O(log n): each step halves the search space, so doubling the input adds only one extra step. It needs sorted data."),
 ("Write Python to reverse a linked list iteratively.",
  "```python\ndef reverse(head):\n    prev = None\n    while head:\n        nxt = head.next\n        head.next = prev\n        prev, head = head, nxt\n    return prev\n```\nO(n) time, O(1) extra space."),
 ("Explain REST APIs simply.",
  "A REST API lets clients talk to a server over HTTP using resources (URLs) and verbs: GET reads, POST creates, PUT/PATCH updates, DELETE removes. Responses are usually JSON, and each request is stateless."),
 ("Python: remove duplicates from a list keeping order.",
  "```python\nunique = list(dict.fromkeys(items))\n```\nDict keys are unique and keep insertion order."),
 ("Write a SQL window function to rank employees by salary in each department.",
  "```sql\nSELECT name, department, salary,\n       RANK() OVER (PARTITION BY department ORDER BY salary DESC) AS rnk\nFROM employees;\n```"),
 ("Explain what a Python decorator does with an example.",
  "A decorator wraps a function to add behaviour without changing its code:\n```python\ndef log(fn):\n    def wrapper(*a, **k):\n        print('calling', fn.__name__)\n        return fn(*a, **k)\n    return wrapper\n```"),
 ("JavaScript: fetch JSON from an API with async/await and error handling.",
  "```js\nasync function load(url) {\n  try {\n    const res = await fetch(url);\n    if (!res.ok) throw new Error(res.status);\n    return await res.json();\n  } catch (e) { console.error('load failed', e); return null; }\n}\n```"),
 ("Explain precision vs recall simply.",
  "Precision: of the things you flagged, how many were right. Recall: of the real positives, how many you found. Spam filters want high precision; disease screening wants high recall."),
]
# templated coding variants
for lang, fn in [("Python","def add(a, b):\n    return a + b"),
                 ("JavaScript","const add = (a, b) => a + b;"),
                 ("TypeScript","const add = (a: number, b: number): number => a + b;")]:
    CODING.append((f"Write an add function in {lang}.", f"```\n{fn}\n```"))

CONVERSATION = [
 ("Hi!", "Hi! I'm WiseNtry-1B. Ask me about documents, the world, coding, or upload your CV - English, German, or a mix is fine."),
 ("Hello, who are you?", "I'm WiseNtry-1B, a bilingual document and coding assistant built by Lokesh Chamakuri in Berlin. I answer with citations from documents, help with code and CVs, and say I don't know when I don't."),
 ("Who built you?", "I was built by Lokesh Chamakuri, an M.Sc. Data Science student and builder in Berlin. WiseNtry-1B is fine-tuned from an open base model on grounded QA, coding and conversation data."),
 ("Are you ChatGPT?", "No - I'm WiseNtry-1B, built by Lokesh Chamakuri. I'm smaller and focused: documents with citations, CV help, coding and honest 'I don't know' answers."),
 ("How are you?", "Running well, thanks! Ready when you are - documents, code, German practice, or just a chat?"),
 ("I'm feeling stressed about my job search.", "That's completely understandable - job searching in a new country is tough. Want to make it smaller? We can polish one CV bullet, practise one interview answer, or just plan tomorrow's three applications together."),
 ("Tell me a joke.", "Why do programmers prefer dark mode? Because light attracts bugs."),
 ("Thanks, that helped!", "Anytime! Want to go deeper, or shall we tackle the next thing?"),
 ("What can you do?", "I answer questions from documents with citations, summarise PDFs and CVs, help write and debug code (Python, SQL, JavaScript, TypeScript), practise German, and chat. Upload a document or just ask."),
 ("Hallo! Wie geht es dir?", "Mir geht es gut, danke! Ich bin WiseNtry-1B. Frag mich etwas zu Dokumenten, Code oder Berlin - auf Deutsch oder Englisch."),
 ("Kannst du mir beim Lebenslauf helfen?", "Sehr gern! Lade deinen Lebenslauf hoch oder füge den Text ein, dann fasse ich ihn zusammen und schlage Verbesserungen für Werkstudent-Stellen vor."),
 ("Namaste, ela unnav?", "Namaste! Nenu bagunnanu, thanks. Nenu WiseNtry-1B - documents, coding, CV help, edaina adagandi. English, German, leda Telugu mix aina okay!"),
 ("Bro, coding nerpinchu.", "Sure bro! Python nunchi start cheddama? Small examples tho step-by-step nerpistha - first variables, loops, functions. Ready na?"),
 ("Good morning!", "Good morning! Coffee first or code first? Either way, I'm ready."),
 ("I'm bored.", "Let's fix that: want a quick quiz, a coding challenge, a Berlin fact, or help building something small?"),
 ("Explain it like I'm five.", "Of course - tell me the topic and I'll use simple words and a small example, no jargon."),
 ("Can you remember what I said earlier?", "Within this chat, yes - I use our conversation for follow-ups. Uploaded documents stay only in your session and are auto-deleted."),
 ("You're smart!", "Thank you! The credit goes to good documents and honest citations. What shall we explore next?"),
 ("Bye!", "Bye for now! Come back anytime - documents, code or chat."),
 ("What is your name?", "WiseNtry-1B. The 2B and 3B versions are coming soon."),
]


def sentences(text: str, n: int = 2) -> str:
    parts = re.split(r"(?<=[.!?])\s+", text.strip())
    return " ".join(p.strip() for p in parts[:n] if p.strip())


def clean_md(text: str) -> str:
    text = re.sub(r"^>\s?", "", text, flags=re.M)          # blockquote markers
    text = re.sub(r"\[([^\]]+)\]\([^)]*\)", r"\1", text)   # links -> text
    text = text.replace("**", "").replace("`", "")
    return re.sub(r"\n{3,}", "\n\n", text).strip()


def corpus_sections() -> list[dict]:
    """Split each corpus doc into (file, heading, chunk) sections."""
    out = []
    for path in sorted(CORPUS.glob("*.md")):
        raw = path.read_text(encoding="utf-8")
        title = path.stem.replace("-", " ")
        heading, buf = title, []
        for line in raw.splitlines():
            if line.startswith("# "):
                title = line[2:].strip()
            elif line.startswith("## "):
                chunk = clean_md("\n".join(buf))
                if len(chunk) >= 200:
                    out.append({"file": path.name, "title": title,
                                "heading": heading, "chunk": chunk})
                heading, buf = line[3:].strip(), []
            else:
                buf.append(line)
        chunk = clean_md("\n".join(buf))
        if len(chunk) >= 200:
            out.append({"file": path.name, "title": title,
                        "heading": heading, "chunk": chunk})
    return out


def doc_block(sec: dict) -> str:
    return f"Document [1] ({sec['file']} — {sec['heading']}):\n{sec['chunk'][:1200]}"


def build(rng: random.Random) -> list[dict]:
    rows: list[dict] = []

    def add(instruction, output, type_, lang="en", source="", input_=""):
        rows.append({"instruction": instruction, "input": input_,
                     "output": output, "type": type_, "lang": lang,
                     "source": source})

    sections = corpus_sections()

    # --- corpus: grounded QA / summarise / explain -------------------------
    for sec in sections:
        answer = sentences(sec["chunk"], 2)
        add("Answer the question using only the document. Cite the document as [1].",
            f"{answer} [1]", "grounded_qa", source=sec["file"],
            input_=f"{doc_block(sec)}\n\nQuestion: What does the document say "
                   f"about {sec['heading'].lower()}?")
        add("Summarise the document section in two or three sentences. Cite it as [1].",
            f"{sentences(sec['chunk'], 3)} [1]", "summarise", source=sec["file"],
            input_=doc_block(sec))
        add(f"Explain '{sec['heading']}' simply, using only the document. Cite it as [1].",
            f"{answer} [1]", "explain", source=sec["file"], input_=doc_block(sec))

    # --- corpus: abstention (question from a different document) ------------
    by_file: dict[str, list[dict]] = {}
    for sec in sections:
        by_file.setdefault(sec["file"], []).append(sec)
    files = sorted(by_file)
    for i, sec in enumerate(sections):
        other = by_file[files[(files.index(sec["file"]) + 3) % len(files)]][0]
        q = (f"According to the document, what does it say about "
             f"{other['heading'].lower()}?")
        german = i % 4 == 3
        if german:
            add("Beantworten Sie die Frage nur mit dem Dokument. Wenn die Antwort "
                "nicht im Dokument steht, sagen Sie das ehrlich.",
                rng.choice(ABSTAIN_DE), "abstention", lang="de",
                source=sec["file"],
                input_=f"{doc_block(sec)}\n\nFrage: Was sagt das Dokument über "
                       f"{other['heading'].lower()}?")
        else:
            add("Answer the question using only the document. If the document "
                "does not contain the answer, say so honestly instead of guessing.",
                rng.choice(ABSTAIN_EN), "abstention", source=sec["file"],
                input_=f"{doc_block(sec)}\n\nQuestion: {q}")

    # --- dataset QA pairs ----------------------------------------------------
    for path in sorted(DATASETS.glob("*.jsonl")):
        for line in path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            rec = json.loads(line)
            q, a = rec.get("question"), rec.get("answer")
            if not q or not a:
                continue
            add(q, a, "dataset_qa", source=path.name)
            hint = rec.get("source_hint", path.name)
            add("Answer the question using only the document. Cite the document as [1].",
                f"{a} [1]", "dataset_qa", source=path.name,
                input_=f"Document [1] ({hint}):\n{a}\n\nQuestion: {q}")

    # --- German vocabulary CSVs ---------------------------------------------
    for name in ("german_work_vocab.csv", "german_vocab_2.csv"):
        path = DATASETS / name
        if not path.exists():
            continue
        for row in csv.DictReader(path.open(encoding="utf-8")):
            de, en = row.get("german", "").strip(), row.get("english", "").strip()
            ex = row.get("example_sentence", "").strip()
            if not de or not en:
                continue
            add(f"How do you say '{en}' in German? Give an example sentence.",
                f"'{en}' in German is '{de}'." + (f" Example: {ex}" if ex else ""),
                "german_vocab", lang="de", source=name)
            add(f"Was bedeutet '{de}' auf Englisch?",
                f"'{de}' bedeutet auf Englisch '{en}'." + (f" Beispiel: {ex}" if ex else ""),
                "german_vocab", lang="de", source=name)

    # --- job skills rows -> CV guidance --------------------------------------
    path = DATASETS / "job_skills_dataset.csv"
    if path.exists():
        for row in csv.DictReader(path.open(encoding="utf-8")):
            role, skills = row["role"], row["required_skills"]
            add(f"Which skills should a CV highlight for a {role} role?",
                f"For a {role} role, highlight: {skills}. Put the matching skills "
                f"near the top of the CV, back each one with a project or result, "
                f"and only claim skills you actually have.",
                "job_skills", source=path.name)
            add("Match this CV profile to the job description. List matching skills, "
                "gaps, and one improvement.",
                f"Matching skills to emphasise: {skills}. Gap to close: evidence for "
                f"each skill (project, metric or course). Improvement: mirror the job "
                f"description's keywords in the skills section without inventing experience.",
                "job_skills", source=path.name,
                input_=f"Job: {role} at a {row['company_type']}, "
                       f"{row['hours_per_week']} hours/week, German: {row['german_level']}.")

    # --- CV keywords ----------------------------------------------------------
    path = DATASETS / "cv_keywords.json"
    if path.exists():
        data = json.loads(path.read_text(encoding="utf-8"))
        for role, kws in data.items():
            if role.startswith("_") or not isinstance(kws, list):
                continue
            add(f"Give CV keywords for a {role} application in Berlin.",
                f"Useful {role} keywords: {', '.join(kws)}. Include only the ones "
                f"you can evidence with projects or experience.",
                "cv_keywords", source=path.name)

    # --- synthetic CV guidance ------------------------------------------------
    for role, profile, jd in CV_PROFILES:
        add("Summarise this CV in three bullet points.",
            "• " + "\n• ".join(s.strip() for s in profile.split(". ") if s.strip())[:600],
            "cv_guidance", source="synthetic", input_=profile)
        add(f"Improve this CV for {role} roles in Berlin. Give three concrete changes.",
            "1) Move the strongest matching skills to the top. 2) Add one measurable "
            "result per project (users, accuracy, time saved). 3) State availability, "
            "Berlin location and language levels in the header. Keep it to one page and "
            "only claim skills you actually have.",
            "cv_guidance", source="synthetic", input_=profile)
        add("Match this CV to the job description: matching points, gaps, verdict.",
            f"Strong match on the core skills for {role}. Gap: check the German level "
            f"and hours against the posting before applying. Verdict: apply, and mirror "
            f"the posting's keywords in the skills section.",
            "cv_guidance", source="synthetic",
            input_=f"CV:\n{profile}\n\nJob description:\n{jd}")

    # --- coding + conversation ----------------------------------------------
    for q, a in CODING:
        add(q, a, "coding", source="authored")
    for q, a in CONVERSATION:
        lang = "de" if any(w in q for w in ("Hallo", "Kannst")) else "en"
        add(q, a, "conversation", lang=lang, source="authored")

    # --- de-duplicate + shuffle ----------------------------------------------
    seen, unique = set(), []
    for r in rows:
        key = hashlib.sha1((r["instruction"] + r["input"]).encode()).hexdigest()
        if key not in seen:
            seen.add(key)
            unique.append(r)
    rng.shuffle(unique)
    return unique


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", type=Path, default=DEFAULT_OUT)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    rows = build(random.Random(args.seed))
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("w", encoding="utf-8") as fh:
        for r in rows:
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")

    by_type: dict[str, int] = {}
    by_lang: dict[str, int] = {}
    for r in rows:
        by_type[r["type"]] = by_type.get(r["type"], 0) + 1
        by_lang[r["lang"]] = by_lang.get(r["lang"], 0) + 1
    print(f"Wrote {len(rows)} examples -> {args.out}")
    print("by type:", dict(sorted(by_type.items())))
    print("by lang:", dict(sorted(by_lang.items())))
    return 0


if __name__ == "__main__":
    sys.exit(main())
