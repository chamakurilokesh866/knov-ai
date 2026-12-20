# Seven-Prompt-Type Training Dataset

`training/data/seven_prompt_training.jsonl` — 70 authored examples,
10 per prompt type, generated deterministically by
`training/make_seven_prompt_data.py` (stdlib only, no scraping,
not provider-generated; safe to train on).

| Category | Teaches |
|---|---|
| `instruction` | Detailed structured answers: direct answer, explanation, example, caveats, next steps |
| `conversation` | Friendly chat, empathy, identity honesty, greetings |
| `reasoning` | Step-by-step maths/logic with verification, traps avoided |
| `coding` | Working code + explanation + example + pitfalls (CodeMind style) |
| `document_qa` | Answer only from given document, with citations [1] |
| `multilingual_indian` | Detailed UPI explanation in te/hi/ta/kn/ml/bn/mr/gu/pa/or native scripts |
| `correction_abstention` | Natural apology + correction; honest "I don't know"; no invented facts/secrets |

Format: chat JSONL — `{"messages":[{user},{assistant}], "category", "kind",
"language", "source": "authored-seven-prompt"}`. Mix into SFT alongside
`knov_instruction.jsonl`, `teacher_distillation.jsonl` and
`detailed_answer_examples.jsonl`; upweight ×3 for style. Held-out eval
prompts must stay out of training. Regenerate: `python3 training/make_seven_prompt_data.py`.
