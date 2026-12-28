# WiseNtry Advanced — differentiators

Seven subsystems above chat/tools (`rag/advanced.py`, panel at
`#advanced`, catalog `GET /api/advanced`, health `advanced: 7`).
Pure stdlib; model-backed steps are labelled, never faked.

## 1. Agent workflows
`POST /api/advanced/workflow/plan {goal, parallel?}` → DAG with
tool-routed steps, dependency levels and confirmation gates.
`POST /api/advanced/workflow/run {goal|steps, confirmed[], text?}`
executes deterministic tools with retries, `{{step-1.text}}`
template passing, pause-on-confirmation and an audit trail.
Steps with no tool return `skipped_model`.

## 2. Memory graph
`POST /api/advanced/memory/extract {text}` → typed facts /
preferences / entities with confidence (review before saving;
nothing stored by this endpoint). `.../memory/recall {query,
memories}` → relevance + confidence + 6-month decay ranking.
Newest fact wins per key; preferences dedupe.

## 3. Computer-use safety
`POST /api/advanced/computer-use/check {action, target?,
screen_text?, allowed_domains?, amount?}` → `allow|confirm|block`
with reasons, prompt-injection detection in screen text, PII
redaction and an audit hash. Screen text is data, not orders.

## 4. Live translation
`POST /api/advanced/translate {text, target, source?, glossary?,
final?, session_id?}` → phrasebook translation for common lines
(en/te/hi/de, romanized-aware) or `needs_model` with a ready
prompt preserving numbers, names and glossary. No invented output.

## 5. Offline mini
`POST /api/advanced/offline/manifest {ram_mb, storage_mb}` →
budgeted device packs (LID, tools, memory, phrasebook, OCR, mini
model) with checksums. `.../offline/sync {local, remote}` →
last-writer-wins merge with vector tie-break and tombstones.

## 6. WhatsApp channel
`POST /api/advanced/whatsapp/reply {to, text|buttons|rows,
kind, last_inbound_at, opted_in}` → ready payload inside the 24h
session window, approved-template payload outside it, blocked
without opt-in. Signature verification + inbound dedupe helpers
in `rag/advanced.py` for the webhook route.

## 7. Eval dashboard
`POST /api/advanced/eval/run {cases?, answers?, baseline?}` →
pass rate overall/by category/by language, per-check detail and
regression verdict vs baseline. Empty body runs the built-in
smoke suite over real subsystems (calculator, safety, translation,
memory, romanized script). Author-labelled cases — a dashboard
signal, not a general accuracy claim.

## Honest limits
- Workflow model steps and non-phrasebook translation need the
  configured model; they are handed off, not simulated.
- Offline mini-model pack is a manifest slot until a quantized
  WiseNtry Mini artefact is published.
- WhatsApp sending still needs the owner's Meta app credentials
  in server env; payloads/window/opt-in logic are ready.
