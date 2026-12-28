# Backend specialist tools (hidden registry)

Specialist capabilities run server-side only. The client receives
answers, never the internal registry: no training-source names,
ids, licences or source URLs appear in UI code, health, or chat
payloads (health exposes only `specialist_tools: true`).

## How routing works

`rag/specialist_tools.py` is a precompiled inverted token index
(O(prompt tokens), no model call, no I/O, ~0.01 ms/prompt).
A specialist route fires only on a domain keyword plus a
prediction/extraction intent or a matching uploaded file, so
ordinary chat is never hijacked.

Readiness tiers:

- **ready** — a real deterministic handler exists (invoice/receipt
  field extraction, OCR task flow, document layout, table,
  summarize, CSV/tabular analysis). Runs through the normal
  backend-tool path.
- **model** — document-context / general model handles it
  (document QA, finance, legal, government, science, chart,
  spam/phishing check, code, voice, maps). No specialist claim.
- **planned** — needs a trained specialist model not deployed yet
  (leaf/crop, waste, traffic sign, plate, pothole, food, objects,
  sign language, currency, flood, PPE, vehicle damage, fashion,
  fish, animal, hazards, fire, environmental sound, music,
  health-risk education). Prediction requests abstain honestly
  instead of a general-model guess; general questions about the
  topic still fall through to the model.

## Promotion gate for a planned tool

Train (notebooks under `training/`), then deploy only when:
licence pinned + attribution recorded server-side, per-class
macro-F1 reported, calibration ECE < 0.08 or tuned abstention,
external/domain-shift test passed, p95 latency + model size
within server budget, rollback version kept. At runtime every
prediction passes `validate_prediction`: top-3 labels with
calibrated confidence, abstain below 0.60, safety note attached
(no chemical dosage, denomination-only currency, plate
detect/blur only, health education only, never fetch live URLs).

## Privacy

Uploaded files are processed in memory by existing tool limits;
specialist routing stores nothing and logs no file content.
