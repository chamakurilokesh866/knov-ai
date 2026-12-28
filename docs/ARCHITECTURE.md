# WiseNtry AI — Architecture (v12 audit)

Honest audit of what exists today, how it fits together, and where
the master-platform vision plugs in. Nothing here claims a feature
that is not in the code.

## 1. What exists today (verified in repo)

| Layer | Implementation | Notes |
|---|---|---|
| Server | Python 3.11+ **standard library only** (`rag/web.py`, `http.server`, threaded) | No framework, no build step, €0 hosting on Render free tier |
| UI | Single embedded page (`rag/ui.py`, ~4.9k lines HTML/CSS/JS) | Dark/light, responsive, XSS-safe DOM rendering, no API key in browser |
| Retrieval | BM25 + TF-IDF from scratch, RRF fusion, fuzzy typo match (`rag/retrieval.py`, `rag/text.py`) | Built-in corpus + datasets hidden from users; user uploads cited by name |
| Routing | Intent/language router (`rag/router.py`, `rag/languages.py`) | Auto-switch WiseNtry/CodeMind/VisionMind/ResearchMind; reply language from prompt, English default, 13 Indian languages + German |
| Generation | OpenAI-compatible server env config (`rag/answer.py`) | NVIDIA NIM Nemotron default with fallback chain; extractive cited mode with zero keys |
| Decision | Perplexity Decider via NVIDIA (`rag/decider.py`) | Optional `DECIDER_API_KEY`; local fallback; Trust Panel in UI |
| Research | `rag/research.py` | Perplexity Sonar online sources when `PERPLEXITY_API_KEY` set (paid, separate from NVIDIA); otherwise labelled general knowledge + retrieval — citations never invented |
| Images | `rag/imagegen.py` | NVIDIA NIM FLUX chain (fast-first), byte validation/black-frame rejection, retrieved-photo fallback with attribution |
| Documents | `rag/uploads.py` | PDF/DOCX/TXT/MD/CSV/JSON extraction stdlib; browser OCR (Tesseract.js/pdf.js lazy CDN) |
| Tools | `rag/features.py` | X-Ray, CV match, Exam, Poster, Timeline, export MD/PDF/share-card |
| DB/Auth | `rag/db.py` + `supabase/schema.sql` | Supabase PostgREST (service-role, server-only) or SQLite fallback; PBKDF2 passwords, hashed session tokens, per-user isolation |
| Training | `training/` | Kaggle QLoRA notebooks: WiseNtry-1B (Qwen2.5-1.5B base), VisionMind-1B (SD1.5 LoRA, trained, CLIP 0.3216→0.3354), Indian-languages plan |

### Agents (product names, honest engines)
- **WiseNtry-1B** — retrieval + server AI engine. Not a parameter claim.
- **CodeMind-1B** — coding persona/routing over the same server AI.
- **VisionMind-1B** — NVIDIA FLUX today; own SD1.5 LoRA adapter trained
  on Kaggle, swaps in via `IMAGE_BASE_URL` when hosted.
- **ResearchMind-1B** — Sonar when configured, else server AI + retrieval.
- WiseNtry-2B/3B: shown "Coming soon", disabled, API returns 400.

Third-party models are never presented as proprietary; Settings →
Engine details and `/api/health` disclose provider/model names
(never keys).

## 2. Request flow

```
Browser (ui.py) ── POST /api/ask/stream (SSE meta/progress/delta/done)
  └─ web.py: validate model, rate-limit, CSRF, session/user
      ├─ router.py: intent + language + source selection
      ├─ retrieval.py: BM25+TF-IDF RRF over corpus+uploads
      ├─ decider.py: agent/abstain/trust (optional, bounded timeout)
      ├─ answer.py: grounded generation or extractive fallback
      ├─ research.py / imagegen.py / features.py per intent
      └─ db.py: persist chat/messages/memory (signed-in only)
```

Every external call has a bounded timeout + global deadline
(v10.2); health is instant and probe-free (v10.1); guest chat
works with DB/provider down.

## 3. v12 studio workspace

Left sidebar: Home, Chat, Uploads, Library, Templates, Projects,
Tools, Settings **plus Studios** — Research, Image Studio, Code
Studio, Design/Poster, Knowledge Vault (= Library), Agents.
Each studio is a central view wired to existing APIs/agents
(no fake buttons). Video Studio, Audio Studio and Custom
Assistants are labelled **Coming soon, disabled**, with the
honest reason (€0 budget, no provider configured) — voice
input/read-aloud already work in chat.

Composer: attach left; **model selector on the right** with mic,
stop-generation (AbortController, v12) and send. Pinned chats
(localStorage, pinned-first) and conversation search over titles
+ message content.

## 4. Security posture

CSP/security headers, HSTS on HTTPS, per-IP rate limits (proxy-
appended IP), body caps, upload magic-byte + zip-bomb checks,
session isolation (guests cannot claim `user-<id>`), prompt-
injection delimiters, generic errors, secrets only in server env,
WhatsApp webhook HMAC compare + no echo. Code preview runs in a
sandboxed iframe; untrusted code never executes on the server.

## 5. Target architecture (future, not built)

Next.js/React frontend + FastAPI backend + pgvector are the
master-prompt target **only when** scale/users justify migration;
rewriting a working stdlib app now would delete proven features.
Module boundaries above map 1:1 to future services: router →
model-router service, retrieval → pgvector RAG, agents → tool-
permissioned workers, studios → routes. See ROADMAP.md phases.

## 6. Costs (€0 today)

Render free (sleeps, ~50s wake, ephemeral disk → Supabase needed
for durable accounts), Supabase free, NVIDIA NIM free prototyping
(rate-limited, production needs licence), Kaggle free GPU
(session/weekly limits), Wikimedia/Openverse free. Paid later:
Perplexity Sonar, hosting own LoRA/LLM endpoints, object storage,
billing. No cost is hidden from the operator; health flags show
what is actually configured.
