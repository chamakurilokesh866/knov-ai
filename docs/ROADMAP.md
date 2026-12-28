# WiseNtry AI — Roadmap

Incremental phases. Each phase ships only when its tests pass and
the live app is verified; no fake buttons, no invented citations,
no third-party model presented as ours.

## Done (v1–v12)
- Hybrid RAG from scratch, citations, abstention, eval harness
- ChatGPT-style streaming UI, uploads + browser OCR, image retrieval
- Agents: WiseNtry / CodeMind / VisionMind / ResearchMind + Auto
- Trust Panel + Decider, Agent Team, Compare, export
- Indian languages (13) + English/German, auto language from prompt
- Accounts, chats, documents, memory (Supabase/SQLite), privacy mode
- Image generation (NVIDIA FLUX) + progress + black-frame guard
- VisionMind-1B LoRA trained on Kaggle (COCO 5k, CLIP improved)
- v12: studio workspace, pinned/searchable chats, stop generation,
  model selector right, architecture/database docs

## Phase 1 — reliability & activation (next, €0)
1. Operator sets rotated `IMAGE_API_KEY`, `DECIDER_API_KEY` in
   Render; verify generated image + Decider live.
2. Supabase activation: run `supabase/schema.sql`, set
   `SUPABASE_URL`/`SUPABASE_SERVICE_ROLE_KEY`, verify persistence.
3. WiseNtry-1B Kaggle fine-tune finishes → benchmark vs base →
   host (HF Inference/Ollama/vLLM) → swap via `LLM_BASE_URL`.
4. VisionMind LoRA hosting endpoint → swap via `IMAGE_BASE_URL`.
5. Live screenshot QA all studios + 360px mobile.

## Phase 2 — depth (€0 / free tiers)
- Research: quick/deep/academic modes deepen (multi-step plan,
  source credibility, contradiction view, PDF/DOCX report export)
  when a web-search key is configured.
- Documents: XLSX/PPTX extraction, document comparison, table
  extraction, larger-file background processing.
- Data Intelligence: CSV upload → charts + report in chat.
- AI Tutor: study plans + spaced repetition (Exam Mode exists).
- Prompt Lab + Model Arena (Compare exists; add prompt versions).
- Knowledge Vault: semantic search over own documents (embeddings
  via pgvector when Supabase is live), Brain Graph view.

## Phase 3 — creation (needs provider/budget decision)
- Design Studio: editable poster layers, logo/social templates,
  PNG/JPG/SVG/PDF export.
- Audio Studio: transcription + TTS studio (browser voice exists).
- Video Studio: text/image-to-video — only with a real provider
  or hosted open model; until then labelled Coming soon.
- Build Anything: website/app scaffolding with sandboxed preview.

## Phase 4 — platform
- Custom Assistants / Agent Factory (create, configure, share).
- Workspaces, teams, roles, usage limits, billing, API keys,
  audit logs, account export/deletion.
- Developer API + API Studio; Workflow automation; Browser agent
  (approved tasks only); Meeting intelligence.
- Proprietary model line: WiseNtry-2B/3B fine-tunes, Indian-
  languages v3 mix, independent inference when revenue allows.

## Guardrails (every phase)
€0 until users/revenue justify spend · 8 GB RAM local constraint ·
honest provider disclosure · user-controlled memory · secrets
server-only · tests + live verification before "done".
