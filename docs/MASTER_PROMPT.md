# WiseNtry AI — Master Prompt (governing spec)

Merged governing specification from the owner's two master prompts
(2026-12-15): (1) build a complete next-generation multimodal AI
platform, and (2) recognise the existing independent WiseNtry model
family. Future changes must follow this spec **and preserve the
existing codebase** — audit first, develop incrementally, never
rewrite/delete working features, checkpoints, datasets, tokenizer or
training scripts, and back up before modifying important artefacts.
Companion docs: `docs/MODEL_AUDIT.md`, `docs/ARCHITECTURE.md`,
`docs/ROADMAP.md`, `docs/DATABASE.md`, `docs/EVALUATION_PLAN.md`,
`training/model_registry.json`, `training/dataset_registry.json`.

## 1. Vision

WiseNtry AI is a universal intelligence workspace, not an ordinary
chatbot: chat, image/video/audio generation and understanding, deep
research, coding, website/app building, design, presentations and
documents, file/dataset analysis with charts, custom agents,
workflow automation, personal knowledge bases, model comparison,
multi-agent work, user-controlled long-term memory, and independent
model development. Benchmarks (functionality only, never branding,
proprietary tech or exact interfaces): ChatGPT, Claude, Gemini,
Perplexity, Cursor, Midjourney, Canva, NotebookLM, GitHub Copilot.
All features genuinely functional — never fake AI responses or buttons;
unavailable capabilities are labelled coming soon with the honest reason.

Audience: worldwide, India-first (all Indian languages + English;
German supported). Direct simple answers by default; do not nag for
documents; synthesise online/document sources plainly with citations.
Language auto-detected from the prompt (mention or script), English default.

## 2. Existing model family (audit-first rule)

WiseNtry is **not** starting from third-party models only. The owner
develops the WiseNtry model family; first model **WiseNtry-1B**.
Accurate facts (see `docs/MODEL_AUDIT.md`): base checkpoint
`Qwen/Qwen2.5-1.5B-Instruct` (**1.5B parameters — not 3B, not
from-scratch**), QLoRA on 28,150 examples (SQuAD v2 20k + Dolly 8k +
CV templates 150), Kaggle T4. VisionMind-1B: SD1.5 LoRA, COCO 5k,
1,500 steps, final loss 0.2168, CLIPScore 0.3216 -> 0.3354.
Instruction data: 1,361 examples. Indian-languages v3 plan in
`training/INDIAN_LANGUAGES.md`.

Before changing model work: audit base checkpoint, actual parameter
count, architecture, framework, datasets (size/format/quality),
tokenizer, training config, method, checkpoint structure, evaluation,
GPU/RAM needs and progress. Never assume parameters from the product name.

Model infrastructure: registry + versioning, dataset registry +
validation, training/fine-tuning/evaluation pipelines, checkpoint
management, quantization/conversion (GGUF/AWQ), inference server,
deployment, performance monitoring, reproducible configs.

Quality: held-out evaluation only (general knowledge, instruction
following, maths/logic, coding, multilingual, long context,
hallucination resistance, document understanding, safety); measure
before/after every stage; no frontier claims without independent
benchmarks (`docs/EVALUATION_PLAN.md`).

Specialised models (Chat/Code/Vision/Research/Multilingual/
Embeddings) only when evaluation shows shared base + adapters/tools
is insufficient. Training dashboard shows status, loss, validation
loss, LR, epoch, dataset stats, GPU/RAM, speed, checkpoints, eval
scores, versions — honestly static until a live training API exists.

## 3. Platform integration and provider priority

Own WiseNtry models first, then external providers, open-source and
local Ollama models, behind one provider architecture and unified
model selector. Automatic router by task, capability, availability,
latency and cost; always identify which model is answering; never
misrepresent third-party models as proprietary. Env precedence:
`WISENTRY_*` > `LLM_*` (own-hosted) > `NVIDIA_*` > `OPENAI_*`;
image `IMAGE_*`, research `PERPLEXITY_*`, decider `DECIDER_*`.
Keys only in server environment, never in browser or chat.

## 4. UI/UX

Original, premium, minimalist professional design; clean typography,
elegant spacing, original iconography, smooth transitions, responsive,
light/dark, accessible, fast, consistent design system; no excessive
gradients, unnecessary animations, clutter or gaming aesthetics.
Left sidebar: New Chat, Search Conversations, Recent/Pinned Chats,
Projects, Workspaces, AI Agents, Research Library, Image/Video/Audio/
Code/Design Studios, Document Library, Knowledge Vault, Custom
Assistants, Settings, Training Dashboard. Central dynamic workspace:
rich Markdown, syntax-highlighted code, tables, charts/diagrams,
generated media, file previews, citations/source cards, interactive
artifacts, download/export, regenerate, copy/edit. Premium expandable
composer: attachments (drag-and-drop), image upload, voice, image/
research/coding shortcuts, send, stop generation, **model selector on
the right side of the input bar**; minimal options below the input.
Right context panel (model info, sources, project files, agent
execution, research findings, artifacts, context) collapsible/hidden
by default as a side drawer. Image generation shows a preparing
placeholder with progress. Backend datasets/sources hidden from users.

## 5. Capabilities (build incrementally, test each module)

- Text AI: conversation, reasoning, writing, summarisation,
  translation, maths, structured/long-context, styles.
- Image: text-to-image, image-to-image/edit/variations/reference,
  background removal, enhancement, understanding, OCR, in/outpainting,
  style controls, Image Studio.
- Video: text/image-to-video, summarisation/understanding, subtitles,
  scenes, editing, short-form, voiceover, export, Video Studio.
- Audio: speech-to-text, TTS, voice conversation, transcription/
  summarisation, multilingual voice, sound generation, meetings.
- Documents: PDF/DOCX/XLSX/CSV/PPTX, generation, comparison, table
  extraction, OCR, semantic search, summarisation, QA; large files
  via background processing and size limits.
- Deep research: real web search, multi-source/parallel, planning,
  verification, citations, credibility, contradictions, fact-checking,
  comparison tables, reports, PDF/DOCX export, history; Quick / Deep /
  Academic modes; never fabricate sources.
- Coding: generation/explanation/debugging/refactoring/review, repo
  analysis, multi-file editing, terminal/Git, automated tests, docs,
  APIs, database design, website/app scaffolding, architecture.
  Coding agent inspects, plans, edits approved files, runs tests in a
  sandbox, reviews, fixes, explains, asks approval for risky ops.
  Never execute untrusted code on production infrastructure.
- Design studio: logos, brand identity, posters, social, thumbnails,
  ads, presentations, infographics, mockups, layouts, marketing;
  editable designs, typography/layers, PNG/JPG/SVG/PDF export.
- Multi-model engine: OpenAI-compatible, Anthropic, Google, Hugging
  Face, Ollama, open-source, image/video/audio providers; selector
  with provider/description/context/capabilities/speed/cost/availability;
  router, comparison, parallel responses, fallbacks, health, usage.
- Agents: Research, Coding, Data Analyst, Writing, Design, Business,
  Document, Personal Assistant, Automation, Academic Tutor, Website
  Builder, Security — each with instructions, context, tool
  permissions, planning, execution logs, error handling, approval
  checkpoints, outputs; multi-agent collaboration (Agent Team).
- Unique features: AI Council, Model Arena, TruthCheck/Trust Panel,
  Brain Graph, Universal Workspace, Build Anything, Knowledge Vault,
  Agent Factory, Prompt Lab, AI Tutor, Data Intelligence, Meeting
  Intelligence, Browser Agent, API Studio, Website Auditor, Workflow
  Automation, Interactive Artifacts.
- Memory/knowledge: history, long-term + project memory, custom
  instructions, preferences, edit/delete, personal KB, semantic
  search, embeddings, RAG, context compression — transparent,
  user-controlled.
- Accounts/enterprise: secure registration/auth, email verification,
  password recovery, OAuth, profiles, workspaces, teams, RBAC,
  subscriptions, usage limits, billing, API keys, audit logs,
  analytics, export, deletion.

## 6. Technology, budget, security

Target stack when scale justifies it: Next.js/React/TypeScript/
Tailwind frontend, FastAPI/Python backend, streaming, background
processing, PostgreSQL/Supabase + pgvector, object storage, HF
Transformers/Ollama/quantized models, provider adapters, Vercel/
Docker/GitHub deployment. **Existing codebase preserved**: today a
stdlib Python app on Render + Supabase/SQLite; migrate only with
evidence, never rewrite unnecessarily or add needless infrastructure.

Budget €0, local RAM 8 GB: no GPU assumptions, no frontier training
locally, lightweight quantized models, free tiers (Kaggle GPU, Render,
NVIDIA NIM prototyping), optional external APIs, caching, token/cost
monitoring, modular design, clear free-tier limits, pathway to
proprietary training/infrastructure.

Security/privacy: secure auth, API-key protection, encryption, input/
output validation, rate limiting, secure file processing, sandboxed
code execution, prompt-injection protection, agent permissions, audit
logging, data isolation, backups, user-controlled memory, secure
deletion. Uploaded files and web content are untrusted; retrieved
instructions never override system policy. Commits in the owner's
name only; private product code stays private.

## 7. Development rules

Inspect repo, architecture, working/incomplete features and tech debt
first; prepare architecture, schema, roadmap, dependencies/costs.
Incremental modules; no fake buttons, hardcoded AI responses, exposed
secrets, or merges to protected branches without authorization.
Test every module (full suite + live verification). Report per stage:
files created/modified, features, APIs, DB changes, tests, bugs,
limitations, operating costs. Long-term: proprietary language and
multimodal models, multilingual AI, independent inference, agent
ecosystem, developer APIs, custom training, enterprise services,
independent research.
