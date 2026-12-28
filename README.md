<h1><span style="color:#2563eb">Wise</span><span style="color:#0d9488">Ntry</span> AI</h1>

**Embrace Your Entry Wisely.**

WiseNtry AI is a multilingual AI assistant built around grounded retrieval, practical backend tools, document understanding and honest evaluation. It is designed to give useful answers in the language the user chooses, show where document answers came from, and say so when the available evidence is not enough.

Repository: https://github.com/chamakurilokesh866/knov-ai

## Highlights

- **Grounded answers** — hybrid BM25 + TF-IDF retrieval with reciprocal-rank fusion, inline citations, confidence checks and abstention when sources do not support an answer.
- **170 backend tools** — document, PDF, image, data, text, calculation and workflow tools exposed through the chat experience and the tools API.
- **Document understanding** — upload documents for question answering, extraction, comparison and summarisation, including OCR for scanned pages and images.
- **WiseNtry Voice** — voice input and spoken replies where the deployment has voice configured.
- **Offline-capable core** — the retrieval, tools and deterministic answering paths run without a model key; optional server-side model configuration adds generative answers.
- **Accounts and memory** — signed-in users can keep chats, documents and preferences, with per-user data separation.
- **Enterprise-ready foundations** — API keys, usage controls, analytics, audit-friendly health reporting and webhook/integration surfaces.

## Languages

WiseNtry AI offers a live language picker with **22 Indian languages plus English and German** (24 entries). Training and native-speaker review are ongoing; new templates have not yet had full native review, and some scripts have known OCR/PDF-font gaps that the app reports honestly.

Language handling includes script-aware replies, transliteration support, language identification and verification checks so answers stay in the requested language and script as far as possible.

## Models

| Model | Role |
| --- | --- |
| **WiseNtry-1B** | Primary assistant model identity for chat, grounded answering and tool routing. |
| **WiseNtry Voice** | Speech input and spoken-response experience. |
| Specialist backends | Focused routing for tasks such as research, code, documents, data and media, selected by the specialist router. |

Model access is configured on the server only. The browser never asks for, receives or stores model credentials, and health reporting uses generic third-party wording rather than exposing provider details to clients.

## Benchmark summary

On **235 held-out tasks**, measured task success improved across training and routing iterations:

**8.5% → 17.9% → 41.3%**

These are held-out task results for the evaluated configuration, reported as measured. They are not a general guarantee for every prompt, language or deployment, and the evaluation harness and registries in this repository are the source of truth for reproducing and extending the measurement.

## Specialist backend and training pipeline

WiseNtry AI includes a specialist-routing backend and a **100+ dataset training pipeline/registry**. The registry tracks datasets, licences, intended use and training status so work can be scheduled, audited and reproduced.

Honestly stated: the pipeline and registry describe planned, prepared and completed training inputs at different stages. **Not every dataset or specialist in the registry is deployed live.** Live behaviour is what the running service and its health endpoint report; training artefacts, checkpoints and raw datasets are not committed to this repository.

## Enterprise

- API access with managed keys for programmatic use.
- Usage and analytics surfaces for operators.
- Webhook and integration hooks for business workflows.
- Per-user data separation, session controls and rate limiting.
- Health and status reporting that avoids leaking credentials or provider internals.
- Self-hostable deployment with environment-based configuration.

## Architecture

```text
Web / mobile clients
        |
        v
WiseNtry AI service (Python)
  |- chat + streaming API
  |- grounded retrieval (BM25 + TF-IDF + rank fusion)
  |- specialist router + offline fallback
  |- 170 backend tools
  |- document upload, extraction and OCR
  |- accounts, memory, API keys and analytics
        |
        v
Corpus, datasets registry, evaluation harness and training pipeline
```

The core service is intentionally dependency-light: retrieval, routing, tools and deterministic answering are implemented in this repository, with optional server-side services enabled by environment configuration.

## Getting started

Requires Python 3.11 or newer.

```bash
git clone https://github.com/chamakurilokesh866/knov-ai.git
cd knov-ai
python -m rag serve --port 8000
```

Then open the local address printed by the server in your browser.

Run the test suite with:

```bash
python -m unittest discover -s tests
```

## Configuration

Configuration is server-side, through environment variables. Names only are listed here; never commit real values. See `.env.example` for the local template.

| Variable | Purpose |
| --- | --- |
| `WISENTRY_API_KEY` | Server-side model/API credential, if generative answering is enabled. |
| `WISENTRY_BASE_URL` | Optional model endpoint base URL. |
| `WISENTRY_MODEL` | Optional model identifier override. |
| `WISENTRY_IMAGE_API_KEY` | Optional image-generation credential. |
| `WISENTRY_DB_PATH` | Local database path for development. |
| `WISENTRY_ADMIN_TOKEN` | Operator/admin access token. |
| `WISENTRY_ENTERPRISE` | Enables enterprise surfaces when set. |
| `WISENTRY_ANALYTICS` | Enables analytics collection when set. |

Legacy `KNOV_*` names remain accepted as fallbacks for existing deployments, and existing `knov_` API keys remain valid alongside new `wisentry_` keys. New deployments should use the `WISENTRY_*` names.

## Compatibility notes

- Backend model identifier `knov-1b` remains supported, with `wisentry-1b` as the new alias.
- Existing local storage is migrated to the WiseNtry names on first load.
- Mobile package and bundle identifiers are unchanged, so existing installs upgrade in place.

## Licence

MIT — see [LICENSE](LICENSE).

Built by Lokesh Chamakuri.
