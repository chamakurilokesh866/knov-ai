# WiseNtry Enterprise

API keys, knowledge-base ingestion, cited RAG, ERP/CRM webhooks,
admin analytics and on-prem deployment. Everything below works with
no third-party account: the enterprise store is local SQLite
(`WISENTRY_ENTERPRISE_DB_PATH`, default `data/enterprise.db`).

## On-prem / self-hosted (Docker)

```bash
cp .env.example .env        # set WISENTRY_ADMIN_EMAILS etc.
docker compose up -d --build
curl http://localhost:8000/api/health
```

State (app DB + enterprise DB) persists in the `knov-data` volume.
The container runs read-only with dropped capabilities; only `/data`
and `/tmp` are writable. Put a TLS reverse proxy in front for any
non-LAN use, and back up the volume (`docker run --rm -v
knov-data:/data -v "$PWD":/backup alpine tar czf /backup/wisentry.tgz
/data`). Build without the language-ID sidecar for a smaller image:
`WISENTRY_LID=0 docker compose up -d --build`.

## Accounts, keys, scopes

Sign up in the WiseNtry UI first (session cookie). Enterprise management
endpoints need that session plus header `X-WiseNtry-Request: 1`:

| Endpoint | Purpose |
|---|---|
| `POST /api/enterprise/keys` `{name, scopes}` | Create key — **shown once**, store it in your secret manager |
| `GET /api/enterprise/keys` | List keys (prefix/scopes/last used, never the key) |
| `DELETE /api/enterprise/keys/{id}` | Revoke instantly |
| `POST /api/enterprise/kb` `{name, description}` | Create knowledge base |
| `GET /api/enterprise/kb` | List KBs with document/chunk counts |
| `DELETE /api/enterprise/kb/{id}` | Delete KB + documents + chunks |
| `POST /api/enterprise/kb/{id}/documents` | Ingest one `{title,text,source}` or bulk `{documents:[...]}` (≤100) |
| `GET /api/enterprise/kb/{id}/documents` | List ingested documents |
| `POST /api/enterprise/webhooks` `{url, events}` | Register webhook — signing secret shown once |
| `GET/DELETE /api/enterprise/webhooks[/{id}]` | List / delete webhooks |
| `GET /api/enterprise/analytics` | Your usage; global view if your email is in `WISENTRY_ADMIN_EMAILS` |

Scopes: `ask`, `search`, `ingest`. Only hashes of keys/secrets are
stored. Every KB/key/webhook is owner-isolated.

## Public API (Bearer key)

```bash
curl -X POST https://your-wisentry.example/api/v1/ask \
  -H "Authorization: Bearer wisentry_..." \
  -H "Content-Type: application/json" \
  -d '{"kb_id":"...","question":"What is the refund window?"}'
```

Response: extractive `answer` with `[n]` markers, `citations`
(title/source/heading/text/score per marker) and `grounded`.
When no relevant chunk exists, `grounded:false` and the API abstains
instead of inventing. `POST /api/v1/search` returns ranked chunks
only. Wrong/revoked key → 401; missing scope → 403.

Ingestion accepts plain text (convert PDF/DOCX/CSV first with WiseNtry
tools or your pipeline); documents are chunked paragraph-aware
(~1200 chars) and indexed immediately (BM25 + TF-IDF fusion).

## ERP/CRM webhooks

Events: `kb.created`, `kb.document.added`, `kb.deleted`, `api.ask`,
`api.search`, `key.created`, `key.revoked`, `webhook.test`.
Deliveries POST JSON `{event, created_at, data}` with headers
`X-WiseNtry-Event` and `X-WiseNtry-Signature: sha256=<hmac>` (HMAC-SHA256 of
the raw body with your webhook secret — verify before trusting).
Retries: 3 attempts; every delivery is logged. URLs must be public
https (SSRF guard); `WISENTRY_WEBHOOK_ALLOW_LOCAL=1` relaxes this for
on-prem development only.

Note: signing secrets are held in server memory after creation (only
hashes persist), so after a restart deliveries are unsigned until the
webhook is recreated. Plan rotation accordingly.

Typical ERP/CRM wiring: subscribe your middleware to
`kb.document.added` + `api.ask` for audit/sync, and push source
documents into a KB from your system of record on change.

## Analytics

`GET /api/enterprise/analytics` returns request counts, error count,
average latency, per-endpoint and per-day breakdowns, and
key/KB/document/webhook counts. Admins (`WISENTRY_ADMIN_EMAILS`) get the
global scope; everyone else sees only their own usage.

## Limits (honest)

Single-node SQLite store (fine for a department/on-prem box; not a
multi-region cluster), extractive answers (no generative rewriting in
the enterprise API), text-only ingestion, webhook signing secret
rotation after restart (above).
