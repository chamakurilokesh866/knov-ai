# Indic LID sidecar deployment (Render, same container)

Status: **prepared locally, not published.** Publishing switches the
Render service from the Python runtime to the Docker runtime in
`render.yaml`; that switch may need a one-time change in the Render
dashboard (a blueprint sync may not convert an existing service).

## What runs

`deploy/start.sh` is the container entrypoint:

1. `llama-server` (llama.cpp **b13731**, MIT) serves
   `altslate/indic-chat-lid-small-GGUF` Q8_0 (third-party,
   Apache-2.0, 164,196,992 bytes) with `--embedding --pooling mean`
   on **127.0.0.1:18080 only** — never exposed publicly.
2. The WiseNtry app starts immediately on `$PORT`; it never waits for
   the sidecar. `rag/lid.py` calls the sidecar via
   `WISENTRY_LID_URL=http://127.0.0.1:18080` with a 250 ms hard timeout
   and falls back to deterministic detection on any error, low
   confidence, or a still-starting/crashed sidecar.
3. A crashed sidecar is restarted by the entrypoint (2 s backoff);
   if the app exits, the container exits with the app's code so
   Render restarts it.

The Dockerfile downloads both artifacts at build time and verifies
SHA-256 before use:

- `llama-b13731-bin-ubuntu-x64.tar.gz` —
  `c5bc6cea4854fb976cfe0c642f18802ed32f66dd6ba33f745b3f731beeb2d1db`
  (only `llama-server` + its `.so` files are kept, ~49 MB)
- `indic-chat-lid-small-Q8_0.gguf` —
  `ebf37e6a7ec2a167520b1d5a1a210164967cd00ba55e12a299d00942de1cd88b`
  (= Hugging Face LFS etag; verified on download 2026-12-27)

Image grows by roughly 215 MB. Build without the sidecar:
`docker build --build-arg WISENTRY_LID=0 .`

## RAM / CPU — read before publishing on free

Measured 2026-12-27: WiseNtry app idle RSS ≈ 43 MB; llama-server RSS
≈ 316 MB (ctx 2048 in the eval; the sidecar runs `-c 512`,
`--parallel 1`, 2 threads, so somewhat less). Budget ≈ **360 MB
idle** for both.

- Render **free and starter are 512 MB RAM** (free also 0.1 CPU).
  That leaves ~150 MB headroom; heavy requests (PDF/image tools
  with base64 payloads) plus a sidecar spike could OOM-kill the
  container. On 0.1 CPU the sidecar may also miss the 250 ms LID
  timeout often — replies still work, just with deterministic
  detection (romanized Indic is where that detector is weakest).
- Comfortable: **Standard 1c-2g (2 GB)**. Starter ($7) buys CPU
  (0.5) and no spin-down but the same 512 MB.
- Free also spins down after 15 min idle; cold start then includes
  loading the 164 MB model (app serves immediately regardless).

Decision needed at publish time: stay free and accept OOM/timeout
risk, upgrade the instance, or keep LID off
(`WISENTRY_LID_ENABLED=0`) until then.

## Knobs (Render dashboard env vars)

- `WISENTRY_LID_ENABLED=0` — instant disable, no rebuild. The
  entrypoint clears `WISENTRY_LID_URL` for the app, so `/api/health`
  reports `indic_lid_configured: false`.
- `WISENTRY_LID_TIMEOUT_MS` (default 250), `WISENTRY_LID_MIN_CONF`
  (default 0.55) — see `rag/lid.py`.
- `WISENTRY_LID_THREADS` (default 2), `WISENTRY_LID_CTX` (default 512),
  `WISENTRY_LID_PORT` (default 18080).

## Verify after publishing

1. `GET /api/health` → `indic_lid_configured: true` (URL never
   exposed).
2. Chat in romanized Telugu, e.g. "meeru ela unnaru bagunnara" →
   reply in romanized Telugu; native Telugu still replies in
   Telugu script; English/German unchanged.
3. Render logs show `[lid] sidecar starting on 127.0.0.1:18080`
   and no restart loop; watch memory in the Render metrics tab
   during PDF/image tool use.
4. Rollback: set `WISENTRY_LID_ENABLED=0` (instant), or revert the
   service to the Python runtime / previous deploy in Render.
