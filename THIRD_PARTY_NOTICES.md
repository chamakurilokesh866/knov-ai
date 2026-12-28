# Third-party notices

## indic-chat-lid-small (optional language pre-router)

WiseNtry can optionally use **altslate/indic-chat-lid-small** and its
GGUF build (Hugging Face) to detect the language of romanized
Indic chat messages before choosing a reply language. It is a
third-party model, not a WiseNtry model. It only runs when the
operator sets `WISENTRY_LID_URL` to a llama-server sidecar serving the
model. The container image can bundle that sidecar on localhost
(see `docs/LID_SIDECAR.md`); `WISENTRY_LID_ENABLED=0` turns it off.

- Model licence: Apache-2.0 (base mmBERT-small: MIT).
- Sidecar server: llama.cpp `llama-server` (MIT), pinned build
  b13731, downloaded and SHA-256 verified at image build time.
- Classifier head weights shipped as `rag/lid_head.bin` are from
  that project under the same licence.
- Training data attribution (per the model card): Dakshina,
  Wikipedia, COMI-LINGUA and PHINC (CC BY 4.0 / CC BY-SA 4.0).

## Real-time voice provider (WiseNtry Voice)

WiseNtry Voice conversational speech-to-speech runs on an external
third-party real-time voice API, configured by the operator via
the `VOICE_API_KEY` server environment variable. It is a
third-party service, not a WiseNtry model; WiseNtry text answers are
unaffected. The browser receives only a short-lived ephemeral
token minted server-side. Voice audio is streamed to that
provider for the duration of a call, subject to the provider's
terms and privacy policy.

## Tesseract OCR (server + browser)

Server OCR uses the Tesseract engine and language data
(Apache-2.0) installed in the container image; browser OCR uses
Tesseract.js (Apache-2.0) loaded lazily from CDN. Both are
third-party engines, not WiseNtry models. See `docs/OCR_MODELS.md`.
