# Third-party notices

## indic-chat-lid-small (optional language pre-router)

Knov can optionally use **altslate/indic-chat-lid-small** and its
GGUF build (Hugging Face) to detect the language of romanized
Indic chat messages before choosing a reply language. It is a
third-party model, not a Knov model. It only runs when the
operator sets `KNOV_LID_URL` to a llama-server sidecar serving the
model. The container image can bundle that sidecar on localhost
(see `docs/LID_SIDECAR.md`); `KNOV_LID_ENABLED=0` turns it off.

- Model licence: Apache-2.0 (base mmBERT-small: MIT).
- Sidecar server: llama.cpp `llama-server` (MIT), pinned build
  b13731, downloaded and SHA-256 verified at image build time.
- Classifier head weights shipped as `rag/lid_head.bin` are from
  that project under the same licence.
- Training data attribution (per the model card): Dakshina,
  Wikipedia, COMI-LINGUA and PHINC (CC BY 4.0 / CC BY-SA 4.0).
