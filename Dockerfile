# Knov AI container, with the optional Indic LID sidecar in the
# same image (see docs/LID_SIDECAR.md).
#
# Sidecar: llama-server (llama.cpp, MIT) serving
# altslate/indic-chat-lid-small-GGUF Q8_0 (third-party, Apache-2.0)
# on 127.0.0.1:18080; rag/lid.py reaches it via KNOV_LID_URL and
# falls back to deterministic detection on any error/timeout.
# Build without it (smaller image, LID off): --build-arg KNOV_LID=0
#
# Both downloads are pinned and SHA-256 verified at build time:
#   llama.cpp b13731 ubuntu-x64 tarball (the build the LID model
#     was tested with locally and in Colab, 2026-12-27)
#   indic-chat-lid-small-Q8_0.gguf, 164,196,992 bytes
#     (sha256 = Hugging Face LFS etag, verified on download)

ARG KNOV_LID=1

# ---- fetch + verify sidecar artifacts -------------------------------
FROM debian:bookworm-slim AS lid-fetch
ARG KNOV_LID
RUN apt-get update \
 && apt-get install -y --no-install-recommends ca-certificates curl \
 && rm -rf /var/lib/apt/lists/*
RUN set -eu; mkdir -p /opt/llama /opt/lid; \
    if [ "$KNOV_LID" = "1" ]; then \
      curl -fsSL -o /tmp/llama.tar.gz \
        https://github.com/ggml-org/llama.cpp/releases/download/b13731/llama-b13731-bin-ubuntu-x64.tar.gz; \
      echo "c5bc6cea4854fb976cfe0c642f18802ed32f66dd6ba33f745b3f731beeb2d1db  /tmp/llama.tar.gz" | sha256sum -c -; \
      tar xzf /tmp/llama.tar.gz -C /tmp; \
      cp -a /tmp/llama-b13731/llama-server /opt/llama/; \
      cp -a /tmp/llama-b13731/*.so /tmp/llama-b13731/*.so.* /opt/llama/; \
      curl -fsSL -o /opt/lid/indic-chat-lid-small-Q8_0.gguf \
        https://huggingface.co/altslate/indic-chat-lid-small-GGUF/resolve/main/indic-chat-lid-small-Q8_0.gguf; \
      echo "ebf37e6a7ec2a167520b1d5a1a210164967cd00ba55e12a299d00942de1cd88b  /opt/lid/indic-chat-lid-small-Q8_0.gguf" | sha256sum -c -; \
      rm -rf /tmp/llama.tar.gz /tmp/llama-b13731; \
    fi

# ---- Knov app --------------------------------------------------------
FROM python:3.12-slim

WORKDIR /app
COPY requirements.txt ./
RUN pip install --no-cache-dir -r requirements.txt

# llama-server runtime libs (binary needs GLIBC <= 2.34, libstdc++,
# libgomp; libssl3 already ships with the slim base).
ARG KNOV_LID
RUN if [ "$KNOV_LID" = "1" ]; then \
      apt-get update \
   && apt-get install -y --no-install-recommends libstdc++6 libgomp1 \
   && rm -rf /var/lib/apt/lists/*; \
    fi
COPY --from=lid-fetch /opt/llama /opt/llama
COPY --from=lid-fetch /opt/lid /opt/lid

COPY rag ./rag
COPY data ./data
COPY deploy ./deploy
COPY README.md pyproject.toml THIRD_PARTY_NOTICES.md ./

# Smoke-check at build time: the evaluation must run offline.
RUN python -m rag eval > /dev/null \
 && sh -n deploy/start.sh \
 && chmod +x deploy/start.sh

# Sidecar is localhost-only; only the app port is exposed.
ENV KNOV_LID_URL=http://127.0.0.1:18080 \
    KNOV_LID_ENABLED=1
EXPOSE 8000
# Hosts override the app port via $PORT (e.g. Render/HF Spaces).
CMD ["sh", "deploy/start.sh"]
