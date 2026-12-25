FROM python:3.12-slim

WORKDIR /app
COPY requirements.txt ./
RUN pip install --no-cache-dir -r requirements.txt
COPY rag ./rag
COPY data ./data
COPY README.md pyproject.toml ./

# Smoke-check at build time: the evaluation must run offline.
RUN python -m rag eval > /dev/null

EXPOSE 8000
# Web app by default; hosts can override the port via $PORT (e.g. Render/HF Spaces).
CMD ["sh", "-c", "python -m rag serve --host 0.0.0.0 --port ${PORT:-8000}"]
