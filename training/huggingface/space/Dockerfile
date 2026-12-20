FROM python:3.11-slim

WORKDIR /app

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY app.py .

# HF Spaces run as a non-root user; model cache must be writable.
RUN useradd -m -u 1000 appuser && mkdir -p /app/.cache \
    && chown -R appuser:appuser /app
USER appuser
ENV HF_HOME=/app/.cache/huggingface \
    TRANSFORMERS_CACHE=/app/.cache/huggingface \
    PORT=7860

EXPOSE 7860
CMD ["python", "app.py"]
