# LIMINAL API: CPU-only image (~1 GB with CPU torch; the default torch build would be ~3 GB)
FROM python:3.12-slim
WORKDIR /app
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 LIMINAL_THREADS=2 LIMINAL_DB=/app/data/liminal.db
RUN pip install --no-cache-dir torch --index-url https://download.pytorch.org/whl/cpu \
 && pip install --no-cache-dir numpy fastapi "uvicorn[standard]" httpx pydantic
# Only what the API imports (checked: liminal_api, models/api, src, scripts)
COPY liminal_api/ liminal_api/
COPY models/api/ models/api/
COPY src/ src/
COPY scripts/ scripts/
RUN useradd --create-home liminal && mkdir -p /app/data && chown liminal /app/data
USER liminal
EXPOSE 8088
HEALTHCHECK --interval=30s --timeout=5s CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8088/health')"
# One process: rate limits are counted per process
CMD ["python", "-m", "uvicorn", "liminal_api.app:app", "--host", "0.0.0.0", "--port", "8088", "--proxy-headers"]
