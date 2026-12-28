# LIMINAL: API + web app in one CPU-only image.
# Stage 1 builds the React app (site/) to static files; stage 2 is the API, which serves them at /.

FROM node:22-slim AS web
WORKDIR /site
COPY site/package.json site/package-lock.json* ./
RUN npm ci --no-audit --no-fund || npm install --no-audit --no-fund
COPY site/ ./
RUN npm run build

FROM python:3.12-slim
WORKDIR /app
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 LIMINAL_THREADS=2 \
    LIMINAL_DB=/app/data/liminal.db LIMINAL_MEMORY_DB=/app/data/memory.db
COPY requirements.txt .
RUN pip install --no-cache-dir torch --index-url https://download.pytorch.org/whl/cpu \
 && pip install --no-cache-dir -r requirements.txt
COPY liminal_api/ liminal_api/
COPY models/api/ models/api/
COPY src/ src/
COPY scripts/ scripts/
COPY --from=web /site/dist site/dist
RUN useradd --create-home liminal && mkdir -p /app/data && chown liminal /app/data
USER liminal
EXPOSE 8088
HEALTHCHECK --interval=30s --timeout=5s CMD python -c "import os, urllib.request; urllib.request.urlopen('http://127.0.0.1:' + os.environ.get('PORT', '8088') + '/health')"
# One process: rate limits are counted per process. /app/data holds billing and agent memory: mount a volume there.
# Hosts such as Naija Cloud choose the port and pass it in PORT.
CMD ["sh", "-c", "exec python -m uvicorn liminal_api.app:app --host 0.0.0.0 --port ${PORT:-8088} --proxy-headers"]
