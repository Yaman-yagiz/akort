# API ve worker'lar icin ortak backend image'i.
# Taban (python:3.11-slim-bookworm) linux/amd64 ve linux/arm64 icin yayinlanir;
# imaj derlendigi makinenin mimarisinde olusur (Arch x86_64, DGX Spark aarch64).
FROM python:3.11-slim-bookworm

ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    PIP_NO_CACHE_DIR=1 \
    HF_HOME=/cache/hf

# libsndfile1: ses analizi (soundfile). x86_64 tekerlegi kutuphaneyi icinde
# getirir, aarch64 (DGX Spark) tekerlegi getirmez; sistemden kurulur.
RUN apt-get update && apt-get install -y --no-install-recommends \
        build-essential curl git libpq-dev libsndfile1 \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /srv

COPY backend/requirements.txt /srv/requirements.txt
RUN pip install --no-cache-dir -r /srv/requirements.txt

# Tokenizasyon onizlemesi icin (torch'suz; yalnizca tokenizer katmani).
COPY backend/requirements-extra.txt /srv/requirements-extra.txt
RUN pip install --no-cache-dir -r /srv/requirements-extra.txt

# API belgeleri (Swagger UI, ReDoc) imajin icinde, sabit surum ve sha256 ile:
# sayfalar internetsiz acilir ve uygulamanin siki CSP'sine uyar
# (app/api/docs_pages.py). `COPY backend/app` dizini birlestirir, dosyalari silmez.
COPY scripts/fetch_docs_assets.sh /srv/fetch_docs_assets.sh
RUN sh /srv/fetch_docs_assets.sh /srv/app/static/docs && rm /srv/fetch_docs_assets.sh

COPY backend/docker-entrypoint.sh /usr/local/bin/docker-entrypoint.sh
RUN chmod +x /usr/local/bin/docker-entrypoint.sh
COPY backend/alembic.ini /srv/alembic.ini
COPY backend/alembic /srv/alembic
COPY backend/app /srv/app
COPY training/fixtures /srv/training/fixtures
COPY scripts/demo_data /srv/scripts/demo_data

# Named volume'lar image'daki dizin sahipligini devralir; bu yuzden
# /workspaces ve /data uygulama kullanicisina ait olarak olusturulur.
RUN useradd --create-home --uid 1000 app && \
    mkdir -p /cache/hf /data /workspaces && \
    chown -R app:app /srv /cache /data /workspaces
USER app

EXPOSE 8000
HEALTHCHECK --interval=30s --timeout=5s --start-period=40s --retries=3 \
    CMD curl -fsS http://localhost:8000/health || exit 1

# Kaynak commit'i (scripts/git_revision.sh). Konteynerde `.git` yok; repro
# paketi commit'i AKORT_GIT_REVISION'dan okur (app/core/build_info.py).
ARG GIT_REVISION=unknown
LABEL org.opencontainers.image.title="akort-api" \
      org.opencontainers.image.revision="${GIT_REVISION}"
ENV AKORT_GIT_REVISION="${GIT_REVISION}"

ENTRYPOINT ["docker-entrypoint.sh"]
CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000"]
