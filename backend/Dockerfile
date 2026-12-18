# Shared backend image for the API and the workers.
# The base (python:3.11-slim-bookworm) is published for linux/amd64 and linux/arm64;
# the image is built for the architecture of the build machine (Arch x86_64, DGX Spark aarch64).
FROM python:3.11-slim-bookworm

ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    PIP_NO_CACHE_DIR=1 \
    HF_HOME=/cache/hf

# libsndfile1: audio analysis (soundfile). The x86_64 wheel bundles the library,
# the aarch64 (DGX Spark) wheel does not; it is installed from the system.
RUN apt-get update && apt-get install -y --no-install-recommends \
        build-essential curl git libpq-dev libsndfile1 \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /srv

COPY backend/requirements.txt /srv/requirements.txt
RUN pip install --no-cache-dir -r /srv/requirements.txt

# For the tokenization preview (no torch; only the tokenizer layer).
COPY backend/requirements-extra.txt /srv/requirements-extra.txt
RUN pip install --no-cache-dir -r /srv/requirements-extra.txt

# API docs (Swagger UI, ReDoc) ship inside the image, with a pinned version and sha256:
# the pages open without internet and follow the app's strict CSP
# (app/api/docs_pages.py). `COPY backend/app` merges the directory, it does not delete files.
COPY scripts/fetch_docs_assets.sh /srv/fetch_docs_assets.sh
RUN sh /srv/fetch_docs_assets.sh /srv/app/static/docs && rm /srv/fetch_docs_assets.sh

COPY backend/docker-entrypoint.sh /usr/local/bin/docker-entrypoint.sh
RUN chmod +x /usr/local/bin/docker-entrypoint.sh
COPY backend/alembic.ini /srv/alembic.ini
COPY backend/alembic /srv/alembic
COPY backend/app /srv/app
COPY training/fixtures /srv/training/fixtures
COPY scripts/demo_data /srv/scripts/demo_data

# Named volumes inherit the directory ownership from the image; so
# /workspaces and /data are created owned by the app user.
RUN useradd --create-home --uid 1000 app && \
    mkdir -p /cache/hf /data /workspaces && \
    chown -R app:app /srv /cache /data /workspaces
USER app

EXPOSE 8000
HEALTHCHECK --interval=30s --timeout=5s --start-period=40s --retries=3 \
    CMD curl -fsS http://localhost:8000/health || exit 1

# Source commit (scripts/git_revision.sh). The container has no `.git`; the repro
# bundle reads the commit from AKORT_GIT_REVISION (app/core/build_info.py).
ARG GIT_REVISION=unknown
LABEL org.opencontainers.image.title="akort-api" \
      org.opencontainers.image.revision="${GIT_REVISION}"
ENV AKORT_GIT_REVISION="${GIT_REVISION}"

ENTRYPOINT ["docker-entrypoint.sh"]
CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000"]
