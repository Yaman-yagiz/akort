# akort/rag-index:1 — retrieval indexing (embedding generation).
#
# Needs `sentence-transformers`; shares the same dependencies as the
# embedding training image. A separate container is used instead of adding
# torch to the API image (ADR-0012).
ARG BASE_IMAGE=akort/training-base:1
FROM ${BASE_IMAGE}

USER root
COPY training/requirements-embedding.txt /app/requirements-embedding.txt
RUN pip install --no-cache-dir -r /app/requirements-embedding.txt
COPY training/rag_index/embed.py /app/embed.py
# Chat with documents: the embedding/rerank session uses the same library (vectors match the index).
COPY training/rag_index/serve_pooling.py /app/serve_pooling.py
RUN chown trainer:trainer /app/embed.py /app/serve_pooling.py
USER trainer

# Source commit (scripts/git_revision.sh); the repro bundle reads it from the label.
ARG GIT_REVISION=unknown
LABEL org.opencontainers.image.revision="${GIT_REVISION}"

CMD ["python", "-u", "/app/embed.py"]
