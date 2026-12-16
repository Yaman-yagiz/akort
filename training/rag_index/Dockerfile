# akort/rag-index:1 — retrieval indeksleme (gomme uretimi).
#
# `sentence-transformers` gerektirir; embedding egitim image'iyla ayni
# bagimliliklari paylasir. API image'ina torch eklemek yerine ayri bir
# konteyner kullanilir (ADR-0012).
ARG BASE_IMAGE=akort/training-base:1
FROM ${BASE_IMAGE}

USER root
COPY training/requirements-embedding.txt /app/requirements-embedding.txt
RUN pip install --no-cache-dir -r /app/requirements-embedding.txt
COPY training/rag_index/embed.py /app/embed.py
# Belgelerle sohbet: gomme/yeniden siralama oturumu ayni kutuphaneyle (indeksle ayni vektor).
COPY training/rag_index/serve_pooling.py /app/serve_pooling.py
RUN chown trainer:trainer /app/embed.py /app/serve_pooling.py
USER trainer

# Kaynak commit'i (scripts/git_revision.sh); repro paketi etiketten okur.
ARG GIT_REVISION=unknown
LABEL org.opencontainers.image.revision="${GIT_REVISION}"

CMD ["python", "-u", "/app/embed.py"]
