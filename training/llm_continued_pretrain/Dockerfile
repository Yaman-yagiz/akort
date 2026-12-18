# akort/training-llm-continued-pretrain:1
ARG BASE_IMAGE=akort/training-base:1
FROM ${BASE_IMAGE}

USER root
COPY training/llm_continued_pretrain/train.py /app/train.py
RUN chown trainer:trainer /app/train.py
USER trainer

# Source commit (scripts/git_revision.sh); the repro bundle reads it from the label.
ARG GIT_REVISION=unknown
LABEL org.opencontainers.image.revision="${GIT_REVISION}"

CMD ["python", "-u", "/app/train.py"]
