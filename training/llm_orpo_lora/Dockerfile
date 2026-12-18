# akort/training-llm-orpo-lora:1
ARG BASE_IMAGE=akort/training-base:1
FROM ${BASE_IMAGE}

USER root
COPY training/requirements-preference.txt /app/requirements-preference.txt
RUN pip install --no-cache-dir -r /app/requirements-preference.txt
COPY training/llm_orpo_lora/train.py /app/train.py
RUN chown trainer:trainer /app/train.py
USER trainer

# Source commit (scripts/git_revision.sh); the repro bundle reads it from the label.
ARG GIT_REVISION=unknown
LABEL org.opencontainers.image.revision="${GIT_REVISION}"

CMD ["python", "-u", "/app/train.py"]
