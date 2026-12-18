# akort/training-tabular-classification:1
# Needs no GPU; uses the CPU base image (see Dockerfile.base-cpu).
ARG BASE_IMAGE=akort/training-base-cpu:1
FROM ${BASE_IMAGE}

USER root
COPY training/requirements-tabular.txt /app/requirements-tabular.txt
RUN pip install --no-cache-dir -r /app/requirements-tabular.txt
COPY training/tabular_classification/train.py /app/train.py
RUN chown trainer:trainer /app/train.py
USER trainer

# Source commit (scripts/git_revision.sh); the repro bundle reads it from the label.
ARG GIT_REVISION=unknown
LABEL org.opencontainers.image.revision="${GIT_REVISION}"

CMD ["python", "-u", "/app/train.py"]
