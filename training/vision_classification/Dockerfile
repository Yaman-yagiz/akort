# akort/training-vision-classification:1
ARG BASE_IMAGE=akort/training-base:1
FROM ${BASE_IMAGE}

USER root
COPY training/requirements-vision.txt /app/requirements-vision.txt
RUN pip install --no-cache-dir -r /app/requirements-vision.txt
COPY training/vision_classification/train.py /app/train.py
RUN chown trainer:trainer /app/train.py
USER trainer

# Source commit (scripts/git_revision.sh); the repro bundle reads it from the label.
ARG GIT_REVISION=unknown
LABEL org.opencontainers.image.revision="${GIT_REVISION}"

CMD ["python", "-u", "/app/train.py"]
