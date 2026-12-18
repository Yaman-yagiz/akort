# akort/training-audio-classification:1
ARG BASE_IMAGE=akort/training-base:1
FROM ${BASE_IMAGE}

USER root
RUN apt-get update && apt-get install -y --no-install-recommends \
        ffmpeg libsndfile1 \
    && rm -rf /var/lib/apt/lists/*
COPY training/requirements-audio.txt /app/requirements-audio.txt
RUN pip install --no-cache-dir -r /app/requirements-audio.txt
COPY training/audio_classification/train.py /app/train.py
RUN chown trainer:trainer /app/train.py
USER trainer

# Source commit (scripts/git_revision.sh); the repro bundle reads it from the label.
ARG GIT_REVISION=unknown
LABEL org.opencontainers.image.revision="${GIT_REVISION}"

CMD ["python", "-u", "/app/train.py"]
