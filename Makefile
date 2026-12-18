# AI Model Training Platform - development commands
# Usage: make <target>

SHELL := /bin/bash

# Group of the Docker socket (M4, BUG-DEPLOY-4): workers run as uid 1000 and
# open the socket through this group. Order: DOCKER_GID from .env -> the socket's
# group on Linux -> 0 (Docker Desktop: socket root:root 0660).
DOCKER_GID ?= $(shell v="$$(grep -E '^DOCKER_GID=[0-9]+$$' .env 2>/dev/null | tail -1 | cut -d= -f2)"; \
	if [ -n "$$v" ]; then echo "$$v"; \
	elif [ "$$(uname -s)" = Linux ] && [ -S /var/run/docker.sock ]; then stat -c %g /var/run/docker.sock; \
	else echo 0; fi)
export DOCKER_GID

# The install profile picks the compose layers (.env: AKORT_PROFILE; if empty, it is
# detected from the machine). Single source scripts/compose.sh: ./run.sh, every make
# target and backup/restore use the same layers. `make up` used to take only
# the base file; the memory guards on Spark and the data directories of a data-dir
# install (AKORT_DATA_DIR) were silently dropped.
COMPOSE := ./scripts/compose.sh
COMPOSE_DEV := AKORT_DEV=1 $(COMPOSE)
# --- Base of the training images --------------------------------------------
# TRAINING_BASE=pytorch: pytorch/pytorch (CUDA 12.4; Ampere/Ada). amd64 only.
# TRAINING_BASE=ngc:     NGC PyTorch 25.11 (CUDA 13.0.2, PyTorch 2.10; amd64 +
#                        arm64). Same tag as the DGX Spark host CUDA (DGX OS 7.5, 13.0.2)
#                        and NVIDIA's Spark "Fine-Tune with PyTorch" playbook.
#                        Default on Linux aarch64; on x86_64 it is required
#                        for RTX 50xx (Blackwell, sm_120). macOS (arm64)
#                        keeps the previous behaviour: pytorch.
# vLLM (vllm-ready check and inference session): vllm/vllm-openai:v0.28.0,
# the version pinned by the DGX Spark commissioning guide (amd64 + arm64).
# Every value can be overridden on the command line:
#   make build-training-all TRAINING_BASE=ngc
#   make build-training TORCH_BASE_IMAGE=<org mirror>/pytorch:25.11-py3
ARCH ?= $(shell uname -m)
NGC_PYTORCH_IMAGE ?= nvcr.io/nvidia/pytorch:25.11-py3
VLLM_BASE_IMAGE ?= vllm/vllm-openai:v0.28.0
# Optional second inference engine (TensorRT-LLM). The default is the x86_64 pip path
# (~25 GB); on DGX Spark, NVIDIA's NGC image:
#   make build-inference-trtllm TRTLLM_BASE_IMAGE=nvcr.io/nvidia/tensorrt-llm/release:1.2.1
TRTLLM_BASE_IMAGE ?= nvidia/cuda:13.0.3-devel-ubuntu24.04
ifeq ($(ARCH),aarch64)
TRAINING_BASE ?= ngc
else
TRAINING_BASE ?= pytorch
endif
ifeq ($(TRAINING_BASE),ngc)
TORCH_BASE_IMAGE ?= $(NGC_PYTORCH_IMAGE)
TRAIN_REQUIREMENTS ?= requirements-train-ngc.txt
else
TORCH_BASE_IMAGE ?= pytorch/pytorch:2.6.0-cuda12.4-cudnn9-runtime
TRAIN_REQUIREMENTS ?= requirements-train.txt
endif
TRAINING_BASE_ARGS := --build-arg TORCH_BASE_IMAGE=$(TORCH_BASE_IMAGE) \
	--build-arg TRAIN_REQUIREMENTS=$(TRAIN_REQUIREMENTS)

# Source commit of every built image (OCI revision label; read by the repro package).
# If the working tree is dirty, -dirty is appended. compose.sh takes the same value.
ifndef GIT_REVISION
GIT_REVISION := $(shell ./scripts/git_revision.sh)
endif
export GIT_REVISION
REVISION_ARG := --build-arg GIT_REVISION=$(GIT_REVISION)

BACKEND := backend
FRONTEND := frontend
TRAINING := training
PY := $(BACKEND)/.venv/bin/python

.DEFAULT_GOAL := help

.PHONY: help
help: ## Show this help
	@grep -hE '^[a-zA-Z_-]+:.*?## .*$$' $(MAKEFILE_LIST) | \
		awk 'BEGIN {FS = ":.*?## "}; {printf "  \033[36m%-24s\033[0m %s\n", $$1, $$2}'

# --- Environment ------------------------------------------------------------

.PHONY: env
env: ## Prepare .env for a profile [PROFILE=spark|nvidia|mac|demo] [LAN=1 HOST=name | LOCAL=1] [TLS=1|0]
	@./scripts/init_env.sh $(if $(PROFILE),--profile $(PROFILE)) $(if $(LAN),--lan) \
		$(if $(HOST),--host $(HOST)) $(if $(LOCAL),--local) \
		$(if $(filter 1,$(TLS)),--tls) $(if $(filter 0,$(TLS)),--no-tls)

.PHONY: certs
certs: ## TLS: internal CA + server certificate [HOST=extra-name] [RENEW=1] (docs/install.md)
	@./scripts/make_certs.sh $(if $(HOST),--host $(HOST)) $(if $(RENEW),--renew)

.PHONY: profile
profile: ## Show the active install profile and compose layers
	@echo "Profile:    $$($(COMPOSE) --print-profile)"
	@echo "Suggested:  $$($(COMPOSE) --detect-profile)"
	@echo "Layers:     $$($(COMPOSE) --print-files | sed 's#[^ ]*/infra/##g')"

.PHONY: setup
setup: env setup-backend setup-frontend hooks ## Set up the local development environment

# Python for the host virtualenvs. 3.11 and 3.12 have wheels for every pinned package;
# newer releases (3.13, 3.14) lack some (pydantic-core, asyncpg) and fail half way
# through a source build. Override with PYTHON=python3.12 when python3 is newer.
PYTHON ?= python3

.PHONY: python-check
python-check:
	@$(PYTHON) -c 'import sys; v = sys.version_info[:2]; sys.exit(0 if (3, 11) <= v <= (3, 12) else 1)' || { \
		echo "Python 3.11 or 3.12 is required; $(PYTHON) is $$($(PYTHON) -V 2>&1)."; \
		echo "Install one (for example: uv python install 3.12) and run: make setup PYTHON=python3.12"; \
		exit 1; }

.PHONY: setup-backend
setup-backend: python-check ## Create the backend virtual environment
	$(PYTHON) -m venv $(BACKEND)/.venv
	$(BACKEND)/.venv/bin/pip install --upgrade pip
	$(BACKEND)/.venv/bin/pip install -r $(BACKEND)/requirements-dev.txt
	$(BACKEND)/.venv/bin/pip install -r $(BACKEND)/requirements-extra.txt

.PHONY: setup-frontend
setup-frontend: ## Install frontend dependencies
	cd $(FRONTEND) && $(NPM) install

# --- Running ----------------------------------------------------------------

.PHONY: up
up: env ## Start the services with the active profile (see make profile)
	@if grep -qE '^AKORT_TLS=1$$' .env; then ./scripts/make_certs.sh; fi
	./scripts/images.sh services
	$(COMPOSE) up -d
	@echo "Web:  $$(grep -E '^CORS_ORIGINS=' .env | cut -d= -f2- | awk -F, '{print $$NF}')"
	@if [ "$$($(COMPOSE) --print-profile)" = mac ]; then \
		echo "Training runs on the host; in separate terminals: make worker-host q=gpu / q=cpu"; fi

# The three targets below SAVE the profile to .env and start (old names are kept).
.PHONY: up-gpu
up-gpu: ## Start with the Linux + NVIDIA workstation profile (saves the profile)
	@$(MAKE) --no-print-directory env PROFILE=nvidia
	@$(MAKE) --no-print-directory up

.PHONY: up-spark
up-spark: ## Start with the NVIDIA DGX Spark profile (saves the profile)
	@case "$$(uname -m)" in aarch64) ;; *) \
		echo "up-spark is for aarch64 (DGX Spark); this machine: $$(uname -m)."; exit 2;; esac
	@$(MAKE) --no-print-directory env PROFILE=spark
	@$(MAKE) --no-print-directory up
	@echo "Checklist: docs/hardware/dgx-spark.tr.md"

.PHONY: compose-check
compose-check: ## Validate every profile and layer combination (pulls and runs nothing)
	@for profile in spark nvidia mac demo; do \
		for tls in 0 1; do \
			SECRET_KEY=$${SECRET_KEY:-compose-check} REDIS_PASSWORD=$${REDIS_PASSWORD:-compose-check} AKORT_PROFILE=$$profile \
				AKORT_TLS=$$tls $(COMPOSE) config --quiet && echo "ok  $$profile tls=$$tls" || exit 1; \
		done; \
	done
	@SECRET_KEY=$${SECRET_KEY:-compose-check} REDIS_PASSWORD=$${REDIS_PASSWORD:-compose-check} AKORT_PROFILE=nvidia AKORT_DATA_DIR=/srv/akort \
		AKORT_HOST_METRICS=1 $(COMPOSE) config --quiet && echo "ok  nvidia + datadir + hostmetrics"
	@SECRET_KEY=$${SECRET_KEY:-compose-check} REDIS_PASSWORD=$${REDIS_PASSWORD:-compose-check} AKORT_PROFILE=spark AKORT_DATA_DIR=/srv/akort \
		AKORT_HOST_METRICS=1 $(COMPOSE) config --quiet && echo "ok  spark + datadir + hostmetrics"
	@for profile in nvidia demo; do \
		SECRET_KEY=$${SECRET_KEY:-compose-check} REDIS_PASSWORD=$${REDIS_PASSWORD:-compose-check} AKORT_PROFILE=$$profile \
			$(COMPOSE_DEV) config --quiet && echo "ok  $$profile + dev" || exit 1; \
	done
	@SECRET_KEY=$${SECRET_KEY:-compose-check} REDIS_PASSWORD=$${REDIS_PASSWORD:-compose-check} AKORT_PROFILE=spark AKORT_TLS=1 \
		AKORT_DATA_DIR=/srv/akort $(COMPOSE) config --quiet && echo "ok  spark + tls + datadir"
	@SECRET_KEY=$${SECRET_KEY:-compose-check} REDIS_PASSWORD=$${REDIS_PASSWORD:-compose-check} AKORT_PROFILE=spark AKORT_TLS=1 \
		LOCAL_MODELS_DIR=/srv/models OLLAMA_MODELS_DIR=/srv/ollama AKORT_DATA_DIR=/srv/akort \
		$(COMPOSE) config --quiet && echo "ok  spark + tls + local models + ollama + datadir"
	@SECRET_KEY=$${SECRET_KEY:-compose-check} REDIS_PASSWORD=$${REDIS_PASSWORD:-compose-check} AKORT_PROFILE=mac \
		LOCAL_MODELS_DIR=/srv/models OLLAMA_MODELS_DIR=/srv/ollama \
		$(COMPOSE) config --quiet && echo "ok  mac + local models + ollama"

.PHONY: up-dev
up-dev: env ## Start in development mode (hot reload)
	$(COMPOSE_DEV) up --build

.PHONY: up-monitoring
up-monitoring: env ## Start with Prometheus + Grafana
	$(COMPOSE) --profile monitoring up -d
	@echo "Grafana: http://localhost:3000 (admin / $${GRAFANA_PASSWORD:-admin})"

.PHONY: down
down: ## Stop the services
	$(COMPOSE) --profile monitoring down

.PHONY: clean
clean: ## Stop the services and delete the volumes (DATA LOSS)
	$(COMPOSE) --profile monitoring down -v

.PHONY: logs
logs: ## Follow service logs
	$(COMPOSE) logs -f --tail=100

.PHONY: ps
ps: ## Show service status
	$(COMPOSE) ps

# --- Host hardware agent -----------------------------------------------------

# On Linux, containers reach the agent through `host.docker.internal` = the docker0 bridge
# address (e.g. 172.17.0.1); they cannot reach an agent bound to 127.0.0.1
# (BUG-DEPLOY-10). On Linux the docker0 address is chosen; there the agent does not
# start without a token. On macOS/Windows Docker Desktop forwards the request to loopback.
AGENT_HOST ?= $(or $(shell [ "$$(uname -s)" = Linux ] && ip -4 -o addr show docker0 2>/dev/null \
	| awk '{print $$4}' | cut -d/ -f1 | head -1),127.0.0.1)

# Agent interpreter: the backend virtual environment if present (psutil + pynvml ready);
# otherwise the system python3. The system Python may refuse outside package installs
# under PEP 668 (Arch, Debian 12+, Homebrew): install a missing package with the
# package manager. On Arch, without pynvml the agent did not show the GPU at all.
AGENT_PYTHON ?= $(if $(wildcard $(BACKEND)/.venv/bin/python),$(BACKEND)/.venv/bin/python,python3)

.PHONY: agent-check
agent-check:
	@command -v $(AGENT_PYTHON) >/dev/null || { echo "python3 is required"; exit 1; }
	@$(AGENT_PYTHON) -c "import psutil" 2>/dev/null || { echo "psutil is missing ($(AGENT_PYTHON)): run make setup-backend or use your package manager (Arch: sudo pacman -S python-psutil python-nvidia-ml-py)"; exit 1; }
	@$(AGENT_PYTHON) -c "import pynvml" 2>/dev/null || echo "Warning: pynvml is missing, the agent will not measure the GPU (Arch: sudo pacman -S python-nvidia-ml-py)"

.PHONY: agent
agent: agent-check ## Start the host hardware agent (real CPU/RAM/disk/GPU measurement)
	AKORT_AGENT_TOKEN="$$(grep '^HOST_AGENT_TOKEN=' .env | cut -d= -f2-)" \
		$(AGENT_PYTHON) agent/host_agent.py --host $(AGENT_HOST) --port $${HOST_AGENT_PORT:-9109} \
		--benchmark

.PHONY: agent-once
agent-once: agent-check ## Measure the hardware once and print it (without starting the agent)
	@$(AGENT_PYTHON) agent/host_agent.py --once --benchmark

.PHONY: up-hostmetrics
up-hostmetrics: env ## Linux: start with the host /proc and root mounted read-only (permanent: .env AKORT_HOST_METRICS=1)
	./scripts/images.sh services
	AKORT_HOST_METRICS=1 $(COMPOSE) up -d

# --- GPU worker on the host (Apple Silicon / MPS) ----------------------------
# Docker Desktop runs a separate Linux VM on macOS; the Metal (MPS) device
# cannot be passed into a container. So the `local-process` provider needs the
# worker ON THE HOST. NVIDIA does not need this target: the container rule still
# holds and `local-docker` is used.

# `q=gpu` (default) or `q=cpu`. The CPU queue runs data validation, export and
# retrieval indexing; the GPU queue runs training.
.PHONY: up-hostworker
up-hostworker: ## Start with the Apple Silicon profile: services in Docker, training on the host (saves the profile)
	@$(MAKE) --no-print-directory env PROFILE=mac
	@$(MAKE) --no-print-directory up

.PHONY: worker-host
worker-host: ## Run a worker on the host: make worker-host [q=gpu|cpu]
	@test -d $(BACKEND)/.venv || { echo "Run 'make setup' first."; exit 1; }
	@test -x $(TRAINING)/.venv/bin/python || \
		echo "WARNING: no $(TRAINING)/.venv. For training: make setup-training-host"
	@# Host environments are not refreshed when the repository is updated; with old
	@# versions the worker/training behaves differently from the container (scripts/check_env_pins.py).
	@if ! $(BACKEND)/.venv/bin/python scripts/check_env_pins.py \
		$(BACKEND)/requirements.txt $(BACKEND)/requirements-extra.txt; then \
		echo "The worker environment ($(BACKEND)/.venv) differs from the pinned versions."; \
		echo "To update: make setup-backend (to skip on purpose: ALLOW_STALE_ENV=1)"; \
		[ "$${ALLOW_STALE_ENV:-0}" = 1 ] || exit 1; \
	fi
	@if [ -x $(TRAINING)/.venv/bin/python ] && ! $(TRAINING)/.venv/bin/python \
		scripts/check_env_pins.py $(TRAINING)/requirements-host-mac.txt; then \
		echo "The training environment ($(TRAINING)/.venv) differs from the pinned versions."; \
		echo "To update: make setup-training-host (to skip on purpose: ALLOW_STALE_ENV=1)"; \
		[ "$${ALLOW_STALE_ENV:-0}" = 1 ] || exit 1; \
	fi
	@set -a; . ./.env; set +a; \
		export POSTGRES_HOST=$${POSTGRES_HOST_LOCAL:-localhost}; \
		export REDIS_HOST=$${REDIS_HOST_LOCAL:-localhost}; \
		export S3_ENDPOINT=http://localhost:$${MINIO_PORT:-9000}; \
		export S3_PUBLIC_ENDPOINT=$${S3_PUBLIC_ENDPOINT:-http://localhost:9000}; \
		if [ -n "$${MLFLOW_TRACKING_URI:-}" ]; then export MLFLOW_TRACKING_URI=http://localhost:$${MLFLOW_PORT:-5000}; fi; \
		export PLATFORM_API_URL=$${PLATFORM_API_URL_LOCAL:-http://localhost:$${API_PORT:-8000}}; \
		export COMPUTE_PROVIDER=local-process; \
		export TRAINING_PYTHON=$(CURDIR)/$(TRAINING)/.venv/bin/python; \
		export HOST_WORKSPACE_ROOT=$(CURDIR)/volumes/workspaces; \
		mkdir -p $(CURDIR)/volumes/workspaces; \
		cd $(BACKEND) && .venv/bin/arq app.workers.$(or $(q),gpu)_worker.WorkerSettings

# --- Training environment on the host (Apple Silicon / development without a GPU) ---

.PHONY: setup-training-host
setup-training-host: python-check ## Create the training virtual environment on the host (MPS/CPU)
	@echo "Creating the training environment: $(TRAINING)/.venv"
	$(PYTHON) -m venv $(TRAINING)/.venv
	$(TRAINING)/.venv/bin/pip install --upgrade pip
	$(TRAINING)/.venv/bin/pip install -r $(TRAINING)/requirements-host-mac.txt
	@echo
	@$(TRAINING)/.venv/bin/python -c "import torch; 		print('torch', torch.__version__); 		print('MPS  :', torch.backends.mps.is_available())"
	@echo
	@echo "Add to .env:"
	@echo "  COMPUTE_PROVIDER=local-process"
	@echo "  TRAINING_PYTHON=$(CURDIR)/$(TRAINING)/.venv/bin/python"

.PHONY: smoke-train
smoke-train: ## Really run the training scripts (with small models)
	python3 scripts/smoke_train.py $(t)

# Smoke test of the container path (M7): from inside worker-gpu on the running GPU
# stack, starts a tiny training container through the platform's OWN provider
# (local-docker). Job dir mount (M2), shared HF cache (M3),
# Docker socket access (M4) and the allowlist (M5) are tried on the real daemon.
# Example: make smoke-train-docker [t=llm-sft-lora] [CPU=1] [UNSLOTH=1] (layers from the profile)
.PHONY: smoke-train-docker
smoke-train-docker: ## Try the container training path end to end (needs a running GPU stack)
	$(COMPOSE) exec -T worker-gpu \
		python - $(if $(t),--case $(t)) $(if $(CPU),--cpu)$(if $(UNSLOTH), --backend unsloth) < scripts/smoke_train_docker.py

# --- Database ---------------------------------------------------------------

.PHONY: migrate
migrate: ## Apply Alembic migrations
	$(COMPOSE) exec api alembic upgrade head

.PHONY: migration
migration: ## Create a new migration: make migration m="description"
	$(COMPOSE) exec api alembic revision --autogenerate -m "$(m)"

.PHONY: downgrade
downgrade: ## Roll back the last migration
	$(COMPOSE) exec api alembic downgrade -1

.PHONY: seed
seed: ## Create demo data (idempotent)
	$(COMPOSE) exec api python -m app.cli seed

# --- Backup ------------------------------------------------------------------

.PHONY: verify-encryption
verify-encryption: ## Check data-at-rest encryption (LUKS data disk + MinIO SSE-S3)
	./scripts/verify_encryption.sh

.PHONY: encrypt-objects
encrypt-objects: ## Encrypt unencrypted objects in place with SSE-S3 (needs MINIO_KMS_SECRET_KEY)
	$(COMPOSE) exec -T api python -m app.cli s3-encryption --apply

.PHONY: rotate-secrets
rotate-secrets: ## Re-encrypt stored secrets with the current ENCRYPTION_KEY (key rotation)
	$(COMPOSE) exec -T api python -m app.cli rotate-secrets

.PHONY: backup
backup: ## Back up the databases + MinIO: make backup [dest=/mnt/backup]
	scripts/backup.sh $(if $(dest),--dest $(dest))

.PHONY: restore-drill
restore-drill: ## Restore a backup into a temporary install and check it: make restore-drill b=backups/<time>
	@test -n "$(b)" || { echo "Usage: make restore-drill b=backups/<time>"; exit 2; }
	scripts/restore.sh --drill $(b)

# --- Prebuilt images ----------------------------------------------------------
# A release publishes every image below except Unsloth and TensorRT-LLM to the GitHub
# Container Registry (.github/workflows/release.yml). scripts/images.sh pulls the images
# of the checked-out commit and tags them akort/<name>:1; what it cannot pull it builds
# with the targets below. ./run.sh and `make up` use it. BUILD=1: build everything here.

.PHONY: images
images: env ## Get this version's images: pull the prebuilt ones, build the rest [BUILD=1]
	$(if $(filter 1,$(BUILD)),AKORT_BUILD_IMAGES=1 )./scripts/images.sh services jobs

# --- Training images --------------------------------------------------------

# Image tags MUST MATCH `backend/app/compute/local_docker.allowed_images()`
# (templates + EXPORT_IMAGES + RAG_INDEX_IMAGE); consistency is checked by
# backend/tests/test_image_allowlist_makefile.py.

.PHONY: build-training-base
build-training-base: ## Shared training base image (TRAINING_BASE=pytorch|ngc)
	@echo "Training base: $(TORCH_BASE_IMAGE) ($(TRAIN_REQUIREMENTS), ARCH=$(ARCH))"
	docker build $(TRAINING_BASE_ARGS) -f training/Dockerfile.base -t akort/training-base:1 .

.PHONY: build-training
build-training: build-training-base ## Build the training and export images (CUDA, large)
	docker build $(REVISION_ARG) -f training/llm_sft_lora/Dockerfile -t akort/training-llm-sft-lora:1 .
	docker build $(REVISION_ARG) -f training/text_classification/Dockerfile -t akort/training-text-classification:1 .
	docker build $(REVISION_ARG) -f training/embedding/Dockerfile -t akort/training-embedding:1 .
	docker build $(REVISION_ARG) -f training/evaluation/Dockerfile -t akort/training-evaluation:1 .
	docker build $(REVISION_ARG) -f training/export/Dockerfile.merge -t akort/export-merge:1 .

.PHONY: build-training-audio
build-training-audio: ## Build the audio training images
	docker build $(REVISION_ARG) -f training/asr/Dockerfile -t akort/training-asr:1 .
	docker build $(REVISION_ARG) -f training/audio_classification/Dockerfile -t akort/training-audio-classification:1 .

.PHONY: build-training-preference
build-training-preference: ## Build the preference tuning and continued pretraining images
	docker build $(REVISION_ARG) -f training/llm_orpo_lora/Dockerfile -t akort/training-llm-orpo-lora:1 .
	docker build $(REVISION_ARG) -f training/llm_continued_pretrain/Dockerfile -t akort/training-llm-continued-pretrain:1 .

.PHONY: build-training-encoder
build-training-encoder: ## Build the NER and reranking images
	docker build $(REVISION_ARG) -f training/token_classification/Dockerfile -t akort/training-token-classification:1 .
	docker build $(REVISION_ARG) -f training/cross_encoder_rerank/Dockerfile -t akort/training-cross-encoder-rerank:1 .

.PHONY: build-training-vision
build-training-vision: ## Build the image classification image
	docker build $(REVISION_ARG) -f training/vision_classification/Dockerfile -t akort/training-vision-classification:1 .

.PHONY: build-training-tabular
build-training-tabular: ## Build the tabular classification image (CPU, small)
	docker build -f training/Dockerfile.base-cpu -t akort/training-base-cpu:1 .
	docker build $(REVISION_ARG) -f training/tabular_classification/Dockerfile -t akort/training-tabular-classification:1 .

# --- Unsloth backend (NVIDIA) --------------------------------------------------
# Unsloth images of the LLM LoRA templates: the SAME script, with Unsloth on top of
# the template image (training/docker/Dockerfile.unsloth). transformers, peft, trl,
# datasets, bitsandbytes and the torch family stay as in the template image.
# x86 + pytorch base (torch 2.6.0): xformers is installed in its matching version.
# NGC base (torch 2.10, amd64 + arm64/DGX Spark): like NVIDIA's Spark recipe,
# xformers is not installed (the PyPI wheel does not match NGC's torch).
ifeq ($(TRAINING_BASE),ngc)
UNSLOTH_XFORMERS ?=
else
UNSLOTH_XFORMERS ?= xformers==0.0.29.post3
endif
UNSLOTH_ARGS := --build-arg UNSLOTH_XFORMERS=$(UNSLOTH_XFORMERS)

.PHONY: build-training-unsloth
build-training-unsloth: ## Unsloth backend images (NVIDIA; licence note: docs/hardware/nvidia-linux.tr.md §5.7)
	@for image in akort/training-llm-sft-lora:1 akort/training-llm-orpo-lora:1 \
		akort/training-llm-continued-pretrain:1; do \
		docker image inspect $$image >/dev/null 2>&1 || { \
		echo "Build the template images first: make build-training build-training-preference ($$image is missing)"; \
		exit 2; }; done
	docker build $(REVISION_ARG) $(UNSLOTH_ARGS) --build-arg BASE_IMAGE=akort/training-llm-sft-lora:1 -f training/docker/Dockerfile.unsloth -t akort/training-llm-sft-lora-unsloth:1 .
	docker build $(REVISION_ARG) $(UNSLOTH_ARGS) --build-arg BASE_IMAGE=akort/training-llm-orpo-lora:1 -f training/docker/Dockerfile.unsloth -t akort/training-llm-orpo-lora-unsloth:1 .
	docker build $(REVISION_ARG) $(UNSLOTH_ARGS) --build-arg BASE_IMAGE=akort/training-llm-continued-pretrain:1 -f training/docker/Dockerfile.unsloth -t akort/training-llm-continued-pretrain-unsloth:1 .

# build-training-all does NOT INCLUDE the Unsloth images: the unsloth 2026.9.x package
# contains AGPL-3.0-only files (docs/hardware/nvidia-linux.tr.md §5.7, license). An install
# opts in knowingly: `make build-training-unsloth`. Without the image, `auto` picks HF.
.PHONY: build-training-all
build-training-all: ## Build every training image (Unsloth is separate: build-training-unsloth)
build-training-all: build-training build-training-preference build-training-encoder \
	build-training-vision build-training-tabular build-training-audio

.PHONY: build-export
build-export: build-training-base ## Build the export images (including llama.cpp and vLLM)
	docker build $(REVISION_ARG) -f training/export/Dockerfile.merge -t akort/export-merge:1 .
	docker build $(REVISION_ARG) -f training/export/Dockerfile.gguf -t akort/export-gguf:1 .
	docker build $(REVISION_ARG) --build-arg VLLM_BASE_IMAGE=$(VLLM_BASE_IMAGE) \
		-f training/export/Dockerfile.vllm -t akort/export-vllm-check:1 .
	# Same Dockerfile, inference session tag (the layers come from the cache).
	docker build $(REVISION_ARG) --build-arg VLLM_BASE_IMAGE=$(VLLM_BASE_IMAGE) \
		-f training/export/Dockerfile.vllm -t akort/inference-vllm:1 .
	docker build -f training/Dockerfile.base-cpu -t akort/training-base-cpu:1 .
	docker build $(REVISION_ARG) -f training/export/Dockerfile.hfhub -t akort/export-hf-hub:1 .
	docker build $(REVISION_ARG) -f training/rag_index/Dockerfile -t akort/rag-index:1 .

.PHONY: build-inference-trtllm
build-inference-trtllm: ## Optional: TensorRT-LLM inference engine (~25 GB; NGC base on Spark)
	docker build $(REVISION_ARG) --build-arg TRTLLM_BASE_IMAGE=$(TRTLLM_BASE_IMAGE) \
		-f training/inference/Dockerfile.trtllm -t akort/inference-trtllm:1 .

# GGUF session engine (local models, GitHub #4). The CUDA architecture is read from
# this machine's card (nvidia-smi): RTX 4060 = 89, DGX Spark GB10 = 121. For another
# target, pass it by hand: make build-inference-llamacpp CUDA_ARCHITECTURES="89;121"
# The prebuilt image covers Ampere and newer: CUDA_ARCHITECTURES="80;86;89;90;100;120;121".
LLAMACPP_BASE_IMAGE ?= nvcr.io/nvidia/cuda:13.0.1-devel-ubuntu24.04
# Empty = core count; on a low-memory machine: make build-inference-llamacpp LLAMACPP_BUILD_JOBS=4
LLAMACPP_BUILD_JOBS ?=
CUDA_ARCHITECTURES ?= $(shell nvidia-smi --query-gpu=compute_cap --format=csv,noheader 2>/dev/null | head -1 | tr -d '.')

.PHONY: build-inference-llamacpp
build-inference-llamacpp: ## GGUF session engine: llama.cpp llama-server (CUDA; architecture from this machine's card)
	@test -n "$(CUDA_ARCHITECTURES)" || { \
		echo "Could not find the CUDA architecture (no nvidia-smi); for example: CUDA_ARCHITECTURES=89"; exit 2; }
	docker build $(REVISION_ARG) --build-arg LLAMACPP_BASE_IMAGE=$(LLAMACPP_BASE_IMAGE) \
		--build-arg CUDA_ARCHITECTURES="$(CUDA_ARCHITECTURES)" \
		--build-arg BUILD_JOBS=$(LLAMACPP_BUILD_JOBS) \
		-f training/inference/Dockerfile.llamacpp -t akort/inference-llamacpp:1 .

.PHONY: build-training-spark
build-training-spark: ## DGX Spark: build every training+export image on the NGC arm64 base
	@case "$$(uname -m)" in aarch64) ;; *) \
		echo "Run this target on a DGX Spark (aarch64); this machine: $$(uname -m)."; \
		echo "Building the NGC arm64 images under emulation on x86 is not practical."; exit 2;; esac
	$(MAKE) build-training-all build-export TRAINING_BASE=ngc
	@docker image inspect --format '{{.RepoTags}} {{.Architecture}}' \
		$$(docker images --format '{{.Repository}}:{{.Tag}}' 'akort/*') | sort

# --- Quality ----------------------------------------------------------------
# The quality gate is a single list: `make ci` is the same set of checks that
# .github/workflows/ci.yml runs; the workflow calls these targets as well
# (backend/tests/test_quality_gates.py checks that they match). There used to be two
# separate lists that drifted apart: `make check` did not run the metrics sync, OpenAPI,
# compose or the frontend build, and the ruff scopes differed.
#
# BIN: tool directory. Locally the backend virtual environment; empty when the tools
# are on PATH (`make ci-backend BIN=`, which is how the workflow calls it).
# NPM: overridden with a container on a machine without Node (README > Gelistirme).
BIN ?= $(CURDIR)/$(BACKEND)/.venv/bin/
NPM ?= npm
VITEST_ARGS ?=
# The same scope is used in scripts/git-hooks/pre-commit.
RUFF_LINT_PATHS := backend training scripts agent
RUFF_FORMAT_PATHS := backend/app backend/tests backend/tests_live training scripts agent

# Order: static checks first (lint, unused code, EOL, OpenAPI,
# compose), then tests. The tests start through a sub-make so that `make -j` cannot
# break this order either.
.PHONY: ci
ci: ci-static ci-tests ## Full gate before a push (same checks as CI): static first, then tests

.PHONY: ci-static
ci-static: static-backend static-frontend eol-check compose-check ## Before tests: lint, dead code, EOL, OpenAPI, compose

.PHONY: ci-tests
ci-tests: ci-static ## Tests (with coverage thresholds) + frontend build; run ci-static first
	@$(MAKE) --no-print-directory test-backend test-frontend build-frontend

.PHONY: static-backend
static-backend: lint-backend deadcode-backend openapi-check ## Backend static checks

.PHONY: static-frontend
static-frontend: lint-frontend deadcode-frontend ## Frontend static checks

.PHONY: ci-backend
ci-backend: static-backend ## Backend gate: static checks, then tests (with coverage threshold)
	@$(MAKE) --no-print-directory test-backend

.PHONY: ci-frontend
ci-frontend: static-frontend ## Frontend gate: static checks, then tests (with coverage threshold) + build
	@$(MAKE) --no-print-directory test-frontend build-frontend

.PHONY: deadcode-backend
deadcode-backend: ## Unused Python functions/classes/methods (vulture; allowlist in scripts/deadcode.py)
	$(BIN)python scripts/deadcode.py

.PHONY: deadcode-frontend
deadcode-frontend: ## Unused frontend files/exports/dependencies (knip)
	cd $(FRONTEND) && $(NPM) run deadcode

.PHONY: eol-check
eol-check: ## End-of-life runtimes/images and deprecated npm packages (scripts/check_eol.py)
	python3 scripts/check_eol.py

.PHONY: check
check: ci ## Same as `make ci` (old name)

.PHONY: hooks
hooks: ## Enable the Git pre-commit hook (fast ruff + prettier; full gate is make ci)
	@if git rev-parse --git-dir >/dev/null 2>&1; then \
		git config core.hooksPath scripts/git-hooks && \
		echo "pre-commit on: scripts/git-hooks/pre-commit (to turn it off: git config --unset core.hooksPath)"; \
	else \
		echo "not a git repository: the pre-commit hook was not installed"; \
	fi

.PHONY: lint
lint: lint-backend lint-frontend ## Run every lint check

.PHONY: lint-backend
lint-backend: ## Ruff + format + metrics copy sync + mypy
	$(BIN)ruff check $(RUFF_LINT_PATHS)
	$(BIN)ruff format --check $(RUFF_FORMAT_PATHS)
	$(BIN)python scripts/sync_metrics.py --check
	cd $(BACKEND) && $(BIN)mypy app

.PHONY: lint-frontend
lint-frontend: ## ESLint + prettier + tsc
	cd $(FRONTEND) && $(NPM) run lint
	cd $(FRONTEND) && $(NPM) run format:check
	cd $(FRONTEND) && $(NPM) run typecheck

.PHONY: format
format: ## Format the code
	$(BIN)ruff check --fix $(RUFF_LINT_PATHS)
	$(BIN)ruff format $(RUFF_FORMAT_PATHS)
	cd $(FRONTEND) && $(NPM) run format

.PHONY: test
test: test-backend test-frontend ## Run every test (with coverage thresholds)

.PHONY: test-backend
test-backend: ## Backend tests: real services via testcontainers; threshold in pyproject.toml
	cd $(BACKEND) && $(BIN)python -m pytest -q -rs --cov=app --cov-report=term-missing

# --- Image scan and SBOM ------------------------------------------------------
# The Trivy image is pinned by digest: the trivy 0.69.4 and aquasecurity/trivy-action
# tags were compromised in March 2026 (CVE-2026-33634); a tag alone cannot
# be trusted. Training images are large (10+ GB); add them if wanted:
#   make scan-images SCAN_IMAGES="akort/api:1 akort/training-llm-sft-lora:1"
TRIVY_IMAGE ?= aquasec/trivy:0.74.0@sha256:62b1e65e8869bc4b4c6aa4fa2b21595256c7c2f6018a9d9ad61caf87187c1969
SCAN_IMAGES ?= akort/api:1 akort/web:1
SBOM_DIR ?= sbom
TRIVY := docker run --rm --memory 2g --memory-swap 2g \
	-v /var/run/docker.sock:/var/run/docker.sock:ro -v akort_trivy_cache:/root/.cache \
	$(TRIVY_IMAGE)

.PHONY: scan-images
scan-images: ## Image scan (Trivy; fails on fixable CRITICAL) and CycloneDX SBOM -> sbom/
	@mkdir -p $(SBOM_DIR)
	@for image in $(SCAN_IMAGES); do \
		name="$$(echo "$$image" | tr '/:' '--')"; \
		echo "== $$image (commit: $$(docker inspect -f '{{ index .Config.Labels "org.opencontainers.image.revision" }}' "$$image"))"; \
		$(TRIVY) image --quiet --format cyclonedx "$$image" > "$(SBOM_DIR)/$$name.cdx.json" || exit 1; \
		$(TRIVY) image --quiet --severity CRITICAL --ignore-unfixed --exit-code 1 "$$image" || exit 1; \
	done
	@echo "SBOMs: $(SBOM_DIR)/"

.PHONY: spark-check
spark-check: ## Check new features on an install (container smoke first on NVIDIA); docs/hardware/dgx-spark.tr.md §8 E
	@if command -v nvidia-smi >/dev/null 2>&1; then \
		$(MAKE) smoke-train-docker; \
	else \
		echo "No NVIDIA GPU: container smoke test skipped (on a Mac, training runs on the host)"; \
	fi
	cd $(BACKEND) && .venv/bin/python -m pytest tests_live/test_live_new_features.py -q

# Endpoint coverage: which API endpoint was called in which test layer (scripts/api_coverage.py).
# To count the live tests too, first: AKORT_API_HITS=$(abspath $(API_HITS)) make test-live
API_HITS ?= .api-hits.json

.PHONY: api-coverage
api-coverage: ## Run the backend tests and list API routes that are never called
	cd $(BACKEND) && AKORT_API_HITS=$(abspath $(API_HITS)) .venv/bin/python -m pytest -q -p no:cacheprovider
	$(PY) scripts/api_coverage.py $(API_HITS) --json $(API_HITS:.json=.report.json)

.PHONY: test-live
test-live: ## End-to-end tests against a running stack (real training; skipped without a stack)
	cd $(BACKEND) && .venv/bin/python -m pytest tests_live -q

.PHONY: test-unit
test-unit: ## Unit tests only (no Docker; no coverage threshold)
	cd $(BACKEND) && $(BIN)python -m pytest -q -m "not integration"

.PHONY: test-frontend
test-frontend: ## Frontend tests; coverage threshold in vitest.config.ts
	cd $(FRONTEND) && $(NPM) run test:coverage -- $(VITEST_ARGS)

.PHONY: build-frontend
build-frontend: ## Frontend production build (tsc + vite)
	cd $(FRONTEND) && $(NPM) run build

# --- Documentation ----------------------------------------------------------

.PHONY: docs-assets
docs-assets: ## API docs assets (Swagger UI, ReDoc) for development; the image downloads its own
	sh scripts/fetch_docs_assets.sh backend/app/static/docs

.PHONY: openapi
openapi: ## Write the OpenAPI schema to docs/api
	cd $(BACKEND) && $(BIN)python -m app.cli export-openapi ../docs/api/openapi.json

.PHONY: openapi-check
openapi-check: ## Is the OpenAPI snapshot in the repo the same as the live schema?
	cd $(BACKEND) && $(BIN)python -m app.cli export-openapi ../docs/api/openapi.json --check

# Documentation website (Astro Starlight, Node 22.23.4+), built from docs/ and the in-app
# guide; .github/workflows/docs-site.yml publishes it to GitHub Pages. Dependencies are
# reinstalled only when docs-site/package-lock.json changes.
DOCS_SITE := docs-site

$(DOCS_SITE)/node_modules/.package-lock.json: $(DOCS_SITE)/package-lock.json
	cd $(DOCS_SITE) && $(NPM) ci

.PHONY: docs-site
docs-site: $(DOCS_SITE)/node_modules/.package-lock.json ## Build the docs website into docs-site/dist (tests, link check, search index)
	cd $(DOCS_SITE) && $(NPM) test && $(NPM) run build && $(NPM) run check

.PHONY: docs-site-dev
docs-site-dev: $(DOCS_SITE)/node_modules/.package-lock.json ## Docs website with live reload: http://localhost:4321/akort/ (search: make docs-site, then npm run preview)
	cd $(DOCS_SITE) && $(NPM) run dev

.PHONY: demo-data
demo-data: ## Generate the demo datasets
	python3 scripts/generate_demo_datasets.py

.PHONY: demo-audio
demo-audio: ## Regenerate the demo audio (needs espeak-ng and ffmpeg)
	@echo "The generated WAV files are committed; run this only to change them."
	python3 scripts/generate_demo_audio.py

.PHONY: fixtures
fixtures: demo-data ## Record the mock runner fixtures again from real training
	$(PY) scripts/record_mock_fixture.py

.PHONY: sync-metrics
sync-metrics: ## Sync the metric modules (computation + meaning/direction) into training/common
	python3 scripts/sync_metrics.py
