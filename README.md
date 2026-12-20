<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="docs/assets/logo-lockup-white.svg">
    <img src="docs/assets/logo-lockup.svg" alt="Akort" height="72">
  </picture>
</p>

<p align="center">
  <strong>Train, evaluate and ship your own AI models on your own hardware, as a team.</strong>
</p>

<p align="center">
  <a href="https://github.com/Yaman-yagiz/akort/actions/workflows/ci.yml?query=branch%3Amain"><img alt="CI" src="https://github.com/Yaman-yagiz/akort/actions/workflows/ci.yml/badge.svg?branch=main"></a>
  <a href="https://github.com/Yaman-yagiz/akort/releases"><img alt="Release" src="https://img.shields.io/github/v/release/Yaman-yagiz/akort?label=release&color=f2892f"></a>
  <a href="LICENSE"><img alt="License: Apache-2.0" src="https://img.shields.io/badge/license-Apache--2.0-blue"></a>
  <img alt="Python 3.11" src="https://img.shields.io/badge/python-3.11-3776ab">
  <img alt="Docker Compose" src="https://img.shields.io/badge/runs%20on-Docker%20Compose-2496ed">
  <img alt="Interface: English and Turkish" src="https://img.shields.io/badge/UI-English%20%C2%B7%20T%C3%BCrk%C3%A7e-555">
</p>

<p align="center">
  <a href="https://yaman-yagiz.github.io/akort/demo/">Live demo</a> ·
  <a href="https://yaman-yagiz.github.io/akort/">Documentation</a> ·
  <a href="#quick-start">Quick start</a> ·
  <a href="docs/install.md">Install guide</a> ·
  <a href="docs/architecture.md">Architecture</a> ·
  <a href="docs/security.md">Security</a> ·
  <a href="README.tr.md">Türkçe</a>
</p>

<p align="center">
  <img src="docs/assets/screenshots/en/run-detail.webp" alt="A finished training run in Akort: pipeline stages, step count, loss, peak GPU memory and the train/eval loss curves" width="900">
</p>

Akort is a self-hosted web platform that takes a small or mid-sized model from a raw
dataset to a model you can download, serve or publish. Datasets and labeling, training,
hyperparameter sweeps, evaluation, a model registry, exports, test inference sessions and
retrieval (RAG) evaluation live in one place. It runs on one machine (a Linux server or
workstation with one or more NVIDIA GPUs, an NVIDIA DGX Spark or an Apple Silicon Mac),
and several people use it at the same time from their browsers.

**Try it without installing:** the [browser demo](https://yaman-yagiz.github.io/akort/demo/) is the real interface on
recorded data, with a guided tour through each part. Nothing runs there; to train a model,
install Akort ([Quick start](#quick-start)).

*Akort* is Turkish for tuning an instrument. Fine-tuning a model is the same craft.

## Who it is for

Akort is for people who want to train and use their own models on hardware they control:
a researcher with one workstation, a small team sharing a GPU server, a university lab, a
company that cannot send its data to a cloud API. You do not write a training loop. You
choose a task template, pick a dataset version and fill in a form, and the platform checks
that form against the machine before anything runs.

If you need training spread across several GPUs or machines, or a single-user desktop app,
read [When to use something else](#when-to-use-something-else) first.

## Why Akort

- A team shares one GPU machine without sharing passwords or getting in each other's way.
  There are accounts, roles per project, an audit log, MFA, OIDC single sign-on and scoped
  API tokens.
- Training is always real. Every number comes from a real run; nothing is simulated, or
  estimated and then shown as measured. Without a GPU, a demo mode that is clearly
  labelled as one replays a recorded run.
- It tells you before a job fails. A memory preflight checks every form against the
  machine and refuses a job that cannot fit, with a concrete fix ("switch to 4-bit",
  "max_seq_length 512"). A job that still runs out of memory is retried once with half the
  batch size.
- It measures the hardware instead of guessing. A host agent reads the real CPU, RAM, disk
  and GPUs, and the capacity calculator answers "can I train this model here?" for 24
  hardware profiles.
- Runs are reproducible by default. Every run keeps its dataset version, configuration,
  code revision, environment fingerprint and container image, and a reproduction pack
  rebuilds it.
- Outputs do not claim more than is known. The model card of an unevaluated model has no
  metric table, and a license nobody stated is not made up. GGUF exports can carry an
  importance matrix and a per-file quality measurement against the original weights.

## Screenshots

| | |
|:---:|:---:|
| <img src="docs/assets/screenshots/en/datasets.webp" alt="A dataset version with a near-duplicate warning, content hash, license and the train/validation/test split" width="440"> | <img src="docs/assets/screenshots/en/new-run.webp" alt="The new training run form with task templates and the summary and preflight panel" width="440"> |
| **Datasets**: versions, leakage checks, splits and datasheets | **New run**: task templates, presets and the memory preflight |
| <img src="docs/assets/screenshots/en/registry.webp" alt="A model version with its primary metric, lineage from dataset to export and the promotion checklist" width="440"> | <img src="docs/assets/screenshots/en/hardware.webp" alt="The capacity calculator estimating training and inference memory for Qwen3 8B on an RTX 4090" width="440"> |
| **Registry**: lineage, promotion checklist, model cards | **Hardware**: will this model fit, for training and for inference? |

## Quick start

The demo profile needs no GPU and is the quickest way to look around. You need Docker
Engine 26+ (Docker Desktop on macOS) with Compose v2 and about 20 GB of free disk; real
training on NVIDIA needs about 45 GB more for the CUDA job images.

```bash
git clone https://github.com/Yaman-yagiz/akort.git
cd akort
git checkout "$(git describe --tags --abbrev=0)"   # the latest release: prebuilt images
./run.sh --demo      # any machine, no GPU: try the interface with a recorded run
```

Open <http://localhost:8080> and sign in as `admin@example.com`. The first start generates
every secret and the first administrator password, prints the password once and keeps it
in `.env` as `SEED_ADMIN_PASSWORD`. Then open **Guide** in the top bar: its first chapter
walks you from a small dataset to a trained and evaluated model.

For real training, start the profile of your machine:

```bash
./run.sh --nvidia    # Linux + NVIDIA GPU(s)
./run.sh --spark     # NVIDIA DGX Spark, serving the office network over HTTPS
./run.sh --mac       # Apple Silicon: services in Docker, training on the host (MPS)
```

Each release publishes its images for x86_64 and arm64 to the GitHub Container Registry.
`./run.sh` pulls the images of the release you checked out instead of building them; on
NVIDIA and DGX Spark that includes the training, export and inference images, about
20–26 GB the first time. It builds them on the machine when you ask for it
(`./run.sh --build`, for air-gapped installs), when you are on a commit between releases,
or when a pull fails.

Running `./run.sh` again upgrades an install in place: it gets the new images, applies
database migrations and waits until every service is healthy. The
[install guide](docs/install.md) covers drivers, the
[prebuilt images](docs/install.md#prebuilt-images), TLS, backups and upgrades for each
profile.

## Features

- Datasets: upload, or import from Hugging Face and Kaggle; validation, versioning,
  train/validation/test splits, datasheets and a tokenization preview.
- Labeling: labeling projects for text classification and transcript correction, and
  human scores that check the LLM judge.
- Training: 11 templates. LLM SFT (LoRA/QLoRA), preference tuning (ORPO/DPO/KTO),
  continued pretraining, text classification, NER, embeddings, cross-encoder reranking,
  image classification, Whisper ASR, audio classification and tabular (LightGBM/XGBoost).
  On NVIDIA, Unsloth is available as an optional backend.
- Sweeps: grid and seeded random search within a trial budget.
- Evaluation: gold sets, task metrics with confidence intervals, an LLM-as-a-judge that is
  checked against human scores, and run comparison.
- Registry: model versions, stages, two-person approvals, model cards and lineage.
- Exports: LoRA adapter, merged safetensors, GGUF (with an importance matrix and a quality
  measurement), an Ollama Modelfile, vLLM-ready weights, a self-contained bundle, and
  publishing to the Hugging Face Hub behind explicit checks. Open base models can be
  quantized to GGUF without training.
- Inference: time-limited test sessions with vLLM, TensorRT-LLM or llama.cpp
  (transformers on a Mac), an OpenAI-compatible endpoint and capacity benchmarks.
- RAG: corpora, pgvector indexes, query sets, recall/MRR/nDCG, and a comparison of the
  base model with the fine-tuned one.
- Operations: backups with restore drills, Prometheus and Grafana, TLS for office networks
  and encryption at rest.

The interface and the built-in guide are available in English and Turkish.

## Supported hardware

Akort is not built for one particular card. It measures the machine it runs on (CPU, RAM,
disk and every NVIDIA GPU) and sizes each job for it.

| Machine | Profile | Training runs in |
|---|---|---|
| Linux (x86_64) with one or more NVIDIA GPUs, Ampere or newer (RTX 30xx, 40xx, 50xx and data-center cards) | `nvidia` | Containers. Each job uses one card; with several cards a job goes to the emptiest card it fits on |
| NVIDIA DGX Spark (arm64, unified memory) | `spark` | Containers sharing one memory pool, several jobs side by side within a memory budget |
| Apple Silicon Mac (M-series) | `mac` | Host processes with MPS. No 4-bit QLoRA: bitsandbytes needs CUDA |
| Any machine without a GPU | `demo` | Nothing: a recorded run is replayed |

How large a model you can train depends on GPU memory. Before a job is queued, the memory
preflight shows green, yellow or red for this machine, and the capacity calculator answers
the same question for other hardware. As a reference point, the 8 GB reference card
(RTX 4060) fits QLoRA for 0.5–3B models comfortably and for 7–8B models at short sequence
lengths, as well as classifiers, NER, rerankers, Whisper small/medium and ViT-Base. Larger
cards and unified memory take larger models and longer sequences. One job is not split
across several cards; for multi-GPU or multi-node training see
[When to use something else](#when-to-use-something-else).

Before release, the test suite and the live end-to-end tests ran on three machines: an
x86_64 Linux workstation with an RTX 4060 (8 GB), an NVIDIA DGX Spark and an Apple Silicon
Mac. [Test environments](docs/test-environments.md) describes them; every measured number
in the documentation comes from one of them, and the text says which. Driver and CUDA base
image choices per GPU generation are in the [install guide](docs/install.md).

## How it works

```
 Browser ──► nginx ──► FastAPI (API) ──► PostgreSQL + pgvector
                          │                    Valkey (job queues)
                          │                    MinIO (S3: datasets, checkpoints, exports)
                          ▼
                 arq workers (GPU queue, CPU queue)
                          │
                          ▼
     Job containers from versioned templates (training, evaluation, export, RAG,
     inference), or host processes on macOS
```

- The API never runs training and never executes a command it receives. Jobs start only
  from templates versioned in this repository.
- Job containers run with dropped capabilities, no new privileges, a read-only root file
  system and short-lived storage credentials scoped to their own job.
- Secrets (Hugging Face tokens, storage keys) are encrypted at rest and never returned by
  the API.
- Every schema change is an Alembic migration, and every action that matters lands in the
  audit log.

See [docs/architecture.md](docs/architecture.md), [docs/security.md](docs/security.md) and
the [architecture decision records](docs/ADR/).

## When to use something else

Akort is built for a team that shares one machine. If you need multi-GPU or multi-node
distributed training, a code-first library such as
[LLaMA-Factory](https://github.com/hiyouga/LLaMA-Factory) or
[Axolotl](https://github.com/axolotl-ai-cloud/axolotl) fits better. If you want a
single-user desktop app for quick local fine-tuning and chat,
[Unsloth](https://github.com/unslothai/unsloth) is a good choice; Akort can use Unsloth as a
training backend.

## Documentation

- [Documentation website](https://yaman-yagiz.github.io/akort/): everything below and the
  guide in one place, with search, in English and Turkish
- [Install guide](docs/install.md): profiles, GPU setup, TLS, data on another disk, upgrades
- [Architecture](docs/architecture.md) and [decision records](docs/ADR/)
- [Security model and known limits](docs/security.md)
- [Backups and restore drills](docs/backup.md)
- [Operations runbook](docs/operations.md)
- The in-app guide (**Guide** in the top bar, English and Turkish) explains every screen

## Getting help

- Start with the in-app guide. Its last chapter, FAQ and troubleshooting, explains the
  common error messages and what to do about them.
- Ask questions and report bugs in the
  [issue tracker](https://github.com/Yaman-yagiz/akort/issues). The bug report form asks
  for the version, the install profile, the machine and the logs.
- Report security problems privately, as described in [SECURITY.md](SECURITY.md), not in a
  public issue.

The [code of conduct](CODE_OF_CONDUCT.md) applies in issues, pull requests and every other
project space.

## Project status

Akort 1.0 is the first public release; the [changelog](CHANGELOG.md) lists what each
version brings. Akort was developed and used on real workloads before it was open-sourced.
Some interfaces may still change between minor versions.

## Contributing

Bug reports, ideas, documentation fixes and pull requests are welcome.
[CONTRIBUTING.md](CONTRIBUTING.md) covers the development setup, the checks that must pass
and the few ground rules (for example: no simulated training, every schema change is an
Alembic migration). Documentation follows the [writing style](docs/writing-style.md) guide.

## Acknowledgements

Akort builds on open-source work, among others: FastAPI, SQLAlchemy and Alembic,
PostgreSQL and pgvector, Valkey, MinIO, React and Vite, PyTorch, Hugging Face Transformers,
PEFT, TRL and Datasets, Unsloth, llama.cpp, vLLM and TensorRT-LLM. Each component keeps its
own license; see [NOTICE](NOTICE).

## License

Akort is licensed under the [Apache License 2.0](LICENSE). Copyright 2026 Yağız Yaman.
