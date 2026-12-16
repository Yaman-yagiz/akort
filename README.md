# Akort

**Train, evaluate and ship your own AI models on one machine — as a team.**

Akort is a self-hosted web platform for the whole life of a small or mid-sized model:
datasets, labeling, training, hyperparameter sweeps, evaluation, a model registry,
exports, test inference sessions and retrieval (RAG) evaluation. It runs on one machine —
a Linux server or workstation with one or more NVIDIA GPUs, an NVIDIA DGX Spark or an Apple
Silicon Mac — and several people can use it at once from their browsers.

*Akort* is Turkish for tuning an instrument. Fine-tuning a model is the same craft.

[Türkçe README](README.tr.md) · [Install](docs/install.md) · [Architecture](docs/architecture.md) · [Security](docs/security.md) · [Contributing](CONTRIBUTING.md)

---

## Why Akort

- **One machine, many people.** Accounts, roles per project, an audit log, MFA and API
  tokens. A team shares one GPU machine without sharing passwords or stepping on each
  other's jobs.
- **Real training only.** Every metric comes from a real training run. Nothing is
  simulated or estimated and shown as measured. Without a GPU, a clearly labelled demo
  mode replays a recorded run.
- **It tells you before it fails.** A memory preflight estimates VRAM for every form
  change and refuses a job that cannot fit, with a concrete suggestion ("switch to
  4-bit", "max_seq_length 512"). If a job still runs out of memory, it is retried once
  with half the batch size.
- **Measured hardware, not guessed.** A host agent reads the real CPU, RAM, disk and GPU.
  The capacity calculator answers "can I train this model on this machine?" for any of
  23 hardware profiles.
- **Reproducible by default.** Every run keeps its dataset version, config, code
  revision, environment fingerprint and container image. A reproduction pack rebuilds it.
- **Honest model cards.** Model cards in Hugging Face format: no metric table for an
  unevaluated model, and no license is invented.

## What it does

| Area | What you get |
|---|---|
| **Datasets** | Upload or import from Hugging Face and Kaggle, validation, versioning, train/val/test splits, datasheets, tokenization preview |
| **Labeling** | Labeling projects for text classification and transcript correction, plus human scores that check the LLM judge |
| **Training** | 11 templates: LLM SFT (LoRA/QLoRA), preference tuning (ORPO/DPO/KTO), continued pretraining, text classification, NER, embedding, cross-encoder reranking, image classification, Whisper ASR, audio classification, tabular (LightGBM/XGBoost). Optional Unsloth backend on NVIDIA |
| **Sweeps** | Grid and seeded random search within a trial budget |
| **Evaluation** | Gold sets, task metrics with confidence intervals, LLM-as-a-judge checked against human scores, run comparison |
| **Registry** | Model versions, stages, approvals, model cards, lineage |
| **Exports** | Adapter, merged safetensors, GGUF, Ollama Modelfile, vLLM-ready, a self-contained bundle, and publishing to the Hugging Face Hub behind explicit checks |
| **Inference** | Time-limited test sessions with vLLM, TensorRT-LLM or llama.cpp (transformers on Mac), an OpenAI-compatible endpoint, capacity benchmarks |
| **RAG** | Corpora, indexes in pgvector, query sets, recall/MRR/nDCG, baseline vs fine-tuned comparison |
| **Operations** | Backups with restore drills, Prometheus and Grafana, TLS for office networks, OIDC single sign-on |

The interface is available in English and Turkish.

## Quick start

You need Docker 26+ (Docker Desktop on macOS) with Compose v2 and about 20 GB of free disk (add 40 GB for the
CUDA training images).

```bash
git clone https://github.com/Yaman-yagiz/akort.git
cd akort
./run.sh --demo      # any machine, no GPU: try the interface with a recorded run
```

Open <http://localhost:8080>. The first run creates every secret and the first admin
password at random; it prints the password once and keeps it in `.env` as
`SEED_ADMIN_PASSWORD`. The admin account is `admin@example.com`.

For real training, pick the profile of your machine:

```bash
./run.sh --nvidia    # Linux + NVIDIA GPU (needs the training images, see below)
./run.sh --spark     # NVIDIA DGX Spark, serving the office network over HTTPS
./run.sh --mac       # Apple Silicon: services in Docker, training on the host (MPS)
```

The [install guide](docs/install.md) walks through each profile: drivers, building the
training images, host workers on macOS, TLS, backups and upgrades.

## Hardware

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
the question for other hardware too. As a reference point, an 8 GB card fits QLoRA for
0.5–3B models comfortably and 7–8B at short sequence lengths, plus classifiers, NER,
rerankers, Whisper small/medium and ViT-Base; larger cards and unified memory take larger
models and longer sequences. One job cannot be split across several cards; for multi-GPU
or multi-node training see [When to use something else](#when-to-use-something-else).

Before release, the test suite and live end-to-end tests ran on an x86_64 Linux machine with
an RTX 4060 (8 GB), an NVIDIA DGX Spark and an Apple Silicon Mac. Driver and CUDA base
image choices per GPU generation are in the [install guide](docs/install.md).

## Architecture

```
 Browser ──► nginx ──► FastAPI (API) ──► PostgreSQL + pgvector
                          │                    Valkey (job queues)
                          │                    MinIO (S3: datasets, checkpoints, exports)
                          ▼
                 arq workers (GPU queue, CPU queue)
                          │
                          ▼
     Job containers from versioned templates (training, evaluation, export, RAG,
     inference) — or host processes on macOS
```

The API never runs training and never executes a command it receives. Jobs start only
from templates versioned in this repository, inside containers with dropped
capabilities, a read-only root filesystem and scoped, short-lived storage credentials.
See [docs/architecture.md](docs/architecture.md) and the
[architecture decision records](docs/ADR/).

## When to use something else

Akort is built for a small team that shares one machine. If you need multi-GPU or
multi-node distributed training, a code-first library such as
[LLaMA-Factory](https://github.com/hiyouga/LLaMA-Factory) or
[Axolotl](https://github.com/axolotl-ai-cloud/axolotl) fits better. If you want a
single-user desktop app for quick local fine-tuning and chat,
[Unsloth](https://github.com/unslothai/unsloth) is a good choice. Akort can use
Unsloth as a training backend.

## Documentation

- [Install guide](docs/install.md) — profiles, GPU setup, TLS, data on another disk, upgrades
- [Architecture](docs/architecture.md) and [decision records](docs/ADR/)
- [Security model and known limits](docs/security.md)
- [Backups and restore drills](docs/backup.md)
- [Operations runbook](docs/operations.md)
- The in-app guide (**Guide** in the top bar, English and Turkish) explains every screen

## Contributing

Bug reports, ideas and pull requests are welcome. Read [CONTRIBUTING.md](CONTRIBUTING.md)
for the development setup, the tests that must pass, and the few ground rules (for
example: no simulated training, every schema change is an Alembic migration). For
security issues, follow [SECURITY.md](SECURITY.md) instead of opening a public issue.

## License

Akort is licensed under the [Apache License 2.0](LICENSE). Copyright 2026 Yağız Yaman.
Optional components run in their own containers under their own licenses; see
[NOTICE](NOTICE).
