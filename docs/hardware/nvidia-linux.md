# Arch Linux + NVIDIA GPU — Install and First Run Guide

[Türkçe](nvidia-linux.tr.md)

> This guide was written on an RTX 4060 (8 GB) and the sample output comes from
> that machine. The platform is not tied to a particular card; the hardware is
> measured and the capacity estimate is made for your card.

> This guide takes the project from a **clean** Arch Linux machine up to
> verifying the Phase 3 acceptance criteria. Every place that differs from the
> macOS install is marked.
>
> Why it matters: on this machine (macOS) everything was verified through the
> **`local-process`** path. The **`local-docker`** path that Arch will use — the
> real container contract — has not run yet. This guide is there to prove it.
>
> **2026-09-26 update:** the Arch/DGX Spark review found five blockers that
> would hit before the first training run, and all of them are fixed in this
> release (code + unit tests; not yet run on a real NVIDIA machine): MinIO
> images could no longer be pulled (§2.3), the worker could not reach the
> Docker socket (§2.2), the training container saw an empty job directory and
> the model cache was not writable (§3.1), and HF Hub export and RAG indexing
> were outside the allowlist. `make smoke-train-docker` was added to test the
> container path end to end (§4).
> For NVIDIA DGX Spark, see also: [dgx-spark.md](dgx-spark.md).

---

## 0. First understand this difference

| | macOS (today) | Arch (target) |
|---|---|---|
| Provider | `local-process` | **`local-docker`** |
| Where training runs | Host process | **Inside a container** |
| Worker | On the host (`make worker-host`) | **In a container** (compose starts it) |
| Quantization | ❌ no bitsandbytes | ✅ 4-bit / 8-bit works |
| GGUF | You install llama.cpp | **Ships inside the image** |
| vLLM export | ❌ | ✅ |

This means "same project, different path". On Arch you will **not use**
`make worker-host`.

---

## 1. Hardware and driver

```bash
sudo pacman -S --needed nvidia-open nvidia-utils nvidia-container-toolkit \
                        docker docker-compose git base-devel

sudo nvidia-ctk runtime configure --runtime=docker
sudo systemctl enable --now docker
sudo usermod -aG docker "$USER"     # log out and back in
```

> On Arch, with the 590 driver the `nvidia` package was replaced by
> **`nvidia-open`** (open kernel modules, Turing and later). For Pascal and
> older cards use the AUR: `nvidia-580xx-dkms`. The `pacman -S nvidia` in older
> guides no longer applies.
>
> `nvidia-container-toolkit` is **not in the AUR**; it is in the official
> `extra` repository.
>
> **Reboot** after installing the driver. Otherwise containers fail with
> `Failed to initialize NVML: Driver/library version mismatch`.
>
> Docker Engine must be **26 or later** (API ≥ 1.45): the job directory is
> mounted into the training container as a volume subdirectory (§3.1). Check
> with `docker version`; if it is older, use `AKORT_DATA_DIR` (host directory
> mode) in `.env`.

### RTX 50xx (Blackwell, sm_120) cards

The default training base `pytorch/pytorch:2.6.0-cuda12.4` is for Ampere/Ada
(RTX 30xx/40xx); it has no Blackwell kernels and fails on RTX 50xx with
`no kernel image is available`. On RTX 50xx build the images **on the NGC
base** (CUDA 13.1, PyTorch 2.10; linux/amd64 + linux/arm64, the same base as
DGX Spark):

```bash
make build-training-all build-export TRAINING_BASE=ngc
```

The NGC base needs driver ≥ 580 (`nvidia-open` 590+ meets this).

### ✅ Check 1 — the GPU is visible from a container

```bash
nvidia-smi                                   # must work on the host
docker run --rm --gpus all nvidia/cuda:12.4.1-base-ubuntu22.04 nvidia-smi
```

**Do not continue until the second one works.** Every later step depends on it.

---

## 2. Clone and configure the project

```bash
git clone https://github.com/Yaman-yagiz/akort.git
cd akort
./scripts/init_env.sh --profile nvidia            # this machine only
./scripts/init_env.sh --profile nvidia --lan      # or open to the office network (second server)
```

The install profile writes `.env` ([install.md](../install.md)); `./run.sh --nvidia`
does the same on its first run:

- `AKORT_PROFILE=nvidia`, `COMPUTE_PROVIDER=local-docker` and, on Linux,
  `DOCKER_GID` (§2.2).
- `SECRET_KEY`, the Postgres/MinIO/Grafana passwords and the first admin
  password are **random**; the admin password is printed once.
- With `--lan` the web and S3 API are opened to the office network,
  `S3_PUBLIC_ENDPOINT` is set to the server name and `ENVIRONMENT=prod` is set
  (it does not start with a default secret).

You do not need to change anything by hand. Optional settings:

```ini
# Leave empty: the hardware is measured. The value below is only an example.
GPU_NAME=""
GPU_VRAM_TOTAL_MB=8188
# Persistent data on a separate disk (the layer is added automatically)
AKORT_DATA_DIR=/srv/akort
```

`TRAINING_PYTHON`, `LLAMA_CPP_DIR` and `LLAMA_QUANTIZE` must stay empty: they
are for the host path on the Mac; on Arch, llama.cpp ships inside the export
image.

> If `SECRET_KEY` changes later, **stored tokens cannot be decrypted** and must
> be entered again. The script never touches the secrets of an existing `.env`.

### 2.2 Docker access: socket proxy

The workers (`worker-gpu`, `worker-cpu`) start training/export containers
through Docker, but they do not see the socket: they connect to Docker through
the `docker-proxy` service (`DOCKER_HOST=tcp://docker-proxy:2375`, internal
`akort_docker_api` network). The socket is mounted only in the proxy, read-only;
the proxy opens only the container, image, network, volume, info, version and
ping sections (exec, build, swarm, system return 403). (Before 2026-10-08 the
workers mounted the socket directly and were added to the socket's group with
`DOCKER_GID`; `DOCKER_GID` is now only for a worker running on the host.)

If the worker cannot reach Docker at startup, it logs
`worker.docker_unreachable` with the cause and the fix — you see it without
waiting for the first training run.

### 2.3 MinIO image

In 2025-10 MinIO moved to source-only distribution; the `quay.io/minio/*` and
`minio/*` images can no longer be pulled anonymously (401). Instead, compose
pins Pigsty's community fork (`pgsty/minio`) by **tag + digest**: the same
MinIO code base and data format (existing data is read as is), linux/amd64 +
linux/arm64. For a company mirror or your own build, override it with
`MINIO_IMAGE=` in `.env`. Backup/restore no longer depends on the `mc` image
(it uses boto3 in the API image, see `docs/backup.md`). In the long term,
S3-compatible alternatives (SeaweedFS, Garage, RustFS) can be considered: the
platform uses only the S3 API (boto3 + endpoint).

### 2.4 S3 identity and network egress of job containers

**S3 identity (`S3_CREDENTIAL_MODE`, default `scoped`).** Training,
evaluation, export and RAG containers no longer get the MinIO **root**
identity. For each job the worker uses MinIO STS `AssumeRole` to get a
time-limited identity that is authorised **only for that job's prefixes**
(`AWS_ACCESS_KEY_ID`, `AWS_SECRET_ACCESS_KEY`, `AWS_SESSION_TOKEN`):

| Job | Writes | Reads |
|---|---|---|
| Training | `artifacts/runs/<run>/` | resume / starting checkpoint; for audio templates `cache/audio-features/<content hash>/` |
| Evaluation | `artifacts/evaluations/<id>/` | the checkpoint being measured |
| Export | `exports/exports/<version>/<target>/<job>/` | source checkpoint; for HF Hub, the source export |
| RAG | `artifacts/rag/<job>/` (log) | — |

Another run's data, listing the whole bucket, the `datasets` bucket and
deletes are **refused**. If no identity can be obtained from STS, the job
**does not start** (`failed` / `infrastructure`, the cause is in the message);
it never silently falls back to root. The identity lifetime is
`SCOPED_CREDENTIALS_TTL_HOURS` (default 72 hours) for evaluation, export and
RAG, and `SCOPED_CREDENTIALS_TRAINING_TTL_HOURS` (default 168 hours) for
training. A running identity is not renewed; the training lifetime must not be
shorter than your longest training run. `S3_CREDENTIAL_MODE=root` is the old
behaviour and the worker logs a warning once.

> The training images must be built with the `training/common/reporter.py` that
> reads the session key. When moving to this release, run **`make
> build-training-all build-export`** again (including `akort/rag-index` for
> RAG); an old image cannot write to S3 with a temporary identity.

**Network egress (`ALLOW_TRAINING_EGRESS`, default `true`).** If set to
`false`, the job container runs on the `akort_isolated` network. This network
is defined in compose with `internal: true`: it has no default gateway, so the
container cannot reach the internet; the only services on it are MinIO, MLflow
and the API (no Postgres and no Redis). Hugging Face is put into offline mode
(`HF_HUB_OFFLINE=1`, `TRANSFORMERS_OFFLINE=1`): the base model must be in the
shared HF cache (`akort_hf-cache`). Preflight reports a model that is not in
the cache as an error before the job is queued. Publishing to the HF Hub
(export) always goes to the internet by definition. If the network is missing
or is not `internal`, the worker does not start the job.

```bash
docker network inspect akort_isolated --format '{{.Internal}}'   # -> true
docker network inspect akort_isolated \
  --format '{{range .Containers}}{{.Name}} {{end}}'                  # minio, mlflow, api
```

To put a model into the cache, run the job once with
`ALLOW_TRAINING_EGRESS=true`, or copy the `hub/models--<org>--<name>/`
directory into the `akort_hf-cache` volume.

---

## 3. Build the images

**This step takes a long time and uses ~60 GB** (more with the NGC base).
Docker 29 keeps image layers and the build cache **in containerd's store**
(`/var/lib/containerd`); `data-root` in `daemon.json` only moves volumes and
container records. If the root partition is small (common on Arch: a separate
`/home`), move both to the large disk, otherwise the first training image fills
the root (`no space left on device`):

```bash
df -h /var/lib/containerd /var/lib/docker   # both must be on the large disk

# Move (once; services stop for 1-2 min)
sudo systemctl stop docker.socket docker.service containerd.service
echo '{ "data-root": "/home/docker" }' | sudo tee /etc/docker/daemon.json  # on a new install
sudo nvidia-ctk runtime configure --runtime=docker                          # adds the nvidia runtime back
sudo mkdir -p /etc/containerd
printf "version = 4\nroot = '/home/containerd'\n" | sudo tee /etc/containerd/config.toml
sudo cp -a /var/lib/containerd /home/containerd
sudo systemctl start containerd docker
```

Delete the old copy only after the images show up from the new location:

```bash
docker image ls                      # images must be listed
docker ps                            # containers must come back (unless-stopped)
sudo rm -rf /var/lib/containerd
```

`version = 4` is the containerd 2.4 format (`containerd config default | head -1`).
On an existing install skip the `daemon.json` line; `nvidia-ctk` keeps the
other settings in the file. The pacman cache also grows on the root (CUDA
releases are 2+ GB): `sudo pacman -Sc`, and `pacman-contrib` →
`sudo systemctl enable --now paccache.timer`.

```bash
make build-training       # base + LLM SFT + classification + embedding + merge
make build-training-all   # the above + preference, NER, vision, tabular, audio
make build-export         # includes llama.cpp (GGUF) and vLLM
```

The **Unsloth** images for the LLM LoRA templates are optional and built
separately (they are not part of `build-training-all` because of the license,
§5.7): `make build-training-unsloth` → `akort/training-llm-sft-lora-unsloth:1`,
`akort/training-llm-orpo-lora-unsloth:1`, `akort/training-llm-continued-pretrain-unsloth:1`.

If you are in a hurry, **only `make build-training` first** is enough — you do
the first run and verify the path, and build the rest later.

Notes:
- The base is chosen with `TRAINING_BASE`: `pytorch` (x86_64 default) or
  `ngc` (RTX 50xx, DGX Spark). The base's torch family is protected by a pip
  constraints file: no later `pip install` can replace the CUDA torch.
- The build context is the repository root; the root `.dockerignore` keeps
  `volumes/`, virtual environments and `node_modules` out (tens of GB used to
  be sent to the daemon).
- The GGUF image's Dockerfile (`training/export/Dockerfile.gguf`) was missing
  from the repository because it matched the `*.gguf` pattern in
  `.gitignore`; it has been added. llama.cpp's converter requirements file is
  **not installed** (it downgraded torch to 2.2.1+cpu); only `gguf-py` is
  installed.
- Images are **never pulled**: the names in the allowlist are local build
  tags. If an image is missing, the job fails with "the image is not on this
  machine, build it".

### 3.1 Training from a container worker (Docker-out-of-Docker)

The worker is a container and writes the job directory to its own file system
(`/workspaces/<run>`); the Docker daemon that starts the training container,
however, sees the **host** file system. In the past the same path was bound,
so the daemon mounted an empty, root-owned directory on the host: training
could not find `config.json` and could not write to `output/`. There are now
two modes:

| Mode | How | When |
|---|---|---|
| Volume (default) | The run subdirectory of the **same** `akort_workspaces` volume is mounted into the training container (`VolumeOptions.Subpath`, Docker Engine ≥ 26). The container sees only its own run | `make up-gpu` |
| Host directory | `AKORT_DATA_DIR=/srv/akort` (absolute path); the job directory is mounted into the worker at the **same** path as on the host and bound directly. Postgres, Redis, S3, the HF cache and checkpoints also live under this directory | `AKORT_DATA_DIR` in `.env` + `./run.sh` (the only path on Engine < 26) |

Prepare the host directory mode once (uid 1000 = the user of the worker and
the training container):

```bash
sudo install -d -o 1000 -g 1000 /srv/akort/{workspaces,hf-cache,checkpoints}
sudo install -d /srv/akort/{postgres,redis,s3}
```

The Hugging Face cache (the `akort_hf-cache` volume or `/srv/akort/hf-cache`)
is mounted into the training container as `/cache/hf` and `HF_HOME` points to
it: the model is downloaded once and later runs do not download it again. (In
the past `HF_HOME=/cache/hf` was passed but not mounted; uid 1000 could not
create the directory, so the download failed with `PermissionError`.)

### ✅ Check 2 — the images are in place

```bash
docker images --format "{{.Repository}}" | grep -E "^akort/(training|export|rag)" | wc -l
```

After `build-training-all` + `build-export`, **20** images are expected
(two bases + 12 training + 5 export/RAG + the inference session `akort/inference-vllm`); `build-training-unsloth` adds 3 more. That the allowlist and the Makefile define the same
set is checked by `backend/tests/test_image_allowlist_makefile.py`.
The node reports in its heartbeat which Unsloth images are ready; the summary
of the training form shows which backend will run when `auto` is selected.

---

## 4. Start it

```bash
./run.sh --nvidia
```

This applies the migrations, creates the demo data and waits until the
services are healthy. Because the profile is written to `.env`, later
`make up`, `make backup` and `scripts/restore.sh` use the same layers
(base + gpu); `make profile` shows them.

### ✅ Check 3 — the system is healthy

```bash
curl -s localhost:8000/health/ready        # all four dependencies must be true
./scripts/compose.sh ps
```

The `worker-gpu` container must be **running**. Unlike on macOS, you do not
start a host worker. The GPU overlay sets both `worker-gpu` and `worker-cpu`
to `local-docker` (export and RAG start containers on the `cpu` queue; in the
past, if `mock` was left in `.env`, these jobs went to mock).

### ✅ Check 3b — the worker reaches Docker, the container path works

```bash
./scripts/compose.sh exec worker-gpu python -c "import docker; c=docker.from_env(); print(c.ping(), c.api.api_version)"
# -> True 1.4x   (the same for worker-cpu)

make smoke-train-docker          # tiny-random Llama, 5 steps, with the platform's own provider
```

`smoke-train-docker` starts a real training container **from inside**
worker-gpu and checks, in order: the Docker socket, the image being local and
in the allowlist, the training network, the job directory volume and Docker
API ≥ 1.45, the HF cache, the NVIDIA runtime; then it verifies that the
container sees the `config.json` the worker wrote and writes its output where
the worker will see it (M2), and that the model is downloaded into the shared
cache (M3). Finally it reads that the container started hardened (P7: private
IPC, all Linux capabilities dropped, `no-new-privileges`, a process limit,
read-only root). Use `CPU=1` to try it without a GPU. Host directory mode
(`AKORT_DATA_DIR`) comes from the profile automatically. The hardening
settings are in `.env.example` → `JOB_*` (the read-only root is turned off
with `JOB_READ_ONLY_ROOTFS=false` only while debugging).

Interface: **http://localhost:8080** (`https://<server>` if open to the network; company CA: [install.md](../install.md#tls)) · `admin@example.com` + `SEED_ADMIN_PASSWORD` from `.env`

### ✅ Check 4 — the platform sees the GPU

Open the **Infrastructure** page. The node must show:

```
GPU model  : NVIDIA GeForce RTX 4060
VRAM       : 8188 MB
Driver     : <version>    CUDA: <version>
Status     : Online
```

> If `gpu_model` is empty or `backend` is wrong, telemetry cannot be read.
> Check `docker logs akort-worker-gpu-1`.

### Host agent (Linux)

On Linux, containers reach the agent through `host.docker.internal` = the
docker0 bridge address (e.g. 172.17.0.1); they cannot reach an agent bound to
127.0.0.1. On Linux `make agent` picks the docker0 address, and there the
agent **does not start without a token** (`.env` → `HOST_AGENT_TOKEN`). In the
firewall, accept 9109 only from docker0.

If `backend/.venv` exists, the agent runs with its Python (`psutil` and
`pynvml` are there; `make setup-backend`). Otherwise the system `python3` is
used. Arch's system Python refuses `pip install` (PEP 668); install the
packages with pacman: `sudo pacman -S python-psutil python-nvidia-ml-py`.
Without `pynvml` the agent runs but shows **no** GPU at all; `make agent`
prints this as a warning.

```bash
make agent-once                              # measure once: the card must be in the "gpus" list
make agent                                   # continuous; Infrastructure → source "host-agent"
```

---

## 5. Phase 3 acceptance criteria — this is the real work

The contract (§17) lists six criteria. Go through them in order; each one
builds on the previous one.

> **Arch + RTX 4060 (8 GB), 15 GB RAM, no swap — 2026-10-07:** QLoRA (4-bit
> bitsandbytes and Unsloth), cancel, resume from checkpoint, capacity
> rejection, orphan detection (`orphaned` 6 s after the worker restarted, no
> job container left, resumed from step 43 to 600) and the isolated network
> (`ALLOW_TRAINING_EGRESS=false`) passed. Automatic downscaling on CUDA OOM
> was also tested end to end: the job failed with OOM, and the retry with
> half the batch completed. All live test modules pass (§5.8).
>
> **Second round the same evening:** ASR, audio and image classification were
> trained in the container (audio classification at first did not learn at
> all: reentrant gradient checkpointing). `make smoke-train-docker` passed
> with HF, `UNSLOTH=1` and `CPU=1`; the mock provider acceptance (§5.6)
> passed. The 13 models in the catalogue were measured on this card with real
> training. Job containers now get an automatic host RAM limit; the large
> embedding job in the RAG module now fills its own cgroup and stops, not the
> host. After the changes all live modules passed again. A real restore
> (`scripts/restore.sh --yes`) also passed: the project and object written
> after the backup were removed, and the tokens decrypted (`docs/backup.md`).

### 5.1 A real QLoRA run

**Training → New training run**

```
Template      : llm-sft-lora
Dataset       : Cybersecurity SFT (instruction)
Base model    : Qwen2.5 0.5B Instruct
Configuration : DO NOT CHANGE THE DEFAULTS
```

On macOS you had to set `quantization: none`. **On Arch you do not need to**
— here the default `auto` picks bf16 LoRA if the model fits in bf16 and
`4bit-nf4` (QLoRA) if it does not; `paged_adamw_8bit` also works. This is
where you run QLoRA for the first time (3B and larger fall back to QLoRA on
8 GB).

**Expected:** the loss goes down, the checkpoint is written to MinIO, the run
shows up in MLflow.

### 5.2 Cancel a running run

While the run is going: **Cancel run** → type its name → enter a reason.

**Expected:** the container finishes the current step, writes a checkpoint and
the status becomes `cancelled`. It is not killed by force.

### 5.3 Resume from a checkpoint

On the run you cancelled: **Resume from checkpoint** → the last checkpoint.

**Expected:** the new run starts from that step and completes.

### 5.4 A configuration over capacity is not queued

Break it on purpose: `max_seq_length: 4096`, `per_device_batch_size: 8`, a 7B
model.

**Expected:** preflight shows the red zone, **Queue run** is locked and a
concrete suggestion appears (such as "lower `max_seq_length` to 1024").

### 5.5 Orphan detection

While a run is going:

```bash
docker restart akort-worker-gpu-1
```

**Expected:** within a minute the job becomes `orphaned`, appears in the
**Infrastructure → Disconnected jobs** list and **Resume** is offered.

### 5.6 The mock provider runs the same flow

In the `nvidia` profile, the GPU layer (`infra/docker-compose.gpu.yml`) pins
`COMPUTE_PROVIDER=local-docker` for the API and the workers; writing `mock` in
`.env` has no effect. Turn on mock without the GPU layer and without touching
`.env`:

```bash
AKORT_PROFILE=demo COMPUTE_PROVIDER=mock ./scripts/compose.sh up -d api worker-gpu worker-cpu
# when you are done, go back to the normal layers:
./scripts/compose.sh up -d api worker-gpu worker-cpu
```

**Expected:** the same flow runs end to end, no container is started, the
versions produced get the **DEMO** badge (`is_mock`) and **cannot be
promoted**. If no target model name (`fine_tuned_model_name`) is given, no
version is created; this is the same with the real provider. Mock replays a
recorded run; `max_steps` is not applied.

> Arch, 2026-10-07: job `completed`, no container, version 1 `is_mock: true`,
> the promote gate refused it with `mock_version`; then it was switched back
> to `local-docker`.

---

### 5.7 Unsloth backend (LLM LoRA / QLoRA speed-up)

The LLM templates (`llm-sft-lora`, `llm-orpo-lora`, `llm-continued-pretrain`)
have a **Training backend** field in the form:

| Choice | What happens |
|---|---|
| `auto` (default) | **Unsloth** if the node has an NVIDIA GPU (sm_70+) and the Unsloth image, quantization is `4bit-nf4` or `none`, and the architecture is supported (llama, mistral, qwen2/3, gemma, phi3, cohere). Otherwise it runs with Hugging Face; preflight states the reason. |
| `hf` | Always Transformers + PEFT. |
| `unsloth` | If Unsloth cannot run, the job is **not queued**; preflight states the reason and the fix (e.g. `make build-training-unsloth`). |

The decision is made when the job is created and is stored on the job. The
badge on the run page and the evidence tab (`training_backend`, `unsloth`,
`unsloth_zoo` versions) show which one ran.

**What stays the same** with Unsloth:
- The tokenizer and data processing; the tokenization preview is valid.
- Checkpoints, early stopping and generation samples.
- The saved adapter is in the standard PEFT format; evaluation and all exports
  work the same.

**What changes:**
- The base model is loaded with Unsloth's kernels, and Unsloth does the
  gradient checkpointing.
- The fast LoRA path is used only when `lora_dropout: 0`. A dropout left empty
  becomes 0 with Unsloth (0.05 with Hugging Face); if a value above 0 is set
  by hand, preflight fixes it with one click.
- 8-bit quantization always runs with Hugging Face.

First check:

```bash
make build-training-unsloth                         # after build-training + build-training-preference
make smoke-train-docker t=llm-sft-lora UNSLOTH=1    # real container, real Unsloth
cd backend && .venv/bin/python -m pytest tests_live/test_live_unsloth.py -q
```

The live module verifies that:
- SFT QLoRA, ORPO (starting from the SFT version) and continued pretraining run
  with Unsloth.
- The catalogue model is **not redirected** to the `unsloth/...-bnb-4bit`
  repository.
- The loss goes down and stays in the same band as a Hugging Face run with the
  same configuration.
- The Unsloth adapter is merged with the standard merge export.
- Speed and peak memory can be written to a file with `AKORT_UNSLOTH_PERF_OUT`.

Dependency note: the whole platform runs on the same versions as Unsloth
(`transformers==5.17.0`, `peft==0.21.2`, `trl==1.13.0`, `bitsandbytes==0.50.2`;
2026-10-08). The one deliberate difference is `datasets`: 5.1.0 in the base,
4.8.5 in the Unsloth image (Unsloth 2026.10 requires `datasets<5`; it does not
affect the adapter format). The Unsloth image adds `unsloth==2026.10.2` and
`unsloth_zoo==2026.10.2`; `training/docker/verify_unsloth.py` checks their
consistency during the build. On x86 + the `pytorch` base (torch 2.6.0)
`xformers==0.0.29.post3` is installed; with `TRAINING_BASE=ngc` it is not
(like NVIDIA's Spark recipe).

**License (read before installing):**
- The `unsloth` 2026.9.11 package is mostly Apache-2.0, but the core also
  contains **AGPL-3.0-only** files: `models/_custom_dtype.py`,
  `models/_uma_safetensors.py`, `models/_remote_code_buffers.py`,
  `dataset_num_proc.py`, `kernels/moe/`.
- `unsloth_zoo` is LGPL-3.0-or-later; `pad_token.py` is AGPL-3.0-only.
- The Unsloth Studio (`studio/`) and CLI (`unsloth_cli/`) shipped in the
  package are AGPL-3.0. They are not used for training and are deleted from
  the image (`verify_unsloth.py --prune-extras`).
- It is used unmodified, in-house, for training; it is not distributed and not
  offered as a network service. Even so, **company use depends on legal
  approval**.
- This is why the images are optional. On an install where the image is not
  built, `auto` always picks Hugging Face; the behaviour does not change.

Network and source note:
- `use_exact_model_name=True` skips both Unsloth's redirect of the model name
  to the `unsloth/…` repository **and** its download of the mapping table from
  GitHub. This was verified in the package source.
- The model is loaded only from the source in the catalogue (HF or a local
  path).
- No packages are installed at runtime.

### 5.8 The live test suite on this machine

The tests run on the host, from the backend virtual environment. Arch's system
Python (3.14) cannot install some of the pinned dependencies (there is no 3.14
wheel for `pydantic-core`, `asyncpg`). Set up the environment with Python 3.11:

```bash
python -m venv ~/.local/share/uv-tool && ~/.local/share/uv-tool/bin/pip install uv
UV=~/.local/share/uv-tool/bin/uv
$UV python install 3.11
$UV venv --python 3.11 backend/.venv
$UV pip install --python backend/.venv/bin/python -r backend/requirements-dev.txt -r backend/requirements-extra.txt
```

Then run the modules one by one (`cd backend && .venv/bin/python -m pytest
tests_live/test_live_<module>.py`). Do not open two sessions at the same time:
the lock stops the second one. If the demo accounts are turned off, the tests
create temporary `qa-live-*` accounts. The independent calculations done on the
Mac with the host environment (accuracy, embedding, merged model, GGUF) run
here inside the training, RAG and GGUF images, without network.

Results on 2026-10-07: datasets 87, training 72 (3 skipped), unsloth 6,
inference 11 (1 skipped: the engine is already vLLM), exports 18 (1 skipped),
evaluation 17, rag 46 (independent embedding tests 6/6 on top), registry 21,
sweeps 14, remote_import 16, labeling 14, mfa 4, perf 51 (with the host agent; 5 skipped: no sample data in the demo project), spark-check 5/5.

The same evening, again after the memory estimate, host RAM limit and
catalogue changes: new_features 5, training 73 (2 skipped), unsloth 6,
exports 18 (1 skipped), inference 11 (1 skipped), rag 52 (1 skipped),
evaluation 17 (3 skipped), sweeps 14, perf 46 (10 skipped: host agent off).
The RAG `test_index_turkish_embedding_v3` job (Gemma3-based embedding, on CPU)
was stopped in its own cgroup at the 5.7 GB limit; the test only records
whether it could load. This was most likely the 8 GB RAG job of unknown origin
that put the machine under memory pressure in the first round.

**Limits of this machine:**
- The RAG module puts the most pressure on memory: free RAM dropped to
  2.9 GB. In the first run a RAG indexing job grew to 8 GB and was killed by
  the kernel OOM killer; MinIO could not process its disk for 35 s at that
  time. Now each job container gets a host RAM limit based on free memory
  when it starts (`TRAINING_JOB_MEMORY_LIMIT_MB=-1`: free memory minus
  1.5 GB, at least 2 GB). A job that goes over stops in its own cgroup and
  closes with **Out of host RAM** (`host_oom`); the host does not come under
  memory pressure. On this machine, jobs that started with 8.1 GB free got a
  6.6 GB limit. On a machine with little RAM, large applications such as a
  browser shrink the jobs' share.
- During builds the pip download sometimes stalls at 200–400 KB/s, although
  the machine's connection is fast. Restarting the build fixes it.
- The desktop holds 0.5–0.9 GB of the card. vLLM validation picks its share
  based on the free memory at that moment. The preflight check, however, does
  not see outside processes that share the card; it only subtracts the
  platform's own sessions.
- The preflight memory estimate was corrected by measuring on this machine
  (Qwen2.5-0.5B, bf16 LoRA). The old estimate was ~1/4 of the real value; the
  logit tensor (152k vocabulary) is the dominant term. The measurement points
  are in `backend/tests/test_vram_measured_formula.py`.

### 5.9 What this card can train (RTX 4060 8 GB, 2026-10-08)

Measured with accessible models of the same size instead of the gated Llama
3.2 1B/3B. LLM SFT, 4-bit QLoRA, LoRA r16 (attention+mlp), batch 1, gradient
checkpointing on, samples at full length. The **real limit** was found by
increasing the length in the container until OOM (a single step, with a 5 GB
host RAM limit). The **Platform** column is the peak the card held in a real
10-step training run through the platform (with the desktop's share
subtracted).

| Model | Parameters | Vocabulary | Real limit: HF | Real limit: Unsloth | Allowed by preflight (HF / Unsloth) | Platform, 1,024 tokens (HF / Unsloth) |
|---|---|---|---|---|---|---|
| Gemma 3 1B | 1.0B | 262k | — | 4,096 (2.9 GB) | 1,024 / 1,024 | 6,522 / 3,222 MB |
| Qwen3-1.7B | 2.0B | 152k | 1,024 (5.2 GB) | 16,384 (3.1 GB) | 1,024 / 2,048 | 5,634 / 2,684 MB |
| Qwen2.5-3B | 3.1B | 152k | 1,024 (6.2 GB) | 16,384 (4.7 GB) | 1,024 / 2,048 | 6,862 / 3,924 MB |
| Phi-3.5-mini | 3.8B | 32k | 4,096 (7.0 GB) | 8,192 (3.5 GB) | 4,096 / 4,096 | 4,462 / 3,492 MB |
| Qwen3-4B-2507 | 4.0B | 152k | 1,024 (6.7 GB) | 12,288 (5.6 GB) | refused / 1,024 | — / 4,818 MB |
| Mistral 7B v0.3 | 7.2B | 32k | 512 | 512 | 512 / 512 | 6,414 / 5,484 MB (512) |
| Qwen3-8B | 8.2B | 152k | cannot load | does not fit even at 512 | refused / refused | — |

Extra platform runs: Phi-3.5-mini at 4,096 tokens HF 7,528, Unsloth 3,916 MB;
Qwen3-1.7B Unsloth 2,048: 3,904 MB; Qwen2.5-3B Unsloth 2,048: 4,866 MB.
In none of the 14 platform runs was the preflight estimate below the peak seen
on the card (the tightest: Phi-3.5 HF 4,096, estimate 7,617, real 7,528 MB).

**Reading:**
- Vocabulary size is decisive. On the Hugging Face path the Qwens with a 152k
  vocabulary stay at 1,024 tokens because of the logit tensor and the fp32
  embedding; Phi with a 32k vocabulary reaches 4,096, and Mistral 7B reaches
  7B with 512 tokens. In Qwen3-8B the two separate embedding/output matrices
  (~1.2 GB each) do not fit on the card together with the 4-bit weights.
- Unsloth opens 4–16 times longer context on the same card: it moves
  activations to host RAM and computes the loss without the full logit
  tensor. The price is host RAM: on this 15 GB machine (~5 GB per job with the
  desktop open) Qwen3-1.7B and Qwen2.5-3B hit the RAM limit at 24k, and
  Phi-3.5 and Qwen3-4B at 12–16k, before the GPU. Unsloth also allocates RAM
  at load time based on `max_seq_length`; a job that picks a very long context
  can close with `host_oom`.
- ~~The platform's own limits cut Unsloth's advantage~~ (fixed, see below):
  preflight used the Hugging Face formula for Unsloth, and the SFT template
  capped `max_seq_length` at 4,096. For Qwen3-4B the refusal on the HF path is
  conservative (in reality it fits in ~7.3 GB).

**Unsloth estimate and host RAM (2026-10-08, second round):**
- Preflight now has an Unsloth-specific formula: a GPU estimate and also a
  host RAM estimate (`host_ram_tight` / `host_ram_exceeded`, a
  `max_seq_length` that fits is suggested). For SFT and continued pretraining
  the cap is 32,768. Formula: in-app guide, *Training parameters → VRAM
  estimate*.
- **`lora_dropout` decides memory.** A dropout above 0 (the default at the
  time, 0.05) turns off Unsloth's fused LoRA kernels; the GPU cost per token
  grows 2.5–3.6 times (Qwen3-1.7B 16K: 3.0 GB with dropout 0, 5.2 GB with
  0.05). The "real limit" column above was measured with dropout 0. That is
  why the default is now empty and is chosen per backend: 0 with Unsloth, 0.05
  with Hugging Face. If a value above 0 is set by hand, the first suggestion
  of a borderline Unsloth estimate is to set the dropout to 0.
- **Memory freed by model loading stayed in the container.** The platform
  loads the model by its full name (bf16 checkpoint) and converts it to
  4-bit; glibc did not give back the large freed buffers. The Unsloth job of
  Qwen3-1.7B stopped with `host_oom` even at 1,024 tokens with 5 GB free
  memory (automatic limit ~3.6 GB). The job container was given
  `MALLOC_MMAP_THRESHOLD_=131072` (`TRAINING_JOB_MALLOC_MMAP_THRESHOLD`):
  anonymous memory went 3.6 → 1.7 GB, and the same job completed. On the
  Hugging Face path the anonymous memory peak of loading went 2.7 → 0.5 GB.
- The layer boundaries moved to the host are in pinned memory, and PyTorch
  rounds the buffer up to a power of 2 (Qwen3-4B at 4,096 tokens 20 MB →
  32 MB); the formula counts this. Platform check (desktop open, free memory
  4.2–5.0 GB): all 4 of the 4 jobs for which preflight gave a host RAM warning
  were stopped, and the ones without a warning completed (Qwen3-1.7B 1,024 and
  8,192, dropout 0.05; GPU estimate 1.56 / 1.70 times the real value).
- On this machine, with the desktop open, Unsloth's long context is limited by
  host RAM, not the GPU: Qwen3-1.7B ~8K, Qwen3-4B ~2K. With the browser and
  desktop applications closed, 16K and more become possible.
- These models were first brought in through the platform's Hugging Face
  import; on 2026-10-08 they were added to the seed catalogue with their
  measured configurations.

## 6. Phase 5 — the export chain

On macOS `vllm-ready` never ran, and GGUF ran with a hand-installed llama.cpp.
On Arch both come from the image.

Pick a LoRA model version → **Exports**:

```
adapter-only        →  a few MB
merged-safetensors  →  full model
gguf (Q4_K_M)       →  produced with llama.cpp
vllm-ready          →  runs a vLLM loadability check
```

### ✅ Check 5 — the GGUF produced really works

The acceptance criterion says *"the GGUF loads with llama.cpp and produces a
response"*:

```bash
# download the artifact, then:
llama-cli -m model-Q4_K_M.gguf -p "Merhaba" -n 40 -no-cnv
```

> Note: GGUF is **refused** for a classification model (such as BERT) — that
> path uses `AutoModelForCausalLM`. This is deliberate and the reason is
> stated.

---

## 7. Arch-specific troubleshooting

| Symptom | Cause | Fix |
|---|---|---|
| `Failed to initialize NVML: Driver/library version mismatch` | The driver was updated without a reboot | `reboot` |
| `could not select device driver "nvidia"` | `nvidia-ctk` was not run | `sudo nvidia-ctk runtime configure --runtime=docker && sudo systemctl restart docker` |
| `permission denied` (docker.sock) | The user is not in the `docker` group | `usermod -aG docker $USER`, log in again |
| The image build fills the root disk (`no space left on device`, path `/var/lib/containerd/...`) | ~60 GB is needed; Docker 29 keeps images in the containerd store, and `data-root` does not move it | Move containerd's `root` to the large disk (§3); `docker builder prune` |
| A job stays `queued` | `worker-gpu` is down | `docker compose ... ps`, `docker logs akort-worker-gpu-1` |
| `exit code 2` (OOM) | Not enough VRAM | Automatic downscaling tries once; then `max_seq_length` ↓, batch ↓ |
| The GPU looks empty in Infrastructure | Telemetry cannot be read | Make sure the worker started with `--gpus all` |
| `worker.docker_unreachable` in the worker log | The proxy (`docker-proxy`) is not running or cannot read the socket | `./scripts/compose.sh ps docker-proxy`; `./scripts/compose.sh up -d docker-proxy worker-gpu worker-cpu`; proxy log: `./scripts/compose.sh logs docker-proxy` |
| A job fails with "Image not found on this machine" | The training image was not built (images are not pulled) | `make build-training-all build-export` |
| The code was updated but a job/session behaves the old way, or a vLLM session fails with `PermissionError: '/cache/engine/...'` | `compose.sh up --build` builds only the API, the workers and the web; the training, export and inference images stay old (2026-10-15: the vLLM image of 13 October had no cache directory) | If `training/**/Dockerfile*` changed, rebuild the image concerned: `make build-export` (includes vLLM), and `make build-training-all` for training. With an old, unlabelled vLLM image the platform does not mount the cache volume; the session opens without a cache |
| A job fails with "Docker API ... needs at least API 1.45" | Docker Engine < 26 | Update Docker, or use `AKORT_DATA_DIR` in `.env` |
| `no kernel image is available for execution on the device` | RTX 50xx (sm_120), default CUDA 12.4 base | `make build-training-all build-export TRAINING_BASE=ngc` |
| `make up-gpu` gives `unauthorized` / `manifest unknown` for MinIO | Old compose, `quay.io/minio` image | Current repository (`pgsty/minio`), or `.env` → `MINIO_IMAGE=<mirror>` |
| The model is downloaded again on every run | The shared HF cache is not mounted | Is `TRAINING_HF_CACHE_VOLUME` set (`docker compose ... config`), `make smoke-train-docker` |

---

## 8. What you have gained when this is done

| | Status |
|---|---|
| Phase 3 (training core) | Proven on real hardware |
| Phase 5 (export chain) | Complete, including GGUF + vLLM |
| `local-docker` path | Run end to end for the first time |
| Readiness for DGX Spark | Same contract; the NGC arm64 base and unified memory guards are ready — `dgx-spark.md` |

Audio (Phase 7) was completed on macOS: there are two demo audio datasets (real
speech: English alerts and a Turkish ASR sample) and a smoke test that covers 11
training templates. What
remains to verify on Arch is that they also run **inside a container** — their
images are built with `make build-training-audio`.

---

## Appendix: quick command summary

```bash
git clone https://github.com/Yaman-yagiz/akort.git && cd akort
./scripts/init_env.sh --profile nvidia        # random secrets; --lan for the office network
docker run --rm --gpus all nvidia/cuda:12.4.1-base-ubuntu22.04 nvidia-smi
make build-training && make build-export      # RTX 50xx: ... TRAINING_BASE=ngc
./run.sh --nvidia
curl -s localhost:8000/health/ready
make smoke-train-docker
# → http://localhost:8080
```
