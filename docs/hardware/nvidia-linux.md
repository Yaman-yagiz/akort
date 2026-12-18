# Linux with an NVIDIA GPU

[Türkçe](nvidia-linux.tr.md)

This guide sets up Akort on an x86_64 Linux machine with an NVIDIA card, using the
`nvidia` install profile. The short version is in the
[install guide](../install.md#linux-with-an-nvidia-gpu-nvidia). This page goes further:
the driver and Docker setup, disk space for the images, how training containers are
started, a first-run checklist, and what a small card can and cannot do.

The commands are written for Arch Linux. On Ubuntu, Debian or Fedora, install the same
pieces with your package manager (the NVIDIA driver, Docker Engine 26 or newer and the
NVIDIA Container Toolkit, following NVIDIA's
[Container Toolkit install guide](https://docs.nvidia.com/datacenter/cloud-native/container-toolkit/latest/install-guide.html));
everything after section 1 is the same on every distribution.

Sample output and measured numbers come from the reference workstation described on
[Test environments](../test-environments.md): an RTX 4060 with 8 GB, 15 GB of RAM and no
swap. Akort is not tied to that card. It measures your hardware and makes its capacity
estimates for it; a card with more memory fits longer sequences and larger models, and
the steps stay the same.

For an NVIDIA DGX Spark, read this page for the container mechanics, then
[dgx-spark.md](dgx-spark.md).

## How this differs from a Mac install

| | Mac (`mac` profile) | Linux + NVIDIA (`nvidia` profile) |
|---|---|---|
| Provider | `local-process` | `local-docker` |
| Where training runs | A process on the host | Inside a container |
| Worker | On the host (`make worker-host`) | In a container (compose starts it) |
| Quantization | Not available (no bitsandbytes) | 4-bit and 8-bit work |
| GGUF | You install llama.cpp | Ships inside the image |
| vLLM export | Not available | Available |

The project and the interface are the same; only the path the jobs take is different.
On Linux you do not run `make worker-host`.

---

## 1. Driver, Docker and the Container Toolkit

```bash
sudo pacman -S --needed nvidia-open nvidia-utils nvidia-container-toolkit \
                        docker docker-compose git base-devel

sudo nvidia-ctk runtime configure --runtime=docker
sudo systemctl enable --now docker
sudo usermod -aG docker "$USER"     # log out and back in
```

- Since the 590 driver, Arch ships **`nvidia-open`** (open kernel modules, Turing and
  later) instead of the `nvidia` package. For Pascal and older cards, use
  `nvidia-580xx-dkms` from the AUR. The `pacman -S nvidia` in older guides no longer
  applies.
- `nvidia-container-toolkit` is in the official `extra` repository, not in the AUR.
- **Reboot** after installing or updating the driver. Until you do, containers fail with
  `Failed to initialize NVML: Driver/library version mismatch`.
- Docker Engine must be **26 or later** (API 1.45 or later): the job directory is mounted
  into the training container as a volume subdirectory (§3.1). Check with
  `docker version`. With an older Engine, set `AKORT_DATA_DIR` in `.env` (host directory
  mode).

### RTX 50xx (Blackwell, sm_120) cards

The default training base, `pytorch/pytorch:2.6.0-cuda12.4`, is built for Ampere and Ada
cards (RTX 30xx, 40xx). It has no Blackwell kernels, so on an RTX 50xx training fails
with `no kernel image is available`. These cards need the images built **on the NGC
base** (CUDA 13.0.2, PyTorch 2.10; linux/amd64 and linux/arm64, the same base as on the
DGX Spark):

```bash
make build-training-all build-export TRAINING_BASE=ngc
```

There are no prebuilt x86_64 images on the NGC base, so `./run.sh` detects the card and
runs this build itself (an hour or more). The NGC base needs driver 580 or newer
(`nvidia-open` 590 and later meets this).

### Check 1: the GPU is visible from a container

```bash
nvidia-smi                                   # must work on the host
docker run --rm --gpus all nvidia/cuda:12.4.1-base-ubuntu22.04 nvidia-smi
```

**Do not continue until the second command prints your card.** Every later step depends
on it.

---

## 2. Clone and configure

```bash
git clone https://github.com/Yaman-yagiz/akort.git
cd akort
./scripts/init_env.sh --profile nvidia            # only this machine can reach it
./scripts/init_env.sh --profile nvidia --lan      # or serve your local network, like a server
```

### 2.1 What the profile writes

The install profile writes `.env` ([install guide](../install.md)); `./run.sh --nvidia`
does the same on its first run:

- `AKORT_PROFILE=nvidia`, `COMPUTE_PROVIDER=local-docker` and, on Linux, `DOCKER_GID`
  (§2.2).
- `SECRET_KEY`, the Postgres, MinIO and Grafana passwords and the first admin password
  are **random**. The admin password is printed once.
- With `--lan`, the web interface and the S3 API are opened to the local network,
  `S3_PUBLIC_ENDPOINT` is set to the server name and `ENVIRONMENT=prod` is set, so the
  API refuses to start with a default secret.

You do not need to change anything by hand. Optional settings:

```ini
# Leave empty: the hardware is measured. The value below is only an example.
GPU_NAME=""
GPU_VRAM_TOTAL_MB=8188
# Persistent data on a separate disk (the layer is added automatically)
AKORT_DATA_DIR=/srv/akort
```

`TRAINING_PYTHON`, `LLAMA_CPP_DIR` and `LLAMA_QUANTIZE` must stay empty. They are for the
host path on a Mac; on Linux, llama.cpp ships inside the export image.

> If `SECRET_KEY` changes later, **stored tokens cannot be decrypted** and must be
> entered again. The script never touches the secrets of an existing `.env`.

### 2.2 Docker access: socket proxy

The workers (`worker-gpu`, `worker-cpu`) start training and export containers through
Docker, but they never see the Docker socket. They connect through the `docker-proxy`
service (`DOCKER_HOST=tcp://docker-proxy:2375`, on the internal `akort_docker_api`
network). Only the proxy mounts the socket, read-only, and it opens only the container,
image, network, volume, info, version and ping endpoints; exec, build, swarm and system
return 403. `DOCKER_GID` is used only by a worker that runs on the host.

If the worker cannot reach Docker at startup, it logs `worker.docker_unreachable` with
the cause and the fix, so you see the problem before the first training run.

### 2.3 MinIO image

In October 2025 MinIO moved to source-only distribution, and the `quay.io/minio/*` and
`minio/*` images can no longer be pulled anonymously (401). Compose uses Pigsty's
community fork (`pgsty/minio`) instead, pinned by **tag and digest**: the same MinIO code
base and data format (existing data is read as is), for linux/amd64 and linux/arm64. To
use an organisation mirror or your own build, set `MINIO_IMAGE=` in `.env`. Backup and
restore do not need the `mc` image; they use boto3 in the API image
([backup.md](../backup.md)). Akort uses only the S3 API (boto3 and an endpoint), so in
the long term an S3-compatible alternative such as SeaweedFS, Garage or RustFS could
replace MinIO.

### 2.4 S3 identity and network egress of job containers

**S3 identity (`S3_CREDENTIAL_MODE`, default `scoped`).** Training, evaluation, export
and RAG containers do not get the MinIO **root** identity. For each job the worker uses
MinIO STS `AssumeRole` to get a time-limited identity that is authorised **only for that
job's prefixes** (`AWS_ACCESS_KEY_ID`, `AWS_SECRET_ACCESS_KEY`, `AWS_SESSION_TOKEN`):

| Job | Writes | Reads |
|---|---|---|
| Training | `artifacts/runs/<run>/` | resume / starting checkpoint; for audio templates `cache/audio-features/<content hash>/` |
| Evaluation | `artifacts/evaluations/<id>/` | the checkpoint being measured |
| Export | `exports/exports/<version>/<target>/<job>/` | source checkpoint; for HF Hub, the source export |
| RAG | `artifacts/rag/<job>/` (log) | — |

Another run's data, listing the whole bucket, the `datasets` bucket and deletes are
**refused**. If no identity can be obtained from STS, the job **does not start**
(`failed` / `infrastructure`, with the cause in the message); it never falls back to
root silently. The identity lasts `SCOPED_CREDENTIALS_TTL_HOURS` (default 72 hours) for
evaluation, export and RAG, and `SCOPED_CREDENTIALS_TRAINING_TTL_HOURS` (default
168 hours) for training. A running identity is not renewed, so the training lifetime
must not be shorter than your longest training run. `S3_CREDENTIAL_MODE=root` restores
the old behaviour, and the worker logs a warning once.

> The job images must contain the `training/common/reporter.py` that reads the session
> key. If you build the images yourself from an older checkout, rebuild them with
> **`make build-training-all build-export`** (this includes `akort/rag-index` for RAG):
> an older image cannot write to S3 with a temporary identity.

**Network egress (`ALLOW_TRAINING_EGRESS`, default `true`).** Set it to `false` and job
containers run on the `akort_isolated` network. Compose defines this network with
`internal: true`: it has no default gateway, so a container cannot reach the internet.
The only services on it are MinIO, MLflow and the API (no Postgres, no Redis). Hugging
Face runs in offline mode (`HF_HUB_OFFLINE=1`, `TRANSFORMERS_OFFLINE=1`), so the base
model must already be in the shared HF cache (`akort_hf-cache`); the preflight check
reports a model that is not in the cache as an error before the job is queued.
Publishing to the HF Hub (an export) always goes to the internet. If the network is
missing or is not `internal`, the worker does not start the job.

```bash
docker network inspect akort_isolated --format '{{.Internal}}'   # -> true
docker network inspect akort_isolated \
  --format '{{range .Containers}}{{.Name}} {{end}}'                  # minio, mlflow, api
```

To put a model into the cache, run the job once with `ALLOW_TRAINING_EGRESS=true`, or
copy the `hub/models--<org>--<name>/` directory into the `akort_hf-cache` volume.

---

## 3. Images and disk space

Once the services are up, `./run.sh --nvidia` gets the training, export and inference
images. For a release it pulls them (about 20 GB to download the first time); for a
commit between releases, or with `./run.sh --build`, it builds them here
([install guide](../install.md#prebuilt-images)). `make images` does the same without
starting anything.

**Check where Docker keeps them first.** Pulled job images take about 45 GB on disk;
building them takes about 60 GB with the build cache, more on the NGC base. Docker 29
keeps image layers and the build cache **in containerd's store**
(`/var/lib/containerd`); `data-root` in `daemon.json` moves only volumes and container
records. If the root partition is small (common on Arch, with a separate `/home`), move
both to the large disk, otherwise the first training image fills the root
(`no space left on device`):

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

`version = 4` is the containerd 2.4 format (`containerd config default | head -1`). On an
existing install, skip the `daemon.json` line; `nvidia-ctk` keeps the other settings in
the file. The pacman cache also grows on the root (CUDA packages are 2 GB or more): run
`sudo pacman -Sc`, and install `pacman-contrib` for
`sudo systemctl enable --now paccache.timer`.

To build the images by hand:

```bash
make build-training       # base + LLM SFT + classification + embedding + merge
make build-training-all   # the above + preference, NER, vision, tabular, audio
make build-export         # includes llama.cpp (GGUF) and vLLM
```

The **Unsloth** images for the LLM LoRA templates are optional and built separately; they
are not part of `build-training-all` because of their license (§5.7):
`make build-training-unsloth` builds `akort/training-llm-sft-lora-unsloth:1`,
`akort/training-llm-orpo-lora-unsloth:1` and
`akort/training-llm-continued-pretrain-unsloth:1`.

To try the container path quickly, build **only `make build-training`** first. It is
enough for the first run; build the rest later.

Notes:

- `TRAINING_BASE` picks the base: `pytorch` (x86_64 default) or `ngc` (RTX 50xx, DGX
  Spark). A pip constraints file protects the base's torch family, so no later
  `pip install` can replace the CUDA build of torch.
- The build context is the repository root. The root `.dockerignore` keeps `volumes/`,
  virtual environments and `node_modules` out; without it, tens of GB would be sent to
  the daemon.
- The GGUF image does **not install** llama.cpp's converter requirements file, because
  it downgrades torch to 2.2.1+cpu; only `gguf-py` is installed.
- The platform **never pulls** an image when it starts a job. The names in the allowlist
  are local tags (`akort/<name>:1`), which `./run.sh` creates when it pulls or builds the
  images. If an image is missing, the job fails with "the image is not on this machine,
  build it".

### 3.1 Training from a container worker (Docker-out-of-Docker)

The worker is a container and writes the job directory to its own file system
(`/workspaces/<run>`). The Docker daemon that starts the training container, however,
sees the **host** file system. Binding the same path would make the daemon mount an
empty, root-owned host directory: training would not find `config.json` and could not
write to `output/`. Akort uses one of two modes instead:

| Mode | How | When |
|---|---|---|
| Volume (default) | The run's subdirectory of the **same** `akort_workspaces` volume is mounted into the training container (`VolumeOptions.Subpath`, Docker Engine 26 or later). The container sees only its own run | `make up-gpu` |
| Host directory | `AKORT_DATA_DIR=/srv/akort` (absolute path); the job directory is mounted into the worker at the **same** path as on the host and bound directly. Postgres, Redis, S3, the HF cache and checkpoints also live under this directory | `AKORT_DATA_DIR` in `.env` + `./run.sh` (the only option on Engine < 26) |

Prepare the host directory mode once (uid 1000 is the user of the worker and of the
training container):

```bash
sudo install -d -o 1000 -g 1000 /srv/akort/{workspaces,hf-cache,checkpoints}
sudo install -d /srv/akort/{postgres,redis,s3}
```

The Hugging Face cache (the `akort_hf-cache` volume or `/srv/akort/hf-cache`) is mounted
into the training container as `/cache/hf`, and `HF_HOME` points to it: a model is
downloaded once, and later runs reuse it.

### Check 2: the images are in place

```bash
for name in $(scripts/images.sh --list jobs); do
  docker image inspect "akort/$name:1" >/dev/null 2>&1 || echo "missing: akort/$name:1"
done
```

No output means all 19 job images are there: 12 training and evaluation images, 5 export
and RAG images, and the two inference engines (`akort/inference-vllm`,
`akort/inference-llamacpp`). The llama.cpp engine is needed only for GGUF sessions; build
it with `make build-inference-llamacpp`. `make build-training-unsloth` adds 3 more images
that are not in this list. `backend/tests/test_image_allowlist_makefile.py` checks that
the allowlist and the Makefile define the same set. The node reports in its heartbeat
which Unsloth images are ready, and the summary of the training form shows which backend
will run when `auto` is selected.

---

## 4. Start it

```bash
./run.sh --nvidia
```

This applies the migrations, creates the demo data and waits until the services are
healthy. Because the profile is written to `.env`, later `make up`, `make backup` and
`scripts/restore.sh` use the same layers (base + gpu); `make profile` shows them.

### Check 3: the system is healthy

```bash
curl -s localhost:8000/health/ready        # all four dependencies must be true
./scripts/compose.sh ps
```

The `worker-gpu` container must be **running**. Unlike on a Mac, you do not start a host
worker. The GPU layer sets both `worker-gpu` and `worker-cpu` to `local-docker` (export
and RAG start their containers from the `cpu` queue).

### Check 4: the worker reaches Docker and the container path works

```bash
./scripts/compose.sh exec worker-gpu python -c "import docker; c=docker.from_env(); print(c.ping(), c.api.api_version)"
# -> True 1.4x   (the same for worker-cpu)

make smoke-train-docker          # tiny-random Llama, 5 steps, with the platform's own provider
```

`smoke-train-docker` starts a real training container **from inside** `worker-gpu` and
checks, in order: the Docker socket, that the image is local and in the allowlist, the
training network, the job directory volume and Docker API 1.45 or later, the HF cache and
the NVIDIA runtime. It then verifies that the container sees the `config.json` the worker
wrote and writes its output where the worker will find it, and that the model is
downloaded into the shared cache. Finally it reads back that the container started
hardened: private IPC, all Linux capabilities dropped, `no-new-privileges`, a process
limit and a read-only root. Use `CPU=1` to try it without a GPU. Host directory mode
(`AKORT_DATA_DIR`) comes from the profile automatically. The hardening settings are the
`JOB_*` entries in `.env.example`; turn the read-only root off with
`JOB_READ_ONLY_ROOTFS=false` only while debugging.

Interface: **http://localhost:8080** (`https://<server>` if open to the network; for the
internal CA see [install.md](../install.md#tls)) · `admin@example.com` and the
`SEED_ADMIN_PASSWORD` from `.env`.

### Check 5: the platform sees the GPU

Open the **Infrastructure** page. The node shows your card; on the reference workstation:

```
GPU model  : NVIDIA GeForce RTX 4060
VRAM       : 8188 MB
Driver     : <version>    CUDA: <version>
Status     : Online
```

If `gpu_model` is empty or `backend` is wrong, telemetry cannot be read; check
`docker logs akort-worker-gpu-1`.

### Host agent (Linux)

On Linux, containers reach the agent through `host.docker.internal`, which is the
docker0 bridge address (for example 172.17.0.1); they cannot reach an agent bound to
127.0.0.1. On Linux `make agent` picks the docker0 address, and there the agent **does
not start without a token** (`.env` → `HOST_AGENT_TOKEN`). In the firewall, accept port
9109 only from docker0.

If `backend/.venv` exists, the agent runs with its Python (`psutil` and `pynvml` are
installed there by `make setup-backend`). Otherwise the system `python3` is used. Arch's
system Python refuses `pip install` (PEP 668), so install the packages with pacman:
`sudo pacman -S python-psutil python-nvidia-ml-py`. Without `pynvml` the agent runs but
shows **no** GPU at all; `make agent` prints this as a warning.

```bash
make agent-once                              # measure once: the card must be in the "gpus" list
make agent                                   # continuous; Infrastructure → source "host-agent"
```

---

## 5. First-run checklist

Go through these in order; each one builds on the previous one. On the reference
workstation every step passed, as did 4-bit QLoRA with both bitsandbytes and Unsloth,
the isolated network (`ALLOW_TRAINING_EGRESS=false`), ASR, audio and image
classification in containers, and a real restore from a backup
(`scripts/restore.sh --yes`, see [backup.md](../backup.md)). The automatic retry after a
CUDA out-of-memory error also worked end to end: the job failed with OOM, and the retry
with half the batch completed.

### 5.1 A real QLoRA run

**Training → New training run**

```
Template      : llm-sft-lora
Dataset       : Cybersecurity SFT (instruction)
Base model    : Qwen2.5 0.5B Instruct
Configuration : DO NOT CHANGE THE DEFAULTS
```

On a Mac you would set `quantization: none`. Here you do not need to: the default `auto`
picks bf16 LoRA if the model fits in bf16 and `4bit-nf4` (QLoRA) if it does not, and
`paged_adamw_8bit` works too. On an 8 GB card, models of 3B and larger fall back to
QLoRA.

**Expected:** the loss goes down, the checkpoint is written to MinIO, and the run shows up
in MLflow if you turned MLflow on.

### 5.2 Cancel a running run

While the run is going: **Cancel run** → type its name → enter a reason.

**Expected:** the container finishes the current step, writes a checkpoint and the
status becomes `cancelled`. It is not killed by force.

### 5.3 Resume from a checkpoint

On the run you cancelled: **Resume from checkpoint** → the last checkpoint.

**Expected:** the new run starts from that step and completes.

### 5.4 A configuration over capacity is not queued

Break it on purpose: `max_seq_length: 4096`, `per_device_batch_size: 8`, a 7B model.

**Expected:** the preflight check shows the red zone, **Queue run** is locked and a
concrete suggestion appears (such as "lower `max_seq_length` to 1024").

### 5.5 Orphan detection

While a run is going:

```bash
docker restart akort-worker-gpu-1
```

**Expected:** within a minute the job becomes `orphaned`, appears in the
**Infrastructure → Disconnected jobs** list, and **Resume** is offered. On the reference
workstation the job was `orphaned` 6 seconds after the worker restarted, no job container
was left behind, and the resumed run continued from step 43 to step 600.

### 5.6 The mock provider runs the same flow

In the `nvidia` profile, the GPU layer (`infra/docker-compose.gpu.yml`) pins
`COMPUTE_PROVIDER=local-docker` for the API and the workers, so writing `mock` in `.env`
has no effect. Turn on mock without the GPU layer and without touching `.env`:

```bash
AKORT_PROFILE=demo COMPUTE_PROVIDER=mock ./scripts/compose.sh up -d api worker-gpu worker-cpu
# when you are done, go back to the normal layers:
./scripts/compose.sh up -d api worker-gpu worker-cpu
```

**Expected:** the same flow runs end to end and no container is started. The versions it
produces get the **DEMO** badge (`is_mock`) and **cannot be promoted**: the promote gate
refuses them with `mock_version`. If no target model name (`fine_tuned_model_name`) is
given, no version is created, as with the real provider. Mock replays a recorded run, so
`max_steps` is not applied.

### 5.7 Unsloth backend (faster LLM LoRA / QLoRA)

The LLM templates (`llm-sft-lora`, `llm-orpo-lora`, `llm-continued-pretrain`) have a
**Training backend** field in the form:

| Choice | What happens |
|---|---|
| `auto` (default) | **Unsloth** if the node has an NVIDIA GPU (sm_70+) and the Unsloth image, quantization is `4bit-nf4` or `none`, and the architecture is supported (llama, mistral, qwen2/3, gemma, phi3, cohere). Otherwise it runs with Hugging Face; the preflight check states the reason. |
| `hf` | Always Transformers + PEFT. |
| `unsloth` | If Unsloth cannot run, the job is **not queued**; the preflight check states the reason and the fix (for example `make build-training-unsloth`). |

The choice is made when the job is created and is stored on the job. The badge on the
run page and the evidence tab (`training_backend` and the `unsloth` and `unsloth_zoo`
versions) show which backend ran.

**What stays the same** with Unsloth:

- The tokenizer and data processing; the tokenization preview stays valid.
- Checkpoints, early stopping and generation samples.
- The saved adapter is in the standard PEFT format; evaluation and every export work the
  same way.

**What changes:**

- The base model is loaded with Unsloth's kernels, and Unsloth does the gradient
  checkpointing.
- The fast LoRA path is used only when `lora_dropout: 0`. A dropout left empty becomes 0
  with Unsloth (0.05 with Hugging Face); if you set a value above 0 by hand, the
  preflight check offers a one-click fix.
- 8-bit quantization always runs with Hugging Face.

First check:

```bash
make build-training-unsloth                         # after build-training + build-training-preference
make smoke-train-docker t=llm-sft-lora UNSLOTH=1    # real container, real Unsloth
cd backend && .venv/bin/python -m pytest tests_live/test_live_unsloth.py -q
```

The live module checks that:

- SFT QLoRA, ORPO (starting from the SFT version) and continued pretraining run with
  Unsloth.
- The catalogue model is **not redirected** to the `unsloth/...-bnb-4bit` repository.
- The loss goes down and stays in the same band as a Hugging Face run with the same
  configuration.
- The Unsloth adapter is merged by the standard merge export.
- Speed and peak memory can be written to a file with `AKORT_UNSLOTH_PERF_OUT`.

Dependencies: the whole platform runs on the same versions as Unsloth
(`transformers==5.17.0`, `peft==0.21.2`, `trl==1.13.0`, `bitsandbytes==0.50.2`). The one
deliberate difference is `datasets`: 5.1.0 in the base, 4.8.5 in the Unsloth image
(Unsloth 2026.10 requires `datasets<5`; this does not affect the adapter format). The
Unsloth image adds `unsloth==2026.10.2` and `unsloth_zoo==2026.10.2`, and
`training/docker/verify_unsloth.py` checks that they are consistent during the build. On
x86 with the `pytorch` base (torch 2.6.0), `xformers==0.0.29.post3` is installed; with
`TRAINING_BASE=ngc` it is not, as in NVIDIA's Spark recipe.

**License (read before you build the images):**

- The `unsloth` package (checked at version 2026.9.11) is mostly Apache-2.0, but its core
  also contains **AGPL-3.0-only** files: `models/_custom_dtype.py`,
  `models/_uma_safetensors.py`, `models/_remote_code_buffers.py`,
  `dataset_num_proc.py`, `kernels/moe/`.
- `unsloth_zoo` is LGPL-3.0-or-later; its `pad_token.py` is AGPL-3.0-only.
- The Unsloth Studio (`studio/`) and CLI (`unsloth_cli/`) shipped in the package are
  AGPL-3.0. Training does not use them, and they are deleted from the image
  (`verify_unsloth.py --prune-extras`).
- Akort uses Unsloth unmodified, only to train inside your install. The images are not
  published and Unsloth is not offered as a network service. Even so, **check the
  license with your legal team before you use it in an organisation**.
- This is why the images are optional. On an install without them, `auto` always picks
  Hugging Face and nothing else changes.

Network and model source:

- `use_exact_model_name=True` turns off both Unsloth's redirect of the model name to the
  `unsloth/…` repository **and** its download of the mapping table from GitHub. This was
  verified in the package source.
- The model is loaded only from the source in the catalogue (HF or a local path).
- No packages are installed at run time.

### 5.8 The live test suite

The live tests run on the host, from the backend virtual environment. Arch's system
Python (3.14) cannot install some of the pinned dependencies (there are no 3.14 wheels
for `pydantic-core` and `asyncpg`), so set up the environment with Python 3.11:

```bash
python -m venv ~/.local/share/uv-tool && ~/.local/share/uv-tool/bin/pip install uv
UV=~/.local/share/uv-tool/bin/uv
$UV python install 3.11
$UV venv --python 3.11 backend/.venv
$UV pip install --python backend/.venv/bin/python -r backend/requirements-dev.txt -r backend/requirements-extra.txt
```

Then run the modules one by one
(`cd backend && .venv/bin/python -m pytest tests_live/test_live_<module>.py`). Do not
open two sessions at the same time: a lock stops the second one. If the demo accounts
are turned off, the tests create temporary `qa-live-*` accounts. Some tests check results
with an independent calculation (accuracy, embeddings, merged model, GGUF); on a Mac these
use the host environment, here they run inside the training, RAG and GGUF images,
without network access. On the reference workstation every module passes; the skipped
tests depend on conditions such as a running host agent or sample data in the demo
project.

**Limits of a small machine** (reference workstation: 15 GB of RAM, 8 GB card):

- The RAG module puts the most pressure on memory; free RAM dropped to 2.9 GB. Each job
  container gets a host RAM limit based on the free memory when it starts
  (`TRAINING_JOB_MEMORY_LIMIT_MB=-1`: free memory minus 1.5 GB, at least 2 GB). A job
  that goes over stops in its own cgroup and closes with **Out of host RAM**
  (`host_oom`), and the rest of the machine is not affected. Without this limit, a RAG
  indexing job once grew to 8 GB and was killed by the kernel OOM killer, and MinIO could
  not use its disk for 35 seconds. Jobs that started with 8.1 GB free got a 6.6 GB limit.
  With little RAM, a browser or another large application shrinks the share left for
  jobs.
- The Gemma3-based Turkish embedding model of the RAG tests
  (`test_index_turkish_embedding_v3`, on CPU) does not fit in the 5.7 GB limit there and
  stops in its own cgroup; the test only records whether it could load.
- During builds, pip downloads sometimes stall at 200–400 KB/s even on a fast connection.
  Restarting the build fixes it.
- The desktop holds 0.5–0.9 GB of the card. The vLLM check picks its share from the free
  memory at that moment. The preflight check, however, does not see other processes that
  share the card; it subtracts only the platform's own sessions.
- The preflight memory formula was calibrated by measuring on the reference card
  (Qwen2.5-0.5B, bf16 LoRA). Without that calibration the estimate was about a quarter of
  the real value: the logit tensor (152k vocabulary) is the largest term. The measurement
  points are in `backend/tests/test_vram_measured_formula.py`.

### 5.9 What an 8 GB card can train

Measured on the reference card (RTX 4060, 8 GB), with openly downloadable models of the
same size instead of the gated Llama 3.2 1B/3B. LLM SFT, 4-bit QLoRA, LoRA r16
(attention+mlp), batch 1, gradient checkpointing on, samples at full length. The **real
limit** was found by increasing the length in the container until OOM (a single step,
with a 5 GB host RAM limit). The **Platform** column is the peak the card held in a real
10-step training run through the platform, with the desktop's share subtracted.

| Model | Parameters | Vocabulary | Real limit: HF | Real limit: Unsloth | Allowed by preflight (HF / Unsloth) | Platform, 1,024 tokens (HF / Unsloth) |
|---|---|---|---|---|---|---|
| Gemma 3 1B | 1.0B | 262k | — | 4,096 (2.9 GB) | 1,024 / 1,024 | 6,522 / 3,222 MB |
| Qwen3-1.7B | 2.0B | 152k | 1,024 (5.2 GB) | 16,384 (3.1 GB) | 1,024 / 2,048 | 5,634 / 2,684 MB |
| Qwen2.5-3B | 3.1B | 152k | 1,024 (6.2 GB) | 16,384 (4.7 GB) | 1,024 / 2,048 | 6,862 / 3,924 MB |
| Phi-3.5-mini | 3.8B | 32k | 4,096 (7.0 GB) | 8,192 (3.5 GB) | 4,096 / 4,096 | 4,462 / 3,492 MB |
| Qwen3-4B-2507 | 4.0B | 152k | 1,024 (6.7 GB) | 12,288 (5.6 GB) | refused / 1,024 | — / 4,818 MB |
| Mistral 7B v0.3 | 7.2B | 32k | 512 | 512 | 512 / 512 | 6,414 / 5,484 MB (512) |
| Qwen3-8B | 8.2B | 152k | cannot load | does not fit even at 512 | refused / refused | — |

More platform runs: Phi-3.5-mini at 4,096 tokens, HF 7,528 MB and Unsloth 3,916 MB;
Qwen3-1.7B with Unsloth at 2,048 tokens, 3,904 MB; Qwen2.5-3B with Unsloth at 2,048
tokens, 4,866 MB. In none of the 14 platform runs was the preflight estimate below the
peak seen on the card (the closest: Phi-3.5 HF at 4,096 tokens, estimate 7,617 MB, real
7,528 MB).

The table is a guide for other cards, not a promise: the limits grow with free card
memory and, for Unsloth, with host RAM. The catalogue entries for these models carry the
configurations measured here.

**How to read it:**

- Vocabulary size decides a lot. On the Hugging Face path, the Qwen models with a 152k
  vocabulary stay at 1,024 tokens because of the logit tensor and the fp32 embedding;
  Phi with a 32k vocabulary reaches 4,096, and Mistral 7B trains at 512 tokens. In
  Qwen3-8B the two separate embedding and output matrices (about 1.2 GB each) do not fit
  on the card next to the 4-bit weights.
- Unsloth opens 4 to 16 times longer context on the same card: it moves activations to
  host RAM and computes the loss without the full logit tensor. The price is host RAM.
  On the 15 GB reference machine (about 5 GB per job with the desktop open), Qwen3-1.7B
  and Qwen2.5-3B hit the RAM limit at 24k tokens, and Phi-3.5 and Qwen3-4B at 12–16k,
  before the GPU ran out. Unsloth also allocates RAM at load time based on
  `max_seq_length`, so a job that asks for a very long context can close with
  `host_oom`.
- For Qwen3-4B the refusal on the HF path is conservative: in reality it fits in about
  7.3 GB.

**How the preflight check handles Unsloth and host RAM:**

- Unsloth has its own formula: a GPU estimate and a host RAM estimate
  (`host_ram_tight` / `host_ram_exceeded`, with a `max_seq_length` that fits as the
  suggestion). For SFT and continued pretraining the length cap is 32,768. The formula
  is in the in-app guide, *Training parameters → VRAM estimate*.
- **`lora_dropout` decides memory.** A dropout above 0 turns off Unsloth's fused LoRA
  kernels, and the GPU cost per token grows 2.5 to 3.6 times (Qwen3-1.7B at 16K tokens:
  3.0 GB with dropout 0, 5.2 GB with 0.05). The "real limit" column above was measured
  with dropout 0. That is why the default is empty and depends on the backend: 0 with
  Unsloth, 0.05 with Hugging Face. If you set a value above 0 by hand, the first
  suggestion for a borderline Unsloth estimate is to set the dropout to 0.
- **Memory freed after loading the model is returned.** The platform loads the model by
  its full name (a bf16 checkpoint) and converts it to 4-bit, and glibc keeps large
  freed buffers unless told otherwise. Job containers therefore get
  `MALLOC_MMAP_THRESHOLD_=131072` (`TRAINING_JOB_MALLOC_MMAP_THRESHOLD`). On the
  reference machine, the Unsloth job of Qwen3-1.7B had stopped with `host_oom` even at
  1,024 tokens with 5 GB free (automatic limit about 3.6 GB); with the setting, its
  anonymous memory went from 3.6 to 1.7 GB and the job completed. On the Hugging Face
  path, the anonymous memory peak during loading went from 2.7 to 0.5 GB.
- The layer boundaries moved to the host live in pinned memory, and PyTorch rounds that
  buffer up to a power of 2 (Qwen3-4B at 4,096 tokens: 20 MB becomes 32 MB); the
  formula counts this. Checked through the platform with the desktop open and 4.2–5.0 GB
  free: all 4 jobs that got a host RAM warning were stopped, and the jobs without a
  warning completed (Qwen3-1.7B at 1,024 and 8,192 tokens, dropout 0.05; the GPU
  estimate was 1.56 and 1.70 times the real value).
- On the reference machine with the desktop open, host RAM, not the GPU, limits
  Unsloth's long context: about 8K tokens for Qwen3-1.7B and about 2K for Qwen3-4B. With
  the browser and other desktop applications closed, 16K and more become possible.

## 6. Exports

On this profile llama.cpp and vLLM ship inside the export images, so every export target
works. (On a Mac, `vllm-ready` is not available and GGUF needs llama.cpp installed on the
host.)

Pick a LoRA model version → **Exports**:

```
adapter-only        →  a few MB
merged-safetensors  →  full model
gguf (Q4_K_M)       →  produced with llama.cpp
vllm-ready          →  runs a vLLM loadability check
```

### Check 6: the GGUF file works

The GGUF file must load in llama.cpp and produce a reply:

```bash
# download the artifact, then:
llama-cli -m model-Q4_K_M.gguf -p "Merhaba" -n 40 -no-cnv
```

GGUF export is **refused** for a classification model (such as BERT), because that path
uses `AutoModelForCausalLM`. This is deliberate, and the refusal says why.

---

## 7. Troubleshooting

| Symptom | Cause | Fix |
|---|---|---|
| `Failed to initialize NVML: Driver/library version mismatch` | The driver was updated without a reboot | `reboot` |
| `could not select device driver "nvidia"` | `nvidia-ctk` was not run | `sudo nvidia-ctk runtime configure --runtime=docker && sudo systemctl restart docker` |
| `permission denied` (docker.sock) | The user is not in the `docker` group | `usermod -aG docker $USER`, log in again |
| The image build fills the root disk (`no space left on device`, path `/var/lib/containerd/...`) | Building needs about 60 GB; Docker 29 keeps images in the containerd store, and `data-root` does not move it | Move containerd's `root` to the large disk (§3); `docker builder prune` |
| A job stays `queued` | `worker-gpu` is down | `./scripts/compose.sh ps`, `docker logs akort-worker-gpu-1` |
| `exit code 2` (OOM) | Not enough VRAM | The automatic retry with smaller settings runs once; after that, lower `max_seq_length` and the batch size |
| The GPU looks empty in Infrastructure | Telemetry cannot be read | Make sure the worker started with `--gpus all` |
| `worker.docker_unreachable` in the worker log | The proxy (`docker-proxy`) is not running or cannot read the socket | `./scripts/compose.sh ps docker-proxy`; `./scripts/compose.sh up -d docker-proxy worker-gpu worker-cpu`; proxy log: `./scripts/compose.sh logs docker-proxy` |
| A job fails with "Image not found on this machine" | The job image was neither pulled nor built (the platform does not pull images when it starts a job) | `make images`, or build it: `make build-training-all build-export` |
| The code was updated but a job or session behaves the old way, or a vLLM session fails with `PermissionError: '/cache/engine/...'` | `compose.sh up --build` builds only the API, the workers and the web image; the training, export and inference images stay old (an older vLLM image has no cache directory) | Run `./run.sh` to get the job images of the new version. If you build them yourself and `training/**/Dockerfile*` changed, rebuild the image concerned: `make build-export` (includes vLLM), and `make build-training-all` for training. With an old vLLM image without the label, the platform does not mount the cache volume, and the session opens without a cache |
| A job fails with "Docker API ... needs at least API 1.45" | Docker Engine < 26 | Update Docker, or set `AKORT_DATA_DIR` in `.env` |
| `no kernel image is available for execution on the device` | RTX 50xx (sm_120) on the default CUDA 12.4 base | `make build-training-all build-export TRAINING_BASE=ngc` |
| `make up-gpu` gives `unauthorized` / `manifest unknown` for MinIO | An old compose file with the `quay.io/minio` image | Update the repository (`pgsty/minio`), or set `.env` → `MINIO_IMAGE=<mirror>` |
| The model is downloaded again on every run | The shared HF cache is not mounted | Check that `TRAINING_HF_CACHE_VOLUME` is set (`./scripts/compose.sh config`); run `make smoke-train-docker` |

---

## Quick command summary

```bash
git clone https://github.com/Yaman-yagiz/akort.git && cd akort
git checkout "$(git describe --tags --abbrev=0)"   # latest release, with prebuilt images
docker run --rm --gpus all nvidia/cuda:12.4.1-base-ubuntu22.04 nvidia-smi
./run.sh --nvidia            # random secrets in .env, gets the images; --lan for the local network
curl -s localhost:8000/health/ready
make smoke-train-docker
# → http://localhost:8080
```

To build the images on the machine instead of pulling them, use `./run.sh --nvidia
--build`. On an RTX 50xx they are built on the NGC base without any extra flag.
