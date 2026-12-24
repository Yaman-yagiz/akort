# NVIDIA DGX Spark

[Türkçe](dgx-spark.tr.md)

This guide sets up an NVIDIA DGX Spark as an Akort server for a team, with the `spark`
install profile. The container mechanics (Docker-out-of-Docker, the socket proxy, the job
directory, the HF cache, MinIO) are the same as on any Linux machine with an NVIDIA card
and are described in [nvidia-linux.md](nvidia-linux.md); read that page first. This page
covers what is specific to the Spark: unified memory and the guards that keep a job from
freezing the machine, the arm64 images on NVIDIA's NGC base, the server layout, and a
verification checklist.

Everything here was tested on the DGX Spark described on
[Test environments](../test-environments.md), and the measured numbers come from that
machine. A newer DGX OS or driver can change details, so on a new install go through the
checklist in §8 in order and stop at the first step that fails. §10 lists what the code
assumes about the machine. The comparison with plain TRL and vLLM in
[benchmarks.md](../benchmarks.md) was measured on the x86 reference workstation, not on
the Spark.

---

## 1. Why containers

Docker is the path NVIDIA supports on the DGX Spark: DGX OS comes with Docker and the
NVIDIA Container Toolkit, the NGC PyTorch and vLLM images are published for arm64, and
NVIDIA's fine-tuning playbook runs in an NGC container with pip. Every control plane
image Akort uses has an arm64 build (checked against the image manifests).

What the Spark needs, and what Akort does about it:

| On the Spark | What Akort does |
|---|---|
| The default training base (`pytorch/pytorch`) is amd64 only, and `bitsandbytes==0.45.0` has no aarch64 wheel | The job images are built on NGC `pytorch:25.11-py3` with `requirements-train-ngc.txt` (bitsandbytes 0.50.2); `make build-training-spark` builds them on the machine |
| An amd64-only vLLM base with a fixed `gpu_memory_utilization=0.85` would not run, or would take memory the system needs | `vllm/vllm-openai:v0.28.0` (amd64 and arm64; the version in NVIDIA's deployment guide); the ratio is **computed** from free memory, with an upper bound of 0.5 |
| On GB10, NVML reports memory as "Not Supported" | Each telemetry field is read on its own, with a unified-memory fallback in the agent, the worker and the node record (§7) |
| On unified memory, running out of memory can lock up the host | A per-process CUDA ceiling, a cgroup limit for CPU jobs, and earlyoom set up by hand (§4) |
| The memory budget is larger than any discrete card's | The `max_vram_mb` field accepts up to `TRAINING_MAX_VRAM_MB_LIMIT` (1 TiB); the GB10 hardware profile has 124,542 MiB (MemTotal measured on DGX OS 7.6) |
| Training, GGUF conversion and RAG share one memory pool | **Single lane and memory ledger**: every job that starts a container goes through the GPU queue (`UNIFIED_MEMORY_SINGLE_LANE`); the queue has 6 slots (`GPU_WORKER_MAX_JOBS=6`), and a job starts only if its estimated memory fits the budget, otherwise it waits (`services/admission.py`). A start gate on MemAvailable comes on top (§4) |
| The preflight check and the Hardware page must agree on capacity | One source: measured memory × one ratio (0.75 on unified memory) |

**Alternatives.** `local-process` on the host starts faster on the Spark, but you lose
isolation and image-based reproducibility, and it has the same unified memory problems,
so use it only for development. k3s or Kubernetes is needless complexity for one or two
Sparks: Akort has no provider for it, and NVML problems are reported in the device plugin
and DRA driver on GB10.

---

## 2. Architecture: one Spark as a team server

A team uses one Spark for training, benchmarking, development and export
([ADR-0014](../ADR/0014-single-machine-and-install-profiles.md)), with the `spark`
install profile (`./run.sh --spark`).

```
 Team (local network) ──HTTPS──> [ Spark : DGX OS 7.x, Docker + NVIDIA CTK ]
   :443 web (API under /api/)  ·  :9443 S3 API proxy (signed downloads)
   :8080 only redirects to https; internal CA (make certs)
                          │  api · worker-gpu / worker-cpu → docker-proxy (docker.sock, read-only)
                          │  postgres(pgvector) · redis · minio · mlflow   (127.0.0.1)
                          │  earlyoom (host) · host agent (docker0 + token)
                          └─ training/evaluation/export/RAG containers
                               (NGC arm64 base) — IN A SINGLE LANE (GPU queue, 6 slots);
                               those that fit the memory ledger run side by side, the rest wait
                               job directory: the run's subdirectory of the workspaces volume
                               HF cache: shared volume (/cache/hf)
                               per-process CUDA ceiling (0.75; with several slots, 1.3 times
                               the job's own reservation, whichever is smaller)
 Memory (124,542 MiB measured): operating system share 12,288 MB + platform base
 8,192 MB are subtracted; the remaining ~104,062 MB is the shared budget of jobs and sessions.
 Disk (4 TB recommended): /srv/akort/{s3,hf-cache,workspaces,postgres}
 (.env: AKORT_DATA_DIR); backups OUTSIDE the machine (NAS/USB).
```

Only the web container (nginx) is open to the local network: the interface on 443, the
S3 API proxy on 9443, and 8080, which only redirects. MinIO's plain port (9000), MLflow,
the MinIO console, Prometheus, Alertmanager and Grafana listen only on `127.0.0.1`; reach
them through an SSH tunnel. Add the internal CA to each team computer once
([install.md](../install.md#tls)).

**MLflow** is an optional mirror and is off by default
([ADR-0019](../ADR/0019-optional-mlflow.md)): `MLFLOW_TRACKING_URI=` is empty in
`.env`. To turn it on, set it to `http://mlflow:5000` and run `./scripts/compose.sh up -d`.
Runs are kept in Postgres either way.

**Monitoring** is optional too. Set `COMPOSE_PROFILES=monitoring` in `.env` to run
Prometheus, Alertmanager and Grafana with the platform (`make up-monitoring` starts them by
hand); the install script generates `ALERT_WEBHOOK_TOKEN`. Prometheus scrapes the API and
evaluates four alert rules. Alertmanager forwards a firing alert to the platform, and the
platform sends it out as an `alert.firing` / `alert.resolved` webhook event. To get
notifications, add a webhook in **Settings → Webhooks** that subscribes to these events
and has an empty scope (in-app guide, *Inference*).

**Alternative: the control plane on a separate machine.** If a memory lockup on the Spark
must not also take down the database and the queue, Postgres, Redis, MinIO, MLflow and
the web service can move to a separate x86 machine, and the Spark becomes only a GPU
worker. This needs a compose file with only the worker services
(`infra/docker-compose.worker.yml`), and the services must be reachable over the network
with TLS and credentials. Akort does **not** ship this yet. On a single team server, the
single lane, the memory ledger (§4) and earlyoom manage this risk.

**Inference sessions for development.** A session opened from the Inference page (vLLM,
`akort/inference-vllm:1`) shares the same pool as training. The session holds its memory
share (`gpu_memory_utilization`; on unified memory, the KV cache only as large as needed),
and this share is taken from the memory ledger's budget: a new session is rejected with
`memory_budget_full` if it does not fit the budget together with the reservations of
running jobs. While a session is open, the CUDA ceiling of a job that starts cannot
exceed `1 − share − 0.05`; if the remaining share is below 0.15, the job is rejected with a
reason. With the ledger active on unified memory, the total share of sessions cannot
exceed 0.8 (0.5 with a single slot). A session closes by itself at the end of its TTL.
Serving models to a whole organisation (a separate vLLM service, earlyoom, the port 8000
layout) is outside this scope (ADR-0014).

---

## 3. Hardware facts

From NVIDIA's documentation and the test machine; check your own with the commands in
§8 A.

| Topic | Value |
|---|---|
| CPU | 20 Arm cores (10× Cortex-X925 + 10× Cortex-A725), **aarch64** |
| GPU | Blackwell GB10, compute capability **12.1 (sm_121)** |
| Memory | 128 GB LPDDR5X **unified**, 273 GB/s; about **119.7 GiB** visible to the operating system |
| Software | DGX OS 7.x, driver 580.x, CUDA 13.0 (check with `cat /etc/os-release`, `nvidia-smi`) |
| NVML | `nvidia-smi` shows "Memory-Usage: **Not Supported**"; `nvmlDeviceGetMemoryInfo` → NotSupported; per-process GPU memory is listed |
| `cudaMemGetInfo` | "free" = MemFree; counts the page cache as used, so it reads lower than the real value |
| OOM | `cudaMalloc` succeeds until the driver has no room left; cgroups (`docker --memory`) do **not limit** CUDA; the host can lock up and need a power cycle |
| sm_120 → sm_121 | 12.0 binaries are compatible with sm_121; NGC `TORCH_CUDA_ARCH_LIST` "… 12.0+PTX" |
| Disk | 1 TB or 4 TB NVMe; **1 TB is tight for this platform** |

Images: `nvcr.io/nvidia/pytorch:25.11-py3` (CUDA 13.0.2, PyTorch 2.10.0a0, Python 3.12;
the tag of NVIDIA's Spark "Fine-Tune with PyTorch" playbook, matching the CUDA 13.0.2 of
DGX OS 7.5) and `vllm/vllm-openai:v0.28.0` (the engine version pinned by the DGX Spark
deployment guide). Both are published for linux/amd64 and linux/arm64 (checked against
the manifests). Record their sizes with `docker system df` after the first pull.

---

## 4. Unified memory and machine freezes

> **On the Spark, a job that runs out of memory can freeze the whole machine instead of
> raising a Python `OutOfMemoryError`.** Nothing responds, SSH included; the only way out
> is a power cycle. Because the control plane runs on the same machine (§2), the
> database, the queue and other running jobs go down as well.

Why: the GPU and the CPU share the same ~119.7 GiB. `cudaMalloc` succeeds until the
driver has no room left, and cgroups (`docker --memory`, `MemoryMax`) do not count CUDA
allocations. The container's `OOMKilled` flag is not set, so the platform's OOM detection
and automatic downscaling do not run. vLLM's default `gpu_memory_utilization` leaves no
share for the operating system.

Protections the platform applies (the Spark layer turns them on; a value with the same
name in `.env` wins):

| Protection | Setting (Spark default) | Effect |
|---|---|---|
| Per-process CUDA ceiling | `TRAINING_CUDA_MEMORY_FRACTION=0.75` | Each training, evaluation, RAG and export process calls `torch.cuda.set_per_process_memory_fraction(0.75)` before the model is loaded (`training/common/memory_guard.py`). Going over → `OutOfMemoryError` → exit 2 → job `oom`, and the automatic downscale is tried |
| vLLM ratio | `VLLM_GPU_MEMORY_UTILIZATION=0.5` (upper bound) + `TRAINING_HOST_MEMORY_RESERVE_MB=12288` | The vllm-ready check asks for `min(0.5, CUDA ceiling, (MemAvailable − 12 GB) / MemTotal)`; if there is no room, it does not start and gives a clear error |
| Start gate | `TRAINING_MIN_MEM_AVAILABLE_MB=16384`, `TRAINING_MEMORY_WAIT_SECONDS=900` | If the host does not have 16 GB of free memory, the container is not started; it waits at most 15 minutes, then the job is `failed` with a reason |
| cgroup limit for CPU jobs | `TRAINING_CPU_JOB_MEMORY_LIMIT_MB=49152` | If a job that does not ask for a GPU (GGUF conversion loads the full model in fp16 in CPU memory; RAG embeddings) goes over 48 GB, its container is `OOMKilled` and the host does not lock up. It replaces the automatic host RAM limit (`TRAINING_JOB_MEMORY_LIMIT_MB=-1`, applied to every job on a discrete GPU); GPU jobs get no cgroup limit on unified memory |
| One job in the `cpu` queue | `CPU_WORKER_MAX_JOBS=1` | Two GGUF conversions do not drain the same pool |
| **Single lane** | `UNIFIED_MEMORY_SINGLE_LANE=true` | Every job that starts a container (training, evaluation, export, RAG) goes to the GPU queue, so the CPU queue cannot drain the pool outside the ledger. Without it, training (0.75 × memory) and a GGUF conversion in the CPU queue (48 GB) could start at the same time, and together (~140 GB) they would exceed the machine. Each ceiling fits on its own (ceiling + 12 GB share ≤ 124,542 MiB) |
| **Memory ledger** | `GPU_WORKER_MAX_JOBS=6`, `ADMISSION_PLATFORM_BASE_MB=8192` | At most 6 jobs in the GPU queue; each job reserves its estimate × 1.1 before it starts. If running reservations + open session shares + the new reservation exceed the budget (124,542 − 12,288 − 8,192 = 104,062 MB), the job waits in the **Waiting for memory** stage and starts by itself when room frees up. A job that can never fit the budget does not wait; it is rejected with a reason. Each job's CUDA ceiling is 1.3 times its own reservation (not above 0.75), so a job that goes over its estimate brings down only itself, with OOM |
| Preflight capacity | measured MemTotal × 0.75 | A configuration estimated above ~90 GB is not queued; the Hardware page shows the same number |

**Limits of the ceiling (by design):** it covers only torch's allocator. cuBLAS and cuDNN
workspaces, NCCL, libraries outside torch and vLLM's separate engine process are not
counted, which is why the ratio is not set close to 100%. The ceiling is a **seat belt**,
not a memory budget.

On the host, set up earlyoom yourself (the platform cannot do this):

```bash
sudo apt install earlyoom
# Kill the largest process when MemAvailable drops below 5% (before a lockup)
echo 'EARLYOOM_ARGS="-m 5 -s 100 -r 60 --avoid ^(sshd|systemd|dockerd|containerd)$ --prefer ^(python|python3)$"' \
  | sudo tee /etc/default/earlyoom
sudo systemctl enable --now earlyoom
```

Operating notes:

- Before a large model loads, the page cache makes `cudaMemGetInfo` show a low value;
  NVIDIA's playbooks suggest `sync; echo 3 | sudo tee /proc/sys/vm/drop_caches` when
  needed. It is not a permanent fix.
- In the first tries, keep `max_steps` small and the model at 8B or below. Do not move to
  a large model before you have lowered the ceiling (`TRAINING_CUDA_MEMORY_FRACTION=0.2`)
  and seen the OOM path give exit 2 **without a lockup** (§8 steps 10 and 20).

---

## 5. Step-by-step install

### 5.1 System

```bash
cat /etc/os-release; uname -m                       # DGX OS (based on Ubuntu 24.04), aarch64
nvidia-smi                                          # 580.x, "Memory-Usage: Not Supported" is expected
docker version --format '{{.Server.Version}} {{.Server.APIVersion}}'   # Engine >= 26 (API >= 1.45)
docker info | grep -i -A3 runtime                   # an nvidia entry may be missing; --gpus still works
df -h / /var/lib/docker                             # 4 TB recommended
sudo usermod -aG docker "$USER"                     # start a new login session
```

On DGX OS, `--gpus` works through the NVIDIA Container Toolkit's hook even when Docker
lists no `nvidia` runtime; the GPU check in §8 step 6 is what counts.

Install earlyoom as in §4. Swap: run `swapon --show` and note the DGX OS default; on
unified memory, swap delays a lockup but does not prevent it.

### 5.2 Repository and `.env`

```bash
git clone https://github.com/Yaman-yagiz/akort.git && cd akort
./scripts/init_env.sh --profile spark [--host spark-01.lan]
```

The script creates `.env` (`./run.sh --spark` does the same on its first run):

- `AKORT_PROFILE=spark`, `COMPUTE_PROVIDER=local-docker`, `DOCKER_GID`.
- `SECRET_KEY`, the Postgres, MinIO and Grafana passwords, `HOST_AGENT_TOKEN`,
  `ALERT_WEBHOOK_TOKEN` and the first admin password are **random**. The admin password is
  printed once.
- Serving the local network: `AKORT_LAN_BIND=0.0.0.0`, `AKORT_TLS=1`,
  `S3_PUBLIC_ENDPOINT=https://<server>:9443`, `CORS_ORIGINS=https://<server>`,
  `ENVIRONMENT=prod`. On the first start, a CA and a server certificate are created under
  `volumes/tls/`. `REDIS_PASSWORD` is random too. The application does not start with a
  default or weak secret.
- `SEED_DEMO_USERS=false`: no demo accounts with known passwords.

To keep persistent data on a separate disk, add `AKORT_DATA_DIR=/srv/akort` to `.env`;
the layer is then added to every command ([install.md](../install.md)).

Job containers do not get the MinIO root credentials: each job gets a time-limited STS
credential that is authorised only for its own prefixes (`S3_CREDENTIAL_MODE=scoped`,
`SCOPED_CREDENTIALS_TTL_HOURS=72`, and `SCOPED_CREDENTIALS_TRAINING_TTL_HOURS=168` for
training; raise it on the Spark for training runs that take days). To cut off internet
access, set `ALLOW_TRAINING_EGRESS=false`: jobs run on the `akort_isolated` network, which
is `internal: true`, and models are read only from the shared HF cache. Details and
verification commands: [nvidia-linux.md §2.4](nvidia-linux.md#24-s3-identity-and-network-egress-of-job-containers).

You do not need to touch the `GPU_VRAM_TOTAL_MB=8188` line: the Spark layer takes the
planning budget from `SPARK_GPU_VRAM_TOTAL_MB` (default 93,406), and the preflight check
uses the memory the worker measures. If `DEFAULT_HARDWARE_PROFILE` is empty, the layer
picks `dgx-spark-gb10-128gb`.

### 5.3 Images

For a release, `./run.sh --spark` pulls the prebuilt arm64 job images (about 26 GB to
download the first time). To build them on the Spark instead, run
`./run.sh --spark --build`, or:

```bash
make build-training-spark
```

This target stops if `uname -m` is not `aarch64`: building the NGC arm64 images under
emulation on x86 is not practical. With `TRAINING_BASE=ngc` it selects:

| Variable | Value |
|---|---|
| `TORCH_BASE_IMAGE` | `nvcr.io/nvidia/pytorch:25.11-py3` (the tag of NVIDIA's Spark fine-tuning playbook) |
| `TRAIN_REQUIREMENTS` | `requirements-train-ngc.txt`: torch, numpy and scipy are not pinned (NGC's own are used), bitsandbytes **0.50.2** (GB10), transformers, peft, accelerate and datasets the same as on x86 |
| `VLLM_BASE_IMAGE` | `vllm/vllm-openai:v0.28.0` (the same in all profiles; the export check and the inference session use the same engine) |

A pip constraints file (`training/docker/pin_base_torch.sh`) protects the base's torch
family: no later `pip install` can change the CUDA build of torch, and a conflict makes
the build fail with a clear message. In the NGC Ubuntu 24.04 images, uid 1000 belongs to
the `ubuntu` user; `training/docker/ensure_trainer_user.sh` replaces it with `trainer`
(the same uid as the worker, for the shared job directory and cache). The GGUF image does
**not install** llama.cpp's converter requirements file (it downgrades torch to
2.2.1+cpu); only `gguf-py` is installed. If your organisation has a mirror:
`make build-training-spark NGC_PYTORCH_IMAGE=... NGC_VLLM_IMAGE=...`.

When the target finishes, it prints the architecture of each `akort/*` image: all must be
`arm64`.

Before you build, on any machine (x86 included), run `scripts/check_arm64_wheels.sh`. It
runs pip's resolver with `--dry-run` against an aarch64 target and checks that every
dependency of the API (Python 3.11) and of the NGC training stacks (base, embedding,
image, audio, preference, tabular; Python 3.12) has an aarch64 wheel. Run it again after
you change a pinned version. The aarch64 wheel of `bitsandbytes` 0.50.2 is tagged
`manylinux_2_24`.

**Unsloth images** are optional and, because of their license, not part of this target
(see [nvidia-linux.md §5.7](nvidia-linux.md#57-unsloth-backend-faster-llm-lora--qlora)).
Once you have checked the license, build them with
`make build-training-unsloth TRAINING_BASE=ngc`: `akort/training-llm-sft-lora-unsloth:1`
and the images of the other two LLM templates.

- The build follows NVIDIA's DGX Spark Unsloth recipe: NGC PyTorch base, `unsloth` and
  `unsloth_zoo` installed with `--no-deps`, no xformers.
- `training/docker/verify_unsloth.py` checks consistency during the build.
- When **Training backend** is `auto` in the form, the Spark picks Unsloth.
- For models up to 30B, `quantization: none` (16-bit LoRA) with Unsloth is recommended:
  with 128 GB of unified memory, 4-bit only slows training down.
- First check: `make smoke-train-docker t=llm-sft-lora UNSLOTH=1`.
- End to end: `pytest tests_live/test_live_unsloth.py`.

### 5.4 Starting up

```bash
./run.sh --spark         # base + gpu + spark (+ datadir); includes migrations and seed
make agent               # separate terminal or service: docker0 address + token
make smoke-train-docker  # try the container path end to end
```

Because the profile is written to `.env`, later `./run.sh`, `make up`, `make backup` and
`scripts/restore.sh` use the same layers (see them with `make profile`).

---

## 6. What the Spark layer sets (`infra/docker-compose.spark.yml`)

| Setting | Value | Why |
|---|---|---|
| `platform` | `linux/arm64` (all services) | So that an image for the wrong architecture does not silently fall back to emulation |
| `DEFAULT_HARDWARE_PROFILE` | `dgx-spark-gb10-128gb` (if empty) | Capacity follows GB10 when there is no measurement |
| `GPU_VRAM_TOTAL_MB` | `${SPARK_GPU_VRAM_TOTAL_MB:-93406}` | Planning budget and default for `max_vram_mb` |
| `TRAINING_CUDA_MEMORY_FRACTION` | 0.75 | §4 |
| `VLLM_GPU_MEMORY_UTILIZATION`, `TRAINING_HOST_MEMORY_RESERVE_MB` | 0.5, 12288 | §4 |
| `TRAINING_MIN_MEM_AVAILABLE_MB`, `TRAINING_MEMORY_WAIT_SECONDS` | 16384, 900 | §4 |
| `TRAINING_CPU_JOB_MEMORY_LIMIT_MB` | 49152 | §4 |
| `CPU_WORKER_MAX_JOBS` | 1 | §4 |
| `UNIFIED_MEMORY_SINGLE_LANE` | true | Every job that starts a container (training, evaluation, export, RAG) goes to the GPU queue and through the memory ledger. Each of the ceilings above fits on its own (ceiling + 12 GB share ≤ 124,542 MiB); `test_every_spark_job_fits_alone_and_jobs_never_overlap` enforces this |
| `GPU_WORKER_MAX_JOBS` | 6 | Number of slots in the GPU queue; the memory ledger decides how many jobs actually run side by side (§4). Jobs waiting for memory and session starts also hold a slot |
| `COMPUTE_PROVIDER`, GPU reservation | from the gpu layer | worker-gpu and worker-cpu use `local-docker` |

The upper bound of the `max_vram_mb` field is the `TRAINING_MAX_VRAM_MB_LIMIT` setting
(1,048,576), well above the Spark's budget. If `GPU_VRAM_TOTAL_MB` exceeds this limit, the
API stops at startup and says why.

---

## 7. Telemetry (GB10)

- **Infrastructure page:** GPU `NVIDIA GB10`, memory ≈ MemTotal (~122,500 MB), driver
  and CUDA filled in (CUDA in the `13.0` format), `unified_memory=true`, `backend=cuda`.
- **VRAM gauge:** on unified memory, "used" is the usage of the system pool
  (MemTotal − MemAvailable), and the source is recorded as
  `memory_source = unified-system-memory`. Per-process GPU memory, the only memory
  information NVML gives on GB10, is in the `process_memory_mb` field.
- Utilisation, temperature and power are read **independently** of memory, so an
  unsupported memory query does not drop them. Only NVML explicitly saying
  "Not Supported" counts as unified memory; any other error (a lost GPU) leaves the
  memory value **unknown** instead of making one up.
- **Hardware page:** with the agent (docker0 + token), the source is `host-agent`, the
  profile shows `backend=cuda`, `unified_memory=true` and compute capability `12.1`. The
  API container does not see the GPU: without the agent, the profile the Spark layer
  chose, `dgx-spark-gb10-128gb` (source `configured`), is used.

---

## 8. Verification checklist

Each step depends on the one before; stop at a step that fails and report it.

**Results on the DGX Spark used for testing.** Steps 1–4, 6–8, 12, 14–25 and 27–32 passed,
and all live test modules passed (skipped tests depend on conditions). Steps 9–11 were not
run by hand; bitsandbytes and the CUDA ceiling were exercised through the platform's own
tests instead. earlyoom (step 5) was not installed on that machine, and step 26 needs two
Sparks. Measured along the way:

- Training range: bf16 LoRA from 1.5B to 32B (at 32B, peak ~69 GB, lowest free memory
  40 GB) and 72B with 4-bit QLoRA (peak 56.4 GB against an estimate of 56.2 GB,
  107 tokens/s). The machine did not lock up in any run.
- OOM path (step 20): the GPU worker was started with the shell variable
  `TRAINING_CUDA_MEMORY_FRACTION=0.1` (12 GB). Loading a 7B model in bf16 failed with
  `oom` (exit 2) and the host stayed up; the retry completed with 4-bit. A job that fails
  while loading moves to 4-bit; its sequence length is not shortened. Without the shell
  variable the worker went back to 0.75, and `.env` did not change.
- Orphan detection (step 21): `docker restart akort-worker-gpu-1` while training was at
  step 65 made the job `orphaned` within 4 seconds, with a message and a **Resume**
  suggestion; the resumed job went from the checkpoint at step 50 to step 400.
- Concurrency (step 23): a GGUF export requested during training waited in the queue for
  3 min 11 s, started when training ended and finished in 20 s. The two jobs did not
  overlap; the lowest free memory was 112.9 GB.
- Disk (step 24): 14% used. Backup (step 25): the backup and the restore drill passed
  while data was being written; the restore took 94 s.

**A. System and driver**

1. `cat /etc/os-release; uname -m` → DGX OS based on Ubuntu 24.04, `aarch64`.
2. `nvidia-smi` → driver 580.x, CUDA 13.0, "Memory-Usage: Not Supported" (expected).
   `nvidia-smi --query-gpu=name,compute_cap --format=csv` → `NVIDIA GB10, 12.1`.
3. `grep -E 'MemTotal|MemAvailable' /proc/meminfo` → record the total (about 119.7 GiB
   on the test machine). The GB10 profile (124,542 MiB) and the default
   `SPARK_GPU_VRAM_TOTAL_MB` come from this value, so report a large difference.
4. `df -h / /var/lib/docker`; `docker compose version`; `cat /etc/docker/daemon.json`;
   `docker info | grep -i -A3 runtime`; `docker version` (API ≥ 1.45);
   `stat -c %g /var/run/docker.sock`.
5. `swapon --show`; earlyoom installed and enabled (§4).

**B. Container and GPU**

6. `docker run --rm --gpus all nvcr.io/nvidia/cuda:13.0.1-base-ubuntu24.04 nvidia-smi`.
7. NVML behaviour (with the worker image, `--gpus all`): `nvmlDeviceGetMemoryInfo` →
   NotSupported **is expected**; record what `GetUtilizationRates`, `GetTemperature`,
   `GetPowerUsage` and `GetComputeRunningProcesses` return
   (`backend/app/services/nvml_telemetry.py` expects this; report it if it differs).
8. `docker run --rm --gpus all --ipc=host nvcr.io/nvidia/pytorch:25.11-py3 python -c "import torch;
   print(torch.__version__, torch.cuda.get_device_capability(), torch.cuda.mem_get_info());
   a=torch.randn(8192,8192,device='cuda',dtype=torch.bfloat16); print((a@a).float().norm())"`.
9. In the same container, `pip install "bitsandbytes==0.50.2"` + `python -m bitsandbytes`;
   load tiny-random Llama with `load_in_4bit` and run 5 LoRA steps; check with
   `pip list | grep torch` that torch **did not change**.
10. Memory limit test: an allocation over the limit set with
    `torch.cuda.set_per_process_memory_fraction(0.2)` must raise `OutOfMemoryError`, and
    the host must **not** become unresponsive. (Do **NOT** try an unlimited ~400 GB
    allocation.)
11. cgroup test (for information): a 12 GB CUDA allocation in a `--memory=8g` container.
    Does it avoid `OOMKilled`, as the sources say it will? Record the result.
12. vLLM: Qwen2.5-0.5B with `vllm/vllm-openai:v0.28.0`, `--gpu-memory-utilization 0.3`;
    watch `watch -n1 grep MemAvailable /proc/meminfo` during startup. Then in the platform:
    Inference → New session (Qwen2.5-0.5B, default settings) → when it is ready, chat, run
    the capacity measurement (1/4/8) and download the report zip; with the session open,
    start a training run and check in the job log that the CUDA ceiling went down
    (`MTP_CUDA_MEMORY_FRACTION`).
13. llama.cpp: build the CPU `llama-quantize`, run `convert_hf_to_gguf.py` on a tiny
    model and get a reply with `llama-cli`.

**C. Platform**

14. `make build-training-spark` (or the pulled images) → every `akort/*` image is
    `arm64`; record the total size with `docker system df`.
15. `make up-spark`; `curl -s localhost:8000/health/ready`; check that the buckets were
    created (`./scripts/compose.sh logs api | grep s3.bucket`; there is no separate
    `minio-init`).
16. **No** `worker.docker_unreachable` in the worker log; also
    `./scripts/compose.sh exec worker-gpu python -c "import docker; c=docker.from_env();
    print(c.ping(), c.api.api_version)"` → `True`, API ≥ 1.45 (the same for
    `worker-cpu`).
17. `make smoke-train-docker` → `PASSED`: the job directory and the HF cache are verified
    on the real daemon, and bitsandbytes is tried with 4-bit. The output must include the
    line `Hardening applied` (private IPC, `cap_drop ALL`, `no-new-privileges`,
    process limit, read-only root). If an image tries to write to the read-only root and
    fails (for example `/root/.cache`), you can set `JOB_READ_ONLY_ROOTFS=false` in `.env`
    for a while to debug; the other hardening stays on. The lasting fix is to move the
    path the image writes to `/tmp` or `$HOME`.
18. Infrastructure page: GPU `NVIDIA GB10`, memory ~119.7 GiB, `unified_memory=true`,
    driver and CUDA filled in, the telemetry chart updating. Hardware page: profile
    source `host-agent` or `configured`, backend `cuda`, compute capability 12.1.
19. Training: `llm-sft-lora`, Qwen2.5-0.5B, `4bit-nf4`, `max_steps=20`. The container log
    shows `[memory_guard] CUDA memory cap: fraction 0.75`; the model downloads to the
    shared cache and does not download again on the second run; the loss goes down, the
    checkpoint is in S3 and, if MLflow is on, the run is there. Repeat with `none-bf16`;
    the preflight capacity matches the Hardware page.
20. OOM path: `TRAINING_CUDA_MEMORY_FRACTION=0.1` in `.env`, `make up-spark`, a large
    `max_seq_length` → exit 2, `oom`, an automatic downscale retry is created;
    **the host stays up**. Then delete the line (it goes back to 0.75).
21. Cancel, resume from checkpoint and orphan detection (`docker restart <worker-gpu>`):
    [nvidia-linux.md §5.2–5.5](nvidia-linux.md#52-cancel-a-running-run).
22. Export chain: adapter-only, merged-safetensors, gguf (Q4_K_M, a reply with
    `llama-cli`), vllm-ready (the result shows `gpu_memory_utilization` ≤ 0.5 and how it
    was chosen, with no host lockup), the huggingface-hub target ONLY with a version that
    is not ready (it must be blocked), bundle-zip; RAG indexing.
23. Concurrency: while training runs, queue a GGUF export and
    `watch grep MemAvailable /proc/meminfo`. If free memory is below 16 GB, the worker
    log must show `local_docker.waiting_for_memory`; if the GGUF container goes over
    48 GB, it must fail with `OOMKilled` (not the host).
24. Disk: after 5 runs, `docker system df`, the sizes of `/srv/akort/*` (or the volumes),
    the 85% threshold, and that workspaces are cleaned up.
25. Backup: `make backup` + `make restore-drill b=backups/<time>` (mc is not needed).

**D. Two Sparks (if you have them)**

26. `ibdev2netdev`, the QSFP link speed (200 Gb/s), and the NCCL `all_reduce_perf` test
    from NVIDIA's `connect-two-sparks` playbook. For information only: Akort does not use
    two Sparks together yet (§11).

**E. Feature check (`make spark-check`)**

On NVIDIA, `make spark-check` first runs `make smoke-train-docker` (step 17), then
`tests_live/test_live_new_features.py`. The module also runs on a Mac; on the Spark, the
difference is that the engines run in containers. Because the install creates no demo
accounts, the tests use the admin account (`.env` → `SEED_ADMIN_EMAIL` /
`SEED_ADMIN_PASSWORD`) to create temporary `qa-live-researcher@` and `qa-live-viewer@`
accounts. Their passwords are generated at random in each session and are not written
anywhere; at the end of the session the accounts are deactivated. If you changed the admin
password in the interface: `AKORT_ADMIN='email:password' make spark-check`. Stop at a
failing test and report it:

27. **Embedding and reranking session** (ADR-0016): the `bge-m3` and
    `bge-reranker-v2-m3` sessions open in the `akort/rag-index:1` image, with the
    `pooling` engine. The image must contain `serve_pooling.py` (rebuild it with
    `make build-training-spark` if you build your own images). The embedding has 1024
    dimensions, and text that is closer in meaning scores as more similar; reranking puts
    the relevant document on top; a chat request to the embedding session gets
    `inference_wrong_engine` (409).
28. **Chat with documents:** pick an index in the interface and ask a question. The
    sources and **Source support** show under the answer. The query vector in the
    session matches the one in evaluation (on the Mac used for testing, 150 of 150
    queries gave the same order).
29. **The instruction-following test** completes 12 checks against a vLLM session without
    errors. While the session is open, the training pre-check reports
    `inference_sessions_reserve_memory` and takes the session's share off the capacity.
30. **The instruction-following guard** generates text during training on CUDA: the
    `eval/instruction_pass_rate` metric starts with the base model (step 0). If the guard
    stops the run, you keep the checkpoint of the last state that passed. In 4-bit QLoRA,
    the copy kept in memory is the LoRA weights (the base stays 4-bit).
31. **Grounding:** `POST /api/v1/rag/grounding` flags a number that is not in the sources.
    **Source support** shows in the **Answer quality** panel of the end-to-end RAG
    evaluation.
32. **Queue priority:** with two training runs in the queue, the one with the smaller
    `priority` value (set through the API) starts first; **Queue position** shows this.
    The test holds the GPU with one job, puts two jobs with priority 500 and 10 behind
    it, and checks that 10 starts first.

Also worth checking on the Spark, because the NGC base differs from the x86 one:

- Triton finds a C compiler in the NGC image (gcc is added to the x86 base).
- `make build-training-unsloth` passes its version check, and
  `make smoke-train-docker UNSLOTH=1` (with SmolLM2-135M) passes.
- The vLLM share is computed correctly on unified memory.
- Audio classification learns with the default settings (the loss goes below ln 4).
- Without the agent, the Hardware page shows the GB10 from the worker's measurement.

---

## 9. Known risks

| Risk | Likelihood | Impact | Mitigation |
|---|---|---|---|
| Host lockup on unified memory | High (large model, wrong batch size, vLLM) | Critical | The §4 protections, the single lane and memory ledger, earlyoom; if needed, separate the control plane (§2, alternative) |
| Allocations the ceiling does not cover (cuBLAS, NCCL, the vLLM engine process) | Medium | Lockup | Do not raise the ratio above 0.75; the vLLM ratio is computed separately |
| No peak VRAM measurement from NVML | Certain | Calibration picks up noise from the shared pool | A run's peak is recorded with the pool usage from before the job subtracted; changes caused by other processes during the run are still included. Not done yet: `torch.cuda.max_memory_reserved()` from the reporter (§11) |
| 273 GB/s memory bandwidth | Certain | Training and decoding large models is slow | Set expectations; serve from a separate machine |
| Disk: NGC PyTorch ~9.6 GB + vLLM image (compressed; about 2× unpacked) + 20 images + HF cache (Qwen3.6 NVFP4 ~20 GB) | High (on the 1 TB model) | The 85% threshold is crossed early | 4 TB; separate data directories with `AKORT_DATA_DIR`; retention |
| Driver/CUDA drift: the NGC tag can be newer than the host CUDA | Medium | JIT or feature errors | Keep the playbook's tag (25.11, CUDA 13.0.2) pinned; try an upgrade with steps 8–9 first |
| Future of the MinIO community fork | Certain | Security patches may stop | Move to an S3-compatible alternative ([nvidia-linux.md §2.3](nvidia-linux.md#23-minio-image)) |
| Docker access from the worker | Low | A compromised worker can start containers | The socket is attached only to the read-only `docker-proxy`; exec, build and system endpoints are closed. Not done yet: rootless Docker or a separate executor |

---

## 10. Assumptions to confirm

The code relies on these points about the Spark. The checklist steps in brackets confirm
them. On the DGX Spark used for testing, the checklist run summarized in §8 confirmed most
of them; earlyoom (item 11) was not installed there. Confirm them again after a DGX OS,
driver or NGC upgrade.

1. On the NGC 25.11 base, the `requirements-train-ngc.txt` install finishes without
   conflicts; `pip` does not change torch or torchvision; the `protobuf<6` downgrade does
   not break NGC components.
2. transformers 5.27.1, peft 0.22.0, trl 1.13.0 and accelerate 1.15 train with PyTorch
   2.10 (NGC); datasets 5.1.0 causes no problems. (The checklist ran with transformers
   5.17.0 and peft 0.21.2, not yet with these versions.) The Unsloth image keeps
   transformers 5.17.0 and datasets 4.8.5. The Unsloth image (`unsloth==2026.10.2`) builds, `verify_unsloth.py` passes, and
   `make smoke-train-docker UNSLOTH=1` and `tests_live/test_live_unsloth.py` pass.
3. bitsandbytes 0.50.2 runs 4-bit NF4 and `paged_adamw_8bit` on GB10 (steps 9, 17).
4. `ensure_trainer_user.sh` removes `ubuntu` in the NGC PyTorch and vLLM images and
   creates `trainer` (uid 1000); NGC's entry script works with this.
5. On GB10, `torch.cuda.set_per_process_memory_fraction` raises `OutOfMemoryError` for an
   allocation over the limit without locking up the host (steps 10, 20).
6. NVML on GB10 really returns utilisation, temperature, power and the process list, and
   the memory error has the code `NVML_ERROR_NOT_SUPPORTED` (3) (step 7).
7. `/proc/meminfo` inside a container shows the host value (no LXCFS). The telemetry
   fallback, the start gate and the vLLM ratio depend on this.
8. Docker volume subpaths (API ≥ 1.45) work with the Docker version on DGX OS; if not,
   set `AKORT_DATA_DIR` in `.env`.
9. peft 0.18.1 installs in `vllm/vllm-openai:v0.28.0`; with vLLM 0.28, the `LLM(...)` API
   matches the export script, and the `vllm serve` flags (`--moe-backend`,
   `--language-model-only`, `--speculative-config`, `--attention-backend`) match the
   inference session's flag list (`training/inference/serve.py`). A session opens with
   the Qwen3.6 preset, and chat and the capacity measurement (1/4/8) pass.
10. llama.cpp (pinned commit) builds on aarch64 with `GGML_NATIVE=OFF`, and its GGUF
    output also loads on x86.
11. The earlyoom setting kills training processes before a lockup.
12. The memory values (0.75, the 16 GB gate, the 12 GB share, 48 GB, 0.5) are first safe
    values; tune them from measurements on your machine.
13. The `pgsty/minio` arm64 image works (buckets, backup, restore drill).

---

## 11. Not done yet

| Item | Notes |
|---|---|
| Capabilities by profile and architecture | Decide capabilities by hardware profile and architecture instead of backend (Blackwell fp8, no flash-attn on aarch64, GPTQ/AWQ/HQQ marked "not verified"); take `usable_memory_fraction` from measurement |
| Peak VRAM without NVML | The reporter should report `torch.cuda.max_memory_reserved()` periodically |
| A wider smoke test | Export (adapter, merged, GGUF) and RAG indexing steps in the smoke test; a GPU runner in CI |
| Worker-only compose file | `infra/docker-compose.worker.yml`: only the workers, with remote Postgres, Redis, S3 and MLflow over TLS (the §2 alternative); not needed for a single team server |
| NVFP4 and TensorRT-LLM export | TensorRT-LLM is already available as a session engine (`engine: auto \| vllm \| tensorrt-llm`); on the Spark, build its image on the NGC base: `make build-inference-trtllm TRTLLM_BASE_IMAGE=nvcr.io/nvidia/tensorrt-llm/release:1.2.1`. Still to do: run the capacity measurement for the same model on both engines on a Spark and see what `auto` decides, and a Blackwell NVFP4 / TensorRT-LLM export target |
| GPU metrics in Grafana | DCGM exporter + Grafana (GB10 support in DCGM must be verified first) |
| Two Sparks | `torchrun`/FSDP, ConnectX-7 RoCE, NCCL. Multi-node training makes sense only with two Sparks cabled with ConnectX-7. Pairing a Spark with an x86 desktop does not: over Wi-Fi the test network measured about 28 ms and 27 MB/s, and the two machines have different architectures. Choosing cards within one machine already works (ADR-0018) |
| Serving to an organisation | A separate, always-on vLLM service with quotas, monitoring and earlyoom (ADR-0014). Inference sessions for development (session, chat, capacity measurement, evaluation against a session, report) are available |
