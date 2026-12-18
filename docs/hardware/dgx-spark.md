# NVIDIA DGX Spark — Install and Verification Guide

[Türkçe](dgx-spark.tr.md)

> **Status (2026-10-16):** The platform was installed on a DGX Spark and used by the team.
> Most of the checklist in §8 passed on the real machine on 2026-10-13/14
> (the status note at the start of §8 says which steps were verified and which are still open);
> the comparison with plain TRL/vLLM is in [benchmarks.md](../benchmarks.md). Since 2026-10-14 the GPU
> queue has 6 slots and the **memory ledger** runs jobs side by side according to the
> memory budget (§4). The first version of this guide (2026-09-26) was verified only with code,
> unit tests, `docker compose config` and registry queries. On a new
> Spark install, apply §8 in order again; stop at a step that fails and
> report it. §10 lists the points that stand as assumptions in the code.
>
> Read `nvidia-linux.md` first: all the mechanics of the `local-docker` path (Docker-out-
> of-Docker, socket group, job directory, HF cache, MinIO) are there and
> apply to the Spark unchanged. This document covers only what is specific
> to the Spark.

---

## 1. Decision in brief

**Does Docker make sense? → Yes, with conditions.** Docker is the path NVIDIA
supports for the DGX Spark: Docker + NVIDIA Container Toolkit come preinstalled on DGX OS,
the NGC PyTorch/vLLM images are arm64, and the official fine-tune playbook runs with an NGC
container + pip. Every control plane image has an arm64
build (checked with the manifest).

Conditions met in this release:

| Code | Blocker | Status |
|---|---|---|
| S1 | Training base is amd64 only (`pytorch/pytorch`), `bitsandbytes==0.45.0` has no aarch64 wheel | ✅ `make build-training-spark`: NGC `pytorch:25.11-py3` + `requirements-train-ngc.txt` (bnb 0.50.2) |
| S2 | vLLM export base is amd64, `gpu_memory_utilization=0.85` is fixed | ✅ `vllm/vllm-openai:v0.28.0` (amd64 + arm64; the version from the deployment guide); the ratio is **computed** from free memory with an upper bound (0.5) |
| S3 | On GB10, NVML memory is "Not Supported" → the agent loses the GPU, telemetry is `None` | ✅ per-field attempts + unified memory fallback (agent + worker + node record) |
| S4 | On unified memory, OOM = host lockup | ✅ per-process CUDA ceiling + cgroup limit for CPU jobs; earlyoom by hand (§4) |
| S5 | `max_vram_mb le=80_000` (every job gets 422), profile 128×1024 MB | ✅ limit from a setting (1 TiB); profile 124 542 MiB (MemTotal, DGX OS 7.6) |
| S6 | Training + GGUF/RAG use the same pool at the same time | ✅ **single lane + memory ledger**: every job that starts a container goes through the GPU queue (`UNIFIED_MEMORY_SINGLE_LANE`); the queue has 6 slots (`GPU_WORKER_MAX_JOBS=6`) and each job starts if its estimated memory fits the budget, otherwise it waits (`services/admission.py`, 2026-10-14); plus a start gate (MemAvailable threshold) |
| M6 | Preflight and the Hardware page use different capacities | ✅ single source: measured memory × one ratio (unified 0.75) |

**Alternatives:** `local-process` on the host starts faster on the Spark,
but isolation and image-based reproducibility are lost, and it has the same
unified memory problems → development only. k3s/Kubernetes is
needlessly complex for 1–2 Sparks (no provider; NVML problems are reported in the device-plugin / DRA
driver on GB10).

---

## 2. Architecture: office server, everything on one Spark

A team uses the platform on its own server for training, benchmarking, development and
export ([ADR-0014](../ADR/0014-ofis-ici-tek-makine-ve-kurulum-profilleri.md)).
The target layout is one Spark: install profile `spark` (`./run.sh --spark`).

```
 Team (office network) ──HTTPS──> [ Spark : DGX OS 7.x, Docker + NVIDIA CTK ]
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
 Memory (124 542 MiB measured): operating system share 12 288 MB + platform base
 8 192 MB are subtracted; the remaining ~104 062 MB is the shared budget of jobs and sessions.
 Disk (4 TB recommended): /srv/akort/{s3,hf-cache,workspaces,postgres}
 (.env: AKORT_DATA_DIR); backups OUTSIDE (NAS/USB).
```

Only the web container (nginx) is open to the office network: the interface on 443, the S3 API proxy on 9443,
and 8080 only redirects. MinIO's plain port (9000), MLflow, the MinIO console,
Prometheus, Alertmanager and Grafana are only on `127.0.0.1`; reach them through an SSH tunnel. Add the
internal CA to each team computer once ([install.md](../install.md#tls)).

**MLflow (off since 2026-10-17):** an optional mirror ([ADR-0019](../ADR/0019-mlflow-istege-bagli.md)); `MLFLOW_TRACKING_URI=` is empty in `.env`. To turn it on: set `http://mlflow:5000` and run `./scripts/compose.sh up -d`. Past runs stay in Postgres.

**Monitoring (on since 2026-10-17):** `.env` has `COMPOSE_PROFILES=monitoring` and
`ALERT_WEBHOOK_TOKEN`. Prometheus scrapes the API and evaluates four alert rules.
Alertmanager forwards a firing alert to the platform, and the platform sends it out as an `alert.firing` /
`alert.resolved` webhook event. To get notifications, add a webhook in **Settings → Webhooks**
that subscribes to these events and has an empty scope
(in-app guide, *Inference*).

**Alternative (if needed): control plane on a separate machine.** If it is not acceptable that a memory
lockup on the Spark also brings down the database and the queue, Postgres, Redis,
MinIO, MLflow and web move to a separate x86 machine; the Spark becomes only a GPU worker.
This needs a compose file with only the worker services
(`infra/docker-compose.worker.yml`), and the services must be reachable over the network with TLS + credentials.
This release **does not have it**. For office use, the single lane, the memory ledger (§4) and
earlyoom manage this risk.

**Inference for development (in this release):** A session opened from the Inference page
(vLLM, `akort/inference-vllm:1`) shares the same pool as training. The session holds its memory share
(`gpu_memory_utilization`; on unified memory, the KV cache only as large as needed), and this share
is taken from the memory ledger's budget: a new session is rejected with `memory_budget_full` if it does not fit
the budget together with the reservations of running jobs. While a session is open, the
CUDA ceiling of a job that starts cannot exceed `1 − share − 0.05`; if the remaining share is below 0.15, the job is rejected with a reason.
With the ledger active on unified memory, the total share of sessions cannot exceed 0.8 (0.5 with a single slot).
A session closes by itself at the end of its TTL. Serving to organisations (a separate vLLM service, earlyoom, the port 8000 layout) is outside
this scope (ADR-0014).

---

## 3. Hardware facts (sourced, summary)

| Topic | Value |
|---|---|
| CPU | 20 Arm cores (10× Cortex-X925 + 10× Cortex-A725), **aarch64** |
| GPU | Blackwell GB10, compute capability **12.1 (sm_121)** |
| Memory | 128 GB LPDDR5X **unified**, 273 GB/s; ~**119.7 GiB** visible to the operating system |
| Software | DGX OS 7.x, driver 580.x, CUDA 13.0 (verify with `cat /etc/os-release`, `nvidia-smi`) |
| NVML | `nvidia-smi` "Memory-Usage: **Not Supported**"; `nvmlDeviceGetMemoryInfo` → NotSupported; per-process GPU memory is listed |
| `cudaMemGetInfo` | "free" = MemFree; counts the page cache as used → lower than the real value |
| OOM | `cudaMalloc` succeeds until the driver has no room left; cgroup (`docker --memory`) does **not limit** CUDA; the host can lock up and need a power cycle |
| sm_120 → sm_121 | 12.0 binaries are compatible with sm_121; NGC `TORCH_CUDA_ARCH_LIST` "… 12.0+PTX" |
| Disk | 1 TB or 4 TB NVMe — **1 TB is tight for this platform** |

Images: `nvcr.io/nvidia/pytorch:25.11-py3` (CUDA 13.0.2, PyTorch 2.10.0a0, Python 3.12;
the tag of NVIDIA's Spark "Fine-Tune with PyTorch" playbook, the same as DGX OS 7.5's CUDA
13.0.2) and `vllm/vllm-openai:v0.28.0` (the engine version pinned by the DGX Spark deployment
guide). Both are published for linux/amd64 + linux/arm64 (checked with the
manifest). Record their sizes with `docker system df` on the first pull.

---

## 4. Unified memory and machine freezes — EXPLICIT WARNING

> **On the Spark, a job that overflows memory can freeze the whole machine
> instead of raising a Python `OutOfMemoryError`.** Nothing responds, SSH included; the only way out
> is a power cycle. Because the control plane is on the same box (§2), the database, the queue and
> other running jobs go down as well.

Why: the GPU and the CPU share the same ~119.7 GiB. `cudaMalloc` succeeds until the driver
has no room left, and cgroup (`docker --memory`, `MemoryMax`) does not count CUDA
allocations; the container's `OOMKilled` flag is not set, and the platform's
OOM detection / automatic downscale loop does not run. vLLM's default
`gpu_memory_utilization` leaves no share for the operating system.

Protections the platform applies (the Spark overlay turns them on; a value set in `.env`
with the same name wins):

| Protection | Setting (Spark default) | Effect |
|---|---|---|
| Per-process CUDA ceiling | `TRAINING_CUDA_MEMORY_FRACTION=0.75` | Each training/evaluation/RAG/export process applies `torch.cuda.set_per_process_memory_fraction(0.75)` before the model is loaded (`training/common/memory_guard.py`). Overrun → `OutOfMemoryError` → exit 2 → job `oom`, automatic downscale is tried |
| vLLM ratio | `VLLM_GPU_MEMORY_UTILIZATION=0.5` (upper bound) + `TRAINING_HOST_MEMORY_RESERVE_MB=12288` | The vllm-ready check asks for `min(0.5, CUDA ceiling, (MemAvailable − 12 GB) / MemTotal)`; if there is no room it does not start and gives a clear error |
| Start gate | `TRAINING_MIN_MEM_AVAILABLE_MB=16384`, `TRAINING_MEMORY_WAIT_SECONDS=900` | If the host does not have 16 GB of free memory, the container is not started; it waits at most 15 min, then the job is `failed` with a reason |
| cgroup limit for CPU jobs | `TRAINING_CPU_JOB_MEMORY_LIMIT_MB=49152` | If jobs that do not ask for a GPU (GGUF conversion loads the full model in fp16 in CPU memory, RAG embeddings) go over 48 GB, the container is `OOMKilled` and the host does not lock up. It replaces the automatic host RAM limit (`TRAINING_JOB_MEMORY_LIMIT_MB=-1`, on every job with a discrete GPU); GPU jobs get no cgroup limit on unified memory |
| One job in the `cpu` queue | `CPU_WORKER_MAX_JOBS=1` | Two GGUF conversions do not drain the same pool |
| **Single lane** | `UNIFIED_MEMORY_SINGLE_LANE=true` | Every job that starts a container (training, evaluation, export, RAG) goes to the GPU queue; the CPU queue cannot drain the pool outside the ledger. Before, training (0.75 × memory) and a GGUF conversion in the CPU queue (48 GB) could start at the same time, and their total (~140 GB) exceeded the machine. Each ceiling fits on its own (ceiling + 12 GB share ≤ 124 542 MiB) |
| **Memory ledger** (2026-10-14) | `GPU_WORKER_MAX_JOBS=6`, `ADMISSION_PLATFORM_BASE_MB=8192` | At most 6 jobs in the GPU queue; each job reserves its estimate × 1.1 of memory before it starts. If running reservations + open session shares + the new reservation exceed the budget (124 542 − 12 288 − 8 192 = 104 062 MB), the job waits in the **Waiting for memory** stage and starts by itself when room frees up; a job that can never fit the budget does not wait, it is rejected with a reason. Each job's CUDA ceiling is 1.3 times its own reservation (not above 0.75): a job that goes over its estimate only brings itself down with OOM. |
| Preflight capacity | measured MemTotal × 0.75 | A configuration estimated above ~90 GB is not queued; the same number as on the Hardware page |

**Limits of the ceiling (by design):** it only covers torch's allocator.
cuBLAS/cuDNN workspaces, NCCL, non-torch libraries and vLLM's separate
engine process are outside it; this is why the ratio is not set close to 100%. The ceiling is a
**seat belt**, not a memory budget.

On the host side as well (the platform cannot do this; set it up by hand):

```bash
sudo apt install earlyoom
# Kill the largest process when MemAvailable drops below 5% (before a lockup)
echo 'EARLYOOM_ARGS="-m 5 -s 100 -r 60 --avoid ^(sshd|systemd|dockerd|containerd)$ --prefer ^(python|python3)$"' \
  | sudo tee /etc/default/earlyoom
sudo systemctl enable --now earlyoom
```

Operating notes:
- Before a large model loads, the page cache makes `cudaMemGetInfo` show
  a low value; NVIDIA's playbooks suggest `sync; echo 3 | sudo tee
  /proc/sys/vm/drop_caches` when needed. It is not a permanent fix.
- In the first tries, keep `max_steps` small and the model ≤ 8B; do not move to a large model
  before you have lowered the ceiling (`TRAINING_CUDA_MEMORY_FRACTION=0.2`) and seen the OOM path
  give exit 2 **without a lockup** (§8 steps 10 and 20).

---

## 5. Step-by-step install (office server, §2)

### 5.1 System

```bash
cat /etc/os-release; uname -m                       # DGX OS (based on Ubuntu 24.04), aarch64
nvidia-smi                                          # 580.x, "Memory-Usage: Not Supported" is expected
docker version --format '{{.Server.Version}} {{.Server.APIVersion}}'   # Engine >= 26 (API >= 1.45)
docker info | grep -i -A3 runtime                   # nvidia runtime is defined
df -h / /var/lib/docker                             # 4 TB recommended
sudo usermod -aG docker "$USER"                     # start a new login session
```

Install earlyoom as in §4. Swap: `swapon --show` (record the DGX OS default;
on unified memory, swap delays a lockup but does not prevent it).

### 5.2 Repository and `.env`

```bash
git clone https://github.com/Yaman-yagiz/akort.git && cd akort
./scripts/init_env.sh --profile spark [--host spark-01.ofis.lan]
```

The script creates `.env` (`./run.sh --spark` does the same on its first run):

- `AKORT_PROFILE=spark`, `COMPUTE_PROVIDER=local-docker`, `DOCKER_GID`.
- `SECRET_KEY`, the Postgres/MinIO/Grafana passwords, `HOST_AGENT_TOKEN`,
  `ALERT_WEBHOOK_TOKEN` and the first admin password are **random**. The admin password is printed on screen once.
- Opening to the office network: `AKORT_LAN_BIND=0.0.0.0`, `AKORT_TLS=1`,
  `S3_PUBLIC_ENDPOINT=https://<server>:9443`, `CORS_ORIGINS=https://<server>`,
  `ENVIRONMENT=prod`. On the first start, a CA and a server certificate are created under
  `volumes/tls/`. `REDIS_PASSWORD` is random too.
  The application does not start with a default or weak secret.
- `SEED_DEMO_USERS=false`: no demo accounts with known passwords.

To put persistent data on a separate disk, add `AKORT_DATA_DIR=/srv/akort` to `.env`;
the layer is added to every command automatically ([install.md](../install.md)).

Job containers do not get the MinIO root credentials: each job gets a time-limited STS credential
that is authorised only for its own prefixes (`S3_CREDENTIAL_MODE=scoped`,
`SCOPED_CREDENTIALS_TTL_HOURS=72`, `SCOPED_CREDENTIALS_TRAINING_TTL_HOURS=168` for training;
raise it on the Spark for training runs that take days). To turn off internet access, set
`ALLOW_TRAINING_EGRESS=false`: jobs run on the `akort_isolated` network, which is `internal: true`,
and models are read only from the shared HF cache.
Details and verification commands: [nvidia-linux.md §2.4](nvidia-linux.md).

You do not need to touch the `GPU_VRAM_TOTAL_MB=8188` line: the Spark overlay takes the
planning budget from `SPARK_GPU_VRAM_TOTAL_MB` (default 93 406);
preflight already uses the memory the worker measures. If `DEFAULT_HARDWARE_PROFILE`
is empty, the overlay picks `dgx-spark-gb10-128gb`.

### 5.3 Images (built on the Spark)

```bash
make build-training-spark
```

This target stops if `uname -m` is not `aarch64` (building NGC arm64 images on x86
under emulation is not practical). With `TRAINING_BASE=ngc` it selects:

| Variable | Value |
|---|---|
| `TORCH_BASE_IMAGE` | `nvcr.io/nvidia/pytorch:25.11-py3` (the tag of NVIDIA's Spark fine-tune playbook) |
| `TRAIN_REQUIREMENTS` | `requirements-train-ngc.txt` — torch/numpy/scipy are not pinned (NGC's own), bnb **0.50.2** (GB10), transformers/peft/accelerate/datasets the same as on x86 |
| `VLLM_BASE_IMAGE` | `vllm/vllm-openai:v0.28.0` (the same in all profiles; verification and the inference session use the same engine) |

The base's torch family is protected with a pip constraints file
(`training/docker/pin_base_torch.sh`): no later `pip install` can change the CUDA
torch; on a conflict the build fails clearly. In the NGC Ubuntu 24.04
images, uid 1000 belongs to the `ubuntu` user;
`training/docker/ensure_trainer_user.sh` replaces it with `trainer` (the same uid as the
worker; shared job directory and cache). The GGUF image does **not install** llama.cpp's
converter requirements file (that file downgraded torch to 2.2.1+cpu);
only `gguf-py` is installed. If your organisation has a mirror:
`make build-training-spark NGC_PYTORCH_IMAGE=... NGC_VLLM_IMAGE=...`.

When the target finishes, it prints the architecture of each `akort/*` image: all must be `arm64`.

Before building, on any machine (x86 included): `scripts/check_arm64_wheels.sh`. It runs pip's resolver with `--dry-run` against an aarch64 target and checks that every dependency of the API (Python 3.11) and of the NGC training stacks (base, embedding, image, audio, preference, tabular; Python 3.12) has an aarch64 wheel. On 2026-10-13 all of them passed; the aarch64 wheel of `bitsandbytes` 0.50.2 is tagged `manylinux_2_24`.

**Unsloth images** are optional. Because of the license they are not part of this target
(`nvidia-linux.md` §5.7). After approval, build them with `make build-training-unsloth TRAINING_BASE=ngc`:
`akort/training-llm-sft-lora-unsloth:1` and the other two LLM templates.

- It follows NVIDIA's DGX Spark Unsloth recipe: NGC PyTorch base, `unsloth` and
  `unsloth_zoo` installed with `--no-deps`, xformers not installed.
- Consistency is checked during the build with `training/docker/verify_unsloth.py`.
- When **Training backend** is `auto` in the form, Unsloth is selected on the Spark.
- For models up to 30B, `quantization: none` (16-bit LoRA) + Unsloth is recommended.
  On 128 GB of unified memory, 4-bit is a needless slowdown.
- First check: `make smoke-train-docker t=llm-sft-lora UNSLOTH=1`.
- End to end: `pytest tests_live/test_live_unsloth.py`.
- Details: `nvidia-linux.md` §5.7.

### 5.4 Starting up

```bash
./run.sh --spark         # base + gpu + spark (+ datadir); includes migrations and seed
make agent               # separate terminal/service: docker0 address + token
make smoke-train-docker  # try the container path end to end (M7)
```

Because the profile is written to `.env`, later `./run.sh`, `make up`, `make backup` and
`scripts/restore.sh` use the same layers (see them with `make profile`).

---

## 6. What the Spark overlay does (`infra/docker-compose.spark.yml`)

| Setting | Value | Why |
|---|---|---|
| `platform` | `linux/arm64` (all services) | So that an image for the wrong architecture does not silently fall back to emulation |
| `DEFAULT_HARDWARE_PROFILE` | `dgx-spark-gb10-128gb` (if empty) | Capacity follows GB10 when there is no measurement |
| `GPU_VRAM_TOTAL_MB` | `${SPARK_GPU_VRAM_TOTAL_MB:-93406}` | Planning budget / default for `max_vram_mb` |
| `TRAINING_CUDA_MEMORY_FRACTION` | 0.75 | §4 |
| `VLLM_GPU_MEMORY_UTILIZATION`, `TRAINING_HOST_MEMORY_RESERVE_MB` | 0.5, 12288 | §4 |
| `TRAINING_MIN_MEM_AVAILABLE_MB`, `TRAINING_MEMORY_WAIT_SECONDS` | 16384, 900 | §4 |
| `TRAINING_CPU_JOB_MEMORY_LIMIT_MB` | 49152 | §4 |
| `CPU_WORKER_MAX_JOBS` | 1 | §4 |
| `UNIFIED_MEMORY_SINGLE_LANE` | true | Every job that starts a container (training, evaluation, export, RAG) goes to the GPU queue and passes through the memory ledger. Each of the ceilings above fits on its own (ceiling + 12 GB share ≤ 124 542 MiB); `test_every_spark_job_fits_alone_and_jobs_never_overlap` enforces this |
| `GPU_WORKER_MAX_JOBS` | 6 | Number of slots in the GPU queue; the memory ledger decides how many jobs actually run side by side (§4). Jobs waiting for memory and session starts also hold a slot |
| `COMPUTE_PROVIDER`, GPU reservation | from the gpu overlay | worker-gpu and worker-cpu use `local-docker` |

The upper bound of the `max_vram_mb` field is the `TRAINING_MAX_VRAM_MB_LIMIT` (1 048 576)
setting; it used to be a fixed 80 000, and every submission got 422 once
the budget went above it. If `GPU_VRAM_TOTAL_MB` exceeds this limit, the API stops at startup with a reason.

---

## 7. Telemetry (GB10)

- **Infrastructure page:** GPU `NVIDIA GB10`, memory ≈ MemTotal (~122 500 MB),
  driver/CUDA filled in (in the `13.0` format), `unified_memory=true`, `backend=cuda`.
- **VRAM gauge:** on unified memory, "used" = the usage of the system pool
  (MemTotal − MemAvailable); the source is carried as `memory_source =
  unified-system-memory`. Per-process GPU memory, the only memory
  information NVML gives on GB10, is in the `process_memory_mb` field.
- Utilisation %, temperature and power are read **independently** of memory: an unsupported
  memory query no longer drops them. Only NVML explicitly saying "Not
  Supported" counts as unified memory; any other error (a lost GPU)
  leaves the memory value **unknown** and does not make one up.
- **Hardware page:** if the agent (docker0 + token) is present, the source is `host-agent`,
  profile `backend=cuda`, `unified_memory=true`, compute capability `12.1`.
  The API container does not see the GPU: without the agent, the profile the overlay chose,
  `dgx-spark-gb10-128gb` (source `configured`), is used.

---

## 8. Verification checklist (once you have the Spark)

Each step depends on the one before; stop at a step that fails and report it.

> **Status (2026-10-14, on a real DGX Spark):**
> - Verified: A1-A4, B6-B8, B12 (vLLM session, capacity measurement, report), C14-C19 (images, `compose.sh up`, smoke test, Infrastructure/Hardware, training), C22 (export chain with live tests: adapter, merged, GGUF aarch64, vllm-ready), C24 (disk 14%), C25 (backup + drill passed under live writes, restore 94 s), E27-E32 (`test_live_new_features` 5/5). All live test modules passed (the skipped ones depend on conditions).
> - Training limits: bf16 LoRA 1.5B → 32B (at 32B, peak ~69 GB, lowest free memory 40 GB), 72B 4-bit QLoRA (peak 56.4 GB, estimate 56.2 GB, 107 tokens/s). The machine did not get stuck in any run.
> - Spark-specific problems fixed in this round: the Container Toolkit hook (no runtime registration), NGC torchao, the vLLM memory profile (KV as bytes), session share only as large as needed, build and CUDA driver caches, the CPU copy while loading a model (`pread`), the `hf_xet` buffer, the unified memory estimate, the backup snapshot.
> - C20 OOM path: the GPU worker was started with the shell variable `TRAINING_CUDA_MEMORY_FRACTION=0.1` (12 GB); a 7B bf16 load failed with `oom` (exit 2) and the host stayed up; the retry finished with 4-bit (rule found in this test: a job that fails while loading moves to 4-bit, the sequence length is not shortened). The worker then went back to 0.75; `.env` did not change.
> - C21: `docker restart akort-worker-gpu-1` while training was at step 65 → the job was `orphaned` within 4 s, with a message and a **Resume** suggestion; the resumed job finished from the checkpoint at step 50 up to step 400.
> - C23: a GGUF export requested while training was running waited in the queue (3 min 11 s), started when training ended and finished in 20 s; the two jobs did not overlap, lowest free memory 112.9 GB.
> - Open: A5 earlyoom (will not be installed, a decision), B9-B11 not tried by hand (bitsandbytes and the CUDA ceiling worked in the platform tests), D26 single Spark.

**A. System and driver**
1. `cat /etc/os-release; uname -m` → DGX OS based on Ubuntu 24.04, `aarch64`.
2. `nvidia-smi` → driver 580.x, CUDA 13.0, "Memory-Usage: Not Supported" (expected).
   `nvidia-smi --query-gpu=name,compute_cap --format=csv` → `NVIDIA GB10, 12.1`.
3. `grep -E 'MemTotal|MemAvailable' /proc/meminfo` → record the total (~119.7 GiB);
   the GB10 profile (124 542 MiB, measured 2026-10-15) and `SPARK_GPU_VRAM_TOTAL_MB` are updated from it.
4. `df -h / /var/lib/docker`; `docker compose version`; `cat /etc/docker/daemon.json`;
   `docker info | grep -i -A3 runtime`; `docker version` (API ≥ 1.45); `stat -c %g /var/run/docker.sock`.
5. `swapon --show`; earlyoom installed and enabled (§4).

**B. Container + GPU**
6. `docker run --rm --gpus all nvcr.io/nvidia/cuda:13.0.1-base-ubuntu24.04 nvidia-smi`.
7. NVML behaviour (with the worker image, `--gpus all`): `nvmlDeviceGetMemoryInfo` →
   NotSupported **is expected**; record what `GetUtilizationRates`, `GetTemperature`,
   `GetPowerUsage`, `GetComputeRunningProcesses` return
   (`backend/app/services/nvml_telemetry.py` was written for this; report it if it differs).
8. `docker run --rm --gpus all --ipc=host nvcr.io/nvidia/pytorch:25.11-py3 python -c "import torch;
   print(torch.__version__, torch.cuda.get_device_capability(), torch.cuda.mem_get_info());
   a=torch.randn(8192,8192,device='cuda',dtype=torch.bfloat16); print((a@a).float().norm())"`.
9. In the same container, `pip install "bitsandbytes==0.50.2"` + `python -m bitsandbytes`;
   load tiny-random Llama with `load_in_4bit` and run 5 LoRA steps; check with `pip list | grep torch`
   that torch **did not change**.
10. Memory limit test: an allocation over the limit set with `torch.cuda.set_per_process_memory_fraction(0.2)`
    → you must get `OutOfMemoryError`, and the host must **not** become unresponsive.
    (Do **NOT** try an unlimited ~400 GB allocation.)
11. cgroup test (for information): a 12 GB CUDA allocation in a `--memory=8g` container →
    does it fail to become `OOMKilled` (the sources say it will not); record the result.
12. vLLM: Qwen2.5-0.5B with `vllm/vllm-openai:v0.28.0`, `--gpu-memory-utilization 0.3`;
    `watch -n1 grep MemAvailable /proc/meminfo` during startup. Then from the platform:
    Inference → New session (Qwen2.5-0.5B, default settings) → when ready, chat, capacity
    measurement (1/4/8) and the report zip; with the session open, start a training run and check in the job log
    that the CUDA ceiling went down (`MTP_CUDA_MEMORY_FRACTION`).
13. llama.cpp: build CPU `llama-quantize` + `convert_hf_to_gguf.py` on a tiny model +
    a reply with `llama-cli`.

**C. Platform**
14. `make build-training-spark` → all `akort/*` images listed at the end are `arm64`;
    record the total size with `docker system df`.
15. `make up-spark`; `curl -s localhost:8000/health/ready`; were the buckets created
    (`docker compose ... logs api | grep s3.bucket`; there is no separate `minio-init`).
16. **No** `worker.docker_unreachable` in the worker log; also
    `docker compose ... exec worker-gpu python -c "import docker; c=docker.from_env();
    print(c.ping(), c.api.api_version)"` → `True`, API ≥ 1.45 (the same for `worker-cpu`).
17. `make smoke-train-docker` → `GECTI`: the job directory (M2) and the HF cache (M3)
    are verified on the real daemon; bitsandbytes is also tried with 4-bit. The output
    must have the line `Sikilastirma (P7) uygulanmis` (private IPC, `cap_drop ALL`,
    `no-new-privileges`, process ceiling, read-only root). If an image tries to write to the read-only
    root and fails (e.g. `/root/.cache`), you can set `JOB_READ_ONLY_ROOTFS=false` in `.env`
    temporarily while debugging; the other hardening stays
    on. The permanent fix is to move the written path in the image to `/tmp` or `$HOME`.
18. Infrastructure page: GPU `NVIDIA GB10`, memory ~119.7 GiB, `unified_memory=true`,
    driver/CUDA filled in, the telemetry chart is updating. Hardware page profile source
    `host-agent`/`configured`, backend `cuda`, compute capability 12.1.
19. Training: `llm-sft-lora`, Qwen2.5-0.5B, `4bit-nf4`, `max_steps=20`: in the container log,
    `[memory_guard] CUDA bellek tavani: oran 0.75`; the model downloads to the shared cache and
    does not download again on the second run; loss goes down, the checkpoint is in S3, the run is in MLflow.
    The same with `none-bf16`; preflight capacity matches the Hardware page.
20. OOM path: `TRAINING_CUDA_MEMORY_FRACTION=0.1` in `.env`, `make up-spark`, a large
    `max_seq_length` → exit 2, `oom`, an automatic downscale retry is created;
    **the host stays up**. Then delete the line (it goes back to 0.75).
21. Cancel / resume from checkpoint / orphan detection (`docker restart <worker-gpu>`) —
    `nvidia-linux.md` §5.2–5.5.
22. Export chain: adapter-only, merged-safetensors, gguf (Q4_K_M, a reply with
    `llama-cli`), vllm-ready (result has `gpu_memory_utilization` ≤ 0.5 and its basis, with no host
    lockup), the huggingface-hub target ONLY with a version that is not ready
    (must be blocked), bundle-zip; RAG indexing.
23. Concurrency: while training runs, queue a GGUF export; `watch grep MemAvailable
    /proc/meminfo`. If free memory is below 16 GB, the worker log must show
    `local_docker.waiting_for_memory`; if the GGUF container goes over 48 GB, it must fail with
    `OOMKilled` (not the host).
24. Disk: after 5 runs, `docker system df`, the sizes of `/srv/akort/*` (or the volumes),
    the 85% threshold; that workspaces are cleaned up.
25. Backup: `make backup` + `make restore-drill b=backups/<time>` (mc is not needed).

**E. Features added in October 2026 (`make spark-check`)**

> **Passed 5/5 on x86 NVIDIA (Arch, RTX 4060), 2026-10-07.** Fixes found there that also affect the Spark: job container tmpfs mounts use `exec` (Triton and vLLM), Unsloth dependencies are constrained with shared pins, live tests create their own QA accounts and test model on a clean install, standalone accounts run in the images. To verify on the NGC base: Triton's C compiler (gcc was added to the x86 base; the NGC image should have it), the `make build-training-unsloth` version check, and the vLLM share on unified memory.
>
> **Found on Arch in the second round the same day, also affecting the Spark:** audio classification did not learn at all with the default settings (reentrant gradient checkpointing; all scripts are now non-reentrant). Whisper without quantization failed on CUDA (bf16 convolution, fp32 input). The API did not have `sentencepiece`, and training could not start with Mistral 7B. The memory estimate used `max_seq_length` (which does not exist) in the image and audio templates; for embedding and DeBERTa it was below the real value. Calibration now only raises the estimate. The "measured on RTX 4060" values in the catalogue were not measurements; they were measured again with real training on that card, and migration 0029 deletes the made-up calibration records. Job containers got an automatic host RAM limit; on the Spark it does not apply to GPU jobs (unified memory, the CUDA ceiling applies), and for jobs that do not ask for a GPU the 48 GB limit comes first. To verify on the Spark: `make smoke-train-docker UNSLOTH=1` (with SmolLM2-135M), that audio classification learns (the loss goes below ln 4), and that the Hardware page shows the GB10 from the worker measurement when there is no agent.

On NVIDIA, `make spark-check` first runs `make smoke-train-docker` (step 17), then `tests_live/test_live_new_features.py`. The module passed on the Mac; what differs on the Spark is the engines' container paths. Because the install does not create demo accounts, the tests use the admin (`.env` → `SEED_ADMIN_EMAIL` / `SEED_ADMIN_PASSWORD`) to create temporary `qa-live-researcher@` and `qa-live-viewer@` accounts. Their passwords are generated at random in each session and are not written anywhere; at the end of the session the accounts are deactivated. If you changed the admin password in the interface: `AKORT_ADMIN='email:password' make spark-check`. Stop at a failing test and report it:

27. **Embedding and reranking session** (ADR-0016): the `bge-m3` and `bge-reranker-v2-m3` sessions open in the `akort/rag-index:1` image, with the `pooling` engine. `make build-training-spark` must first have rebuilt this image (with `serve_pooling.py` inside). The embedding has 1024 dimensions, and text that is closer in meaning is more similar; reranking puts the relevant document on top; a chat request to the embedding session gets `inference_wrong_engine` (409).
28. **Chat with documents:** pick an index in the interface and ask a question. The sources and **Source support** show under the answer. The query vector in the session comes out the same as in evaluation (150/150 same order on the Mac).
29. **The instruction-following test** completes 12 checks against a vLLM session without errors. While the session is open, the training pre-check reports `inference_sessions_reserve_memory` and takes the session's share off the capacity.
30. **The instruction-following guard** generates text during training on CUDA: the `eval/instruction_pass_rate` metric starts with the base model (step 0). If it stops, you are left with the checkpoint of the state that passed the guard. In 4-bit QLoRA, the memory copy is the LoRA weights (the base stays 4-bit).
31. **Grounding:** `POST /api/v1/rag/grounding` flags a number that is not in the sources. **Source support** shows in the **Answer quality** panel of the end-to-end RAG evaluation.
32. **Queue priority:** with two training runs in the queue, the one with the smaller `priority` value (set through the API) starts first; **Queue position** shows this. The test holds the GPU with one job, puts two jobs with priority 500 and 10 behind it, and checks that 10 starts first.

**D. Two Sparks (if available)**
26. `ibdev2netdev`, QSFP link speed (200 Gb/s), the NCCL `all_reduce_perf` test from NVIDIA's `connect-two-sparks`
    playbook — for information only until the platform
    integration arrives.

---

## 9. Known risks

| Risk | Likelihood | Impact | Mitigation |
|---|---|---|---|
| Host lockup on unified memory | High (large model / wrong batch / vLLM) | Critical | §4 protections + single lane and memory ledger + earlyoom; if needed, separate the control plane (§2, alternative) |
| Allocations the ceiling does not cover (cuBLAS, NCCL, vLLM engine process) | Medium | Lockup | Do not raise the ratio above 0.75; the vLLM ratio is computed separately |
| No peak VRAM measurement from NVML | Certain | Calibration is fed with the pool's noise | The run's peak is kept with the pool usage before the job started subtracted (2026-10-13); changes in the pool from other processes are still included. Remaining: `torch.cuda.max_memory_reserved()` from the reporter |
| ~~Defaults aimed at 8 GB (4-bit + paged optimizer)~~ | — | — | Closed (2026-10-09): bf16 LoRA by default if the model fits, QLoRA if it does not |
| 273 GB/s bandwidth | Certain | Large model training/decode is slow | Managing expectations; serving on a separate machine |
| Disk: NGC PyTorch ~9.6 GB + vLLM image (compressed, ~2× unpacked) + 20 images + HF cache (Qwen3.6 NVFP4 ~20 GB) | High (on the 1 TB variant) | The 85% threshold is crossed early | 4 TB; separate data directories with `AKORT_DATA_DIR`; retention |
| Driver/CUDA drift: the NGC tag can be newer than the host CUDA | Medium | JIT/feature errors | Keep the playbook's tag (25.11, CUDA 13.0.2) pinned; try an upgrade with steps 8–9 first |
| Future of the MinIO community fork | Certain | Security patch flow is uncertain | Move to S3 alternatives (ARCH §2.3) |
| Docker access from the worker | Low | If the worker is compromised, it can start containers | The socket is attached only to the read-only `docker-proxy`; exec, build and system endpoints are closed. Remaining: rootless Docker / a separate executor |

---

## 10. To verify on the real machine

These items stand as assumptions in the code; confirm them in the first Spark session:

1. On the NGC 25.11 base, the `requirements-train-ngc.txt` install finishes without conflicts;
   `pip` does not change torch/torchvision; the `protobuf<6` downgrade does not break NGC components.
2. transformers 5.17.0 / peft 0.21.2 / trl 1.13.0 / accelerate 1.15 train with PyTorch 2.10 (NGC);
   datasets 5.1.0 (4.8.5 in the Unsloth image) causes no problems. The Unsloth image
   (`unsloth==2026.10.2`)
   builds, `verify_unsloth.py` passes, and `make smoke-train-docker UNSLOTH=1` and
   `tests_live/test_live_unsloth.py` pass.
3. bitsandbytes 0.50.2 runs 4-bit NF4 + `paged_adamw_8bit` on GB10 (steps 9, 17).
4. `ensure_trainer_user.sh` removes `ubuntu` in the NGC PyTorch and vLLM images and
   creates `trainer` (uid 1000); the NGC entry script works fine with this.
5. On GB10, `torch.cuda.set_per_process_memory_fraction` gives `OutOfMemoryError` for an allocation over the limit
   without locking up the host (steps 10, 20).
6. That NVML on GB10 really returns utilisation/temperature/power/the process list, and
   that the memory error has the code `NVML_ERROR_NOT_SUPPORTED` (3) (step 7).
7. `/proc/meminfo` inside a container shows the host value (no LXCFS) — the telemetry
   fallback, the start gate and the vLLM ratio depend on this.
8. Docker volume subpath (API ≥ 1.45) works with the Docker version on DGX OS; if not, use `AKORT_DATA_DIR` in `.env`.
9. peft 0.18.1 installs in `vllm/vllm-openai:v0.28.0`; with vLLM 0.28, the `LLM(...)`
   API matches the export script, and the `vllm serve` flags (`--moe-backend`, `--language-model-only`,
   `--speculative-config`, `--attention-backend`) match the inference session's flag list
   (`training/inference/serve.py`). A session opens with the Qwen3.6 preset (guide Phase 8),
   and chat and capacity measurement (1/4/8) pass.
10. llama.cpp (pinned commit) builds on aarch64 with `GGML_NATIVE=OFF`; the GGUF output also loads on x86.
11. That the earlyoom setting kills training processes before a lockup.
12. The memory values (0.75, 16 GB gate, 12 GB share, 48 GB, 0.5) are tuned from measurements.
13. That the `pgsty/minio` arm64 image works (buckets, backup, drill).

---

## 11. Roadmap (not done in this release)

| Code | Item | Effort |
|---|---|---|
| S5 (remaining) | Capabilities based on profile/architecture instead of backend (Blackwell fp8, no flash-attn on aarch64, GPTQ/AWQ/HQQ "not verified"); `usable_memory_fraction` from measurement | M |
| S4 (remaining) | The reporter should report `torch.cuda.max_memory_reserved()` periodically (peak VRAM independent of NVML) | S–M |
| M7 (remaining) | Export (adapter/merged/gguf) and RAG indexing steps in the smoke test; a GPU runner in CI | M |
| — | `infra/docker-compose.worker.yml`: worker only, remote Postgres/Redis/S3/MLflow (TLS) — the §2 alternative; not needed for office use | M |
| ~~H2~~ | ~~Small custom image for MLflow~~ — done: `akort/mlflow:1` (`infra/mlflow/Dockerfile`), no `pip install` at startup | — |
| H5 | `docker buildx bake` (amd64+arm64), git-sha tags, organisation registry | M |
| N1 | Blackwell NVFP4 / TensorRT-LLM export target. TensorRT-LLM as a session engine arrived on 2026-10-13 (`engine: auto \| vllm \| tensorrt-llm`); on the Spark, the image uses the NGC base: `make build-inference-trtllm TRTLLM_BASE_IMAGE=nvcr.io/nvidia/tensorrt-llm/release:1.2.1`. First task: run capacity measurement for the same model on both engines and see what `auto` decides. Remaining: the NVFP4 export target | L |
| N2 | DCGM exporter + Grafana (GB10 DCGM support must be verified) | S–M |
| N4 | Two Sparks: `torchrun`/FSDP, ConnectX-7 RoCE, NCCL. Review of 2026-10-15: combining the Spark with the Arch desktop does not make sense (Wi-Fi ~28 ms / ~27 MB/s, arm64 + x86); multi-node training is addressed only in a setup where two Sparks are cabled with ConnectX-7. Card selection within one machine exists (ADR-0018) | L |
| N5 | ~~Inference for development~~ (in this release: session, chat, capacity measurement, evaluation against a session, report). Remaining: serving to organisations (a separate, always-on vLLM service; quota, monitoring, earlyoom) — ADR-0014 | L |
