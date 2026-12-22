# How training works

This chapter describes everything that happens in the background from the moment you press
**Queue run** on the new run form until the model version exists. It starts from the user's
point of view (what you see on the screen, why a job waits, why it is refused) and then moves
to the engineer's (which process, which container, which file, which event). The parameters
themselves are in [Training parameters](/app/docs/egitim-parametreleri), and the memory
calculation is in [Hardware, memory and capacity](/app/docs/donanim).

## The big picture

Training never runs inside the web server (the API). The API only checks the request, opens a
job record and writes the job to the queue. A **worker** process starts the real training in
a separate container (or in a separate process on a Mac) and watches it.

1. Preflight: every time the form changes (after a short delay), the server checks the
   configuration; if there is an error, the button does not open a job.
2. Job record: on **Queue run**, preflight runs once more on the server, and if it passes, a
   job (`TrainingJob`) is opened in the database in the `queued` state.
3. Queue: the job is written to the `gpu` queue in Redis. The GPU worker takes up to
   `GPU_WORKER_MAX_JOBS` jobs at once: 1 by default, 6 on a DGX Spark. When the value is
   greater than 1, a job reserves its estimated memory from the memory ledger before it
   starts; if the budget is full, it waits in the **Waiting for memory** stage until room
   frees up (see [The memory ledger](/app/docs/donanim#the-memory-ledger-several-gpu-jobs-at-once)).
4. Preparation: the worker takes the job (`preparing`), opens a run (`TrainingRun`) and an
   MLflow run, sets up the job directory, copies the dataset, writes the `config.json` file
   and gets a temporary S3 credential for this job only.
5. Start: the container (or process) starts (`running`). The script inside it loads the
   model, tokenizes the data and trains.
6. Live stream: the script sends progress, metric, checkpoint and log events to the API; the
   API stores them and pushes them to your browser at once.
7. Verdict and post-processing: the process ends with an exit code. The state is written
   first (`completed`, `failed`, `cancelled`), then the final steps run: the reproduction
   bundle, the retention policy, the model version, the log archive and so on.

```text
Browser ──► API: preflight ──► job record (queued) ──► Redis "gpu" queue
                                                         │
               GPU worker (GPU_WORKER_MAX_JOBS) ◄───────┘
                           │ preparation: run, MLflow, job directory, config.json, S3 credential
                           │ (several slots) memory ledger: reserve the estimate, wait if it does not fit
                           ▼
                 Training container / process ── events ──► API ──► database + SSE ──► Browser
                           │                                └──► MLflow (metrics, parameters)
                           └── checkpoint files ──► MinIO (artifacts bucket)
```

## Before the queue: preflight

Preflight is a server-side check that tells you **why a job would not run** before it enters
the queue. The idea is simple: you learn about the error the moment you click, not after the
job has waited half an hour in the queue and failed while loading the model. You see the
result in the **Summary and preflight** panel on the [New run](/app/runs/new) page; when
everything is in order it says _"Checks passed. The run can be queued."_

### What preflight checks

Every finding has a severity: an **error** blocks the job, a **warning** informs you but does
not block, and an **info** finding only states the situation.

| Check                               | Code                                                | Severity        | When it appears                                                                                                                        |
| ----------------------------------- | --------------------------------------------------- | --------------- | -------------------------------------------------------------------------------------------------------------------------------------- |
| Is the template a training template | `template_not_trainable`                            | error           | `evaluation-only` was sent as a training job                                                                                           |
| Project quota                       | `quota_exceeded`                                    | error           | The monthly GPU-hour or storage quota is used up                                                                                       |
| Is the dataset ready                | `dataset_not_ready`                                 | error           | The version has not finished validation                                                                                                |
| Format match                        | `format_mismatch`, `dataset_format_config_mismatch` | error           | The template does not accept this format, or the format in the config contradicts the dataset's                                        |
| Modality                            | `modality_mismatch`, `model_modality_mismatch`      | error           | Audio data for a text template, an image model, and the like                                                                           |
| Model and template                  | `model_template_mismatch` / `model_task_unverified` | error / warning | An encoder model was chosen for a text generation template / the catalog does not mark this task for the model                         |
| Early stopping                      | `early_stopping_without_validation`                 | error           | `early_stopping_patience` is on but the validation split is empty                                                                      |
| Quantization support                | `quantization_unsupported`                          | error           | The chosen quantization is not in the catalog for this base model                                                                      |
| bitsandbytes                        | `bitsandbytes_unavailable`                          | error           | 4-bit, 8-bit or a `paged_*`/`*_8bit` optimizer was chosen on a node that is not CUDA or ROCm                                           |
| Gated model                         | `hf_token_missing`, `gated_repo_access_denied`      | error           | There is no token, or the saved token cannot reach this repository                                                                     |
| Memory estimate                     | `vram_exceeded` / `vram_tight`                      | error / warning | The estimate exceeds the capacity / reaches 85% of it                                                                                  |
| `max_vram_mb` limit                 | `soft_vram_limit_exceeded`                          | warning         | The estimate is above the soft limit you set                                                                                           |
| Verification record                 | `model_not_verified`, `model_verified_on_other_gpu` | warning         | The model was never measured, or was measured on another card                                                                          |
| Train/eval leakage                  | `split_leakage`                                     | warning         | There are near duplicates between the splits                                                                                           |
| Network egress                      | `egress_model_not_cached` and similar               | error / warning | The model is not in the cache while `ALLOW_TRAINING_EGRESS=false`                                                                      |
| Disk threshold                      | `disk_threshold_exceeded`                           | error           | Disk usage is above the threshold (85% by default)                                                                                     |
| Queue                               | `queue_not_empty`                                   | info            | There are jobs waiting or running ahead of you                                                                                         |
| Memory budget (several slots)       | `memory_budget_too_small` / `memory_wait`           | error / info    | The estimate exceeds the machine's job budget / there is no room in the budget right now (the job waits and starts when room frees up) |

If there is a blocking finding, **Queue run** does not open a job; the API answers with the
`preflight_failed` code and lists the errors. The disk threshold is also refused with the
`disk_threshold_exceeded` code (HTTP 507), and crossing the threshold is reported once as a
webhook event.

> **Tip:** Many findings come with an **Apply** button. The server sends the field change that
> fixes the problem (for example `quantization='none'` and `optim='adamw_torch'`) as structured
> data, and the interface writes it into the form in one click. A value you chose explicitly is
> never changed silently; you apply the fix yourself.

> **Technical detail:** Preflight is the `preflight` function in `services/training_jobs.py`.
> The form calls it through `POST /api/v1/training/preflight`; **Queue run** calls the same
> function again inside `create_job`, so the two cannot drift apart. Quota and early stopping
> are checked separately before that (`quota_exceeded` HTTP 409,
> `early_stopping_without_validation` HTTP 422). For templates that require a tokenization
> preview (for example `llm-sft-lora`), the approval fingerprint is also checked on the
> server: it must come from the preview the server generates for this dataset, base model and
> render settings; a random string is not accepted.

### Defaults that depend on the machine

For the LLM templates the quantization default is `auto`: preflight picks bf16 LoRA if it
fits and QLoRA (`4bit-nf4`) if it does not, and writes the chosen value into the job record;
the optimizer default is `paged_adamw_8bit`. If the node that will take the job does not
support bitsandbytes (Apple Silicon, CPU only), the server fills the fields you **did not
send** with `quantization='none'` and `optim='adamw_torch'` (bf16 LoRA). A value you chose
explicitly on the form is not changed; in that case preflight gives a
`bitsandbytes_unavailable` error and suggests the fix.

### The "What actually runs" preview

The **What actually runs** panel at the bottom of the form shows the `config.json` file the
training container will receive. It is not an example: the preview and the real run call the
same server function (`build_container_payload`). Next to it are the image, the entrypoint
(`python -u /app/train.py`), the queue (`gpu` for every training job), the user it runs as
(`trainer`, uid 1000), the mounts, the exit codes and the environment variables. Secret values
(tokens, S3 keys) are not shown; only the variable's name and where it comes from. `run_id`
and `mlflow_run_id` are created when the job is queued, so in the preview they are
placeholders.

### Time estimate

**Estimated time** in the summary panel does not come from a formula but from
**measurement**: the median of the measured steps per second of the last 20 completed
(non-DEMO) runs with the same template, the same base model and the same GPU model.

```text
estimated time ≈ total steps / median(steps/s) + median(preparation and evaluation overhead)
total steps    = ceil(train rows / effective batch) × num_epochs   (capped by max_steps if given)
effective batch = per_device_batch_size × gradient_accumulation_steps
```

- If past runs used the same `max_seq_length`, batch, accumulation, quantization and gradient
  checkpointing, their measurement is used directly. Otherwise the step rate is scaled by the
  effective batch ratio, and the screen says it was scaled.
- The range (**Range … – …**) comes from the fastest and the slowest run; `n=` says how many
  runs it was measured from.
- If there is no history, no number is made up: *"No completed run with this template + model
  - hardware yet; the first run will measure it."*

## A job's life

### States

| State (`code`) | On screen    | Meaning                                                                                                   |
| -------------- | ------------ | --------------------------------------------------------------------------------------------------------- |
| `queued`       | Queued       | The record is open and waiting for a worker                                                               |
| `preparing`    | Preparing    | A worker took the job; data is being copied, a credential obtained, the container started                 |
| `running`      | Running      | The container or process is running                                                                       |
| `completed`    | Completed    | The script exited with code 0                                                                             |
| `failed`       | Failed       | The script exited with an error code, or the job could not be prepared or started                         |
| `cancelled`    | Cancelled    | The user cancelled it (in the queue or while running)                                                     |
| `orphaned`     | Disconnected | The worker's heartbeat stopped, or the worker was stopped; resuming from the last checkpoint is suggested |

`completed`, `failed` and `cancelled` are terminal states. `orphaned` is a guess: if no
heartbeat arrives for 90 seconds (`HEARTBEAT_STALE_SECONDS`), the sweeper moves the job to this
state. If the runner is in fact still alive (for example a Mac woke up from sleep), it takes
the job back on its next heartbeat and writes this to the timeline as a correction event
(`reclaimed_from_orphaned`).

```text
queued ──► preparing ──► running ──► completed
   │           │            ├──► failed
   │           │            └──► cancelled
   ├──► cancelled (cancelled while queued)
   └──► failed    (a preparation or start error also comes from preparing)
* ──► orphaned (stale heartbeat)      orphaned ──► preparing / running (if the runner is alive)
```

> **Technical detail:** The transitions are listed explicitly in `services/job_state.py`; a
> transition that is not on the list raises `InvalidStateTransition`. A retry after OOM and a
> resume from a checkpoint do not turn the same job back; they open a **new job**, and the old
> job keeps its own verdict.

### Stages

While a job runs, the top strip also shows a **stage**. The script in the container reports
it:

| Stage                | On screen                                                                                                                          |
| -------------------- | ---------------------------------------------------------------------------------------------------------------------------------- |
| `waiting_for_memory` | Waiting for memory (written by the platform, not the script: with several slots, the job is waiting for room in the memory ledger) |
| `loading_model`      | Loading model                                                                                                                      |
| `tokenizing`         | Tokenizing                                                                                                                         |
| `preprocessing`      | Preprocessing                                                                                                                      |
| `training`           | Training                                                                                                                           |
| `evaluating`         | Evaluating                                                                                                                         |
| `saving`             | Saving                                                                                                                             |
| `done`               | Done                                                                                                                               |

### Exit codes and error codes

The contract between the container and the platform is four exit codes: `0` success, `1`
general error, `2` OOM, `3` cancelled (a clean exit after SIGTERM). If a Docker container died
with the `OOMKilled` flag, it counts as `2` whatever its code. If a container whose
cancellation was requested dies by a signal (137 or 143 in Docker), it counts as cancelled.

| Error code        | On screen                          | Typical source                                                                                                                                                                                                                           |
| ----------------- | ---------------------------------- | ---------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `oom`             | Out of GPU memory (OOM)            | Exit code 2                                                                                                                                                                                                                              |
| `data_error`      | Data error                         | The data could not be copied during preparation, or the script reported a data error (for example _"The training split is empty."_, or the answer being cut off entirely at `max_seq_length` in more than half of the training examples) |
| `non_finite_loss` | Loss is NaN (training broke)       | The loss, the gradient norm or the evaluation loss became NaN or infinite; the script stopped training at that step. The weights are broken beyond repair, so the run is not resumed                                                     |
| `runtime`         | Runtime error                      | Exit code 1, an exception the script reported                                                                                                                                                                                            |
| `validation`      | Validation error                   | The configuration could not be validated                                                                                                                                                                                                 |
| `cancelled`       | Cancelled                          | Exit code 3, or cancelled while queued                                                                                                                                                                                                   |
| `orphaned`        | Lost the worker connection         | Stale heartbeat, the worker was stopped                                                                                                                                                                                                  |
| `infrastructure`  | Infrastructure error               | The S3 credential could not be obtained, the container could not start, the time limit was exceeded                                                                                                                                      |
| `post_processing` | Post-training step failed          | Training finished but one of the final steps failed (the state is still `completed`)                                                                                                                                                     |
| `disk_full`       | Disk full (stopped during the run) | While training ran, the disk passed the `DISK_RUNTIME_STOP_PERCENT` threshold (95% by default); training was stopped after writing a checkpoint. Free some space and resume from the last checkpoint                                     |

## Queues

### The arq queues

The platform is designed for a single machine and uses **arq** on Redis as its queue
(ADR-0002). There are two kinds of worker:

| Queue | Worker       | Concurrency                                                                        | What it runs                                                                                                                                                                                                                  |
| ----- | ------------ | ---------------------------------------------------------------------------------- | ----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `gpu` | `worker-gpu` | `GPU_WORKER_MAX_JOBS` (**1** by default; 6 on a DGX Spark, with the memory ledger) | All training (including templates that need no GPU), evaluations, exports that need a GPU (`merged-safetensors`, `vllm-ready`), starting an inference session; RAG indexing and evaluation started while the GPU lane is free |
| `cpu` | `worker-cpu` | `CPU_WORKER_MAX_JOBS` (4 by default; 1 with the DGX Spark install profile)         | Data validation and import, audio analysis, the other exports, RAG jobs started while the GPU is busy, stopping inference sessions and measuring their capacity, the instruction probe, webhooks                              |

A job can run for at most `TRAINING_JOB_TIMEOUT_HOURS` (24 by default) on the GPU queue and
`CPU_JOB_TIMEOUT_HOURS` (6 by default) on the CPU queue. When a job exceeds its time, its
container is stopped and the job becomes `failed`.

`RAG_DEVICE` decides the queue of a RAG job. With `auto` (the default), the job goes to the GPU
queue and the embedding container gets a GPU when there is no training, evaluation, GPU export
or open inference session; when the GPU is busy, it goes to the CPU queue. `cpu` always means
the CPU queue. `gpu` always means the GPU queue when there is a CUDA node; the job waits for the
running training to finish. The record carries the device the job really ran on (`device`).
The difference is large: on the workstation with the 8 GB reference card (RTX 4060, see
[Test environments](https://github.com/Yaman-yagiz/akort/blob/main/docs/test-environments.md)),
reranking 19,470 query-chunk pairs with bge-reranker-v2-m3 went over the 6-hour job limit on
the CPU and took 19 minutes on the GPU.

When a runner fails with an unexpected error, its container is stopped and the job is closed
with that reason (`runner_error`). Job directories the runner could not delete are removed by
the CPU worker every 10 minutes: the job must be finished and its record more than an hour
old, and no container may belong to the directory.

Frequent maintenance runs inside the two worker processes, in their own loop, and does not
take a job slot, so it keeps running during a long training job: the orphan scan (every
minute), the node heartbeat (every 15 seconds), the system status (every 10 seconds), the
supervision sweep (every minute), the lease check of inference sessions (every 30 seconds)
and the cleanup of orphaned job directories (every 10 minutes). Infrequent tasks are arq cron
jobs on the CPU worker and can be delayed until a running job ends: checkpoint garbage
collection every hour, and the cleanup of half-finished uploads and the audit log retention
once a day. The code has a queue constant named `maintenance`, and the infrastructure API
reports its length too, but no worker is attached to it.

In the default installation the GPU queue has a concurrency of 1: a second training job waits
in `queued` until the first one ends. When `GPU_WORKER_MAX_JOBS` is greater than 1, jobs run
side by side as far as the memory ledger allows; a job that does not fit waits in `preparing`,
in the **Waiting for memory** stage, and starts on its own when room frees up. The trials of a
hyperparameter sweep are ordinary training jobs and go through the same queue
([Hyperparameter sweeps](/app/docs/taramalar)).

> **Note:** On a unified-memory machine (DGX Spark), with
> `UNIFIED_MEMORY_SINGLE_LANE=true`, **every** job that starts a container (exports and RAG included) goes to the GPU queue. The
> reason: training, GGUF conversion and embedding generation use the same memory pool; they
> all go through the same memory ledger, and the CPU queue cannot drain the pool outside the
> ledger. The DGX Spark install profile gives the GPU queue 6 slots: jobs that fit run side by
> side, and the others wait. Details: [DGX Spark](/app/docs/donanim#dgx-spark).

### GPU card

If the machine has more than one NVIDIA card, a **GPU card** field appears next to **Queue
priority** on the new run form. **Automatic** places the job on the card with the most free
memory. If you choose a specific card, the job runs only on that card; if the card is busy,
the job waits its turn. Preflight compares the capacity with the chosen card's memory. The
**GPU card** row on the run page says which card the run used. On a single-card machine the
field does not appear. In the API the field is `device_index` (empty = Automatic). One
training job is never split across two cards. Details:
[Several GPU cards](/app/docs/donanim#several-gpu-cards).

### Order and priority

A job record has a `priority` field: 100 by default, range 1–1000, and **a smaller value is
more urgent**. A retry after OOM gets a priority value one lower than the original job, so it is slightly
more urgent. On the new run
form this is the **Queue priority** field (next to the run name); in the API it is `priority`
in the body of `POST /api/v1/training/jobs`.

The queue order is decided by this score:

```text
score = time the job was queued − (1000 − priority) hours        the smaller score runs first
```

- Jobs with the same priority are taken in the order they came. Other jobs, such as inference
  sessions, evaluations and exports, follow the same rule with the default priority (100).
- A more urgent job moves ahead of the jobs in front of it only if it arrived at most as many
  hours after them as the priority difference. Example: a job with priority 50 moves ahead of
  a priority-100 job that arrived 49 hours earlier, but not of one that arrived 51 hours
  earlier.
- No job is pushed into the future; if the queue is empty, every job starts at once. A running
  job is never stopped; priority only decides the order of the waiting ones.

**Queue position** on the run page is computed by the same rule. The queue is shared across
projects; the [Infrastructure](/app/infrastructure) page shows every job's position, with the
job names of projects you are not a member of hidden.

### Project quotas

An administrator can set two quotas under **Projects → Governance → Rules and quotas**: the
**Monthly GPU-hour quota** and the **Storage quota (GiB)**. The quota applies when a job is
**created**: if it has been exceeded, a new job is not queued (`quota_exceeded`), but a running
job is not cut off; stopping a job that already started would throw away the GPU hours it has
used.

- GPU-hours: the duration of the project's runs in this calendar month (UTC). A finished run
  counts its measured duration, a running one the time since it started, an orphaned one the
  time up to its last heartbeat; DEMO runs count as 0.
- Storage: checkpoints that are not deleted, run artifacts, export outputs and dataset files
  (GiB, 1024³ bytes).

## Where training runs

A worker does not start containers directly; it starts them through a **ComputeProvider**
interface (ADR-0005). The `COMPUTE_PROVIDER` setting decides which one is used, and the install
profile writes it for you.

| Provider        | Install profile                                    | Where training runs                                        | GPU                        | When                                                                                                                        |
| --------------- | -------------------------------------------------- | ---------------------------------------------------------- | -------------------------- | --------------------------------------------------------------------------------------------------------------------------- |
| `local-docker`  | `--spark`, `--nvidia`                              | A Docker container started from an image on the allowlist  | NVIDIA (CUDA)              | Linux machines with NVIDIA cards and the DGX Spark. Network isolation, scoped credentials and container hardening all apply |
| `local-process` | `--mac`                                            | A separate Python process on the host (`make worker-host`) | Apple Silicon (MPS) or CPU | Docker on macOS cannot pass the Metal device into a container (ADR-0008)                                                    |
| `mock`          | demo; the default when `COMPUTE_PROVIDER` is empty | No model is trained; a recorded event stream is replayed   | None                       | Trying the interface and the orchestration end to end on a machine without a GPU; tests                                     |

The NVIDIA, DGX Spark and Apple Silicon setups were each tested on one reference machine;
[Test environments](https://github.com/Yaman-yagiz/akort/blob/main/docs/test-environments.md)
lists their hardware.

### mock and DEMO mode

The `mock` provider does **not** replace real training. It replays, sped up, an event stream
(a fixture JSONL) recorded earlier from a real run, sends the events through the same endpoint
as a real container, and really writes checkpoint files to MinIO. This lets you try the
interface, the retention policy and the download flows without a GPU.

These runs are marked `is_mock=true` and carry a **DEMO** badge everywhere. A DEMO version
cannot be promoted, exported, published to the Hub or evaluated, and cannot be the starting
point of a later training run. The time estimate, the quotas and the make-or-buy calculation
do not count DEMO runs.

> **Warning:** The loss curve, VRAM and GPU values of a DEMO run are not measurements of this
> machine; they are replayed from the recording or derived from it. The reproducibility
> verdict of a mock run is always _Not reproducible_.

### Safety limits of local-process

On a Mac there is no container isolation, so the allowlist is the only line of defense: the
script is resolved only from an entrypoint of the form `python -u /app/train.py` taken from
the template registry, and only inside the `training/` tree; no shell is used; the process
starts in its own process group with a small, explicitly listed set of environment variables.
If the provider is run inside a container, it fails on purpose; the worker must run on the
host too.

## The job container

This section is about `local-docker`; the differences for `local-process` are noted.

### Image

Every template has a fixed image (for example `akort/training-llm-sft-lora:1`; when the
Unsloth backend is chosen, the same name with an `-unsloth` suffix). The worker starts only
images on the allowlist and **never pulls** an image: the image must already be on the
machine. On NVIDIA machines and the DGX Spark, `./run.sh` pulls the prebuilt images of the
installed release and tags them with these names, and builds on the machine whatever it cannot
pull. If an image is missing, the job fails with an `infrastructure` error and the message
says what to do (`./run.sh`; to build by hand, `make build-training-all build-export`, or
`make build-training-spark` on a DGX Spark).

### Work directory and config.json

For every run, the worker opens a directory named after the run id under
`HOST_WORKSPACE_ROOT` and mounts it in the container as `/workspace`:

```text
/workspace/
  config.json     the schema-validated configuration generated by the platform
  data/           dataset files and the split manifest (_splits.jsonl)
  output/         checkpoints/, versions.json, pip-freeze.txt
  cache/hf/       where the model is downloaded when there is no shared cache
  logs/           log chunks
```

`config.json` holds the template key, the resolved configuration, a dataset summary (format,
content and split hashes, file list), the base model information (`hf_id` or `local_path`),
the estimated number of steps, the prefix of the checkpoint to resume from, the prefix of the
starting weights, the training backend (`hf` or `unsloth`) and the artifact prefix
(`runs/<run_id>`). The splits are computed once on the platform; the container does not
compute them again, it only applies them. The container never reaches the `datasets` bucket:
the worker copies the dataset files into the job directory.

When the job ends (successfully or not), the job directory is deleted; everything that lasts
is in MinIO.

### Scoped storage credentials

The container does not get MinIO's root credential. For every job the worker gets a
**time-limited credential that is valid only for that job's prefixes** from MinIO STS
(`S3_CREDENTIAL_MODE=scoped`, the default). A training container:

- can write under `artifacts/runs/<run_id>/` (checkpoints, generation samples, logs),
- can read the prefix of the checkpoint it resumes from or starts from,
- cannot read another project's data, and cannot delete any object.

The training credential lives for `SCOPED_CREDENTIALS_TRAINING_TTL_HOURS` (168 hours by
default); a running training job cannot renew its credential, so this value cannot be shorter
than the training time limit (the platform checks this at startup). If the credential cannot
be obtained, the job does not start and becomes `failed` / `infrastructure`. The temporary
credential never appears in API responses, logs, `config.json` or the reproduction bundle.

### Network: egress and isolated

| `ALLOW_TRAINING_EGRESS` | Docker network                                                   | Can reach                                                       | Where the model comes from          |
| ----------------------- | ---------------------------------------------------------------- | --------------------------------------------------------------- | ----------------------------------- |
| `true` (default)        | `TRAINING_NETWORK` (`akort_egress`)                              | The internet, MinIO, MLflow, the API; **not** Postgres or Redis | Can be downloaded from Hugging Face |
| `false`                 | `TRAINING_ISOLATED_NETWORK` (`akort_isolated`, `internal: true`) | Only MinIO, MLflow, the API                                     | Only from the shared cache          |

If the network does not exist or does not meet the conditions (the isolated network is not
`internal`, or Postgres or Redis is attached to the egress network), the container is not
started. With egress off, the Hugging Face libraries are put into offline mode
(`HF_HUB_OFFLINE=1`, `TRANSFORMERS_OFFLINE=1`, `HF_DATASETS_OFFLINE=1`); preflight tells you
before queuing the job if the model is not in the cache. This is an installation-wide setting;
it does not change per job.

> **Note:** On the `local-process` (Mac) path there is no network-level isolation. With egress
> off, the process is only put into Hugging Face offline mode, and preflight shows this as a
> warning.

### Shared Hugging Face cache

If `TRAINING_HF_CACHE_VOLUME` is set to a named volume or an absolute host path, it is mounted
in the container as `/cache/hf` and all runs use the same model files. If it is empty, every
run downloads the model again into its own job directory (`/workspace/cache/hf`), and that
copy is deleted when the run ends. On a Mac the cache is under `HOST_WORKSPACE_ROOT/hf-cache`
and is shared between runs.

### The Hugging Face token goes only where it is needed

The saved Hugging Face token is not given to every job. The decision is made when the job
starts (`services/hf_access.py`):

- If the base model is gated in the catalog (`requires_hf_token`) and has no local path, the
  **download token** is given to the job as `HF_TOKEN`.
- A training job with a public model sees no token at all.
- The **publish token** is given only to a Hub publishing job; a training container never
  sees it.

The reasoning: the container processes the model the user chose, and in theory a model from
the Hub could run code and read a token from the environment. The training scripts also load
models with `trust_remote_code=False`. For token settings, see
[Administration and security](/app/docs/yonetim).

### Container hardening

Every job container starts with these Docker options (`job_container_hardening`):

| Option         | Value                                             | What it gives                                                                                         |
| -------------- | ------------------------------------------------- | ----------------------------------------------------------------------------------------------------- |
| `cap_drop`     | `ALL`                                             | All Linux capabilities are dropped; GPU access is a device mount, not a capability                    |
| `security_opt` | `no-new-privileges:true`                          | Privileges cannot be raised through setuid binaries                                                   |
| `read_only`    | `JOB_READ_ONLY_ROOTFS=true`                       | The root file system is read-only; code cannot write to the image or the libraries                    |
| `tmpfs`        | `/tmp` and `/home/trainer`, `JOB_TMPFS_SIZE` (4g) | Writable temporary space; no `noexec`, because torch/triton load the kernels they compile from `/tmp` |
| `pids_limit`   | `JOB_PIDS_LIMIT` (8192, at least 256)             | A fork bomb cannot bring down the host                                                                |
| `ipc_mode`     | `private`                                         | The host's shared memory is not visible                                                               |
| `shm_size`     | `JOB_SHM_SIZE` (8g)                               | `/dev/shm` for DataLoader workers and vLLM                                                            |

The only writable places are the mounted job directory, the HF cache, `/tmp` and `$HOME`. The
container runs as the `trainer` user (uid 1000). Templates that need a GPU get all GPUs mounted
as devices; templates that need none (for example tabular classification) get none.

> **Warning:** If a template tries to write somewhere on the root file system and fails with
> _"Read-only file system"_, the workaround is `JOB_READ_ONLY_ROOTFS=false`. Templates are not
> expected to write to such a place; if you had to use this setting, report which template
> tried to write where by opening an issue on the project's GitHub.

### Memory guards

The memory ceilings are set before the container starts and before the model is loaded:

- Per-process CUDA ceiling: if `TRAINING_CUDA_MEMORY_FRACTION` is greater than zero, the
  training script applies `torch.cuda.set_per_process_memory_fraction(fraction)` before loading
  the model (`training/common/memory_guard.py`). Going over it becomes an `OutOfMemoryError`
  before the driver is involved; the script exits with code 2, and the platform takes the OOM
  path. The default is 0 (off); 0.75 in the DGX Spark profile.
- Start gate: if `TRAINING_MIN_MEM_AVAILABLE_MB` is greater than zero and the host does not
  have that much free memory, the container is not started; the worker waits at most
  `TRAINING_MEMORY_WAIT_SECONDS`, then the job fails with that reason.
- Host RAM limit: when it starts, every job container (training, evaluation, export, RAG,
  inference session) gets a cgroup limit equal to the host's free memory at that moment
  (MemAvailable) minus 1.5 GB, and at least 2 GB (`TRAINING_JOB_MEMORY_LIMIT_MB=-1`, the
  default; the margin is `TRAINING_JOB_MEMORY_HEADROOM_MB`). You can give a fixed value instead,
  and `0` turns the limit off. When the limit is exceeded, the kernel stops the container
  (`OOMKilled`), not the host, and the job closes with **Out of host RAM (OOMKilled)**
  (`host_oom`). This is not a GPU OOM: it is not retried with a smaller batch, because model
  loading and the data live in host RAM. The limit is written at the start of the job log, on
  the `[memory_guard] Host RAM limit` line. The job container also gets glibc's
  `MALLOC_MMAP_THRESHOLD_` variable (`TRAINING_JOB_MALLOC_MMAP_THRESHOLD`, 131072 bytes by
  default, `0` off). With it, large allocations are made with `mmap` and are given back as
  soon as they are freed. Without it, the buffers opened while loading a 4-bit model from a
  bf16 checkpoint stay in the container's memory even after they are freed. On the same
  reference workstation (see
  [Test environments](https://github.com/Yaman-yagiz/akort/blob/main/docs/test-environments.md)),
  an Unsloth job with Qwen3-1.7B used 1.7 GB of anonymous memory with this setting instead of
  3.6 GB; with the setting off, the job stopped with `host_oom` on that machine with 5 GB of
  free memory. On unified memory (DGX Spark) this limit is not applied to GPU jobs: there,
  CUDA allocations do not count against the cgroup, and the CUDA ceiling above applies.
- Fixed RAM limit for jobs that need no GPU: if `TRAINING_CPU_JOB_MEMORY_LIMIT_MB` is set (48 GB
  in the DGX Spark profile), it replaces the automatic limit for these jobs.
- Inference session share: if an open vLLM session holds a share of the memory, the next job's
  CUDA ceiling is lowered by that share; if no room is left, the job is not started.

Why and when these are needed is explained in [DGX Spark](/app/docs/donanim#dgx-spark).

## Inside the container: the training script

As an example, this section follows the script of the main template, `llm-sft-lora`
(`training/llm_sft_lora/train.py`); the other templates use the same shared code
(`training/common/`). The model, the data and the loss function change from template to
template; the event contract does not.

### 1. Start

1. `/workspace/config.json` is read and the event sender (`Reporter`) starts. The CUDA memory
   ceiling is applied here, before the model is loaded.
2. The `loading_model` stage is reported; the whole configuration is written to MLflow as
   parameters.
3. `seed` (42 by default) is given to Python, NumPy and torch. If `deterministic` is on, torch
   is forced to use deterministic algorithms.

### 2. Loading the model

- The tokenizer and the model are loaded from the catalog's `local_path` or `hf_id`; `HF_TOKEN`
  is used only if the job was given one.
- With `quantization='4bit-nf4'`, the model is loaded with bitsandbytes NF4 (double
  quantization on, compute dtype `bnb_4bit_compute_dtype`); with `8bit`, with LLM.int8().
  Then the model is prepared for k-bit training.
- Weight dtype: on CUDA, bfloat16 if `bf16` is on, float16 otherwise. Outside CUDA (MPS, CPU)
  the model is loaded in **float32**; mixed precision is turned on only on CUDA.
- The LoRA layers are added with `lora_r`, `lora_alpha`, `lora_dropout` and the target modules.
  The share of trainable parameters is written to the log: _"LoRA parameters: x / y (z%)"_.
- If `training_backend` resolved to Unsloth, the model is built with Unsloth's kernels; the
  tokenizer, data handling and events are the same.

### 3. Loading and tokenizing the data

The stage becomes `tokenizing`. The rows under `data/` are divided into train, validation and
test according to the platform's split manifest, and turned into message lists according to
the dataset's **recorded** format (`instruction`, `messages`, `sharegpt`). The chat template
is applied to every example, which is cut at `max_seq_length`, and with
`train_on_completions_only` on, only the tokens of the assistant's answers enter the loss (the
rest are masked with `-100`). This is the same logic you see in the tokenization preview. With
`packing` on, the examples are turned into one stream and cut into blocks of `max_seq_length`.
If the training split is empty, the script reports `data_error` and exits with code 1.

### 4. The training loop and its events

The Hugging Face `Trainer` runs the training; the connection to the platform goes through
`PlatformCallback`:

| When                                | What happens                                                                                                                                                                                                    |
| ----------------------------------- | --------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| Every `logging_every_n_steps` steps | The loss and other values are sent as `metric` events (training values with the `train/` prefix, evaluation values with `eval/`), followed by `progress` (step, epoch, total steps, ETA, speed) and `heartbeat` |
| Every `eval_every_n_steps` steps    | Evaluation on the validation split; the stage becomes `evaluating` (if the value is 0 or there is no validation split, no periodic evaluation happens)                                                          |
| Every `save_every_n_steps` steps    | A checkpoint is written, uploaded to MinIO, and a `checkpoint` event is sent (with early stopping on, the save step can be aligned to the evaluation step)                                                      |
| Every `sample_every_n_steps` steps  | Generation samples are taken with the `sample_prompts` (**Generation samples** tab)                                                                                                                             |
| Every step                          | The cancel flag is read; every 25 steps the API is also asked                                                                                                                                                   |

Speed and ETA are computed from the steps this process ran itself: `steps/s` is the average
since the process started, and `ETA = (total steps − step) / steps/s`. In SFT,
`tokens/s = effective batch × max_seq_length × steps/s`; if your sequences are shorter than
`max_seq_length`, this is an upper bound.

> **Technical detail:** `Reporter` collects events in a background thread and sends them to
> `POST /internal/runs/{run_id}/events/batch` every 50 events or at most every 2 seconds, with a
> short-lived JWT that belongs to this job (3 attempts). The training loop is never blocked by
> the network; if the queue grows beyond 10,000 events, events are dropped and this is written
> to stderr. Metrics are also written to MLflow at the same time (with `_` instead of `/` in
> MLflow). Logs are printed to stdout, environment variable values that look like secrets are
> masked, and the logs are uploaded in chunks under `runs/<run_id>/logs/` every 60 seconds.

### 5. Checkpoints

Every checkpoint is written under `output/checkpoints/checkpoint-N`, gets a `manifest.json`
next to it (step, epoch, metric, file list, whether it is a cancellation checkpoint), and is
uploaded to the `artifacts/runs/<run_id>/checkpoints/step-N/` prefix. A checkpoint carries
only a metric **measured at its own step**; if no evaluation ran at that step, the value stays
empty.

The **local copies** of older checkpoints whose upload completed are deleted while training
runs; the job directory keeps only the last checkpoint, the best one (restored at the end with
early stopping), and the last good checkpoint the instruction-following guard would return
to. This way a long full fine-tune does not fill the disk; otherwise, for example, 16
checkpoints × 1.3 GB would stay on disk until the job ends. A checkpoint with a file that could
not be uploaded is not deleted. The retention policy (`keep_best_n`, `keep_last_n`) is
separate from this and applies to the copies in MinIO.

The API checks that an incoming checkpoint path is under the run's own prefix
(`runs/<run_id>/`); otherwise it refuses the record. The **Best** badge is based on
measurement: the checkpoint with the best value, in the metric's direction (lower is better
for loss, higher for F1), is chosen. If there is no metric at all, no badge is set, but the
run is still linked to the **last** checkpoint; the model version and evaluation use that
checkpoint.

### 6. Finishing

With step-based evaluation, the last step is measured **before** the last checkpoint is saved;
that way the last checkpoint carries its own metric too and can be chosen as **Best**;
otherwise the last checkpoint would have no metric and the badge would stay on an earlier step.
The stage becomes `saving` and the final model is saved in the job directory. If there is a
validation split and the job was not cancelled, a final evaluation runs (if the last step was
already measured, the same model is not measured twice; if early stopping restored the best
checkpoint, this measurement goes out as a summary in a `final_metrics` event and adds no
point to the chart), and the stage becomes `done`. The script returns its exit code: 3 if it
was cancelled, 0 on success. If an OOM exception is caught, an `oom` error is reported and the
code is 2; for other exceptions, the stack trace is written to the log and the code is 1.

> **Note:** The job directory is deleted when the run ends. The lasting weights are the
> checkpoints uploaded to MinIO; the model version, evaluation and exports use them.

## After the container exits

### Verdict first, post-processing second

The worker first writes only the **verdict**: duration, state, error code and message. In the
error message, the specific error the script reported (for example `KeyError: …`) comes before
the generic "runtime error" sentence. The resource reservation is released, the node is
_Online_ again, and the state is pushed to the browser. Then the post-processing steps run,
each protected **on its own**; one failing does not skip the others and does not change the
job's state:

| Step                | When                   | What it does                                                                                                                                                |
| ------------------- | ---------------------- | ----------------------------------------------------------------------------------------------------------------------------------------------------------- |
| Reproduction bundle | always                 | Writes the reproducibility bundle (below)                                                                                                                   |
| Retention policy    | completed or cancelled | Deletes checkpoints outside `keep_best_n` (1 by default) and `keep_last_n` (2 by default); protected checkpoints and the one the run uses are never deleted |
| VRAM profile        | completed              | Writes the measured peak memory to the base model's profile; if the next estimate is lower than the measurement, it is raised to match                      |
| Model version       | completed              | Creates a `draft` model version if **Name of the model to produce** was given                                                                               |
| OOM retry           | exit code 2            | Opens a new job with a smaller configuration (below)                                                                                                        |
| Log archive         | always                 | Writes all logs to MinIO as `runs/<run_id>/logs/run.jsonl`                                                                                                  |

If a step fails, the job stays `completed`, but the screen shows _"Training finished, but the
post-processing steps failed."_ with the name of the step affected (`post_processing`).
Finally the MLflow run is closed as `FINISHED` or `FAILED`, the `run.completed` /
`run.failed` webhook is sent, and the job directory is deleted.

The moment post-processing ends is written to the run (`post_processed_at`, in the job's `run`
field in the API), and a `post_processed` event is pushed to the browser. The verdict arrives
a few seconds earlier, so in the meantime the run page says _"Training finished; the model
version and the reproducibility package are being prepared."_ and does not show the **Create
version** button. This prevents a second copy of the version that is about to be created
automatically. When the signal arrives, the version, the checkpoint list (with the retention
policy applied) and the warnings are refreshed. A client working through the API should also
wait for this field before reading derived outputs. For jobs that never ran post-processing
(ones that failed during preparation, or were orphaned), the field stays empty; the page waits
at most two minutes after the end.

### Model version

If **Name of the model to produce** is left empty on the form, no model version is created. If
it is filled in, a version of the fine-tuned model with that name (created if it does not
exist) is made with the next version number, in the `draft` state, linked to the run's best
(or last) checkpoint. A snapshot of the metrics is copied to the version, and an audit record
and a model card are produced. For what comes next (evaluation, promotion, export), see
[Models and publishing](/app/docs/modeller).

### MLflow record

MLflow is optional and off by default (`MLFLOW_TRACKING_URI` is empty). When it is off, the
records in this section are not made, and the run is still kept in full on the platform. When
it is on:

For every run, the worker opens an MLflow run named after the job in the `project-<project_id>`
experiment and writes the flattened configuration as parameters; the container writes the
metrics. If MLflow cannot be reached, training is not blocked: the tracking is lost, the job is
not. MLflow's model registry is not used; the platform's database is the source of truth for
model versions.

### Reproducibility and the run report

The **Reproduction bundle** (the **Reproduction bundle** button in the run page header)
contains the git commit, the library versions (`versions.json`), the output of `pip freeze`,
the resolved configuration, the seed, the data hashes, the image's immutable id, and the
measurements (duration, peak VRAM, average GPU utilization, final metrics). The bundle gives
one of three verdicts, with its reasons:

| Verdict              | What lowers it                                                                                                                                                                                                                                           |
| -------------------- | -------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| **Reproducible**     | No blockers and no warnings                                                                                                                                                                                                                              |
| **Best effort**      | The image id could not be resolved or the image was not pushed to a registry, the training image has no commit label or was built from a dirty tree, deterministic mode is off, the declared and the measured accelerator differ, there is no split hash |
| **Not reproducible** | A mock run, the git commit could not be found, the working tree is dirty, the dataset has no content hash, the container did not report its versions                                                                                                     |

The commit cannot be read from the repository inside the container (the image has no `.git`);
it is written when the images are built. `make up`, `./run.sh` and `make build-training*` put
the commit (with `-dirty` at the end if the working tree is dirty) in the image's
`org.opencontainers.image.revision` label. The **Evidence** tab shows two commits: **Commit**
is the platform's (the API and worker image), and **Training image commit** is the commit the
training code was built from. The images are built separately, so the two can differ; this is
not a problem, as both are recorded. With older images that lack this label, a run comes out
_Not reproducible_ (commit not found) or _Best effort_ (no label on the training image);
rebuild the images. A platform image built from a dirty tree gives _Not reproducible_: commit
your changes and rebuild.

On a Mac (`local-process`) no image is used, so the image id is never resolved, and the
verdict is _Best effort_ at best. There the worker runs from the repository, so the commit is
read directly from git. The run report on the **Report** tab gathers all of this and the
resource usage into one Markdown document; it produces no new numbers, and writes _"not
measured"_ for a field that was not recorded.

## Monitoring a run

### Live stream

The run detail page ([Training](/app/runs) → a run) does not poll; the server pushes (SSE).
Every accepted event is written to the database and goes through a Redis pub/sub channel to
the `/api/v1/runs/{run_id}/stream` stream. The queue and GPU state come separately from the
`/api/v1/system/stream` stream.

> **Technical detail:** The browser's `EventSource` cannot send headers. So that the
> long-lived session token is not written into the URL (and the server's access log), the
> client first gets a single-use ticket that is valid for 60 seconds from
> `POST /api/v1/stream-tickets`, and opens the stream with it.

### Logs

The worker also reads the container's stdout/stderr: lines are saved in groups of 20 or at
least every second. Lines containing `traceback`, `error`, `exception` or
`cuda out of memory` are marked at the `ERROR` level. The database keeps the last 2,000 lines
per run (the **Logs** tab); all of them are written to the archive in MinIO when the run ends.
For progress bars such as tqdm, only the final state is saved. An identical line is saved at
most 5 times. Later copies are counted, and a single summary line is added at the end of the
stream: _"[platform] The following line was repeated N more times; repeats after the first 5
were not recorded: …"_. The reason for this rule: with 8-bit QLoRA, bitsandbytes prints a
warning on every matrix multiplication, so a training run of 45 steps can produce 235
thousand log lines, and saving them all slows the job down.

### Metrics

Metrics appear as time series on the **Metrics** tab. The database keeps at most 20,000 metric
rows per run; beyond that the series is thinned while keeping the first and last points and
the minimum and maximum of every bucket. The full series is in MLflow.

### GPU telemetry

While the container runs, the worker takes a GPU sample from the provider every 5 seconds:
used and total memory, utilization, temperature, power, throttling and system RAM. The run's
**Peak VRAM** is the largest of these samples. At the same interval, the job's host memory is
read from the container's cgroup: anonymous and shared memory (the reclaimable file cache is
not counted, because a job that reaches its limit gives it back). The largest value is the
run's peak host RAM; it is measured even on a node without GPU samples, but not on a Mac (the
local process provider). The samples are 5 seconds apart, so a shorter spike may not reach the
peak. A value that cannot be measured is not made up: macOS does not report GPU utilization
without elevated privileges, so on a Mac utilization shows as `—` (not zero). On a Mac, memory
is measured from the footprint of the training process tree; on NVIDIA it is read from NVML,
and on a DGX Spark from the system pool
([Telemetry and where measurements come from](/app/docs/donanim#telemetry-and-where-measurements-come-from)).

### Heartbeats and orphaned jobs

The worker writes a heartbeat every 5 seconds during preparation and while the job runs;
every event from the container also counts as a heartbeat. The sweeper on the CPU worker runs
every minute:

- A job in `preparing` or `running` that has had no heartbeat for 90 seconds becomes
  `orphaned` (_"The worker heartbeat stopped. You can resume from the last checkpoint."_).
- A job that shows as `queued` but has had no counterpart in the queue system (arq) for 180
  seconds is queued again once, unchanged; if it disappears a second time, it becomes `failed`
  / `infrastructure`.

### Job supervision and the time limit

A container lives independently of the runner that started it. Two layers keep an unattended
container from holding memory (`workers/supervision.py`):

1. Lease: while waiting for the container, the runner holds a 90-second lease in Redis and
   renews it every 30 seconds. If arq cancels the runner (time limit or worker shutdown), the
   container is stopped: SIGTERM, then SIGKILL 30 seconds later. If the time limit was
   exceeded, the job becomes `failed` / `infrastructure`; if the worker was stopped, it becomes
   `orphaned`.
2. Sweeper: every minute, both workers stop containers that have no lease and are older than
   120 seconds, and close their records with the reason _"No worker was running this training;
   the orphaned training was stopped."_

The longest a job on the GPU queue can run is `TRAINING_JOB_TIMEOUT_HOURS` (24 hours by
default). The limit is a safety net that catches stuck jobs; it is not a reason for a long
training run to be left half done:

- Early warning: preflight warns when the measured time estimate exceeds the limit, and says
  how many resumes will be needed. If there is no measurement (the model runs on this hardware
  for the first time), no number is made up; instead, during the run the worker checks the ETA
  every minute, and if the limit will be exceeded, the run page gets a one-time _"Training will
  exceed the time limit"_ warning that says how many hours it will take and roughly at which
  step it will stop. A `run.time_limit_risk` webhook event is sent at the same time.
- Automatic resume at the limit: training stops at the limit after writing a checkpoint, and
  the job becomes `failed` / `infrastructure` (_"Training exceeded its 24-hour limit and was
  stopped (TRAINING_JOB_TIMEOUT_HOURS)."_). The platform then opens and queues a new job through
  the same **Resume from checkpoint** path; the source job's page shows an _"Automatic resume"_
  note with a link to the resumed job, and a `run.auto_resumed` webhook event is sent. At most
  `TRAINING_AUTO_RESUME_MAX` (3 by default) automatic resumes happen in a row; a resume you
  start by hand resets the counter, and `0` turns the feature off.
- When it does not resume: if no new checkpoint was written since the last resume (training
  may be stuck), if the checkpoint does not carry the training state (`trainer_state.json`), if
  the template does not support resuming, or if the limit was reached, no resume is opened, and
  the source job's page says why. A worker shutdown (`orphaned`) is not resumed automatically;
  the interface offers a manual resume.

## Cancel, resume and retry

### Cancelling

The **Cancel run** button asks you to type the run's name exactly and to enter a reason. Then:

1. If the job is in the queue, it becomes `cancelled` at once (_"Cancelled while queued."_).
2. If it is running, the worker sees the request within two seconds and sends SIGTERM to the
   container. The script reads the flag at the next step, stops training, writes a
   **cancellation checkpoint** and exits with code 3.
3. If the container does not exit within `JOB_CONTAINER_STOP_GRACE_SECONDS` (120 seconds by
   default), it is killed. The job still becomes `cancelled`; the message says the cancellation
   checkpoint may not have been written and that the last uploaded checkpoint is valid. If the
   process crashes with its own error during cancellation (an exit code other than 3), the job
   becomes `failed` and the message says the crash happened during cancellation. A job whose
   cancellation was requested is not retried with a smaller configuration, even if it ends
   with OOM.

The retention policy is applied to a cancelled run too; its checkpoints stay, and it can be
resumed.

### Deleting a run

A finished (cancelled, failed or completed) training run can be deleted by someone with the
`training:delete` permission in the project (**Maintainer**, **Owner** or an administrator).
The **Delete training** button on the run's page (shown only with that permission) asks you to
type its name exactly. The run's records, metrics, logs, checkpoints and stored files
(`runs/<run>/`) are deleted permanently; a model record that was opened for this run and has no
other use goes too. The dataset is not deleted. The deletion is written to the audit log as
`training_job.delete`.

The lineage is protected, so these cannot be deleted:

- a waiting or running job (`job_active`): cancel it first;
- a trial of a sweep (`job_in_sweep`): it is managed together with the sweep;
- a run that produced a model version (`job_has_model_versions`): delete its versions first (see
  [Deleting a version](/app/docs/modeller#deleting-a-version));
- a run whose checkpoint was used in an evaluation (`job_has_evaluations`).

> **Tip:** A dataset cannot be deleted while a run that used it exists. After deleting a broken
> run, you can delete the dataset too and import it again with the right mapping.

### Resuming from a checkpoint

The **Resume from checkpoint** button appears on jobs that were disconnected (`orphaned`),
cancelled, or failed for a reason where resuming is suggested (`disk_full`; `infrastructure`
caused by the time limit or a runner error). To pause a training run, cancel it: training
stops after writing a checkpoint, and you continue later with this button. It opens a **new
job** that starts from the run's newest checkpoint that has not been deleted (named
`… (resume @step)`, tagged `resumed`; in a chain the name does not grow, only the last step is
shown); through the API you can also choose a specific checkpoint. The optimizer state and the
step counter are restored from the checkpoint. No resume is opened while the source job is
still queued or running, and a second one is not opened if a resume job from the same
checkpoint is already waiting. For disconnected jobs, the **Disconnected jobs** list on the
[Infrastructure](/app/infrastructure) page also has a **Resume** button.

Resuming is different from **Start from a previous version**: the latter takes only the
weights, builds the optimizer from scratch and starts the step counter at 0. You cannot ask for
both in the same job.

### Automatic downscale after OOM

For a job with exit code 2 (OOM), the platform opens **once** a new job with a smaller
configuration (named `… (auto-downscaled)`, tagged `auto-downscaled`) and queues it:

```text
if per_device_batch_size > 1:  new batch = batch // 2
                               gradient_accumulation_steps × (batch // new batch), at most 64
                               → the effective batch is mostly kept (it shrinks with an odd batch or at the 64 cap)
if the batch is already 1:     max_seq_length × 0.75, rounded down to a multiple of 8, at least 128
                               (only if max_seq_length ≥ 256)
if neither is possible:        no retry
```

If memory ran out **while the model was loading** (before the first step), the rule above is
not applied: the batch and the sequence length do not make loading smaller. In that case the
retry only turns quantization on: `quantization` `none` becomes `4bit-nf4`, and the other
settings are kept. If the model is already quantized, if the template has no quantization
field, or if the machine does not support 4-bit (bitsandbytes), no retry is opened. Details:
[Training parameters](/app/docs/egitim-parametreleri).

The retry keeps the source job's starting point (the same checkpoint, or the weights of the
same version). If the retry itself runs out of memory, there is no second attempt. The run
page shows an **Auto-downscale applied** badge, and the run report says the model was trained
with settings that fit, not the ones you asked for.

> **Warning:** When `max_seq_length` is lowered, long examples are cut earlier; the result is
> not the training you designed. To solve a memory problem for good, set up the configuration
> correctly from the start with the estimates and suggestions in
> [Hardware, memory and capacity](/app/docs/donanim).

A job can run for `TRAINING_JOB_TIMEOUT_HOURS` (24 by default); see
[Job supervision and the time limit](#job-supervision-and-the-time-limit) for what happens at
the limit. Cloning a run (on a failed run, **Clone and fix**) opens the form with the same
settings, so you can change what failed and start again.

## When a run fails

Every failed job shows a stable **summary code** and a separate **Raw output** block: the
summary is built in the interface language, and the container and script output is shown as
recorded, not translated (`services/failure_text.py`). The most common ones:

| On screen                                                                  | What it means                                                                                              | What to do                                                                                                                                    |
| -------------------------------------------------------------------------- | ---------------------------------------------------------------------------------------------------------- | --------------------------------------------------------------------------------------------------------------------------------------------- |
| GPU memory ran out (OOM).                                                  | The model or the batch did not fit in memory                                                               | Wait for the automatic downscale job, or lower the batch, `max_seq_length` or the quantization                                                |
| The training script reported a data error.                                 | An empty split, a single class, a wrong format and the like                                                | Read the sentence in the raw output; fix the dataset and the split                                                                            |
| The container exited with a runtime error.                                 | The script failed with an exception                                                                        | Look at the stack trace in the raw output and at the **Logs** tab                                                                             |
| The training container could not be started.                               | The image is missing, Docker cannot be reached, the network is missing, the memory gate, a session's share | Follow the reason in the raw output; build the image or stop the open session                                                                 |
| The job could not complete because of an infrastructure error.             | For example the job's own S3 credential could not be obtained                                              | Check the state of MinIO and the worker                                                                                                       |
| Training exceeded its … hour limit and was stopped                         | `TRAINING_JOB_TIMEOUT_HOURS` ran out                                                                       | Resume from the last checkpoint, or raise the time limit                                                                                      |
| The worker heartbeat stopped.                                              | The worker crashed, the machine went to sleep, the network dropped                                         | Start the worker; **Resume from checkpoint**                                                                                                  |
| No worker was running this training; the orphaned training was stopped.    | The worker was killed or the machine restarted; the container was left without a lease                     | Resume from the last checkpoint                                                                                                               |
| Training finished, but the post-processing steps failed.                   | Training ended; for example the version or the reproduction bundle could not be written                    | Look at the step named in the message; the checkpoints are in place                                                                           |
| The job lost its queue entry a second time …                               | Redis or the GPU worker is not taking the job                                                              | Check Redis and the GPU worker, then start the job again                                                                                      |
| The container exceeded its host RAM limit (…) and was stopped (OOMKilled). | The container went over its host RAM limit                                                                 | Wait for running jobs to end and close large programs; a smaller batch is usually not enough, because model loading and data live in host RAM |

> **Technical detail:** The container's exit code tells the worker what happened: `0`
> success, `1` error, `2` out of memory (eligible for the automatic retry), `3` cancelled.

A common preflight error on a Mac is `bitsandbytes_unavailable`; switch to bf16 LoRA with
**Apply**. Wrong setups (the worker running in a container on a Mac, the Docker socket not
reachable on Linux) are written to the log when the worker starts, so they are noticed before
the first job. For other problems, see [FAQ and troubleshooting](/app/docs/sss).

## Why metrics are computed in the backend

The evaluation container only produces predictions (`predictions.jsonl`); scores such as F1,
PR-AUC, calibration, WER/CER and recall@k are computed in the backend, in
`app/services/metrics_compute.py` (ADR-0006). The reasons:

- One definition: the same metric comes from the same code for every task and every model; a
  separate implementation per container would produce silent inconsistencies.
- Testability: they are pure functions, tested without a GPU or a container.
- Rescoring: when a threshold changes or a new metric is added, the model is not run again;
  the stored predictions are scored again.
- Domain rules: rules specific to the project's domain (for example hiding accuracy in
  cybersecurity) are applied in one place.

Some metrics are also needed during training (for example WER per step in ASR). For that, the
same file is copied to `training/common/metrics.py`, and a test checks that the two copies stay
identical. The `eval/` values plotted during training are a monitoring tool; the numbers to
rely on when comparing models come from the runs described in
[Evaluation](/app/docs/degerlendirme).

## Checklist

- The **Summary and preflight** panel has no blocking finding, and you read the warnings.
- You approved the tokenization preview (for templates that require it).
- If you want a model version, **Name of the model to produce** is filled in.
- In the **What actually runs** panel, the image, network and token rows are what you expect.
- If there are jobs ahead of you, you know you will wait your turn (GPU concurrency 1; with
  several slots, your job starts when it fits in the memory budget).
- While it runs, watch **Metrics**, **Logs** and the peak VRAM; if you need to cancel, know
  that a checkpoint will be written.
- When it finishes, look at the reproducibility verdict and the gap between estimate and
  measurement on the **Evidence** and **Report** tabs.
