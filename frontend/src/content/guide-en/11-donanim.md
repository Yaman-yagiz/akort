# Hardware, memory and capacity

This chapter explains what decides whether a model trains on your machine: where GPU memory
goes, how Akort estimates it, what quantization changes, and why a Mac and a DGX Spark behave
differently. After reading it you can read the **Hardware & Capacity** and **Infrastructure**
pages and solve out-of-memory, slowness and disk problems yourself. Each section keeps general
machine-learning background apart from what Akort itself does. Measured numbers come from the
project's test machines, and each one says where it was measured; the hardware of those machines
is described on
[Test environments](https://github.com/Yaman-yagiz/akort/blob/main/docs/test-environments.md).

## Why memory comes first

In training, the bottleneck is usually accelerator memory, not speed. Model weights, gradients,
optimizer state and activations must all be in memory at the same time. If one of them does not
fit, the job does not run slowly: it fails with an out-of-memory (OOM) error. That is why Akort
estimates the memory a run needs before every run and does not queue a configuration that
exceeds capacity ([How training works](/app/docs/egitim-nasil-calisir)).

There are two kinds of machine:

- Discrete GPU (RTX, A100, H100): the GPU has its own memory (VRAM), separate from system RAM.
- Unified memory (Apple Silicon, NVIDIA DGX Spark): CPU and GPU share one memory pool. There is
  no separate "VRAM" counter; the operating system and every other process use the same pool.

## The Hardware & Capacity page

[Hardware & Capacity](/app/hardware) answers "Which model can this machine train, and which can
it run?" The estimates come from a fixed formula, not from a benchmark table. Where a measured
value exists it is used, and the page says which of the two you are looking at.

### Left column: hardware and model

The **Hardware profile** list holds preset profiles:

| Family                | Profiles                                                                                                                                 |
| --------------------- | ---------------------------------------------------------------------------------------------------------------------------------------- |
| NVIDIA discrete GPU   | RTX 4060 8 GB, RTX 3060 12 GB, RTX 4070 12 GB, RTX 4080 16 GB, RTX 4090 24 GB, RTX 5090 32 GB, A100 40 GB, H100 80 GB                    |
| NVIDIA unified memory | DGX Spark GB10 (128 GB unified)                                                                                                          |
| Apple Silicon         | M1 8/16 GB, M2 16 GB, M2 Pro 32 GB, M3 Pro 36 GB, M3 Max 48 GB, M4 Pro 48 GB, M4 Max 64/128 GB, M5 24 GB, M5 Pro 48 GB, M5 Max 64/128 GB |
| CPU only              | 16 GB, 32 GB RAM                                                                                                                         |
| Assumed               | **Not measured — assumed** (assumes an 8 GB CUDA card; it is not a real product)                                                         |

When the page opens it switches to the machine's measured hardware. Without a measurement it
switches to the profile the installation is set to (`DEFAULT_HARDWARE_PROFILE`) and says below
it that it was not measured; the preflight plans jobs with the same profile. Without either, the
assumed profile stays selected and is labelled as such. With **Custom machine** you enter the
**Compute backend** (NVIDIA CUDA, Apple Silicon (Metal), AMD ROCm, CPU only), **Accelerator
memory** (MB), **System RAM** (MB), **CPU cores** and **Unified memory** yourself. While the
measured machine is selected, **Edit the measured values** copies the measured values into these
fields and switches to **Custom machine**. Use it when you want to set part of the memory aside
for other work and see the calculation again. Below the profile, the backend's capabilities
(bitsandbytes, paged optimizer, flash-attn, llama.cpp, vLLM, MLX) and its notes are listed.

In the **Model** panel you pick a base model from the catalog and set `max_seq_length`,
`batch_size`, `lora_r`, **Context (tokens)** and two quantization selectors: **For training** and
**For export and inference**. For a model that is not in the catalog, choose **Enter manually** at
the end of the list and enter the parameter count (in billions), hidden size, layers, attention
heads, key/value heads, vocabulary size and context length. Users with the `catalog:manage`
permission (administrators and platform operators) also see the **Add to catalog**
([below](#adding-a-model-from-hugging-face)) and **Local model**
([adding a local model](#adding-a-local-model)) buttons in this panel.

> **Technical detail:** The active profile is resolved in this order: the profile chosen
> explicitly in the request, then the measured hardware, then the installation's profile
> (`DEFAULT_HARDWARE_PROFILE`, used when nothing is measured), then the assumed profile. The
> response carries the source, so "measured" and "assumed" are never blurred. If the measured
> card matches a card in the catalog (for example RTX 4060 or GB10), bandwidth and TDP are that
> card's vendor figures, and the profile note says so; memory, cores and RAM are the values
> measured on the machine. The catalog's discrete-card profiles do not know the machine's RAM and
> core count, so those fields show "—".

### Calculate tab

Two cards sit side by side:

- Training: **Can be trained**, **Cannot be trained** or **Not supported on this device**, then
  **Estimated memory**, **Utilization**, **Usable memory**, **Method** (**analytic estimate** or
  **calibrated by measurement**) and **Breakdown** (weights, gradients, optimizer state,
  activations, overhead).
- Inference: **Can be run** or **Cannot be run**, then **Total**, **Weights**, **KV cache**,
  **Largest context that fits** and **Estimated speed** (tokens per second).

Below them, the **Recommended configuration** panel shows the best setting that really fits this
hardware: quantization, `max_seq_length`, batch × accumulation, `lora_r` / `lora_alpha`,
optimizer and estimated memory. If it fits but leaves no room, the panel warns "Fits, but with
little headroom". The **Quantization on this hardware** table lists every training quantization
in the catalog with its bits, bytes per parameter, estimated memory and status (a zone badge, or
**Not supported on this hardware**).

If the model is a catalog model that generates text, **Use in a new run** at the bottom of the
panel opens the [new run](/app/runs/new) form with the SFT template, this model and the
recommended values (quantization, `max_seq_length`, batch, accumulation, `lora_r`, `lora_alpha`,
checkpointing, optimizer, bf16). You choose the dataset and the name.

### Model compatibility tab

This tab shows every catalog model against the selected hardware in one table: **Parameters**,
**Trainable**, **Best training quantization**, **Can run**, **Max context** and **Speed**. A
summary at the top reads "X of N models can be trained, Y can be run." "Trainable" means the
[recommended configuration search](#the-recommended-configuration-search) found a result for that
model.

### Quantization tab

The tab shows two separate catalogs. **For training** is how the model is loaded into memory for
training; **For export and inference** is the format produced after training. The training
catalog is filtered by the backend of the selected profile (an Apple profile keeps only the
options without quantization). Each row has the family, bytes per parameter, quality loss and a
**Needs a pre-quantized base model** column; the export catalog also has a **Targets** column.
You cannot train on GGUF; see [Quantization](#quantization).

### Measured hardware tab

The badge in the page header shows where the measurement came from, on every tab: **Host agent**,
**Host mount**, **Inside the container** or **Unavailable**. The first two are trusted. This tab
carries a **Trusted measurement** or **Not a trusted measurement** badge, and below it the
source, machine name, CPU, cores, system RAM, swap in use, memory bandwidth, agent version,
accelerators and disks.

> **Warning:** If the values were read inside a container, the page warns you: on macOS and
> Windows that is Docker's virtual machine, not your computer. Start the host agent for real
> values: `make agent` keeps running, `make agent-once` measures once and prints the result. Both
> measure memory bandwidth, which the speed estimate needs. On Linux (an NVIDIA workstation or a
> DGX Spark) Docker uses no virtual machine, so the cores, RAM and disks the container reads are
> usually the machine itself; on the DGX Spark used for testing, 20 cores and 121.6 GiB of memory
> were read correctly. For a verified measurement, add `AKORT_HOST_METRICS=1` to `.env` and
> restart the platform: the host's `/proc` and root directory are mounted read-only into the API
> and the workers, and the source becomes **Host mount**. This lets the containers read the host
> file system; if you do not want that, use the host agent.
>
> Without the agent, accelerator details come from the GPU worker, whose container reads the
> physical card through NVML. Card name, memory and compute capability come from that reading.
> Bandwidth is not measured that way, so no speed estimate is shown. The mock provider's node
> does not count as a measurement.

### Make or buy tab

This tab works out whether the hardware pays for itself; see
[Capacity planning: make or buy](#capacity-planning-make-or-buy).

## The Infrastructure page

[Infrastructure](/app/infrastructure) shows the state of the GPU, queue, disk and workers. The
overall status refreshes every 10 seconds while jobs run and every 30 seconds when idle; the VRAM
chart refreshes every 15 seconds.

- The page header shows the **Compute provider** (`local-docker`, `local-process` or `mock`) and
  **GPU concurrency**. The second is the number of slots in the GPU queue
  (`GPU_WORKER_MAX_JOBS`: 1 by default, 6 in the DGX Spark profile). With more than one slot, the
  memory ledger decides how many jobs really run side by side
  ([Workers and concurrent jobs](#workers-and-concurrent-jobs)).
- Four gauges: **VRAM** (a used / total bar, red above 90%), **Utilization** (percentage and
  power), **Temperature** ("Clock throttling active" when the card throttles) and **Disk**
  (percentage and free space).
- The **VRAM usage over time** chart covers the last 60 minutes.
- The **Disk** panel has a usage bar, **Total**, **Used**, **Checkpoint space**, **Artifact
  space** and **Threshold**; free space is in the **Disk** gauge above. Past the threshold the
  panel warns "Disk threshold exceeded; new jobs are not being queued."
- **Compute nodes** lists each node's GPU model, VRAM, CPU cores, driver, last heartbeat and
  status: **Online**, **Busy** or **Offline**, and **Heartbeat stale** when the last heartbeat is
  old.
- **GPU cards** appears only on a machine with more than one card. It shows each card's memory,
  utilization, temperature, power and compute capability on its own row. The gauges name the card
  of the latest sample (_VRAM · GPU 1_), and you pick a card above the VRAM chart. See
  [Several GPU cards](#several-gpu-cards).
- **Queue** shows the running job and the training runs waiting; job names from other projects
  are hidden.
- **Disconnected jobs** lists jobs whose worker went down. **Resume** continues from the last
  checkpoint. **Close job** cancels the job and removes it from the list; if the job is still
  running somewhere, its runner sees the cancellation and stops the container.

### Telemetry and where measurements come from

Akort does not make up a value it cannot measure: a field that cannot be measured shows `—`, not
zero. Where the memory value comes from depends on the machine, and this matters when you read
peak VRAM:

| Machine                              | Memory reading                                                                                                          | Utilization % | Power                                                                                                                   |
| ------------------------------------ | ----------------------------------------------------------------------------------------------------------------------- | ------------- | ----------------------------------------------------------------------------------------------------------------------- |
| NVIDIA discrete GPU (`local-docker`) | NVML: the GPU's own used and total memory                                                                               | NVML          | NVML, if the driver reports it (on the 8 GB reference card, an RTX 4060, the driver reported no power, so `—` is shown) |
| DGX Spark (GB10)                     | NVML does not report memory here; it is read from the system pool: total = `MemTotal`, used = `MemTotal − MemAvailable` | NVML          | NVML                                                                                                                    |
| Apple Silicon (`local-process`)      | Resident memory (RSS) of the training process tree, MPS buffers included                                                | Not measured  | Not reported                                                                                                            |

> **Warning:** "Used VRAM" in the chart is the device total. It includes the desktop and any open
> inference session. On a DGX Spark it is the use of the whole pool: the operating system, Docker
> and everything running at the same time. A run's **Peak VRAM** is the job's own share: the
> device use measured right before the container starts is subtracted from the peak. That way the
> memory the desktop uses (~870 MB on the 8 GB reference card) is not counted against the run and
> does not push up the estimate's calibration. On a DGX Spark this difference can also include
> other changes in the pool. On a Mac only the training processes are counted.

## Workers and concurrent jobs

Akort has two workers. The GPU worker (the `gpu` queue) runs training, evaluation and the start
of inference sessions, up to `GPU_WORKER_MAX_JOBS` jobs at once. The default is 1, so a second
training run waits in the queue. In the DGX Spark profile it is 6, and the
[memory ledger](#the-memory-ledger-several-gpu-jobs-at-once) decides which jobs start. The CPU
worker (the `cpu` queue) runs data validation and import, GGUF export, RAG jobs started while the
GPU is busy, and cleanup jobs, up to `CPU_WORKER_MAX_JOBS` at once (4 by default, 1 in the DGX
Spark profile). When the GPU lane is free, RAG embedding goes to the GPU queue and runs on the
GPU (`RAG_DEVICE=auto`).

A training run uses one worker, one process or container, and one GPU. The parallelism is inside
the run: the GPU does matrix operations on thousands of cores at once. Spreading one training run
over several GPUs (DDP) is not supported; on a machine with several cards each job is placed on
one card ([Several GPU cards](#several-gpu-cards)).

|                       | Apple Silicon (Mac)                                       | NVIDIA discrete GPU                                                               | DGX Spark                                                                                                    |
| --------------------- | --------------------------------------------------------- | --------------------------------------------------------------------------------- | ------------------------------------------------------------------------------------------------------------ |
| Where the worker runs | On the host, as a process (Docker cannot reach Metal/MPS) | In a container                                                                    | In a container (arm64)                                                                                       |
| Training              | Python subprocess, MPS, fp32 LoRA                         | A separate GPU container per job (CUDA); bf16 LoRA if it fits, 4-bit QLoRA if not | As on NVIDIA, with unified memory                                                                            |
| At the same time      | 1 GPU job + 4 CPU jobs                                    | 1 GPU job + 4 CPU jobs (raise it with `GPU_WORKER_MAX_JOBS`)                      | Every job that starts a container is on the GPU queue; up to 6 side by side while they fit the memory budget |
| Inference engine      | transformers, requests one at a time                      | vLLM                                                                              | vLLM                                                                                                         |

### The memory ledger: several GPU jobs at once

When `GPU_WORKER_MAX_JOBS` is above 1, every job that starts a container (training, evaluation,
GPU export, GGUF, RAG) asks the memory ledger for room before it starts. The ledger adds up the
memory reserved by running jobs and the share held by open sessions. A new job starts if it fits
in what is left of the budget; otherwise it waits:

```text
budget      = total memory − TRAINING_HOST_MEMORY_RESERVE_MB − ADMISSION_PLATFORM_BASE_MB   (unified memory)
              usable part of the card                                                    (discrete GPU)
reservation = max(2048 MB, estimate × 1.1)
              if the estimate fits the budget and only the 10% margin does not: the whole budget
admitted   ⇔ reservations of running jobs + shares of open sessions + reservation ≤ budget
CUDA cap    = min(TRAINING_CUDA_MEMORY_FRACTION, reservation × 1.3 / total memory)
```

On the DGX Spark used for testing, the node's total memory is measured as 124,542 MB
(121.6 GiB), so the budget is `124,542 − 12,288 − 8,192 = 104,062 MB` (~101.6 GiB). The **Memory
ledger** panel on the Infrastructure page shows this figure. Jobs whose estimates add up within
the budget run side by side; a job that does not fit waits until one of the jobs ahead of it
finishes.

- For training, the estimate is the preflight memory estimate. For evaluation it is the weights
  of the model (or of the local judge, whichever is larger) plus 2.4 GB; for a GPU export, twice
  the weights plus 4 GB; for GGUF, three times the weights (at most
  `TRAINING_CPU_JOB_MEMORY_LIMIT_MB`); for a RAG job, 6 GB. On a discrete GPU, jobs that ask for no
  GPU (GGUF, RAG on the CPU) do not touch the card and do not ask the ledger for room.
- A job that goes over its estimate is the only one that fails with OOM: its CUDA cap sits a
  little above its own reservation and cannot reach the memory of the job next to it. The
  automatic downscale then tries a smaller configuration.
- A waiting job is in the `preparing` state, at the **Waiting for memory** stage. The reason
  (memory needed, budget, what is in use) is written to the job's events and to the **Memory
  ledger** panel on the [Infrastructure](/app/infrastructure) page. A cancelled job gives its room
  back at once.
- No new job may jump ahead of a job that has waited longer than 10 minutes; otherwise small jobs
  could keep pushing a large training run back.
- A job that can never fit does not wait: preflight reports it with the `memory_budget_too_small`
  error, and a job already in the queue fails for the same reason.
- A new inference session must fit in the same budget. If it does not, it is refused with the
  `memory_budget_full` code, which reports the memory held by running jobs and sessions.
- With several slots, the rise in device use includes the other jobs. So a run's peak memory is
  the value the training process reports about itself: the torch allocator's peak, plus the
  process's RSS peak on unified memory. With a single slot, the peak is measured from the rise in
  device use.
- If the process running a job crashes and cannot release its reservation, a sweeper frees the
  reservations of finished jobs and of jobs with no record once a minute. No reservation outlives
  the job timeout.

Measured on the DGX Spark used for testing (LoRA, 4,096 tokens, batch 1; see
[Test environments](https://github.com/Yaman-yagiz/akort/blob/main/docs/test-environments.md)):

| At the same time                                | Tokens/s per job                                          | Total against one job alone  | Lowest free memory |
| ----------------------------------------------- | --------------------------------------------------------- | ---------------------------- | ------------------ |
| 6 × Qwen2.5-1.5B                                | 251                                                       | 93%                          | 76 GB              |
| 4 × Qwen2.5-7B                                  | 140                                                       | 90%                          | 35 GB              |
| 14B + 7B + 1.5B                                 | 117 / 220 / 542                                           | each ~35% of its speed alone | 54 GB              |
| 2 × 32B 4-bit (a third one waited)              | 57                                                        | 90%                          | 46 GB              |
| 7B training + 3 sessions under load             | training 532 (86%); sessions ~25–30% of their speed alone |                              | 61 GB              |
| 3 × 1.5B, Unsloth                               | 1,087 (3,561 alone)                                       | 92%                          | 91 GB              |
| Training + evaluation + GGUF + vllm-ready + RAG | all started within 5 s, none waited                       |                              | 89 GB              |

Jobs running side by side share GPU time. Total training throughput does not grow, and each job
takes longer. What you gain is that the waiting goes away: short jobs and sessions no longer sit
in the queue behind a long training run. A 32B bf16 run reserves most of the budget, so only
small jobs fit beside it and the rest start when it ends. In this measurement 8-bit LoRA held
more memory than bf16 (7B: 27 GB, against 23 GB in bf16) and was slower than both. The estimate
for the first 8-bit run was too low; calibration corrected the estimate for the next run.

> **Technical detail:** The ledger is the `memory_reservations` table (`services/admission.py`).
> Decisions are made one at a time under a PostgreSQL advisory lock (`pg_advisory_xact_lock`), so
> the same free room is never given to two jobs. Opening a session takes the same lock. The slot
> count is kept on top of the ledger, because jobs waiting for memory and session starts also
> hold a slot.

### Several GPU cards

When the machine has more than one NVIDIA card, Akort sees each card separately. The GPU worker's
heartbeat (every 15 seconds) records the list of cards, their memory and their current use; the
**GPU cards** panel on the [Infrastructure](/app/infrastructure) page shows each card on its own
row.

- The new run form and the open-session dialog show a **GPU card** field. **Automatic** places the
  job on the card with the most free memory. If you pick a card, the job runs only on that card:
  while the card is full the job waits its turn and does not move to another card. Evaluation,
  export and RAG jobs are placed on cards automatically.
- A container sees only its own card. The card is given to the job container by its persistent
  id (the NVML UUID), and inside the container it is always `cuda:0`. A job cannot touch another
  card's memory.
- The budget is per card: the memory ledger keeps each card's budget separately. Preflight
  compares the estimate with the memory of the chosen card; for an Automatic job, with the card
  that has the most room left after open sessions are subtracted. A session's memory share is
  computed from the memory of the card it runs on. With the ledger off (one slot) only one job
  runs at a time, and an Automatic job goes to the card where open sessions hold the least.
- Telemetry is read from the job's own card. The **GPU card** row on the run and session pages
  says which card the job runs on and how the card was chosen (Automatic or chosen card).
- On a single-card machine (a desktop with one RTX 4060, or a DGX Spark) the selector does not
  appear and the job runs on that card.

Not supported:

- Splitting one job across two cards. There is no DDP or FSDP in training and no vLLM tensor
  parallelism in sessions, so a job must fit in one card's memory. These paths will not be
  offered until they are verified on a two-card machine.
- Combining cards from different machines. Using GPUs in separate machines for one job needs a
  low-latency, high-bandwidth network that moves gradients or activations at every step: at least
  10 GbE, preferably InfiniBand or RoCE. Two machines linked over Wi-Fi with ~28 ms latency and
  ~27 MB/s, for example, train slower than one machine. The machines may also have different
  processor architectures (a DGX Spark is arm64, a desktop is x86). Each machine runs its own
  platform.

> **Technical detail:** The inventory is kept in `compute_nodes.meta_json["devices"]`
> (`services/gpu_devices.py`). The job's card is written to the `device_index` field of the
> `memory_reservations`, `training_runs`, `inference_sessions` and `gpu_telemetry` tables; records
> with this field empty count as card 0. The card list comes from
> `GET /api/v1/infrastructure/devices`. Training and session requests take the card in the
> `device_index` field; empty means Automatic. If the request names a card that is not on this
> machine, preflight returns the `gpu_device_unknown` error.

### Chatting while a run trains

- If the session was opened before the training run, the chat keeps working. A ready session
  does not hold the GPU queue; its engine runs in a separate process. On NVIDIA and on a DGX Spark
  the session reserves a share of memory, and the memory cap of a training run that starts later
  drops by that share. If no room is left, the run is not queued and the reason is given.
- If a training run is already running and there is one slot, the new session's start job waits
  in the GPU queue until training ends. Training has already taken the memory, and loading a
  second model in the middle of it can make training fail with OOM. With several slots (DGX
  Spark) the memory ledger knows what the training run reserved: the session loads at once if it
  fits in the remaining budget, and is refused with the reason if it does not.
- When both run at the same time they share GPU time: training slows down and answers arrive
  later. For real separation on a machine with several cards, give the session and the training
  run different cards ([Several GPU cards](#several-gpu-cards)); on an A100 or H100, MIG is
  another option.

> **Technical detail:** Frequent maintenance tasks (node heartbeat, system status, orphan process
> sweep, session lease) do not use the worker's job slots; they run in their own loop inside the
> worker process. As queue jobs they would pile up behind a long training run on a single-slot
> GPU worker: after a training run of about four hours, more than a thousand maintenance jobs
> would be waiting, and a session opened afterwards would sit behind that pile for minutes.

## Where GPU memory goes

This section starts with general machine-learning background; how Akort computes it is in
[the next section](#how-akort-estimates-memory).

Five things sit in memory during training:

```text
total ≈ weights + gradients + optimizer state + activations + overhead
```

### Weights

The model's parameters. Think of each parameter as one number, and of each number as taking a
few bytes.

```text
weight memory = parameter count × bytes per parameter
```

| Format           | Bytes per parameter (general) | What Akort counts |
| ---------------- | ----------------------------- | ----------------- |
| fp32             | 4                             | 4.0               |
| bf16 / fp16      | 2                             | 2.0               |
| 8-bit (LLM.int8) | ~1                            | 1.05              |
| 4-bit NF4        | ~0.5                          | 0.55              |

Example: Qwen2.5 1.5B has 1,540,000,000 parameters in the catalog. In bf16 that is
`1.54 × 10⁹ × 2 = 3.08 × 10⁹ bytes ≈ 2,937 MiB` (~3 GB); in 4-bit NF4 it is
`1.54 × 10⁹ × 0.55 ≈ 808 MiB`. Mistral 7B (7.25 billion parameters) takes ~13,828 MiB in bf16 and
~3,803 MiB in NF4.

### Gradients

Backpropagation keeps one gradient for every trained parameter; frozen parameters have none. In
full fine-tuning, gradient memory is as large as weight memory. With LoRA it is only as large as
the adapter parameters.

### Optimizer state

Adam and AdamW keep two moments for every trained parameter: the mean `m` and the second moment
`v`. In fp32 that is `2 × 4 = 8 bytes per parameter`; 8-bit optimizers need about
`2 × 1 = 2 bytes`. As a rule of thumb, mixed-precision full fine-tuning with Adam needs ~16 bytes
per parameter (2 for the weight, 2 for the gradient, 4 for the fp32 master copy and 8 for the
moments). That is why full fine-tuning soon becomes impossible on small cards.

### Activations

In the forward pass, each layer's intermediate outputs are kept for backpropagation. Their size
depends on the input, not on the model: roughly `batch × sequence length × hidden size × layers`.
Doubling the batch or `max_seq_length` roughly doubles the activations. In language models the
logit tensor of the last layer (`tokens × vocabulary size`) can be large on its own; with
vocabularies of 150 thousand tokens it dominates. In training each logit element takes about
12 bytes: the logit and its gradient in model precision, an fp32 copy for the loss, and the
log-softmax.

Gradient checkpointing does not keep most activations and recomputes them during
backpropagation. Memory drops; in exchange the forward pass runs one more time and training slows
down.

### KV cache (inference)

When generating text, the model keeps a key (K) and a value (V) vector for every token it has
seen, in every layer, so it does not recompute the past for each new token. The KV cache decides
memory in inference, not in training:

```text
KV cache = 2 × layers × KV heads × (hidden size / attention heads) × tokens × concurrent sequences × 2 bytes
```

Models with grouped-query attention (GQA) have fewer KV heads than attention heads, and the cache
shrinks by the same ratio. Example: Qwen2.5 1.5B has 28 layers, 2 KV heads and 128-dimensional
heads, so one token takes `2 × 28 × 2 × 128 × 2 = 28,672 bytes`. A 4,096-token context takes
~112 MiB, a 32,768-token context ~896 MiB. Each concurrent sequence multiplies this.

### Overhead

The CUDA context, cuBLAS/cuDNN workspaces and memory fragmentation do not appear in the formulas,
but they take real space. That is why a fixed overhead and a safety margin are added on top of the
estimate.

## Why LoRA and QLoRA save memory

LoRA freezes the base model's weights and adds two small matrices (`A: d_in × r` and
`B: r × d_out`) next to selected linear layers; only these are trained. Gradients and optimizer
state are then kept for a few million parameters instead of billions.

```text
LoRA parameters per module = r × (d_in + d_out)
```

QLoRA adds one step: the frozen base weights are loaded as 4-bit NF4, and the adapters train in
16 bits. Weight memory drops to about a quarter.

With Akort's formula, Qwen2.5 1.5B with `lora_r=16` and the `attention+mlp` targets has about
13.1 million trainable parameters (~0.85% of the base model). Akort's analytic estimate for the
same model (batch 1, `max_seq_length` 1024, gradient checkpointing on, full logit tensor):

| Method                                  | Weights                                    | Gradients | Optimizer | Total estimate |
| --------------------------------------- | ------------------------------------------ | --------- | --------- | -------------- |
| Full fine-tuning (fp32 weights, AdamW)  | 5,875 MB                                   | 5,875 MB  | 11,749 MB | ~30,200 MB     |
| LoRA, bf16 base (`none`, `adamw_torch`) | 2,937 MB                                   | 25 MB     | 100 MB    | ~6,700 MB      |
| QLoRA (`4bit-nf4`, `paged_adamw_8bit`)  | 2,021 MB (808 quantized + 1,213 embedding) | 25 MB     | 25 MB     | ~5,700 MB      |

The totals include activations (~1,970 MB; ~2,060 MB for QLoRA, whose layer boundaries are kept in
fp32), LoRA parameters (~25 MB in the LoRA rows), the fixed overhead (800 MB) and the 15% safety
margin. In 4-bit, the embedding matrix is not quantized and costs 6 bytes per parameter
([below](#example-qwen2-5-1-5b-default-sft)). The full fine-tuning row is only for comparison; the
LLM templates train with LoRA. SFT on the Hugging Face path computes the loss in chunks instead of
building the full logit tensor, which brings the two LoRA rows down to ~5,200 MB and ~4,160 MB.

> **Note:** LoRA's cost is quality: the model learns only a low-rank correction. The literature
> often finds it enough for instruction tuning, but it can fall behind full fine-tuning when
> domain knowledge has to change deeply. For the effect of each setting, see
> [Training parameters](/app/docs/egitim-parametreleri).

## How Akort estimates memory

Training preflight and the **Hardware & Capacity** page use the same function (`services/vram.py`,
`estimate_vram`). It is rough and analytic. When a run's measurement is higher than the estimate,
the estimate rises with it.

### The formula

```text
tokens          = batch × positions (depends on the template's input; table below)
h               = compute bytes: 2 on CUDA (bf16), 4 outside CUDA (fp32)
weights         = parameters × bytes/param
                  (4bit-nf4: 0.55 · 8bit: 1.05, or 2 on CUDA on the Hugging Face path · none: h · full fine-tuning: 4.0)
                + vocabulary × hidden × (6 − bytes/param)       (4/8-bit on Hugging Face only: fp32 embedding + bf16 copy)
trained         = LoRA: layers × Σ_module r × (d_in + d_out)     full fine-tuning: all parameters
LoRA parameters = trained × h bytes                               (0 in full fine-tuning)
gradients       = trained × h bytes                               (4 bytes in full fine-tuning)
optimizer       = trained × bytes
                  paged_adamw_8bit: 2 · adamw_8bit: 2 · adafactor: 4 · adamw_torch: 8
activations     = tokens × hidden × h × multiplier
                  checkpointing on: layers + k        off: layers × k
                  k = 36 (language model) · 22 (encoder: BERT, ViT, wav2vec2, Whisper)
                + tokens × hidden × layers × 2 bytes              (4/8-bit, Hugging Face, CUDA only: layer boundaries in fp32)
                + batch × logit positions × vocabulary × 12 bytes (only models that generate text or speech)
                  SFT and continued pretraining on Hugging Face: min(batch × logit positions, 256) × vocabulary × 12 bytes
                + batch × seconds × 23 MB                         (audio classification only)
overhead        = 800 MB
total           = (weights + LoRA parameters + gradients + optimizer + activations + overhead) × 1.15
```

The activation and logit coefficients were set by measurement on the 8 GB reference card (RTX
4060; Qwen2.5-0.5B, bf16 LoRA, 512 tokens): 3.18 MB per token with checkpointing off, 1.80 MB with
it on. With checkpointing on, layer boundaries are kept and one layer at a time is recomputed in
backpropagation; that is why the multiplier is `layers + 36`.

Positions are the items that pass through the layers, and their number depends on the template:

| Template                                                                | Positions                                                  | Logit positions                                                                                      |
| ----------------------------------------------------------------------- | ---------------------------------------------------------- | ---------------------------------------------------------------------------------------------------- |
| Language model (SFT, preference, continued pretraining)                 | `max_seq_length`                                           | `max_seq_length` (in SFT and continued pretraining on the Hugging Face path, one chunk: at most 256) |
| Text encoder (classification, entity recognition, embedding, reranking) | `max_seq_length`                                           | none                                                                                                 |
| Image classification                                                    | `(image_size / 16)² + 1` patches (197 at 224 pixels)       | none                                                                                                 |
| Audio classification                                                    | `max_duration_seconds × 50` audio frames                   | none                                                                                                 |
| Speech recognition (Whisper)                                            | 1500 (the encoder pads audio to 30 s) + `max_label_length` | `max_label_length`                                                                                   |

The encoder coefficient was measured on the same card (full fine-tuning, fp32 weights + bf16):
21.8 × hidden size for BERT-base and 20.8 for ViT-base. In wav2vec2 the convolution layers over
the raw waveform dominate: peak memory grows linearly with the total audio duration in the batch,
~25 MB per second. The worst case is assumed: every example has the maximum duration and label
length. These templates do not use the language model's `max_seq_length` and coefficient, because
those give wrong results: ViT-base's default setting (batch 16) really takes 2.4 GB but would be
refused on an 8 GB card under the language-model formula, and wav2vec2's need would be
undercounted.

The two extra terms for 4-bit and 8-bit were measured on the DGX Spark used for testing (Qwen2.5
7B to 32B, packed full-length sequences). `prepare_model_for_kbit_training` turns the norm layers
to fp32; the layer output is promoted to fp32 as well, so the boundaries that checkpointing keeps
take 4 bytes instead of 2. Without this term the 4-bit estimate for long sequences falls 1.26 to
1.52 times below the peak (32B 4-bit, 32K tokens: 66 GB against 97.5 GB); with the term the gap
is at most 1.22. In 8-bit, bf16 shards pile up in the allocator while the weights load, and the
peak reaches the bf16 weight size: an estimate counting 1.05 bytes per parameter gives 18 GB for
7B, while the measured peak is 27 GB. In this measurement 8-bit held more memory than bf16 and was
slower than both.

For LoRA, attention projections are assumed to have `d_in = d_out = hidden size`, and MLP
projections an intermediate size of `2.7 × hidden size` (typical of the SwiGLU family). The
`all-linear` target counts as the seven standard projections. Values are in MiB (1024² bytes).

### Example: Qwen2.5 1.5B, default SFT

`4bit-nf4`, `lora_r=16`, `attention+mlp`, batch 1, `max_seq_length` 1024, checkpointing on,
`paged_adamw_8bit`, Hugging Face backend:

| Item                                                                        | MB      |
| --------------------------------------------------------------------------- | ------- |
| Weights (807.8 quantized + 1,212.9 embedding)                               | 2,020.7 |
| LoRA parameters                                                             | 25.1    |
| Gradients                                                                   | 25.1    |
| Optimizer state                                                             | 25.1    |
| Activations (192.0 layers + 84.0 fp32 layer boundaries + 445.1 logit chunk) | 721.1   |
| Overhead                                                                    | 800.0   |
| Subtotal                                                                    | 3,617   |
| × 1.15 safety margin                                                        | ~4,160  |

The loss is computed in chunks (`training/common/chunked_loss.py`): `lm_head` runs only on the
tokens that enter the loss, in chunks of 256 tokens, and each chunk's logits stay in memory only
for that chunk's forward and backward step. The loss and the gradients are the same as with the
standard loss; TRL 1.13 uses the same method by default. Built for the whole sequence, the logit
tensor would take 1,780.5 MB in this setting; with that method the same setting measured
5,248 MB on the card. On the 8 GB reference card (RTX 4060, Qwen2.5 1.5B bf16 LoRA), the chunked
loss cut the job's share on Turkish Dolly data from 5,452 MB to 4,340 MB. At full length, a
setting of 2,048 tokens × batch 2 took 4,848 MB (estimate 5,779 MB; with the full logit tensor
the formula gave 13,458 MB).

The embedding share in the weights is specific to 4-bit and 8-bit. On the Hugging Face path,
`prepare_model_for_kbit_training` turns the unquantized embedding matrix to fp32, and autocast
keeps a bf16 copy for the matrix multiplication: 6 bytes per parameter instead of 0.55. One matrix
is counted, because the embedding and the output layer share it. Unsloth keeps the embedding in
bf16, moves layer boundaries to host RAM and computes the loss without the full logit tensor: the
same setting took 2,876 MB with Unsloth. Unsloth's own formula
([VRAM estimate](/app/docs/egitim-parametreleri#vram-estimate)) gives ~3,296 MB of VRAM for this setting
(~3,112 MB with `lora_dropout` 0) and ~2,412 MB of host RAM.

Changes to the same configuration (Hugging Face):

| Change                                                                   | Estimate  |
| ------------------------------------------------------------------------ | --------- |
| Checkpointing off (activations 3,553 MB)                                 | ~7,416 MB |
| Batch 4 (activations 1,549 MB)                                           | ~5,112 MB |
| `8bit` (weights 3,828 MB: on CUDA the 8-bit load peaks at the bf16 size) | ~6,237 MB |
| `none` + `adamw_torch`                                                   | ~5,204 MB |
| `none` + `adamw_torch`, Mac (fp32)                                       | ~8,860 MB |

### Capacity and usable memory

The estimate is compared with the usable part of memory, not with all of it:

| Hardware                     | Usable share | Why                                                                                                                                                                                                               |
| ---------------------------- | ------------ | ----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| Discrete GPU                 | 94%          | The driver and the display take a share                                                                                                                                                                           |
| Unified memory (Apple, GB10) | 75%          | The operating system and the CPU use the same pool. Akort takes this share from Apple's default GPU limit (`iogpu.wired_limit_pct`, ~75%); GB10 uses the same assumption, which should be measured on the machine |
| CPU-only profiles            | 70%          |                                                                                                                                                                                                                   |

Examples: RTX 4060 8,192 MiB → 7,700 MiB; RTX 4090 24,576 MiB → 23,101 MiB; a 48 GB M5 Pro →
36,864 MiB; DGX Spark 124,542 MiB → 93,406 MiB. Training preflight uses the measured memory of the
node that will take the job, or the active profile if the node is unknown.

Training preflight subtracts open inference sessions from that capacity, because memory held by
loading or ready sessions is not available to training. The **Hardware & Capacity** page does not
subtract them; it describes the machine.

- A vLLM session (NVIDIA) holds its memory share × total memory.
- transformers and embedding sessions on a Mac reserve no share. Each counts as its estimate:
  parameters × 2 bytes (4 in float32) × 1.3 + 768 MB. A GGUF session on llama.cpp counts its file
  size plus its KV cache.

The `inference_sessions_reserve_memory` note in preflight gives the number of sessions, the memory
they hold and the remaining capacity. The estimate is compared with that remaining capacity.

### Zones

| Utilization (`estimate / usable`) | Zone                    | Result                                        |
| --------------------------------- | ----------------------- | --------------------------------------------- |
| Below 85%                         | **Safe** (green)        | Queued                                        |
| 85–100%                           | **Tight** (yellow)      | Queued with a warning; there is a risk of OOM |
| Above 100%                        | **Over capacity** (red) | Not queued; suggestions are shown             |

### Calibration by measurement

The measured peak memory of every successful run is written back to the base model's profile.
Each record is keyed by quantization, `max_seq_length`, batch, training backend (`hf` /
`unsloth`), device (`cuda`, `mps`, `cpu`) and loss method (`chunked_nll` / `nll`); the last 20
measurements per model are kept. Records without a loss method were measured with full logits and
do not calibrate the chunked-loss estimate. Records without a device count as CUDA. An fp32
measurement on a Mac does not correct the bf16 estimate on CUDA.

The next estimate picks the closest measurement with the same quantization, backend and device
(distance = `|seq difference| + 100 × |batch difference|`). The formula is recomputed for that
measurement's own conditions, and the ratio between the two is applied to the new estimate:

```text
ratio               = measured peak / analytic estimate under the same conditions   (clipped to 1.0–1.6)
calibrated estimate = new analytic estimate × ratio
```

A measurement only ever raises the estimate. The analytic formula assumes every example is at the
maximum length, and its coefficients were measured for that worst case; a run's peak depends on
its data. An example from the 8 GB reference card: a run of Qwen2.5 0.5B, 4-bit, 2048 tokens,
batch 2 finished at 4.7 GB with short examples, but the same setting at full length did not fit
the card (an OOM was measured). Had that measurement lowered the estimate, the next job with long
examples would have failed with OOM. If the measurement is below the estimate, the ratio stays 1;
the raw ratio appears in the record as `measured_ratio`. Where the estimate falls short of
reality (for example on an architecture that is not in the catalog), the first run's measurement
raises the estimate by at most 1.6 times, and the **Method** becomes **calibrated by
measurement**.

The seed catalog brings no calibration measurements: they come only from your installation's own
runs. After a run ends, the **Preflight calibration** panel on the **Evidence** tab shows the
estimate next to the measured peak; a gap below 20% counts as a match.

> **Technical detail:** A measurement from the Unsloth backend does not calibrate the Hugging Face
> estimate, and the other way round. The two backends have separate formulas; Unsloth's also
> computes the host RAM need.
>
> The run's host RAM peak (the job container's cgroup: anonymous plus shared memory, sampled
> every 5 seconds) is written to the profile too. Unsloth's host RAM estimate is calibrated
> against it by the same rule: the host measurement closest in sequence length and batch, with the
> same quantization, backend and device, is picked, and the ratio is clipped to 1.0–1.6. On the
> run's **Evidence** tab, the **Host RAM (job container)** row of the **Preflight calibration**
> panel shows the estimate next to the measured peak. On the Hugging Face path, host RAM for
> language-model training is a fixed estimate (~2,400 MB, raised by measurement); other templates
> have no estimate, and the row shows only the measurement.

### Suggestions

When the zone is yellow or red, preflight produces concrete suggestions, and **Apply** writes them
into the form: switch to 4-bit NF4, turn on gradient checkpointing, set batch to 1 and raise
accumulation by the same factor (the effective batch stays the same), lower `max_seq_length`, use
`paged_adamw_8bit`, lower `lora_r` to 16. If none of these can be applied, the suggestion is a
smaller model. Suggestions the hardware cannot carry out are left out: a Mac is never told to
switch to 4-bit.

### The recommended configuration search

**Recommended configuration** and **Model compatibility** search in this order and return the
first green result. If there is no green result, they return the first yellow one, marked as
leaving no room:

1. `max_seq_length`: 2048 → 1024 → 512 → 256 (the outer loop)
2. Quantization: on CUDA `none-bf16` → `8bit` → `4bit-nf4`; on other backends only `none-bf16`
3. `lora_r`: 32 → 16 → 8, then batch: 4 → 2 → 1

Gradient checkpointing is always on, `lora_alpha = 2 × r`, and accumulation is `16 // batch`; the
optimizer is `paged_adamw_8bit` on CUDA and `adamw_torch` elsewhere. The order is deliberate:
shortening the context breaks the task, while quantization lowers quality a little. So the longest
reachable context is fixed first, and then the least aggressive quantization that fits at that
context is chosen. That is why you see `none-bf16` for small models on a machine with a lot of
memory. When **Use in a new run** carries the suggestion into the form, it turns the catalog value
`none-bf16` into `none`, the value the template accepts.

### Templates that do full fine-tuning

For templates that do not use LoRA (encoder classification, for example) the estimate switches to
the full fine-tuning formula: weights and gradients in fp32 (4 bytes each), optimizer AdamW
(8 bytes). Vocabulary-size logits are added only for models that generate text or speech, not for
a classification head. The activation coefficient for encoders is 22 (see the formula above).

### Limits of the estimate

- The formula is a rough approximation. Kernel choice, fragmentation and library versions change
  the real peak. That is why a higher measurement raises the estimate, while a lower one (usually
  from short data) does not lower it.
- Training on a Mac is fp32: outside CUDA the training scripts load the model in fp32
  (`training/common/device.py`). The formula accounts for this by counting weights, LoRA,
  gradients and activations at 4 bytes. A run on a Mac needs about twice the memory of the same
  run on CUDA.
- Training preflight subtracts open inference sessions from capacity (above). On NVIDIA, the share
  a session holds is also applied as a CUDA cap when the job starts
  ([below](#training-and-inference-sharing-memory)).
- The inference estimate assumes an fp16 (2-byte) KV cache and adds a fixed 420 MB overhead.

## Quantization

Quantization stores weights in fewer bits to shrink memory. Using 4 bits per weight instead of 16
keeps the same model in about a quarter of the space; the price is lost precision and, with some
kernels, lower speed.

### In training

The `quantization` field of the training templates accepts three values (`QuantizationConfig`):

| Value                                                 | What it does                                                                                                                                                                                                                  | Akort's estimate | Needs       |
| ----------------------------------------------------- | ----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | ---------------- | ----------- |
| `4bit-nf4` (what `auto` picks when bf16 does not fit) | The base weights load as bitsandbytes NF4 and LoRA trains in 16 bits (QLoRA). `bnb_4bit_compute_dtype` (default `bfloat16`) is the compute type; `bnb_4bit_use_double_quant` (on by default) also quantizes the scale factors | 0.55 bytes/param | CUDA        |
| `8bit`                                                | LLM.int8(): 8-bit matrix multiplication that keeps outliers apart; slower than 4-bit, with less quality loss                                                                                                                  | 1.05 bytes/param | CUDA        |
| `none`                                                | No quantization: bf16 on CUDA (fp16 if `bf16` is off), fp32 on a Mac and on CPU                                                                                                                                               | 2.0 bytes/param  | Any backend |

The `optim` field offers `paged_adamw_8bit` (the default), `adamw_8bit`, `adamw_torch` and
`adafactor`; the first two also need bitsandbytes. The base model's catalog entry says which
quantizations it supports; an unsupported choice fails preflight with `quantization_unsupported`.
The Unsloth backend does not work with `8bit`.

> **Note:** Akort's training quantization catalog has ten options, including `4bit-fp4`,
> `gptq-4bit`, `awq-4bit`, `hqq-4bit`, `torchao-int8`, `none-fp16` and `none-fp32`, and
> the **Hardware & Capacity** page shows them all. That catalog is for capacity planning. GPTQ and AWQ
> need a pre-quantized base model. In this release the training templates accept only the three
> values above.

### bf16 and fp16

General background: both use 16 bits but split them differently. bf16 has the same exponent range
as fp32 with less precision, so overflow is as unlikely as in fp32 and loss scaling is usually not
needed. fp16 is more precise but has a narrow range. bf16 is supported on NVIDIA Ampere cards and
later; the catalog keeps `none-fp16` for older cards without bf16.

In Akort: with `bf16=true` (the default) the model loads in bfloat16 on CUDA and mixed precision
is on; with `bf16=false` it loads in float16. Mixed precision is turned on only on CUDA; on a Mac
and on CPU the model loads in fp32. The reason: most CPU kernels do not support fp16, and on MPS
without mixed precision, updates at small learning rates can be lost in bf16 weights.

### bitsandbytes and CUDA

4-bit and 8-bit quantization and the `paged_*` and `*_8bit` optimizers depend on the compiled CUDA
kernels of the bitsandbytes library. If the backend of the node that will take the job is neither
CUDA nor ROCm, training preflight blocks them with the `bitsandbytes_unavailable` error and
suggests bf16 LoRA (`quantization='none'`, `optim='adamw_torch'`). If the model is catalogued only
for 4-bit or 8-bit (for example Llama 3.2 3B or Mistral 7B), the suggestion is to choose a smaller
model that runs without quantization. The capacity catalog marks bitsandbytes for CUDA only; ROCm
support was not verified in this release.

### In inference and export

The export and inference catalog is separate: 31 GGUF formats (from F32 to TQ2_0), GPTQ, AWQ,
FP8, torchao, MLX, and unquantized bf16/fp16. For GGUF, bytes per parameter is bits per weight
divided by 8 (`Q4_K_M` at 4.83 bits is ~0.60 bytes, for example). The capacity page's inference
calculation uses `Q4_K_M` and a 4,096-token context by default. You cannot train on a GGUF file:
llama.cpp is an inference engine and computes no gradients. Export targets are described in
[Models and publishing](/app/docs/modeller), sessions in [Inference sessions](/app/docs/cikarim).

The inference speed estimate rests on memory bandwidth. General background: when one sequence is
decoded, all of the weights are read from memory for every token.

```text
tokens/s                  ≈ bandwidth (GB/s) × efficiency / weight size (GB)
                            efficiency: discrete NVIDIA 0.80 · unified memory (GB10) 0.65 · other 0.60
largest context that fits = (usable − weights − 420 MB) / KV cache per token
```

The efficiency factors come from single-request measurements: Qwen2.5-1.5B bf16 at 75 tokens/s on
the 8 GB reference card (RTX 4060, ~0.85), and on the DGX Spark used for testing 1.5B at
54 tokens/s (~0.61) and 7B at 12 tokens/s (~0.67). Weights are converted from MiB to decimal GB,
because bandwidth is in decimal GB/s. When the bandwidth is unknown (as on the M5 profiles), no
speed estimate is shown.

## Apple Silicon

On a Mac, training runs on the host as a separate process with the `local-process` provider,
because Docker on macOS cannot pass the Metal (MPS) device into a container. This has
consequences:

- There is no QLoRA. bitsandbytes depends on CUDA, so 4-bit and 8-bit quantization and the paged
  optimizers are not available. On a Mac the defaults are filled in as `quantization='none'` and
  `optim='adamw_torch'`.
- The model loads in fp32: a 1.5B model needs ~5,875 MiB (~6.2 GB) for its weights alone, twice
  the bf16 size. See [Limits of the estimate](#limits-of-the-estimate).
- Usable memory is 75% of unified memory.
- Memory is measured as the footprint of the training process tree. GPU utilization is not
  measured (`—`) and there is no power counter, so the run report does not measure energy and says
  that the hardware reports no power measurement (Apple MPS).
- Operations MPS does not support fall back to the CPU (`PYTORCH_ENABLE_MPS_FALLBACK=1`), and
  attention layers use the `eager` implementation on MPS. Because memory is shared with the CPU,
  large models push the system into swap, and speed drops sharply.
- There is no network isolation: the network cannot be cut for a host process. When outbound
  network access is off, only Hugging Face is put into offline mode.
- There is no vLLM for inference. Sessions open with the transformers engine and hold no memory
  share.

> **Tip:** On a Mac, start with small models (0.5B to 1.5B) and check the estimate on
> the **Hardware & Capacity** page with your own Mac profile. Models catalogued only for 4-bit or
> 8-bit (Llama 3.2 3B, Mistral 7B) cannot be trained on a Mac.

## DGX Spark

The DGX Spark (GB10 Grace Blackwell) differs from a discrete GPU in two ways:

1. Memory is shared. The product has 128 GB; on the machine used for testing, with DGX OS 7.6, the
   operating system sees ~121.6 GiB (124,542 MiB). The figure can change with the kernel version:
   ~119.7 GiB was measured on an older kernel. The usable share for one job is 75% (~93,406 MiB,
   the same as the per-process CUDA cap).
2. The CPU is aarch64. The DGX Spark needs arm64 images based on NGC: `./run.sh --spark` pulls the
   arm64 versions of the prebuilt images, and `make build-training-spark` builds them on the
   machine.

The biggest risk: on unified memory, CUDA allocations do not count against Docker's memory limit
(the cgroup). A training run that overflows memory can **freeze the machine**, SSH included,
instead of raising a clean `OutOfMemoryError` in Python. Akort prevents this with a per-process
CUDA cap: before the model loads, the training script applies
`torch.cuda.set_per_process_memory_fraction(TRAINING_CUDA_MEMORY_FRACTION)`. An overflow then
becomes a normal OOM (exit code 2), and the automatic downscale takes over. The cap covers only
torch's allocator; allocations such as cuBLAS/cuDNN workspaces stay outside it, which is why the
fraction is not set close to 100%.

The Spark layer (`infra/docker-compose.spark.yml`) brings these starting values. A value with the
same name in `.env` wins.

| Setting                            | Spark value            | What it does                                                                                                |
| ---------------------------------- | ---------------------- | ----------------------------------------------------------------------------------------------------------- |
| `DEFAULT_HARDWARE_PROFILE`         | `dgx-spark-gb10-128gb` | The capacity calculation's profile when nothing is measured                                                 |
| `GPU_VRAM_TOTAL_MB`                | 93406                  | Default for `max_vram_mb`, the planning budget (124,542 MiB × 0.75)                                         |
| `TRAINING_CUDA_MEMORY_FRACTION`    | 0.75                   | Per-process CUDA cap (0, meaning off, in the base installation)                                             |
| `VLLM_GPU_MEMORY_UTILIZATION`      | 0.5                    | Upper limit of the vLLM share                                                                               |
| `TRAINING_HOST_MEMORY_RESERVE_MB`  | 12288                  | Share left to the operating system and the control plane                                                    |
| `TRAINING_MIN_MEM_AVAILABLE_MB`    | 16384                  | A container does not start unless this much memory is free on the host                                      |
| `TRAINING_MEMORY_WAIT_SECONDS`     | 900                    | Longest wait for free memory; after that the job is `failed`                                                |
| `TRAINING_CPU_JOB_MEMORY_LIMIT_MB` | 49152                  | RAM limit for jobs that ask for no GPU (GGUF conversion, RAG embeddings)                                    |
| `CPU_WORKER_MAX_JOBS`              | 1                      | One job at a time on the CPU queue                                                                          |
| `UNIFIED_MEMORY_SINGLE_LANE`       | true                   | Every job that starts a container goes to the GPU queue and through the memory ledger                       |
| `GPU_WORKER_MAX_JOBS`              | 6                      | At most this many jobs at once on the GPU queue; the memory ledger decides how many really run side by side |
| `ADMISSION_PLATFORM_BASE_MB`       | 8192                   | Idle use of the platform services (PostgreSQL, MinIO, API, workers), subtracted from the budget             |

The reason for the single lane: training, GGUF conversion and embedding generation use the same
pool. All of them go through the GPU queue, and so through the same memory ledger; the CPU queue
cannot drain the pool behind the ledger's back. Jobs run side by side as long as their estimates
fit the budget ([The memory ledger](#the-memory-ledger-several-gpu-jobs-at-once)), so if the
budget allows, an export does not wait for a running training run to end. The values are safe
first guesses and should be tuned by measuring on your machine; installation details are in
[docs/hardware/dgx-spark.md](https://github.com/Yaman-yagiz/akort/blob/main/docs/hardware/dgx-spark.md).

On unified memory, model weights are read from the safetensors files with `pread`. The default
`mmap` path in transformers keeps a CPU-side copy of every piece it reads until loading ends. On a
discrete GPU that copy is temporary host RAM; on unified memory it sits in the same pool as the
copy on the GPU, and the peak reaches twice the model size. On the DGX Spark used for testing,
loading Qwen2.5-7B that way took 30 GB, and a 32B model did not fit in the 121 GB pool. With
`pread` the peak is the size of the largest single tensor; on the same machine, loading 1.5B also
took 4.7 s instead of 29.7 s.

On unified memory, a run's memory peak is the rise in device use, and the training process itself
(CUDA context, Python, data; ~2.4 GB on the Hugging Face path) is part of that rise. The estimate
includes this share too; otherwise the measurement would inflate the estimate for small models
for no reason. On the DGX Spark used for testing, Qwen2.5-1.5B had an estimate of 5,117 MB, a
measured peak of 7,427 MB and a host peak of 3,100 MB for the job.

> **Note:** The 273 GB/s bandwidth in the Spark profile is the vendor's figure, not a measurement.
> LPDDR5X unified memory may not reach the efficiency of the GDDR or HBM memory on discrete GPUs,
> so the speed estimate may be optimistic.

### Training and inference sharing memory

A training run can run while a vLLM inference session for development stays open ("inference plus
one job"). The session does not lock the GPU queue. It holds a share of memory for as long as it
runs, and later jobs start with that much less memory:

```text
session share (default)    = 0.4 (unified memory) · 0.5 (discrete GPU)      ← vLLM gpu_memory_utilization
                             raised if the model needs more and no share was set by hand
upper limit, all sessions  = min(0.5, VLLM_GPU_MEMORY_UTILIZATION) (unified) · 0.9 (discrete)
                             0.8 on unified memory when the memory ledger is on (several slots);
                             the real limit is then the ledger's budget
share left for the job     = 1 − shares of open sessions − margin           margin: 0.05 (unified) · 0.02 (discrete)
share left < INFERENCE_MIN_JOB_FRACTION (0.15)  →  the job does not start
otherwise, job's CUDA cap  = min(TRAINING_CUDA_MEMORY_FRACTION, share left)  (the share left if the cap is off)
```

Example (DGX Spark): with one session holding a 0.4 share, the share left for a job is
`1 − 0.4 − 0.05 = 0.55`. The training run's CUDA cap is `min(0.75, 0.55) = 0.55`, that is 55% of
memory. If no room is left, the job does not start (`inference_memory_reserved`), and the raw
output gives the share the sessions hold and the share left. A new session that would push the
total past the upper limit does not open either. These rules apply to `local-docker`; the
transformers session on a Mac holds no share. Details: [Inference sessions](/app/docs/cikarim).

> **Warning:** Training preflight subtracts the memory of the sessions that are open when you
> queue the run (the `inference_sessions_reserve_memory` note), but it cannot see a session opened
> after that. With one slot, a session opened while the run waits in the queue lowers the run's
> CUDA cap at start, so a configuration that was green can fail with OOM, or the run does not
> start at all if less than 15% is left. The estimate on the **Hardware & Capacity** page ignores
> open sessions. Before a large training run, stop the session or lower its share. With several
> slots, the ledger counts sessions when the job starts, and preflight also checks it: if there is
> no room right now, the `memory_wait` note says the job will wait.

## The model catalog

The **Base model** list in the training form comes from the catalog. Akort's seed catalog has 24
models:

- Language models: Qwen2.5 0.5B, 1.5B and 3B Instruct, Qwen3 1.7B, 4B Instruct 2507 and 8B,
  Gemma 3 1B IT, Phi-3.5 mini Instruct, Llama 3.2 1B and 3B Instruct, Mistral 7B Instruct v0.3.
- Text encoders: BERTurk (cased and NER), DeBERTa v3, Multilingual E5 Small, BGE-M3, BGE Reranker
  v2 M3.
- Audio: Whisper Small and Large v3, Wav2Vec2.
- Vision: ViT, SigLIP, ConvNeXt.
- For inference only: Qwen3.6 35B-A3B NVFP4.

Each entry carries its size, license, supported tasks and, for gated models, whether a token is
needed. Its parameter count, hidden size, layers, attention and KV heads, vocabulary size, whether
the embedding and the output layer are shared, and context length are the inputs to the memory
calculation. The Qwen2.5 3B license (Qwen Research) is for non-commercial use.

### Choosing a model size

Akort's estimate with the profiles that ship with the catalog, next to values measured on the 8 GB
reference card (RTX 4060), at the default SFT settings: batch 1, `max_seq_length` 1024, `lora_r`
16, `attention+mlp`, checkpointing on. The estimates are what the **Hardware & Capacity** page and
the Hugging Face preflight compute today, with the chunked loss.

| Model         | `4bit-nf4` estimate (HF) | Measured on RTX 4060, `4bit-nf4` (HF / Unsloth)      | `none` + `adamw_torch` estimate | Gated |
| ------------- | ------------------------ | ---------------------------------------------------- | ------------------------------- | ----- |
| Qwen2.5 0.5B  | ~2,756 MB                | 3,910 / 1,716 MB                                     | ~2,723 MB                       | no    |
| Gemma 3 1B    | ~4,499 MB                | 6,522 / 3,222 MB                                     | ~4,277 MB                       | yes   |
| Llama 3.2 1B  | ~4,049 MB                | not measured (gated)                                 | ~4,443 MB                       | yes   |
| Qwen2.5 1.5B  | ~4,160 MB                | 5,248 / 2,876 MB                                     | ~5,204 MB                       | no    |
| Qwen3 1.7B    | ~5,056 MB                | 5,634 / 2,681 MB                                     | ~6,413 MB                       | no    |
| Qwen2.5 3B    | ~5,798 MB                | 6,862 / 3,924 MB                                     | ~8,828 MB (does not fit)        | no    |
| Llama 3.2 3B  | ~6,451 MB                | not measured (gated)                                 | catalogued for 4/8-bit only     | yes   |
| Phi-3.5 mini  | ~4,809 MB                | 4,462 / 3,492 MB                                     | ~10,274 MB (does not fit)       | no    |
| Qwen3 4B 2507 | ~6,989 MB (tight)        | — / 4,818 MB                                         | ~11,040 MB (does not fit)       | no    |
| Mistral 7B    | ~7,389 MB (tight)        | 6,414 / 5,484 MB at 512 tokens                       | catalogued for 4-bit only       | no    |
| Qwen3 8B      | ~11,382 MB (refused)     | does not fit (not with Unsloth at 512 tokens either) | ~20,653 MB                      | no    |

The measurements were taken through the platform with 10 steps of real training, on the 8 GB
reference card described on
[Test environments](https://github.com/Yaman-yagiz/akort/blob/main/docs/test-environments.md). The
Hugging Face values predate the chunked loss and were measured with the full logit tensor in
memory, which is why several of them sit above today's estimate. Except for Qwen3 1.7B, the
Unsloth values were measured with an earlier training image that built the full logit tensor
during evaluation, so they are upper bounds. The examples fill `max_seq_length`. Each value is
the peak the run held on the card, CUDA context included, with the desktop's share subtracted.
The verification mark in the base model list comes from these records.

The analytic estimate assumes every example is at the maximum length, which is the right bound
for a check before the run. If the sequences in your real data are shorter, the run's peak stays
well below the estimate, and that measurement does not lower the estimate (see
[Calibration by measurement](#calibration-by-measurement)). The `none` column assumes bf16; on a
Mac the weights are fp32, so real use is higher. For the exact figure on your own hardware, use
the **Calculate** and **Model compatibility** tabs.

> **Tip:** For a first try, start with a small model (0.5B to 1.5B). It finishes quickly, and its
> measured peak is written to the profile and improves later estimates. The verification mark in
> the base model list ("verified on this machine" or "measured on …") is computed when the list
> is read, by comparing the card the measurement was taken on with yours. A measurement from
> another card is no guarantee for yours.

### Gated models

Some Hugging Face repositories (Meta's Llama models, for example) require you to accept a license
and use a token before downloading; the catalog marks them with `requires_hf_token`. With such a
model:

1. An administrator or platform operator must enter a **Hugging Face download token** under
   **Settings → Credentials**. Read permission is enough and is recommended. Without a token,
   preflight returns the `hf_token_missing` error.
2. With a token, preflight checks that it can reach the repository, with a single HEAD request
   for `config.json` and no weight download. If it cannot, the job is not queued, and the error
   gives the address where you can request access (`gated_repo_access_denied`). Approval is up to
   the repository's owner.
3. If the Hub cannot be reached (a closed network), the job is not blocked: the model may already
   be in the cache, and the decision is left to download time.

The token is given only to a job that downloads a model from a gated or private repository; jobs
working with open models never see it ([Administration and security](/app/docs/yonetim)).

### Adding a model from Hugging Face

A user with the `catalog:manage` permission (an administrator or platform operator) opens the
**Add a model from Hugging Face** dialog with the **Add to catalog** button in the **Model**
panel:

1. Enter the **Repository id** (for example `Qwen/Qwen2.5-1.5B-Instruct`).
2. Click **Inspect**. Only `config.json` is read from the repository: no weights are downloaded
   and no record is created. The preview shows the modality, tasks and fields, and a **Gated**
   badge if the repository is gated.
3. Read the warnings. If `config.json` does not give the fields the memory calculation needs
   (hidden size, layers, attention heads, vocabulary size), the calculator does not work for this
   model. The model is added as not verified on this machine; verification follows only a real
   run.
4. Click **Add to catalog**. The server fetches the details again (it does not trust the numbers
   the browser sent) and writes the record.

The architecture must be one that the installed `transformers` version knows and the templates
can train. The reason for a refusal is told apart: a vision-language model
(`multimodal_unsupported`: the text templates cannot train the image tower), an architecture newer
than the installed version (`transformers_too_old`), an architecture that uses a state-space model
instead of attention (`non_attention_architecture`, such as Mamba or RWKV; the memory formula
relies on the KV cache), or an unknown architecture (`unsupported_architecture`). Supported
quantizations are recorded as `4bit-nf4`, `8bit` and `none` for language models and for speech
recognition models such as Whisper; `none-bf16` and `none-fp16` for vision models; and `none` for
the rest. If the repository is gated or private, the record is marked with `requires_hf_token`.

A vision-language model whose language model the platform knows is not refused. It enters the
catalog inference-only, like a local GGUF model, with a note that says so. It can be converted to
GGUF (llama.cpp keeps the language model) and served for text prompts, but no training template
offers it, because the templates cannot train the vision tower. This covers Gemma 3 27B (`gemma3`
with a `gemma3_text` language model) and the vision-language models of Gemma 4 (`gemma4`, and
`gemma4_unified` for the 12B), Qwen4 (`qwen4_moe`) and Muse Glimmer 1.5 (`muse_glimmer`). Not
every session engine in this release loads the new ones:

| Family                    | vLLM                                             | TensorRT-LLM               | llama.cpp (GGUF) |
| ------------------------- | ------------------------------------------------ | -------------------------- | ---------------- |
| Gemma 4, Muse Glimmer 1.5 | yes                                              | not run with them, refused | yes              |
| Qwen4                     | no, the vLLM in this release is older than Qwen4 | no                         | yes              |

A session that asks an engine for an architecture it cannot load is refused before it starts
(`inference_engine_architecture`). To serve Qwen4, convert it to GGUF
([GGUF from a base model](/app/docs/modeller#gguf-from-a-base-model-no-training)), add the GGUF to
the catalog as a local model (below) and open that with llama.cpp. A vision-language model with an
unknown language model is still refused with `multimodal_unsupported`.

What was run on the test machines: the llama.cpp in this release converted Gemma 4 12B to GGUF and
measured it, and its BF16 perplexity on the evaluation text (127.7) was close to the original
model's in transformers (133.0; the two tokenize the text slightly differently). Google's own
Gemma 4 E2B GGUF opened in a llama.cpp session on the 8 GB reference card and answered. The vLLM
column comes from the model registry of vLLM 0.28: on the 8 GB card vLLM started building Gemma 4
E2B and ran out of memory, so no vLLM session with these models was run to the end. Qwen4 and Muse
Glimmer 1.5 were added to the catalog but not converted.

Two limits to know before you start:

- Converting Gemma 4 E2B or E4B needs far more memory than the model's size. Their per-layer
  embedding table made llama.cpp's converter use 20 GB at its peak for E2B (on the Apple Silicon
  test Mac), and an export job limited to 12 GB stopped with an out-of-memory error. Gemma 4 12B,
  26B-A4B and 31B do not have this table.
- Qwen4-35B-A3B's files take 114 GB (a 35B mixture-of-experts language model, 20B parameters of
  n-gram embeddings, a multi-token-prediction layer and the vision encoder). A conversion needs
  room for the download and a BF16 file of about the same size at the same time.

### Adding a local model

You can also add a model that is already on the machine: a GGUF downloaded by LM Studio or Ollama,
a Hugging Face folder trained elsewhere, or one of Akort's own GGUF exports. Users with
`catalog:manage` open the **Local models** window with the **Local model** button in the **Model**
panel. The window has three tabs:

- **Models on the server** scans `LOCAL_MODELS_DIR` from `.env` (Hugging Face folders and `.gguf`
  files) and `OLLAMA_MODELS_DIR` (the Ollama store). A Hugging Face cache layout
  (`models--owner--name/snapshots/<revision>`) is listed under the repository name, and a
  split GGUF (`-00001-of-0000N.gguf`) as one model. The `mmproj` files of vision models and hidden
  directories are skipped. **Inspect** reads no weights: for a GGUF it reads the architecture,
  layer and head counts, context and quantization (`Q4_K_M`, for example) from the file header;
  for a Hugging Face folder it reads the parameter count from `config.json` and the safetensors
  header.
- **Upload from computer** takes a single `.gguf` file or a Hugging Face folder (`config.json`,
  `.safetensors`, tokenizer files). Files upload in 32 MB parts to `LOCAL_MODELS_DIR/uploads/`.
  If the connection drops, the upload continues where it stopped; if you cancel, the partial files
  are deleted. Pickle weights (`.bin`, `.pt`) and `.py` files are not uploaded, for security. The
  upload does not start unless the disk has room for it plus a 5 GB margin.
- **Added** lists the local models in the catalog. **Remove** deletes a record that is not in use.
  If the model was used in a training run, a version, a RAG index or a session record, the record
  is disabled instead of deleted, and adding the same path again re-enables it. Files can be
  deleted only if they were uploaded from the browser; the server directory and the Ollama store
  are never touched.

Where you can use the model depends on its format:

| Format                            | Training                  | Inference session                                                           | Evaluation           | RAG                                                                               |
| --------------------------------- | ------------------------- | --------------------------------------------------------------------------- | -------------------- | --------------------------------------------------------------------------------- |
| Hugging Face folder (safetensors) | Yes, as a base model      | vLLM, TensorRT-LLM, or transformers on a Mac                                | Yes                  | As the embedding model of an index; as the answering model through a session      |
| GGUF                              | No (`gguf_not_trainable`) | llama.cpp only ([GGUF sessions](/app/docs/cikarim#gguf-sessions-llama-cpp)) | Through that session | As the answering model through a session; it cannot be an index's embedding model |

The directories are mounted into the API, the workers and the job containers at the same absolute
path as on the host, so the path in the record (`local_path`) is valid everywhere; job containers
see the directory read-only. On a new installation, `make up` writes the directory as
`<repository>/volumes/models` and creates it. The path must stay inside the configured
directories: a symbolic link that points outside is refused (`local_model_path_outside`). Setup:
[docs/install.md](https://github.com/Yaman-yagiz/akort/blob/main/docs/install.md#local-models).

## Capacity planning: make or buy

The **Make or buy** tab answers one question: does this hardware pay for itself? The electricity
of a single run decides nothing. What decides is the up-front hardware price divided by the
monthly volume.

```text
your machine (monthly) = hardware price / amortization months + hours needed × (power in kW × electricity price)
cloud (monthly)        = hours needed × hourly rent        or   tokens × price per token
hours needed           = monthly tokens / (measured tokens/s × 3600)
break-even             = monthly amortization / (cloud cost per hour − your electricity per hour)
```

| Input                                        | Where it comes from                                                                                                                                                                                                                                  |
| -------------------------------------------- | ---------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| **Monthly training volume (tokens)**         | You                                                                                                                                                                                                                                                  |
| **Up-front hardware price**                  | You (required; no default price is made up)                                                                                                                                                                                                          |
| **Amortization (months)**                    | You (36 by default)                                                                                                                                                                                                                                  |
| **Electricity (USD/kWh)**                    | You (required)                                                                                                                                                                                                                                       |
| **Power (W)**                                | You; left empty, the profile's vendor TDP is used                                                                                                                                                                                                    |
| **How many times faster is the rented GPU?** | You (1 by default)                                                                                                                                                                                                                                   |
| Training speed (tokens/s)                    | The median of the non-demo runs of the selected model on this card. The **Model** panel selects the first catalog model by default; with **Enter manually** no model is sent, and every run on this card counts. With no runs, nothing is calculated |

- The speed is not something you type in, because a made-up speed would make the whole table
  wrong. In SFT, tokens/s is measured as `effective batch × max_seq_length × steps/s`, so if your
  real sequences are short, the volume comes out optimistic.
- With the power field empty, the profile's TDP is used. That is not a measurement but the
  vendor's peak figure. If the measured machine matches a catalog card, that card's TDP is used
  (RTX 4060: 115 W; DGX Spark: a 240 W system budget). Apple profiles, the assumed profile and
  manually entered machines carry no TDP, so you enter the power yourself.
- The machine is assumed to run at most `730 hours × 0.70` a month. If the demand is higher, the
  tab first says "The problem is not price, it is HARDWARE."
- Cloud prices (RTX 4090 and A100/H100 rental, managed LoRA and fine-tuning services) are
  references shown with their dates, not quotes.

> **Warning:** The rented GPU's speed was not measured. Left at 1, the cloud is assumed to take
> the same time, while in reality a faster card finishes sooner. So the table is biased in favour
> of your own hardware. If you know the real ratio, enter it.

### Energy measurement

The energy on a run's **Report** tab is the integral over time of the power samples in the
telemetry (NVML on NVIDIA). Only continuously measured windows are added up: gaps longer than 3
times the typical sampling interval are skipped. If the measured windows cover less than 80% of
the run, no total energy is claimed, and the reason is given (`power_not_reported`,
`partial_coverage`, `no_continuous_window`). The carbon equivalent is computed only when energy
was measured, with the yearly average grid intensity of the `CARBON_INTENSITY_REGION` region
(default TR, 437 g/kWh, Ember 2023). For per-project GPU-hour and storage quotas, see
[Project quotas](/app/docs/egitim-nasil-calisir#project-quotas).

## Common problems

### Out of memory

| Symptom                                                                                                                                 | Cause                                                             | What to do                                                                                                              |
| --------------------------------------------------------------------------------------------------------------------------------------- | ----------------------------------------------------------------- | ----------------------------------------------------------------------------------------------------------------------- |
| Preflight shows **Over capacity**                                                                                                       | The estimate exceeds usable memory                                | **Apply** the suggestions: batch 1 with accumulation, checkpointing, a shorter `max_seq_length`, 4-bit, a smaller model |
| The run ended with "GPU memory ran out (OOM)."                                                                                          | The estimate was off, or the configuration was in the yellow zone | An automatically downscaled retry opens once; if it fails too, shrink the configuration by hand                         |
| "The training container could not be started.", and the raw output mentions the free-memory threshold (`TRAINING_MIN_MEM_AVAILABLE_MB`) | On unified memory, another job holds the pool                     | Try again when the running job ends                                                                                     |
| "The training container could not be started.", and the raw output mentions the share held by open inference sessions                   | The session share left no room for the job                        | Stop the session or lower its share                                                                                     |
| A DGX Spark freezes and SSH does not answer                                                                                             | Likely cause: unified memory overflowed with the CUDA cap off     | Turn on `TRAINING_CUDA_MEMORY_FRACTION` (0.75 in the Spark layer)                                                       |

Any exception whose error text contains "out of memory" counts as OOM and takes the same path; so
does a Docker container that was `OOMKilled`.

### Slow training

- On a Mac the causes are fp32 weights, operations that fall back to the CPU, and swap. Try a
  smaller model or a shorter `max_seq_length`, and check the swap in use on the **Measured
  hardware** tab.
- On a CPU-only machine, training is 20 to 100 times slower than on a GPU. It suits only very small
  models and validation.
- If the temperature on [Infrastructure](/app/infrastructure) is red and says "Clock throttling
  active", the card is slowing down because of heat or its power limit; check the cooling.
- Low GPU utilization can mean that data loading or a very small batch leaves the GPU idle
  (general background).
- Gradient checkpointing saves memory but slows training, because it recomputes the forward pass.
  If memory allows, turning it off speeds training up; the preflight estimate rises accordingly.
- Preparation takes long on the first run because the model is downloaded. Without a shared
  Hugging Face cache (`TRAINING_HF_CACHE_VOLUME`), every run downloads the model again.

### Disk

- When disk use passes the threshold (`DISK_USAGE_THRESHOLD_PERCENT`, 85% by default), no new job
  is queued. The decision follows the fullest of the disks checked.
- While training runs, disk use is measured once a minute. If it passes `DISK_RUNTIME_STOP_PERCENT`
  (95% by default, 0 turns it off), training writes a checkpoint and stops, and the job closes with
  the `disk_full` code; free up space and continue from the last checkpoint. A full disk stops
  not only training but also Postgres and the object store, and this limit is there to prevent
  that.
- At the end of every run the retention policy deletes all checkpoints except the best 1 and the
  last 2 (`retention.keep_best_n`, `retention.keep_last_n`); protected checkpoints and the source
  of a version stay. You can delete checkpoints you no longer need on the **Checkpoints** tab by
  typing `step-N` (`training:delete`: Maintainer, Owner or an administrator).
- The object store returns deleted space with a delay. Right after a delete, the Infrastructure
  page says "Deleted space is being returned", and the disk can look full for a while.
- The hourly cleanup only reports checkpoint objects that have no record; deleting them is a
  separate step that you confirm. There is no button for it in the interface: it is done through
  the API and needs `infrastructure:operate` (an administrator or platform operator).
  `GET /api/v1/infrastructure/storage/unregistered-checkpoints` lists what would be deleted and
  how much space it would free, and
  `POST /api/v1/infrastructure/storage/unregistered-checkpoints/purge` deletes only those prefixes
  in the body's `prefixes` list that still have no record.
- If the project's storage quota is full, no new job is accepted; delete old checkpoints.

## Summary

- Memory = weights + gradients + optimizer state + activations + overhead. LoRA shrinks the
  gradients and the optimizer state, and QLoRA also shrinks the weights; batch, `max_seq_length`
  and gradient checkpointing decide the activations.
- Akort's estimate is analytic, and a measurement only raises it (by at most 1.6 times). Usable
  memory is 94% on a discrete GPU and 75% on unified memory.
- Training templates accept `4bit-nf4`, `8bit` and `none`; the first two need CUDA. A Mac uses
  LoRA without quantization and loads the weights in fp32.
- On a DGX Spark, the per-process CUDA cap, the free-memory check before a container starts and
  the single lane keep the host from freezing. An open inference session lowers the share left for
  training.
- Nothing that cannot be measured is made up: where you see `—`, the hardware does not report that
  value.
