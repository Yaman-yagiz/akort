# How training works

When you press **Start training**, the API checks the request, estimates its memory and
queues it. A worker then starts a container from the template's image (a host process on
macOS), and the container trains, reports and uploads. The API never trains anything
itself.

## Before the queue: preflight

The **Summary and preflight** panel on the new run form is recomputed on every change:

- **Memory:** weights, gradients, optimizer state, activations and overhead for the chosen
  model, quantization, batch size and sequence length, against the machine's measured
  capacity. Green fits, yellow is tight, red is refused with a concrete suggestion
  ("switch to 4-bit", "max_seq_length 512", "batch 1 with gradient accumulation 8").
- **Data:** the dataset version must be ready and its format must suit the template. LLM
  data needs an approved tokenization preview.
- **Disk:** above the disk threshold (85% by default) no new job is queued.

After a run, the measured peak memory is written back to the base model's profile, so the
estimate improves over time.

## A job's life

```
queued → preparing → running → completed
                             ↘ failed
                             ↘ cancelled
* → orphaned   (the worker stopped answering)
```

- **Queued:** waiting for a worker. On a DGX Spark, a job whose memory does not fit yet
  waits in **Waiting for memory** until other jobs finish.
- **Preparing:** the worker downloads the dataset and the base model and builds the job's
  work directory.
- **Running:** the container trains. Logs, metrics and GPU memory stream to the run page.
- **Completed / failed / cancelled:** checkpoints and artifacts are in the object store,
  and a completed run creates a model version.
- **Orphaned:** the worker's heartbeat went stale (machine restart, crash). The run page
  offers to resume from the last checkpoint.

## Queues

| Queue | Runs | Concurrency |
|---|---|---|
| GPU | training, evaluation, exports that need VRAM, inference sessions | 1 by default; 6 on a DGX Spark within a memory budget |
| CPU | validation, audio analysis, GGUF and adapter exports, RAG indexing, cleanup | 4 (1 on a DGX Spark) |

**Queue priority** on the form moves a job ahead of others with a lower priority.

## Where training runs

| Provider | Where | When |
|---|---|---|
| `local-docker` | A container with GPU access | Linux with NVIDIA, DGX Spark |
| `local-process` | A process on the host | Apple Silicon (MPS) |
| `mock` | Nothing runs; a recorded run is replayed and labelled as a demo | No GPU |

Job containers run as an unprivileged user with dropped capabilities, a read-only root
file system, a memory limit and their own network. They get short-lived storage
credentials for their own paths and a token that only lets them report on their own job.

## Monitoring a run

The run page shows the stage, live logs, the metric charts, the VRAM time series, ETA and
checkpoints. Metrics such as F1 or ROUGE are computed by the backend from the predictions,
not trusted from the container, so every template is measured the same way.

## Cancel, resume and retry

- **Cancel run** stops the container; training writes a checkpoint before it exits.
- **Resume from checkpoint** continues a cancelled, failed or orphaned run.
- **Out of memory:** the job is queued once more with a smaller configuration: half the batch
  size and twice the gradient accumulation (the effective batch stays the same), or, if the
  batch is already 1, a 25% shorter `max_seq_length`. If memory ran out while the model was
  loading, the retry loads it in 4-bit instead. The new run is marked as auto-downscaled; a
  second failure is final.
- **Time limit:** a job can run for `TRAINING_JOB_TIMEOUT_HOURS` (24 by default). A
  training run that reaches it resumes from its last checkpoint by itself, up to three
  times.
- **Cloning** a run (on a failed run: **Clone and fix**) opens the form with the same
  settings, so you can change what failed and start again.

## When a run fails

The run page explains the failure in plain words and suggests the next step. The most
common causes:

| Message | Likely cause | What to do |
|---|---|---|
| Out of memory | Model, sequence length or batch too large | 4-bit, shorter sequences, batch 1 with accumulation |
| Dataset not found or invalid | The version is not ready, or the format does not suit the template | Validate the version; pick a matching template |
| Model download failed | A gated model without a token, or no internet access | Add a Hugging Face token in **Settings → Credentials**; allow egress or fill the cache |
| Host out of memory | The container hit its RAM limit | Close other programs or lower the batch size |

> **Technical detail:** The container's exit code tells the worker what happened: `0`
> success, `1` error, `2` out of memory (eligible for the automatic retry), `3` cancelled.
