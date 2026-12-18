# Training container contract

[Türkçe](training-container.tr.md)

Every training image follows this contract. Do not implement it again by hand:
`training/common/reporter.py` (plain PyTorch) and `training/common/callbacks.py`
(Hugging Face `Trainer`) already do it for you. The events the container sends are
described in the [event contract](events.md).

## Input

The worker prepares `/workspace` and mounts it into the container with read-write
(`rw`) access:

```
/workspace/config.json      schema-validated config produced by the platform
/workspace/data/            dataset files + the _splits.jsonl manifest
/workspace/output/          directory for writing checkpoints and artifacts
/workspace/cache/hf         Hugging Face cache (named volume)
/workspace/logs/            rotated log chunks
```

Environment variables:

| Variable | Description |
|---|---|
| `RUN_ID` | `TrainingRun` ID |
| `JOB_ID` | `TrainingJob` ID |
| `MLFLOW_TRACKING_URI` | MLflow server |
| `MLFLOW_RUN_ID` | MLflow run created in advance |
| `PLATFORM_API_URL` | Backend address for event reporting |
| `PLATFORM_JOB_TOKEN` | **Single-job, short-lived** Bearer token |
| `S3_ENDPOINT`, `S3_BUCKET`, `S3_BUCKET_DATASETS`, `S3_BUCKET_CACHE` | MinIO |
| `AWS_ACCESS_KEY_ID`, `AWS_SECRET_ACCESS_KEY` | MinIO credentials |
| `HF_HOME` | `/workspace/cache/hf` |
| `HF_TOKEN` | Only if needed; **never written to the log** |

### `config.json` structure

```json
{
  "run_id": "uuid",
  "mlflow_run_id": "hex | null",
  "template": "llm-sft-lora",
  "config": { "...validated template parameters..." },
  "dataset": {
    "format": "instruction",
    "modality": "text",
    "content_hash": "sha256",
    "split_hash": "sha256",
    "row_count": 200,
    "files": [{ "filename": "...", "role": "raw", "rows": 200, "sha256": "..." }],
    "split_manifest": "_splits.jsonl"
  },
  "base_model": { "key": "...", "hf_id": "...", "local_path": null, "license": "..." },
  "total_steps": 25,
  "resume_from_checkpoint": "runs/<id>/checkpoints/step-120 | null",
  "init_from_weights": "runs/<id>/checkpoints/step-40 | null",
  "training_backend": "hf | unsloth",
  "output_dir": "/workspace/output",
  "data_dir": "/workspace/data",
  "artifact_bucket": "artifacts",
  "artifact_prefix": "runs/<run_id>"
}
```

### `resume_from_checkpoint` vs. `init_from_weights`

The two fields mean **different things**, and they are never both set:

| Field | What is loaded | Template | Step counter |
|---|---|---|---|
| `resume_from_checkpoint` | The training **state**: optimizer, scheduler, trainer state | Must be the same template | Continues where it stopped |
| `init_from_weights` | Only the **weights** (LoRA adapter) | Can differ (SFT → DPO) | Starts from 0 |

If `init_from_weights` is set and the weights cannot be downloaded, the script **fails
with an error**. Starting from scratch silently would give the user a run they believe
builds on earlier training, when it actually starts from the base model.

The adapter is loaded with `is_trainable=True`. Without it the adapter is frozen and
training learns nothing: the loss seems to go down, but the weights do not change.

### `training_backend`: Hugging Face or Unsloth

The platform decides the backend when the job is created and writes it to the job's
record (`backend/app/services/training_backend.py`). The container only reads it:

- `hf`: Transformers `AutoModelForCausalLM`, bitsandbytes and PEFT `get_peft_model`.
  Every template that offers no choice takes this path.
- `unsloth`: only the LLM LoRA templates (`llm-sft-lora`, `llm-orpo-lora`,
  `llm-continued-pretrain`). The job runs in a separate image,
  `akort/training-<template>-unsloth:1`. The base model is loaded with Unsloth's
  `FastLanguageModel`, and LoRA is set up with Unsloth's `get_peft_model`.
  - Gradient checkpointing is Unsloth's; the Trainer's own is turned off.
  - TRL preference trainers are patched with `PatchDPOTrainer`.
  - Generation sampling during training switches between `for_inference` and
    `for_training`.

What stays **the same** on both paths:

- The tokenizer (`AutoTokenizer`, so the tokenization preview stays valid) and data
  processing.
- Events, checkpoints and early stopping.
- The format of the saved adapter (standard PEFT). The evaluation and export images
  load an Unsloth adapter unchanged.

Two parameters are always set for Unsloth:

- `use_exact_model_name=True`: the model in the catalogue is not redirected to another
  repository (`unsloth/…-bnb-4bit`).
- `fix_tokenizer=False`: Unsloth does not touch the tokenizer.

With an Unsloth version that does not know these parameters, training does not start.

Unsloth must be imported **before** `transformers`, `peft` and `trl`. The LLM scripts
do this with `import common.backend_bootstrap` at the very top. The backend that ran is
written to `output/versions.json` (`training_backend`, `unsloth`, `unsloth_zoo`).

## Output

| Channel | Target |
|---|---|
| Metrics and parameters | MLflow (`MLFLOW_RUN_ID`) |
| Progress events | `POST {PLATFORM_API_URL}/internal/runs/{run_id}/events` (Bearer job token) |
| Log | stdout (captured by the worker) **and** rotated to MinIO periodically |
| Checkpoint | `/workspace/output/checkpoints/step-{n}/` + `manifest.json`, uploaded to MinIO |
| Version information | `/workspace/output/versions.json`, `/workspace/output/pip-freeze.txt` |

### Exit code

| Code | Meaning | Platform behaviour |
|---|---|---|
| `0` | Success | `completed`, retention is applied, a draft model version is created |
| `1` | General error | `failed`, `error_code=runtime` |
| `2` | OOM | `failed`, `error_code=oom`, automatically scaled down and requeued **once** |
| `3` | Cancelled (clean exit after SIGTERM) | `cancelled`, the checkpoint is kept |

## Cancellation

The worker sends `SIGTERM`. The container finishes the current step, writes a checkpoint
and exits with code 3. If it has not exited after 120 seconds
(`job_container_stop_grace_seconds`), it gets `SIGKILL`.

`SIGTERM` goes **only to the main process**. This holds for the `local-process`
provider too; Docker `stop` sends it to PID 1 anyway. Shutting down the DataLoader
workers is the main process's job. If the signal went to the whole process group, the
workers would die first and the main process would crash with
`DataLoader worker ... killed by signal` while writing the cancellation checkpoint. When
the grace period runs out, the whole group gets `SIGKILL`.

A cancelled job still reports how its process ended:

| Situation | Result |
|---|---|
| exit 3 (or 0) | `cancelled` (0: the job finished before it saw the cancellation → `completed`) |
| Killed by a signal (grace period ran out, or the signal was not handled) | `cancelled`; the message says "did not exit cleanly; the cancellation checkpoint may not have been written" |
| Any other non-zero code | `failed` (`runtime`); the message says "crashed during cancellation", followed by the script's own error |

If the script reported an error with an `error` event (`detail.message`), that text is
written to the job's `error_message` field, and the generic "runtime error" sentence
does not overwrite it.

## Resume

The script of every template with `supports_resume=True` calls
`common.resume.prepare_resume(spec, reporter)` and passes the result to
`trainer.train(resume_from_checkpoint=...)`. If the checkpoint cannot be downloaded or
is not a Trainer checkpoint (it has no `trainer_state.json`), the script **stops with an
error** instead of silently training from scratch.
`backend/tests/test_template_script_contract.py` checks this contract statically.

## Checkpoint metric

`checkpoint.metric_value` is the value measured at the checkpoint's **own step**. If no
evaluation ran at that step, it is `null`; the best value so far is not copied in. The
last evaluation is kept separately in `manifest.last_eval`. The metric direction
(whether lower is better) comes from `common.metric_semantics`, a copy of the single
source in the backend (`make sync-metrics` updates it).

`Reporter.should_stop()` reports SIGTERM, and `Reporter.poll_control()` reports a
cancellation requested on the platform. `PlatformCallback` passes both to the Trainer as
`control.should_training_stop` and `control.should_save`.

## Network

The training container runs on the `akort_egress` network, or on `akort_isolated` when
network egress is off. From there it reaches only MinIO, MLflow and the API; PostgreSQL
and the queue (Redis protocol) are not on these networks. Downloading a model during the
job has to be allowed on purpose (`allow_model_download`), and the interface shows when
it is. The container does not run as root (uid 1000, `trainer`).

## Minimal example (plain PyTorch)

```python
from common.reporter import Reporter, ReporterConfig, load_config, EXIT_SUCCESS, EXIT_OOM

spec = load_config()
reporter = Reporter(ReporterConfig(artifact_prefix=spec["artifact_prefix"]))
reporter.stage("loading_model")
reporter.params(spec["config"])

try:
    for step in range(1, total_steps + 1):
        loss = train_one_step()
        reporter.metric("train/loss", loss, step=step)
        reporter.progress(step=step, epoch=step / steps_per_epoch, total_steps=total_steps)
        if reporter.should_stop():
            save_checkpoint(step)
            return 3
    reporter.stage("done")
    return EXIT_SUCCESS
finally:
    reporter.close()
```

## With the Hugging Face Trainer

```python
from common.callbacks import PlatformCallback

callback = PlatformCallback(
    reporter,
    artifact_prefix=spec["artifact_prefix"],
    total_steps=total_steps,
    metric_key="eval_loss",
    throughput_unit="tokens_per_sec",
    tokens_per_step=effective_batch * max_seq_length,
    sampler=build_sampler(...),            # periodic generation sampling
    sample_every_n_steps=config["sample_every_n_steps"],
)
trainer = Trainer(..., callbacks=[callback])
```

`PlatformCallback` takes care of the rest: metrics, progress, ETA and throughput at
`logging_steps`; a checkpoint event and the upload to MinIO at `save_steps`; a clean stop
when SIGTERM arrives; and generation sampling at `sample_every_n_steps`.
