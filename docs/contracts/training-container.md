# Training Container Contract

Every training image follows this contract. Do not rewrite the contract by hand:
`training/common/reporter.py` (plain PyTorch) and `training/common/callbacks.py`
(HuggingFace `Trainer`) implement it for you.

## Input

**Mount:** `/workspace` (prepared by the worker; the container has `rw` access)

```
/workspace/config.json      schema-validated config produced by the platform
/workspace/data/            dataset files + the _splits.jsonl manifest
/workspace/output/          directory for writing checkpoints and artifacts
/workspace/cache/hf         Hugging Face cache (named volume)
/workspace/logs/            rotated log chunks
```

**Environment variables:**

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
| `HF_TOKEN` | Only if needed; **not written to the log** |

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

The two fields are **not the same thing** and are never both set:

| Field | What is loaded | Template | Step counter |
|---|---|---|---|
| `resume_from_checkpoint` | The training **state**: optimizer, scheduler, trainer state | Must be the same template | Continues where it stopped |
| `init_from_weights` | Only the **weights** (LoRA adapter) | Can differ (SFT → DPO) | Starts from 0 |

If the second one is requested and cannot be downloaded, the script **raises an
error**: silently starting from scratch would mean running the training the user
thinks they chained from the beginning.

The adapter is loaded with `is_trainable=True`; otherwise it comes frozen and the
training learns nothing — the loss seems to go down, but the weights do not
change.

### `training_backend`: Hugging Face or Unsloth

The platform decides when the job is created and writes it to the job's record
(`backend/app/services/training_backend.py`). The container only reads it:

- **`hf`:** Transformers `AutoModelForCausalLM`, bitsandbytes and PEFT
  `get_peft_model`. All templates that offer no choice take this path.
- **`unsloth`:** only the LLM LoRA templates (`llm-sft-lora`, `llm-orpo-lora`,
  `llm-continued-pretrain`). The job runs in a separate image:
  `akort/training-<template>-unsloth:1`. The base model is loaded with Unsloth's
  `FastLanguageModel`, and LoRA is set up with its `get_peft_model`.
  - Gradient checkpointing is Unsloth's; the Trainer's is turned off.
  - TRL preference trainers are patched with `PatchDPOTrainer`.
  - Generation sampling in the middle of training switches between `for_inference` / `for_training`.

What stays **the same** on both paths:
- The tokenizer (`AutoTokenizer`; the tokenization preview stays valid) and data processing.
- Events, checkpoints and early stopping.
- The format of the saved adapter (standard PEFT). The evaluation and export images
  load an Unsloth adapter unchanged.

Two parameters are forced on Unsloth:
- **`use_exact_model_name=True`:** the model in the catalogue is not redirected to
  another repository (`unsloth/…-bnb-4bit`).
- **`fix_tokenizer=False`:** Unsloth does not touch the tokenizer.

On an Unsloth version that does not know these parameters, training does not start.

Unsloth must be imported **before** `transformers`, `peft` and `trl`.
The LLM scripts do this with `import common.backend_bootstrap` at the very top.
Which backend ran is written in `output/versions.json` (`training_backend`,
`unsloth`, `unsloth_zoo`).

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
and exits with exit 3. If it does not exit within 120 seconds, `SIGKILL` is applied
(`job_container_stop_grace_seconds`).

`SIGTERM` goes **only to the main process** (in the `local-process` provider too; Docker
`stop` sends it to PID 1 anyway). DataLoader workers are the main process's
responsibility: the signal used to go to the process group, the workers died, and the
main process crashed with `DataLoader worker ... killed by signal` while writing the
cancellation checkpoint. If the time runs out, the whole group is terminated with
`SIGKILL`.

Exit codes after cancellation are NOT HIDDEN:

| Situation | Result |
|---|---|
| exit 3 (or 0) | `cancelled` (0: finished before the cancellation was seen → `completed`) |
| Death by signal (time ran out / signal not caught) | `cancelled`, the message says "did not exit cleanly; the cancellation checkpoint may not have been written" |
| Any other non-zero code | `failed` (`runtime`), the message says "crashed during cancellation" + the script's own error |

If the script reported an error with an `error` event (`detail.message`), that specific
text is written to the job's `error_message` field; the generic "runtime error" sentence
does not overwrite it.

## Resume

The script of every template with `supports_resume=True` calls
`common.resume.prepare_resume(spec, reporter)` and passes the result to
`trainer.train(resume_from_checkpoint=...)`. If the checkpoint cannot be downloaded or
is not a Trainer checkpoint (no `trainer_state.json`), the script STOPS; it does not
silently train from scratch. The contract is checked statically by
`backend/tests/test_template_script_contract.py`.

## Checkpoint metric

`checkpoint.metric_value` is the value measured at the checkpoint's **own step**. If no
evaluation ran at that step, it is `null` ("best so far" is not written); the last
evaluation is kept separately in `manifest.last_eval`. The metric direction (whether
lower is better) comes from `common.metric_semantics`; this file is a copy of the single
source in the backend (`make sync-metrics`).

`Reporter.should_stop()` reports SIGTERM, and `Reporter.poll_control()` reports a
cancellation request on the platform. `PlatformCallback` passes this to the Trainer as
`control.should_training_stop` and `control.should_save`.

## Network

The training container runs on the `akort_egress` network (`akort_isolated` if network egress is off): it reaches only MinIO, MLflow and the API; Postgres and Redis are not on these networks.
If a model download is needed, this is **a deliberate configuration** and is shown in the
UI (`allow_model_download`). The container does not run as root (uid 1000, `trainer`).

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

## With the HuggingFace Trainer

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

`PlatformCallback` does the following automatically: metrics + progress + ETA +
throughput at `logging_steps`, a checkpoint event and upload to MinIO at `save_steps`, a
clean stop when SIGTERM arrives, and generation sampling at `sample_every_n_steps`.
