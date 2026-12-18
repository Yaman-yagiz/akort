# Event contract

[Türkçe](events.tr.md)

The training container reports its progress with `POST /internal/runs/{run_id}/events`,
or several events at once with `/events/batch`. It authenticates with the job's own
`PLATFORM_JOB_TOKEN`, which can write only to its own `run_id`. The
[training container contract](training-container.md) describes the helpers that send
these events for you.

## Types

```json
{"type": "progress", "step": 120, "epoch": 0.8, "total_steps": 500,
 "eta_seconds": 940,
 "throughput": {"steps_per_sec": 1.42, "tokens_per_sec": 1450,
                "measured_steps": 120, "measured_seconds": 84.5,
                "steps_per_sec_recent": 1.61, "tokens_per_sec_recent": 1648,
                "recent_window_steps": 5}}

{"type": "metric", "step": 120, "key": "train/loss", "value": 1.234}

{"type": "final_metrics", "step": 150, "best_step": 100,
 "metrics": {"eval/loss": 0.79, "eval/f1_macro": 0.88}}

{"type": "checkpoint", "step": 120, "path": "checkpoints/step-120",
 "metric_key": "eval/loss", "metric_value": 0.81, "size_bytes": 134217728}

{"type": "sample_generation", "step": 120, "artifact_key": "samples/step-120.jsonl",
 "count": 3}

{"type": "stage", "stage": "loading_model | tokenizing | preprocessing | training | evaluating | saving | done"}

{"type": "warning", "code": "high_vram_pressure", "detail": {}}

{"type": "error", "code": "oom | data_error | runtime", "detail": {}}

{"type": "log", "level": "INFO | WARNING | ERROR", "message": "..."}

{"type": "telemetry", "vram_used_mb": 4120, "vram_total_mb": 8188,
 "utilization": 92.0, "temperature_c": 67.0, "power_watts": 112.0,
 "throttling": false, "host_ram_used_mb": 9100, "host_ram_total_mb": 16384}

{"type": "heartbeat"}
```

## Processing rules

| Type | Backend behaviour |
|---|---|
| `progress` | `TrainingRun.current_step/epoch/eta/throughput` is updated. In `throughput`, the keys without a suffix (`steps_per_sec`, `tokens_per_sec`, …) are an **average** over the steps this process itself has run; the `*_recent` keys cover the last logging window. The ETA is computed from the average. |
| `metric` | A `TrainingMetric` row is written; `final_metrics_json` is updated |
| `final_metrics` | The measurement of **the saved model**, which differs from the last step's when the best checkpoint was restored at the end of training (`best_step` ≠ `step`). Only `final_metrics_json` (the summary, the primary metric) is updated; no point is added to the time series, so the chart keeps showing each step's own measurement. |
| `checkpoint` | A `Checkpoint` row; the best checkpoint is recomputed |
| `sample_generation` | An `Artifact(type="samples")` record |
| `stage` | `TrainingJob.stage` is updated (valid stages only) |
| `warning` / `error` | Logged; `error` fills the job's `error_code`/`error_message` fields |
| `log` | `TrainingLog` (last N lines); the full log is archived to MinIO |
| `telemetry` | A `GpuTelemetry` row; `peak_vram_mb` is updated |
| `heartbeat` | `last_heartbeat_at` is refreshed (for orphan detection) |

Every event refreshes `last_heartbeat_at`. Events other than `log`, `telemetry`,
`heartbeat` and `metric` are also written to the `JobEvent` timeline, which serves as
the job's audit trail.

`GET /runs/{run_id}/metrics` returns **one** point per step per series: the first
measurement at that step. Older training scripts wrote a second point at the last step,
a re-measurement of the best checkpoint; it stays out of the chart, and its value is in
the run's summary.

All events are published to the `run:{run_id}:events` channel with Redis pub/sub. The
interface receives them through `GET /api/v1/runs/{run_id}/stream` (server-sent
events).

## Secret redaction

Text fields in the event body pass through a redaction filter in the backend, which
masks known secret values (tokens, passwords, keys). Inside the container, `redact()`
does the same for stdout.

## Cancellation check

The container can ask whether cancellation was requested with
`GET /internal/runs/{run_id}/control`:

```json
{"cancel_requested": true, "status": "running"}
```

This is a safety net in addition to SIGTERM. `PlatformCallback` asks every 25 steps.
