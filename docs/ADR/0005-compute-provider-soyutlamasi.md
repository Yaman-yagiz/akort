# ADR-0005: The ComputeProvider interface and the mock runner

**Status:** Accepted · **Date:** 2026-09

## Context

Training must run in a separate Docker container. However, development and testing are
often done on machines without a GPU, and CI has no GPU either. A remote GPU
(DGX/Slurm/K8s) is out of scope for this version, but the architecture should not rule
it out.

## Decision

An abstract `ComputeProvider` interface is defined: `describe_node`, `launch`,
`stream_logs`, `wait`, `cancel`, `cleanup`, `sample_gpu`. There are two implementations:

- **`local-docker`** — the real runner. It runs an allowlisted image on the local Docker
  daemon, requests the NVIDIA runtime and reads telemetry with `pynvml`.
- **`mock`** — it **does not replace** the real runner; it is a separate implementation
  of equal quality.

## Mock runner rules

- It replays, time-scaled, a pre-recorded event stream (fixture JSONL) taken from a
  **real training run**. The fixture is produced with `scripts/record_mock_fixture.py`;
  loss values are measured from real gradient descent, not made up.
- It sends events over the **same contract** as the real container:
  `POST /internal/runs/{id}/events`, Bearer job token. It also writes metrics to MLflow.
- It really writes checkpoints to MinIO, so the retention, download and export flows can
  be tested too.
- The runs it produces are marked `is_mock=true`, shown with a **DEMO** badge in the UI,
  **cannot** be promoted to the registry and cannot be exported.
- The mock is the default provider in tests.

## Consequences

- On a machine without a GPU, the whole flow (dataset → training → metrics → checkpoint →
  comparison) runs and is tested end to end.
- There is **no** fake progress with `time.sleep()` and no randomly generated metric; the
  replayed stream is the recording of a real run.
- A remote provider (DGX/Slurm/K8s) is not implemented in this version; because the
  interface is kept thin, it can be added.
