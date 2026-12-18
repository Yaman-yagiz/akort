# ADR-0005: The ComputeProvider interface and the mock provider

[Türkçe](0005-compute-provider-interface.tr.md)

**Status:** Accepted · **Date:** 2026-09

## Context

Training must run in a separate Docker container. Development and testing often happen
on machines without a GPU, and CI has no GPU either. Remote GPUs (DGX, Slurm, Kubernetes)
are out of scope for this version, but the architecture should not rule them out.

## Decision

An abstract `ComputeProvider` interface defines `describe_node`, `launch`,
`stream_logs`, `wait`, `cancel`, `cleanup` and `sample_gpu`. It has two
implementations:

- `local-docker` is the real runner. It starts an allowlisted image on the local Docker
  daemon, requests the NVIDIA runtime and reads telemetry with `pynvml`.
- `mock` does not replace the real runner. It is a separate implementation, held to the
  same standard.

[ADR-0008](0008-local-process-provider.md) later added a third implementation,
`local-process`, for Apple Silicon.

## Rules for the mock provider

- It replays a pre-recorded event stream (a JSONL fixture) from a real training run,
  scaled in time. `scripts/record_mock_fixture.py` produces the fixture; its loss values
  come from real gradient descent, not from a formula.
- It sends events through the same contract as the real container:
  `POST /internal/runs/{id}/events` with a Bearer job token. It also writes metrics to
  MLflow when MLflow is on ([ADR-0019](0019-optional-mlflow.md)).
- It writes real checkpoints to MinIO, so retention, download and export can be tested
  too.
- Its runs are marked `is_mock=true` and carry a **DEMO** badge in the interface. They
  cannot be promoted in the registry and cannot be exported.
- Tests use the mock provider by default.

## Consequences

- On a machine without a GPU, the whole flow (dataset, training, metrics, checkpoint,
  comparison) runs and is tested end to end.
- There is no fake progress with `time.sleep()` and no randomly generated metric. The
  replayed stream is the recording of a real run.
- No remote provider (DGX, Slurm, Kubernetes) exists in this version. The interface is
  kept thin so that one can be added.
