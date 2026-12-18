# ADR-0002: arq instead of Celery for the job queue

[Türkçe](0002-arq-over-celery.tr.md)

**Status:** Accepted · **Date:** 2026-09

## Context

Akort needs a job queue for training (one run at a time on a single GPU), dataset
validation, export and periodic maintenance. The backend is async from end to end:
FastAPI, async SQLAlchemy and aioboto3.

## Decision

Jobs go through Redis with arq. There are three queues: `gpu` (concurrency 1), `cpu` and
`maintenance`.

## Rationale

- arq is async-native. Tasks are `async def` functions, so the API and the workers use the
  same service layer, the same session handling and the same S3 client. With Celery this
  code would be split in two or filled with `asyncio.run()` bridges.
- It has fewer moving parts. Celery needs a broker, a result backend, beat and, in most
  setups, Flower. arq needs one Redis connection and one worker process.
- One line, `max_jobs=1`, fixes the concurrency of the GPU queue at 1. On a single GPU
  this is the most important constraint of the product.
- arq's own `cron` runs periodic maintenance (orphan scan, garbage collection,
  heartbeat), so no separate beat service is needed.

## Consequences

- Celery's larger feature set (chords, canvas, rate limiting) is given up. The workflows
  Akort needs are simple.
- arq has little observability of its own. Akort's code writes queue length, job
  durations and result counters to Prometheus, and the **Infrastructure** page shows them.
- Redis persistence (`appendonly yes`) is on. Even if the queue is lost, `queued` jobs
  stay in the database and can be started again.
- The number of GPU slots later became a setting, `GPU_WORKER_MAX_JOBS` (default 1). With
  more than one slot, a memory ledger decides which jobs start; the DGX Spark profile uses
  6 slots ([ADR-0014](0014-single-machine-and-install-profiles.md)).
- The Redis server was later replaced by Valkey, its BSD-licensed fork that speaks the
  same protocol. The compose service is still called `redis`, and the code did not change.
