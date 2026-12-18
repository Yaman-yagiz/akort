# ADR-0002: arq instead of Celery for the queue

**Status:** Accepted · **Date:** 2026-09

## Context

A lab with one machine and one GPU needs a job queue: training (one at a time), dataset
validation, export and periodic maintenance. The backend is async from end to end
(FastAPI + SQLAlchemy async + aioboto3).

## Decision

Redis + **arq** is used. Queues: `gpu` (concurrency 1), `cpu`, `maintenance`.

## Rationale

- **Async-native:** Tasks are `async def`; the same service layer, the same session
  handling and the same S3 client are used in both the API and the worker. With Celery
  this code would be split in two or polluted with `asyncio.run()` bridges.
- **Fewer moving parts:** Against Celery's broker + result backend + beat + (in most
  setups) Flower, arq needs one Redis connection and one worker process.
- **Concurrency control:** `max_jobs=1` fixes the GPU queue's concurrency at 1 in one
  line — the most critical constraint of this product.
- **Cron:** Periodic maintenance (orphan scan, GC, heartbeat) is handled by arq's own
  `cron`; no separate beat service is needed.

## Consequences

- Celery's rich ecosystem (chords, canvas, rate limiting) is given up; the workflows this
  product needs are simple.
- arq's observability is weak, so queue length, job durations and result counters are
  written to Prometheus from our own code and shown on the Infrastructure screen.
- Redis persistence (`appendonly yes`) is on; even if the queue is lost, `queued` jobs
  remain in the database and can be triggered again.
