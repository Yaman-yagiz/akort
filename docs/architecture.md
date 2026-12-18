# Architecture

[Türkçe](architecture.tr.md)

This page is for people who change Akort's code. It shows the services an install is
made of, how a training job moves through them, and where the security boundaries are.
The reasons behind the main choices are in the [architecture decision records](ADR/).

## Layers

| Layer | Technology | Responsibility |
|---|---|---|
| Interface | Vite, React 18, TypeScript, Tailwind, TanStack Query, Zustand | Talks only to the API |
| API | FastAPI, Pydantic v2, SQLAlchemy 2.1 (async) | Validation, authorisation, orchestration |
| Queue | Valkey (Redis protocol) with arq: `gpu`, `cpu`, `maintenance` | Job distribution and pub/sub |
| Workers | arq workers with a `ComputeProvider` | Job container lifecycle, telemetry |
| Jobs | Containers from allowlisted images (host processes on macOS) | Real training, evaluation, export, indexing |
| Storage | PostgreSQL 16 with pgvector, MinIO (S3) | Metadata and vectors / large files |
| Monitoring | Prometheus, Alertmanager, Grafana (`monitoring` profile); optional MLflow mirror ([ADR-0019](ADR/0019-optional-mlflow.md)) | Metrics, alerts, a copy of runs |

## Data flow

1. The interface talks only to the API. It never reaches MinIO, MLflow or the queue
   directly. The one exception is a **presigned URL**, a signed download link the API
   hands out.
2. The API keeps users, projects, datasets, models, jobs and run metadata in PostgreSQL.
3. Large files (datasets, checkpoints, exports, log archives) live in MinIO.
   **No binary data goes into PostgreSQL.**
4. To start training, the API creates a `TrainingJob`, validates the configuration, runs
   the memory preflight and puts the job on the `gpu` queue.
5. A GPU worker takes the job and starts the template's image through the
   `ComputeProvider`, which manages the container's lifecycle and GPU telemetry.
6. The job container reports metrics and events to the API, writes checkpoints and
   artifacts to MinIO and, if enabled, mirrors metrics to MLflow.
7. The worker reports the job's state to the API.
8. The interface receives live logs, progress, metrics and GPU telemetry over
   server-sent events (SSE).

`ComputeProvider` is an interface with three implementations: `local-docker`
(containers), `local-process` (host processes on macOS) and `mock` (replays a recorded
run).

```
┌────────────┐   REST + SSE    ┌──────────┐
│  Browser   │ ───────────────►│ FastAPI  │
└────────────┘                 └────┬─────┘
       ▲  presigned URL             │
       │                            ├──► PostgreSQL  (source of truth)
       │                            ├──► Valkey (arq) ──► worker-gpu ──► job container
       └────────────────────────────┼──► MinIO                       │         │
                                    └──► MLflow (optional) ◄─────────┘         │
                                                    POST /internal/runs/.../events
```

## Job state machine

```
queued → preparing → running → completed
                  ↘         ↘ failed
                   ↘         ↘ cancelled
                    ↘ failed (validation)
running → failed(oom) → queued      (automatic downscale, once)
* → orphaned                        (stale heartbeat)
```

The valid transitions are listed in `app/services/job_state.py`; any other transition
raises `InvalidStateTransition`. A job goes from `orphaned` back to `queued` only when a
user resumes it from a checkpoint. What the automatic downscale changes is described in
the [operations runbook](operations.md#training-runs-out-of-memory).

## Model version state machine

```
draft → validated → promoted → archived
  ↑         ↓           ↓
  └─────────┘      (gold set gate)
archived → draft
```

A model has at most one `promoted` version; promoting a new one archives the previous
one. Promotion has to pass the gold-set gate (see Evaluation in the in-app guide).

## Queues

| Queue | Worker | Contents | Concurrency |
|---|---|---|---|
| `gpu` | worker-gpu | Training, evaluation, exports that need VRAM | `GPU_WORKER_MAX_JOBS` (default 1, 6 in the `spark` profile) |
| `cpu` | worker-cpu | Data validation, audio analysis, GGUF/adapter exports, cleanup | 4 |
| `maintenance` | worker-cpu (cron) | Orphan sweep, checkpoint cleanup, stale multipart uploads | — |

With one GPU slot, a second GPU job waits in the queue. With more slots, every job that
starts a container first asks the **memory ledger** (`services/admission.py`,
`memory_reservations`) for the memory it is estimated to need. Jobs that fit run side by
side; the rest wait. `merged-safetensors` and `vllm-ready` exports need VRAM and go to
the `gpu` queue.

### GPU cards

The heartbeat writes the inventory of NVIDIA cards to `compute_nodes.meta_json["devices"]`
(`services/gpu_devices.py`). Each job runs on one card. Training and inference sessions
ask for **Auto** or a specific card (`device_index`); evaluation, export and RAG are
placed automatically. The ledger keeps a budget per card, and an Auto job goes to the
emptiest card it fits on. A container sees only its own card
(`DeviceRequest(device_ids=[UUID])`, `cuda:0` inside). Splitting one job across cards, or
pooling cards across machines, is out of scope
([ADR-0018](ADR/0018-gpu-selection-within-a-machine.md)).

## Resilience

- Workers write `ComputeNode.last_heartbeat_at` every 15 seconds.
- On start and every minute, the API marks `running` and `preparing` jobs whose heartbeat
  is older than 90 seconds as `orphaned`, and offers to resume them from the last
  checkpoint.
- Every service runs with `restart: unless-stopped`.
- Object-store uploads and downloads retry with exponential backoff. Large uploads are
  multipart, and stale parts are cleaned up daily.
- The async database engine and the queue connections are bound to the running event
  loop, so the API, the workers and the test server can share a process safely.

## Observability

- JSON logs with `structlog`. Every line carries `request_id`, plus `job_id` and `user_id`
  when they are known. A redaction filter masks known secret names and configured secret
  values, in container log lines too.
- `/metrics`: HTTP metrics, queue lengths, job durations and outcomes, GPU telemetry,
  disk and checkpoint space.
- GPU telemetry comes from `pynvml` in the worker. The API stores it, and it flows to both
  Prometheus and the interface; there is no separate exporter container.
- `/health` (liveness) and `/health/ready` (database, queue, object store, and MLflow
  when enabled).

## Security boundaries

- The Docker socket is mounted only into the `docker-proxy` container (read-only).
  Workers reach Docker through it (`DOCKER_HOST=tcp://docker-proxy:2375`) and see only
  containers, images, networks, volumes and info; exec, build, swarm and system calls are
  closed. The API container cannot reach Docker at all.
- The images a job can run form a fixed allowlist built from the template registry
  (`app/templates/`); `LocalDockerProvider.launch()` checks it.
- Job containers run on `akort_egress`, or on the `internal` network `akort_isolated`
  when internet access is off. Both networks hold only MinIO, MLflow and the API, never
  PostgreSQL or the queue. A container carries a `PLATFORM_JOB_TOKEN` scoped to its own
  job.
- Every container has a live supervisor (`workers/supervision.py`). If the supervisor is
  cancelled (timeout, worker shutdown), the container is stopped. Containers whose lease
  expired because their worker crashed are stopped by either worker within a minute.
- The queue requires a password, and arq job records are JSON, not pickle.
- Permissions ([ADR-0017](ADR/0017-rbac.md)): every route declares
  `Allow("resource:action")`. A route without one is closed (`route_permission_missing`),
  and a test lists every route to enforce this. Project access is decided by the
  effective permission in that project (global roles plus the membership role). Denials
  are written to the audit log as `permission.denied`. Archived projects are read-only.
- Destructive actions require typing the resource's name and a delete permission.
- The audit log is insert-only; there is no update or delete endpoint.

[Security model and known limits](security.md) has the full list of protections and
what they leave out.
