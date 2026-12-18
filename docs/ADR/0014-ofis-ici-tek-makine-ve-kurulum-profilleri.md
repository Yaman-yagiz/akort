# ADR-0014: One machine in the office, install profiles and inference

**Status:** Accepted · **Date:** 2026-09-27 · **Addendum:** 2026-10-01 (inference for development)

## Context

The platform will not be installed at customer organizations. It will be used in the
company's own office for training, benchmarking, development and export; later it may
also be used for inference. Hardware:

- **Office server:** NVIDIA DGX Spark (GB10, aarch64, 128 GB unified memory). The team
  reaches the interface from their own computers over the office network.
- **Other powerful machines:** x86_64 workstations with Linux + NVIDIA graphics cards
  (Arch).
- **Development:** the developer's Mac (Apple Silicon) or the Arch machine.

Earlier documents assumed a corporate multi-tenant install: making the Spark only a GPU
worker and moving the control plane to a separate x86 server, a corporate IdP, SIEM,
ZTNA and so on. The install entry points were scattered too. `run.sh`, the `Makefile`
and the backup/restore scripts each picked compose layers on their own. Because of this,
`make up` and `scripts/restore.sh` silently dropped the Spark memory guards and the data
directory layer.

## Decision

1. **One machine, everything together.** On the office server (Spark), Postgres, Redis,
   MinIO, MLflow, the API, the web app and the workers run on the same machine.
   Splitting off the control plane remains an option, not a goal.

2. **Four install profiles**, from one source: `scripts/compose.sh`.

   | Profile | Machine | Layers | Provider |
   |---|---|---|---|
   | `spark` | DGX Spark office server | base + gpu + spark | `local-docker` |
   | `nvidia` | Linux + NVIDIA workstation | base + gpu | `local-docker` |
   | `mac` | Apple Silicon development | base + hostworker | `local-process` (ADR-0008) |
   | `demo` | No GPU | base | `mock` (ADR-0005) |

   The profile is chosen at first install or inferred from the machine, and written to
   `.env` (`AKORT_PROFILE`). `run.sh`, all `make` targets and backup/restore call the
   same wrapper. If `AKORT_DATA_DIR` is set, the data directory layer is added to every
   command.

3. **Surface exposed to the office network:** only the web interface (nginx) and the S3
   API. The browser downloads and uploads files directly from MinIO through signed URLs;
   an unsigned request is rejected. The API, MLflow (no authentication; it serves
   artifacts with the root identity), the MinIO console, Prometheus and Grafana are
   always bound to `127.0.0.1`. They are reached through an SSH tunnel. On a development
   machine the web app stays local too.

   **TLS** (the default on the first network-exposed install): nginx serves the
   interface on 443 and the S3 API on 9443. 9443 forwards to MinIO without changing the
   Host header; the signature depends on Host. This way MinIO's plain port also stays
   local, and only the web container is visible on the office network. The certificate
   comes from an internal, name-constrained CA (`make certs`). The CA can only sign this
   install's names and private IP blocks; the organization's own certificate can be used
   too. A VPN or the office network alone was not considered enough: passwords and
   30-minute session tokens would be plain text that anyone on the same network could
   see.

4. **The first install comes with safe defaults** (`scripts/init_env.sh`):
   - All secrets and the first administrator password are generated at random.
   - Demo accounts with known passwords are created only in the `mac` and `demo`
     profiles.
   - A network-exposed install gets `ENVIRONMENT=prod`, and the application refuses to
     start with a default or weak secret (`app/core/config.py`).
   - The secrets of an existing `.env` are never touched.

5. **A single lane on unified memory.** On the Spark, every job that starts a container
   (training, evaluation, export, RAG) runs in turn on the GPU queue
   (`UNIFIED_MEMORY_SINGLE_LANE`).
   - Each job's ceiling fits the machine on its own: training 0.75 × memory, a CPU
     container 48 GB, vLLM 0.5 × memory; a 12 GB margin is added to each. Two jobs do
     not fit together.
   - Instead of lowering training capacity, concurrency was removed. The cost: an export
     waits for the running training to finish. The typical flow in the office is
     sequential anyway (train → evaluate → export).

   **Note (2026-10-14):** the Spark profile later moved to the **memory ledger**. The
   single lane (`UNIFIED_MEMORY_SINGLE_LANE`) remains, but the GPU queue has 6 slots
   (`GPU_WORKER_MAX_JOBS=6`), and each job starts if its estimated memory fits the job
   budget and waits if it does not (`services/admission.py`). Jobs can now run side by
   side; each job's CUDA ceiling is 1.3 times its own reservation. While the ledger is
   active, the upper limit for the total of session shares (item 3 below) is 0.8 instead
   of 0.5. The decision above is kept as a historical record; the current behaviour is
   in `docs/hardware/dgx-spark.md` §4.

## Inference

### Additional decision (2026-10-01): inference for development on the platform

Serving organizations stays **outside** the scope of this ADR. To try out, measure and
report on models in the office, the platform opens **time-limited inference sessions**.
This is not a production service:

1. **Model source:** a base model from the catalogue (one that generates text or is
   marked inference-only, e.g. `nvidia/Qwen3.6-35B-A3B-NVFP4`) or a model version from
   the registry. A version is opened from its source checkpoint: base + adapter for LoRA
   (vLLM `--enable-lora`), directly for full weights.
2. **Engine:** vLLM `v0.28.0` on NVIDIA (local-docker). The image
   `akort/inference-vllm:1` comes from the same Dockerfile as export verification, so
   the "opens in vLLM" verdict is given for the same engine version. On a Mac
   (local-process) a transformers server (`training/inference/hf_server.py`) runs. This
   server offers an OpenAI-compatible subset and handles requests one at a time. No
   session is opened on the demo provider. Engine settings are allowlisted: typed fields
   are turned into known flags, and the container checks the list again on its own. No
   command or free-form flag is taken from the user. The Phase 8 command of the DGX
   Spark commissioning guide comes as a preset (`spark-qwen36-nvfp4`).
3. **Resource model ("inference + one job"):** a session is opened with a start job on
   the GPU queue. When the engine is ready, the supervision lease is handed over to the
   keep-alive task on the CPU worker. This task renews the lease. When the time runs out
   (TTL) or a stop is requested, it closes the session, and it marks a dead engine as
   failed. While a session is open:
   - The session holds its memory share (`gpu_memory_utilization`). The CUDA ceiling of
     later GPU jobs becomes `min(setting, 1 − share − share_margin)`. The margin is 0.05
     on unified memory and 0.02 on a discrete GPU. If the remaining share is below
     `INFERENCE_MIN_JOB_FRACTION` (0.15), the job is rejected with a reason.
   - The total share of sessions is limited to `min(0.5, VLLM_GPU_MEMORY_UTILIZATION)`
     on unified memory and to 0.9 on a discrete GPU. Queued sessions count towards this
     total too.
4. **Access:** the engine's port is not published. The container is on an isolated
   network; on a Mac it binds to 127.0.0.1. Access goes through the Akort API proxy
   (`/api/v1/inference/sessions/{id}/v1/chat/completions`, `/completions`, `/models`).
   The identity comes from the existing session or from an API key (`training:write`).
   The `model` field is pinned to the session's model, and `max_tokens` cannot exceed
   the context length. A generation request needs the researcher role.
5. **Measurement:** an evaluation set is run against the session (llm-sft; loss is not
   measured because the endpoint gives no logits). This way NVFP4 and BF16 can be
   compared on the same set. In end-to-end RAG measurement the session generates an
   answer from the retrieved chunks; the answer is scored against the reference with
   ROUGE-L and exact match. The capacity measurement (guide Phase 5) measures TTFT,
   latency, per-stream and total tokens/s for concurrency 1/4/8… from the engine's
   `usage` field. The report zip gives the model identity, the engine settings, the
   `vllm serve` command, the measurements and the evaluations in one package.

### Out of scope (serving organizations)

An always-on endpoint, quotas/billing, request metrics in Prometheus, tuning earlyoom for
service processes and a separate service port (8000) are **not** in this version. When
serving organizations is needed, this ADR is reopened. With several discrete GPUs,
inference can be pinned to a separate card. For always-on serving on the Spark, a
separate machine is recommended (273 GB/s bandwidth).

## Consequences

- Install is one command: `./run.sh --spark` (office server), `--nvidia`, `--mac` or
  `--demo`. Later commands read the profile from `.env`.
- The names `make up-gpu`, `up-spark` and `up-hostworker` are kept. They now save the
  profile and call `make up`.
- Corporate multi-tenant features were taken out of scope: SIEM, ZTNA/ZPA, a mandatory
  corporate IdP and the KVKK flow stay in `docs/security.md` as "if needed". The OIDC
  client (ADR-0013) stays. If the office has an identity provider, it can be connected.
