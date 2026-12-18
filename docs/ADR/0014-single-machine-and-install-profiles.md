# ADR-0014: One machine per install, install profiles and inference for development

[Türkçe](0014-single-machine-and-install-profiles.tr.md)

**Status:** Accepted · **Date:** 2026-09-27 · **Amended:** 2026-10-01 (inference for development), 2026-10-14 (memory ledger on unified memory)

## Context

Akort is installed by the people who use it, on hardware they control. It is used for
training, benchmarking, development and export, and later also for trying models out
(inference). It was designed around three kinds of machine, the same ones it was tested
on ([test environments](../test-environments.md)):

- a shared server that a team reaches from its own computers over the local network, in
  testing an NVIDIA DGX Spark (GB10, aarch64, 128 GB unified memory);
- x86_64 workstations with Linux and an NVIDIA card;
- an Apple Silicon Mac for development.

An earlier design assumed a multi-tenant corporate install: the GPU machine as a worker
only, the control plane on a separate x86 server, a corporate identity provider, SIEM,
ZTNA and so on. The install entry points were scattered as well. `run.sh`, the `Makefile`
and the backup and restore scripts each chose compose files on their own, so `make up`
and `scripts/restore.sh` silently dropped the DGX Spark memory guards and the data
directory layer.

## Decision

1. One machine runs everything. On the shared server, Postgres, Redis, MinIO, MLflow,
   the API, the web app and the workers all run on the same machine. Splitting off the
   control plane remains an option, not a goal. (MLflow later became optional,
   [ADR-0019](0019-optional-mlflow.md).)

2. There are four install profiles, defined in one place: `scripts/compose.sh`.

   | Profile | Machine | Compose layers | Provider |
   |---|---|---|---|
   | `spark` | DGX Spark server | base + gpu + spark | `local-docker` |
   | `nvidia` | Linux + NVIDIA workstation | base + gpu | `local-docker` |
   | `mac` | Apple Silicon development | base + hostworker | `local-process` ([ADR-0008](0008-local-process-provider.md)) |
   | `demo` | No GPU | base | `mock` ([ADR-0005](0005-compute-provider-interface.md)) |

   The profile is chosen at first install or inferred from the machine, and written to
   `.env` (`AKORT_PROFILE`). `run.sh`, every `make` target and backup and restore call
   the same wrapper. If `AKORT_DATA_DIR` is set, the data directory layer is added to
   every command.

3. Only two things are exposed to the local network: the web interface (nginx) and the
   S3 API. The browser downloads and uploads files directly from MinIO through signed
   URLs, and an unsigned request is rejected. The API, MLflow (which has no
   authentication and serves artifacts with the root identity), the MinIO console,
   Prometheus and Grafana are always bound to `127.0.0.1` and reached through an SSH
   tunnel. On a development machine the web app stays local too.

   TLS is the default on the first install that is exposed to the network. nginx serves
   the interface on 443 and the S3 API on 9443. Port 9443 forwards to MinIO without
   changing the Host header, because the signature depends on it. MinIO's plain port
   therefore stays local, and only the web container is visible on the network. The
   certificate comes from an internal, name-constrained CA (`make certs`) that can only
   sign this install's names and private IP ranges; the organization's own certificate
   can be used instead. A VPN or a trusted office network alone was not considered
   enough: passwords and 30-minute session tokens would travel as plain text that anyone
   on the same network could read.

4. The first install comes with safe defaults (`scripts/init_env.sh`):
   - All secrets and the first administrator password are generated at random.
   - Demo accounts with known passwords are created only in the `mac` and `demo`
     profiles.
   - An install exposed to the network gets `ENVIRONMENT=prod`, and the application
     refuses to start with a default or weak secret (`app/core/config.py`).
   - The secrets of an existing `.env` are never touched.

5. Unified memory gets a single lane. On the DGX Spark, every job that starts a container
   (training, evaluation, export, RAG) runs in turn on the GPU queue
   (`UNIFIED_MEMORY_SINGLE_LANE`).
   - Each job's memory ceiling fits the machine on its own: training 0.75 × memory, a CPU
     container 48 GB, vLLM 0.5 × memory, each with a 12 GB margin. Two jobs do not fit
     together.
   - Concurrency was removed instead of training capacity being lowered. The cost is that
     an export waits for the running training to finish. The usual flow is sequential
     anyway: train, evaluate, export.

   Amended 2026-10-14: the `spark` profile moved to a memory ledger. The single lane
   (`UNIFIED_MEMORY_SINGLE_LANE`) remains, but the GPU queue has 6 slots
   (`GPU_WORKER_MAX_JOBS=6`). A job starts if its estimated memory fits the job budget and
   waits if it does not (`services/admission.py`), so jobs can now run side by side. Each
   job's CUDA ceiling is 1.3 times its own reservation. While the ledger is active, the
   upper limit for the total share of inference sessions (Inference, item 3) is 0.8
   instead of 0.5. The text above is kept as the original decision; the current behaviour
   is described in the unified memory section of the
   [DGX Spark guide](../hardware/dgx-spark.md).

## Inference

### Amendment (2026-10-01): inference for development

Serving models to an organization stays outside this decision. To try out, measure and
report on models, Akort opens time-limited inference sessions. They are not a production
service.

1. Model source: a base model from the catalogue (one that generates text or is marked
   inference-only, such as `nvidia/Qwen3.6-35B-A3B-NVFP4`) or a model version from the
   registry. A version is opened from its source checkpoint: base model plus adapter for
   LoRA (vLLM `--enable-lora`), or the weights directly for full fine-tuning.
2. Engine: vLLM `v0.28.0` on NVIDIA (`local-docker`). The image `akort/inference-vllm:1`
   is built from the same Dockerfile as export verification, so the "opens in vLLM"
   verdict comes from the same engine version. On a Mac (`local-process`) a transformers
   server (`training/inference/hf_server.py`) runs instead; it offers an
   OpenAI-compatible subset and handles one request at a time. The demo provider opens no
   sessions. Engine settings are allowlisted: typed fields are turned into known flags,
   and the container checks the list again on its own. No command or free-form flag is
   taken from the user. The vLLM settings for `nvidia/Qwen3.6-35B-A3B-NVFP4` from a DGX
   Spark deployment guide come as a preset (`spark-qwen36-nvfp4`).
3. Resources ("inference plus one job"): a session is opened by a start job on the GPU
   queue. When the engine is ready, the supervision lease is handed over to a keep-alive
   task on the CPU worker. This task renews the lease, closes the session when its time
   runs out (TTL) or a stop is requested, and marks a dead engine as failed. While a
   session is open:
   - The session holds its memory share (`gpu_memory_utilization`). The CUDA ceiling of
     later GPU jobs becomes `min(setting, 1 − share − share_margin)`. The margin is 0.05
     on unified memory and 0.02 on a discrete GPU. If the remaining share is below
     `INFERENCE_MIN_JOB_FRACTION` (0.15), the job is rejected with a reason.
   - The total share of sessions is limited to `min(0.5, VLLM_GPU_MEMORY_UTILIZATION)` on
     unified memory and to 0.9 on a discrete GPU. Queued sessions count towards this
     total.
4. Access: the engine's port is not published. The container is on an isolated network;
   on a Mac the server binds to 127.0.0.1. Access goes through the Akort API proxy
   (`/api/v1/inference/sessions/{id}/v1/chat/completions`, `/completions`, `/models`).
   The identity comes from the existing login session or from an API key
   (`training:write`). The `model` field is pinned to the session's model, and
   `max_tokens` cannot exceed the context length. A generation request needs the
   researcher role.
5. Measurement: an evaluation set can run against the session (llm-sft; loss is not
   measured, because the endpoint returns no logits). NVFP4 and BF16 can then be
   compared on the same set. In end-to-end RAG measurement the session generates an
   answer from the retrieved chunks, and the answer is scored against the reference with
   ROUGE-L and exact match. The capacity measurement reports TTFT, latency, tokens/s per
   stream and in total for concurrency 1, 4, 8 and up, taken from the engine's `usage`
   field. The report zip puts the model identity, the engine settings, the `vllm serve`
   command, the measurements and the evaluations in one package.

### Out of scope: serving to an organization

An always-on endpoint, quotas and billing, request metrics in Prometheus, earlyoom tuning
for service processes and a separate service port (8000) are not in this version. When
serving is needed, this ADR is reopened. With several discrete GPUs, inference can be
pinned to a separate card. For always-on serving, a separate machine is recommended
rather than the DGX Spark, whose memory bandwidth is 273 GB/s.

## Consequences

- Install is one command: `./run.sh --spark` (shared server), `--nvidia`, `--mac` or
  `--demo`. Later commands read the profile from `.env`.
- The make targets `up-gpu`, `up-spark` and `up-hostworker` are kept. They now save the
  profile and call `make up`.
- Corporate multi-tenant features were taken out of scope: SIEM, ZTNA/ZPA, a mandatory
  corporate identity provider and a compliance flow for KVKK (Turkey's personal data
  protection law). The [security model](../security.md) lists what is deliberately left
  out. The OIDC client ([ADR-0013](0013-oidc-sso.md)) stays: if you have an identity
  provider, you can connect it.
