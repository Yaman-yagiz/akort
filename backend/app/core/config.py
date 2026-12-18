"""Application configuration.

All settings are read from environment variables. Secret fields (`SecretStr`)
never appear in any response or log line; the redaction filter in
`core.logging` masks them as well.
"""

from __future__ import annotations

import re
from datetime import timedelta
from functools import lru_cache
from typing import Any, Literal

from pydantic import Field, SecretStr, ValidationInfo, field_validator, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

ComputeProviderKind = Literal["local-docker", "local-process", "mock"]


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=(".env", "../.env"),
        env_file_encoding="utf-8",
        extra="ignore",
        case_sensitive=False,
    )

    # --- General -----------------------------------------------------------
    app_name: str = "Akort"
    api_v1_prefix: str = "/api/v1"
    environment: Literal["dev", "test", "prod"] = "dev"
    log_level: str = "INFO"
    log_format: Literal["json", "console"] = "json"
    cors_origins: str = "http://localhost:5173,http://localhost:8080"

    # --- PostgreSQL --------------------------------------------------------
    postgres_user: str = "mtp"
    postgres_password: SecretStr = SecretStr("mtp")
    postgres_db: str = "mtp"
    postgres_host: str = "postgres"
    postgres_port: int = 5432
    # Used in tests to pass a DSN directly.
    database_url_override: str | None = None
    db_pool_size: int = 10
    db_max_overflow: int = 20

    # --- Redis -------------------------------------------------------------
    redis_host: str = "redis"
    redis_port: int = 6379
    redis_db: int = 0
    # Redis password (`requirepass`). The queue, session rate limit and live event
    # stream live here; without a password any container on the same network could
    # write to Redis. init_env.sh generates it; it cannot be empty in prod.
    redis_password: SecretStr = SecretStr("")

    # --- MinIO / S3 --------------------------------------------------------
    s3_endpoint: str = "http://minio:9000"
    s3_public_endpoint: str = "http://localhost:9000"
    s3_region: str = "us-east-1"
    minio_root_user: str = "mtp-minio"
    minio_root_password: SecretStr = SecretStr("mtp-minio")
    s3_bucket_datasets: str = "datasets"
    s3_bucket_artifacts: str = "artifacts"
    s3_bucket_exports: str = "exports"
    s3_bucket_cache: str = "cache"
    # Encryption at rest (services/object_encryption.py). compose writes
    # "sse-s3" when MINIO_KMS_SECRET_KEY is set; on startup the API sets default
    # encryption on the buckets. Empty: no encryption.
    s3_encryption: Literal["", "sse-s3"] = ""
    presigned_url_ttl_seconds: int = 3600
    # Shortened lifetime for datasets classified `restricted` (13.1).
    presigned_url_ttl_restricted_seconds: int = 300
    # S3 identity of job containers (services/scoped_credentials.py).
    # `scoped` (default): every training/evaluation/export/RAG job gets a temporary
    # identity authorized only for ITS OWN prefixes (MinIO STS AssumeRole +
    # session policy). If STS fails the job is NOT STARTED; it never falls back to root.
    # `root`: old behaviour, the container gets the MinIO root identity. This is a
    # deliberate fallback option and the worker logs a warning once.
    s3_credential_mode: Literal["scoped", "root"] = "scoped"
    # Lifetime of the temporary identity (hours). When it expires the container
    # cannot write to S3; it should not be shorter than the longest training run.
    # MinIO accepts at most 365 days.
    scoped_credentials_ttl_hours: int = Field(default=72, ge=1, le=8760)
    # Training can take long (70B QLoRA on Spark takes days) and a running
    # identity is not renewed: a separate, longer lifetime for training jobs.
    scoped_credentials_training_ttl_hours: int = Field(default=168, ge=1, le=8760)

    # --- MLflow ------------------------------------------------------------
    # Optional mirror (ADR-0019). Empty = off: the platform does not write to
    # MLflow and the readiness check ignores it. For the platform's own service
    # `http://mlflow:5000` (compose.sh enables the `mlflow` profile itself).
    mlflow_tracking_uri: str = ""

    @property
    def mlflow_enabled(self) -> bool:
        return bool(self.mlflow_tracking_uri.strip())

    @property
    def api_docs_active(self) -> bool:
        """Whether the API docs pages and the OpenAPI schema are served (`API_DOCS_ENABLED`)."""
        if self.api_docs_enabled is not None:
            return self.api_docs_enabled
        return self.environment != "prod"

    # --- Security ----------------------------------------------------------
    secret_key: SecretStr = SecretStr("dev-only-insecure-secret-key-change-me")
    # MASTER key for stored secrets (HF tokens, webhook secrets, MFA).
    # Empty = SECRET_KEY (older installs). When kept separate, rotating
    # SECRET_KEY (session signing) does not make stored secrets unreadable.
    encryption_key: SecretStr = SecretStr("")
    # Rotation: previous keys are accepted for a while for VERIFICATION and
    # DECRYPTION (new signatures and encryption use only the current key).
    # Secrets are moved to the current key with `python -m app.cli rotate-secrets`.
    secret_key_previous: SecretStr = SecretStr("")
    encryption_key_previous: SecretStr = SecretStr("")
    # Whether tokens signed with the raw SECRET_KEY, from before the signing
    # subkeys (HKDF), are accepted. On for the transition: can be turned off once
    # the longest token lifetime (refresh token, job token) has passed.
    accept_legacy_token_signatures: bool = True
    # --- Enterprise SSO (OIDC) ------------------------------------------
    # Empty issuer = SSO OFF. Local password login always works
    # (emergency access). Details: docs/ADR/0013-oidc-sso.md
    oidc_issuer: str = ""
    oidc_client_id: str = ""
    oidc_client_secret: SecretStr = SecretStr("")
    # The BACKEND address the IdP sends the user back to.
    oidc_redirect_uri: str = "http://localhost:8000/api/v1/auth/oidc/callback"
    # The UI address the browser returns to when login finishes.
    oidc_frontend_url: str = "http://localhost:8080/login"
    oidc_scopes: str = "openid email profile"
    # Name on the login button. Empty: the UI shows its own localized default.
    oidc_provider_name: str = ""
    # Role of a new SSO user; it stays if the IdP sends no role.
    oidc_default_role: str = "viewer"
    # IdP group/role claim and its mapping to platform roles (JSON).
    oidc_role_claim: str = ""
    oidc_role_map: str = "{}"
    # Empty = all domains. Comma-separated: "sirket.com,sirket.com.tr"
    oidc_allowed_domains: str = ""
    # Whether SSO links to an existing LOCAL account with the same email. Default
    # NO: someone who can change their email at the IdP could take over a local
    # admin account.
    oidc_link_existing_accounts: bool = False
    # Internal network without TLS verification between IdP and platform (tests only).
    oidc_insecure_http: bool = False

    # --- Observability --------------------------------------------------
    # Empty = OpenTelemetry trace export OFF. Example: http://jaeger:4318
    otel_exporter_otlp_endpoint: str = ""
    otel_service_name: str = "akort-api"

    # --- Audit log retention --------------------------------------------
    # Audit records older than this many days are deleted in the daily cleanup;
    # the deletion is also written to the audit log. 0 = keep forever.
    # Default 0: deletion cannot be undone and an upgrade must not delete an
    # existing install's evidence on its own. Export before turning it on.
    audit_retention_days: int = 0

    # --- Webhook ---------------------------------------------------------
    # Allow delivery to private network addresses. Loopback and cloud metadata
    # addresses are ALWAYS blocked.
    webhook_allow_private_targets: bool = False
    jwt_algorithm: str = "HS256"
    access_token_ttl_minutes: int = 30
    refresh_token_ttl_days: int = 14
    # The SHORTEST lifetime of a job container's event token. The real lifetime is
    # at least the job timeout (`job_token_ttl`): a running container cannot
    # renew its token; with a 12-hour token a 20-hour training run could no longer
    # send events at hour 12, the heartbeat would stop and the job would be `orphaned`.
    job_token_ttl_minutes: int = 720
    # Maximum duration of a job in the GPU queue (training, evaluation; on Spark
    # every container job). When exceeded the container is stopped and the job is `failed`.
    training_job_timeout_hours: int = Field(default=24, ge=1, le=24 * 30)
    # A training run that hits the time limit resumes AUTOMATICALLY from its last
    # checkpoint (services/auto_resume.py); at most this many times in a row, a manual
    # resume resets the counter. A job that wrote no new checkpoint is not resumed. 0 disables.
    training_auto_resume_max: int = Field(default=3, ge=0, le=20)

    # --- Login rate limit (sliding window, Redis) -------------------------
    # Number of ATTEMPTS per (client address, email); a successful login resets
    # the counter. When exceeded: 429 + Retry-After. The client address is read
    # from X-Real-IP, which nginx overwrites (see `api.deps.rate_limit_ip`).
    login_rate_limit_window_seconds: int = 300
    login_rate_limit_per_ip_email: int = 10
    # Failed attempts from the same address for ALL emails (credential
    # stuffing). 0 = off.
    login_rate_limit_per_ip: int = 100
    # Failed attempts on the same email from ALL addresses: against an attacker
    # who changes address (or writes X-Real-IP). Kept wide because of the risk
    # of locking the account. 0 = off.
    login_rate_limit_per_email: int = 50

    # --- Two-step verification (TOTP) -------------------------------------
    # Roles for which MFA is MANDATORY, comma-separated: "admin", "admin,researcher";
    # "*" everyone. Empty: optional (the user turns it on in Settings). A user who
    # must use it but has not set it up is sent to setup after the password,
    # BEFORE a session opens. SSO users are out of scope: MFA is handled by the
    # identity provider (e.g. Google 2-Step Verification).
    mfa_required_roles: str = ""
    # Name shown in the authenticator app.
    mfa_issuer: str = "Akort"
    # Number of consecutive failed second-step attempts and the lockout duration.
    mfa_max_failed_attempts: int = Field(default=5, ge=3, le=20)
    mfa_lockout_minutes: int = Field(default=15, ge=1, le=24 * 60)
    # Time allowed to enter the code after the password was entered correctly.
    mfa_challenge_ttl_minutes: int = Field(default=5, ge=1, le=30)

    # --- Live stream (SSE) ------------------------------------------------
    # EventSource cannot send headers. So that a long-lived JWT is not written to
    # the URL (and the nginx access log), a short-lived, SINGLE-USE ticket is used:
    # POST /api/v1/stream-tickets.
    stream_ticket_ttl_seconds: int = 60
    # Transition period: old clients' `?token=<JWT>` query is accepted
    # (its value is not logged). Turn off once all clients use tickets.
    sse_allow_query_token: bool = True

    # --- Prometheus /metrics ----------------------------------------------
    # Default (both empty): /metrics is open without auth (previous behaviour).
    # If `METRICS_TOKEN` is set, `Authorization: Bearer <token>` is required
    # (prometheus.yml: `authorization: {credentials: <token>}`).
    # If `METRICS_ALLOWED_NETWORKS` (comma-separated CIDR, e.g.
    # "127.0.0.1/32,172.16.0.0/12") is set, access is allowed only from these
    # networks (TCP peer). If both are set, both must be satisfied.
    metrics_token: SecretStr | None = None
    metrics_allowed_networks: str = ""

    # --- API docs (/api/docs, /api/redoc, /api/openapi.json) ------------------
    # Empty: on outside prod, off in prod (ENVIRONMENT=prod). The docs give the
    # API's full map without auth and nginx exposes them to the network; on the
    # office server they start off. `true`/`false` force either way.
    api_docs_enabled: bool | None = None
    # Shared token for the internal endpoint Alertmanager sends alerts to
    # (`POST /internal/alerts`). Empty = receiver off (the endpoint returns 404).
    alert_webhook_token: SecretStr | None = None

    # --- Compute -----------------------------------------------------------
    compute_provider: ComputeProviderKind = "mock"
    # If left empty, the hardware is MEASURED (host agent / container measurement).
    # No specific card is the default: the platform runs on a single
    # accelerator, but the machine says which card it is.
    gpu_name: str = ""
    gpu_vram_total_mb: int = 8188
    # Docker network for jobs with network egress (compose `egress`): only MinIO,
    # MLflow and the API are attached; the job starts only if Postgres and Redis are not.
    training_network: str = "akort_egress"
    # Docker network for jobs without network egress (`ALLOW_TRAINING_EGRESS=false`).
    # Must be `internal: true` (compose `isolated`); only MinIO, MLflow and the
    # API are attached. If the network is not internal or missing, the job is NOT STARTED.
    training_isolated_network: str = "akort_isolated"
    host_workspace_root: str = "./volumes/workspaces"
    # --- local-docker: Docker-out-of-Docker path mapping -------------------
    # When the worker runs in a container, it writes the job directory to its own
    # `host_workspace_root` path (a named volume); but the Docker daemon that
    # starts the training container sees the HOST file system. The bind path does
    # not exist on the host and the daemon silently mounts an EMPTY, root-owned
    # directory (BUG-DEPLOY-2).
    # If set: the RUN SUBDIRECTORY of this named volume is mounted into the training
    # container (Docker Engine >= 26). Empty: `host_workspace_root` is at the SAME
    # path on the host (host worker or infra/docker-compose.datadir.yml) and is mounted directly.
    training_workspace_volume: str = ""
    # Hugging Face cache shared between runs (BUG-DEPLOY-3). A named volume
    # name OR an absolute host path. Empty: every run downloads the model again
    # into its own job directory (`/workspace/cache/hf`).
    training_hf_cache_volume: str = ""
    # --- Memory safety (especially unified memory: NVIDIA DGX Spark) ---------
    # Per-process CUDA memory share of a GPU job
    # (torch.cuda.set_per_process_memory_fraction). 0 = off. With unified
    # memory the cgroup (`docker --memory`) does NOT LIMIT CUDA allocation; without
    # this cap an overrun may come as a host freeze rather than a Python OOM.
    training_cuda_memory_fraction: float = Field(default=0.0, ge=0.0, le=1.0)
    # UPPER bound of `gpu_memory_utilization` for the vllm-ready check. With
    # unified memory the container lowers the value further based on the
    # currently free memory (training/export/vllm_export.py).
    vllm_gpu_memory_utilization: float = Field(default=0.85, gt=0.0, le=0.95)
    # Share reserved for the operating system and the control plane with unified
    # memory (MB). The vLLM ratio cannot exceed `(MemAvailable - this share) / MemTotal`.
    training_host_memory_reserve_mb: int = Field(default=8192, ge=0)
    # Gate BEFORE launch: if the host's free memory (MemAvailable) is below this
    # value, the container is not started. 0 = off. With unified memory, training,
    # GGUF conversion and RAG embeddings use the SAME pool.
    training_min_mem_available_mb: int = Field(default=0, ge=0)
    # How long to wait while the gate is closed (s). 0 = reject without waiting.
    training_memory_wait_seconds: int = Field(default=0, ge=0)
    # Host RAM limit (MB, cgroup) of job containers that need no GPU (GGUF
    # conversion, RAG embeddings). It really limits CPU memory: on overrun the
    # container is OOMKilled and the job ends with `oom`. 0 = no limit.
    training_cpu_job_memory_limit_mb: int = Field(default=0, ge=0)
    # Host RAM limit of a job container (MB, cgroup): training, evaluation,
    # export, RAG and inference session. -1 = automatic: when the container starts,
    # the host's free memory (MemAvailable) minus `training_job_memory_headroom_mb`
    # (at least 2 GB). 0 = no limit. On overrun the kernel stops the container, not
    # the host (OOMKilled), and the job ends with "host RAM was not enough"; a job
    # left without a limit puts the whole host under memory pressure on a small-RAM
    # machine (Arch, 15 GB, 2026-10-07: a RAG job that grew to 8 GB stalled MinIO for
    # 35 s). Not applied to GPU jobs with unified memory: CUDA allocation is not
    # counted by the cgroup, the CUDA cap applies there. If a job that needs no GPU
    # has its own limit (`training_cpu_job_memory_limit_mb`), that one comes first.
    training_job_memory_limit_mb: int = Field(default=-1, ge=-1)
    # Share (MB) the automatic limit subtracts from free memory: for the control
    # plane, the desktop and the growth of jobs that start later.
    training_job_memory_headroom_mb: int = Field(default=1536, ge=0)
    # glibc's `MALLOC_MMAP_THRESHOLD_` (bytes) in the job container. Allocations
    # larger than this are made with mmap and returned right away when freed.
    # glibc's dynamic threshold keeps large buffers on the heap: buffers opened while
    # loading a 4-bit model from a bf16 checkpoint stayed in the container's memory
    # even when freed (Arch, Qwen3-1.7B, Unsloth: anonymous memory 3.6 GB;
    # with the threshold 1.2 GB, 1.7 GB in the training step). On a small-RAM machine
    # with the automatic limit, this difference means the job stops with `host_oom`.
    # 0 = do not pass the variable.
    training_job_malloc_mmap_threshold: int = Field(default=131072, ge=0)

    # --- Job container hardening (P7) --------------------------------------
    # A job container processes the model and data the user chose; a model from
    # the Hub (`trust_remote_code`, pickle weights) can run code in the
    # container. It used to run with `ipc_mode=host`, full Linux capabilities, a
    # writable root and an unlimited process count.
    # Shared memory: private IPC, not the host's; /dev/shm is this size
    # (PyTorch DataLoader workers, vLLM).
    job_shm_size: str = "8g"
    # The root file system is read-only. Writable places: the job directory, the HF
    # cache, /tmp and $HOME (tmpfs, limited by `job_tmpfs_size`). If a template tries
    # to write somewhere in root and fails with "Read-only file system", set this to
    # false and report it.
    job_read_only_rootfs: bool = True
    job_tmpfs_size: str = "4g"
    # Docker log limit of a job container (json-file rotation). Training output
    # is read from the stream and archived by the runner; Docker's own copy is
    # only for reconnecting and must not grow without bound.
    job_log_max_size: str = "50m"
    job_log_max_file: int = Field(default=4, ge=1, le=100)
    # Cap on processes + threads in the container (so that a fork bomb cannot take
    # down the host, and on Spark the control plane with it). PyTorch/vLLM use a few hundred.
    job_pids_limit: int = Field(default=8192, ge=256)
    # UPPER bound of the `max_vram_mb` field in the training configuration. It used
    # to be a fixed 80 000; on a machine with 128 GB unified memory GPU_VRAM_TOTAL_MB
    # exceeded it, so the schema default exceeded its own limit and every training
    # submission got 422 (BUG-DEPLOY-7).
    training_max_vram_mb_limit: int = Field(default=1_048_576, ge=1024)
    # Number of concurrent jobs in the CPU queue. With unified memory (Spark) GGUF
    # conversion and RAG embeddings share the same pool as training; 1 is recommended.
    cpu_worker_max_jobs: int = Field(default=4, ge=1, le=32)
    # Maximum duration (hours) of a job in the CPU queue: export, RAG
    # indexing/evaluation, data validation. It used to be a fixed 6 hours;
    # reranking 19,470 pairs on CPU with bge-reranker-v2-m3 exceeded that
    # limit (2026-10-09).
    cpu_job_timeout_hours: int = Field(default=6, ge=1, le=168)
    # Where RAG embedding and reranking run: `auto` goes to the GPU queue if the GPU
    # lane is free (no training, evaluation, GPU export or open inference session),
    # otherwise to the CPU queue; `cpu` always CPU; `gpu` always the GPU queue if a
    # CUDA node exists (waits behind training). With unified memory (Spark) the
    # single lane is already the GPU queue and the container gets the GPU.
    rag_device: Literal["auto", "cpu", "gpu"] = "auto"
    # With unified memory (DGX Spark) every job that starts a CONTAINER runs in
    # turn in a single lane: training, evaluation and vLLM were already in the GPU
    # queue; GGUF/merge/Hub export and RAG embeddings go there too.
    # A GGUF conversion in the CPU queue (48 GB) could once start at the same time
    # as training (0.75 x memory); together they exceeded the machine.
    # Each job's cap fits on its own; both together do not. The cost: an export
    # waits for the running training to finish. Container-less jobs such as data
    # validation stay in the CPU queue.
    unified_memory_single_lane: bool = False
    # Number of jobs the GPU worker runs at once (training, evaluation, export,
    # RAG, session start). 1: old behaviour, jobs run in turn. Above 1, jobs request
    # memory from the ledger (services/admission): a job that fits the budget starts,
    # one that does not waits; each job's CUDA cap is set from its own reservation.
    gpu_worker_max_jobs: int = Field(default=1, ge=1, le=16)
    # Memory the platform services (PostgreSQL, MinIO, API, workers) use when idle
    # with unified memory; subtracted from the job budget (~5-8 GB measured on Spark).
    admission_platform_base_mb: int = Field(default=8192, ge=0)
    # Scoring requests the evaluation container sends at once while the judge runs in
    # an inference session (consider it together with the session's max_num_seqs).
    evaluation_judge_session_concurrency: int = Field(default=8, ge=1, le=64)
    platform_api_url: str = "http://api:8000"
    worker_heartbeat_seconds: int = 15
    # Jobs of a node with no heartbeat for this long are counted as `orphaned`.
    heartbeat_stale_seconds: int = 90
    job_container_stop_grace_seconds: int = 120

    # --- Real hardware measurement (Section 15.2) --------------------------
    # Host agent: real CPU/RAM/disk/GPU values the container cannot see.
    host_agent_url: str | None = None
    host_agent_token: SecretStr | None = None
    # Host paths mounted read-only on Linux (no effect on macOS/Windows).
    host_proc_path: str = ""
    host_root_path: str = ""
    # Default hardware profile for capacity calculation.
    # Empty = automatic: measurement first; without a measurement, a clearly
    # marked fallback profile (see services/hardware.resolve_active_profile).
    default_hardware_profile: str = ""

    # --- Disk / retention --------------------------------------------------
    disk_usage_threshold_percent: int = 85
    # Disk limit DURING a run: if usage exceeds this percentage while training,
    # training writes a checkpoint and stops (`disk_full`) and resumes from the
    # last checkpoint. 0 = off. The preflight threshold (85%) checked only at the
    # start; a long training run could fill the disk during the run.
    disk_runtime_stop_percent: int = Field(default=95, ge=0, le=100)
    disk_runtime_check_seconds: int = Field(default=60, ge=5, le=3600)
    default_keep_best_n: int = 1
    default_keep_last_n: int = 2
    checkpoint_root_path: str = "/data"

    # --- Hugging Face ------------------------------------------------------
    hf_token: SecretStr | None = None

    # The Python the `local-process` provider runs training scripts with.
    # If left empty, the worker's own interpreter is used; but training
    # dependencies (torch, transformers) usually live in a SEPARATE virtual
    # environment and bloating the API environment is not wanted.
    training_python: str = ""
    # GGUF export depends on llama.cpp. On the container path it ships with the
    # image under `/opt/llama.cpp`; on the `local-process` path its location on
    # the host depends on the machine and MUST BE SET. If both are left empty,
    # a GGUF target is rejected with the reason, before it is queued.
    llama_cpp_dir: str = ""
    llama_quantize: str = ""
    hf_home: str = "/workspace/cache/hf"
    allow_training_egress: bool = True
    # Upload connections opened at the same time when publishing to the Hugging Face
    # Hub (Xet). 0 = hf_xet sets it itself. Live 2026-12-17 (BILGE 9B, ~6 MB/s office
    # WiFi): on its own setting it went up to 56 connections, packets timed out and
    # were resent, and the effective speed fell to 0.2 MB/s; with 4 connections the
    # same line gave ~5 MB/s. Can be raised on a fast line (gigabit, data center).
    hub_upload_concurrency: int = Field(default=4, ge=0, le=64)

    # --- Development inference (session) ------------------------------------
    # A temporary OpenAI-compatible server to try, measure and size the trained
    # model (in-app guide, "Inference"). It is NOT a service for organizations:
    # within the team, through the UI and an API token.
    #
    # vLLM engine image on NVIDIA (same build as export-vllm-check).
    inference_vllm_image: str = "akort/inference-vllm:1"
    # Optional second engine: TensorRT-LLM (on top of the NVIDIA NGC image,
    # `make build-inference-trtllm`). If the image is not on the node, the option is hidden.
    inference_trtllm_image: str = "akort/inference-trtllm:1"
    # Persistent volume for the kernels TensorRT-LLM compiles at runtime (FlashInfer,
    # Triton): the first session compiles, later ones find them ready. Empty = off
    # (every session compiles again).
    inference_engine_cache_volume: str = "akort_engine-cache"
    # Default and maximum session lifetime (minutes). Stopped when it expires.
    inference_default_ttl_minutes: int = Field(default=120, ge=5, le=24 * 60 * 7)
    inference_max_ttl_minutes: int = Field(default=24 * 60, ge=5, le=24 * 60 * 7)
    # Maximum time (s) to wait until the model is loaded and the health endpoint answers.
    # The first download and compilation of a 35B model take minutes.
    inference_startup_timeout_seconds: int = Field(default=1800, ge=60, le=4 * 3600)
    # Name the API in Docker uses to reach an engine running on the host (Mac, local-process).
    inference_host_alias: str = "host.docker.internal"
    # A session holds a share of memory PERMANENTLY; the CUDA cap of later jobs
    # drops by that share. If the remaining share is below this ratio, the job is not started.
    inference_min_job_fraction: float = Field(default=0.15, ge=0.05, le=0.9)

    # --- Local models (GitHub #4) --------------------------------------------
    # Models in the catalog from outside Hugging Face: HF folders and GGUF files on
    # the server (services/local_models). ABSOLUTE host path; the API, workers and
    # job containers see the directory at the SAME path as on the host (compose.sh
    # adds infra/docker-compose.localmodels.yml when this is set). Models uploaded
    # from the browser are written to its `uploads/` subdirectory. Empty = off.
    local_models_dir: str = ""
    # Ollama's model store (e.g. ~/.ollama/models): GGUF blobs, read-only.
    ollama_models_dir: str = ""
    # GGUF session engine (llama.cpp `llama-server`). On NVIDIA an image
    # (`make build-inference-llamacpp`); on Mac (local-process) the binary on the host:
    # if empty, `llama-server` is looked up in PATH (Homebrew: brew install llama.cpp).
    inference_llamacpp_image: str = "akort/inference-llamacpp:1"
    llama_server_bin: str = ""

    # --- Energy / carbon ---------------------------------------------------
    # Grid region for the carbon equivalent of measured energy. Values come from
    # the annual average table in `app/services/resources.py`; if an undefined
    # region is given, carbon is not reported (not made up).
    carbon_intensity_region: str = "TR"

    # --- Seed --------------------------------------------------------------
    seed_admin_email: str = "admin@example.com"
    # Shared admin password of the office machines (Arch, Spark, Mac); user
    # decision (2026-10-25). On a clean install scripts/init_env.sh still generates a random one.
    seed_admin_password: SecretStr = SecretStr("akort123!.")
    # Demo accounts with known passwords (researcher@ / viewer@example.com). They used to
    # be created unconditionally on every startup; on a server open to the network
    # anyone could log in with researcher rights. Local development only.
    seed_demo_users: bool = False

    @field_validator("job_shm_size", "job_tmpfs_size")
    @classmethod
    def _docker_size(cls, value: str) -> str:
        cleaned = value.strip().lower()
        if not re.fullmatch(r"\d+[kmg]?", cleaned):
            raise ValueError("The size must look like '512m' or '4g'.")
        return cleaned

    @field_validator("log_level")
    @classmethod
    def _upper(cls, v: str) -> str:
        return v.upper()

    @field_validator("local_models_dir", "ollama_models_dir")
    @classmethod
    def _absolute_dir(cls, value: str) -> str:
        # The directory is mounted into containers at the same path as on the host:
        # a relative path would resolve to different places on the two sides.
        cleaned = value.strip()
        if not cleaned:
            return ""
        if not cleaned.startswith("/"):
            raise ValueError("Must be an absolute path (e.g. /srv/akort/models) or empty.")
        cleaned = cleaned.rstrip("/")
        if not cleaned:
            raise ValueError("The root directory (/) cannot be the model directory.")
        return cleaned

    @field_validator(
        "training_cuda_memory_fraction",
        "vllm_gpu_memory_utilization",
        "inference_default_ttl_minutes",
        "inference_max_ttl_minutes",
        "inference_startup_timeout_seconds",
        "inference_min_job_fraction",
        "training_host_memory_reserve_mb",
        "training_min_mem_available_mb",
        "training_memory_wait_seconds",
        "training_cpu_job_memory_limit_mb",
        "training_job_memory_limit_mb",
        "training_job_memory_headroom_mb",
        "training_job_malloc_mmap_threshold",
        "training_max_vram_mb_limit",
        "cpu_worker_max_jobs",
        "gpu_worker_max_jobs",
        "admission_platform_base_mb",
        "cpu_job_timeout_hours",
        "rag_device",
        "scoped_credentials_ttl_hours",
        "scoped_credentials_training_ttl_hours",
        "s3_credential_mode",
        "training_job_timeout_hours",
        "training_auto_resume_max",
        "hub_upload_concurrency",
        # Compose `${METRICS_TOKEN:-}` passes an empty value: an empty token means "no token".
        "metrics_token",
        "api_docs_enabled",
        "alert_webhook_token",
        mode="before",
    )
    @classmethod
    def _blank_means_default(cls, value: Any, info: ValidationInfo) -> Any:
        # In `.env` a `KEY=` may be left empty (compose `${X:-}`, or
        # `make worker-host` sources the file). An empty value means "not set";
        # it must not stop startup with a validation error.
        if isinstance(value, str) and not value.strip() and info.field_name:
            return cls.model_fields[info.field_name].default
        return value

    @model_validator(mode="after")
    def _refuse_default_secrets_in_prod(self) -> Settings:
        # The office server (ENVIRONMENT=prod) is open to the network. It does NOT START
        # with the sample values from the repo or with a short key; it says which
        # setting was rejected and why. scripts/init_env.sh generates all of them
        # randomly on first install.
        if self.environment != "prod":
            return self
        problems: list[str] = []
        secret = self.secret_key.get_secret_value()
        if secret in KNOWN_DEFAULT_SECRETS or len(secret) < 32:
            problems.append("SECRET_KEY (at least 32 random characters: openssl rand -hex 32)")
        encryption = self.encryption_key.get_secret_value()
        if encryption and (encryption in KNOWN_DEFAULT_SECRETS or len(encryption) < 32):
            problems.append("ENCRYPTION_KEY (at least 32 random characters: openssl rand -hex 32)")
        if encryption and encryption == secret:
            problems.append("ENCRYPTION_KEY (must differ from SECRET_KEY)")
        if self.seed_admin_password.get_secret_value() in KNOWN_DEFAULT_SECRETS:
            problems.append("SEED_ADMIN_PASSWORD")
        if self.postgres_password.get_secret_value() in KNOWN_DEFAULT_SECRETS:
            problems.append("POSTGRES_PASSWORD")
        if self.minio_root_password.get_secret_value() in KNOWN_DEFAULT_SECRETS:
            problems.append("MINIO_ROOT_PASSWORD")
        if len(self.redis_password.get_secret_value()) < 16:
            problems.append(
                "REDIS_PASSWORD (at least 16 characters; scripts/init_env.sh generates it)"
            )
        if self.seed_demo_users:
            problems.append("SEED_DEMO_USERS (demo accounts with known passwords)")
        if "*" in self.cors_origin_list:
            problems.append("CORS_ORIGINS (cannot be '*')")
        if problems:
            raise ValueError(
                "With ENVIRONMENT=prod the app does not start with default or unsafe settings: "
                + ", ".join(problems)
                + ". Change the values in .env (first install: scripts/init_env.sh)."
            )
        return self

    @property
    def job_token_ttl(self) -> timedelta:
        """Lifetime of the job token: at least the job timeout + 1 hour of margin."""
        return timedelta(
            minutes=max(self.job_token_ttl_minutes, self.training_job_timeout_hours * 60 + 60)
        )

    @model_validator(mode="after")
    def _check_job_lifetimes(self) -> Settings:
        # The S3 identity of a running training job is not renewed: if it expires
        # before the timeout, training cannot upload its checkpoint at the end.
        if self.scoped_credentials_training_ttl_hours < self.training_job_timeout_hours:
            raise ValueError(
                "SCOPED_CREDENTIALS_TRAINING_TTL_HOURS "
                f"({self.scoped_credentials_training_ttl_hours}) cannot be shorter than "
                f"TRAINING_JOB_TIMEOUT_HOURS ({self.training_job_timeout_hours}): the S3 "
                "identity would expire before training ends."
            )
        return self

    @model_validator(mode="after")
    def _check_capacity_limits(self) -> Settings:
        # In the training schema the default of `max_vram_mb` is GPU_VRAM_TOTAL_MB.
        # If the default exceeds its own upper bound, every submission gets 422; this
        # must be reported with the reason at startup, not at job start.
        if self.gpu_vram_total_mb > self.training_max_vram_mb_limit:
            raise ValueError(
                f"GPU_VRAM_TOTAL_MB ({self.gpu_vram_total_mb}) cannot exceed "
                f"TRAINING_MAX_VRAM_MB_LIMIT ({self.training_max_vram_mb_limit})."
            )
        return self

    @property
    def database_url(self) -> str:
        if self.database_url_override:
            return self.database_url_override
        pwd = self.postgres_password.get_secret_value()
        return (
            f"postgresql+asyncpg://{self.postgres_user}:{pwd}"
            f"@{self.postgres_host}:{self.postgres_port}/{self.postgres_db}"
        )

    @property
    def cors_origin_list(self) -> list[str]:
        return [o.strip() for o in self.cors_origins.split(",") if o.strip()]

    @property
    def mfa_required_role_set(self) -> frozenset[str]:
        return frozenset(r.strip() for r in self.mfa_required_roles.split(",") if r.strip())


# Secret values that appear in the sample files in the repo and in code defaults.
# In production mode, startup is refused with any of these. The old default of the
# admin password (admin12345) stays here; the office machines' shared password
# (the seed_admin_password default) is deliberately not listed: Spark starts with it.
KNOWN_DEFAULT_SECRETS = frozenset(
    {
        "",
        "dev-only-insecure-secret-key-change-me",
        "change-me-please-generate-a-32-byte-hex-secret",
        "admin12345",
        "researcher12345",
        "viewer12345",
        "mtp",
        "mtp-minio",
        "change-me-postgres",
        "change-me-minio",
    }
)


@lru_cache
def get_settings() -> Settings:
    return Settings()


settings = get_settings()
