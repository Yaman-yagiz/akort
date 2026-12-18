"""Per-job restricted S3 credentials (MinIO STS AssumeRole + session policy).

Training, evaluation, export and RAG containers (and local-process processes
on the host) used to access MinIO with the ROOT credentials: a single job could
read and delete the datasets, weights and exports of all projects.

Now the worker calls MinIO STS `AssumeRole` with the root credentials for each
job and adds a SESSION POLICY to the request. MinIO makes the permissions of the
temporary credentials the INTERSECTION of root's permissions and the session
policy: the job can only reach the prefixes in the policy. Tested on live MinIO
(RELEASE.2024-12-18 and the compose file's pgsty 2026-08-04 image): writing,
reading and listing the allowed prefix work; writing to another run, listing
the whole bucket, another bucket, and deleting objects and buckets give
AccessDenied. MinIO limits: policy at most 2048 characters, duration at most
365 days.

Where each job type ACTUALLY reaches (derived from the code; the policy tests
lock this list, see tests/test_scoped_credentials.py):

training (workers/runner.py, training/<template>/train.py, training/common/*):
  writes       artifacts/runs/<run>/            checkpoint, sample generation, log, final
  reads        artifacts/<resume checkpoint>/   resume_from_checkpoint
  reads        artifacts/<initial checkpoint>/  init_from_model_version
  reads+writes cache/audio-features/<content hash>/  audio feature cache
               (only templates that use FeatureCache)
  Dataset files are COPIED into the job directory by the worker; the container
  never accesses the `datasets` bucket.

evaluation (workers/evaluation_runner.py, training/evaluation/evaluate.py):
  writes       artifacts/evaluations/<evaluation>/  predictions, judge, log
  reads        artifacts/<checkpoint>/              measured weights

export (workers/export_runner.py, training/export/*):
  writes       exports/exports/<version>/<target>/<job>/  outputs
  reads        artifacts/<checkpoint>/                    source weights
  reads        exports/<source export>/                   HF Hub (merged/gguf source)

RAG (workers/rag_runner.py, training/rag_index/embed.py):
  writes       artifacts/rag/<job>/  log rotation
  The worker downloads the model version weights; the container does not read them.

MLflow: the container only writes metrics and parameters (REST; the MLflow
server uses its own credentials). Because the experiments' artifact location is
`s3://artifacts/mlflow/`, the client would write DIRECTLY to S3 if it uploaded
an artifact - `--serve-artifacts` only proxies the `mlflow-artifacts:/` root.
The training scripts upload no artifacts and use `report_to=[]`; that is why
the policy does NOT INCLUDE the MLflow prefix.
"""

from __future__ import annotations

import json
import re
import uuid
from dataclasses import dataclass
from datetime import datetime
from typing import Any, Literal

from app.compute.base import S3Credentials
from app.core.config import settings
from app.core.logging import get_logger

log = get_logger(__name__)

# MinIO AssumeRole (local user) does not use the role ARN for authorization; the
# value shows in the records where the job came from.
ROLE_ARN = "arn:minio:iam:::role/akort-run"
# Session policy limit of MinIO (and AWS).
MAX_POLICY_CHARS = 2048
MIN_DURATION_SECONDS = 900
MAX_DURATION_SECONDS = 365 * 24 * 3600

# Temporary credentials are only for providers that start a REAL process.
# `mock` replays recorded events with the worker's own credentials.
CREDENTIALED_PROVIDERS = frozenset({"local-docker", "local-process"})

# Templates that use `FeatureCache` (training/common/audio.py) and the cache root.
AUDIO_CACHE_TEMPLATES = frozenset({"asr-whisper-lora", "audio-classification"})
AUDIO_CACHE_ROOT = "audio-features"

READ_ACTIONS = ["s3:GetObject"]
# Multipart upload (s3transfer) counts as PutObject; aborting an unfinished upload
# and listing parts are separate actions. There is NO delete.
WRITE_ACTIONS = ["s3:PutObject", "s3:AbortMultipartUpload", "s3:ListMultipartUploadParts"]

JobKind = Literal["training", "evaluation", "export", "rag-index", "inference"]
Access = Literal["read", "write", "readwrite"]

_BUCKET_PATTERN = re.compile(r"^[a-z0-9][a-z0-9.-]{1,61}[a-z0-9]$")
# In the policy language `*` and `?` are wildcards and `${...}` is a variable: having
# them in a prefix silently WIDENS the permission.
_UNSAFE_PREFIX_CHARS = re.compile(r"[*?$\\\x00-\x1f\x7f]")
_SESSION_NAME_CHARS = re.compile(r"[^\w+=,.@-]")


class ScopedCredentialsError(RuntimeError):
    """Could not issue restricted S3 credentials for the job. Job is NOT started (safe side)."""


@dataclass(frozen=True, slots=True)
class CheckpointRef:
    """A checkpoint to read: object prefix and the run it BELONGS to."""

    prefix: str
    run_id: uuid.UUID | str


@dataclass(frozen=True, slots=True)
class Grant:
    """Permission granted on a single prefix in a bucket."""

    bucket: str
    prefix: str
    access: Access
    # The prefix MUST be under this root. Checkpoint prefixes come from events
    # reported by the container (services/events.py); a prefix pointing outside
    # its own run would grant read access to another project's weights
    # (confused deputy).
    within: str | None = None


@dataclass(frozen=True, slots=True)
class S3Scope:
    kind: JobKind
    job_id: str
    grants: tuple[Grant, ...]


# --- Scope by job type -----------------------------------------------------


def _checkpoint_grant(ref: CheckpointRef) -> Grant:
    return Grant(settings.s3_bucket_artifacts, ref.prefix, "read", within=f"runs/{ref.run_id}/")


def training_scope(
    run_id: uuid.UUID | str,
    *,
    template_key: str,
    resume: CheckpointRef | None = None,
    init_from: CheckpointRef | None = None,
    dataset_content_hash: str | None = None,
) -> S3Scope:
    """Training container: writes to its own run, reads the resume/initial weights."""
    grants = [Grant(settings.s3_bucket_artifacts, f"runs/{run_id}", "write")]
    for ref in (resume, init_from):
        if ref is not None:
            grants.append(_checkpoint_grant(ref))
    # Without a content hash the script uses `audio-features/unknown/`: that is the
    # shared prefix of ALL datasets without a hash. No permission is given; cache
    # errors are swallowed in the script and features are computed locally.
    if template_key in AUDIO_CACHE_TEMPLATES and dataset_content_hash:
        grants.append(
            Grant(
                settings.s3_bucket_cache,
                f"{AUDIO_CACHE_ROOT}/{dataset_content_hash}",
                "readwrite",
            )
        )
    return S3Scope("training", str(run_id), tuple(grants))


def evaluation_scope(eval_run_id: uuid.UUID | str, *, checkpoint: CheckpointRef | None) -> S3Scope:
    """Evaluation container: writes its predictions, reads the measured weights."""
    grants = [Grant(settings.s3_bucket_artifacts, f"evaluations/{eval_run_id}", "write")]
    if checkpoint is not None:
        grants.append(_checkpoint_grant(checkpoint))
    return S3Scope("evaluation", str(eval_run_id), tuple(grants))


def export_scope(
    export_id: uuid.UUID | str,
    *,
    output_prefix: str,
    checkpoint: CheckpointRef | None,
    source_prefix: str | None = None,
) -> S3Scope:
    """Export container: writes to its own output prefix, reads the source weights."""
    grants = [Grant(settings.s3_bucket_exports, output_prefix, "write")]
    if checkpoint is not None:
        grants.append(_checkpoint_grant(checkpoint))
    if source_prefix:
        # HF Hub publish (merged/gguf): the output of an export completed earlier.
        # The prefix is built in the backend from the database.
        grants.append(Grant(settings.s3_bucket_exports, source_prefix, "read", within="exports/"))
    return S3Scope("export", str(export_id), tuple(grants))


def inference_scope(
    session_id: uuid.UUID | str,
    *,
    checkpoint: CheckpointRef | None,
    merged_prefix: str | None = None,
) -> S3Scope:
    """Inference session: reads the served weights; writes only logs to its own prefix.

    The weights are either the version's checkpoint or the directory of the
    merged export (`merged_prefix`, in the exports bucket). The prefix is built
    in the backend from the database.
    """
    grants = [Grant(settings.s3_bucket_artifacts, f"inference/{session_id}", "write")]
    if checkpoint is not None:
        grants.append(_checkpoint_grant(checkpoint))
    if merged_prefix:
        grants.append(Grant(settings.s3_bucket_exports, merged_prefix, "read", within="exports/"))
    return S3Scope("inference", str(session_id), tuple(grants))


def rag_scope(job_id: uuid.UUID | str) -> S3Scope:
    """RAG embedding/reranking container: log rotation only."""
    return S3Scope(
        "rag-index", str(job_id), (Grant(settings.s3_bucket_artifacts, f"rag/{job_id}", "write"),)
    )


# --- Policy ------------------------------------------------------------------


def _checked_prefix(grant: Grant) -> str:
    """Normalizes the prefix to the `a/b/` form; rejects a prefix that could widen access."""
    if not _BUCKET_PATTERN.match(grant.bucket or ""):
        raise ScopedCredentialsError(f"Invalid bucket name: {grant.bucket!r}")
    raw = str(grant.prefix or "")
    if _UNSAFE_PREFIX_CHARS.search(raw):
        raise ScopedCredentialsError(
            f"Unsafe S3 prefix rejected ({grant.bucket}/{raw!r}): it contains a wildcard "
            "or a policy variable."
        )
    parts = raw.strip("/").split("/")
    if not raw.strip("/") or any(part in {"", ".", ".."} for part in parts):
        raise ScopedCredentialsError(
            f"Unsafe S3 prefix rejected ({grant.bucket}/{raw!r}): it contains an empty "
            "or relative path segment."
        )
    prefix = "/".join(parts) + "/"
    if grant.within is not None and not prefix.startswith(grant.within):
        raise ScopedCredentialsError(
            f"S3 prefix is outside the expected root ({grant.bucket}/{prefix}, expected "
            f"{grant.within}); no access is granted to another run's data."
        )
    return prefix


def _unique(values: list[str]) -> list[str]:
    return list(dict.fromkeys(values))


def build_policy(scope: S3Scope) -> dict[str, Any]:
    """Session policy of the scope. An empty policy is NEVER produced.

    Temporary credentials without a session policy (or with an empty one)
    inherit ALL permissions of the parent credentials; for credentials taken
    from root that means root.
    """
    reads: list[str] = []
    writes: list[str] = []
    listable: dict[str, list[str]] = {}
    for grant in scope.grants:
        prefix = _checked_prefix(grant)
        arn = f"arn:aws:s3:::{grant.bucket}/{prefix}*"
        if grant.access in ("read", "readwrite"):
            reads.append(arn)
            # The `prefix/*` wildcard also covers the empty string: `prefix/` can be listed.
            # Listing without the trailing `/` is REJECTED; otherwise a `step-1`
            # request would also return the keys of `step-10`.
            listable.setdefault(grant.bucket, []).append(f"{prefix}*")
        if grant.access in ("write", "readwrite"):
            writes.append(arn)
    if not writes and not reads:
        raise ScopedCredentialsError(
            f"The S3 scope of the {scope.kind} job is empty; no credentials are issued."
        )

    statements: list[dict[str, Any]] = []
    if reads:
        statements.append({"Effect": "Allow", "Action": READ_ACTIONS, "Resource": _unique(reads)})
    if writes:
        statements.append({"Effect": "Allow", "Action": WRITE_ACTIONS, "Resource": _unique(writes)})
    for bucket in sorted(listable):
        statements.append(
            {
                "Effect": "Allow",
                "Action": ["s3:ListBucket"],
                "Resource": [f"arn:aws:s3:::{bucket}"],
                "Condition": {"StringLike": {"s3:prefix": _unique(listable[bucket])}},
            }
        )
    return {"Version": "2012-10-17", "Statement": statements}


def policy_json(scope: S3Scope) -> str:
    text = json.dumps(build_policy(scope), separators=(",", ":"))
    if len(text) > MAX_POLICY_CHARS:
        raise ScopedCredentialsError(
            f"The S3 session policy of the {scope.kind} job is {len(text)} characters; "
            f"MinIO accepts at most {MAX_POLICY_CHARS}."
        )
    return text


def duration_seconds(kind: str | None = None) -> int:
    """Lifetime of the credentials. Training jobs use a separate, longer setting:
    running credentials are not renewed; if they expired, a long training could
    not upload its last checkpoint."""
    hours = (
        settings.scoped_credentials_training_ttl_hours
        if kind == "training"
        else settings.scoped_credentials_ttl_hours
    )
    requested = int(hours) * 3600
    return max(MIN_DURATION_SECONDS, min(requested, MAX_DURATION_SECONDS))


def session_name(scope: S3Scope) -> str:
    return _SESSION_NAME_CHARS.sub("-", f"akort-{scope.kind}-{scope.job_id}")[:64]


# --- Mode and credentials ------------------------------------------------------

_root_warned = False


def warn_root_mode() -> None:
    """`S3_CREDENTIAL_MODE=root` is an explicit choice; a warning is logged ONCE per process."""
    global _root_warned
    if _root_warned:
        return
    _root_warned = True
    log.warning(
        "scoped_credentials.root_mode",
        detail=(
            "S3_CREDENTIAL_MODE=root: job containers get the MinIO ROOT credentials; a "
            "single job can read and delete the data of every project. Recommended: scoped."
        ),
    )


def wanted(provider_kind: str | None) -> bool:
    """Whether temporary credentials are obtained for this provider's job."""
    if provider_kind not in CREDENTIALED_PROVIDERS:
        return False
    if settings.s3_credential_mode == "root":
        warn_root_mode()
        return False
    return True


def process_environment(credentials: S3Credentials | None) -> dict[str, str]:
    """AWS variables the provider passes to the job process.

    In `scoped` mode temporary credentials are REQUIRED: a spec without
    credentials (e.g. a hand-built RunSpec) does NOT silently fall back to the
    root credentials; it is rejected.
    """
    if credentials is not None:
        return credentials.environment()
    if settings.s3_credential_mode == "root":
        warn_root_mode()
        return {
            "AWS_ACCESS_KEY_ID": settings.minio_root_user,
            "AWS_SECRET_ACCESS_KEY": settings.minio_root_password.get_secret_value(),
        }
    raise ScopedCredentialsError(
        "The job was given no temporary S3 credentials (S3_CREDENTIAL_MODE=scoped). For "
        "security the job was NOT STARTED with the MinIO root credentials."
    )


def _failure_reason(exc: BaseException) -> str:
    response = getattr(exc, "response", None)
    if isinstance(response, dict):
        error = response.get("Error") or {}
        code = error.get("Code") or type(exc).__name__
        message = error.get("Message") or ""
        return f"{code}: {message}".strip().rstrip(":")
    return f"{type(exc).__name__}: {exc}"


async def _assume_role(policy: str, *, name: str, seconds: int) -> dict[str, Any]:
    import aioboto3
    from botocore.config import Config

    session = aioboto3.Session(
        aws_access_key_id=settings.minio_root_user,
        aws_secret_access_key=settings.minio_root_password.get_secret_value(),
        region_name=settings.s3_region,
    )
    config = Config(
        connect_timeout=5, read_timeout=20, retries={"max_attempts": 3, "mode": "standard"}
    )
    async with session.client("sts", endpoint_url=settings.s3_endpoint, config=config) as sts:
        response: dict[str, Any] = await sts.assume_role(
            RoleArn=ROLE_ARN,
            RoleSessionName=name,
            Policy=policy,
            DurationSeconds=seconds,
        )
        return response


async def issue(scope: S3Scope) -> S3Credentials:
    """Temporary credentials restricted to the scope; `ScopedCredentialsError` on failure.

    The error message is shown to the user: it gives the reason and the fix and
    contains no secrets.
    """
    policy = policy_json(scope)
    seconds = duration_seconds(scope.kind)
    try:
        response = await _assume_role(policy, name=session_name(scope), seconds=seconds)
    except Exception as exc:
        raise ScopedCredentialsError(
            f"Could not obtain restricted S3 credentials for the job (MinIO STS AssumeRole, "
            f"{settings.s3_endpoint}): {_failure_reason(exc)[:300]}. For security the job "
            "was NOT STARTED with the MinIO root credentials. Check that MinIO is reachable "
            "and supports STS; if the old behaviour is wanted on purpose, set "
            "S3_CREDENTIAL_MODE=root."
        ) from exc
    raw = response.get("Credentials") or {}
    expiration = raw.get("Expiration")
    try:
        credentials = S3Credentials(
            access_key_id=str(raw["AccessKeyId"]),
            secret_access_key=str(raw["SecretAccessKey"]),
            session_token=str(raw["SessionToken"]),
            expires_at=expiration if isinstance(expiration, datetime) else None,
        )
    except KeyError as exc:
        raise ScopedCredentialsError(
            f"The MinIO STS response is incomplete ({exc.args[0]}); the job was not started."
        ) from exc
    log.info(
        "scoped_credentials.issued",
        kind=scope.kind,
        job_id=scope.job_id,
        prefixes=[f"{g.bucket}/{_checked_prefix(g)}:{g.access}" for g in scope.grants],
        duration_seconds=seconds,
        policy_chars=len(policy),
    )
    return credentials
