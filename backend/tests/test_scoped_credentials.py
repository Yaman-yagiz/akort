"""Restricted per-job S3 credentials (services/scoped_credentials.py).

Previously every job container got the MinIO ROOT credentials: a single training
container could read and delete the datasets and weights of all projects.

These tests lock three things:

1. Policy: each job kind gets rights ONLY to prefixes derived from code
   (the expected Resource lists are written out below). Wildcards, an empty prefix,
   another run's checkpoint and an empty policy are rejected.
2. Enforcement: on a real MinIO (testcontainers) the temporary credentials
   write/read the allowed prefix; they get AccessDenied for another run, the whole
   bucket, another bucket and deletion. The S3 client of the training scripts
   (training/common/reporter.py) reads the session token from the environment.
3. Flow and secrecy: the runner hands the credentials to the container but does NOT
   WRITE them to config.json, the API response, events, logs or the repro bundle. If
   STS fails, the job is not started and becomes `failed / infrastructure`.
"""

from __future__ import annotations

import json
import sys
import uuid
from pathlib import Path
from typing import Any

import pytest
from app.compute.base import RunSpec, S3Credentials
from app.core.config import settings
from app.services import scoped_credentials as sc

from .conftest import requires_docker

TRAINING_ROOT = Path(__file__).resolve().parents[2] / "training"

WRITE = ["s3:PutObject", "s3:AbortMultipartUpload", "s3:ListMultipartUploadParts"]


def _statements(policy: dict[str, Any], action: str) -> list[dict[str, Any]]:
    return [s for s in policy["Statement"] if action in s["Action"]]


def _resources(policy: dict[str, Any], action: str) -> list[str]:
    return [r for s in _statements(policy, action) for r in s["Resource"]]


def _listable(policy: dict[str, Any]) -> dict[str, list[str]]:
    out: dict[str, list[str]] = {}
    for statement in _statements(policy, "s3:ListBucket"):
        (bucket,) = statement["Resource"]
        out[bucket.removeprefix("arn:aws:s3:::")] = statement["Condition"]["StringLike"][
            "s3:prefix"
        ]
    return out


def _assert_invariants(policy: dict[str, Any]) -> None:
    """In every policy: only allowed actions, no wildcard root, no delete."""
    allowed = {"s3:GetObject", "s3:ListBucket", *WRITE}
    for statement in policy["Statement"]:
        assert statement["Effect"] == "Allow"
        assert set(statement["Action"]) <= allowed, statement["Action"]
        for resource in statement["Resource"]:
            assert resource.startswith("arn:aws:s3:::")
            body = resource.removeprefix("arn:aws:s3:::")
            if statement["Action"] == ["s3:ListBucket"]:
                assert "/" not in body and "*" not in body
            else:
                bucket, _, prefix = body.partition("/")
                assert bucket != settings.s3_bucket_datasets, (
                    "the container does not reach datasets"
                )
                assert prefix.endswith("/*") and len(prefix) > 2, resource
                assert "*" not in prefix[:-1], resource
    assert len(json.dumps(policy, separators=(",", ":"))) <= sc.MAX_POLICY_CHARS


# --- 1. Policy: expected Resource lists by job kind -------------------------


def test_training_policy_is_the_run_plus_what_it_reads() -> None:
    run, old, source = uuid.uuid4(), uuid.uuid4(), uuid.uuid4()
    content_hash = "ab" * 32
    scope = sc.training_scope(
        run,
        template_key="asr-whisper-lora",
        resume=sc.CheckpointRef(f"runs/{old}/checkpoints/step-10", old),
        init_from=sc.CheckpointRef(f"/runs/{source}/checkpoints/step-5/", source),
        dataset_content_hash=content_hash,
    )
    policy = sc.build_policy(scope)
    _assert_invariants(policy)
    assert _resources(policy, "s3:PutObject") == [
        f"arn:aws:s3:::artifacts/runs/{run}/*",
        f"arn:aws:s3:::cache/audio-features/{content_hash}/*",
    ]
    assert _statements(policy, "s3:PutObject")[0]["Action"] == WRITE
    assert _resources(policy, "s3:GetObject") == [
        f"arn:aws:s3:::artifacts/runs/{old}/checkpoints/step-10/*",
        f"arn:aws:s3:::artifacts/runs/{source}/checkpoints/step-5/*",
        f"arn:aws:s3:::cache/audio-features/{content_hash}/*",
    ]
    assert _listable(policy) == {
        "artifacts": [
            f"runs/{old}/checkpoints/step-10/*",
            f"runs/{source}/checkpoints/step-5/*",
        ],
        "cache": [f"audio-features/{content_hash}/*"],
    }


def test_a_plain_training_run_only_writes_its_own_prefix() -> None:
    run = uuid.uuid4()
    policy = sc.build_policy(
        sc.training_scope(run, template_key="llm-sft-lora", dataset_content_hash="cd" * 32)
    )
    _assert_invariants(policy)
    assert _resources(policy, "s3:PutObject") == [f"arn:aws:s3:::artifacts/runs/{run}/*"]
    # The audio cache is given only to templates that use FeatureCache; no read.
    assert _resources(policy, "s3:GetObject") == []
    assert _listable(policy) == {}


def test_audio_cache_without_a_content_hash_is_not_granted() -> None:
    """A script without a hash uses `audio-features/unknown/`: this is a shared prefix."""
    policy = sc.build_policy(sc.training_scope(uuid.uuid4(), template_key="audio-classification"))
    assert not any("cache" in r for r in _resources(policy, "s3:PutObject"))


def test_evaluation_policy() -> None:
    eval_id, run = uuid.uuid4(), uuid.uuid4()
    policy = sc.build_policy(
        sc.evaluation_scope(
            eval_id, checkpoint=sc.CheckpointRef(f"runs/{run}/checkpoints/step-100", run)
        )
    )
    _assert_invariants(policy)
    assert _resources(policy, "s3:PutObject") == [f"arn:aws:s3:::artifacts/evaluations/{eval_id}/*"]
    assert _resources(policy, "s3:GetObject") == [
        f"arn:aws:s3:::artifacts/runs/{run}/checkpoints/step-100/*"
    ]
    assert _listable(policy) == {"artifacts": [f"runs/{run}/checkpoints/step-100/*"]}


def test_evaluation_of_a_base_model_reads_nothing() -> None:
    eval_id = uuid.uuid4()
    policy = sc.build_policy(sc.evaluation_scope(eval_id, checkpoint=None))
    assert _resources(policy, "s3:GetObject") == []
    assert _resources(policy, "s3:PutObject") == [f"arn:aws:s3:::artifacts/evaluations/{eval_id}/*"]


def test_export_policy_including_hub_source() -> None:
    version, export_id, run, previous = (uuid.uuid4() for _ in range(4))
    scope = sc.export_scope(
        export_id,
        output_prefix=f"exports/{version}/huggingface-hub/{export_id}",
        checkpoint=sc.CheckpointRef(f"runs/{run}/checkpoints/step-3", run),
        source_prefix=f"exports/{version}/merged-safetensors/{previous}",
    )
    policy = sc.build_policy(scope)
    _assert_invariants(policy)
    assert _resources(policy, "s3:PutObject") == [
        f"arn:aws:s3:::exports/exports/{version}/huggingface-hub/{export_id}/*"
    ]
    assert _resources(policy, "s3:GetObject") == [
        f"arn:aws:s3:::artifacts/runs/{run}/checkpoints/step-3/*",
        f"arn:aws:s3:::exports/exports/{version}/merged-safetensors/{previous}/*",
    ]
    assert _listable(policy) == {
        "artifacts": [f"runs/{run}/checkpoints/step-3/*"],
        "exports": [f"exports/{version}/merged-safetensors/{previous}/*"],
    }


def test_the_export_runner_builds_its_scope_from_the_container_spec() -> None:
    """The scope is built from the SAME dict that goes to config.json; they cannot drift."""
    from app.workers.export_runner import export_s3_scope

    version, export_id, run = uuid.uuid4(), uuid.uuid4(), uuid.uuid4()
    spec = {
        "checkpoint": {"s3_prefix": f"runs/{run}/checkpoints/step-7", "step": 7},
        "source_run_id": str(run),
        "output_prefix": f"exports/{version}/adapter-only/{export_id}",
    }
    policy = sc.build_policy(export_s3_scope(export_id, spec))
    assert _resources(policy, "s3:PutObject") == [f"arn:aws:s3:::exports/{spec['output_prefix']}/*"]
    assert _resources(policy, "s3:GetObject") == [
        f"arn:aws:s3:::artifacts/runs/{run}/checkpoints/step-7/*"
    ]


def test_rag_policy_is_only_its_log_prefix() -> None:
    job = uuid.uuid4()
    policy = sc.build_policy(sc.rag_scope(job))
    _assert_invariants(policy)
    assert policy["Statement"] == [
        {"Effect": "Allow", "Action": WRITE, "Resource": [f"arn:aws:s3:::artifacts/rag/{job}/*"]}
    ]


def test_the_audio_cache_grant_matches_the_scripts_that_use_it() -> None:
    """The audio cache permission must be the SAME set as the templates that use FeatureCache.

    If a new template starts using FeatureCache and is not added here, the cache
    is silently disabled (the error is swallowed); the reverse is an unneeded permission.
    """
    from app.compute.local_process import _TEMPLATE_DIRECTORIES

    users = {
        key
        for key, directory in _TEMPLATE_DIRECTORIES.items()
        for script in (TRAINING_ROOT / directory).glob("*.py")
        if "FeatureCache(" in script.read_text(encoding="utf-8")
    }
    assert users == set(sc.AUDIO_CACHE_TEMPLATES)


def test_no_training_code_uploads_mlflow_artifacts() -> None:
    """The policy does not include the MLflow artifact prefix: since the experiments'
    artifact location is `s3://artifacts/mlflow/`, the client would write to S3 DIRECTLY."""
    offenders = [
        str(path.relative_to(TRAINING_ROOT))
        for path in TRAINING_ROOT.rglob("*.py")
        if ".venv" not in path.parts
        and any(
            marker in path.read_text(encoding="utf-8")
            for marker in ("log_artifact(", "log_artifacts(", "log_model(")
        )
    ]
    assert offenders == []


def test_the_worst_case_policies_fit_minio_limit() -> None:
    """MinIO rejects a session policy longer than 2048 characters (tried live)."""
    run, old, source = uuid.uuid4(), uuid.uuid4(), uuid.uuid4()
    training = sc.training_scope(
        run,
        template_key="asr-whisper-lora",
        resume=sc.CheckpointRef(f"runs/{old}/checkpoints/step-999999999", old),
        init_from=sc.CheckpointRef(f"runs/{source}/checkpoints/step-999999999", source),
        dataset_content_hash="f" * 64,
    )
    version, export_id, previous = uuid.uuid4(), uuid.uuid4(), uuid.uuid4()
    export = sc.export_scope(
        export_id,
        output_prefix=f"exports/{version}/huggingface-hub/{export_id}",
        checkpoint=sc.CheckpointRef(f"runs/{run}/checkpoints/step-999999999", run),
        source_prefix=f"exports/{version}/merged-safetensors/{previous}",
    )
    for scope in (training, export):
        assert len(sc.policy_json(scope)) < 1800, scope.kind


@pytest.mark.parametrize(
    "prefix",
    [
        "runs/*",
        "runs/x?/y",
        "runs/${aws:username}/x",
        "",
        "/",
        "runs/../../datasets",
        "runs//x",
        "runs/x\n/y",
    ],
)
def test_prefixes_that_would_widen_the_grant_are_refused(prefix: str) -> None:
    scope = sc.S3Scope("training", "x", (sc.Grant("artifacts", prefix, "write"),))
    with pytest.raises(sc.ScopedCredentialsError):
        sc.build_policy(scope)


def test_a_checkpoint_outside_its_own_run_is_refused() -> None:
    """The checkpoint prefix comes from the event the container reports.

    A prefix pointing outside its own run (another project's weights)
    must not turn into read access.
    """
    run, other = uuid.uuid4(), uuid.uuid4()
    scope = sc.evaluation_scope(
        uuid.uuid4(), checkpoint=sc.CheckpointRef(f"runs/{other}/checkpoints/step-1", run)
    )
    with pytest.raises(sc.ScopedCredentialsError, match="outside the expected root"):
        sc.build_policy(scope)


def test_an_empty_policy_is_never_sent() -> None:
    """Temporary credentials without a policy inherit ALL rights of the parent (root)."""
    with pytest.raises(sc.ScopedCredentialsError, match="empty"):
        sc.build_policy(sc.S3Scope("training", "x", ()))


def test_duration_follows_the_setting_within_minio_limits(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(settings, "scoped_credentials_ttl_hours", 72)
    assert sc.duration_seconds() == 72 * 3600
    monkeypatch.setattr(settings, "scoped_credentials_ttl_hours", 100_000)
    assert sc.duration_seconds() == sc.MAX_DURATION_SECONDS
    assert settings.model_fields["scoped_credentials_ttl_hours"].default == 72
    assert settings.model_fields["s3_credential_mode"].default == "scoped"


def test_training_jobs_get_their_own_longer_lifetime(monkeypatch: pytest.MonkeyPatch) -> None:
    """The credentials are not renewed; a long training must still upload its last checkpoint."""
    monkeypatch.setattr(settings, "scoped_credentials_ttl_hours", 72)
    monkeypatch.setattr(settings, "scoped_credentials_training_ttl_hours", 168)
    assert sc.duration_seconds("training") == 168 * 3600
    assert sc.duration_seconds("evaluation") == 72 * 3600
    assert sc.duration_seconds("export") == 72 * 3600
    assert settings.model_fields["scoped_credentials_training_ttl_hours"].default == 168


def test_session_names_are_valid_for_sts() -> None:
    for kind in ("training", "evaluation", "export", "rag-index"):
        name = sc.session_name(sc.S3Scope(kind, str(uuid.uuid4()), ()))  # type: ignore[arg-type]
        assert 2 <= len(name) <= 64
        assert all(c.isalnum() or c in "_+=,.@-" for c in name)


# --- Mode and provider environment --------------------------------------------


def test_only_real_providers_in_scoped_mode_want_credentials(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(settings, "s3_credential_mode", "scoped")
    assert sc.wanted("local-docker") and sc.wanted("local-process")
    assert not sc.wanted("mock") and not sc.wanted(None) and not sc.wanted("fake")
    monkeypatch.setattr(settings, "s3_credential_mode", "root")
    assert not sc.wanted("local-docker")


def test_root_mode_is_explicit_and_warns_once(monkeypatch: pytest.MonkeyPatch) -> None:
    warnings: list[str] = []
    monkeypatch.setattr(sc, "_root_warned", False)
    monkeypatch.setattr(sc.log, "warning", lambda event, **_: warnings.append(event))
    monkeypatch.setattr(settings, "s3_credential_mode", "root")
    env = sc.process_environment(None)
    sc.process_environment(None)
    sc.wanted("local-docker")
    assert env["AWS_ACCESS_KEY_ID"] == settings.minio_root_user
    assert "AWS_SESSION_TOKEN" not in env
    assert warnings == ["scoped_credentials.root_mode"]


def test_scoped_mode_never_falls_back_to_root(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(settings, "s3_credential_mode", "scoped")
    with pytest.raises(sc.ScopedCredentialsError, match="root"):
        sc.process_environment(None)
    credentials = S3Credentials("AK", "SK-degeri", "TOKEN-degeri")
    assert sc.process_environment(credentials) == {
        "AWS_ACCESS_KEY_ID": "AK",
        "AWS_SECRET_ACCESS_KEY": "SK-degeri",
        "AWS_SESSION_TOKEN": "TOKEN-degeri",
    }


def test_credentials_never_appear_in_a_repr() -> None:
    credentials = S3Credentials("GIZLIANAHTAR", "gizli-sir-789", "gizli-oturum-012")
    spec = RunSpec(
        job_id=uuid.uuid4(),
        run_id=uuid.uuid4(),
        template_key="llm-sft-lora",
        image_ref="x",
        entrypoint="python -u /app/train.py",
        config={},
        workspace_path="/tmp/x",  # noqa: S108 - repr only
        job_token="t",
        s3_credentials=credentials,
    )
    for text in (repr(credentials), repr(spec), str(spec)):
        for secret in ("GIZLIANAHTAR", "gizli-sir-789", "gizli-oturum-012"):
            assert secret not in text


async def test_sts_failure_is_a_clear_error_without_secrets(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from botocore.exceptions import EndpointConnectionError

    async def unreachable(*_: Any, **__: Any) -> Any:
        raise EndpointConnectionError(endpoint_url="http://minio:9000")

    monkeypatch.setattr(sc, "_assume_role", unreachable)
    with pytest.raises(sc.ScopedCredentialsError) as caught:
        await sc.issue(sc.rag_scope(uuid.uuid4()))
    message = str(caught.value)
    assert "Could not obtain restricted S3 credentials" in message
    assert "NOT STARTED with the MinIO root credentials" in message
    assert "S3_CREDENTIAL_MODE=root" in message
    assert settings.minio_root_password.get_secret_value() not in message


# --- 2. Enforcement: real MinIO -----------------------------------------------


def _client(credentials: S3Credentials | None = None) -> Any:
    import boto3
    from botocore.config import Config

    keys: dict[str, Any]
    if credentials is None:
        keys = {
            "aws_access_key_id": settings.minio_root_user,
            "aws_secret_access_key": settings.minio_root_password.get_secret_value(),
        }
    else:
        keys = {
            "aws_access_key_id": credentials.access_key_id,
            "aws_secret_access_key": credentials.secret_access_key,
            "aws_session_token": credentials.session_token,
        }
    return boto3.client(
        "s3",
        endpoint_url=settings.s3_endpoint,
        region_name=settings.s3_region,
        config=Config(signature_version="s3v4", s3={"addressing_style": "path"}),
        **keys,
    )


def _allowed(fn: Any) -> bool:
    from botocore.exceptions import ClientError

    try:
        fn()
    except ClientError as exc:
        code = exc.response["Error"]["Code"]
        assert code in {"AccessDenied", "403"}, code
        return False
    return True


@pytest.mark.integration
@requires_docker
async def test_minio_enforces_the_training_scope() -> None:
    artifacts, cache, datasets = (
        settings.s3_bucket_artifacts,
        settings.s3_bucket_cache,
        settings.s3_bucket_datasets,
    )
    run, old, stranger = uuid.uuid4(), uuid.uuid4(), uuid.uuid4()
    content_hash = uuid.uuid4().hex * 2
    root = _client()
    seeded = {
        (artifacts, f"runs/{old}/checkpoints/step-10/adapter.bin"),
        (artifacts, f"runs/{stranger}/checkpoints/step-1/adapter.bin"),
        (datasets, f"projects/{stranger}/rows.jsonl"),
    }
    for bucket, key in seeded:
        root.put_object(Bucket=bucket, Key=key, Body=b"x")

    credentials = await sc.issue(
        sc.training_scope(
            run,
            template_key="asr-whisper-lora",
            resume=sc.CheckpointRef(f"runs/{old}/checkpoints/step-10", old),
            dataset_content_hash=content_hash,
        )
    )
    assert credentials.access_key_id != settings.minio_root_user
    assert credentials.session_token
    job = _client(credentials)
    own = f"runs/{run}/checkpoints/step-1/adapter.bin"
    feature = f"audio-features/{content_hash}/a.npy"
    try:
        assert _allowed(lambda: job.put_object(Bucket=artifacts, Key=own, Body=b"1"))
        assert _allowed(lambda: job.put_object(Bucket=cache, Key=feature, Body=b"1"))
        assert _allowed(lambda: job.get_object(Bucket=cache, Key=feature))
        assert _allowed(
            lambda: job.get_object(
                Bucket=artifacts, Key=f"runs/{old}/checkpoints/step-10/adapter.bin"
            )
        )
        assert _allowed(
            lambda: job.list_objects_v2(Bucket=artifacts, Prefix=f"runs/{old}/checkpoints/step-10/")
        )
        # Another run, the whole bucket, another bucket, delete, bucket management: DENIED.
        denied = {
            "writing to another run": lambda: job.put_object(
                Bucket=artifacts, Key=f"runs/{stranger}/x", Body=b"1"
            ),
            "reading another run": lambda: job.get_object(
                Bucket=artifacts, Key=f"runs/{stranger}/checkpoints/step-1/adapter.bin"
            ),
            "listing the bucket": lambda: job.list_objects_v2(Bucket=artifacts),
            "listing runs/": lambda: job.list_objects_v2(Bucket=artifacts, Prefix="runs/"),
            "listing without the trailing /": lambda: job.list_objects_v2(
                Bucket=artifacts, Prefix=f"runs/{old}/checkpoints/step-1"
            ),
            "reading a dataset": lambda: job.get_object(
                Bucket=datasets, Key=f"projects/{stranger}/rows.jsonl"
            ),
            "deleting its own object": lambda: job.delete_object(Bucket=artifacts, Key=own),
            "another audio cache": lambda: job.put_object(
                Bucket=cache, Key="audio-features/baska/a.npy", Body=b"1"
            ),
            "exports bucket": lambda: job.put_object(
                Bucket=settings.s3_bucket_exports, Key="x", Body=b"1"
            ),
            "deleting a bucket": lambda: job.delete_bucket(Bucket=cache),
            "listing the buckets": lambda: job.list_buckets(),
        }
        allowed = [name for name, call in denied.items() if _allowed(call)]
        assert allowed == [], f"the restricted credentials must not be allowed: {allowed}"
    finally:
        for bucket, key in {*seeded, (artifacts, own), (cache, feature)}:
            root.delete_object(Bucket=bucket, Key=key)


@pytest.mark.integration
@requires_docker
async def test_minio_enforces_the_export_scope() -> None:
    exports, artifacts = settings.s3_bucket_exports, settings.s3_bucket_artifacts
    version, export_id, other, run = (uuid.uuid4() for _ in range(4))
    output = f"exports/{version}/adapter-only/{export_id}"
    checkpoint_key = f"runs/{run}/checkpoints/step-3/adapter.bin"
    root = _client()
    root.put_object(Bucket=artifacts, Key=checkpoint_key, Body=b"w")
    credentials = await sc.issue(
        sc.export_scope(
            export_id,
            output_prefix=output,
            checkpoint=sc.CheckpointRef(f"runs/{run}/checkpoints/step-3", run),
        )
    )
    job = _client(credentials)
    try:
        assert _allowed(lambda: job.put_object(Bucket=exports, Key=f"{output}/a.bin", Body=b"1"))
        assert _allowed(lambda: job.get_object(Bucket=artifacts, Key=checkpoint_key))
        assert not _allowed(
            lambda: job.put_object(
                Bucket=exports, Key=f"exports/{version}/adapter-only/{other}/a.bin", Body=b"1"
            )
        )
        assert not _allowed(
            lambda: job.put_object(Bucket=artifacts, Key=f"runs/{run}/x", Body=b"1")
        )
    finally:
        root.delete_object(Bucket=exports, Key=f"{output}/a.bin")
        root.delete_object(Bucket=artifacts, Key=checkpoint_key)


@pytest.fixture
def reporter_module(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Any:
    """`training/common/reporter.py` is loaded in isolation (see test_dataops_units)."""
    monkeypatch.setenv("WORKSPACE", str(tmp_path / "ws"))
    monkeypatch.syspath_prepend(str(TRAINING_ROOT))
    for name in [n for n in sys.modules if n.split(".")[0] in {"common", "export"}]:
        del sys.modules[name]
    import common.reporter as reporter

    yield reporter

    for name in [n for n in sys.modules if n.split(".")[0] in {"common", "export"}]:
        del sys.modules[name]


def test_the_training_s3_client_reads_the_session_token(
    reporter_module: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    """When keys are passed to boto3 explicitly, AWS_SESSION_TOKEN is not read implicitly."""
    monkeypatch.setenv("S3_ENDPOINT", "http://127.0.0.1:1")
    monkeypatch.setenv("AWS_ACCESS_KEY_ID", "AK")
    monkeypatch.setenv("AWS_SECRET_ACCESS_KEY", "SK")
    monkeypatch.setenv("AWS_SESSION_TOKEN", "OTURUM")
    credentials = reporter_module.s3_client()._request_signer._credentials
    assert credentials.token == "OTURUM"
    # Root mode has no session token.
    monkeypatch.delenv("AWS_SESSION_TOKEN")
    assert reporter_module.s3_client()._request_signer._credentials.token is None


@pytest.mark.integration
@requires_docker
async def test_training_code_works_within_the_scope_and_fails_outside(
    reporter_module: Any, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """With the training scripts' own helpers (upload_file, download_prefix)."""
    artifacts = settings.s3_bucket_artifacts
    run, old, stranger = uuid.uuid4(), uuid.uuid4(), uuid.uuid4()
    root = _client()
    keys = [
        f"runs/{old}/checkpoints/step-1/adapter.bin",
        # The `step-1` prefix used to download `step-10` as well.
        f"runs/{old}/checkpoints/step-10/adapter.bin",
    ]
    for key in keys:
        root.put_object(Bucket=artifacts, Key=key, Body=b"agirlik")
    credentials = await sc.issue(
        sc.training_scope(
            run,
            template_key="llm-sft-lora",
            resume=sc.CheckpointRef(f"runs/{old}/checkpoints/step-1", old),
        )
    )
    monkeypatch.setenv("S3_ENDPOINT", settings.s3_endpoint)
    monkeypatch.setenv("S3_BUCKET", artifacts)
    monkeypatch.setenv("AWS_DEFAULT_REGION", settings.s3_region)
    for name, value in credentials.environment().items():
        monkeypatch.setenv(name, value)
    local = tmp_path / "ciktı.bin"
    local.write_bytes(b"cikti")
    own = f"runs/{run}/checkpoints/step-2/adapter.bin"
    try:
        assert reporter_module.upload_file(local, own) == own
        assert reporter_module.upload_file(local, f"runs/{stranger}/x.bin") is None
        target = tmp_path / "resume"
        count = reporter_module.download_prefix(f"runs/{old}/checkpoints/step-1", target)
        assert count == 1
        assert sorted(p.name for p in target.rglob("*") if p.is_file()) == ["adapter.bin"]
        # Old image: a client that does not read the session token cannot work with temporary
        # credentials.
        monkeypatch.delenv("AWS_SESSION_TOKEN")
        assert reporter_module.upload_file(local, own) is None
    finally:
        for key in [*keys, own]:
            root.delete_object(Bucket=artifacts, Key=key)


# --- 3. Flow and secrecy --------------------------------------------------------


class _Recorder:
    """Stands in for the structlog logger: stores each call as (event, fields)."""

    def __init__(self) -> None:
        self.records: list[dict[str, Any]] = []

    def __getattr__(self, level: str) -> Any:
        def record(event: str, *args: Any, **fields: Any) -> None:
            self.records.append({"level": level, "event": event, "args": args, **fields})

        return record


def _capturing_provider(kind: str = "local-docker") -> Any:
    from app.compute.mock import MockProvider

    class Capturing(MockProvider):
        """Expects credentials like the real provider; plays the job as a mock."""

        def __init__(self) -> None:
            super().__init__()
            self.specs: list[RunSpec] = []
            self.config_texts: list[str] = []

        async def launch(self, spec: RunSpec) -> Any:
            self.specs.append(spec)
            self.config_texts.append(
                (Path(spec.workspace_path) / "config.json").read_text(encoding="utf-8")
            )
            return await super().launch(spec)

    Capturing.kind = kind
    return Capturing()


@pytest.mark.integration
@requires_docker
async def test_the_runner_gives_the_container_scoped_credentials_and_stores_none(
    client: Any,
    researcher_headers: dict[str, str],
    seeded: dict[str, Any],
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    from app.db.session import session_scope
    from app.models.training import JobEvent, TrainingLog, TrainingRun
    from app.workers import runner
    from sqlalchemy import select

    from .test_api_training import _create_job, _ready_dataset

    provider = _capturing_provider()
    recorder = _Recorder()
    monkeypatch.setattr(runner, "get_provider", lambda: provider)
    monkeypatch.setattr(runner, "log", recorder)
    monkeypatch.setattr(sc, "log", recorder)
    monkeypatch.setattr(settings, "host_workspace_root", str(tmp_path))
    monkeypatch.setattr(settings, "s3_credential_mode", "scoped")

    project_id = str(seeded["project_id"])
    version_id = await _ready_dataset(client, researcher_headers, project_id)
    job = await _create_job(
        client, researcher_headers, project_id, version_id, str(seeded["base_model_id"])
    )
    outcome = await runner.run_training_job({}, job["id"])
    assert outcome["status"] == "completed", outcome

    (spec,) = provider.specs
    credentials = spec.s3_credentials
    assert credentials is not None, "the real provider must get temporary credentials"
    assert credentials.access_key_id != settings.minio_root_user
    secrets = [credentials.access_key_id, credentials.secret_access_key, credentials.session_token]

    # The credentials are really authorized only for this run.
    job_client = _client(credentials)
    own = f"runs/{spec.run_id}/probe.txt"
    assert _allowed(
        lambda: job_client.put_object(Bucket=settings.s3_bucket_artifacts, Key=own, Body=b"1")
    )
    assert not _allowed(
        lambda: job_client.put_object(
            Bucket=settings.s3_bucket_artifacts, Key=f"runs/{uuid.uuid4()}/x", Body=b"1"
        )
    )
    _client().delete_object(Bucket=settings.s3_bucket_artifacts, Key=own)

    # No secret in any persistent or visible place.
    detail = await client.get(f"/api/v1/training/jobs/{job['id']}", headers=researcher_headers)
    run_id = uuid.UUID(detail.json()["run"]["id"])
    async with session_scope() as session:
        run = (
            await session.execute(select(TrainingRun).where(TrainingRun.id == run_id))
        ).scalar_one()
        events = [
            e.payload_json
            for e in (
                await session.execute(select(JobEvent).where(JobEvent.job_id == spec.job_id))
            ).scalars()
        ]
        logs = [
            line.message
            for line in (
                await session.execute(select(TrainingLog).where(TrainingLog.run_id == run_id))
            ).scalars()
        ]
        repro = run.repro_json
    haystacks = {
        "config.json": provider.config_texts[0],
        "API job detail": detail.text,
        "events": json.dumps(events, default=str),
        "logs": "\n".join(logs),
        "repro": json.dumps(repro, default=str),
        "worker logs": json.dumps(recorder.records, default=str),
        "spec repr": repr(spec),
    }
    for place, text in haystacks.items():
        for secret in secrets:
            assert secret not in text, f"temporary credentials in {place}"
    assert any(r["event"] == "scoped_credentials.issued" for r in recorder.records)


@pytest.mark.integration
@requires_docker
async def test_sts_failure_fails_the_job_as_infrastructure_and_launches_nothing(
    client: Any,
    researcher_headers: dict[str, str],
    seeded: dict[str, Any],
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    from app.workers import runner
    from botocore.exceptions import EndpointConnectionError

    from .test_api_training import _create_job, _ready_dataset

    async def unreachable(*_: Any, **__: Any) -> Any:
        raise EndpointConnectionError(endpoint_url="http://minio:9000")

    provider = _capturing_provider()
    monkeypatch.setattr(runner, "get_provider", lambda: provider)
    monkeypatch.setattr(sc, "_assume_role", unreachable)
    monkeypatch.setattr(settings, "host_workspace_root", str(tmp_path))
    monkeypatch.setattr(settings, "s3_credential_mode", "scoped")

    project_id = str(seeded["project_id"])
    version_id = await _ready_dataset(client, researcher_headers, project_id)
    job = await _create_job(
        client, researcher_headers, project_id, version_id, str(seeded["base_model_id"])
    )
    outcome = await runner.run_training_job({}, job["id"])

    assert outcome == {"status": "failed", "stage": "credentials"}
    assert provider.specs == [], "the container must not start without credentials"
    detail = (
        await client.get(f"/api/v1/training/jobs/{job['id']}", headers=researcher_headers)
    ).json()
    assert detail["status"] == "failed"
    assert detail["error_code"] == "infrastructure"
    assert "Could not obtain restricted S3 credentials" in detail["error_message"]


async def test_root_mode_and_mock_issue_no_credentials(monkeypatch: pytest.MonkeyPatch) -> None:
    """The mock provider and explicit `root` mode never go to STS (the DB is not read either)."""
    from app.workers import runner

    async def must_not_run(*_: Any, **__: Any) -> Any:  # pragma: no cover
        raise AssertionError("STS must not be called")

    monkeypatch.setattr(sc, "_assume_role", must_not_run)
    monkeypatch.setattr(runner, "_s3_scope", must_not_run)
    snapshot: dict[str, Any] = {}
    monkeypatch.setattr(settings, "s3_credential_mode", "scoped")
    mock = _capturing_provider(kind="mock")
    assert await runner._issue_s3_credentials(mock, snapshot, uuid.uuid4()) is None
    monkeypatch.setattr(settings, "s3_credential_mode", "root")
    real = _capturing_provider(kind="local-docker")
    assert await runner._issue_s3_credentials(real, snapshot, uuid.uuid4()) is None


@pytest.mark.integration
@requires_docker
async def test_an_export_without_credentials_fails_as_infrastructure(
    seeded: dict[str, Any], monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    from app.db.base import utcnow
    from app.db.session import session_scope
    from app.models.model import FineTunedModel, ModelVersion
    from app.models.outputs import ExportJob
    from app.services import exports as export_service
    from app.workers import export_runner
    from botocore.exceptions import EndpointConnectionError
    from sqlalchemy import select

    async with session_scope() as session:
        model = FineTunedModel(
            project_id=seeded["project_id"],
            name=f"scoped-{uuid.uuid4().hex[:6]}",
            task_type="llm-sft",
            modality="text",
        )
        session.add(model)
        await session.flush()
        version = ModelVersion(fine_tuned_model_id=model.id, version_no=1, status="draft")
        session.add(version)
        await session.flush()
        export = ExportJob(
            project_id=seeded["project_id"],
            model_version_id=version.id,
            target="adapter-only",
            status="queued",
            queued_at=utcnow(),
            config_json={},
        )
        session.add(export)
        await session.flush()
        export_id = export.id
    run = uuid.uuid4()

    async def fake_spec(session: Any, job: Any) -> dict[str, Any]:
        return {
            "checkpoint": {"s3_prefix": f"runs/{run}/checkpoints/step-1", "step": 1},
            "source_run_id": str(run),
            "output_prefix": f"exports/{job.model_version_id}/{job.target}/{job.id}",
        }

    async def unreachable(*_: Any, **__: Any) -> Any:
        raise EndpointConnectionError(endpoint_url="http://minio:9000")

    provider = _capturing_provider()
    monkeypatch.setattr(export_runner, "get_provider", lambda: provider)
    monkeypatch.setattr(export_service, "build_export_spec", fake_spec)
    monkeypatch.setattr(sc, "_assume_role", unreachable)
    monkeypatch.setattr(settings, "host_workspace_root", str(tmp_path))
    monkeypatch.setattr(settings, "s3_credential_mode", "scoped")

    result = await export_runner.run_export_job({}, str(export_id))

    assert result == {"status": "failed", "stage": "credentials"}
    assert provider.specs == []
    async with session_scope() as session:
        job = (
            await session.execute(select(ExportJob).where(ExportJob.id == export_id))
        ).scalar_one()
        assert job.status == "failed"
        assert job.error_code == "infrastructure"
        assert "Could not obtain restricted S3 credentials" in (job.error_message or "")


async def test_a_rag_container_without_credentials_is_not_started(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    from app.workers import rag_runner
    from botocore.exceptions import EndpointConnectionError

    async def unreachable(*_: Any, **__: Any) -> Any:
        raise EndpointConnectionError(endpoint_url="http://minio:9000")

    provider = _capturing_provider()
    monkeypatch.setattr(rag_runner, "get_provider", lambda: provider)
    monkeypatch.setattr(sc, "_assume_role", unreachable)
    monkeypatch.setattr(settings, "host_workspace_root", str(tmp_path))
    monkeypatch.setattr(settings, "s3_credential_mode", "scoped")
    with pytest.raises(sc.ScopedCredentialsError):
        await rag_runner._run_rag_container(
            job_id=uuid.uuid4(),
            model_ref="intfloat/multilingual-e5-small",
            mode="embed",
            rows=[{"ordinal": 0, "text": "x"}],
            input_name="chunks.jsonl",
            output_name="embeddings.jsonl",
            purpose="Indexing",
        )
    assert provider.specs == []
    assert list(tmp_path.iterdir()) == [], "not even the workspace must be created"


async def test_a_real_provider_refuses_a_spec_without_credentials(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """A hand-built RunSpec (e.g. a smoke test) cannot get root credentials."""
    from .test_local_docker_paths import FakeDocker, _provider, _spec

    monkeypatch.setattr(settings, "host_workspace_root", str(tmp_path))
    monkeypatch.setattr(settings, "training_workspace_volume", "")
    monkeypatch.setattr(settings, "training_hf_cache_volume", "")
    monkeypatch.setattr(settings, "s3_credential_mode", "scoped")
    spec = _spec(tmp_path / "run", credentials=None)
    client = FakeDocker(images={spec.image_ref})
    provider = _provider(monkeypatch, client)
    with pytest.raises(sc.ScopedCredentialsError, match="root"):
        await provider.launch(spec)
    assert client.created == []


async def test_the_container_gets_exactly_the_temporary_identity(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    from .test_local_docker_paths import FAKE_CREDENTIALS, FakeDocker, _provider, _spec

    monkeypatch.setattr(settings, "host_workspace_root", str(tmp_path))
    monkeypatch.setattr(settings, "training_workspace_volume", "")
    monkeypatch.setattr(settings, "training_hf_cache_volume", "")
    monkeypatch.setattr(settings, "training_min_mem_available_mb", 0)
    # The old TRAINING_NETWORK value in the repo's .env must not affect the test.
    monkeypatch.setattr(settings, "training_network", "akort_egress")
    spec = _spec(tmp_path / "run", allow_egress=True)
    spec.env = {"AWS_ACCESS_KEY_ID": settings.minio_root_user}  # the caller cannot override
    client = FakeDocker(images={spec.image_ref})
    provider = _provider(monkeypatch, client)
    recorder = _Recorder()
    from app.compute import local_docker

    monkeypatch.setattr(local_docker, "log", recorder)
    result = await provider.launch(spec)

    (created,) = client.created
    env = created["environment"]
    assert env["AWS_ACCESS_KEY_ID"] == FAKE_CREDENTIALS.access_key_id
    assert env["AWS_SECRET_ACCESS_KEY"] == FAKE_CREDENTIALS.secret_access_key
    assert env["AWS_SESSION_TOKEN"] == FAKE_CREDENTIALS.session_token
    assert settings.minio_root_password.get_secret_value() not in env.values()
    visible = json.dumps(
        [created["labels"], result.detail, recorder.records, created["command"]], default=str
    )
    for secret in (FAKE_CREDENTIALS.secret_access_key, FAKE_CREDENTIALS.session_token):
        assert secret not in visible


def test_an_inference_session_reads_its_merged_export_only() -> None:
    session_id, version, export_id = (uuid.uuid4() for _ in range(3))
    prefix = f"exports/{version}/vllm-ready/{export_id}/merged"
    policy = sc.build_policy(sc.inference_scope(session_id, checkpoint=None, merged_prefix=prefix))
    _assert_invariants(policy)
    assert _resources(policy, "s3:GetObject") == [f"arn:aws:s3:::exports/{prefix}/*"]
    assert _resources(policy, "s3:PutObject") == [
        f"arn:aws:s3:::artifacts/inference/{session_id}/*"
    ]
    with pytest.raises(sc.ScopedCredentialsError, match="outside the expected root"):
        sc.build_policy(
            sc.inference_scope(session_id, checkpoint=None, merged_prefix="runs/x/checkpoints/1")
        )
