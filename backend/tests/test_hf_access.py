"""P8: the Hugging Face token goes only to the job that needs it, and the right token.

The saved token used to be given to every job process/container (`HF_TOKEN`); a
personal token with write access could be read from every container that ran
model code the user picked.
"""

from __future__ import annotations

import sys
import uuid
from pathlib import Path
from typing import Any

import pytest
from app.compute.base import RunSpec
from app.services import credentials, hf_access

from .conftest import requires_docker
from .test_local_docker_paths import FakeDocker, _spec, workspace_root  # noqa: F401

DOWNLOAD_TOKEN = "hf_" + "o" * 34
PUBLISH_TOKEN = "hf_" + "y" * 34


@pytest.fixture
def tokens(monkeypatch: pytest.MonkeyPatch) -> None:
    async def download() -> str:
        return DOWNLOAD_TOKEN

    async def publish() -> str:
        return PUBLISH_TOKEN

    monkeypatch.setattr(credentials, "get_hf_token", download)
    monkeypatch.setattr(credentials, "get_hf_publish_token", publish)


# --- Decision ------------------------------------------------------------------


@pytest.mark.parametrize(
    ("ref", "hub"),
    [
        ("google/gemma-3-1b-it", True),
        ("/models/yerel", False),
        ("./model-version", False),
        ("model-version", False),
        ("a/b/c", False),
    ],
)
def test_only_hub_ids_are_looked_up(ref: str, hub: bool) -> None:
    assert hf_access._is_hub_ref(ref) is hub


def test_the_preview_follows_the_catalog_flag() -> None:
    assert hf_access.for_catalog_meta({}) == "none"
    assert hf_access.for_catalog_meta({"hf_id": "a/b", "requires_hf_token": False}) == "none"
    assert hf_access.for_catalog_meta({"hf_id": "a/b", "requires_hf_token": True}) == "download"
    gated_local = {"hf_id": "a/b", "requires_hf_token": True, "local_path": "/m"}
    assert hf_access.for_catalog_meta(gated_local) == "none"


async def test_each_access_gets_its_own_token(tokens: None) -> None:
    assert await credentials.hf_token_for("none") is None
    assert await credentials.hf_token_for("download") == DOWNLOAD_TOKEN
    assert await credentials.hf_token_for("publish") == PUBLISH_TOKEN


async def test_publishing_never_falls_back_to_the_download_token(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    async def download() -> str:
        return DOWNLOAD_TOKEN

    async def no_publish() -> None:
        return None

    monkeypatch.setattr(credentials, "get_hf_token", download)
    monkeypatch.setattr(credentials, "get_hf_publish_token", no_publish)
    assert await credentials.hf_token_for("publish") is None


@pytest.mark.parametrize(
    ("payload", "scope"),
    [
        ({"auth": {"accessToken": {"role": "read"}}}, "read"),
        ({"auth": {"accessToken": {"role": "write"}}}, "write"),
        (
            {
                "auth": {
                    "accessToken": {
                        "role": "fineGrained",
                        "fineGrained": {
                            "global": ["inference.serverless.write"],
                            "scoped": [{"permissions": ["repo.content.read", "gated-repos.read"]}],
                        },
                    }
                }
            },
            "read",
        ),
        (
            {
                "auth": {
                    "accessToken": {
                        "role": "fineGrained",
                        "fineGrained": {"scoped": [{"permissions": ["repo.write"]}]},
                    }
                }
            },
            "write",
        ),
        ({"auth": {}}, None),
    ],
)
def test_the_token_scope_is_read_from_whoami(payload: dict[str, Any], scope: str | None) -> None:
    assert credentials.scope_from_whoami(payload) == scope


# --- Catalog and Hub identities (real database) --------------------------------


@pytest.fixture
def probe(monkeypatch: pytest.MonkeyPatch) -> dict[str, Any]:
    state: dict[str, Any] = {"public": {}, "calls": []}

    def fake(repo_id: str) -> bool | None:
        state["calls"].append(repo_id)
        return state["public"].get(repo_id)

    monkeypatch.setattr(hf_access, "_probe_public", fake)
    monkeypatch.setattr(hf_access, "_public_cache", {})
    return state


@pytest.mark.integration
@requires_docker
async def test_catalog_models_decide_without_asking_the_hub(
    seeded: dict[str, Any], probe: dict[str, Any]
) -> None:
    # Seed catalog: Llama 3.2 gated, Qwen 0.5B open.
    assert await hf_access.for_refs(["meta-llama/Llama-3.2-1B-Instruct"]) == "download"
    assert await hf_access.for_refs(["Qwen/Qwen2.5-0.5B-Instruct", None, ""]) == "none"
    assert await hf_access.for_refs(["/yerel/model", "model-version"]) == "none"
    assert probe["calls"] == []


@pytest.mark.integration
@requires_docker
async def test_unlisted_repos_are_asked_anonymously(
    seeded: dict[str, Any], probe: dict[str, Any]
) -> None:
    probe["public"] = {"acik/model": True, "kapali/model": False}
    assert await hf_access.for_refs(["acik/model"]) == "none"
    assert await hf_access.for_refs(["kapali/model"]) == "download"
    # Hub unreachable: the token is given so the job does not break.
    assert await hf_access.for_refs(["bilinmeyen/model"]) == "download"
    # Result is cached: the same repository is not asked about twice.
    await hf_access.for_refs(["acik/model"])
    assert probe["calls"].count("acik/model") == 1


# --- Providers: token only by job ----------------------------------------------


@pytest.mark.parametrize(
    ("access", "expected"),
    [("none", None), ("download", DOWNLOAD_TOKEN), ("publish", PUBLISH_TOKEN)],
)
async def test_the_container_gets_only_the_token_its_job_needs(
    workspace_root: Path,  # noqa: F811
    monkeypatch: pytest.MonkeyPatch,
    tokens: None,
    access: str,
    expected: str | None,
) -> None:
    from app.compute import local_docker

    workspace = workspace_root / f"run-{access}"
    workspace.mkdir()
    spec = _spec(workspace)
    spec.hf_access = access
    client = FakeDocker(images={spec.image_ref})
    provider = local_docker.LocalDockerProvider()
    monkeypatch.setattr(provider, "_docker", lambda: client)
    await provider.launch(spec)
    (created,) = client.created
    assert created["environment"].get("HF_TOKEN") == expected


@pytest.mark.parametrize(
    ("access", "expected"),
    [("none", "-"), ("download", DOWNLOAD_TOKEN), ("publish", PUBLISH_TOKEN)],
)
async def test_a_host_process_gets_only_the_token_its_job_needs(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, tokens: None, access: str, expected: str
) -> None:
    """Mac (`local-process`): the environment a real child process sees."""
    from app.compute import local_process
    from app.core.config import settings

    monkeypatch.setattr(settings, "host_workspace_root", str(tmp_path))
    monkeypatch.setenv("HF_TOKEN", "hf_" + "w" * 34)  # the worker env value is NOT inherited
    monkeypatch.setattr(
        local_process,
        "_resolve_entrypoint",
        lambda spec: [
            sys.executable,
            "-c",
            "import os; open('hf.txt', 'w').write(os.environ.get('HF_TOKEN', '-'))",
        ],
    )
    workspace = tmp_path / f"run-{access}"
    spec = RunSpec(
        job_id=uuid.uuid4(),
        run_id=uuid.uuid4(),
        template_key="llm-sft-lora",
        image_ref="x",
        entrypoint="python -u /app/train.py",
        config={},
        workspace_path=str(workspace),
        job_token="t",
        hf_access=access,
        s3_credentials=None,
    )
    monkeypatch.setattr(settings, "s3_credential_mode", "root")
    provider = local_process.LocalProcessProvider()
    launch = await provider.launch(spec)
    await provider.wait(launch.container_id)
    await provider.cleanup(launch.container_id)
    assert (workspace / "hf.txt").read_text() == expected
