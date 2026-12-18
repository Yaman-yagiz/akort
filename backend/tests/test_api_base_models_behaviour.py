"""Behaviour of the base model catalog endpoints: Hub inspection, import, VRAM profile
and cancelling a model upload from the browser.

The two calls to the Hugging Face Hub (`HfApi.model_info`, `hf_hub_download`)
are answered by fakes that return a realistic `config.json`; `hf_import`'s
architecture resolution, field extraction and catalog writing run as they are.
"""

from __future__ import annotations

import json
import types
import uuid
from pathlib import Path
from typing import Any

import pytest

from .conftest import requires_docker

pytestmark = [pytest.mark.integration, requires_docker]

# From Qwen/Qwen2.5-0.5B-Instruct's config.json (shortened).
QWEN_CONFIG = {
    "architectures": ["Qwen2ForCausalLM"],
    "model_type": "qwen2",
    "hidden_size": 896,
    "intermediate_size": 4864,
    "num_hidden_layers": 24,
    "num_attention_heads": 14,
    "num_key_value_heads": 2,
    "vocab_size": 151936,
    "max_position_embeddings": 32768,
    "tie_word_embeddings": True,
    "torch_dtype": "bfloat16",
}
THINKING_TEMPLATE = (
    "{%- for message in messages %}{{- '<|im_start|>' + message.role + '\\n' }}{%- endfor %}"
    "{%- if add_generation_prompt %}{{- '<|im_start|>assistant\\n<think>\\n' }}{%- endif %}"
)


class FakeHub:
    """Answers the Hub's two calls; records the requested files.

    `model_info` is installed as a method bound to the class: even when called
    from an `HfApi` instance, `self` is this object.
    """

    def __init__(self, tmp_path: Path, config: dict[str, Any], *, param_count: int) -> None:
        self.tmp_path = tmp_path
        self.config = config
        self.param_count = param_count
        self.downloads: list[str] = []
        self.info_calls: list[str] = []

    def model_info(self, repo_id: str, **_: Any) -> Any:
        self.info_calls.append(repo_id)
        return types.SimpleNamespace(
            safetensors=types.SimpleNamespace(total=self.param_count),
            card_data=types.SimpleNamespace(license="apache-2.0"),
            gated=False,
            private=False,
            downloads=4321,
            last_modified="2026-09-01 10:00:00+00:00",
            tags=["text-generation", "qwen2"],
        )

    def hf_hub_download(self, repo_id: str, filename: str, **_: Any) -> str:
        self.downloads.append(filename)
        target = self.tmp_path / uuid.uuid4().hex / filename
        target.parent.mkdir(parents=True)
        if filename == "config.json":
            target.write_text(json.dumps(self.config), encoding="utf-8")
        elif filename == "tokenizer_config.json":
            target.write_text(json.dumps({"chat_template": THINKING_TEMPLATE}), encoding="utf-8")
        else:
            raise FileNotFoundError(f"{repo_id} deposunda {filename} yok")
        return str(target)


@pytest.fixture
def hub(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> FakeHub:
    import huggingface_hub

    fake = FakeHub(tmp_path, dict(QWEN_CONFIG), param_count=494_032_768)
    monkeypatch.setattr(huggingface_hub.HfApi, "model_info", fake.model_info)
    monkeypatch.setattr(huggingface_hub, "hf_hub_download", fake.hf_hub_download)
    return fake


def _repo() -> tuple[str, str]:
    name = f"Tiny-Qwen-{uuid.uuid4().hex[:6]}-Instruct"
    return f"akort-test/{name}", name.lower()


async def _catalog_row(key: str) -> Any:
    from app.db.session import session_scope
    from app.models.model import BaseModelCatalog
    from sqlalchemy import select

    async with session_scope() as session:
        return (
            await session.execute(select(BaseModelCatalog).where(BaseModelCatalog.key == key))
        ).scalar_one_or_none()


async def _audit(client: Any, headers: dict[str, str], object_id: str) -> list[dict[str, Any]]:
    response = await client.get(
        "/api/v1/audit-logs",
        params={"action": "base_model.import", "object_id": object_id},
        headers=headers,
    )
    assert response.status_code == 200, response.text
    return list(response.json()["items"])


# --- POST /base-models/inspect -----------------------------------------------------


async def test_inspection_previews_the_catalog_row_without_writing_it(
    client: Any, admin_headers: dict[str, str], hub: FakeHub
) -> None:
    repo_id, key = _repo()
    response = await client.post(
        "/api/v1/base-models/inspect", json={"repo_id": repo_id}, headers=admin_headers
    )
    assert response.status_code == 200, response.text
    preview = response.json()
    assert preview["key"] == key
    assert preview["hf_id"] == repo_id
    assert preview["display_name"] == repo_id.split("/")[-1]
    assert (preview["family"], preview["modality"]) == ("qwen2", "text")
    assert preview["task_types"] == ["llm-sft", "llm-preference", "llm-pretrain"]
    assert preview["param_count"] == 494_032_768
    assert preview["context_length"] == 32768
    assert (preview["hidden_size"], preview["num_layers"]) == (896, 24)
    assert (preview["num_attention_heads"], preview["num_key_value_heads"]) == (14, 2)
    assert preview["vocab_size"] == 151936
    assert preview["tie_word_embeddings"] is True
    assert preview["license"] == "apache-2.0"
    assert preview["requires_hf_token"] is False
    assert "4bit-nf4" in preview["supported_quantizations"]
    assert preview["hub"]["downloads"] == 4321
    assert preview["hub"]["tags"] == ["text-generation", "qwen2"]
    assert preview["already_exists"] is False
    assert preview["missing_for_vram"] == []
    # No weights are downloaded: only the config and chat template files are requested.
    assert hub.downloads == ["config.json", "chat_template.jinja", "tokenizer_config.json"]
    # No record was created in the catalog.
    assert await _catalog_row(key) is None


async def test_inspection_reports_missing_vram_fields_and_refuses_unusable_architectures(
    client: Any, admin_headers: dict[str, str], hub: FakeHub
) -> None:
    repo_id, key = _repo()
    hub.config = {key: value for key, value in QWEN_CONFIG.items() if key != "vocab_size"}
    partial = await client.post(
        "/api/v1/base-models/inspect", json={"repo_id": repo_id}, headers=admin_headers
    )
    assert partial.status_code == 200, partial.text
    assert partial.json()["missing_for_vram"] == ["vocab_size"]

    hub.config = {"model_type": "mamba", "hidden_size": 768, "num_hidden_layers": 24}
    refused = await client.post(
        "/api/v1/base-models", json={"repo_id": repo_id}, headers=admin_headers
    )
    assert refused.status_code == 409
    assert refused.json()["code"] == "non_attention_architecture"
    assert await _catalog_row(key) is None


async def test_catalog_import_needs_catalog_management(
    client: Any, researcher_headers: dict[str, str], hub: FakeHub
) -> None:
    repo_id, key = _repo()
    for path in ("/api/v1/base-models/inspect", "/api/v1/base-models"):
        response = await client.post(path, json={"repo_id": repo_id}, headers=researcher_headers)
        assert response.status_code == 403
        assert response.json()["detail"]["permission"] == "catalog:manage"
    # The refusal is given without going to the Hub.
    assert hub.info_calls == []
    assert await _catalog_row(key) is None


# --- POST /base-models -------------------------------------------------------------


async def test_import_writes_the_row_refuses_a_duplicate_and_records_the_audit(
    client: Any, admin_headers: dict[str, str], researcher_headers: dict[str, str], hub: FakeHub
) -> None:
    repo_id, key = _repo()
    created = await client.post(
        "/api/v1/base-models",
        json={"repo_id": repo_id, "notes": "ofis denemesi"},
        headers=admin_headers,
    )
    assert created.status_code == 201, created.text
    row = created.json()
    assert row["key"] == key
    assert row["hf_id"] == repo_id
    assert row["param_count"] == 494_032_768
    assert row["notes"] == "ofis denemesi"
    assert row["is_verified_on_this_gpu"] is False
    # The chat template writes a thinking block: the vLLM parser is suggested.
    assert row["tokenizer_info_json"] == {"reasoning_parser": "qwen3"}

    # Visible in the catalog (every logged-in user reads the list).
    detail = await client.get(f"/api/v1/base-models/{row['id']}", headers=researcher_headers)
    assert detail.status_code == 200
    assert detail.json()["family"] == "qwen2"
    stored = await _catalog_row(key)
    assert stored is not None
    assert stored.num_key_value_heads == 2
    assert stored.license_url == f"https://huggingface.co/{repo_id}"

    entries = await _audit(client, admin_headers, row["id"])
    assert len(entries) == 1
    assert entries[0]["detail"] == {
        "repo_id": repo_id,
        "family": "qwen2",
        "param_count": 494_032_768,
        "overwrite": False,
    }

    duplicate = await client.post(
        "/api/v1/base-models", json={"repo_id": repo_id}, headers=admin_headers
    )
    assert duplicate.status_code == 409
    assert duplicate.json()["code"] == "base_model_exists"
    preview = await client.post(
        "/api/v1/base-models/inspect", json={"repo_id": repo_id}, headers=admin_headers
    )
    assert preview.json()["already_exists"] is True
    assert len(await _audit(client, admin_headers, row["id"])) == 1


async def test_overwrite_refreshes_hub_fields_but_keeps_this_installations_measurements(
    client: Any, admin_headers: dict[str, str], hub: FakeHub
) -> None:
    """A refresh updates the Hub fields; it keeps what was measured on this install.

    `vram_profile_json.measured_peaks` are the measured VRAM peaks of runs on this
    machine and calibrate the estimate. Overwriting used to replace it with an
    empty profile, while the verified flag was kept.
    """
    from app.db.session import session_scope
    from app.models.model import BaseModelCatalog

    repo_id, key = _repo()
    first = (
        await client.post("/api/v1/base-models", json={"repo_id": repo_id}, headers=admin_headers)
    ).json()
    measured = {
        "measured_peaks": [{"quantization": "4bit-nf4", "peak_mb": 3100, "seq": 1024}],
        "overhead_mb": 800,
    }
    verified = [{"quantization": "4bit-nf4", "max_seq_length": 1024, "peak_mb": 3100}]
    async with session_scope() as session:
        row = await session.get(BaseModelCatalog, uuid.UUID(first["id"]))
        assert row is not None
        row.vram_profile_json = measured
        row.verified_configs_json = verified
        row.is_verified_on_this_gpu = True
        row.verified_gpu_model = "NVIDIA GB10"

    hub.param_count = 500_000_000
    refreshed = await client.post(
        "/api/v1/base-models",
        json={"repo_id": repo_id, "overwrite": True, "display_name": "Kucuk Qwen", "notes": "yeni"},
        headers=admin_headers,
    )
    assert refreshed.status_code == 201, refreshed.text
    body = refreshed.json()
    assert body["id"] == first["id"]
    assert body["param_count"] == 500_000_000
    assert body["display_name"] == "Kucuk Qwen"
    assert body["notes"] == "yeni"

    stored = await _catalog_row(key)
    assert stored is not None
    assert stored.is_verified_on_this_gpu is True
    assert stored.verified_configs_json == verified
    assert stored.verified_gpu_model == "NVIDIA GB10"
    assert stored.vram_profile_json == measured

    overwrites = [
        entry["detail"]["overwrite"] for entry in await _audit(client, admin_headers, first["id"])
    ]
    assert sorted(overwrites) == [False, True]


# --- GET /base-models/{id}/vram-profile -------------------------------------------


async def test_the_vram_profile_compares_its_measurement_origin_with_this_machine(
    client: Any,
    admin_headers: dict[str, str],
    viewer_headers: dict[str, str],
    hub: FakeHub,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from app.api.v1 import base_models as api
    from app.db.session import session_scope
    from app.models.model import BaseModelCatalog

    repo_id, key = _repo()
    row = (
        await client.post("/api/v1/base-models", json={"repo_id": repo_id}, headers=admin_headers)
    ).json()
    profile = {"bytes_per_param": {"4bit-nf4": 0.55}, "measured_peaks": [{"peak_mb": 2900}]}
    configs = [{"quantization": "4bit-nf4", "max_seq_length": 512}]
    async with session_scope() as session:
        stored = await session.get(BaseModelCatalog, uuid.UUID(row["id"]))
        assert stored is not None
        stored.vram_profile_json = profile
        stored.verified_configs_json = configs
        stored.verified_gpu_model = "NVIDIA GeForce RTX 4060"
        # The stored flag is ignored; the claim is computed for the machine.
        stored.is_verified_on_this_gpu = True

    async def gpu(name: str | None) -> Any:
        async def active() -> str | None:
            return name

        monkeypatch.setattr(api, "active_accelerator_name", active)
        response = await client.get(
            f"/api/v1/base-models/{row['id']}/vram-profile", headers=viewer_headers
        )
        assert response.status_code == 200, response.text
        return response.json()

    same = await gpu("NVIDIA GeForce RTX 4060")
    assert same == {
        "key": key,
        "profile": profile,
        "verified_configs": configs,
        "is_verified_on_this_gpu": True,
        "verified_gpu_model": "NVIDIA GeForce RTX 4060",
    }
    other = await gpu("NVIDIA GB10")
    assert other["is_verified_on_this_gpu"] is False
    assert other["profile"] == profile
    unknown = await gpu(None)
    assert unknown["is_verified_on_this_gpu"] is False

    missing = await client.get(
        f"/api/v1/base-models/{uuid.uuid4()}/vram-profile", headers=viewer_headers
    )
    assert missing.status_code == 404
    anonymous = await client.get(f"/api/v1/base-models/{row['id']}/vram-profile")
    assert anonymous.status_code == 401


# --- DELETE /base-models/local/uploads/{id} ---------------------------------------


LOCAL = "/api/v1/base-models/local"


@pytest.fixture
def model_dir(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    from app.core.config import settings

    root = tmp_path / "models"
    root.mkdir()
    monkeypatch.setattr(settings, "local_models_dir", str(root))
    monkeypatch.setattr(settings, "ollama_models_dir", "")
    return root


async def _start(client: Any, headers: dict[str, str], name: str, sizes: dict[str, int]) -> Any:
    return await client.post(
        f"{LOCAL}/uploads",
        json={"name": name, "files": [{"path": p, "size_bytes": s} for p, s in sizes.items()]},
        headers=headers,
    )


async def test_aborting_a_browser_upload_deletes_its_partial_files_only(
    client: Any, admin_headers: dict[str, str], model_dir: Path
) -> None:
    from app.services import local_models

    config = json.dumps({"model_type": "qwen2"}).encode()
    sizes = {"config.json": len(config), "model.safetensors": 1000}
    started = await _start(client, admin_headers, "yarim-model", sizes)
    assert started.status_code == 201, started.text
    upload_id = started.json()["id"]
    kept = (await _start(client, admin_headers, "diger-model", sizes)).json()["id"]
    raw = {**admin_headers, "Content-Type": "application/octet-stream"}
    for index, content in ((0, config), (1, b"\x00" * 400)):
        response = await client.put(
            f"{LOCAL}/uploads/{upload_id}/files/{index}",
            params={"offset": 0},
            content=content,
            headers=raw,
        )
        assert response.status_code == 200, response.text
    partial = local_models.uploads_root() / local_models.PARTIAL_DIRNAME / upload_id
    assert (partial / "files" / "model.safetensors").stat().st_size == 400

    aborted = await client.delete(f"{LOCAL}/uploads/{upload_id}", headers=admin_headers)
    assert aborted.status_code == 204
    assert aborted.content == b""
    assert not partial.exists()
    # The half-finished upload was not exposed to the scan: nothing else is in the upload dir.
    assert sorted(p.name for p in local_models.uploads_root().iterdir()) == [
        local_models.PARTIAL_DIRNAME
    ]

    # The cancelled upload no longer exists: status, part and complete return 404.
    status = await client.get(f"{LOCAL}/uploads/{upload_id}", headers=admin_headers)
    assert (status.status_code, status.json()["code"]) == (404, "local_upload_not_found")
    chunk = await client.put(
        f"{LOCAL}/uploads/{upload_id}/files/1", params={"offset": 400}, content=b"x", headers=raw
    )
    assert chunk.status_code == 404
    complete = await client.post(f"{LOCAL}/uploads/{upload_id}/complete", headers=admin_headers)
    assert complete.status_code == 404
    again = await client.delete(f"{LOCAL}/uploads/{upload_id}", headers=admin_headers)
    assert again.status_code == 404

    # The other upload open at the same time was not affected.
    other = await client.get(f"{LOCAL}/uploads/{kept}", headers=admin_headers)
    assert other.status_code == 200
    assert other.json()["complete"] is False


async def test_only_catalog_managers_abort_a_browser_upload(
    client: Any,
    admin_headers: dict[str, str],
    researcher_headers: dict[str, str],
    model_dir: Path,
) -> None:
    from app.services import local_models

    started = await _start(client, admin_headers, "korunan", {"m.gguf": 10})
    upload_id = started.json()["id"]

    denied = await client.delete(f"{LOCAL}/uploads/{upload_id}", headers=researcher_headers)
    assert denied.status_code == 403
    assert denied.json()["detail"]["permission"] == "catalog:manage"
    assert (local_models.uploads_root() / local_models.PARTIAL_DIRNAME / upload_id).is_dir()
    assert (
        await client.get(f"{LOCAL}/uploads/{upload_id}", headers=admin_headers)
    ).status_code == 200
    # An invalid id is rejected without touching the file system.
    bogus = await client.delete(f"{LOCAL}/uploads/{uuid.uuid4()}", headers=admin_headers)
    assert bogus.status_code == 404


async def test_reimporting_a_local_model_keeps_its_measured_vram_profile(
    client: Any, admin_headers: dict[str, str], model_dir: Path
) -> None:
    """Local model import follows the same rule as the Hub: the measurement is kept."""
    from app.db.session import session_scope
    from app.models.model import BaseModelCatalog

    from .local_model_files import write_hf_dir

    folder = write_hf_dir(model_dir / f"olculen-{uuid.uuid4().hex[:6]}")
    first = await client.post(LOCAL, json={"path": str(folder)}, headers=admin_headers)
    assert first.status_code == 201, first.text
    measured = {"measured_peaks": [{"quantization": "none", "peak_mb": 2100, "seq": 512}]}
    async with session_scope() as session:
        row = await session.get(BaseModelCatalog, uuid.UUID(first.json()["id"]))
        assert row is not None
        row.vram_profile_json = measured

    again = await client.post(
        LOCAL,
        json={"path": str(folder), "overwrite": True, "notes": "tazelendi"},
        headers=admin_headers,
    )
    assert again.status_code == 201, again.text
    assert again.json()["id"] == first.json()["id"]
    assert again.json()["notes"] == "tazelendi"
    async with session_scope() as session:
        row = await session.get(BaseModelCatalog, uuid.UUID(first.json()["id"]))
        assert row is not None
        assert row.vram_profile_json == measured
