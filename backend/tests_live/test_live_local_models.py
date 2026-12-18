"""Local models live (GitHub #4): upload, catalog, llama.cpp session, training from a local base.

Real files go through the real API: a GGUF and a Hugging Face folder are uploaded in
chunks and added to the catalog; the GGUF is opened in a llama.cpp session and answers a
question, the HF folder enters a real LoRA training as the base model. At the end the
test deletes everything it uploaded (session, job, checkpoint, catalog entry,
files).

Inputs (on the machine that runs the test):
    AKORT_LIVE_GGUF     a small .gguf file (otherwise the first GGUF under 4 GB on the server)
    AKORT_LIVE_HF_DIR   a small HF folder (otherwise Qwen2.5-0.5B-Instruct in the HF cache)

    cd backend && .venv/bin/python -m pytest tests_live/test_live_local_models.py -q
"""

from __future__ import annotations

import json
import os
import time
from collections.abc import Callable, Iterator
from pathlib import Path
from typing import Any

import pytest

from tests_live.conftest import Api, wait_job, wait_until

READY_TIMEOUT = 1200
SESSION_NAME = "qa gguf"
SMALL_GGUF_BYTES = 4 * 2**30
HF_CACHE_SNAPSHOTS = (
    Path.home() / ".cache" / "huggingface" / "hub" / "models--Qwen--Qwen2.5-0.5B-Instruct"
)
UPLOAD_SUFFIXES = {".gguf", ".json", ".txt", ".model", ".safetensors", ".jinja", ".tiktoken"}

SFT_ROWS = [
    {"instruction": "Türkiye'nin başkenti neresidir?", "input": None, "output": "Ankara"},
    {"instruction": "Bir haftada kaç gün vardır?", "input": None, "output": "Yedi gün"},
    {"instruction": "SSH varsayılan portu nedir?", "input": None, "output": "22"},
    {"instruction": "HTTPS varsayılan portu nedir?", "input": None, "output": "443"},
    {"instruction": "DNS hangi portu kullanır?", "input": None, "output": "53"},
    {"instruction": "Bir dakikada kaç saniye vardır?", "input": None, "output": "Altmış"},
]

STATE: dict[str, Any] = {}


def _upload(api: Api, name: str, files: list[tuple[str, Path]]) -> str:
    """Like the browser does: open a session, send the chunks in order, complete."""
    status = api.ok(
        api.post(
            "/v1/base-models/local/uploads",
            json={
                "name": name,
                "files": [{"path": rel, "size_bytes": path.stat().st_size} for rel, path in files],
            },
        ),
        201,
    )
    chunk = int(status["chunk_bytes"])
    for index, (_rel, path) in enumerate(files):
        offset = 0
        size = path.stat().st_size
        with path.open("rb") as handle:
            while offset < size:
                data = handle.read(chunk)
                response = api.put(
                    f"/v1/base-models/local/uploads/{status['id']}/files/{index}",
                    params={"offset": offset},
                    content=data,
                    headers={"Content-Type": "application/octet-stream"},
                    timeout=300,
                )
                body = api.ok(response)
                assert body["received_bytes"] == offset + len(data)
                offset = body["received_bytes"]
    done = api.ok(api.post(f"/v1/base-models/local/uploads/{status['id']}/complete"))
    return str(done["path"])


def _gguf_source(admin: Api) -> tuple[str, Path | None]:
    """(name, file to upload). If the file is None, the path on the server is used directly."""
    given = os.environ.get("AKORT_LIVE_GGUF", "").strip()
    if given:
        path = Path(given).expanduser()
        assert path.is_file(), f"AKORT_LIVE_GGUF yok: {path}"
        return path.stem, path
    listing = admin.ok(admin.get("/v1/base-models/local"))
    small = [
        item
        for item in listing["candidates"]
        if item["format"] == "gguf" and item["size_bytes"] < SMALL_GGUF_BYTES
    ]
    if not small:
        pytest.skip("kucuk bir GGUF yok: AKORT_LIVE_GGUF verin ya da model dizinine koyun")
    return str(small[0]["path"]), None


def _hf_dir() -> Path | None:
    given = os.environ.get("AKORT_LIVE_HF_DIR", "").strip()
    if given:
        return Path(given).expanduser()
    snapshots = sorted((HF_CACHE_SNAPSHOTS / "snapshots").glob("*"))
    return snapshots[-1] if snapshots else None


@pytest.fixture(scope="module")
def enabled(admin: Api) -> dict[str, Any]:
    listing = admin.ok(admin.get("/v1/base-models/local"))
    if not listing["enabled"] or not listing["uploads_enabled"]:
        pytest.skip("yerel model dizini tanimli degil (LOCAL_MODELS_DIR)")
    return listing


@pytest.fixture(scope="module")
def project(qa_project: Callable[..., dict[str, Any]], enabled: dict[str, Any]) -> dict[str, Any]:
    return qa_project("local-models")


@pytest.fixture(scope="module", autouse=True)
def _cleanup(admin: Api, researcher: Api) -> Iterator[None]:
    """Everything uploaded is deleted: session, job (with its checkpoints), catalog entry, files."""
    yield
    for session_id in STATE.get("sessions", []):
        researcher.post(f"/v1/inference/sessions/{session_id}/stop")
        wait_until(
            lambda sid=session_id: (
                researcher.get(f"/v1/inference/sessions/{sid}").json()["status"]
                in {"stopped", "failed"}
            ),
            timeout=180,
            interval=3,
            what="oturum durmasi",
        )
        researcher.delete(
            f"/v1/inference/sessions/{session_id}", json={"confirm_name": SESSION_NAME}
        )
    for job_id, name in STATE.get("jobs", []):
        admin.post(
            f"/v1/training/jobs/{job_id}/delete",
            json={"confirm_name": name, "reason": "canli test temizligi"},
        )
    for model_id, name, uploaded in STATE.get("models", []):
        response = admin.delete(
            f"/v1/base-models/{model_id}",
            json={"confirm_name": name, "reason": "canli test temizligi"},
            params={"delete_files": uploaded},
        )
        assert response.status_code in (200, 404), response.text


def test_a_gguf_is_uploaded_inspected_and_added(admin: Api, enabled: dict[str, Any]) -> None:
    name, source = _gguf_source(admin)
    started = time.monotonic()
    path = _upload(admin, name, [(source.name, source)]) if source else name
    STATE["upload_seconds"] = round(time.monotonic() - started, 1)
    preview = admin.ok(admin.post("/v1/base-models/local/inspect", json={"path": path}))
    assert preview["weights_format"] == "gguf"
    assert preview["task_types"] == ["inference"] and preview["weights_quantization"]
    assert preview["num_layers"] and preview["context_length"] > 0
    created = admin.ok(
        admin.post("/v1/base-models/local", json={"path": path, "overwrite": True}), 201
    )
    assert created["local_path"] == path
    STATE.setdefault("models", []).append(
        (created["id"], created["display_name"], source is not None)
    )
    STATE["gguf"] = created


def test_the_gguf_answers_in_a_llama_cpp_session(researcher: Api, project: dict[str, Any]) -> None:
    gguf = STATE.get("gguf")
    if gguf is None:
        pytest.skip("GGUF eklenemedi")
    options = researcher.ok(researcher.get("/v1/inference/options"))
    if "llama.cpp" not in options["engines"]:
        pytest.skip(f"llama.cpp motoru bu kurulumda yok: {options['engines']}")
    created = researcher.ok(
        researcher.post(
            "/v1/inference/sessions",
            json={
                "project_id": project["id"],
                "name": SESSION_NAME,
                "base_model_id": gguf["id"],
                "config": {"max_model_len": 2048, "max_num_seqs": 2},
                "ttl_minutes": 30,
            },
        ),
        201,
    )
    STATE.setdefault("sessions", []).append(created["id"])
    assert created["engine"] == "llama.cpp"

    def ready() -> dict[str, Any] | None:
        row = researcher.ok(researcher.get(f"/v1/inference/sessions/{created['id']}"))
        if row["status"] == "failed":
            raise AssertionError(f"oturum basarisiz: {row['error_code']} {row['error_message']}")
        return row if row["status"] == "ready" else None

    row = wait_until(ready, timeout=READY_TIMEOUT, interval=2, what="GGUF oturumu")
    base = f"/v1/inference/sessions/{row['id']}/v1"
    models = researcher.ok(researcher.get(f"{base}/models"))
    assert models["data"][0]["id"] == row["served_model_name"]
    reply = researcher.ok(
        researcher.post(
            f"{base}/chat/completions",
            json={
                "model": row["served_model_name"],
                "messages": [{"role": "user", "content": "2 + 2 kaç eder? Yalnızca sayıyı yaz."}],
                "max_tokens": 32,
                "temperature": 0,
            },
        )
    )
    choice = reply["choices"][0]["message"]
    text = (choice.get("content") or "") + (choice.get("reasoning_content") or "")
    assert text.strip(), reply
    assert reply["usage"]["completion_tokens"] > 0
    STATE["gguf_answer"] = text.strip()[:80]
    STATE["gguf_load_seconds"] = row["load_seconds"]


def test_an_hf_folder_is_uploaded_and_trains_as_a_base_model(
    admin: Api, researcher: Api, project: dict[str, Any]
) -> None:
    folder = _hf_dir()
    if folder is None or not (folder / "config.json").is_file():
        pytest.skip("kucuk bir HF klasoru yok: AKORT_LIVE_HF_DIR verin")
    files = [
        (path.name, path.resolve())
        for path in sorted(folder.iterdir())
        if path.is_file() and path.suffix.lower() in UPLOAD_SUFFIXES
    ]
    path = _upload(admin, "qa-local-hf", files)
    created = admin.ok(
        admin.post("/v1/base-models/local", json={"path": path, "overwrite": True}), 201
    )
    STATE.setdefault("models", []).append((created["id"], created["display_name"], True))
    assert created["weights_format"] == "hf" and "llm-sft" in created["task_types"]

    dataset = researcher.ok(
        researcher.post(
            "/v1/datasets",
            json={
                "project_id": project["id"],
                "name": "qa-local-sft",
                "modality": "text",
                "task_type": "llm-sft",
                "dataset_format": "instruction",
                "classification": "internal",
            },
        ),
        201,
    )
    version_id = dataset["latest_version"]["id"]
    content = ("\n".join(json.dumps(row, ensure_ascii=False) for row in SFT_ROWS) + "\n").encode()
    researcher.ok(
        researcher.post(
            f"/v1/dataset-versions/{version_id}/files",
            files={"file": ("data.jsonl", content, "application/x-ndjson")},
            data={"role": "raw"},
        ),
        201,
    )
    researcher.ok(researcher.post(f"/v1/dataset-versions/{version_id}/validate", json={}))

    def processed() -> dict[str, Any] | None:
        version = researcher.ok(researcher.get(f"/v1/dataset-versions/{version_id}"))
        assert version["status"] != "invalid", version.get("validation_errors_json")
        return version if version["status"] == "ready" else None

    wait_until(processed, timeout=600, interval=2, what="veri seti")
    config = {
        "quantization": "none",
        "max_seq_length": 128,
        "per_device_batch_size": 1,
        "gradient_accumulation_steps": 1,
        "max_steps": 2,
        "lora_r": 4,
        "lora_alpha": 8,
        "target_modules_preset": "attention",
        "gradient_checkpointing": False,
        "eval_every_n_steps": 1,
        "save_every_n_steps": 2,
        "logging_every_n_steps": 1,
        "warmup_ratio": 0.0,
        "retention": {"keep_best_n": 1, "keep_last_n": 1},
    }
    preview = researcher.ok(
        researcher.post(
            "/v1/training/tokenization-preview",
            json={
                "template_key": "llm-sft-lora",
                "config": config,
                "dataset_version_id": version_id,
                "base_model_id": created["id"],
            },
        )
    )
    job = researcher.ok(
        researcher.post(
            "/v1/training/jobs",
            json={
                "project_id": project["id"],
                "name": "qa-local-base",
                "template_key": "llm-sft-lora",
                "config": config,
                "dataset_version_id": version_id,
                "base_model_id": created["id"],
                "tokenization_preview_fingerprint": preview["fingerprint"],
            },
        ),
        201,
    )
    STATE.setdefault("jobs", []).append((job["id"], "qa-local-base"))
    done = wait_job(researcher, job["id"], timeout=2400)
    assert done["status"] == "completed", (done.get("error_code"), done.get("error_message"))
    metrics = researcher.ok(researcher.get(f"/v1/runs/{done['run']['id']}/metrics"))
    keys = {series["key"] for series in metrics}
    assert "train/loss" in keys, keys
