"""Live export tests: every target, file integrity, loadability,
Hugging Face Hub readiness gate and token scopes.

NOTHING IS PUBLISHED to the Hugging Face Hub: the `huggingface-hub` target is only tried
with a version the publish gate blocks (NOT ready), and before every attempt the test
verifies that the readiness endpoint returns `can_publish=False`.

Disk: export outputs are written to MinIO and the platform HAS NO export DELETE ENDPOINT.
If `AKORT_S3_ENDPOINT` + `AKORT_S3_ACCESS_KEY` + `AKORT_S3_SECRET_KEY`
are given, the tests delete the export objects THEY produced from the object store
after verifying them (so that large outputs do not cross the disk threshold).

    cd backend && .venv/bin/python -m pytest tests_live/test_live_exports.py -q
"""

from __future__ import annotations

import hashlib
import json
import os
import shutil
import subprocess
import tempfile
import time
import zipfile
from collections.abc import Callable, Iterator
from pathlib import Path
from typing import Any

import httpx
import pytest

from tests_live.conftest import (
    API_URL,
    Api,
    _pages,
    docker_image_exists,
    node_hardware,
    skip_when_host_ram_short,
    wait_until,
)
from tests_live.test_live_evaluation import (
    REPO_ROOT,
    create_suite,
    delete_checkpoints,
    ensure_models,
    fetch_predictions,
    harden,
    keep_checkpoints,
    run_evaluation,
)

TRAINING_PYTHON = REPO_ROOT / "training" / ".venv" / "bin" / "python"
TERMINAL = {"completed", "failed", "cancelled"}
PERF: dict[str, Any] = {}


@pytest.fixture(scope="session", autouse=True)
def _resilient_clients(admin: Api, researcher: Api, viewer: Api) -> None:
    harden(admin, researcher, viewer)


@pytest.fixture(scope="session")
def qa_models(
    request: pytest.FixtureRequest,
    researcher: Api,
    admin: Api,
    qa_project: Callable[..., dict[str, Any]],
) -> dict[str, Any]:
    models = ensure_models(researcher, qa_project)
    if not keep_checkpoints():
        request.addfinalizer(lambda: delete_checkpoints(admin, models))
    return models


@pytest.fixture(scope="module", autouse=True)
def _delete_module_exports(admin: Api, qa_models: dict[str, Any]) -> Iterator[None]:
    """The exports this module produces are deleted at the end of the module.

    This module produces ~2.5 GB of output (merged model, GGUF, Ollama, bundle).
    When it was deleted only at the end of the session, the uploads of later modules
    hit the disk threshold (507). Skipped with `AKORT_QA_KEEP=1`.
    """
    yield
    if os.environ.get("AKORT_QA_KEEP") == "1":
        return
    for export in _pages(admin, "/v1/exports", project_id=qa_models["project_id"]):
        if export.get("status") in {"queued", "preparing", "running"}:
            continue
        admin.post(
            f"/v1/exports/{export['id']}/delete",
            json={"confirm_name": f"{export['target']}-{export['id'][:8]}", "reason": "QA"},
        )


@pytest.fixture(scope="module")
def workdir() -> Iterator[Path]:
    path = Path(tempfile.mkdtemp(prefix="qa-exports-"))
    yield path
    shutil.rmtree(path, ignore_errors=True)


@pytest.fixture(scope="module", autouse=True)
def viewer_member(researcher: Api, viewer: Api, qa_models: dict[str, Any]) -> None:
    researcher.ok(
        researcher.post(
            f"/v1/projects/{qa_models['project_id']}/members", json={"email": viewer.email}
        ),
        201,
    )


# --- Helpers -----------------------------------------------------------------


def _s3_client() -> Any | None:
    endpoint = os.environ.get("AKORT_S3_ENDPOINT")
    key = os.environ.get("AKORT_S3_ACCESS_KEY")
    secret = os.environ.get("AKORT_S3_SECRET_KEY")
    if not (endpoint and key and secret):
        return None
    import boto3

    return boto3.client(
        "s3",
        endpoint_url=endpoint,
        aws_access_key_id=key,
        aws_secret_access_key=secret,
        region_name="us-east-1",
    )


def purge_export(job: dict[str, Any]) -> int:
    """Deletes the export's objects (only those this test produced). Returns deleted bytes."""
    client = _s3_client()
    if client is None:
        return 0
    prefix = f"exports/{job['model_version_id']}/{job['target']}/{job['id']}/"
    freed = 0
    paginator = client.get_paginator("list_objects_v2")
    for page in paginator.paginate(Bucket="exports", Prefix=prefix):
        for item in page.get("Contents", []):
            freed += int(item["Size"])
            client.delete_object(Bucket="exports", Key=item["Key"])
    return freed


def create_export(
    api: Api, version_id: str, target: str, config: dict[str, Any] | None = None
) -> httpx.Response:
    return api.post(
        "/v1/exports",
        json={"model_version_id": version_id, "target": target, "config": config or {}},
    )


def wait_export(api: Api, export_id: str, *, timeout: float = 3600) -> dict[str, Any]:
    def probe() -> dict[str, Any] | None:
        job = api.ok(api.get(f"/v1/exports/{export_id}"))
        return job if job["status"] in TERMINAL else None

    return wait_until(probe, timeout=timeout, interval=5, what=f"export {export_id}")


def run_export(
    api: Api, version_id: str, target: str, config: dict[str, Any] | None = None
) -> dict[str, Any]:
    started = time.monotonic()
    response = create_export(api, version_id, target, config)
    if response.status_code == 422 and "llama_cpp_not_configured" in response.text:
        # A host install (Mac) without LLAMA_CPP_DIR / LLAMA_QUANTIZE: the platform
        # says so before queueing. That is the right answer; the export itself
        # cannot be tested on this machine.
        pytest.skip(f"{target}: llama.cpp is not configured on this host")
    job = api.ok(response, 201)
    detail = wait_export(api, job["id"])
    detail["_wall_seconds"] = round(time.monotonic() - started, 1)
    return detail


# Large targets (~0.4-1 GB) are produced ONCE per version because of the disk budget;
# later runs reuse the completed export.
BIG_TARGETS = {"merged-safetensors", "gguf", "ollama-modelfile"}


def completed_export(api: Api, version_id: str, target: str) -> dict[str, Any] | None:
    listing = api.ok(api.get("/v1/exports", params={"model_version_id": version_id, "limit": 200}))
    done = [j for j in listing["items"] if j["target"] == target and j["status"] == "completed"]
    if not done:
        return None
    detail = api.ok(api.get(f"/v1/exports/{done[0]['id']}"))
    detail["_reused"] = True
    return detail


def reuse_or_run(
    api: Api, version_id: str, target: str, config: dict[str, Any] | None = None
) -> dict[str, Any]:
    if target in BIG_TARGETS:
        existing = completed_export(api, version_id, target)
        if existing is not None:
            return existing
    return run_export(api, version_id, target, config)


def skip_if_purged(api: Api, detail: dict[str, Any]) -> None:
    """Downloading an export verified in an earlier run and deleted for disk returns 404."""
    if not detail.get("_reused") or not detail.get("artifacts"):
        return
    artifact = detail["artifacts"][0]
    response = api.get(
        f"/v1/model-versions/{detail['model_version_id']}/download-url",
        params={"path": artifact["path"], "bucket": artifact["bucket"]},
    )
    if response.status_code == 404:
        pytest.skip(
            f"the {detail['target']} export ({detail['id']}) was verified earlier and deleted "
            "from the object store for the disk budget; a large export is not repeated"
        )


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def download(api: Api, version_id: str, *, path: str, bucket: str, target: Path) -> Path:
    link = api.ok(
        api.get(
            f"/v1/model-versions/{version_id}/download-url",
            params={"path": path, "bucket": bucket},
        )
    )
    assert link["curl"].startswith("curl -L -o")
    target.parent.mkdir(parents=True, exist_ok=True)
    with httpx.stream("GET", link["url"], timeout=600) as response:
        assert response.status_code == 200, response.status_code
        with target.open("wb") as handle:
            for chunk in response.iter_bytes(1024 * 1024):
                handle.write(chunk)
    assert target.stat().st_size == link["size_bytes"]
    return target


def verify_artifacts(
    api: Api, detail: dict[str, Any], directory: Path
) -> dict[str, dict[str, Path]]:
    """Downloads every artifact and compares its sha256 with the record.

    For directory artifacts the recorded sha256 is the digest of the MANIFEST; every file
    in the manifest is also downloaded and compared with its own digest.
    """
    version_id = detail["model_version_id"]
    out: dict[str, dict[str, Path]] = {}
    assert detail["artifacts"], "export completed but no artifact record"
    for artifact in detail["artifacts"]:
        local = download(
            api,
            version_id,
            path=artifact["path"],
            bucket=artifact["bucket"],
            target=directory / artifact["path"].rsplit("/", 1)[-1],
        )
        assert artifact["sha256"] and sha256_file(local) == artifact["sha256"], artifact["path"]
        files: dict[str, Path] = {artifact["name"]: local}
        if local.name == "_manifest.json":
            manifest = json.loads(local.read_text())
            prefix = artifact["path"].rsplit("/", 1)[0]
            total = 0
            for entry in manifest["files"]:
                file_path = download(
                    api,
                    version_id,
                    path=f"{prefix}/{entry['name']}",
                    bucket=artifact["bucket"],
                    target=directory / artifact["name"] / entry["name"],
                )
                assert sha256_file(file_path) == entry["sha256"], entry["name"]
                assert file_path.stat().st_size == entry["size_bytes"]
                total += entry["size_bytes"]
                files[entry["name"]] = file_path
            # The directory size is the sum of the files in the manifest (manifest excluded).
            assert artifact["size_bytes"] == total, (artifact["size_bytes"], total)
        out[artifact["name"]] = files
    return out


def record_perf(name: str, detail: dict[str, Any]) -> None:
    PERF[name] = {
        "status": detail["status"],
        "wall_seconds": detail.get("_wall_seconds"),
        "duration_seconds": detail.get("duration_seconds"),
        "sizes": {a["name"]: a["size_bytes"] for a in detail.get("artifacts") or []},
    }
    path = os.environ.get("AKORT_QA_PERF")
    if path:
        Path(path).write_text(json.dumps(PERF, indent=2))


TRAINING_IMAGE = "akort/training-base:1"


def run_training_python(code: str, *args: str, timeout: int = 600) -> str:
    """Runs the downloaded model in an interpreter INDEPENDENT of the platform.

    On the Mac, the host training environment (training/.venv); on an NVIDIA install (Arch,
    Spark) the host has no environment: the training base image, no network, on CPU.
    Existing path arguments are mounted read-only into the container.
    """
    env = {"HF_HUB_OFFLINE": "1", "TOKENIZERS_PARALLELISM": "false"}
    if TRAINING_PYTHON.exists():
        command = [str(TRAINING_PYTHON), "-c", code, *args]
        run_env: dict[str, str] | None = {**os.environ, **env}
    elif docker_image_exists(TRAINING_IMAGE):
        mounts: list[str] = []
        inner: list[str] = []
        for index, arg in enumerate(args):
            if Path(arg).exists():
                mounts += ["-v", f"{arg}:/in{index}:ro"]
                inner.append(f"/in{index}")
            else:
                inner.append(arg)
        command = ["docker", "run", "--rm", "--network", "none", *mounts]
        for key, value in env.items():
            command += ["-e", f"{key}={value}"]
        command += ["--entrypoint", "python", TRAINING_IMAGE, "-c", code, *inner]
        run_env = None
    else:
        pytest.skip(f"no training interpreter (neither training/.venv nor {TRAINING_IMAGE})")
    completed = subprocess.run(  # noqa: S603 - fixed interpreter or docker
        command,
        capture_output=True,
        text=True,
        timeout=timeout,
        env=run_env,
        check=False,
    )
    assert completed.returncode == 0, completed.stderr[-3000:]
    return completed.stdout


# --- Target list and source compatibility -----------------------------------


def test_export_targets_listing(researcher: Api) -> None:
    targets = {t["target"]: t for t in researcher.ok(researcher.get("/v1/exports/targets"))}
    assert set(targets) == {
        "adapter-only",
        "merged-safetensors",
        "gguf",
        "vllm-ready",
        "ollama-modelfile",
        "bundle-zip",
        "huggingface-hub",
    }
    assert targets["merged-safetensors"]["requires_gpu"] is True
    assert targets["bundle-zip"]["requires_gpu"] is False
    assert targets["gguf"]["options"]["quantizations"] == ["F16", "Q8_0", "Q5_K_M", "Q4_K_M"]


def test_targets_rejected_for_classifier(researcher: Api, qa_models: dict[str, Any]) -> None:
    clf = qa_models["clf_version_id"]
    for target in ("adapter-only", "merged-safetensors", "gguf", "ollama-modelfile"):
        response = create_export(researcher, clf, target)
        assert response.status_code == 422, (target, response.text)
        assert "target_requires_adapter" in response.text
    response = create_export(researcher, clf, "vllm-ready")
    # vLLM verification requires CUDA: on the host worker (local-process) the target is
    # rejected FIRST because of the machine; on NVIDIA because of the model type. vllm-ready
    # merges the adapter (ADAPTER_DEPENDENT_TARGETS): the adapter check comes before the
    # causal LM check (measured on Arch: target_requires_adapter).
    assert response.status_code == 422, response.text
    assert response.json()["code"] in {
        "target_requires_adapter",
        "target_requires_causal_lm",
        "target_not_supported_on_host",
    }


def test_invalid_gguf_quantization(researcher: Api, qa_models: dict[str, Any]) -> None:
    response = create_export(
        researcher, qa_models["sft_version_id"], "gguf", {"quantizations": ["Q2_K"]}
    )
    assert response.status_code == 422 and "invalid_gguf_quantization" in response.text


def test_viewer_cannot_export(viewer: Api, qa_models: dict[str, Any]) -> None:
    response = create_export(viewer, qa_models["sft_version_id"], "adapter-only")
    assert response.status_code == 403
    listing = viewer.ok(viewer.get("/v1/exports", params={"project_id": qa_models["project_id"]}))
    assert "items" in listing


# --- Targets -----------------------------------------------------------------


def test_adapter_only_export(researcher: Api, qa_models: dict[str, Any], workdir: Path) -> None:
    detail = run_export(researcher, qa_models["sft_version_id"], "adapter-only")
    record_perf("adapter-only", detail)
    assert detail["status"] == "completed", (detail.get("error_message"), detail.get("log_tail"))
    assert detail["requires_gpu"] is False
    assert detail["tool_versions_json"].get("peft")
    files = verify_artifacts(researcher, detail, workdir / "adapter")["adapter"]
    names = set(files)
    assert {"adapter_config.json", "adapter_model.safetensors", "README.md"} <= names
    assert "LICENSE_NOTICE.txt" in names
    assert not names & {"optimizer.pt", "scheduler.pt", "rng_state.pth", "trainer_state.json"}
    assert "Apache-2.0" in files["LICENSE_NOTICE.txt"].read_text()
    config = json.loads(files["adapter_config.json"].read_text())
    assert config["r"] == 8 and "Qwen2.5-0.5B" in config["base_model_name_or_path"]
    purge_export(detail)


def test_duplicate_running_export_is_rejected(researcher: Api, qa_models: dict[str, Any]) -> None:
    version = qa_models["sft_version_id"]
    first = researcher.ok(create_export(researcher, version, "bundle-zip"), 201)
    second = create_export(researcher, version, "bundle-zip")
    # If the first job is still queued, the second must be rejected.
    state = researcher.ok(researcher.get(f"/v1/exports/{first['id']}"))["status"]
    if state in {"queued", "preparing", "running"}:
        assert second.status_code == 409 and "export_already_running" in second.text
    detail = wait_export(researcher, first["id"])
    record_perf("bundle-zip (sft)", detail)
    assert detail["status"] == "completed", detail.get("error_message")
    purge_export(detail)
    if second.status_code == 201:
        purge_export(wait_export(researcher, second.json()["id"]))
    # A finished export cannot be cancelled.
    response = researcher.post(f"/v1/exports/{first['id']}/cancel")
    assert response.status_code == 409 and "export_terminal" in response.text


def test_bundle_zip_classifier_loads_and_reproduces_predictions(
    researcher: Api, qa_models: dict[str, Any], workdir: Path
) -> None:
    version = qa_models["clf_version_id"]
    detail = run_export(researcher, version, "bundle-zip")
    record_perf("bundle-zip (clf)", detail)
    assert detail["status"] == "completed", (detail.get("error_message"), detail.get("log_tail"))
    files = verify_artifacts(researcher, detail, workdir / "bundle")
    (archive,) = [paths[name] for name, paths in files.items() for name in [name]]
    extracted = workdir / "bundle" / "x"
    with zipfile.ZipFile(archive) as bundle:
        names = set(bundle.namelist())
        bundle.extractall(extracted)
    assert {"MANIFEST.json", "README.md", "MODEL_CARD.md", "metrics.json"} <= names
    assert {"training_config.json", "LICENSE_NOTICE.txt", "model/config.json"} <= names
    assert not any(n.endswith(("optimizer.pt", "scheduler.pt", "rng_state.pth")) for n in names)
    manifest = json.loads((extracted / "MANIFEST.json").read_text())
    for entry in manifest["files"]:
        assert sha256_file(extracted / entry["name"]) == entry["sha256"], entry["name"]
    assert "AutoModelForSequenceClassification" in (extracted / "README.md").read_text()

    # The model in the bundle must produce the SAME predictions as the evaluation did.
    suite = create_suite(
        researcher,
        qa_models["project_id"],
        name="qa-bundle-check",
        task_type="text-classification",
        dataset_version_id=qa_models["clf_dataset_version_id"],
        metric_config={"split": "test", "max_samples": 16},
    )
    evaluation = run_evaluation(researcher, suite["id"], version, baseline="none")
    assert evaluation["status"] == "completed", evaluation.get("error_message")
    predictions = fetch_predictions(researcher, version, evaluation["id"])
    texts = [p["text"] for p in predictions]
    code = (
        "import json,sys,torch\n"
        "from transformers import AutoTokenizer, AutoModelForSequenceClassification\n"
        "d=sys.argv[1]; texts=json.loads(sys.argv[2])\n"
        "tok=AutoTokenizer.from_pretrained(d); m=AutoModelForSequenceClassification"
        ".from_pretrained(d).eval()\n"
        "enc=tok(texts,truncation=True,padding=True,max_length=256,return_tensors='pt')\n"
        "with torch.no_grad(): p=torch.softmax(m(**enc).logits,-1)\n"
        "print(json.dumps([[m.config.id2label[int(r.argmax())], float(r[-1])] for r in p]))\n"
    )
    output = run_training_python(code, str(extracted / "model"), json.dumps(texts))
    reproduced = json.loads(output.strip().splitlines()[-1])
    assert [r[0] for r in reproduced] == [p["y_pred"] for p in predictions]
    for (_, score), p in zip(reproduced, predictions, strict=True):
        assert abs(score - p["y_score"]) < 1e-3
    purge_export(detail)


CANCEL: dict[str, Any] = {}


def test_cancel_running_export(researcher: Api, qa_models: dict[str, Any]) -> None:
    """A running export can be cancelled (guide 5.13). Merging takes long enough."""
    if completed_export(researcher, qa_models["sft_version_id"], "merged-safetensors"):
        pytest.skip("a merged export already exists; a ~1 GB export is not repeated")
    started = time.monotonic()
    job = researcher.ok(
        create_export(researcher, qa_models["sft_version_id"], "merged-safetensors"), 201
    )

    def running() -> dict[str, Any] | None:
        body = researcher.ok(researcher.get(f"/v1/exports/{job['id']}"))
        return body if body["status"] in {"running", *TERMINAL} else None

    state = wait_until(running, timeout=1800, interval=1, what="export running")
    CANCEL["state_at_cancel"] = state["status"]
    if state["status"] != "running":
        pytest.skip(f"export finished before the cancel: {state['status']}")
    response = researcher.post(f"/v1/exports/{job['id']}/cancel")
    assert response.status_code == 200, response.text
    detail = wait_export(researcher, job["id"])
    detail["_wall_seconds"] = round(time.monotonic() - started, 1)
    CANCEL["detail"] = detail
    assert detail["status"] in {"cancelled", "completed", "failed"}


def test_cancelled_export_does_not_complete() -> None:
    detail = CANCEL.get("detail")
    if detail is None:
        pytest.skip("the cancel attempt could not be made")
    assert detail["status"] == "cancelled", detail["status"]


def test_merged_safetensors_export(
    researcher: Api, qa_models: dict[str, Any], workdir: Path
) -> None:
    detail = CANCEL.get("detail")
    if not detail or detail["status"] != "completed":
        detail = reuse_or_run(researcher, qa_models["sft_version_id"], "merged-safetensors")
    record_perf("merged-safetensors", detail)
    skip_if_purged(researcher, detail)
    assert detail["status"] == "completed", (detail.get("error_message"), detail.get("log_tail"))
    assert detail["requires_gpu"] is True
    files = verify_artifacts(researcher, detail, workdir / "merged")["merged"]
    names = set(files)
    assert {"config.json", "generation_config.json", "tokenizer.json"} <= names
    assert "tokenizer_config.json" in names
    assert any(n.endswith(".safetensors") for n in names)
    config = json.loads(files["config.json"].read_text())
    assert config["model_type"] == "qwen2"
    tokenizer_config = json.loads(files["tokenizer_config.json"].read_text())
    # transformers >= 4.43 writes the template to a separate `chat_template.jinja` file.
    assert tokenizer_config.get("chat_template") or "chat_template.jinja" in names
    code = (
        "import sys,torch\n"
        "from transformers import AutoTokenizer, AutoModelForCausalLM\n"
        "d=sys.argv[1]; tok=AutoTokenizer.from_pretrained(d)\n"
        "m=AutoModelForCausalLM.from_pretrained(d, dtype=torch.float32).eval()\n"
        "msgs=[{'role':'user','content':'SQL enjeksiyonu nedir?'}]\n"
        # In transformers 5, apply_chat_template(tokenize=True) returns a dict.
        "ids=tok.apply_chat_template(msgs,add_generation_prompt=True,return_tensors='pt',"
        "return_dict=True)\n"
        "out=m.generate(**ids,max_new_tokens=8,do_sample=False)\n"
        "print(repr(tok.decode(out[0][ids['input_ids'].shape[1]:],skip_special_tokens=True)))\n"
    )
    text = run_training_python(code, str(workdir / "merged" / "merged"))
    assert text.strip() not in ("", "''")
    purge_export(detail)


GGUF_IMAGE = "akort/export-gguf:1"


def _llama_generate(model: Path) -> str:
    """Loads the GGUF with llama.cpp and has it generate a few tokens.

    If the host has no llama.cpp (Arch, Spark), the converter image's own llama-simple
    is used: the same llama.cpp commit, on CPU.
    """
    binary = shutil.which("llama-simple") or shutil.which("llama-cli")
    if binary is not None:
        command = (
            [binary, "-m", str(model), "-n", "8", "Merhaba, SQL enjeksiyonu"]
            if binary.endswith("llama-simple")
            else [binary, "-m", str(model), "-n", "8", "-p", "Merhaba", "-no-cnv", "--simple-io"]
        )
    elif docker_image_exists(GGUF_IMAGE):
        command = [
            "docker",
            "run",
            "--rm",
            "--network",
            "none",
            "-v",
            f"{model.parent}:/model:ro",
            "--entrypoint",
            "/opt/llama.cpp/build/bin/llama-simple",
            GGUF_IMAGE,
            "-m",
            f"/model/{model.name}",
            "-n",
            "8",
            "Merhaba, SQL enjeksiyonu",
        ]
    else:
        pytest.skip(f"no llama.cpp binary (neither on the host nor in the {GGUF_IMAGE} image)")
    completed = subprocess.run(  # noqa: S603 - only the llama.cpp binary
        command, capture_output=True, text=True, timeout=300, check=False
    )
    assert completed.returncode == 0, completed.stderr[-2000:]
    return completed.stdout + completed.stderr


def test_gguf_export_loads_in_llama_cpp(
    researcher: Api, qa_models: dict[str, Any], workdir: Path
) -> None:
    detail = reuse_or_run(
        researcher, qa_models["sft_version_id"], "gguf", {"quantizations": ["Q4_K_M"]}
    )
    record_perf("gguf Q4_K_M", detail)
    skip_if_purged(researcher, detail)
    assert detail["status"] == "completed", (detail.get("error_message"), detail.get("log_tail"))
    assert detail["tool_versions_json"].get("llama_cpp_commit") not in (None, "", "unknown")
    files = verify_artifacts(researcher, detail, workdir / "gguf")
    assert set(files) == {"model-Q4_K_M.gguf"}
    model = files["model-Q4_K_M.gguf"]["model-Q4_K_M.gguf"]
    assert model.read_bytes()[:4] == b"GGUF"
    output = _llama_generate(model)
    assert "error" not in output.lower().split("llama_perf")[0][-200:]
    purge_export(detail)


def test_ollama_modelfile_export(researcher: Api, qa_models: dict[str, Any], workdir: Path) -> None:
    detail = reuse_or_run(
        researcher,
        qa_models["sft_version_id"],
        "ollama-modelfile",
        {"quantizations": ["Q4_K_M"], "system_prompt": "Kisa yanit ver."},
    )
    record_perf("ollama-modelfile", detail)
    skip_if_purged(researcher, detail)
    assert detail["status"] == "completed", (detail.get("error_message"), detail.get("log_tail"))
    files = verify_artifacts(researcher, detail, workdir / "ollama")
    assert set(files) == {"model-Q4_K_M.gguf", "Modelfile"}
    modelfile = files["Modelfile"]["Modelfile"].read_text()
    assert modelfile.splitlines()[0] == "FROM ./model-Q4_K_M.gguf"
    assert "PARAMETER temperature 0.7" in modelfile
    assert 'SYSTEM """Kisa yanit ver."""' in modelfile
    assert "Apache-2.0" in modelfile
    # When the Modelfile and the GGUF are downloaded to the same directory, the FROM path
    # must resolve.
    assert (files["Modelfile"]["Modelfile"].parent / "model-Q4_K_M.gguf").exists()
    purge_export(detail)


VLLM: dict[str, Any] = {}


def test_vllm_ready_verifies_on_cuda_or_fails_clearly(
    researcher: Api, qa_models: dict[str, Any]
) -> None:
    """On a CUDA node the model opens in vLLM; on the Mac a CLEAR error at create or in the job."""
    hardware = node_hardware(researcher, qa_models["project_id"])
    response = create_export(researcher, qa_models["sft_version_id"], "vllm-ready")
    VLLM["create_status"] = response.status_code
    if hardware.get("backend") == "cuda":
        VLLM["cuda"] = True
        assert response.status_code == 201, response.text
        detail = wait_export(researcher, response.json()["id"])
        VLLM["detail"] = detail
        record_perf("vllm-ready", detail)
        if detail["status"] == "failed":
            skip_when_host_ram_short(detail.get("error_code"), detail.get("error_message"))
        assert detail["status"] == "completed", (
            detail.get("error_message"),
            detail.get("log_tail"),
        )
        purge_export(detail)
        return
    if response.status_code != 201:
        assert response.status_code in (409, 422) and "vllm" in response.text.lower()
        return
    detail = wait_export(researcher, response.json()["id"])
    VLLM["detail"] = detail
    record_perf("vllm-ready", detail)
    assert detail["status"] == "failed"
    message = f"{detail.get('error_code')} {detail.get('error_message')}".lower()
    assert "local-process" in message or "cuda" in message or "vllm" in message, message


def test_vllm_ready_rejected_before_queue() -> None:
    if "create_status" not in VLLM:
        pytest.skip("the vllm attempt did not run")
    if VLLM.get("cuda"):
        pytest.skip("CUDA node: vllm-ready is queued and runs")
    assert VLLM["create_status"] in (409, 422)


# --- Hugging Face Hub: readiness and blocks only ------------------------------


def test_publish_readiness_blocks_incomplete_version(
    researcher: Api, qa_models: dict[str, Any]
) -> None:
    version = qa_models["sft_version_id"]
    readiness = researcher.ok(researcher.get(f"/v1/exports/publish-readiness/{version}"))
    assert readiness["can_publish"] is False
    codes = {b["code"]: b for b in readiness["blockers"]}
    assert codes["dossier_incomplete"]["severity"] == "error"
    assert codes["dossier_incomplete"]["detail"]["missing_items"]
    assert "hf_token_missing" not in codes  # token is defined in the vault
    assert "base_license_unknown" not in codes
    assert codes["version_not_validated"]["severity"] == "warning"
    assert readiness["available_sources"][0] == "adapter"


def test_hub_export_attempt_is_blocked_and_creates_no_job(
    researcher: Api, qa_models: dict[str, Any]
) -> None:
    version = qa_models["sft_version_id"]
    readiness = researcher.ok(researcher.get(f"/v1/exports/publish-readiness/{version}"))
    # SECURITY: NEVER tried with a ready version.
    assert readiness["can_publish"] is False
    response = create_export(
        researcher,
        version,
        "huggingface-hub",
        {"repo_id": "qa-akort-never/never-published", "private": True},
    )
    assert response.status_code == 409 and "dossier_incomplete" in response.text
    body = response.json()
    assert body["detail"]["blockers"]
    jobs = researcher.ok(researcher.get("/v1/exports", params={"model_version_id": version}))
    assert not [j for j in jobs["items"] if j["target"] == "huggingface-hub"]


def test_publish_readiness_for_mock_version(admin: Api) -> None:
    """The mock version in the demo project (READ only)."""
    projects = admin.ok(admin.get("/v1/projects", params={"limit": 200}))["items"]
    mock_version = None
    for project in projects:
        listing = admin.get(
            "/v1/model-versions", params={"project_id": project["id"], "limit": 200}
        )
        if listing.status_code != 200:
            continue
        mock_version = next((v for v in listing.json()["items"] if v["is_mock"]), None)
        if mock_version:
            break
    if mock_version is None:
        pytest.skip("no mock version")
    readiness = admin.ok(admin.get(f"/v1/exports/publish-readiness/{mock_version['id']}"))
    codes = {b["code"] for b in readiness["blockers"]}
    assert readiness["can_publish"] is False and "mock_version_not_allowed" in codes


def test_publish_sources_match_template(researcher: Api, qa_models: dict[str, Any]) -> None:
    readiness = researcher.ok(
        researcher.get(f"/v1/exports/publish-readiness/{qa_models['clf_version_id']}")
    )
    assert "adapter" not in readiness["available_sources"]


# --- Token scopes ------------------------------------------------------------


def _token(api: Api, name: str, scopes: list[str]) -> dict[str, Any]:
    return api.ok(
        api.post("/v1/api-tokens", json={"name": name, "scopes": scopes, "lifetime_days": 1}), 201
    )


def _as_token(raw: str) -> httpx.Client:
    return httpx.Client(base_url=API_URL, timeout=60, headers={"Authorization": f"Bearer {raw}"})


def test_api_token_scopes_for_exports(
    researcher: Api, admin: Api, viewer: Api, qa_models: dict[str, Any]
) -> None:
    version = qa_models["sft_version_id"]
    body = {
        "model_version_id": version,
        "target": "gguf",
        # Invalid quantization: 422 if the scope check passes, 403 if it does not.
        "config": {"quantizations": ["Q2_K"]},
    }
    created: list[tuple[Api, dict[str, Any]]] = []
    try:
        read = _token(researcher, "qa-evalexp-read", ["read"])
        train = _token(researcher, "qa-evalexp-train", ["training:write"])
        models = _token(researcher, "qa-evalexp-models", ["models:write", "read"])
        admin_models = _token(admin, "qa-evalexp-admin-models", ["models:write", "read"])
        created += [(researcher, read), (researcher, train), (researcher, models)]
        created.append((admin, admin_models))
        assert "token" in read and read["token"].startswith("akt_")

        with _as_token(read["token"]) as client:
            assert client.get(f"/v1/model-versions/{version}").status_code == 200
            response = client.post("/v1/exports", json=body)
            assert response.status_code == 403, response.text
        with _as_token(train["token"]) as client:
            response = client.post("/v1/exports", json=body)
            assert response.status_code == 403, response.text
        with _as_token(models["token"]) as client:
            response = client.post("/v1/exports", json=body)
            assert response.status_code == 422 and "invalid_gguf_quantization" in response.text
            # Starting an evaluation requires training:write.
            response = client.post(
                "/v1/evaluation-runs", json={"suite_id": version, "model_version_id": version}
            )
            assert response.status_code == 403
            # Approvals and token management cannot be done with a token.
            response = client.post(f"/v1/approval-requests/{version}/approve", json={})
            assert response.status_code == 403 and "api_token_not_allowed" in response.text
            assert client.get("/v1/api-tokens").status_code == 403
        with _as_token(admin_models["token"]) as client:
            # An admin's token is NOT an admin.
            response = client.put(
                f"/v1/projects/{qa_models['project_id']}/governance",
                json={"require_two_person": True},
            )
            assert response.status_code == 403
        # A viewer can only get a 'read' token.
        response = viewer.post(
            "/v1/api-tokens", json={"name": "qa-evalexp-viewer", "scopes": ["models:write"]}
        )
        assert response.status_code == 422 and "token_scope_exceeds_role" in response.text
        # The listing does not return the token itself.
        listing = researcher.ok(researcher.get("/v1/api-tokens"))
        assert all("token" not in item for item in listing)
    finally:
        for owner, token in created:
            owner.post(
                f"/v1/api-tokens/{token['id']}/revoke",
                json={"confirm_name": token["name"], "reason": "QA temizligi"},
            )
    for _, token in created:
        with _as_token(token["token"]) as client:
            response = client.get(f"/v1/model-versions/{version}")
            assert response.status_code == 401 and "api_token_revoked" in response.text
