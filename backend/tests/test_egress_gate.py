"""Creation gate for evaluation, export and RAG jobs when network egress is off.

The training preflight said so when the model could not be loaded without
internet; the other jobs were queued and failed in the container with "model
could not be downloaded". The same rule is now applied BEFORE the job is CREATED.
"""

from __future__ import annotations

import ast
import uuid
from pathlib import Path
from typing import Any

import pytest

from .conftest import requires_docker

ROOT = Path(__file__).resolve().parents[2]


def _offline(monkeypatch: pytest.MonkeyPatch, hf_home: Path) -> None:
    from app.core.config import settings

    monkeypatch.setattr(settings, "allow_training_egress", False)
    monkeypatch.setattr(settings, "compute_provider", "local-docker")
    monkeypatch.setattr(settings, "hf_home", str(hf_home))
    monkeypatch.setattr(settings, "training_hf_cache_volume", "akort_hf-cache")


def _cache(hf_home: Path, repo_id: str) -> None:
    from app.compute.egress import hf_cache_model_dir

    snapshot = hf_cache_model_dir(hf_home, repo_id) / "snapshots" / "abc123"
    snapshot.mkdir(parents=True)
    (snapshot / "config.json").write_text("{}")


async def test_uncached_model_is_rejected_and_cached_one_passes(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    from app.core.errors import ValidationError
    from app.services import egress_gate

    _offline(monkeypatch, tmp_path)
    with pytest.raises(ValidationError) as caught:
        await egress_gate.assert_models_available_offline(
            [("org/onbellekte-yok", None)], purpose="evaluation"
        )
    assert caught.value.code == "egress_model_not_cached"
    assert caught.value.detail["purpose"] == "evaluation"

    _cache(tmp_path, "org/onbellekte-var")
    await egress_gate.assert_models_available_offline(
        [("org/onbellekte-var", None)], purpose="evaluation"
    )
    # A local path in the catalog is not downloaded; the gate does not apply.
    await egress_gate.assert_models_available_offline(
        [("org/onbellekte-yok", "/srv/modeller/x")], purpose="export"
    )


async def test_gate_is_a_no_op_when_egress_is_allowed(monkeypatch: pytest.MonkeyPatch) -> None:
    from app.core.config import settings
    from app.services import egress_gate

    monkeypatch.setattr(settings, "allow_training_egress", True)
    await egress_gate.assert_models_available_offline(
        [("org/onbellekte-yok", None)], purpose="evaluation"
    )


def test_base_model_targets_match_the_export_handlers() -> None:
    """The export scripts that load the base model and the gate's target list must stay equal."""
    from app.services.exports import BASE_MODEL_TARGETS

    tree = ast.parse((ROOT / "training/export/export.py").read_text(encoding="utf-8"))
    handlers: dict[str, str] = {}
    for node in ast.walk(tree):
        if (
            isinstance(node, ast.Assign)
            and any(isinstance(t, ast.Name) and t.id == "HANDLERS" for t in node.targets)
            and isinstance(node.value, ast.Dict)
        ):
            for key, value in zip(node.value.keys, node.value.values, strict=True):
                assert isinstance(key, ast.Constant) and isinstance(value, ast.Constant)
                handlers[str(key.value)] = str(value.value)
    loads_base = set()
    for target, module in handlers.items():
        source = (ROOT / "training" / (module.replace(".", "/") + ".py")).read_text("utf-8")
        # adapter-only is also in merge_export but does not load the base model; vllm_export
        # loads the base model via export_merged (indirectly).
        uses_base = 'spec["base_model"]' in source or "export_merged(" in source
        if uses_base and target != "adapter-only":
            loads_base.add(target)
    assert {str(t) for t in BASE_MODEL_TARGETS} == loads_base


@requires_docker
@pytest.mark.integration
async def test_rag_index_with_uncached_hub_model_is_rejected_before_queueing(
    client: Any,
    seeded: dict[str, Any],
    admin_headers: dict[str, str],
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    from .test_rag_model_version import _corpus

    corpus_id = await _corpus(client, admin_headers, str(seeded["project_id"]))
    _offline(monkeypatch, tmp_path)
    response = await client.post(
        f"/api/v1/rag/corpora/{corpus_id}/indexes",
        json={"label": f"cevrimdisi-{uuid.uuid4().hex[:4]}", "model_ref": "org/onbellekte-yok"},
        headers=admin_headers,
    )
    assert response.status_code == 422, response.text
    assert response.json()["code"] == "egress_model_not_cached"
    indexes = await client.get(f"/api/v1/rag/corpora/{corpus_id}/indexes", headers=admin_headers)
    assert all(row["label"].startswith("cevrimdisi") is False for row in indexes.json())
