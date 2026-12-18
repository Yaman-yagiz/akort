"""Every template must have a packaged output path (B13).

Measured in the end-to-end test: five of the six export targets needed either
a LoRA adapter or a causal LM. For a BERT classifier, ViT, Whisper or a
tabular model all that was left was PUBLISHING to the Hugging Face Hub - so
the way to get a model on the internal network as a package was "upload it to
the internet first". Eight of the twelve templates were affected.

The weights were not locked in: they could be downloaded one by one from the
Files tab (12 files for one run). What was missing was a SINGLE deliverable
package.
"""

from __future__ import annotations

import pytest
from app.models.enums import ExportTarget
from app.services.exports import (
    ADAPTER_DEPENDENT_TARGETS,
    CAUSAL_LM_TARGETS,
    EXPORT_IMAGES,
    queue_for_target,
)
from app.templates import all_templates

# Targets that go out to the network. The answer to "how do I get my model"
# cannot be "upload it to the internet first".
NETWORK_TARGETS = frozenset({ExportTarget.HF_HUB})


def _offline_targets_for(spec) -> list[ExportTarget]:
    """Targets that can be produced locally for this template's output."""
    usable = []
    for target in ExportTarget:
        if target in NETWORK_TARGETS:
            continue
        if target in ADAPTER_DEPENDENT_TARGETS and not spec.produces_adapter:
            continue
        if target in CAUSAL_LM_TARGETS and not spec.produces_causal_lm:
            continue
        usable.append(target)
    return usable


@pytest.mark.parametrize("spec", list(all_templates()), ids=lambda s: s.key)
def test_every_template_has_an_offline_packaged_output(spec) -> None:
    if spec.key == "evaluation-only":
        pytest.skip("The evaluation template does not produce a model.")
    usable = _offline_targets_for(spec)
    assert usable, (
        f"{spec.key}: no packaged output without going online. "
        "Publishing to the Hub must not be the user's only option."
    )


def test_the_bundle_target_works_for_everything() -> None:
    """The packaged archive REQUIRES nothing: its input is a checkpoint directory."""
    target = ExportTarget.BUNDLE_ZIP
    assert target not in ADAPTER_DEPENDENT_TARGETS
    assert target not in CAUSAL_LM_TARGETS
    assert target not in NETWORK_TARGETS
    assert queue_for_target(target) == "cpu", "Packaging needs no GPU"


def test_every_target_has_an_image() -> None:
    """A target without an image would be queued and fail at the container stage."""
    missing = [str(t) for t in ExportTarget if t not in EXPORT_IMAGES]
    assert not missing, f"target without a defined image: {missing}"


def test_every_target_has_a_handler_in_the_container() -> None:
    """If the schema and the container's target list diverge, it hits 'unknown target'."""
    import ast
    from pathlib import Path

    source = (Path(__file__).resolve().parents[2] / "training" / "export" / "export.py").read_text(
        encoding="utf-8"
    )
    tree = ast.parse(source)
    handlers: dict[str, str] = {}
    for node in ast.walk(tree):
        if isinstance(node, ast.Assign) and getattr(node.targets[0], "id", "") == "HANDLERS":
            handlers = {
                ast.literal_eval(key): ast.literal_eval(value)
                for key, value in zip(node.value.keys, node.value.values, strict=False)
            }
    assert handlers, "HANDLERS not found"
    missing = [str(t) for t in ExportTarget if str(t) not in handlers]
    assert not missing, f"target without a handler in the container: {missing}"


async def test_every_target_is_listed_for_the_user() -> None:
    """A target that is implemented but not in the menu is the same as a missing target.

    NOTE: `asyncio.run()` is NOT USED here. It closes the session-scoped event
    loop and breaks every async test that runs AFTER it - my first version was
    exactly like that and 38 tests failed. All of them were in files that come
    after this one; what showed up was the ordering, not the bug itself.
    """
    from app.api.v1.exports import list_targets

    listed = {row["target"] for row in await list_targets(None)}
    missing = [str(t) for t in ExportTarget if str(t) not in listed]
    assert not missing, f"target not offered to the user: {missing}"


def test_the_bundle_refuses_an_empty_checkpoint_loudly() -> None:
    """Producing an empty package and saying 'successful' is worse than failing."""
    import inspect
    import sys
    from pathlib import Path

    sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "training"))
    source = (
        Path(__file__).resolve().parents[2] / "training" / "export" / "bundle_export.py"
    ).read_text(encoding="utf-8")
    assert "if copied == 0:" in source
    assert "raise RuntimeError" in source
    assert inspect is not None


def test_training_state_files_are_left_out_of_the_bundle() -> None:
    """`optimizer.pt` alone can be larger than the weights."""
    from pathlib import Path

    source = (
        Path(__file__).resolve().parents[2] / "training" / "export" / "bundle_export.py"
    ).read_text(encoding="utf-8")
    assert "is_deliverable(path.name)" in source


# --- Provider mapping --------------------------------------------------------

# Targets that CANNOT RUN on the `local-process` (Apple Silicon host) path, and why.
HOST_UNSUPPORTED = {
    ExportTarget.VLLM_READY: "The vLLM loadability check needs CUDA.",
}


def test_every_target_is_mapped_or_refused_by_name_on_the_host() -> None:
    """Adding a new target touches FOUR places; if one is forgotten the job is
    queued and fails at the container stage.

    It happened live: `bundle-zip` was added to the enum, the image list, the
    container handler and the menu - the `local_process` mapping was
    forgotten. Result: "'export-bundle-zip' sablonu local-process ile
    calistirilamaz". The rejection message was correct but the user SAW the
    target in the menu.
    """
    from app.compute.local_process import _TEMPLATE_DIRECTORIES as TEMPLATE_DIRECTORIES

    missing = []
    for target in ExportTarget:
        if target in HOST_UNSUPPORTED:
            continue
        if f"export-{target}" not in TEMPLATE_DIRECTORIES:
            missing.append(str(target))
    assert not missing, f"target without a local-process mapping: {missing}"


def test_host_exclusions_carry_a_reason() -> None:
    for target, reason in HOST_UNSUPPORTED.items():
        assert len(reason) > 20, f"reason for {target} is too thin"
