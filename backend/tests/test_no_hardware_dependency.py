"""The platform must NOT be tied to a specific GPU.

The RTX 4060 used to be privileged: with `is_reference=True` it counted as the
target in the profile list, the `DEFAULT_HARDWARE_PROFILE` and `GPU_NAME` defaults
pointed to that card, and the verification records in the catalog were pinned to it.

A user on another machine saw the capacity of someone else's card, not their own -
and took the "verified on this GPU" badge as their own guarantee. Selling
unmeasured confidence is in the same class as a made-up metric.

Hardware is now MEASURED. Without a measurement the fallback profile is used, and
the response shows that it is an ASSUMPTION.
"""

from __future__ import annotations

import ast
from pathlib import Path

from app.core.config import Settings
from app.services.hardware import PROFILES, fallback_profile

REPO = Path(__file__).resolve().parents[2]

# Places where mentioning a specific card name is legitimate, and why.
# These are not a dependency but a record of ORIGIN or an EXAMPLE.
ALLOWED_MENTIONS = {
    "backend/app/seed/models_catalog.py": (
        "A record of which hardware the catalog measurements were taken on. "
        "Not a target but history: compared with the machine when it is read."
    ),
}


def test_no_profile_is_the_platform_target() -> None:
    """Only the FALLBACK profile is marked; no product is privileged."""
    marked = [p for p in PROFILES if p.is_fallback]
    assert len(marked) == 1
    assert marked[0] is fallback_profile()
    assert not marked[0].vendor, "the fallback must not be a specific vendor's product"


def test_the_fallback_declares_itself_an_assumption() -> None:
    """An assumption cannot be presented as if it were measured."""
    profile = fallback_profile()
    payload = profile.to_dict()
    assert payload["is_fallback"] is True
    assert "assumption" in " ".join(note.text for note in profile.notes).lower()


def test_settings_do_not_hardcode_a_card() -> None:
    """Defaults are empty: empty = measure, do not pin."""
    defaults = Settings.model_fields
    assert defaults["gpu_name"].default == ""
    assert defaults["default_hardware_profile"].default == ""


def test_the_active_profile_is_resolved_at_runtime() -> None:
    """The resolution order must be written in code: choice -> measurement -> fallback."""
    import inspect

    from app.services import hardware

    source = inspect.getsource(hardware.resolve_active_profile)
    assert "configured" in source
    assert "detected_profile" in source
    assert '"fallback"' in source
    # Order matters: an explicit choice must come before measurement, measurement before fallback.
    assert source.index("configured") < source.index("detected_profile")
    assert source.index("detected_profile") < source.index('"fallback"')


def test_verification_is_computed_against_the_live_machine() -> None:
    """ "Verified on this GPU" is NOT STORED in the record; it is computed.

    A stored flag silently becomes wrong when the machine changes.
    """
    import inspect

    from app.api.v1 import base_models

    source = inspect.getsource(base_models)
    assert "active_accelerator_name()" in source
    assert "BaseModelCatalog.verified_gpu_model == active_gpu" in source


def _docstrings(tree: ast.AST) -> set[int]:
    """IDs of docstring nodes.

    MENTIONING a card name in comment and docstring text is allowed -
    there we tell the history. What is forbidden is the card entering BEHAVIOUR.
    """
    found: set[int] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Module | ast.ClassDef | ast.FunctionDef | ast.AsyncFunctionDef):
            body = getattr(node, "body", [])
            if (
                body
                and isinstance(body[0], ast.Expr)
                and isinstance(body[0].value, ast.Constant)
                and isinstance(body[0].value.value, str)
            ):
                found.add(id(body[0].value))
    return found


def test_no_specific_card_drives_behaviour() -> None:
    """A specific card name must not appear as a string in CODE.

    Comments and docstrings excepted: telling the history there is legitimate.
    What is forbidden is the card living in a decision, a default or text
    shown to the user.

    The exemption list carries a rationale; it cannot be left empty.
    """
    offenders: list[str] = []
    for path in (REPO / "backend" / "app").rglob("*.py"):
        relative = path.relative_to(REPO).as_posix()
        if relative in ALLOWED_MENTIONS:
            continue
        source = path.read_text(encoding="utf-8")
        if "4060" not in source:
            continue
        tree = ast.parse(source)
        docs = _docstrings(tree)
        for node in ast.walk(tree):
            if (
                isinstance(node, ast.Constant)
                and isinstance(node.value, str)
                and "4060" in node.value
                and id(node) not in docs
                # The profile catalog is a list of OPTIONS: the card being there
                # is not a dependency but supported hardware.
                and relative != "backend/app/services/hardware.py"
            ):
                offenders.append(f"{relative}:{node.lineno}")
    assert not offenders, f"places where the card drives behaviour: {offenders}"


def test_the_catalogue_entry_is_only_an_option() -> None:
    """The 4060 record in the catalog must carry no privilege."""
    from app.services.hardware import get_profile

    profile = get_profile("rtx-4060-8gb")
    assert profile is not None
    assert profile.is_fallback is False


def test_every_exemption_has_a_reason() -> None:
    for name, reason in ALLOWED_MENTIONS.items():
        assert len(reason) > 40, f"reason for {name} is too thin"
        assert (REPO / name).exists(), f"exemption for a file that no longer exists: {name}"


def test_the_training_image_does_not_target_one_card() -> None:
    """The image is tied to the architecture family, not to a single product."""
    dockerfile = (REPO / "training" / "Dockerfile.base").read_text(encoding="utf-8")
    assert "4060" not in dockerfile
    assert "sm_80" in dockerfile or "CUDA" in dockerfile


def test_the_profile_catalogue_still_offers_real_cards() -> None:
    """Removing the dependency is NOT removing the options."""
    keys = {p.key for p in PROFILES}
    assert {"rtx-4060-8gb", "rtx-4090-24gb"} <= keys
    backends = {str(p.backend) for p in PROFILES}
    assert {"cuda", "mps", "cpu"} <= backends


def test_the_fallback_is_listed_like_any_other_profile() -> None:
    """The user must be able to see in the list what is assumed."""
    tree = ast.parse((REPO / "backend/app/schemas/hardware.py").read_text(encoding="utf-8"))
    fields = {
        node.target.id
        for node in ast.walk(tree)
        if isinstance(node, ast.AnnAssign) and isinstance(node.target, ast.Name)
    }
    assert "is_fallback" in fields
    assert "is_reference" not in fields
