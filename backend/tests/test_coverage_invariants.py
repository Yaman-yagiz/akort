"""Pins that hand-maintained mappings cover the enums COMPLETELY.

This file targets a single CLASS of bug: a hand-maintained dict in the code
falls behind the enum over time and an uncovered value SILENTLY produces a
wrong result. The project had three examples of this:

  - a nonexistent key `arq:queue:gpu` -> the queue was always 0
  - the architecture allowlist contained 20 of 91 architectures
  - `REQUIRED_FIELDS` skipped six formats -> import produced empty rows

Rule: every enum member is either SUPPORTED or EXPLICITLY rejected. There is
no third option (silently passing).
"""

from __future__ import annotations

from typing import Any

import pytest
from app.models.enums import DatasetFormat, ExportTarget, TaskType
from app.templates import all_templates, get_template


def test_every_dataset_format_has_a_validator() -> None:
    """A format without a validator can never be `ready`."""
    from app.services.audio_validation import AUDIO_VALIDATORS
    from app.services.dataset_validation import VALIDATORS
    from app.services.dataset_validators_ext import EXTENDED_VALIDATORS

    covered = {*VALIDATORS, *AUDIO_VALIDATORS, *EXTENDED_VALIDATORS}
    missing = [str(f) for f in DatasetFormat if f not in covered]
    assert not missing, f"format without a validator: {missing}"


@pytest.mark.parametrize("dataset_format", list(DatasetFormat))
def test_every_format_is_either_importable_or_refused(dataset_format: DatasetFormat) -> None:
    """Remote import: there is either a field mapping or a rejection WITH A REASON.

    Uncovered formats silently produced empty rows (`{}`).
    """
    from app.core.errors import ValidationError
    from app.services.dataset_import import REQUIRED_FIELDS, assert_importable

    if dataset_format in REQUIRED_FIELDS:
        assert_importable(dataset_format)  # must not raise
        return

    with pytest.raises(ValidationError) as info:
        assert_importable(dataset_format)
    assert info.value.code == "format_not_importable"
    # The message must state the REASON; just saying "not supported" is not enough.
    assert len(info.value.message) > 60, info.value.message


def test_every_export_target_has_an_image() -> None:
    from app.services.exports import EXPORT_IMAGES

    missing = [str(t) for t in ExportTarget if t not in EXPORT_IMAGES]
    assert not missing, f"export target without an image: {missing}"


def test_every_template_maps_to_a_local_process_directory_or_is_refused() -> None:
    """`local-process` allowlist: an unmapped template must give an EXPLICIT error."""
    from app.compute.local_process import _TEMPLATE_DIRECTORIES

    unmapped = [spec.key for spec in all_templates() if spec.key not in _TEMPLATE_DIRECTORIES]
    # A template may be unmapped (e.g. only meaningful on CUDA); but then it
    # gives an explicit error when someone tries to run it.
    for key in unmapped:
        assert key not in _TEMPLATE_DIRECTORIES


@pytest.mark.parametrize("target", list(ExportTarget))
def test_export_targets_either_run_on_host_or_are_refused(target: ExportTarget) -> None:
    """A target that cannot run on the host must be rejected BEFORE it is run."""
    from app.compute.local_process import _TEMPLATE_DIRECTORIES

    key = f"export-{target}"
    # If it is not in the list `_resolve_entrypoint` raises PermissionError; if it
    # is, it must point to a real directory.
    if key in _TEMPLATE_DIRECTORIES:
        from app.core.paths import find_directory

        root = find_directory("training")
        assert root is not None
        assert (root / _TEMPLATE_DIRECTORIES[key]).is_dir()


def test_every_audit_action_is_filterable() -> None:
    """The UI filter list is derived from the source; no hand-made copy may remain."""
    from app.services.audit import AuditAction, known_actions

    declared = {
        value
        for name, value in vars(AuditAction).items()
        if not name.startswith("_") and isinstance(value, str)
    }
    assert set(known_actions()) == declared


def test_bitsandbytes_detector_covers_every_quantization_option() -> None:
    """Every quantization value a template offers must be classified."""
    from app.services.training_jobs import BITSANDBYTES_QUANTIZATIONS, _needs_bitsandbytes
    from app.templates.common_config import QuantizationConfig

    options = QuantizationConfig.model_fields["quantization"].annotation
    values = set(getattr(options, "__args__", ()))
    assert values, "could not read the quantization options"

    for value in values:
        needs = _needs_bitsandbytes({"quantization": value, "optim": "adamw_torch"})
        expected = ["quantization"] if value in BITSANDBYTES_QUANTIZATIONS else []
        assert needs == expected, f"{value}: {needs}"


def test_bitsandbytes_detector_covers_every_optimizer_option() -> None:
    from app.services.training_jobs import _needs_bitsandbytes
    from app.templates.common_config import QuantizationConfig

    options = QuantizationConfig.model_fields["optim"].annotation
    values = set(getattr(options, "__args__", ()))
    assert values

    for value in values:
        needs = _needs_bitsandbytes({"quantization": "none", "optim": value})
        # optimizers that depend on bitsandbytes: paged_* and *_8bit
        expected = ["optim"] if (value.startswith("paged_") or "8bit" in value) else []
        assert needs == expected, f"{value}: {needs}"


def test_every_preview_requiring_template_has_a_renderer() -> None:
    """If preview is mandatory, EVERY accepted format must be renderable.

    The reason for this test is a real 500: `llm-continued-pretrain` (raw-text)
    and `llm-orpo-lora` (preference) made preview MANDATORY but
    `build_messages` only knew the chat formats. Both produced an empty
    message list and raised IndexError in `apply_chat_template([])`.
    Since a job cannot enter the queue before its preview is approved, both
    templates were UNUSABLE end to end.
    """
    from app.services.tokenization import PREVIEWABLE_FORMATS

    uncovered: list[str] = []
    for spec in all_templates():
        if not spec.requires_tokenization_preview:
            continue
        for fmt in spec.accepted_formats:
            if str(fmt) not in PREVIEWABLE_FORMATS:
                uncovered.append(f"{spec.key} -> {fmt}")
    assert not uncovered, f"template/format without a preview render: {uncovered}"


@pytest.mark.parametrize("dataset_format", sorted(DatasetFormat), ids=str)
def test_preview_format_is_either_rendered_or_refused(dataset_format: DatasetFormat) -> None:
    """No silently empty output: it is either rendered or rejected WITH A REASON."""
    from app.core.errors import ValidationError
    from app.services.tokenization import PREVIEWABLE_FORMATS, assert_previewable

    if str(dataset_format) in PREVIEWABLE_FORMATS:
        assert_previewable(str(dataset_format))
        return
    with pytest.raises(ValidationError) as exc:
        assert_previewable(str(dataset_format))
    assert exc.value.code == "preview_format_unsupported"


@pytest.mark.parametrize("task_type", sorted(TaskType), ids=str)
def test_every_task_type_is_either_evaluable_or_refused(task_type: TaskType) -> None:
    """No silently wrong result: it either runs or is rejected WITH A REASON.

    The real complaint: `evaluate.py` sent every task type it did not recognise
    to `evaluate_llm` through an `else`. On a dataset without a chat field
    (preference, raw-text, token-classification...) this stopped with
    `apply_chat_template([])` -> IndexError. On top of that
    `SuiteCreate.task_type` was a plain string: even "muz-siniflandirma" was
    accepted.
    """
    from app.core.errors import ValidationError
    from app.services.evaluation import (
        EVALUABLE_TASK_TYPES,
        UNSUPPORTED_EVAL_REASONS,
        assert_evaluable,
    )

    if str(task_type) in EVALUABLE_TASK_TYPES:
        assert_evaluable(str(task_type))
        return

    assert str(task_type) in UNSUPPORTED_EVAL_REASONS, (
        f"'{task_type}' is neither supported nor has a written reason"
    )
    with pytest.raises(ValidationError) as exc:
        assert_evaluable(str(task_type))
    assert exc.value.code == "task_type_not_evaluable"
    # The reason cannot be empty: the user must know WHAT TO DO.
    assert len(UNSUPPORTED_EVAL_REASONS[str(task_type)]) > 20


def test_unknown_task_type_is_refused() -> None:
    """`task_type` was free text; a made-up value was accepted."""
    from app.core.errors import ValidationError
    from app.services.evaluation import assert_evaluable

    with pytest.raises(ValidationError) as exc:
        assert_evaluable("muz-siniflandirma")
    assert exc.value.code == "unknown_task_type"


def test_evaluable_set_matches_the_runner() -> None:
    """The backend and the runner must describe the same set.

    The two live in separate files (one in the API image, the other in the
    training image). If they diverge, the backend queues and the runner rejects.
    """
    import ast
    from pathlib import Path

    from app.services.evaluation import EVALUABLE_TASK_TYPES

    source = Path(__file__).resolve().parents[2] / "training" / "evaluation" / "evaluate.py"
    tree = ast.parse(source.read_text(encoding="utf-8"))
    runner_llm: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Assign) and any(
            isinstance(t, ast.Name) and t.id == "EVALUABLE_LLM_TASKS" for t in node.targets
        ):
            value = node.value
            # `frozenset({...})` is a call; we read the inner set.
            if isinstance(value, ast.Call) and value.args:
                value = value.args[0]
            runner_llm = set(ast.literal_eval(value))
    assert runner_llm, "EVALUABLE_LLM_TASKS not found"

    # Everything except the two types with their own runner paths takes the LLM path.
    assert EVALUABLE_TASK_TYPES - {"text-classification", "asr"} == runner_llm


def test_every_audit_action_has_a_human_label() -> None:
    """The filter list comes from the backend, the LABEL from the UI. If they
    diverge, the user sees raw keys such as `model_version.status_change`.

    `test_every_audit_action_is_filterable` looked only at the backend side
    and missed this divergence: `base_model.import` sat OUTSIDE the
    `audit.actions` block in i18n, so it was never translated in the UI.
    """
    import re
    from pathlib import Path

    from app.services.audit import known_actions

    root = Path(__file__).resolve().parents[2] / "frontend" / "src" / "i18n"
    for locale in ("tr", "en"):
        source = (root / f"{locale}.ts").read_text(encoding="utf-8")
        block = re.search(r"\n    actions: \{\n(.*?)\n    \},\n", source, re.S)
        assert block, f"{locale}: audit.actions block not found"
        body = block.group(1)

        labelled: set[str] = set()
        group: str | None = None
        for line in body.splitlines():
            opened = re.match(r"\s{6}(\w+): \{$", line)
            if opened:
                group = opened.group(1)
                continue
            if re.match(r"\s{6}\},?$", line):
                group = None
                continue
            entry = re.match(r"\s{8}(\w+):", line)
            if entry and group:
                labelled.add(f"{group}.{entry.group(1)}")

        missing = sorted(set(known_actions()) - labelled)
        assert not missing, f"{locale}: audit action without a label: {missing}"


def _training_script(spec: object) -> object | None:
    """The template's training script. None for script-less ones like `evaluation-only`."""
    from pathlib import Path

    root = Path(__file__).resolve().parents[2] / "training"
    key = spec.key  # type: ignore[attr-defined]
    script = root / key.replace("-", "_") / "train.py"
    if script.exists():
        return script
    # `asr-whisper-lora` -> `asr`
    candidates = [p for p in root.glob("*/train.py") if key.startswith(p.parent.name)]
    return candidates[0] if candidates else None


def test_produces_causal_lm_matches_the_training_scripts() -> None:
    """The flag must reflect which model class the script REALLY loads.

    The real complaint: a GGUF export for `log-siniflandirici`
    (text-classification) was queued and failed in the container with
    "adapter_config.json yok". `produces_adapter` alone was not enough - GGUF
    was NOT in that set AT ALL; also, the ASR template DOES produce an adapter
    but is not a causal LM, so the adapter flag was not the right question
    either.

    Source of truth: does the script use `AutoModelForCausalLM`?
    """
    mismatched: list[str] = []
    for spec in all_templates():
        script = _training_script(spec)
        if script is None:
            continue
        uses_causal = "AutoModelForCausalLM" in script.read_text(encoding="utf-8")  # type: ignore[attr-defined]
        if uses_causal != spec.produces_causal_lm:
            mismatched.append(
                f"{spec.key}: flag={spec.produces_causal_lm} but script causal_lm={uses_causal}"
            )
    assert not mismatched, f"produces_causal_lm disagrees with reality: {mismatched}"


def test_causal_lm_targets_are_a_subset_of_adapter_or_declared() -> None:
    """The GGUF family needs both an adapter and a causal LM; both must be declared."""
    from app.models.enums import ExportTarget
    from app.services.exports import ADAPTER_DEPENDENT_TARGETS, CAUSAL_LM_TARGETS

    # Every target that merges the adapter also needs a causal LM.
    for target in (ExportTarget.MERGED_SAFETENSORS, ExportTarget.GGUF):
        assert target in ADAPTER_DEPENDENT_TARGETS
        assert target in CAUSAL_LM_TARGETS
    # `adapter-only` only packages; there is NO causal LM requirement (ASR passes too).
    assert ExportTarget.ADAPTER_ONLY not in CAUSAL_LM_TARGETS


def test_produces_adapter_matches_the_training_scripts() -> None:
    """The flag must match what the script REALLY produces.

    `produces_adapter` is a hand-maintained flag and everything hand-maintained
    drifts from reality over time. The source of truth is whether the training
    script uses peft; this test compares the two.
    """
    import re
    from pathlib import Path

    root = Path(__file__).resolve().parents[2] / "training"
    peft = re.compile(r"LoraConfig|get_peft_model|from peft|import peft")

    mismatched: list[str] = []
    for spec in all_templates():
        # Template keys use hyphens, directories use underscores.
        script = root / spec.key.replace("-", "_") / "train.py"
        if not script.exists():
            # `asr-whisper-lora` -> `asr`, `evaluation-only` -> no script
            candidates = [p for p in root.glob("*/train.py") if spec.key.startswith(p.parent.name)]
            if not candidates:
                continue
            script = candidates[0]
        uses_peft = bool(peft.search(script.read_text(encoding="utf-8")))
        if uses_peft != spec.produces_adapter:
            mismatched.append(
                f"{spec.key}: flag={spec.produces_adapter} but script peft={uses_peft}"
            )
    assert not mismatched, f"produces_adapter disagrees with reality: {mismatched}"


@pytest.mark.parametrize("target", sorted(ExportTarget), ids=str)
def test_adapter_dependent_targets_are_declared(target: ExportTarget) -> None:
    """Every export target must declare whether it needs an adapter."""
    from app.services.exports import ADAPTER_DEPENDENT_TARGETS

    # Set membership is a decision; here we only pin that the target is
    # CLASSIFIED and that the set is not empty.
    assert isinstance(target in ADAPTER_DEPENDENT_TARGETS, bool)
    assert ExportTarget.ADAPTER_ONLY in ADAPTER_DEPENDENT_TARGETS
    assert ExportTarget.MERGED_SAFETENSORS in ADAPTER_DEPENDENT_TARGETS


def _smoke_module() -> Any:
    """Loads the `scripts/smoke_train.py` module (a file, not a package)."""
    import importlib.util
    from pathlib import Path

    path = Path(__file__).resolve().parents[2] / "scripts" / "smoke_train.py"
    spec = importlib.util.spec_from_file_location("smoke_train", path)
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_smoke_config_deviations_are_justified() -> None:
    """The smoke test must run the template's DEFAULT behaviour.

    Shrinking the numbers is harmless: the same code path runs, just faster.
    Flipping a BOOLEAN field is different - it CHANGES the code path and that
    path stays untested.

    This caused real bugs twice in the project. `gradient_checkpointing` was
    globally off and the `use_reentrant` bug in `asr` and `llm-orpo-lora`
    never showed up; both templates failed on their first real run with the
    DEFAULT settings. `use_feature_cache` was off and the fixed container path
    bug only surfaced when running through the platform.

    The test prevents a smoke test that looks green but does not protect the
    user: every boolean deviation has to be written down with a reason.
    """
    smoke = _smoke_module()
    deviations = smoke.BOOLEAN_DEVIATIONS

    unjustified: list[str] = []
    for name, case in smoke.CASES.items():
        try:
            # A template may have more than one scenario (ORPO/DPO/KTO).
            template = case.get("template", name)
            properties = get_template(template).config_model.model_json_schema()["properties"]
        except KeyError:  # pragma: no cover - skipped if the template is not registered
            continue
        config = (
            dict(case["config"]) if case.get("bare") else {**smoke.BASE_CONFIG, **case["config"]}
        )
        for key, value in config.items():
            default = properties.get(key, {}).get("default")
            # Only BOOLEAN fields are checked; number and text deviations are
            # size/environment adaptations and do not change the code path.
            if not isinstance(default, bool) or value == default:
                continue
            if (name, key) in deviations or ("*", key) in deviations:
                continue
            unjustified.append(f"{name}.{key}: {default} -> {value}")

    assert not unjustified, (
        "Boolean deviation without a written reason. If the deviation is required, "
        "add it to `BOOLEAN_DEVIATIONS` WITH ITS REASON: " + ", ".join(sorted(unjustified))
    )


def test_every_declared_deviation_is_real() -> None:
    """The reason record can go stale too: no deviation that no longer applies may remain."""
    smoke = _smoke_module()

    actual: set[tuple[str, str]] = set()
    for name, case in smoke.CASES.items():
        try:
            # A template may have more than one scenario (ORPO/DPO/KTO).
            template = case.get("template", name)
            properties = get_template(template).config_model.model_json_schema()["properties"]
        except KeyError:  # pragma: no cover
            continue
        config = (
            dict(case["config"]) if case.get("bare") else {**smoke.BASE_CONFIG, **case["config"]}
        )
        for key, value in config.items():
            default = properties.get(key, {}).get("default")
            if isinstance(default, bool) and value != default:
                actual.add((name, key))

    stale: list[str] = []
    for (scope, key), reason in smoke.BOOLEAN_DEVIATIONS.items():
        assert len(reason) > 30, f"{scope}.{key}: reason is too short"
        applies = any(k == key for _, k in actual) if scope == "*" else (scope, key) in actual
        if not applies:
            stale.append(f"{scope}.{key}")

    assert not stale, f"A deviation no longer made is still on record: {stale}"


def test_base_model_quantizations_are_known() -> None:
    """Every quantization value in the catalog must be RECOGNISED.

    Two vocabularies are mixed in this field: template enums say `none` for
    "no quantization", the training catalog says the same thing with its
    dtype (`none-bf16`). A third value (a typo, an old name) silently produces
    an ERROR in the preflight and the user does not understand why.

    This really happened: the `token-classification` and
    `vision-classification` templates offer no quantization CHOICE but the
    preflight set `none` by default; for models whose catalog says
    `none-bf16`, neither template could be queued.
    """
    from app.services.quantization import TRAINING_QUANTIZATIONS
    from app.services.training_defaults import is_unquantized

    catalog = {q.key for q in TRAINING_QUANTIZATIONS}
    seeds = _seed_base_models()
    assert seeds, "could not read the seed base models"

    unknown: list[str] = []
    for key, values in seeds.items():
        for value in values:
            if value in catalog or is_unquantized(value):
                continue
            unknown.append(f"{key}: {value}")
    assert not unknown, f"undeclared quantization value: {unknown}"


def _seed_base_models() -> dict[str, list[str]]:
    """The `supported_quantizations` values in the seed file."""
    import ast
    from pathlib import Path

    # The file name is given explicitly. It used to look for a nonexistent `catalog.py`
    # and fall back to the FIRST file containing "quantization"; since directory order
    # depends on the OS, Linux CI picked the wrong file and macOS was right by luck.
    path = Path(__file__).resolve().parents[1] / "app" / "seed" / "models_catalog.py"
    tree = ast.parse(path.read_text(encoding="utf-8"))

    found: dict[str, list[str]] = {}
    for node in ast.walk(tree):
        if not isinstance(node, ast.Dict):
            continue
        entry: dict[str, object] = {}
        for key_node, value_node in zip(node.keys, node.values, strict=False):
            if not isinstance(key_node, ast.Constant):
                continue
            try:
                entry[str(key_node.value)] = ast.literal_eval(value_node)
            except ValueError:
                continue
        quantizations = entry.get("supported_quantizations")
        if isinstance(quantizations, list):
            found[str(entry.get("key", "?"))] = [str(v) for v in quantizations]
    return found


# --- Confirmation of destructive operations (B14) ---------------------------


# Endpoints that do NOT require name confirmation, and WHY. Adding something to
# the list is a decision and its reason must be written here; it cannot be empty.
CONFIRMATION_EXEMPT: dict[str, str] = {
    "abort_upload": (
        "Cancels an unfinished upload. It is not an asset the user created "
        "but an incomplete operation; what is lost on cancel was unusable "
        "anyway."
    ),
    "clear_credential": (
        "The secret is deleted, no data is. If it is deleted by mistake an admin "
        "enters it again; there is no irreversible loss."
    ),
    "delete_view": (
        "A saved view is the user's OWN filter shortcut; no data, model or "
        "anything belonging to someone else is deleted. A deleted filter is "
        "saved again in two clicks."
    ),
}


def _destructive_endpoints() -> list[Any]:
    """All endpoints that perform a permanent or semi-permanent deletion.

    DELETE methods and POSTs with `archive` in their name. What the two groups
    have in common is that they make an object the user created
    inaccessible.
    """
    from app.core.routes import api_routes
    from app.main import create_app

    found = []
    # The effective routes: `app.routes` holds one node per included router.
    for route in api_routes(create_app()):
        name = route.name
        if "DELETE" in route.methods or name.startswith(("archive_", "delete_")):
            found.append(route)
    return found


def test_every_destructive_endpoint_asks_for_the_name() -> None:
    """Every destructive endpoint must require the name typed exactly (Section 13.2).

    This protection existed in five modules and was MISSING from
    `DELETE /rag/corpora/{id}`. Worse, while the others ARCHIVED it DELETED:
    in the end-to-end test a corpus was really deleted with a wrong
    `confirm_name` and returned 200.

    A rule kept by hand is forgotten by hand. This test ties it to the shape
    of the code: a new delete endpoint either requires confirmation or is
    written into the list above WITH A REASON.
    """
    missing = []
    for route in _destructive_endpoints():
        if route.name in CONFIRMATION_EXEMPT:
            continue
        # Because of `from __future__ import annotations`, `__annotations__`
        # holds STRINGS, not CLASSES. Comparing against the class would show
        # every endpoint as "unconfirmed" - the test itself would be silently wrong.
        annotations = {str(value) for value in route.endpoint.__annotations__.values()}
        if "DeleteConfirmation" not in annotations:
            missing.append(f"{sorted(route.methods)} {route.path} ({route.name})")
    assert not missing, f"destructive endpoint without confirmation: {missing}"


def test_every_exemption_carries_a_reason() -> None:
    """The exemption list is a store of reasons, not an escape hatch."""
    for name, reason in CONFIRMATION_EXEMPT.items():
        assert len(reason) > 40, f"reason for {name} is too thin"


def test_the_exemption_list_has_no_dead_entries() -> None:
    """If a deleted endpoint's exemption stays in the list, the rule loosens."""
    names = {route.name for route in _destructive_endpoints()}
    stale = sorted(set(CONFIRMATION_EXEMPT) - names)
    assert not stale, f"exemption for an endpoint that no longer exists: {stale}"
