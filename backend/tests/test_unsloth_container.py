"""Container side: the Unsloth backend (`training/common/training_backend.py`).

Real Unsloth needs an NVIDIA GPU; here the contract of the SETUP is checked:
Unsloth loads before transformers, the catalogue model is not redirected to
another repo (`use_exact_model_name=True`), the tokenizer is not touched, LoRA
parameters are mapped, and versions are verified during the build. Real
training runs on NVIDIA with `make smoke-train-docker UNSLOTH=1` and
`tests_live/test_live_unsloth.py`.
"""

from __future__ import annotations

import ast
import json
import sys
from pathlib import Path
from types import ModuleType, SimpleNamespace
from typing import Any

import pytest

REPO = Path(__file__).resolve().parents[2]
TRAINING = REPO / "training"
sys.path.insert(0, str(TRAINING))
sys.path.insert(0, str(TRAINING / "docker"))

from common import training_backend  # noqa: E402

LLM_SCRIPTS = {
    "llm-sft-lora": TRAINING / "llm_sft_lora" / "train.py",
    "llm-orpo-lora": TRAINING / "llm_orpo_lora" / "train.py",
    "llm-continued-pretrain": TRAINING / "llm_continued_pretrain" / "train.py",
}


class _Reporter:
    def __init__(self) -> None:
        self.warnings: list[tuple[str, dict[str, Any]]] = []
        self.logs: list[str] = []

    def warning(self, code: str, detail: dict[str, Any] | None = None) -> None:
        self.warnings.append((code, detail or {}))

    def log(self, message: str, level: str = "INFO") -> None:
        self.logs.append(message)


def _fake_unsloth(*, exact_name: bool = True, patch: bool = True) -> tuple[ModuleType, list]:
    calls: list[tuple[str, dict[str, Any]]] = []
    module = ModuleType("unsloth")
    module.__version__ = "2026.9.11"

    def patch_dpo() -> None:
        calls.append(("PatchDPOTrainer", {}))

    class FastLanguageModel:
        if exact_name:

            @staticmethod
            def from_pretrained(
                model_name: str,
                max_seq_length: int = 2048,
                dtype: Any = None,
                load_in_4bit: bool = True,
                load_in_8bit: bool = False,
                full_finetuning: bool = False,
                token: str | None = None,
                device_map: Any = "sequential",
                trust_remote_code: bool = False,
                use_exact_model_name: bool = False,
                fix_tokenizer: bool = True,
                **kwargs: Any,
            ) -> tuple[Any, Any]:
                calls.append(("from_pretrained", {**locals(), **kwargs}))
                return SimpleNamespace(config=SimpleNamespace(use_cache=True)), object()

        else:

            @staticmethod
            def from_pretrained(
                model_name: str, max_seq_length: int = 2048, load_in_4bit: bool = True
            ) -> tuple[Any, Any]:
                raise AssertionError("should not have been called")

        @staticmethod
        def get_peft_model(
            model: Any,
            r: int = 16,
            target_modules: Any = None,
            lora_alpha: int = 16,
            lora_dropout: float = 0.0,
            bias: str = "none",
            use_gradient_checkpointing: Any = "unsloth",
            random_state: int = 3407,
            max_seq_length: int = 2048,
            modules_to_save: Any = None,
            use_rslora: bool = False,
            loftq_config: Any = None,
        ) -> Any:
            arguments = dict(locals())
            arguments.pop("model")
            calls.append(("get_peft_model", arguments))
            return model

        @staticmethod
        def for_inference(model: Any) -> None:
            calls.append(("for_inference", {}))

        @staticmethod
        def for_training(model: Any, use_gradient_checkpointing: Any = True) -> None:
            calls.append(("for_training", {"gc": use_gradient_checkpointing}))

    if patch:

        def patch_peft_model(model: Any, use_gradient_checkpointing: Any = "unsloth") -> Any:
            calls.append(("patch_peft_model", {"gc": use_gradient_checkpointing}))
            return model

        FastLanguageModel.patch_peft_model = staticmethod(patch_peft_model)  # type: ignore[attr-defined]

    module.FastLanguageModel = FastLanguageModel  # type: ignore[attr-defined]
    module.PatchDPOTrainer = patch_dpo  # type: ignore[attr-defined]
    return module, calls


@pytest.fixture
def unsloth(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> list:
    module, calls = _fake_unsloth()
    monkeypatch.setitem(sys.modules, "unsloth", module)
    config = tmp_path / "config.json"
    config.write_text(json.dumps({"training_backend": "unsloth"}), encoding="utf-8")
    assert training_backend.bootstrap(config) == "unsloth"
    yield calls
    training_backend.bootstrap(tmp_path / "yok.json")


def _build_peft(model: Any, spec: dict, reporter: Any, *, lora_config: Any, get_peft_model: Any):
    """The two paths of common/peft_init.build_peft_model (without an S3 download)."""
    if spec.get("init_from_weights"):
        return model
    return get_peft_model(model, lora_config)


def _load(config: dict[str, Any], spec: dict[str, Any] | None = None, **extra: Any) -> Any:
    reporter = _Reporter()
    model = training_backend.load_lora_model(
        spec or {},
        {"quantization": "4bit-nf4", "lora_r": 8, "lora_alpha": 16, "lora_dropout": 0.0,
         "seed": 7, **config},
        reporter,
        model_ref="Qwen/Qwen2.5-0.5B-Instruct",
        max_seq_length=512,
        target_modules=extra.pop("target_modules", ["q_proj", "v_proj"]),
        dtype="bf16",
        device_map={"": 0},
        build_peft_model=_build_peft,
        **extra,
    )  # fmt: skip
    return model, reporter


# --- Preloading --------------------------------------------------------------


def test_without_a_config_the_backend_is_hf(tmp_path: Path) -> None:
    assert training_backend.bootstrap(tmp_path / "yok.json") == "hf"
    assert training_backend.active() == "hf"


def test_a_missing_unsloth_is_reported_with_the_way_out(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.setitem(sys.modules, "unsloth", None)  # import -> ImportError
    config = tmp_path / "config.json"
    config.write_text(json.dumps({"training_backend": "unsloth"}), encoding="utf-8")
    assert training_backend.bootstrap(config) == "unsloth"
    with pytest.raises(RuntimeError) as error:
        training_backend.require_unsloth()
    assert "build-training-unsloth" in str(error.value)
    training_backend.bootstrap(tmp_path / "yok.json")


# --- Model and LoRA ---------------------------------------------------------------


def test_the_catalog_model_is_loaded_as_is(unsloth: list) -> None:
    model, reporter = _load({})
    load = dict(unsloth)["from_pretrained"]
    # By default Unsloth redirects to the `unsloth/...-bnb-4bit` repo.
    assert load["model_name"] == "Qwen/Qwen2.5-0.5B-Instruct"
    assert load["use_exact_model_name"] is True
    assert load["fix_tokenizer"] is False
    assert load["load_in_4bit"] is True and load["load_in_8bit"] is False
    assert load["device_map"] == {"": 0}
    # A parameter that is not in the signature is not leaked into `**kwargs`.
    assert "fast_inference" not in load
    assert model.config.use_cache is False
    assert any("Unsloth 2026.9.11" in line for line in reporter.logs)


def test_lora_parameters_are_mapped(unsloth: list) -> None:
    _load({"gradient_checkpointing": True, "modules_to_save": ["lm_head"]})
    lora = dict(unsloth)["get_peft_model"]
    assert lora["r"] == 8 and lora["lora_alpha"] == 16 and lora["lora_dropout"] == 0.0
    assert lora["target_modules"] == ["q_proj", "v_proj"]
    assert lora["use_gradient_checkpointing"] == "unsloth"
    assert lora["random_state"] == 7
    assert lora["modules_to_save"] == ["lm_head"]


def test_all_linear_is_expanded_and_embeddings_can_be_overridden(unsloth: list) -> None:
    _load({"gradient_checkpointing": False}, target_modules="all-linear",
          modules_to_save=["embed_tokens", "lm_head"])  # fmt: skip
    lora = dict(unsloth)["get_peft_model"]
    assert lora["target_modules"] == training_backend.ALL_LINEAR
    assert lora["use_gradient_checkpointing"] is False
    assert lora["modules_to_save"] == ["embed_tokens", "lm_head"]


def test_sixteen_bit_lora_and_refused_eight_bit(unsloth: list) -> None:
    _load({"quantization": "none"})
    assert dict(unsloth)["from_pretrained"]["load_in_4bit"] is False
    with pytest.raises(RuntimeError, match="8bit"):
        _load({"quantization": "8bit"})


def test_an_old_unsloth_without_exact_names_does_not_train(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """An explicit error instead of silently training another repo."""
    module, _calls = _fake_unsloth(exact_name=False)
    monkeypatch.setitem(sys.modules, "unsloth", module)
    config = tmp_path / "config.json"
    config.write_text(json.dumps({"training_backend": "unsloth"}), encoding="utf-8")
    training_backend.bootstrap(config)
    with pytest.raises(RuntimeError, match="use_exact_model_name"):
        _load({})
    training_backend.bootstrap(tmp_path / "yok.json")


def test_starting_from_a_previous_version_applies_unsloths_lora_path(unsloth: list) -> None:
    _load({}, spec={"init_from_weights": "runs/x/checkpoints/step-10"})
    assert "get_peft_model" not in dict(unsloth)
    assert dict(unsloth)["patch_peft_model"] == {"gc": "unsloth"}


def test_a_missing_lora_patch_is_a_visible_warning(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    module, _calls = _fake_unsloth(patch=False)
    monkeypatch.setitem(sys.modules, "unsloth", module)
    config = tmp_path / "config.json"
    config.write_text(json.dumps({"training_backend": "unsloth"}), encoding="utf-8")
    training_backend.bootstrap(config)
    _model, reporter = _load({}, spec={"init_from_weights": "runs/x/checkpoints/step-10"})
    assert [code for code, _ in reporter.warnings] == ["unsloth_lora_not_patched"]
    training_backend.bootstrap(tmp_path / "yok.json")


# --- Training loop ----------------------------------------------------------------


def test_unsloth_owns_gradient_checkpointing(unsloth: list, tmp_path: Path) -> None:
    assert (
        training_backend.trainer_gradient_checkpointing({"gradient_checkpointing": True}) is False
    )
    training_backend.bootstrap(tmp_path / "yok.json")
    assert training_backend.trainer_gradient_checkpointing({"gradient_checkpointing": True}) is True
    assert (
        training_backend.trainer_gradient_checkpointing({"gradient_checkpointing": False}) is False
    )


def test_generation_switches_to_inference_and_back(unsloth: list) -> None:
    with training_backend.generation(object()):
        assert [name for name, _ in unsloth] == ["for_inference"]
    assert [name for name, _ in unsloth] == ["for_inference", "for_training"]


def test_preference_trainers_are_patched_only_for_unsloth(unsloth: list, tmp_path: Path) -> None:
    training_backend.patch_preference_trainers()
    assert [name for name, _ in unsloth] == ["PatchDPOTrainer"]
    training_backend.bootstrap(tmp_path / "yok.json")
    training_backend.patch_preference_trainers()
    assert len(unsloth) == 1


# --- Script contract --------------------------------------------------------------


HEAVY = ("torch", "transformers", "peft", "trl", "datasets", "accelerate")


@pytest.mark.parametrize("template", sorted(LLM_SCRIPTS))
def test_unsloth_is_bootstrapped_before_transformers(template: str) -> None:
    """If Unsloth does not load BEFORE transformers/peft/trl, its patches are incomplete."""
    tree = ast.parse(LLM_SCRIPTS[template].read_text(encoding="utf-8"))
    order: list[str] = []
    for node in tree.body:
        if isinstance(node, ast.Import):
            order.extend(alias.name for alias in node.names)
        elif isinstance(node, ast.ImportFrom) and node.module:
            order.append(node.module)
    assert "common.backend_bootstrap" in order, template
    bootstrap = order.index("common.backend_bootstrap")
    heavy = [name for name in order[:bootstrap] if name.split(".")[0] in HEAVY]
    assert not heavy, f"{template}: {heavy} loaded before bootstrap"


@pytest.mark.parametrize("template", sorted(LLM_SCRIPTS))
def test_every_llm_script_has_the_unsloth_path(template: str) -> None:
    source = LLM_SCRIPTS[template].read_text(encoding="utf-8")
    assert "training_backend.load_lora_model(" in source
    assert "training_backend.trainer_gradient_checkpointing(config)" in source
    assert (
        'bool(config.get("gradient_checkpointing", True)),\n'
        not in source.split("TrainingArguments(")[-1][:400]
    ), "the Trainer's gradient checkpointing must be chosen by backend"


def test_preference_script_patches_trl_and_sampler_switches_modes() -> None:
    assert "training_backend.patch_preference_trainers()" in LLM_SCRIPTS["llm-orpo-lora"].read_text(
        encoding="utf-8"
    )
    sampling = (TRAINING / "common" / "sampling.py").read_text(encoding="utf-8")
    assert "training_backend.generation(model)" in sampling


def test_versions_record_the_backend() -> None:
    source = (TRAINING / "common" / "reporter.py").read_text(encoding="utf-8")
    for name in ('"unsloth"', '"unsloth_zoo"', 'versions["training_backend"]'):
        assert name in source


# --- Image build -------------------------------------------------------------------

LINUX_X86 = {
    "implementation_name": "cpython",
    "implementation_version": "3.12.0",
    "os_name": "posix",
    "platform_machine": "x86_64",
    "platform_python_implementation": "CPython",
    "platform_release": "",
    "platform_system": "Linux",
    "platform_version": "",
    "python_full_version": "3.12.0",
    "python_version": "3.12",
    "sys_platform": "linux",
}


def _app(tmp_path: Path) -> Path:
    for name in ("requirements-unsloth.txt", "requirements-unsloth-deps.txt"):
        (tmp_path / name).write_text((TRAINING / name).read_text(encoding="utf-8"))
    (tmp_path / "requirements-train.txt").write_text(
        (TRAINING / "requirements-train-ngc.txt").read_text(encoding="utf-8")
    )
    (tmp_path / "constraints-base.txt").write_text("torch==2.10.0a0+nv25.12\n")
    return tmp_path


def _versions(app: Path, **overrides: str | None) -> Any:
    import verify_unsloth as verify

    pins: dict[str, str] = {}
    for name in ("constraints-base.txt", "requirements-train.txt", "requirements-unsloth.txt",
                 "requirements-unsloth-deps.txt"):  # fmt: skip
        pins.update(verify.pins(app / name))
    pins.update({"triton": "3.5.1", "numpy": "2.1.0"})
    pins.update({k.replace("_", "-"): v for k, v in overrides.items() if v is not None})
    missing = {k.replace("_", "-") for k, v in overrides.items() if v is None}

    def version_of(name: str) -> str | None:
        key = verify.canonicalize_name(name)
        return None if key in missing else pins.get(key, "99.0")

    return version_of


# Ranges declared by unsloth 2026.10.2 (PyPI metadata).
REQUIRES = {
    "unsloth": [
        "torch<2.15.0,>=2.4.0",
        "peft!=0.11.0,>=0.18.0",
        "trl!=0.19.0,<=1.13.0,>=0.18.2",
        "datasets!=4.0.*,!=4.1.0,!=4.4.*,!=4.5.0,<5.0.0,>=3.4.1",
        "transformers!=4.53.0,!=4.54.0,!=4.55.0,!=4.55.1,!=4.57.0,!=4.57.4,!=4.57.5,"
        "!=5.0.0,!=5.1.0,<=5.17.0,>=4.52.4",
        'xformers>=0.0.27.post2; ("linux" in sys_platform) and (platform_machine == "x86_64")',
        'triton>=3.0.0; "linux" in sys_platform',
        'mlx==0.32.2; sys_platform == "darwin"',
    ],
    "unsloth_zoo": ["peft!=0.11.0,>=0.18.0", "torchao>=0.13.0"],
}


def test_a_consistent_image_passes_and_xformers_is_a_documented_omission(tmp_path: Path) -> None:
    import verify_unsloth as verify

    app = _app(tmp_path)
    assert (
        verify.collect_problems(
            app, environment=LINUX_X86, requires=REQUIRES.get, version_of=_versions(app)
        )
        == []
    )
    # On x86 + the pytorch base xformers is installed; without it the build fails.
    problems = verify.collect_problems(
        app,
        environment=LINUX_X86,
        requires=REQUIRES.get,
        version_of=_versions(app, xformers=None),
        with_xformers=True,
    )
    assert any("xformers" in problem for problem in problems)


@pytest.mark.parametrize(
    ("override", "fragment"),
    [
        ({"torch": "2.6.0"}, "the torch family must not change"),
        ({"peft": "0.14.0"}, "peft"),
        ({"trl": "0.25.0"}, "trl"),
        ({"torchao": None}, "torchao"),
        ({"unsloth": "2026.1.1"}, "unsloth: pinned"),
    ],
)
def test_an_inconsistent_image_fails_the_build(
    tmp_path: Path, override: dict[str, str | None], fragment: str
) -> None:
    import verify_unsloth as verify

    app = _app(tmp_path)
    problems = verify.collect_problems(
        app, environment=LINUX_X86, requires=REQUIRES.get, version_of=_versions(app, **override)
    )
    assert any(fragment in problem for problem in problems), problems


def test_the_shared_pins_satisfy_unsloth() -> None:
    """Shared pins (HF image) are within Unsloth's range: both backends on the same version."""
    import verify_unsloth as verify
    from packaging.requirements import Requirement

    base = verify.pins(TRAINING / "requirements-train.txt")
    base.update(verify.pins(TRAINING / "requirements-preference.txt"))
    deps = verify.pins(TRAINING / "requirements-unsloth-deps.txt")
    # Pins seen by the Unsloth image: the deps file overrides the base's
    # (same order as verify_unsloth.collect_problems).
    shared = {**base, **deps}
    for raw in REQUIRES["unsloth"][1:5]:
        requirement = Requirement(raw)
        assert requirement.specifier.contains(shared[requirement.name]), raw
    ngc = verify.pins(TRAINING / "requirements-train-ngc.txt")
    assert ngc["peft"] == base["peft"] and ngc["datasets"] == base["datasets"]
    assert ngc["transformers"] == base["transformers"]
    assert deps["trl"] == base["trl"]
    # The deliberate drift: Unsloth 2026.10 requires transformers<=5.17 and datasets<5,
    # the base has 5.27 (CVE-2026-145808) and 5.1 (PYSEC-2026-3716). peft, which
    # defines the adapter format, matches.
    differing = {name for name in verify.SHARED if name in deps and deps[name] != base[name]}
    assert differing == {"transformers", "datasets"}, differing
    dockerfile = (TRAINING / "docker" / "Dockerfile.unsloth").read_text(encoding="utf-8")
    assert (
        "grep -vE '^(transformers|tokenizers|huggingface_hub|datasets)==' /app/requirements-train.txt"
        in dockerfile
    )


def test_jobs_do_not_load_code_from_the_hub_with_a_model() -> None:
    """transformers >=5.25 downloads "kernels" by default; every way to run a job turns it off."""
    app = TRAINING.parent / "backend" / "app"
    base = (TRAINING / "Dockerfile.base").read_text(encoding="utf-8")
    assert "    USE_HUB_KERNELS=NO \\\n" in base
    host = (app / "compute" / "local_process.py").read_text(encoding="utf-8")
    assert '"USE_HUB_KERNELS": "NO"' in host


def test_studio_and_cli_are_pruned_but_the_core_stays(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Unsloth Studio / CLI (AGPL-3.0) is not used for training; deleted from the image."""
    import verify_unsloth as verify

    site = tmp_path / "site-packages"
    names = [
        "unsloth/__init__.py",
        "unsloth/models/loader.py",
        "studio/__init__.py",
        "studio/backend/main.py",
        "unsloth_cli/__init__.py",
    ]
    for name in names:
        (site / name).parent.mkdir(parents=True, exist_ok=True)
        (site / name).write_text("x")
    # Another distribution's `studio` package must not be touched: only what RECORD lists.
    (site / "studio_other").mkdir()

    class Entry:
        def __init__(self, name: str) -> None:
            self.name = name

        def __str__(self) -> str:
            return self.name

        def locate(self) -> Path:
            return site / self.name

    monkeypatch.setattr(verify.metadata, "files", lambda _dist: [Entry(n) for n in names])
    assert verify.prune_extras() == 3
    assert not (site / "studio").exists() and not (site / "unsloth_cli").exists()
    assert (site / "unsloth" / "models" / "loader.py").is_file()
    assert (site / "studio_other").is_dir()


def test_unsloth_images_are_opt_in() -> None:
    """Because of the AGPL files the image is opt-in: build-training-all does not build it."""
    makefile = (REPO / "Makefile").read_text(encoding="utf-8")
    target = makefile.split("build-training-all:", 1)[1].split("##", 1)[0]
    assert "build-training-unsloth" not in target
    assert "build-training-unsloth:" in makefile
    dockerfile = (TRAINING / "docker" / "Dockerfile.unsloth").read_text(encoding="utf-8")
    assert "verify_unsloth.py --prune-extras" in dockerfile


@pytest.mark.parametrize(
    ("backend", "value", "expected"),
    [("hf", None, 0.05), ("unsloth", None, 0.0), ("unsloth", 0.1, 0.1), ("hf", 0, 0.0)],
)
def test_an_empty_dropout_is_resolved_like_the_preflight(
    monkeypatch: pytest.MonkeyPatch, backend: str, value: float | None, expected: float
) -> None:
    """A config that skipped preflight (smoke test) crashed with `float(None)`."""
    from common import training_backend

    monkeypatch.setitem(training_backend._state, "backend", backend)
    assert training_backend.lora_dropout({"lora_dropout": value}) == expected
    assert training_backend.lora_dropout({}) == (0.0 if backend == "unsloth" else 0.05)
