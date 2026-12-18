"""Every field shown in the form must do something (B9).

In the end-to-end test `max_steps` was offered in the configuration SCHEMA
of two templates - a form field appeared in the UI - but the training scripts
never read that field. The user says "run 50 steps", 400 steps run and the
platform says nothing.

A scan showed these were not just two examples: nineteen fields in seven
templates were in the same state. `packing`, `reference_free`, `class_weighting`,
`turkish_normalization`... all were in the form, none reached training. A
silently ignored hyperparameter is worse than a wrong hyperparameter: the user
thinks they tried it and decides based on the result.

Rule: a field is either READ by the script or marked below, WITH A REASON, as
platform-side. There is no third option.
"""

from __future__ import annotations

import ast
from pathlib import Path

import pytest
from app.templates import all_templates

# Template key -> directory under `training/`.
SCRIPT_DIRECTORY = {
    "text-classification": "text_classification",
    "llm-sft-lora": "llm_sft_lora",
    "embedding-finetune": "embedding",
    "asr-whisper-lora": "asr",
    "audio-classification": "audio_classification",
    "llm-orpo-lora": "llm_orpo_lora",
    "llm-continued-pretrain": "llm_continued_pretrain",
    "token-classification": "token_classification",
    "cross-encoder-rerank": "cross_encoder_rerank",
    "vision-classification": "vision_classification",
    "tabular-classification": "tabular_classification",
}

# Fields the script does NOT READ, and rightly so. Each one is applied by the
# platform ITSELF; there is no point in sending it to the container.
PLATFORM_SIDE_FIELDS = {
    "retention": (
        "Checkpoint saklama politikasi. Kosu bittikten SONRA worker "
        "uygular (services/retention.py); konteyner kendi ciktisini "
        "silmez."
    ),
    "max_vram_mb": (
        "On-ucus icin yumusak sinir. Kapasite hesabi job olusturulurken "
        "yapilir (services/capacity.py); konteynerde bir karsiligi yok."
    ),
    "instruction_mix_dataset_version_id": (
        "Calistirici versiyonun dosyalarini data/mix/ altina yazar ve betige "
        "`instruction_mix` yukuyle (dizin, bicim, pay) verir "
        "(services/instruction_mix.py, workers/runner.py); betik config'ten okumaz."
    ),
    "instruction_mix_ratio": (
        "Betige `instruction_mix.ratio` olarak gider (services/instruction_mix.mix_meta)."
    ),
}


def _training_root() -> Path:
    return Path(__file__).resolve().parents[2] / "training"


def _keys_read_by(directory: str) -> set[str]:
    """Keys the scripts read from the `config` dict.

    Collects both the `config.get("x")` and `config["x"]` forms. The shared module
    (`training/common`) also reads config; fields read there apply to every
    template.
    """
    keys: set[str] = set()
    for base in (_training_root() / directory, _training_root() / "common"):
        for path in base.rglob("*.py"):
            tree = ast.parse(path.read_text(encoding="utf-8"))
            for node in ast.walk(tree):
                if (
                    isinstance(node, ast.Call)
                    and isinstance(node.func, ast.Attribute)
                    and node.func.attr == "get"
                    and node.args
                    and isinstance(node.args[0], ast.Constant)
                    and isinstance(node.args[0].value, str)
                ):
                    keys.add(node.args[0].value)
                if (
                    isinstance(node, ast.Subscript)
                    and isinstance(node.slice, ast.Constant)
                    and isinstance(node.slice.value, str)
                ):
                    keys.add(node.slice.value)
    return keys


@pytest.mark.parametrize("key", sorted(SCRIPT_DIRECTORY))
def test_every_offered_field_reaches_the_training_script(key: str) -> None:
    from app.templates import get_template

    schema = get_template(key).config_schema()["properties"]
    read = _keys_read_by(SCRIPT_DIRECTORY[key])
    ignored = sorted(
        field for field in schema if field not in read and field not in PLATFORM_SIDE_FIELDS
    )
    assert not ignored, (
        f"{key}: formda sunulan ama betigin hic okumadigi alan(lar): {ignored}. "
        "Ya uygulayin ya da PLATFORM_SIDE_FIELDS'e gerekcesiyle yazin."
    )


def test_every_template_has_a_script_directory() -> None:
    """If a new template is added, this mapping must be updated too."""
    keys = {spec.key for spec in all_templates() if spec.key != "evaluation-only"}
    assert keys == set(SCRIPT_DIRECTORY), (
        f"eslenmemis sablon: {sorted(keys - set(SCRIPT_DIRECTORY))}, "
        f"artik olmayan: {sorted(set(SCRIPT_DIRECTORY) - keys)}"
    )


def test_platform_side_exemptions_carry_a_reason() -> None:
    for field, reason in PLATFORM_SIDE_FIELDS.items():
        assert len(reason) > 50, f"{field} icin gerekce yetersiz"


# --- Does the advertised feature really exist (B11) -------------------------

# Generation sampling contract: the feature cannot work WITHOUT these fields.
SAMPLING_FIELDS = (
    "sample_every_n_steps",
    "sample_prompts",
    "sample_max_new_tokens",
    "sample_temperature",
)


def test_generation_samples_are_implemented_where_they_are_promised() -> None:
    """`supports_generation_samples=True` is a PROMISE.

    `llm-orpo-lora` advertised it; its configuration had NO `sample_prompts`
    field and its script had NO sampling code. The "Generation samples" tab was
    permanently empty for that template.

    A promised but undelivered feature is worse than a missing feature: the user
    expects it and thinks the gap is their own mistake.
    """
    from app.templates import get_template

    for key, directory in SCRIPT_DIRECTORY.items():
        spec = get_template(key)
        if not spec.supports_generation_samples:
            continue
        schema = spec.config_schema()["properties"]
        missing = [field for field in SAMPLING_FIELDS if field not in schema]
        assert not missing, f"{key}: ornekleme ilan ediliyor ama alan(lar) yok: {missing}"

        script = (_training_root() / directory / "train.py").read_text(encoding="utf-8")
        assert "build_sampler" in script, (
            f"{key}: ornekleme ilan ediliyor ama betik ornekleyici kurmuyor"
        )
        assert "sample_every_n_steps" in script, (
            f"{key}: ornekleyici kuruluyor ama hicbir adimda cagrilmiyor"
        )


def test_the_sampler_lives_in_one_place() -> None:
    """Two templates ADVERTISE the same feature; the code must live in one place.

    Copying gave the same result again and again in this project: one is fixed,
    the other stays stale, and the difference only shows up when that template
    is run.
    """
    shared = (_training_root() / "common" / "sampling.py").read_text(encoding="utf-8")
    assert "def build_sampler" in shared

    for directory in ("llm_sft_lora", "llm_orpo_lora"):
        script = (_training_root() / directory / "train.py").read_text(encoding="utf-8")
        assert "from common.sampling import build_sampler" in script
        assert "def build_sampler" not in script, f"{directory}: yerel kopya geri gelmis"


def test_sampling_does_not_disturb_the_random_stream() -> None:
    """Sampling must NOT CONSUME the RNG state.

    With `do_sample=True` generation draws random numbers; if the state is not
    restored, the dropout draws of later steps shift and two runs with the same
    seed give different losses. The platform promises "same seed, same result";
    a measurement tool cannot break that promise.
    """
    shared = (_training_root() / "common" / "sampling.py").read_text(encoding="utf-8")
    assert "capture_rng_state()" in shared
    assert "restore_rng_state(" in shared
