"""Formda gorunen her alan bir ise yaramali (B9).

Uctan uca testte `max_steps` iki sablonda konfigurasyon SEMASINDA
sunuluyordu - arayuzde form alani cikiyordu - ama egitim betikleri o
alani hic okumuyordu. Kullanici "50 adim kos" der, 400 adim koser ve
platform hicbir sey soylemez.

Tarama bunun iki ornek olmadigini gosterdi: yedi sablonda on dokuz alan
ayni durumdaydi. `packing`, `reference_free`, `class_weighting`,
`turkish_normalization`... hepsi formda vardi, hicbiri egitime
ulasmiyordu. Sessizce yok sayilan bir hiperparametre, yanlis bir
hiperparametreden daha kotudur: kullanici denedigini sanir ve sonuca
gore karar verir.

Kural: bir alan ya betik tarafindan OKUNUR ya da asagida GEREKCESIYLE
platform tarafi olarak isaretlenir. Ucuncu secenek yoktur.
"""

from __future__ import annotations

import ast
from pathlib import Path

import pytest
from app.templates import all_templates

# Sablon anahtari -> `training/` altindaki dizin.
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

# Betigin OKUMADIGI ama bunun dogru oldugu alanlar. Her biri platformun
# KENDISI tarafindan uygulanir; konteynere gitmesinin anlami yoktur.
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
    """Betiklerin `config` sozlugunden okudugu anahtarlar.

    `config.get("x")` ve `config["x"]` bicimlerini toplar. Ortak modul
    de (`training/common`) config okur; oradan okunan alanlar her sablon
    icin gecerlidir.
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
    """Yeni bir sablon eklenirse bu esleme de guncellenmeli."""
    keys = {spec.key for spec in all_templates() if spec.key != "evaluation-only"}
    assert keys == set(SCRIPT_DIRECTORY), (
        f"eslenmemis sablon: {sorted(keys - set(SCRIPT_DIRECTORY))}, "
        f"artik olmayan: {sorted(set(SCRIPT_DIRECTORY) - keys)}"
    )


def test_platform_side_exemptions_carry_a_reason() -> None:
    for field, reason in PLATFORM_SIDE_FIELDS.items():
        assert len(reason) > 50, f"{field} icin gerekce yetersiz"


# --- Ilan edilen ozellik gercekten var mi (B11) -----------------------------

# Uretim ornekleme sozlesmesi: bu alanlar OLMADAN ozellik calisamaz.
SAMPLING_FIELDS = (
    "sample_every_n_steps",
    "sample_prompts",
    "sample_max_new_tokens",
    "sample_temperature",
)


def test_generation_samples_are_implemented_where_they_are_promised() -> None:
    """`supports_generation_samples=True` bir VAATTIR.

    `llm-orpo-lora` bunu ilan ediyordu; konfigurasyonunda `sample_prompts`
    alani YOKTU, betiginde ornekleme kodu YOKTU. "Uretim ornekleri"
    sekmesi o sablonda kalici olarak bostu.

    Vaat edilip verilmeyen ozellik, hic olmayan ozellikten kotudur:
    kullanici onu bekler ve boslugu kendi hatasi sanir.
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
    """Iki sablon ayni ozelligi ILAN ediyor; kod tek yerde olmali.

    Kopyalamak bu projede defalarca ayni sonucu verdi: biri duzeltilir,
    digeri eski halde kalir ve fark yalnizca o sablonla kosuldugunda
    ortaya cikar.
    """
    shared = (_training_root() / "common" / "sampling.py").read_text(encoding="utf-8")
    assert "def build_sampler" in shared

    for directory in ("llm_sft_lora", "llm_orpo_lora"):
        script = (_training_root() / directory / "train.py").read_text(encoding="utf-8")
        assert "from common.sampling import build_sampler" in script
        assert "def build_sampler" not in script, f"{directory}: yerel kopya geri gelmis"


def test_sampling_does_not_disturb_the_random_stream() -> None:
    """Ornekleme RNG durumunu TUKETMEMELI.

    `do_sample=True` ile uretim rastgele sayi ceker; durum geri
    yuklenmezse sonraki adimlarin dropout cekimleri kayar ve ayni
    seed'le iki kosu farkli loss verir. Platform "ayni seed, ayni
    sonuc" sozu veriyor; olcum araci bu sozu bozamaz.
    """
    shared = (_training_root() / "common" / "sampling.py").read_text(encoding="utf-8")
    assert "capture_rng_state()" in shared
    assert "restore_rng_state(" in shared
