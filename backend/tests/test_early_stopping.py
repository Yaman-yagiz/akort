"""Erken durdurma: iyilesme durunca GPU saati harcamayi birakmak.

Platformda erken durdurma YALNIZCA tabular sablonunda vardi (LightGBM ve
XGBoost'un kendi mekanizmasi). Transformer tabanli on sablonun hicbirinde
yoktu: iyilesme onuncu adimda dursa bile kosu sonuna kadar surer ve GPU
saati bosa giderdi.

`EarlyStoppingCallback` tek basina yetmez: `load_best_model_at_end`,
`metric_for_best_model` ve kaydetme/degerlendirme hizasi olmadan Trainer
kosu BASINDA hata verir. Kosul saglanamiyorsa sessizce atlanmaz -
kullanici alani acikca actiysa calismadigini bilmelidir (B9'un dersi).
"""

from __future__ import annotations

import sys
from pathlib import Path

import pytest
from app.templates import all_templates, get_template

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "training"))

from common import early_stop  # noqa: E402

# Erken durdurmayi SUNMAYAN sablonlar ve nedeni.
WITHOUT_EARLY_STOPPING = {
    "tabular-classification": (
        "LightGBM ve XGBoost'un kendi `early_stopping_rounds` mekanizmasi "
        "var; ikinci bir yol koymak ayni seyi iki yerde tutmak olurdu."
    ),
    "evaluation-only": "Egitim yapmaz; durdurulacak bir dongu yoktur.",
}


# --- Kapsam ------------------------------------------------------------------


def test_every_trainer_template_offers_early_stopping() -> None:
    missing = []
    for spec in all_templates():
        if spec.key in WITHOUT_EARLY_STOPPING:
            continue
        if "early_stopping_patience" not in spec.config_schema()["properties"]:
            missing.append(spec.key)
    assert not missing, f"erken durdurma sunmayan sablon: {missing}"


def test_exemptions_carry_a_reason() -> None:
    keys = {spec.key for spec in all_templates()}
    for key, reason in WITHOUT_EARLY_STOPPING.items():
        assert key in keys, f"artik olmayan sablon muaf tutulmus: {key}"
        assert len(reason) > 40, f"{key} icin gerekce yetersiz"


def test_tabular_keeps_its_native_mechanism() -> None:
    """Ayni seyi iki yerde tutmak, birinin unutulmasi demektir."""
    schema = get_template("tabular-classification").config_schema()["properties"]
    assert "early_stopping_rounds" in schema
    assert "early_stopping_patience" not in schema


# --- Kapali durum ------------------------------------------------------------


def test_zero_means_off() -> None:
    assert early_stop.requested_patience({"early_stopping_patience": 0}) == 0
    assert early_stop.callbacks({"early_stopping_patience": 0}) == []
    assert (
        early_stop.training_argument_overrides(
            {"early_stopping_patience": 0}, metric_key="eval_loss"
        )
        == {}
    )


def test_a_missing_field_means_off() -> None:
    """Alani tasimayan sablonlarda sessizce calismamalidir."""
    assert early_stop.requested_patience({}) == 0


def test_a_boolean_is_not_a_patience() -> None:
    """`True` Python'da 1'dir; sabir olarak okunmasi sessiz bir hata olurdu."""
    assert early_stop.requested_patience({"early_stopping_patience": True}) == 0


# --- On kosullar -------------------------------------------------------------


def test_without_a_validation_split_it_is_refused() -> None:
    config = {"early_stopping_patience": 3, "eval_every_n_steps": 10}
    with pytest.raises(early_stop.EarlyStoppingUnavailable) as error:
        early_stop.assert_available(config, has_eval_dataset=False)
    # Kullanici NE YAPACAGINI ogrenmeli.
    assert "validation" in str(error.value)
    assert "0 yapin" in str(error.value)


def test_without_periodic_evaluation_it_is_refused() -> None:
    config = {"early_stopping_patience": 3, "eval_every_n_steps": 0}
    with pytest.raises(early_stop.EarlyStoppingUnavailable) as error:
        early_stop.assert_available(config, has_eval_dataset=True)
    assert "eval_every_n_steps" in str(error.value)


def test_when_off_the_preconditions_do_not_apply() -> None:
    """Kapaliyken degerlendirme yoklugu bir hata degildir."""
    early_stop.assert_available({"early_stopping_patience": 0}, has_eval_dataset=False)


# --- Acik durum --------------------------------------------------------------


def test_the_overrides_make_the_trainer_accept_the_callback() -> None:
    config = {"early_stopping_patience": 2, "eval_every_n_steps": 10, "save_every_n_steps": 100}
    overrides = early_stop.training_argument_overrides(config, metric_key="eval_f1_macro")
    assert overrides["load_best_model_at_end"] is True
    assert overrides["metric_for_best_model"] == "eval_f1_macro"
    assert overrides["greater_is_better"] is True


def test_loss_is_lower_is_better() -> None:
    """Yon metrikten turetilir; ters yon sessizce yanlis modeli secerdi."""
    config = {"early_stopping_patience": 2, "eval_every_n_steps": 10}
    assert (
        early_stop.training_argument_overrides(config, metric_key="eval_loss")["greater_is_better"]
        is False
    )
    assert (
        early_stop.training_argument_overrides(config, metric_key="eval_wer")["greater_is_better"]
        is False
    )


def test_save_steps_are_aligned_with_evaluation() -> None:
    """Trainer, en iyi modeli yukleyebilmek icin hizalama ister.

    Kullanicinin verdigi `save_every_n_steps` degerlendirmeye bolunmuyorsa
    Trainer kosu BASINDA hata verir; kaydetme degerlendirmeye hizalanir.
    """
    misaligned = {"early_stopping_patience": 2, "eval_every_n_steps": 10, "save_every_n_steps": 25}
    assert early_stop.aligned_save_steps(misaligned) == 10
    aligned = {"early_stopping_patience": 2, "eval_every_n_steps": 10, "save_every_n_steps": 100}
    assert early_stop.aligned_save_steps(aligned) == 100


def test_alignment_only_applies_when_early_stopping_is_on() -> None:
    """Kapaliyken kullanicinin verdigi deger DEGISTIRILMEZ."""
    config = {"early_stopping_patience": 0, "eval_every_n_steps": 10, "save_every_n_steps": 25}
    assert early_stop.aligned_save_steps(config) == 25


def test_the_save_value_comes_from_exactly_one_place() -> None:
    """Ayni degeri iki yoldan vermek cakisma uretti.

    Canli yasandi: hem betigin `save_steps=` parametresi hem de
    `**training_argument_overrides(...)` ayni anahtari veriyordu ve
    kosu "got multiple values for keyword argument 'save_steps'" ile
    dustu. Override artik `save_steps` DONDURMEZ.
    """
    overrides = early_stop.training_argument_overrides(
        {"early_stopping_patience": 2, "eval_every_n_steps": 10}, metric_key="eval_loss"
    )
    assert "save_steps" not in overrides
    for script in SCRIPTS:
        source = (REPO / "training" / script / "train.py").read_text(encoding="utf-8")
        # ORPO argumanlari sozluk olarak kurar; digerleri anahtar-deger.
        assert "early_stop.aligned_save_steps(config)" in source, script
        assert 'config.get("save_every_n_steps"' not in source.replace(
            "early_stop.aligned_save_steps", ""
        ), f"{script}: hizalanmamis save_steps kalmis"


# --- Betiklere baglanmis mi --------------------------------------------------


SCRIPTS = (
    "text_classification",
    "token_classification",
    "vision_classification",
    "audio_classification",
    "asr",
    "cross_encoder_rerank",
    "llm_sft_lora",
    "llm_orpo_lora",
    "llm_continued_pretrain",
    "embedding",
)


@pytest.mark.parametrize("script", SCRIPTS)
def test_the_script_wires_all_three_pieces(script: str) -> None:
    """Callback, argument override ve on kosul kontrolu BIRLIKTE gerekir.

    Yalnizca callback eklemek, kosu basinda `EarlyStoppingCallback
    requires load_best_model_at_end = True` hatasi verirdi.
    """
    source = (REPO / "training" / script / "train.py").read_text(encoding="utf-8")
    assert "early_stop.callbacks(config)" in source, "callback eksik"
    assert "early_stop.training_argument_overrides(" in source, "argument override eksik"
    assert "early_stop.assert_available(" in source, "on kosul kontrolu eksik"


def test_the_helper_lives_in_one_place() -> None:
    """On betikte kopyalamak, bu projede defalarca ayrisma uretti."""
    for script in SCRIPTS:
        source = (REPO / "training" / script / "train.py").read_text(encoding="utf-8")
        assert "EarlyStoppingCallback(" not in source, f"{script}: yerel kopya"


# --- gradient checkpointing reentrant olmamali -----------------------------------


@pytest.mark.parametrize("script", SCRIPTS)
def test_gradient_checkpointing_is_never_reentrant(script: str) -> None:
    """transformers'in varsayilani reentrant checkpointing'dir. wav2vec2 ses
    siniflandirmasi bu yuzden hic ogrenmiyordu (kayip ln 4'te sabit, Arch,
    RTX 4060, 2026-10-07); ayni kurulum non-reentrant ile ogrenir. Trainer'a
    checkpointing veren her betik non-reentrant'i acikca ister."""
    source = (REPO / "training" / script / "train.py").read_text(encoding="utf-8")
    if "gradient_checkpointing=" not in source:
        return
    assert "use_reentrant" in source and '"use_reentrant": True' not in source, script
    assert source.count("gradient_checkpointing_kwargs") >= 1, script
