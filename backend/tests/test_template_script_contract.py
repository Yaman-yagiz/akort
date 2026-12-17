"""Sablon semasi <-> egitim betigi sozlesmesi (statik, Docker gerekmez).

`test_config_fields_are_used.py` "formdaki her alan betikte OKUNUYOR mu"
sorusunu soruyor. Canli testler bunun yetmedigini gosterdi: alan okunup
yine de yanlis/etkisiz kullanilabiliyor. Burada sema ile betik arasindaki
DAVRANIS sozlesmeleri otomatik denetlenir:

- `metric_for_best_model` secenekleri betigin GERCEKTEN urettigi
  metriklerin alt kumesi (BUG-1: sema `f1_micro`/`pr_auc` sunuyor, betik
  uretmiyordu; is ilk degerlendirmede KeyError ile dusuyordu).
- `supports_resume=True` olan her sablonun betigi checkpoint'ten GERCEKTEN
  devam eder (BUG-16: ORPO/embedding/ses/ASR adim 1'den basliyordu).
- Metrik YONU egitim tarafinda tahmin edilmez; backend'deki tek kaynak
  (`metric_semantics`) kullanilir ve ayni vaka dosyasiyla dogrulanir
  (BUG-13: WER icin "yuksek iyi" deniyordu).
- `eval_every_n_steps=0` "degerlendirme yok" demektir (BUG-15).
- Son degerlendirme metrikleri tek yoldan, tek adla yazilir (BUG-17/25).
"""

from __future__ import annotations

import ast
import importlib
import json
import sys
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import pytest
from app.templates import get_template

from .test_config_fields_are_used import SCRIPT_DIRECTORY

ROOT = Path(__file__).resolve().parents[2]
TRAINING = ROOT / "training"
CASES = json.loads(
    (ROOT / "docs" / "contracts" / "metric_semantics_cases.json").read_text(encoding="utf-8")
)


def _script(key: str) -> Path:
    return TRAINING / SCRIPT_DIRECTORY[key] / "train.py"


def _tree(key: str) -> ast.Module:
    return ast.parse(_script(key).read_text(encoding="utf-8"))


def _module_constant(tree: ast.Module, name: str) -> Any:
    for node in tree.body:
        if isinstance(node, ast.Assign) and any(
            isinstance(target, ast.Name) and target.id == name for target in node.targets
        ):
            return ast.literal_eval(node.value)
    return None


def _calls(tree: ast.AST) -> Iterator[ast.Call]:
    for node in ast.walk(tree):
        if isinstance(node, ast.Call):
            yield node


def _call_name(call: ast.Call) -> str:
    func = call.func
    if isinstance(func, ast.Attribute):
        return func.attr
    if isinstance(func, ast.Name):
        return func.id
    return ""


def _returned_dict_keys(function: ast.AST) -> set[str]:
    """Bir fonksiyonun `return {...}` ve `result[...] = ...` ile urettigi sabit anahtarlar."""
    keys: set[str] = set()
    for node in ast.walk(function):
        if isinstance(node, ast.Dict):
            keys.update(
                key.value
                for key in node.keys
                if isinstance(key, ast.Constant) and isinstance(key.value, str)
            )
        if (
            isinstance(node, ast.Assign)
            and len(node.targets) == 1
            and isinstance(node.targets[0], ast.Subscript)
            and isinstance(node.targets[0].slice, ast.Constant)
            and isinstance(node.targets[0].slice.value, str)
        ):
            keys.add(node.targets[0].slice.value)
    return keys


# --- 1. En iyi metrik secenekleri URETILIYOR mu ------------------------------


def _best_metric_templates() -> list[str]:
    return sorted(
        key
        for key in SCRIPT_DIRECTORY
        if "metric_for_best_model" in get_template(key).config_schema()["properties"]
    )


@pytest.mark.parametrize("key", _best_metric_templates())
def test_every_offered_best_metric_is_produced_by_the_script(key: str) -> None:
    options = get_template(key).config_schema()["properties"]["metric_for_best_model"]["enum"]
    produced = _module_constant(_tree(key), "EVAL_METRICS")
    assert produced, f"{key}: betik EVAL_METRICS (uretilen metrikler) bildirmiyor"
    offered = {str(option).removeprefix("eval_") for option in options}
    missing = sorted(offered - set(produced) - {"loss"})
    assert not missing, (
        f"{key}: sema {missing} metrigini sunuyor ama betik uretmiyor "
        f"(uretilen: {sorted(produced)})."
    )


@pytest.mark.parametrize("key", _best_metric_templates())
def test_the_declared_metrics_are_the_ones_the_metric_function_returns(key: str) -> None:
    """EVAL_METRICS bir beyan; metrik fonksiyonunun dondurdugu anahtarlarla ayni olmali."""
    tree = _tree(key)
    produced = set(_module_constant(tree, "EVAL_METRICS") or ())
    returned: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.FunctionDef) and ("metric" in node.name or node.name == "compute"):
            returned |= _returned_dict_keys(node)
    assert produced <= returned, (
        f"{key}: EVAL_METRICS {sorted(produced - returned)} iceriyor ama metrik "
        f"fonksiyonu bunlari dondurmuyor (dondurulen: {sorted(returned)})."
    )


@pytest.mark.parametrize("key", _best_metric_templates())
def test_the_best_metric_is_validated_at_start(key: str) -> None:
    """Uretilmeyen metrik ilk degerlendirmede degil, kosu BASINDA reddedilir."""
    if key == "tabular-classification":
        pytest.skip("Trainer kullanmaz; metrik raporda ve checkpoint'te dogrudan okunur.")
    names = {_call_name(call) for call in _calls(_tree(key))}
    assert "resolve_metric" in names, f"{key}: early_stop.resolve_metric cagrilmiyor"


# --- 2. Devam (resume) sozlesmesi ----------------------------------------------


@pytest.mark.parametrize(
    "key", sorted(k for k in SCRIPT_DIRECTORY if get_template(k).supports_resume)
)
def test_every_resumable_template_really_resumes(key: str) -> None:
    tree = _tree(key)
    calls = list(_calls(tree))
    assert any(_call_name(call) == "prepare_resume" for call in calls), (
        f"{key}: supports_resume=True ama betik common.resume.prepare_resume cagirmiyor"
    )
    train_calls = [
        call
        for call in calls
        if _call_name(call) == "train"
        and isinstance(call.func, ast.Attribute)
        and isinstance(call.func.value, ast.Name)
        and call.func.value.id == "trainer"
    ]
    assert train_calls, f"{key}: trainer.train cagrisi yok"
    for call in train_calls:
        keywords = {keyword.arg for keyword in call.keywords}
        assert "resume_from_checkpoint" in keywords, (
            f"{key}: trainer.train(...) resume_from_checkpoint almadan cagriliyor; "
            "devam isi sessizce adim 1'den baslar"
        )


def test_no_script_silently_falls_back_to_training_from_scratch() -> None:
    """Indirme bos donunce sifirdan baslamak yasak: tek yol `prepare_resume`."""
    offenders = []
    for directory in set(SCRIPT_DIRECTORY.values()):
        source = (TRAINING / directory / "train.py").read_text(encoding="utf-8")
        if 'spec.get("resume_from_checkpoint")' in source or "download_prefix(spec" in source:
            offenders.append(directory)
    assert offenders == []


def test_templates_without_resume_are_declared() -> None:
    """Devam desteklemeyen sablonlar bilincli olarak listelenir."""
    assert {k for k in SCRIPT_DIRECTORY if not get_template(k).supports_resume} == {
        "tabular-classification"
    }


# --- 3. Metrik yonu: tek kaynak ------------------------------------------------


@pytest.fixture(scope="module")
def training_modules() -> Iterator[dict[str, Any]]:
    """`training/common`un saf moduller (torch'suz) - backend ortaminda ice aktarilir."""
    sys.path.insert(0, str(TRAINING))
    try:
        for name in [n for n in sys.modules if n == "common" or n.startswith("common.")]:
            sys.modules.pop(name)
        yield {
            "semantics": importlib.import_module("common.metric_semantics"),
            "early_stop": importlib.import_module("common.early_stop"),
        }
    finally:
        sys.path.remove(str(TRAINING))
        for name in [n for n in sys.modules if n == "common" or n.startswith("common.")]:
            sys.modules.pop(name)


@pytest.mark.parametrize(("key", "expected"), sorted(CASES["lower_is_better"].items()))
def test_training_side_direction_matches_the_shared_cases(
    training_modules: dict[str, Any], key: str, expected: bool
) -> None:
    assert training_modules["semantics"].lower_is_better(key) is expected


@pytest.mark.parametrize(("key", "expected"), sorted(CASES["lower_is_better"].items()))
def test_early_stopping_direction_follows_the_shared_rule(
    training_modules: dict[str, Any], key: str, expected: bool
) -> None:
    """`greater_is_better` = not lower_is_better; WER'de dusuk iyi (BUG-13)."""
    early_stop = training_modules["early_stop"]
    trainer_name = early_stop.trainer_metric_name(key.split("/")[-1])
    overrides = early_stop.training_argument_overrides(
        {"early_stopping_patience": 2}, metric_key=trainer_name
    )
    assert overrides["greater_is_better"] is (
        not training_modules["semantics"].lower_is_better(trainer_name)
    )


def test_asr_wer_is_minimised_everywhere(training_modules: dict[str, Any]) -> None:
    early_stop = training_modules["early_stop"]
    overrides = early_stop.training_argument_overrides(
        {"early_stopping_patience": 1}, metric_key="eval_wer_normalized"
    )
    assert overrides["greater_is_better"] is False
    # Checkpoint "en iyi"si de ayni yonde: 0.5, 0.3, 0.4 -> en iyi 0.3.
    best = None
    for value in (0.5, 0.3, 0.4):
        if early_stop.is_improvement("eval_wer_normalized", value, best):
            best = value
    assert best == 0.3


def test_whisper_labels_drop_the_decoder_start_not_the_bos() -> None:
    """Etiketin basindaki <|startoftranscript|> modelin decoder_start_token_id'sidir.

    Whisper tokenizer'inin bos'u <|endoftext|>'tir (50257; SOT 50258). Collator
    bos ile karsilastirdigi icin SOT hic atilmiyordu: model kaymis dizide
    egitiliyor, kayip dusuyor ama uretim donguye giriyordu (canli, 2026-10-09:
    FLEURS-tr dogrulama WER'i 0,13 -> 0,52; bf16 LoRA'da 6,6).
    """
    tree = ast.parse((TRAINING / "asr" / "train.py").read_text(encoding="utf-8"))
    collator = next(
        node for node in tree.body if isinstance(node, ast.ClassDef) and node.name == "AsrCollator"
    )
    names = {node.attr for node in ast.walk(collator) if isinstance(node, ast.Attribute)} | {
        node.id for node in ast.walk(collator) if isinstance(node, ast.Name)
    }
    assert "bos_token_id" not in names
    assert "decoder_start_token_id" in names
    calls = [
        node
        for node in ast.walk(tree)
        if isinstance(node, ast.Call) and getattr(node.func, "id", None) == "AsrCollator"
    ]
    assert calls and all(
        any(k.arg == "decoder_start_token_id" for k in call.keywords) for call in calls
    ), "egitim collator'a modelin decoder_start_token_id'sini vermeli"


FULL_FINETUNE_TEMPLATES = (
    "text-classification",
    "token-classification",
    "vision-classification",
    "audio-classification",
    "cross-encoder-rerank",
    "embedding-finetune",
)


def _passes_full_precision(call: ast.Call) -> bool:
    return any(
        isinstance(keyword.value, ast.Call)
        and getattr(keyword.value.func, "id", None) == "full_precision_kwarg"
        and keyword.arg in (None, "model_kwargs")
        for keyword in call.keywords
    )


@pytest.mark.parametrize("key", FULL_FINETUNE_TEMPLATES)
def test_full_finetune_loads_the_master_weights_in_fp32(key: str) -> None:
    """transformers 5 agirliklari dosyadaki tiple yukler (`dtype="auto"`).

    deberta-v3-base fp16 saklanir; ana kopya fp16 kalinca AdamW 5. adimda
    NaN gradyan uretiyordu (canli, 2026-10-09, bf16 acik ve kapali). Tum
    agirliklari egitilen sablon modeli acikca fp32 yukler.
    """
    loads = [
        call
        for call in _calls(_tree(key))
        if (
            getattr(call.func, "attr", None) == "from_pretrained"
            and getattr(call.func.value, "id", "").startswith("AutoModelFor")
        )
        or getattr(call.func, "attr", None) == "Transformer"
    ]
    assert loads, f"{key}: model yuklemesi bulunamadi"
    assert all(_passes_full_precision(call) for call in loads), key


def test_encoder_evaluation_loads_the_model_in_fp32() -> None:
    tree = ast.parse((TRAINING / "evaluation" / "evaluate.py").read_text(encoding="utf-8"))
    loads = [
        call
        for call in _calls(tree)
        if getattr(call.func, "attr", None) == "from_pretrained"
        and getattr(call.func.value, "id", None)
        in {"AutoModelForSequenceClassification", "AutoModelForSpeechSeq2Seq"}
    ]
    assert len(loads) == 2
    assert all(_passes_full_precision(call) for call in loads)


def test_no_training_script_guesses_metric_direction() -> None:
    """Yon kurali egitim tarafinda da kopyalanmaz (backend testinin kardesi)."""
    offenders = []
    for path in TRAINING.rglob("*.py"):
        if ".venv" in path.parts or path.name in {"metric_semantics.py", "metrics.py"}:
            continue
        text = path.read_text(encoding="utf-8")
        if '"loss" in self.metric_key' in text or 'endswith(("wer", "cer"))' in text:
            offenders.append(str(path.relative_to(TRAINING)))
        if '"loss" in metric_key' in text:
            offenders.append(str(path.relative_to(TRAINING)))
    assert offenders == []


def test_best_metric_validation_rejects_a_metric_the_script_does_not_produce(
    training_modules: dict[str, Any],
) -> None:
    early_stop = training_modules["early_stop"]
    assert (
        early_stop.resolve_metric(
            {"metric_for_best_model": "f1_macro"}, produced=("f1_macro",), default="f1_macro"
        )
        == "eval_f1_macro"
    )
    assert (
        early_stop.resolve_metric(
            {"metric_for_best_model": "eval_loss"}, produced=("f1_macro",), default="f1_macro"
        )
        == "eval_loss"
    )
    with pytest.raises(early_stop.MetricNotProduced, match="f1_micro"):
        early_stop.resolve_metric(
            {"metric_for_best_model": "f1_micro"}, produced=("f1_macro",), default="f1_macro"
        )


# --- 4. Degerlendirme takvimi ---------------------------------------------------


def test_zero_eval_interval_means_no_periodic_evaluation(
    training_modules: dict[str, Any],
) -> None:
    """`eval_every_n_steps=0` -> HF `eval_strategy="no"` (eskiden her log adiminda eval)."""
    early_stop = training_modules["early_stop"]
    assert early_stop.evaluation_arguments({"eval_every_n_steps": 0}, has_eval_dataset=True) == {
        "eval_strategy": "no"
    }
    assert early_stop.evaluation_arguments({"eval_every_n_steps": 25}, has_eval_dataset=True) == {
        "eval_strategy": "steps",
        "eval_steps": 25,
    }
    assert early_stop.evaluation_arguments({"eval_every_n_steps": 25}, has_eval_dataset=False) == {
        "eval_strategy": "no"
    }


@pytest.mark.parametrize(
    "key", sorted(k for k in SCRIPT_DIRECTORY if k != "tabular-classification")
)
def test_every_trainer_script_uses_the_shared_evaluation_schedule(key: str) -> None:
    source = _script(key).read_text(encoding="utf-8")
    assert "evaluation_arguments(" in source, f"{key}: ortak degerlendirme takvimi kullanilmiyor"
    assert "eval_steps=int(config.get(" not in source, f"{key}: `or None` kalibi geri gelmis"


# --- 5. Son metrikler tek yoldan -----------------------------------------------


@pytest.mark.parametrize("key", sorted(SCRIPT_DIRECTORY))
def test_final_evaluation_is_not_reported_twice(key: str) -> None:
    """`trainer.evaluate()` sonucu `on_log` ile zaten yazilir; elle ikinci kez yazilmaz."""
    source = _script(key).read_text(encoding="utf-8")
    assert "for key, value in trainer.evaluate().items()" not in source
    assert 'key.replace("eval_", "eval/")' not in source
    # Son adimda zaten olculmus model ikinci kez olculmez (ayni adimda kopya noktalar).
    assert "trainer.evaluate()" not in source, f"{key}: early_stop.final_evaluation kullanin"


def test_metric_names_are_normalised_in_one_place() -> None:
    callbacks = (TRAINING / "common" / "callbacks.py").read_text(encoding="utf-8")
    assert "def platform_metric_name" in callbacks
    assert 'key if "/" in key' not in callbacks, "yarim onekli ORPO anahtarlari (BUG-25)"


# --- 6. Sema dogrulamasi: betigin kaldiramayacagi degerler -----------------------


@pytest.mark.parametrize("bad", [[], [0], [-3], [1, 0]])
@pytest.mark.parametrize("key", ["cross-encoder-rerank", "embedding-finetune"])
def test_eval_k_values_must_be_positive_and_non_empty(key: str, bad: list[int]) -> None:
    from app.core.errors import ValidationError

    with pytest.raises(ValidationError):
        get_template(key).parse_config({"eval_k_values": bad})


def test_constant_scheduler_with_warmup_is_rejected() -> None:
    from app.core.errors import ValidationError

    with pytest.raises(ValidationError) as error:
        get_template("text-classification").parse_config(
            {"lr_scheduler": "constant", "warmup_ratio": 0.1}
        )
    assert "constant_with_warmup" in str(error.value.detail["errors"])
    get_template("text-classification").parse_config(
        {"lr_scheduler": "constant", "warmup_ratio": 0}
    )
    get_template("text-classification").parse_config(
        {"lr_scheduler": "constant_with_warmup", "warmup_ratio": 0.1}
    )


def test_native_categoricals_reach_both_boosting_libraries() -> None:
    """S12: `categorical_encoding="native"` XGBoost'ta ordinal ile ayni egitimi veriyordu.

    Sema `native`i iki algoritmaya da sunuyor; betik ikisinde de kolonlari
    KATEGORIK olarak bildirmeli (LightGBM `categorical_feature`, XGBoost
    `enable_categorical` + `feature_types`).
    """
    source = _script("tabular-classification").read_text(encoding="utf-8")
    assert 'fit_kwargs["categorical_feature"] = categorical_indices' in source
    assert '"enable_categorical": True' in source
    assert '"feature_types"' in source


def test_tabular_early_stopping_follows_the_chosen_metric() -> None:
    """S12: `metric_for_best_model` erken durdurmayi yonlendirir (logloss sabit degil)."""
    source = _script("tabular-classification").read_text(encoding="utf-8")
    assert "first_metric_only=True" in source
    assert "_LGBM_BUILTIN" in source and "_XGB_BUILTIN" in source


def test_sft_reads_the_registered_dataset_format() -> None:
    """BUG-22: SFT betigi satirlari veri setinin KAYITLI formatina gore okur."""
    source = _script("llm-sft-lora").read_text(encoding="utf-8")
    assert "resolve_chat_format(spec, config)" in source
    assert 'config.get("dataset_format", "instruction")' not in source
