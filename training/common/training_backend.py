"""Egitim arka ucu (konteyner tarafi): Hugging Face ya da Unsloth.

Platform secer (`backend/app/services/training_backend.py`) ve config.json'un
ust duzeyine `training_backend` olarak yazar. Unsloth, transformers / peft /
trl'den ONCE import edilmelidir; aksi halde yamalarinin bir kismi
uygulanmaz. Bu yuzden secim surec basinda `common/backend_bootstrap.py`
tarafindan okunur ve Unsloth orada yuklenir.

Iki arka ucta AYNI kalanlar: tokenizer (AutoTokenizer; platformdaki
tokenizasyon onizlemesiyle ayni), veri isleme ve label maskesi, Trainer,
PlatformCallback, checkpoint/erken durdurma/ornekleme ve kaydedilen adaptor
bicimi (PEFT). Degisen yalnizca taban modelin yuklenmesi ve LoRA
katmanlarinin kurulmasidir.

Unsloth'a iki sey ZORLA verilir:

  - `use_exact_model_name=True`: Unsloth varsayilan olarak model adini kendi
    onceden quantize edilmis deposuna (`unsloth/...-bnb-4bit`) yonlendirir.
    Bu, katalogdaki modelden BASKA bir depoyu indirmek olurdu: cevrimdisi
    onbellek bozulur, model kokeni ve lisans kaydi yanlis olur, adaptorun
    `base_model_name_or_path` alani baska bir depoyu gosterir.
  - `fix_tokenizer=False`: tokenizer platformunkidir; Unsloth'un tokenizer
    duzeltmesi modele dokunmasin (gomme boyutu degismesin).

Bu iki parametreyi tanimayan bir Unsloth surumunde egitim BASLAMAZ; sessizce
baska bir model egitmek yerine acik bir hatayla durur.
"""

from __future__ import annotations

import contextlib
import importlib
import inspect
import json
import os
from collections.abc import Iterator
from pathlib import Path
from typing import Any

HF = "hf"
UNSLOTH = "unsloth"

# `all-linear` PEFT'in anahtar kelimesidir; Unsloth acik liste ister. Unsloth'un
# destekledigi decoder mimarilerinde dogrusal projeksiyonlar bunlardir
# (lm_head haric - PEFT'in `all-linear` tanimi da onu disarida birakir).
ALL_LINEAR = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]

# Unsloth'un `from_pretrained`inde ZORUNLU parametreler (bkz. modul aciklamasi).
REQUIRED_LOAD_PARAMETERS = frozenset(
    {"model_name", "max_seq_length", "load_in_4bit", "use_exact_model_name"}
)
REQUIRED_LORA_PARAMETERS = frozenset(
    {"r", "target_modules", "lora_alpha", "lora_dropout", "use_gradient_checkpointing"}
)

_state: dict[str, Any] = {"backend": HF, "module": None, "error": None}


def configured_backend(config_path: Path) -> str:
    """config.json'daki arka uc; okunamazsa ya da tanimsizsa `hf`."""
    try:
        payload = json.loads(config_path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return HF
    value = str((payload or {}).get("training_backend") or HF)
    return value if value in {HF, UNSLOTH} else HF


def bootstrap(config_path: Path | None = None) -> str:
    """Surec basinda: arka ucu oku, Unsloth ise transformers'tan ONCE yukle.

    Yukleme hatasi burada firlatilmaz (henuz Reporter yok); betik
    `require_unsloth()` ile acik bir hata olarak raporlar.
    """
    if config_path is None:
        workspace = Path(os.environ.get("WORKSPACE", "/workspace"))
        config_path = workspace / "config.json"
    backend = configured_backend(config_path)
    _state.update(backend=backend, module=None, error=None)
    if backend == UNSLOTH:
        try:
            _state["module"] = importlib.import_module("unsloth")
        except Exception as exc:  # GPU yok, paket yok, surum uyumsuz...
            _state["error"] = f"{type(exc).__name__}: {exc}"[:500]
    return backend


def active() -> str:
    return str(_state["backend"])


def lora_dropout(config: dict[str, Any]) -> float:
    """LoRA dropout: bos (None) ise arka uca gore, platformun on kontroluyle ayni kural.

    On kontrol degeri doldurur (`services/training_backend.fill_backend_defaults`);
    ondan gecmeyen bir config (duman testi, elle kosu) `float(None)` ile
    cokuyordu. Unsloth'ta 0 (birlesik LoRA cekirdekleri), Hugging Face'te 0.05.
    """
    value = config.get("lora_dropout")
    if value is None:
        return 0.0 if active() == UNSLOTH else 0.05
    return float(value)


def require_unsloth() -> Any:
    """Yuklenmis `unsloth` modulu; yoksa nedeniyle birlikte hata."""
    module = _state["module"]
    if module is None:
        reason = _state["error"] or "on yukleme calismadi (backend_bootstrap import edilmedi)"
        raise RuntimeError(
            "Bu is Unsloth ile kosacak sekilde planlandi ama Unsloth yuklenemedi: "
            f"{reason}. Unsloth yalnizca NVIDIA GPU'lu `-unsloth` imajlarinda vardir "
            "(make build-training-unsloth)."
        )
    return module


def version() -> str | None:
    module = _state["module"]
    return getattr(module, "__version__", None) if module is not None else None


def loss_only_eval(trainer_cls: Any) -> Any:
    """Degerlendirmede yalnizca kayip hesaplayan Trainer sinifi.

    Platform degerlendirmeden yalnizca `eval_loss` okur (`compute_metrics`
    yok); HF Trainer bu durumda `prediction_loss_only=True` ile cagirir.
    Unsloth ise `Trainer.prediction_step`'i yamalayip degerlendirme suresince
    `UNSLOTH_RETURN_LOGITS=1` yapar: birlesik kayip yolu kapanir ve tam logit
    tensoru olusur. Arch'ta (RTX 4060, Qwen3-1.7B) egitim adimi 4.096 tokende
    2,35 GB iken `trainer.evaluate()` 5,17 GB'a cikti (token basina ~0,9 MB,
    152k sozluk x 6 bayt); uzun baglamda sinir egitim degil degerlendirme
    oluyordu. Burada kayip dogrudan hesaplanir; Unsloth'ta logit olusmaz, HF
    yolunda davranis ayni kalir. Logit isteyen cagri (metrik) eski yoldan gider.
    """

    class LossOnlyEval(trainer_cls):  # type: ignore[misc,valid-type]
        def prediction_step(  # type: ignore[no-untyped-def]
            self, model, inputs, prediction_loss_only, ignore_keys=None
        ):
            if not prediction_loss_only or "labels" not in inputs:
                return super().prediction_step(
                    model, inputs, prediction_loss_only, ignore_keys=ignore_keys
                )
            import torch

            inputs = self._prepare_inputs(inputs)
            with torch.no_grad(), self.compute_loss_context_manager():
                loss = self.compute_loss(model, inputs)
            return (loss.mean().detach(), None, None)

    LossOnlyEval.__name__ = f"LossOnlyEval{trainer_cls.__name__}"
    return LossOnlyEval


def trainer_gradient_checkpointing(config: dict[str, Any]) -> bool:
    """`TrainingArguments(gradient_checkpointing=...)` degeri.

    Unsloth kendi gradient checkpointing'ini LoRA kurulumunda acar
    (`use_gradient_checkpointing="unsloth"`); Trainer'inki de acilirsa iki
    mekanizma ayni katmanlari sarar.
    """
    if active() == UNSLOTH:
        return False
    return bool(config.get("gradient_checkpointing", True))


def _kwargs_for(function: Any, wanted: dict[str, Any], required: frozenset[str]) -> dict[str, Any]:
    """Fonksiyonun ACIKCA tanidigi parametreler; zorunlu olan yoksa hata.

    `**kwargs` alan fonksiyona tanimadigi anahtar gecirilmez: Unsloth onlari
    transformers'a iletir ve orada anlamsiz ya da hatali olurlar.
    """
    parameters = inspect.signature(function).parameters
    missing = sorted(name for name in required if name not in parameters)
    if missing:
        raise RuntimeError(
            f"Kurulu Unsloth surumu ({version() or 'bilinmiyor'}) su parametreleri "
            f"tanimiyor: {', '.join(missing)}. Imaji depodaki sabitlerle yeniden "
            "derleyin (make build-training-unsloth)."
        )
    return {name: value for name, value in wanted.items() if name in parameters}


def load_lora_model(
    spec: dict[str, Any],
    config: dict[str, Any],
    reporter: Any,
    *,
    model_ref: str,
    max_seq_length: int,
    target_modules: list[str] | str,
    dtype: Any,
    device_map: Any,
    build_peft_model: Any,
    modules_to_save: list[str] | None = None,
) -> Any:
    """Taban modeli Unsloth ile yukler ve LoRA katmanlarini kurar.

    `build_peft_model` (common/peft_init.py) onceki bir versiyonun
    adaptorunden baslamayi (`init_from_weights`) HF yoluyla ayni kuralla
    yapar; burada yalnizca adaptorun nasil KURULACAGI Unsloth'a gecer.
    """
    fast = require_unsloth().FastLanguageModel
    quantization = str(config.get("quantization") or "none")
    if quantization not in {"4bit-nf4", "none"}:
        raise RuntimeError(
            f"Unsloth yolu '{quantization}' quantization'i desteklemez; platform bu "
            "isi Unsloth'a gondermemeliydi."
        )
    load_kwargs = _kwargs_for(
        fast.from_pretrained,
        {
            "model_name": model_ref,
            "max_seq_length": max_seq_length,
            "dtype": dtype,
            "load_in_4bit": quantization == "4bit-nf4",
            "load_in_8bit": False,
            "full_finetuning": False,
            "token": os.environ.get("HF_TOKEN") or None,
            "device_map": device_map,
            "trust_remote_code": False,
            "use_exact_model_name": True,
            "fix_tokenizer": False,
            "fast_inference": False,
        },
        REQUIRED_LOAD_PARAMETERS,
    )
    model, _tokenizer = fast.from_pretrained(**load_kwargs)
    model.config.use_cache = False

    gradient_checkpointing = bool(config.get("gradient_checkpointing", True))
    checkpointing: str | bool = "unsloth" if gradient_checkpointing else False
    modules = list(ALL_LINEAR) if target_modules == "all-linear" else list(target_modules)
    lora_kwargs = _kwargs_for(
        fast.get_peft_model,
        {
            "r": int(config.get("lora_r", 16)),
            "target_modules": modules,
            "lora_alpha": int(config.get("lora_alpha", 32)),
            "lora_dropout": lora_dropout(config),
            "bias": "none",
            "use_gradient_checkpointing": checkpointing,
            "random_state": int(config.get("seed", 42)),
            "max_seq_length": max_seq_length,
            "modules_to_save": (
                modules_to_save
                if modules_to_save is not None
                else list(config.get("modules_to_save") or []) or None
            ),
            "use_rslora": False,
            "loftq_config": None,
        },
        REQUIRED_LORA_PARAMETERS,
    )
    model = build_peft_model(
        model,
        spec,
        reporter,
        lora_config=None,
        get_peft_model=lambda base, _config: fast.get_peft_model(base, **lora_kwargs),
    )
    if spec.get("init_from_weights"):
        # Onceki adaptor PEFT ile yuklendi; Unsloth'un hizli LoRA yolu ona
        # sonradan uygulanir. Uygulanamazsa egitim dogru kosar ama yavas:
        # bu, kanitta gorunsun diye uyari olarak raporlanir.
        patch = getattr(fast, "patch_peft_model", None)
        if patch is None:
            reporter.warning(
                "unsloth_lora_not_patched",
                {"reason": "patch_peft_model yok", "unsloth": version()},
            )
        else:
            model = patch(model, use_gradient_checkpointing=checkpointing)
    reporter.log(
        f"Egitim arka ucu: Unsloth {version() or '?'} (FastLanguageModel; "
        f"quantization={quantization}, gradient_checkpointing={checkpointing!r}, "
        f"hedef katmanlar={','.join(modules)})"
    )
    return model


def patch_preference_trainers() -> None:
    """TRL tercih egiticileri (DPO/ORPO/KTO) icin Unsloth yamasi."""
    if active() != UNSLOTH:
        return
    patch = getattr(require_unsloth(), "PatchDPOTrainer", None)
    if patch is not None:
        patch()


def _checkpointing_mode(model: Any) -> Any:
    """Katmanlardaki gradient checkpointing kipi ("unsloth", True ya da False)."""
    modules = model.modules() if hasattr(model, "modules") else []
    return next(
        (v for v in (getattr(m, "gradient_checkpointing", False) for m in modules) if v), False
    )


@contextlib.contextmanager
def generation(model: Any) -> Iterator[None]:
    """Egitim ortasinda uretim: Unsloth modeli once cikarim kipine alinmali.

    Donuste kurulumdaki gradient checkpointing kipi geri yuklenir. `for_training`
    varsayilaniyla (True) cagrilirsa checkpointing'i KAPALI kurulmus modelin
    katmanlari `gradient_checkpointing=True` olur ama `_gradient_checkpointing_func`
    hic tanimlanmamistir: sonraki adim AttributeError ile duser (Arch, RTX 4060:
    Qwen2.5-0.5B SFT, sample_every_n_steps ile). Unsloth'un kendi generate
    sarmalayicisi da kipi ayni bicimde saklar.
    """
    if active() != UNSLOTH:
        yield
        return
    fast = require_unsloth().FastLanguageModel
    mode = _checkpointing_mode(model)
    fast.for_inference(model)
    try:
        yield
    finally:
        fast.for_training(model, use_gradient_checkpointing=mode)
