"""Erken durdurma, degerlendirme takvimi ve "en iyi" metrik secimi.

Platformda erken durdurma YALNIZCA tabular sablonunda vardi (LightGBM ve
XGBoost'un kendi `early_stopping_rounds` mekanizmasi). Transformer tabanli
on sablonun hicbirinde yoktu: iyilesme onuncu adimda dursa bile kosu
sonuna kadar surer ve GPU saati bosa giderdi.

`EarlyStoppingCallback` HER Trainer ile calisir ama uc SART ister:

  1. Degerlendirme acik olmali (`eval_strategy != "no"`),
  2. `load_best_model_at_end=True`,
  3. `save_strategy` ile `eval_strategy` AYNI olmali.

Ucu de saglanamiyorsa erken durdurma SESSIZCE atlanmaz: kullanici
alani acikca actiysa, calismadigini bilmelidir (B9'un dersi).

Metrik YONU (dusuk mu iyi) burada tahmin EDILMEZ: `common.metric_semantics`
backend'deki tek kaynagin kopyasidir (`make sync-metrics`). Eskiden burada
alt-dizgi kurali yaziliydi ("loss" iceriyor mu, wer/cer ile bitiyor mu); `eval_wer_normalized`
bu kurala uymadigi icin ASR'de erken durdurma iyilesmeyi kotulesme sayiyor
ve `load_best_model_at_end` en KOTU modeli yukluyordu (BUG-training-13).
"""

from __future__ import annotations

import math
from collections.abc import Iterable
from typing import Any

from common import instruction_guard
from common.metric_semantics import lower_is_better


class EarlyStoppingUnavailable(RuntimeError):
    """Erken durdurma istendi ama on kosullari saglanmiyor."""


class MetricNotProduced(RuntimeError):
    """Secilen metrik bu betigin urettigi metrikler arasinda yok."""


def requested_patience(config: dict[str, Any]) -> int:
    """Kullanicinin istedigi sabir. 0 = kapali."""
    value = config.get("early_stopping_patience")
    if not isinstance(value, int) or isinstance(value, bool):
        return 0
    return max(0, value)


def eval_interval(config: dict[str, Any]) -> int:
    """Periyodik degerlendirme araligi (adim). 0 = periyodik degerlendirme YOK."""
    value = config.get("eval_every_n_steps")
    if value is None:
        return 0
    return max(0, int(value))


def evaluation_arguments(config: dict[str, Any], *, has_eval_dataset: bool) -> dict[str, Any]:
    """`TrainingArguments` icin degerlendirme takvimi.

    `eval_every_n_steps=0` "periyodik degerlendirme yok" demektir. Eskiden
    HF'ye `eval_strategy="steps", eval_steps=None` gidiyordu; HF bunu
    `logging_steps`'e esitliyor ve HER log adiminda degerlendirme yapiyordu -
    ASR'de her 5 adimda uretimli degerlendirme (BUG-training-15).
    """
    interval = eval_interval(config)
    if has_eval_dataset and interval:
        return {"eval_strategy": "steps", "eval_steps": interval}
    return {"eval_strategy": "no"}


def assert_available(config: dict[str, Any], *, has_eval_dataset: bool) -> None:
    """Erken durdurma kosullari saglaniyor mu.

    Kosul saglanmiyorken sessizce gecmek, kullanicinin actigini sandigi
    bir korumayi vermemek olurdu.
    """
    if not requested_patience(config):
        return
    if not has_eval_dataset:
        raise EarlyStoppingUnavailable(
            "Erken durdurma bir dogrulama bolumu gerektirir; bu veri "
            "setinde validation split yok. Split oranlarini duzeltin ya "
            "da `early_stopping_patience` degerini 0 yapin."
        )
    if not eval_interval(config):
        raise EarlyStoppingUnavailable(
            "Erken durdurma periyodik degerlendirme gerektirir; "
            "`eval_every_n_steps` 0. Bir deger verin ya da "
            "`early_stopping_patience` degerini 0 yapin."
        )


def trainer_metric_name(name: str) -> str:
    """Semadaki metrik adi -> Trainer'in `compute_metrics` sonrasi adi.

    `f1_macro` -> `eval_f1_macro`; `eval_loss` zaten onekli.
    """
    name = str(name).strip()
    if name.startswith("eval_"):
        return name
    if name.startswith("eval/"):
        return "eval_" + name[len("eval/") :]
    return f"eval_{name}"


def resolve_metric(
    config: dict[str, Any],
    *,
    produced: Iterable[str],
    default: str,
) -> str:
    """Secilen "en iyi" metriginin Trainer adini dondurur; URETILMIYORSA durur.

    `produced`: betigin degerlendirmede GERCEKTEN urettigi metrikler
    (onek olmadan; `loss` her zaman uretilir). Eskiden sema
    `f1_micro`/`pr_auc` sunuyordu, betik yalnizca `f1_macro`/`accuracy`
    uretiyordu: is ilk degerlendirmede `KeyError: eval_f1_micro` ile
    dusuyor, erken durdurma kapaliyken checkpoint metrigi hep bos kaliyordu
    (BUG-training-1). Artik kosu basinda, ne oldugunu soyleyen bir hatayla
    durulur; sema ile betik arasindaki tutarlilik ayrica statik testle
    korunur (`backend/tests/test_template_script_contract.py`).
    """
    choice = str(config.get("metric_for_best_model") or default)
    trainer_name = trainer_metric_name(choice)
    bare = trainer_name[len("eval_") :]
    available = {str(name) for name in produced} | {"loss"}
    if bare not in available:
        raise MetricNotProduced(
            f"`metric_for_best_model`='{choice}' bu egitim betigi tarafindan uretilmiyor. "
            f"Uretilen metrikler: {', '.join(sorted(available))}."
        )
    return trainer_name


def training_argument_overrides(config: dict[str, Any], *, metric_key: str) -> dict[str, Any]:
    """`TrainingArguments`a eklenecek alanlar. Kapaliysa bos sozluk.

    `metric_key` Trainer'in bildigi ad olmalidir (`eval_` onekli ya da
    `eval_loss`). Yon `metric_semantics`ten gelir: backend'in checkpoint
    secimi, saklama politikasi ve panelle AYNI kural.
    """
    if not requested_patience(config):
        return {}
    return {
        "load_best_model_at_end": True,
        "metric_for_best_model": metric_key,
        "greater_is_better": not lower_is_better(metric_key),
    }


def is_improvement(metric_key: str, candidate: float, incumbent: float | None) -> bool:
    """`candidate`, `incumbent`ten DAHA IYI mi (yon metric_semantics'ten)."""
    if incumbent is None:
        return True
    if lower_is_better(metric_key):
        return candidate < incumbent
    return candidate > incumbent


def aligned_save_steps(config: dict[str, Any], default: int = 100) -> int:
    """`save_steps`: erken durdurma acikken degerlendirmeye HIZALANMIS.

    Trainer, en iyi modeli yukleyebilmek icin kaydetme ve degerlendirme
    adimlarinin ortusmesini ister; ortusmezse kosu basinda hata verir.

    Bu deger tek yerden uretilir. Ilk yazdigim halde hizalamayi
    `training_argument_overrides` iceriden donduruyordu ve betiklerin
    kendi `save_steps` parametresiyle CAKISIYORDU:
    "got multiple values for keyword argument 'save_steps'". Ayni
    degeri iki yoldan vermek, tam da bu projede kovalanan hata sinifi.
    """
    save_steps = int(config.get("save_every_n_steps") or default)
    units = []
    if requested_patience(config) and eval_interval(config):
        units.append(eval_interval(config))
    # Talimat izleme korumasi 'stop' kipinde de: her kayit bir olcum adimi
    # olmali ki kaydedilen her checkpoint korumayi gecmis olsun
    # (`common/instruction_guard.py`). Olcum araligi degerlendirmeden ayri
    # olabilir; kayit ikisinin ortak kati olur.
    if instruction_guard.requires_aligned_saves(config) and instruction_guard.interval(config):
        units.append(instruction_guard.interval(config))
    if not units:
        return save_steps
    unit = math.lcm(*units)
    return unit if save_steps % unit else save_steps


def best_step(trainer: Any) -> int | None:
    """`load_best_model_at_end` ile geri yuklenen checkpoint'in adimi."""
    best = str(getattr(trainer.state, "best_model_checkpoint", None) or "").rstrip("/")
    tail = best.rsplit("checkpoint-", 1)[-1] if "checkpoint-" in best else ""
    return int(tail) if tail.isdigit() else None


def model_swapped(trainer: Any) -> bool:
    """Egitim sonunda SON adimdan farkli bir checkpoint mi yuklendi."""
    if not getattr(trainer.args, "load_best_model_at_end", False):
        return False
    step = int(trainer.state.global_step or 0)
    best = best_step(trainer)
    return best is not None and best != step


def final_evaluation(trainer: Any, *, restored_step: int | None = None) -> dict[str, Any]:
    """Egitim sonu degerlendirmesi: ayni modeli IKINCI KEZ olcmez.

    Son adimda periyodik degerlendirme zaten yapildiysa ve model degismediyse
    (`load_best_model_at_end` baska bir checkpoint'i yuklemediyse) sonuc
    log gecmisinden okunur. Eskiden her durumda `trainer.evaluate()`
    cagriliyordu: ayni adimda ayni metrikler (ve `eval/runtime` gibi
    zamanlamalar farkli degerlerle) ikinci kez yaziliyordu (BUG-training-17).

    En iyi checkpoint geri yuklendiyse olculen sey SON ADIM degil, KAYDEDILEN
    modeldir. Bu sonuc eskiden son adima ikinci bir nokta olarak yaziliyordu
    ve grafik o adimin gercek degerinin yerine en iyi checkpoint'in degerini
    gosteriyordu (6. adimda PR-AUC 0.79 iken 0.75). Artik ayri bir
    `final_metrics` olayi olarak gider: ozet (kaydedilen model) gunceller,
    zaman serisine nokta eklemez.

    Metrikler `PlatformCallback.on_log` ile TEK yoldan raporlanir; bu
    fonksiyon yalnizca sonucu (or. perplexity turetmek icin) dondurur.

    `restored_step`: talimat izleme korumasi son iyi checkpoint'i geri
    yukledi (`instruction_guard.restore_last_good`). Olculen model o adimin
    modelidir; `load_best_model_at_end` ile ayni yoldan `final_metrics` olur.
    """
    state = trainer.state
    step = int(state.global_step or 0)
    if restored_step is not None:
        return _evaluate_saved_model(trainer, best=restored_step, step=step)
    logged = [
        entry
        for entry in state.log_history
        if int(entry.get("step", -1)) == step and any(key.startswith("eval_") for key in entry)
    ]
    swapped = model_swapped(trainer)
    if logged and not swapped:
        return dict(logged[-1])
    if not swapped:
        return dict(trainer.evaluate())
    return _evaluate_saved_model(trainer, best=best_step(trainer), step=step)


def _evaluate_saved_model(trainer: Any, *, best: int | None, step: int) -> dict[str, Any]:
    """Son adimdan farkli, kaydedilen modelin olcumu: zaman serisine nokta eklemez."""
    hooks = [
        callback
        for callback in trainer.callback_handler.callbacks
        if hasattr(callback, "begin_final_evaluation")
    ]
    for callback in hooks:
        callback.begin_final_evaluation(best)
    try:
        return dict(trainer.evaluate())
    finally:
        for callback in hooks:
            callback.end_final_evaluation(step)


def report_perplexity(
    reporter: Any, trainer: Any, metrics: dict[str, Any], *, restored_step: int | None = None
) -> None:
    """Son degerlendirmenin kaybindan `eval/perplexity` (= exp(eval_loss)).

    Perplexity kayiptan turetildigi icin siralamasi kayipla aynidir; ama
    tarama ve karsilastirma ekranlari onu ayri bir metrik olarak sunar.
    Eskiden yalnizca surekli on-egitim raporluyordu: SFT taramasinda
    `eval/perplexity` secilince hicbir deneme siralanamiyordu ("metrik yok").
    """
    loss = metrics.get("eval_loss")
    if not isinstance(loss, int | float):
        return
    import math

    perplexity = float(math.exp(min(20.0, float(loss))))
    step = int(trainer.state.global_step)
    if restored_step is not None or model_swapped(trainer):
        # Kayip en iyi (ya da geri yuklenen) checkpoint'ten; son adimin noktasi degil.
        reporter.final_metrics(
            {"eval/perplexity": perplexity},
            step=step,
            best_step=restored_step if restored_step is not None else best_step(trainer),
        )
    else:
        reporter.metric("eval/perplexity", perplexity, step=step)


def callbacks(config: dict[str, Any]) -> list[Any]:
    """Erken durdurma callback'i. Kapaliysa bos liste."""
    patience = requested_patience(config)
    if not patience:
        return []
    from transformers import EarlyStoppingCallback

    threshold = float(config.get("early_stopping_threshold") or 0.0)
    return [
        EarlyStoppingCallback(
            early_stopping_patience=patience,
            early_stopping_threshold=threshold,
        )
    ]
