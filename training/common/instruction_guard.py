"""Talimat izleme korumasi: egitim sirasinda talimat sinamasi, istenirse durdurma.

Canli (2026-10-04): 11 bin Turkce hukuk ornegiyle 3 epoch egitilen Qwen2.5 1.5B
talimat sinamasinda 12'de 0 aldi (taban model 5). Dogrulama kaybi egitimin
sonuna kadar iyilesti; kayba bakan erken durdurma (`common/early_stop.py`)
bu kaybi GOREMEZ. Koruma, oturumdaki sinamanin AYNI setini
(`common/instruction_probes.py`, backend'in kopyasi) degerlendirme adimlarinda
o anki modelle kosar.

Kipler (`instruction_guard`):
  off      kapali
  measure  her olcum adiminda olcer; `eval/instruction_pass_rate` metrigi ve
           bir log satiri yazar
  stop     olcer; gecen sinama sayisi tabana gore `instruction_guard_max_drop`
           sinamadan FAZLA duserse egitimi durdurur

Olcum araligi `instruction_guard_every_n_steps`; 0 ise degerlendirme araligi.
Canli (hukuk SFT'si): talimat izleme ilk 100 adimda coktu. Koruma
degerlendirmeye bagliyken 50 adimlik aralik her seferinde ~3 dk'lik dogrulama
kaybi olcumu da getiriyordu (egitim ~2,5 kat yavasladi); ayri aralikla her 50
adimda yalnizca ~40 sn'lik sinama kosar.

Taban: adaptor kapatilmis model (`disable_adapter`), yani taban modelin
kendisi; devam eden kosuda da ayni tabanla karsilastirilir. Adaptoru olmayan
modelde ilk adimdan once olculur.

'stop' kipinde korumayi gecen her olcumde adaptor agirliklarinin bir kopyasi
BELLEKTE tutulur (LoRA: 1.5B modelde ~74 MB). Boylece son iyi durum seyrek
kayitla da kaybolmaz.

Durdurmada bozulan adimin checkpoint'i KAYDEDILMEZ ve o adimda degerlendirme
yapilmaz: Trainer degerlendirmeden hemen sonra "en iyi adim"i gunceller, kayit
olmasa da. Kayit adimlari olcum adimlarina hizalanir, yani kaydedilen her
checkpoint korumayi gecmistir. Egitim sonunda `load_best_model_at_end`
kapaliysa son iyi durum geri yuklenir (`restore_last_good`: bellekteki kopya,
yoksa son iyi checkpoint) ve o adim kaydedilmemisse checkpoint olarak
kaydedilir (`persist_restored`). `load_best_model_at_end` aciksa Trainer en
iyiyi kaydedilenler arasindan yukler. Hic iyi durum yoksa (ilk olcumde dusus)
kayit engellenmez: elde bir model kalir ve uyari yazilir.

Uretim sicaklik 0 ile ve oturumdaki sinamayla ayni token sinirinda yapilir;
rastgele sayi akisi saklanip geri yuklenir (ayni tohum, ayni kosu).
"""

from __future__ import annotations

import contextlib
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

from common import instruction_probes as probes

MODES = ("off", "measure", "stop")
METRIC = "eval/instruction_pass_rate"

AnswerFn = Callable[[Any, Any, list[dict[str, str]]], str]


def mode(config: dict[str, Any]) -> str:
    value = str(config.get("instruction_guard") or "off")
    return value if value in MODES else "off"


def max_drop(config: dict[str, Any]) -> int:
    return max(0, int(config.get("instruction_guard_max_drop", 2) or 0))


def interval(config: dict[str, Any]) -> int:
    """Olcum araligi (adim): kendi araligi, 0 ise degerlendirme araligi; 0 = olcum yok."""
    own = int(config.get("instruction_guard_every_n_steps") or 0)
    return max(0, own or int(config.get("eval_every_n_steps") or 0))


def requires_aligned_saves(config: dict[str, Any]) -> bool:
    """Durdurma kipinde her kayit adimi bir olcum adimi olmali (bkz. modul notu)."""
    return mode(config) == "stop"


def adapter_snapshot(model: Any) -> dict[str, Any] | None:
    """Egitilen adaptor agirliklarinin CPU kopyasi; adaptorsuz modelde None."""
    try:
        from peft import PeftModel, get_peft_model_state_dict
    except ImportError:
        return None
    if not isinstance(model, PeftModel):
        return None
    return {
        key: value.detach().to("cpu", copy=True)
        for key, value in get_peft_model_state_dict(model).items()
    }


def adapter_restore(model: Any, snapshot: dict[str, Any]) -> None:
    from peft import set_peft_model_state_dict

    set_peft_model_state_dict(model, snapshot)


def generate_answer(model: Any, tokenizer: Any, messages: list[dict[str, str]]) -> str:
    """Sicaklik 0, `instruction_probes.MAX_TOKENS` token: oturumdaki sinamayla ayni."""
    import torch

    text = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    inputs = tokenizer(text, return_tensors="pt").to(model.device)
    with torch.no_grad():
        generated = model.generate(
            **inputs,
            max_new_tokens=probes.MAX_TOKENS,
            do_sample=False,
            pad_token_id=tokenizer.pad_token_id,
        )
    return str(
        tokenizer.decode(generated[0][inputs["input_ids"].shape[1] :], skip_special_tokens=True)
    ).strip()


class InstructionGuard:
    """Sinamayi kosar, sonucu raporlar, durdurma kararini verir (Trainer'dan bagimsiz)."""

    def __init__(
        self,
        reporter: Any,
        config: dict[str, Any],
        *,
        answer: AnswerFn = generate_answer,
        snapshot: Callable[[Any], dict[str, Any] | None] = adapter_snapshot,
        restore: Callable[[Any, dict[str, Any]], None] = adapter_restore,
    ) -> None:
        self.reporter = reporter
        self.mode = mode(config)
        self.max_drop = max_drop(config)
        self.answer = answer
        self.take_snapshot = snapshot
        self.apply_snapshot = restore
        # Korumayi gecen son olcumun agirliklari (yalnizca 'stop' kipinde).
        self.snapshot: dict[str, Any] | None = None
        self.snapshot_step: int | None = None
        self.snapshot_epoch: float = 0.0
        self.baseline: int | None = None
        self.total = len(probes.PROBES)
        self.history: list[tuple[int, int]] = []
        self.last_good_saved_step: int | None = None
        self.stopped_at: int | None = None
        self._passed_steps: set[int] = set()

    @property
    def enabled(self) -> bool:
        return self.mode != "off"

    def run(self, model: Any, tokenizer: Any) -> list[dict[str, Any]]:
        results = []
        for probe in probes.PROBES:
            try:
                results.append(
                    probes.evaluate(probe, self.answer(model, tokenizer, probe.messages()))
                )
            except Exception as exc:  # tek sinama dusse de olcum surer
                results.append(
                    {
                        "key": probe.key,
                        "category": probe.category,
                        "placement": probe.placement,
                        "error": f"{type(exc).__name__}: {exc}"[:200],
                    }
                )
        return results

    def floor(self) -> int | None:
        """Gecmesi gereken en az sinama sayisi; taban yoksa karar verilmez."""
        return None if self.baseline is None else self.baseline - self.max_drop

    def record_baseline(self, results: list[dict[str, Any]], step: int) -> None:
        summary = probes.summarize(results)
        self.baseline = int(summary["passed"])
        self.reporter.metric(METRIC, float(summary["rate"] or 0.0), step=step)
        self.reporter.log(
            f"Talimat izleme tabani (taban model): {self.baseline}/{self.total}. "
            + (
                f"Kip 'stop': gecen sinama sayisi esigin ({self.floor()}) altina inerse "
                "egitim durur."
                if self.mode == "stop"
                else "Kip 'measure': yalnizca olculur."
            )
        )

    def judge(self, results: list[dict[str, Any]], step: int) -> bool:
        """Olcumu raporlar; durdurulmali mi (yalnizca 'stop' kipinde True olabilir)."""
        summary = probes.summarize(results)
        passed = int(summary["passed"])
        self.history.append((step, passed))
        self.reporter.metric(METRIC, float(summary["rate"] or 0.0), step=step)
        failed = [row["key"] for row in results if not row.get("passed")]
        base = f" (taban {self.baseline}/{self.total})" if self.baseline is not None else ""
        self.reporter.log(
            f"Talimat izleme, adim {step}: {passed}/{self.total}{base}. "
            f"Uymayan: {', '.join(failed) or '-'}"
        )
        floor = self.floor()
        if floor is None or passed >= floor:
            self._passed_steps.add(step)
            return False
        return self.mode == "stop"

    def saved(self, step: int) -> None:
        if step in self._passed_steps:
            self.last_good_saved_step = step

    def remember(self, model: Any, step: int, epoch: float) -> None:
        """Korumayi gecen durumu bellekte tut ('stop' kipinde, ilk adimdan sonra)."""
        if self.mode != "stop" or step <= 0:
            return
        copy = self.take_snapshot(model)
        if copy is not None:
            self.snapshot, self.snapshot_step, self.snapshot_epoch = copy, step, epoch

    def last_good_step(self) -> int | None:
        """Geri donulebilecek son iyi adim: bellekteki kopya, yoksa son iyi checkpoint."""
        if self.snapshot_step is not None:
            return self.snapshot_step
        return self.last_good_saved_step


@contextlib.contextmanager
def _measuring(model: Any) -> Any:
    """Uretim kipinde olcum; egitimin rastgele sayi akisi ve kipi korunur."""
    from common import training_backend
    from common.sampling import capture_rng_state, restore_rng_state

    states = capture_rng_state()
    was_training = bool(getattr(model, "training", False))
    model.eval()
    try:
        with training_backend.generation(model):
            yield
    finally:
        restore_rng_state(states)
        if was_training:
            model.train()


def guard_callback(
    guard: InstructionGuard,
    *,
    interval: int,
    is_cancelled: Callable[[], bool],
    tokenizer: Any | None = None,
) -> Any:
    """Trainer callback'i. `interval`: olcum araligi (adim), bkz. `interval()`.

    `tokenizer`: egiticiye `processing_class` verilmeyen betikler (surekli
    on-egitim) icin; verilmezse callback'e gelen kullanilir.
    """
    from transformers import TrainerCallback

    fixed_tokenizer = tokenizer

    def _tokenizer(kwargs: dict[str, Any]) -> Any:
        return kwargs.get("processing_class") or kwargs.get("tokenizer") or fixed_tokenizer

    class InstructionGuardCallback(TrainerCallback):  # type: ignore[misc]
        def on_train_begin(self, args: Any, state: Any, control: Any, **kwargs: Any) -> None:
            model, tokenizer = kwargs.get("model"), _tokenizer(kwargs)
            if model is None or tokenizer is None:
                guard.reporter.warning(
                    "instruction_guard_unavailable", {"reason": "model/tokenizer"}
                )
                guard.mode = "off"
                return
            if not getattr(tokenizer, "chat_template", None):
                # Sohbet sablonu olmayan (talimat ayarli olmayan) taban model:
                # sinamanin sistem istemi / kullanici mesaji ayrimi kurulamaz.
                guard.reporter.warning("instruction_guard_unavailable", {"reason": "chat_template"})
                guard.mode = "off"
                return
            started = time.time()
            disable = getattr(model, "disable_adapter", None)
            if callable(disable):
                with _measuring(model), disable():
                    results = guard.run(model, tokenizer)
            elif int(state.global_step or 0) == 0:
                with _measuring(model):
                    results = guard.run(model, tokenizer)
            else:
                # Adaptorsuz modelde devam eden kosu: taban artik olculemez.
                guard.reporter.warning("instruction_guard_no_baseline", {"step": state.global_step})
                return
            guard.record_baseline(results, step=int(state.global_step or 0))
            guard.reporter.log(f"Talimat izleme olcumu {time.time() - started:.0f} sn surdu.")

        def on_step_end(self, args: Any, state: Any, control: Any, **kwargs: Any) -> None:
            step = int(state.global_step)
            final = step >= int(state.max_steps or 0)
            if (
                not guard.enabled
                or is_cancelled()
                or not step
                or not (final or step % interval == 0)
            ):
                return
            model, tokenizer = kwargs.get("model"), _tokenizer(kwargs)
            if model is None or tokenizer is None:
                return
            with _measuring(model):
                results = guard.run(model, tokenizer)
            if not guard.judge(results, step):
                guard.remember(model, step, float(getattr(state, "epoch", 0.0) or 0.0))
                return
            guard.stopped_at = step
            control.should_training_stop = True
            if guard.last_good_step() is None:
                # Elde bir model kalsin: olcum araligi kayittan ayri oldugunda
                # bu adim bir kayit adimi olmayabilir (canli: ORPO ve CPT'de
                # 10. adimda durdu, hic checkpoint kalmadi).
                control.should_save = True
                # Checkpoint'in metrigi olsun ("en iyi" secilebilsin, versiyon
                # ondan acilabilsin): degerlendirme kayittan once kosar.
                if getattr(args, "eval_strategy", "no") not in (None, "no"):
                    control.should_evaluate = True
                guard.reporter.warning(
                    "instruction_guard_no_good_checkpoint",
                    {"step": step, "baseline": guard.baseline, "floor": guard.floor()},
                )
                return
            # Bozulan adim ne kaydedilir ne degerlendirilir (bkz. modul notu).
            control.should_save = False
            control.should_evaluate = False
            guard.reporter.warning(
                "instruction_guard_stopped",
                {
                    "step": step,
                    "passed": guard.history[-1][1],
                    "baseline": guard.baseline,
                    "floor": guard.floor(),
                    "last_good_step": guard.last_good_step(),
                },
            )

        def on_save(self, args: Any, state: Any, control: Any, **kwargs: Any) -> None:
            guard.saved(int(state.global_step))

    return InstructionGuardCallback()


def setup(
    reporter: Any, config: dict[str, Any], *, platform_callback: Any, tokenizer: Any
) -> tuple[InstructionGuard, list[Any]]:
    """Koruma ve egiticiye eklenecek callback listesi (kapaliysa bos)."""
    guard = InstructionGuard(reporter, config)
    if not guard.enabled or not interval(config):
        return guard, []
    callback = guard_callback(
        guard,
        interval=interval(config),
        is_cancelled=lambda: bool(getattr(platform_callback, "cancelled", False)),
        tokenizer=tokenizer,
    )
    # `restore_last_good` bellekte kopya yoksa son iyi checkpoint'i yerelden
    # okur; platform callback'i yuklenmis eski kopyalari silerken onu birakir.
    keepers = getattr(platform_callback, "local_keepers", None)
    if keepers is not None:
        keepers.append(lambda: guard.last_good_saved_step)
    return guard, [callback]


def restore_last_good(trainer: Any, guard: InstructionGuard, checkpoints_dir: Path) -> int | None:
    """Durdurulan kosuda son iyi durumu modele geri yukler; adimini dondurur.

    Once bellekteki kopya, yoksa son iyi checkpoint. `load_best_model_at_end`
    aciksa Trainer en iyiyi (kaydedilenlerin hepsi korumayi gecmistir) zaten
    yukledi; burada bir sey yapilmaz.
    """
    if guard.stopped_at is None or guard.last_good_step() is None:
        return None
    if getattr(trainer.args, "load_best_model_at_end", False):
        return None
    if guard.snapshot is not None and guard.snapshot_step is not None:
        guard.apply_snapshot(trainer.model, guard.snapshot)
        source = "bellekteki kopya"
        step = guard.snapshot_step
    else:
        step = int(guard.last_good_saved_step or 0)
        path = checkpoints_dir / f"checkpoint-{step}"
        if not path.is_dir():
            guard.reporter.warning("instruction_guard_restore_missing", {"path": path.name})
            return None
        trainer._load_from_checkpoint(str(path))
        source = "checkpoint"
    guard.reporter.log(
        f"Talimat izleme korumasi: {guard.stopped_at}. adimdaki model esigin altina dustu; "
        f"{step}. adimdaki durum geri yuklendi ({source})."
    )
    return step


def persist_restored(
    guard: InstructionGuard,
    callback: Any,
    checkpoints_dir: Path,
    model: Any,
    tokenizer: Any,
    *,
    step: int,
    metric_value: float | None,
) -> bool:
    """Geri yuklenen durum kaydedilmemis bir adimsa onu checkpoint olarak kaydeder.

    Platform versiyonu ve oturumu checkpoint'ten acar; bellekten geri yuklenen
    durumun da bir checkpoint'i olmali. Metrigi, geri yuklenen modelin egitim
    sonu degerlendirmesidir.
    """
    if step == guard.last_good_saved_step:
        return False
    local = checkpoints_dir / f"checkpoint-{step}"
    local.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(str(local))
    tokenizer.save_pretrained(str(local))
    callback.report_checkpoint(
        local,
        step=step,
        epoch=guard.snapshot_epoch,
        metric_value=metric_value,
        extra={"restored_by": "instruction_guard", "stopped_at": guard.stopped_at},
    )
    guard.reporter.log(
        f"Talimat izleme korumasi: {step}. adimin durumu checkpoint olarak kaydedildi."
    )
    return True
