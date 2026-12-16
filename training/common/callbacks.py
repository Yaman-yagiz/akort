"""HuggingFace Trainer icin platform callback'i (Bolum 6.1)."""

from __future__ import annotations

import json
import math
import shutil
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

from transformers import (
    TrainerCallback,
    TrainerControl,
    TrainerState,
    TrainingArguments,
)

from common.early_stop import is_improvement
from common.memory_guard import process_memory_peak
from common.reporter import (
    Reporter,
    directory_size,
    upload_tree,
)


def platform_metric_name(key: str) -> str:
    """Trainer log anahtari -> platform metrik adi. TEK kural.

    Degerlendirme metrikleri `eval/`, egitim metrikleri `train/` onekini
    alir. Eskiden kural "`/` iceren anahtara dokunma" idi; TRL'nin
    `eval_logits/chosen` ve `logits/chosen` anahtarlari boylece oneksiz ya
    da yarim onekli kaliyordu ve ayni metrik uc farkli adla yaziliyordu
    (`eval/logits/chosen`, `eval_logits/chosen`, `logits/chosen`) -
    BUG-training-25.
    """
    key = str(key)
    if key.startswith("eval_"):
        return "eval/" + key[len("eval_") :]
    if key.startswith("test_"):
        return "test/" + key[len("test_") :]
    if key.startswith(("eval/", "train/", "test/")):
        return key
    return f"train/{key}"


# Bu log anahtarlarindan biri sonlu degilse egitim bozulmustur.
NON_FINITE_KEYS = ("loss", "grad_norm", "eval_loss", "train_loss")
# `inf` (NaN degil) fp16 olcekleyicisinin ilk adimlarinda gecici olabilir;
# art arda bu kadar log satirinda surerse bozulma sayilir. NaN hemen sayilir.
INF_TOLERANCE = 3


class NonFiniteLossError(RuntimeError):
    """Kayip ya da gradyan normu NaN/inf: egitim durdurulur (kok neden bildirilir)."""


def non_finite_values(logs: dict[str, Any]) -> dict[str, float]:
    return {
        key: float(value)
        for key, value in logs.items()
        if key in NON_FINITE_KEYS
        and isinstance(value, int | float)
        and not isinstance(value, bool)
        and not math.isfinite(float(value))
    }


class PlatformCallback(TrainerCallback):
    """Trainer olaylarini platform sozlesmesine cevirir.

    - her `logging_steps`'te progress + metric
    - her `save_steps`'te checkpoint olayi ve MinIO'ya yukleme
    - SIGTERM geldiginde `control.should_training_stop = True` (temiz cikis)
    """

    def __init__(
        self,
        reporter: Reporter,
        *,
        artifact_prefix: str,
        total_steps: int | None = None,
        metric_key: str = "eval_loss",
        throughput_unit: str = "tokens_per_sec",
        tokens_per_step: int | None = None,
        sampler: Any | None = None,
        sample_every_n_steps: int = 0,
    ) -> None:
        self.reporter = reporter
        self.artifact_prefix = artifact_prefix.rstrip("/")
        self.total_steps = total_steps
        self.metric_key = metric_key
        self.throughput_unit = throughput_unit
        self.tokens_per_step = tokens_per_step
        self.sampler = sampler
        self.sample_every_n_steps = sample_every_n_steps
        self._started = time.time()
        self._start_step = 0
        self._last_step_time = time.time()
        self._last_step = 0
        self._throughput: dict[str, Any] = {}
        self._reported: dict[tuple[str, int], float] = {}
        # (adim, deger): son degerlendirmenin sonucu. Checkpoint'e YALNIZCA
        # kendi adiminda olculmus deger yazilir (bkz. `on_save`).
        self._last_eval: tuple[int, float] | None = None
        self.cancelled = False
        # MinIO'ya EKSIKSIZ yuklenmis checkpoint adimlari: yalnizca bunlarin
        # yerel kopyasi silinebilir (`_prune_local_checkpoints`).
        self._uploaded_steps: set[int] = set()
        # Yerel kopyasi tutulmasi gereken baska adimlari soyleyenler (or.
        # talimat izleme korumasinin geri yukleyecegi son iyi checkpoint).
        self.local_keepers: list[Callable[[], int | None]] = []
        self._inf_streak = 0
        self.best_metric: float | None = None
        # En iyi checkpoint geri yuklendikten sonraki degerlendirme: metrikler
        # zaman serisine degil `final_metrics` olayina gider.
        self._final: dict[str, Any] | None = None

    def on_train_begin(
        self,
        args: TrainingArguments,
        state: TrainerState,
        control: TrainerControl,
        **kwargs: Any,
    ) -> None:
        # Trainer'in KENDI hesabi esastir; betigin tahmini yalnizca yedektir.
        # Betikler adim/epoch'u asagi yuvarliyordu (`len // batch`), Trainer
        # yukari yuvarlar: 11.143 satir / 8 -> 1.393 adim. Canli kosuda
        # ilerleme 4.179/4.176 gosterdi.
        self.total_steps = int(state.max_steps or 0) or self.total_steps or None
        # Hiz ve ETA bu surecin KENDI kostugu adimlardan hesaplanir: devam
        # eden bir kosuda sayac onceki adimlardan baslar.
        now = time.time()
        self._started = now
        self._start_step = int(state.global_step or 0)
        self._last_step_time = now
        self._last_step = self._start_step
        self.reporter.stage("training")

    def _throughput_for(self, step: int, now: float) -> dict[str, Any]:
        """Hiz: kosu ortalamasi (esas) ve son pencere - ikisi de ACIK etiketli.

        Eskiden tek sayi vardi ve son log araliginin anlik hiziydi: bir SFT
        devam kosusunda 0.0376 adim/sn raporlaniyordu, Trainer ortalamasi
        1.468 idi (39 kat). ETA ve kaynak ozeti bu sayiyi kullaniyor
        (BUG-training-21). `steps_per_sec` artik bu surecin baslangicindan
        beri ortalamadir; son pencere `*_recent` anahtarlarindadir.
        """
        if step <= self._last_step:
            return self._throughput
        window_steps = step - self._last_step
        window_seconds = max(1e-6, now - self._last_step_time)
        run_steps = step - self._start_step
        run_seconds = max(1e-6, now - self._started)
        average = run_steps / run_seconds
        recent = window_steps / window_seconds
        throughput: dict[str, Any] = {
            "steps_per_sec": round(average, 4),
            "measured_steps": run_steps,
            "measured_seconds": round(run_seconds, 2),
            "steps_per_sec_recent": round(recent, 4),
            "recent_window_steps": window_steps,
        }
        if self.tokens_per_step:
            throughput[self.throughput_unit] = round(self.tokens_per_step * average, 2)
            throughput[f"{self.throughput_unit}_recent"] = round(self.tokens_per_step * recent, 2)
        self._last_step_time = now
        self._last_step = step
        self._throughput = throughput
        return throughput

    def _guard_non_finite(self, logs: dict[str, Any], step: int) -> None:
        """NaN kayip/gradyan: egitimi kok nedeniyle durdurur.

        Gercek hata: gradyan normu ilk adimlardan itibaren NaN'di; Trainer NaN
        kayiplari kayda gecirmeden atladigi icin arayuzde kayip 0.0 gorundu ve
        egitim 6+ saat bozuk agirliklarla surecekti. Bir kez NaN olan agirlik
        geri donmez: devam etmek yalnizca zaman ve disk harcar.
        """
        bad = non_finite_values(logs)
        if not bad:
            self._inf_streak = 0
            return
        has_nan = any(math.isnan(value) for value in bad.values())
        self._inf_streak += 1
        if not has_nan and self._inf_streak < INF_TOLERANCE:
            return
        keys = ", ".join(f"{key}={value}" for key, value in sorted(bad.items()))
        message = (
            f"{step}. adimda sonlu olmayan deger: {keys}. Agirliklar bozuldugu icin egitim "
            "durduruldu. Sik nedenler: cevabi max_seq_length'te tamamen kesilen ornekler "
            "(istem cok uzun), cok yuksek ogrenme orani, fp16'da tasma."
        )
        self.reporter.error(
            "non_finite_loss", {"message": message, "step": step, "keys": sorted(bad)}
        )
        raise NonFiniteLossError(message)

    def on_log(
        self,
        args: TrainingArguments,
        state: TrainerState,
        control: TrainerControl,
        logs: dict[str, float] | None = None,
        **kwargs: Any,
    ) -> None:
        if not logs:
            return
        step = int(state.global_step)
        epoch = float(state.epoch or 0.0)
        self._guard_non_finite(logs, step)
        for key, value in logs.items():
            if not isinstance(value, int | float) or isinstance(value, bool):
                continue
            if not math.isfinite(float(value)):
                continue  # zaman serisine NaN/inf yazilmaz (JSON'a da donusmez)
            name = platform_metric_name(key)
            if self._final is not None and name.startswith("eval/"):
                self._final["metrics"][name] = float(value)
                continue
            # Ayni adimda ayni deger ikinci kez yazilmaz: periyodik
            # degerlendirme + son `evaluate()` + `epoch` her log satirinda
            # tekrar ediyordu (BUG-training-17).
            if self._reported.get((name, step)) == float(value):
                continue
            self._reported[(name, step)] = float(value)
            self.reporter.metric(name, float(value), step=step, epoch=epoch)

        now = time.time()
        throughput = self._throughput_for(step, now)
        eta = None
        average = throughput.get("steps_per_sec")
        if self.total_steps and step and isinstance(average, int | float) and average > 0:
            remaining = max(0, self.total_steps - step)
            eta = int(remaining / average)

        self.reporter.progress(
            step=step,
            epoch=epoch,
            total_steps=self.total_steps,
            eta_seconds=eta,
            throughput=throughput,
            memory=process_memory_peak(),
        )
        self.reporter.heartbeat()
        self._check_cancel(control)

    def begin_final_evaluation(self, best_step: int | None) -> None:
        """`early_stop.final_evaluation`: en iyi checkpoint yeniden olculuyor."""
        self._final = {"best_step": best_step, "metrics": {}}

    def end_final_evaluation(self, step: int) -> None:
        final, self._final = self._final, None
        if final and final["metrics"]:
            self.reporter.final_metrics(final["metrics"], step=step, best_step=final["best_step"])

    def _check_cancel(self, control: TrainerControl) -> None:
        if self.reporter.should_stop():
            self.cancelled = True
            control.should_training_stop = True
            control.should_save = True

    def on_evaluate(
        self,
        args: TrainingArguments,
        state: TrainerState,
        control: TrainerControl,
        metrics: dict[str, float] | None = None,
        **kwargs: Any,
    ) -> None:
        if self._final is not None:
            # Kaydedilen modelin olcumu; checkpoint secimini ve `_last_eval`i
            # (checkpoint'e yazilan adim degeri) etkilemez.
            return
        self.reporter.stage("evaluating")
        if metrics and self.metric_key in metrics:
            value = float(metrics[self.metric_key])
            self._last_eval = (int(getattr(state, "global_step", 0) or 0), value)
            # Yon `metric_semantics`ten (backend ile ayni kural): WER'de dusuk iyi.
            if is_improvement(self.metric_key, value, self.best_metric):
                self.best_metric = value
        elif metrics:
            self.reporter.warning(
                "checkpoint_metric_missing",
                {"metric_key": self.metric_key, "available": sorted(metrics)[:30]},
            )
        self.reporter.stage("training")

    def on_save(
        self,
        args: TrainingArguments,
        state: TrainerState,
        control: TrainerControl,
        **kwargs: Any,
    ) -> None:
        step = int(state.global_step)
        local = Path(args.output_dir) / f"checkpoint-{step}"
        if not local.exists():
            return
        # Checkpoint'in metrigi KENDI adiminda olculen degerdir. Eskiden
        # "o ana kadarki en iyi" yaziliyordu: degerlendirme ve kayit
        # adimlari hizali degilse ya da metrik monoton degilse bir
        # checkpoint hic ulasmadigi bir skoru tasiyordu ("en iyi" rozeti
        # ve `keep_best_n` siralamasi yaniliyordu - BUG-training-6).
        # Bu adimda degerlendirme yapilmadiysa deger BILINMIYOR'dur.
        own_value = (
            self._last_eval[1]
            if self._last_eval is not None and self._last_eval[0] == step
            else None
        )
        self.report_checkpoint(
            local, step=step, epoch=float(state.epoch or 0.0), metric_value=own_value
        )
        self._prune_local_checkpoints(Path(args.output_dir), state, current=step)

    def _prune_local_checkpoints(
        self, output_dir: Path, state: TrainerState, *, current: int
    ) -> None:
        """MinIO'ya yuklenmis eski checkpoint'lerin yerel kopyasini siler.

        Her checkpoint kaydedilince yuklenir; yerel kopya eskiden is bitene
        kadar kaliyordu (`save_total_limit=None`). Canli (2026-10-09): BERTurk
        yeniden siralayicida 16 x 1,3 GB = 20,7 GB; disk kosu sirasinda %85
        esigini asti. Devam MinIO'dan indirir; yerelde yalnizca egitimin
        kendisinin geri okuyacaklari kalir: son checkpoint, en iyisi
        (`load_best_model_at_end`) ve `local_keepers`in soyledikleri.
        Yuklemesi eksik kalan checkpoint silinmez.
        """
        keep = {current, *(keeper() for keeper in self.local_keepers)}
        best = str(getattr(state, "best_model_checkpoint", None) or "").rstrip("/")
        if "checkpoint-" in best and best.rsplit("checkpoint-", 1)[-1].isdigit():
            keep.add(int(best.rsplit("checkpoint-", 1)[-1]))
        if getattr(state, "best_global_step", None):
            keep.add(int(state.best_global_step))
        freed = 0
        removed = []
        for path in sorted(output_dir.glob("checkpoint-*")):
            tail = path.name.rsplit("-", 1)[-1]
            if not path.is_dir() or not tail.isdigit():
                continue
            step = int(tail)
            if step in keep or step not in self._uploaded_steps:
                continue
            size = directory_size(path)
            shutil.rmtree(path, ignore_errors=True)
            if not path.exists():
                freed += size
                removed.append(step)
        if removed:
            self.reporter.log(
                f"Yuklenmis checkpoint'lerin yerel kopyasi silindi: adim "
                f"{', '.join(map(str, removed))} ({freed / 1e9:.2f} GB). Kopyalari MinIO'da."
            )

    def report_checkpoint(
        self,
        local: Path,
        *,
        step: int,
        epoch: float,
        metric_value: float | None,
        extra: dict[str, Any] | None = None,
    ) -> None:
        """Checkpoint dizinini yukler ve platforma bildirir.

        Trainer'in kaydettigi checkpoint'ler (`on_save`) ve egitim sonunda
        talimat izleme korumasinin bellekten geri yukleyip kaydettigi
        checkpoint (`instruction_guard.persist_restored`) ayni yoldan gider.
        """
        self.reporter.stage("saving")
        prefix = f"{self.artifact_prefix}/checkpoints/step-{step}"
        manifest: dict[str, Any] = {
            "step": step,
            "epoch": epoch,
            "metric_key": self.metric_key,
            "metric_value": metric_value,
            "metric_step": step if metric_value is not None else None,
            "last_eval": (
                {"step": self._last_eval[0], "value": self._last_eval[1]}
                if self._last_eval is not None
                else None
            ),
            "cancel_checkpoint": bool(self.cancelled),
            **(extra or {}),
            "files": sorted(p.name for p in local.iterdir() if p.is_file()),
        }
        (local / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
        uploaded, failed = upload_tree(local, prefix)
        if uploaded and not failed:
            self._uploaded_steps.add(step)
        self.reporter.checkpoint(
            step=step,
            path=prefix,
            size_bytes=uploaded or directory_size(local),
            metric_key=self.metric_key,
            metric_value=metric_value,
            epoch=epoch,
            manifest=manifest,
        )
        self.reporter.stage("training")

    def on_step_end(
        self,
        args: TrainingArguments,
        state: TrainerState,
        control: TrainerControl,
        **kwargs: Any,
    ) -> None:
        step = int(state.global_step)
        if (
            self.sampler is not None
            and self.sample_every_n_steps
            and step > 0
            and step % self.sample_every_n_steps == 0
        ):
            # transformers 4.46'dan itibaren callback'e `tokenizer` yerine
            # `processing_class` geciyor. Yalnizca `tokenizer` okunursa
            # ornekleyici SESSIZCE hic calismaz: konfigurasyonda ornekleme
            # acik gorunur ama hicbir ornek uretilmez. Iki isim de denenir.
            tokenizer = kwargs.get("processing_class") or kwargs.get("tokenizer")
            model = kwargs.get("model")
            if model is None or tokenizer is None:
                self.reporter.warning(
                    "sample_generation_unavailable",
                    {"has_model": model is not None, "has_tokenizer": tokenizer is not None},
                )
                return
            try:
                self.sampler(step, model, tokenizer)
            except Exception as exc:
                self.reporter.warning("sample_generation_failed", {"error": str(exc)[:300]})
        # SIGTERM bayragi her adimda okunur (ucuz): eskiden yalnizca log
        # adimlarinda bakiliyordu ve iptal 5-7 adim gecikiyordu.
        self._check_cancel(control)
        if not self.cancelled and step % 25 == 0 and self.reporter.poll_control():
            self.cancelled = True
            control.should_training_stop = True
            control.should_save = True
        self._evaluate_before_final_save(args, state, control)

    def _evaluate_before_final_save(
        self, args: TrainingArguments, state: TrainerState, control: TrainerControl
    ) -> None:
        """Son adimda degerlendirmeyi checkpoint KAYDINDAN ONCE yaptirir.

        Trainer son adimda checkpoint'i kaydeder ama son adim `eval_steps`in
        kati degilse degerlendirmez; betigin egitim sonu `evaluate()`i kayittan
        SONRA gelir. Son checkpoint bu yuzden metriksiz kaydediliyor ve hicbir
        zaman "en iyi" secilemiyordu; `load_best_model_at_end` de onu
        karsilastiramiyordu. Canli: hukuk SFT'de son adim 1,06662 olculdu ama
        rozet 1,06682'lik 4000. adimda kaldi ve oturum o checkpoint'le acildi.
        Ayni olcum zaten yapiliyordu, yalnizca sirasi degisir:
        `early_stop.final_evaluation` sonucu log gecmisinden okur.
        """
        step = int(state.global_step)
        if self.cancelled or step < int(state.max_steps or 0):
            return
        # Yalnizca adim tabanli degerlendirmede: epoch tabanlida Trainer son
        # epoch'un sonunda zaten degerlendirir (ikinci bir olcum olurdu).
        if getattr(args, "eval_strategy", "no") != "steps":
            return
        if self._last_eval is not None and self._last_eval[0] == step:
            return
        control.should_evaluate = True
