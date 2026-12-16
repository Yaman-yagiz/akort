"""Ses siniflandirma egitimi (Faz 7)."""

from __future__ import annotations

import json
import os
import sys
from typing import Any

import numpy as np
import torch
from torch.utils.data import Dataset as TorchDataset
from transformers import (
    AutoFeatureExtractor,
    AutoModelForAudioClassification,
    Trainer,
    TrainingArguments,
)

sys.path.insert(0, "/app")

from common import early_stop
from common.audio import (
    TARGET_SAMPLE_RATE,
    FeatureCache,
    audio_path_for,
    load_and_resample,
    preprocessing_cache_key,
    safe_name,
    trim_silence,
)
from common.callbacks import PlatformCallback
from common.data import load_dataset_rows
from common.device import attn_kwarg, full_precision_kwarg
from common.reporter import (
    EXIT_CANCELLED,
    EXIT_ERROR,
    EXIT_OOM,
    EXIT_SUCCESS,
    OUTPUT_DIR,
    Reporter,
    ReporterConfig,
    is_oom_error,
    load_config,
    set_seed,
    write_versions,
)
from common.resume import prepare_resume

# Degerlendirmede URETILEN metrikler (`loss` her zaman var); semadaki
# `metric_for_best_model` secenekleri bunun alt kumesi olmali.
EVAL_METRICS = ("f1_macro", "accuracy")


class AudioClassificationDataset(TorchDataset):
    def __init__(
        self,
        rows: list[dict[str, Any]],
        feature_extractor: Any,
        label_to_id: dict[str, int],
        *,
        cache: FeatureCache | None,
        max_duration: float,
        min_duration: float,
        apply_vad: bool,
        sample_rate: int,
    ) -> None:
        self.rows = [
            row
            for row in rows
            if min_duration <= float(row.get("duration", 0) or 0) <= max_duration
        ]
        self.feature_extractor = feature_extractor
        self.label_to_id = label_to_id
        self.cache = cache
        self.apply_vad = apply_vad
        self.sample_rate = sample_rate
        self.max_samples = int(max_duration * sample_rate)

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, index: int) -> dict[str, Any]:
        row = self.rows[index]
        relative = str(row["audio_path"])
        name = safe_name(relative)
        waveform = self.cache.get(name) if self.cache else None
        if waveform is None:
            waveform = load_and_resample(audio_path_for(relative), target_sr=self.sample_rate)
            if self.apply_vad:
                waveform = trim_silence(waveform)
            waveform = waveform[: self.max_samples]
            if self.cache:
                self.cache.put(name, waveform)
        inputs = self.feature_extractor(
            waveform,
            sampling_rate=self.sample_rate,
            return_tensors="np",
            padding="max_length",
            max_length=self.max_samples,
            truncation=True,
        )
        return {
            "input_values": np.asarray(inputs["input_values"][0]),
            "labels": self.label_to_id[str(row["label"])],
        }


class WeightedTrainer(Trainer):
    """Sinif dengesizligi icin agirlikli kayip.

    `text-classification`, `token-classification` ve
    `vision-classification` bunu yapiyordu; ses tarafinda `class_weighting`
    alani semada duruyor ama HICBIR seye baglanmamisti. Ses veri setleri
    (uyari sesleri, anomali tespiti) tipik olarak dengesizdir - alanin
    en cok gerektigi yerde calismiyordu.
    """

    def __init__(self, *args: Any, class_weights: torch.Tensor | None = None, **kwargs: Any):
        super().__init__(*args, **kwargs)
        self.class_weights = class_weights

    def compute_loss(
        self,
        model: Any,
        inputs: dict[str, Any],
        return_outputs: bool = False,
        **kwargs: Any,
    ) -> Any:
        labels = inputs.pop("labels")
        outputs = model(**inputs)
        logits = outputs.logits
        weights = self.class_weights.to(logits.device) if self.class_weights is not None else None
        loss = torch.nn.functional.cross_entropy(logits, labels, weight=weights)
        inputs["labels"] = labels
        return (loss, outputs) if return_outputs else loss


def main() -> int:
    spec = load_config()
    config = spec["config"]
    artifact_prefix = spec.get("artifact_prefix", f"runs/{spec['run_id']}")
    reporter = Reporter(ReporterConfig(artifact_prefix=artifact_prefix))
    reporter.stage("loading_model")
    reporter.params(config)

    try:
        set_seed(int(config.get("seed", 42)), deterministic=bool(config.get("deterministic")))
        # Kullanicinin sectigi metrik; uretilmiyorsa kosu BASINDA durulur.
        metric_key = early_stop.resolve_metric(config, produced=EVAL_METRICS, default="f1_macro")
        splits = load_dataset_rows(spec)
        label_names = sorted({str(row["label"]) for rows in splits.values() for row in rows})
        label_to_id = {name: index for index, name in enumerate(label_names)}
        if len(label_names) < 2:
            reporter.error("data_error", {"message": "En az iki sinif gerekir."})
            return EXIT_ERROR

        base_model = spec["base_model"]
        model_ref = base_model.get("local_path") or base_model.get("hf_id")
        feature_extractor = AutoFeatureExtractor.from_pretrained(
            model_ref, token=os.environ.get("HF_TOKEN") or None
        )
        model = AutoModelForAudioClassification.from_pretrained(
            model_ref,
            # MPS'te SDPA cekirdegi dikkat dropout'unu desteklemiyor.
            **attn_kwarg(),
            **full_precision_kwarg(),
            num_labels=len(label_names),
            id2label={i: n for n, i in label_to_id.items()},
            label2id=label_to_id,
            token=os.environ.get("HF_TOKEN") or None,
        )
        # SpecAugment maskeleme oranlari. Alan semada aciktir; kapatildiginda
        # maskeleme gercekten durmali. Her mimari desteklemez - desteklemeyen
        # modelde SESSIZCE gecmek yerine bunu soyluyoruz.
        spec_augment = bool(config.get("spec_augment", True))
        if hasattr(model.config, "apply_spec_augment"):
            model.config.apply_spec_augment = spec_augment
        elif not spec_augment:
            reporter.warning(
                "spec_augment_unsupported",
                {"model": model_ref, "detail": "Bu mimaride SpecAugment ayari yok."},
            )

        reporter.stage("preprocessing")
        cache = None
        if config.get("use_feature_cache", True):
            cache = FeatureCache(
                preprocessing_cache_key(
                    str((spec.get("dataset") or {}).get("content_hash", "unknown")),
                    {
                        "sample_rate": int(config.get("target_sample_rate", TARGET_SAMPLE_RATE)),
                        "vad": bool(config.get("apply_vad_trim", False)),
                        "max_duration": config.get("max_duration_seconds", 10.0),
                    },
                )
            )

        dataset_kwargs = {
            "feature_extractor": feature_extractor,
            "label_to_id": label_to_id,
            "cache": cache,
            "max_duration": float(config.get("max_duration_seconds", 10.0)),
            "min_duration": float(config.get("min_duration_seconds", 0.2)),
            "apply_vad": bool(config.get("apply_vad_trim", False)),
            "sample_rate": int(config.get("target_sample_rate", TARGET_SAMPLE_RATE)),
        }
        train_dataset = AudioClassificationDataset(splits["train"], **dataset_kwargs)
        eval_dataset = (
            AudioClassificationDataset(splits["validation"], **dataset_kwargs)
            if splits.get("validation")
            else None
        )

        def compute_metrics(prediction: Any) -> dict[str, float]:
            predictions = np.argmax(prediction.predictions, axis=-1)
            true = np.asarray(prediction.label_ids)
            f1_scores = []
            for index in range(len(label_names)):
                tp = int(((predictions == index) & (true == index)).sum())
                fp = int(((predictions == index) & (true != index)).sum())
                fn = int(((predictions != index) & (true == index)).sum())
                precision = tp / (tp + fp) if (tp + fp) else 0.0
                recall = tp / (tp + fn) if (tp + fn) else 0.0
                f1_scores.append(
                    2 * precision * recall / (precision + recall) if (precision + recall) else 0.0
                )
            return {
                "f1_macro": float(np.mean(f1_scores)),
                "accuracy": float((predictions == true).mean()),
            }

        class_weights = None
        if config.get("class_weighting") == "balanced":
            counts = np.zeros(len(label_names))
            for row in splits["train"]:
                counts[label_to_id[str(row["label"])]] += 1
            counts = np.maximum(counts, 1)
            class_weights = torch.tensor(
                (counts.sum() / (len(label_names) * counts)), dtype=torch.float32
            )
            reporter.log(f"Dengeli sinif agirliklari: {class_weights.tolist()}")

        checkpoints_dir = OUTPUT_DIR / "checkpoints"
        checkpoints_dir.mkdir(parents=True, exist_ok=True)
        batch_size = int(config.get("per_device_batch_size", 4))
        accumulation = int(config.get("gradient_accumulation_steps", 2))
        # Erken durdurma, en iyi checkpoint takibiyle AYNI metrigi
        # kullanir; ikisi ayrisirsa "en iyi" dedigimiz model ile
        # durdurma karari farkli seylere bakardi.
        resume_checkpoint = prepare_resume(spec, reporter)
        early_stop.assert_available(config, has_eval_dataset=eval_dataset is not None)
        arguments = TrainingArguments(
            output_dir=str(checkpoints_dir),
            per_device_train_batch_size=batch_size,
            per_device_eval_batch_size=batch_size,
            gradient_accumulation_steps=accumulation,
            num_train_epochs=float(config.get("num_epochs", 3)),
            # `max_steps` semada sunuluyor, arayuzde form alani cikiyor ve
            # betik onu HIC okumuyordu: "50 adim kos" diyen kullanici
            # 400 adim kosuyor, platform hicbir sey soylemiyordu.
            max_steps=int(config["max_steps"]) if config.get("max_steps") else -1,
            learning_rate=float(config.get("learning_rate", 3e-5)),
            lr_scheduler_type=config.get("lr_scheduler", "cosine"),
            # transformers 5: warmup_ratio kalkti; [0, 1) araligindaki float orandir.
            warmup_steps=float(config.get("warmup_ratio", 0.03)),
            weight_decay=float(config.get("weight_decay", 0.0)),
            max_grad_norm=float(config.get("max_grad_norm", 1.0)),
            gradient_checkpointing=bool(config.get("gradient_checkpointing", True)),
            # Reentrant checkpointing'de (transformers'in varsayilani) wav2vec2
            # hic ogrenmiyordu: kayip ln(4)'te kaldi, dogruluk sans duzeyi (Arch,
            # RTX 4060, 2026-10-07). Ayni kurulum non-reentrant ile ogrenir.
            gradient_checkpointing_kwargs={"use_reentrant": False},
            bf16=bool(config.get("bf16", True)) and torch.cuda.is_available(),
            logging_steps=int(config.get("logging_every_n_steps", 5)),
            save_steps=early_stop.aligned_save_steps(config),
            save_strategy="steps",
            report_to=[],
            seed=int(config.get("seed", 42)),
            remove_unused_columns=False,
            **early_stop.evaluation_arguments(config, has_eval_dataset=eval_dataset is not None),
            **early_stop.training_argument_overrides(config, metric_key=metric_key),
        )

        total_steps = (
            int(config["max_steps"])
            if config.get("max_steps")
            else int(
                max(1, len(train_dataset) // max(1, batch_size * accumulation))
                * float(config.get("num_epochs", 3))
            )
        )
        callback = PlatformCallback(
            reporter,
            artifact_prefix=artifact_prefix,
            total_steps=total_steps,
            # Kullanicinin sectigi metrik. Sabit "eval_f1_macro" yazmak,
            # semada sunulan secimi etkisiz kiliyordu: "en iyi checkpoint"
            # her zaman F1'e gore seciliyordu.
            metric_key=metric_key,
            throughput_unit="audio_seconds_per_sec",
            tokens_per_step=int(
                batch_size * accumulation * float(config.get("max_duration_seconds", 10.0))
            ),
        )

        trainer = WeightedTrainer(
            model=model,
            args=arguments,
            train_dataset=train_dataset,
            eval_dataset=eval_dataset,
            compute_metrics=compute_metrics,
            callbacks=[callback, *early_stop.callbacks(config)],
            class_weights=class_weights,
        )
        write_versions({"model_ref": model_ref, "label_count": len(label_names)})
        trainer.train(resume_from_checkpoint=resume_checkpoint)

        reporter.stage("saving")
        final_dir = OUTPUT_DIR / "final"
        trainer.save_model(str(final_dir))
        feature_extractor.save_pretrained(str(final_dir))
        (final_dir / "labels.json").write_text(
            json.dumps(label_names, ensure_ascii=False, indent=2), encoding="utf-8"
        )
        reporter.stage("done")
        return EXIT_CANCELLED if callback.cancelled else EXIT_SUCCESS

    except Exception as exc:
        if is_oom_error(exc):
            reporter.error("oom", {"message": str(exc)[:1000]})
            return EXIT_OOM
        import traceback

        reporter.error("runtime", {"message": f"{type(exc).__name__}: {exc}"[:1000]})
        reporter.log(traceback.format_exc(), level="ERROR")
        return EXIT_ERROR
    finally:
        reporter.close()


if __name__ == "__main__":
    sys.exit(main())
