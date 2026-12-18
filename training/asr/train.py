"""ASR fine-tuning with Whisper LoRA (Phase 7, Section 11)."""

from __future__ import annotations

import os
import sys
from dataclasses import dataclass
from typing import Any

import numpy as np
import torch
from torch.utils.data import Dataset as TorchDataset
from transformers import (
    AutoModelForSpeechSeq2Seq,
    AutoProcessor,
    BitsAndBytesConfig,
    Seq2SeqTrainer,
    Seq2SeqTrainingArguments,
)

sys.path.insert(0, "/app")

from common import early_stop, training_backend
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
from common.device import attn_kwarg, device_map, dtype_kwarg, model_dtype
from common.metrics import asr_metrics
from common.peft_init import pin_embedding_save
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

# Whisper layer names. The presets mean the same as in the LLM templates:
# `attention+mlp` used to map only to the attention layers and `all-linear`
# to q/v (S10) - the chosen setting did not change training.
WHISPER_ATTENTION = ["q_proj", "k_proj", "v_proj", "out_proj"]
WHISPER_MLP = ["fc1", "fc2"]


def whisper_target_modules(config: dict[str, Any]) -> Any:
    preset = config.get("target_modules_preset", "attention")
    if preset == "attention":
        return list(WHISPER_ATTENTION)
    if preset == "attention+mlp":
        return [*WHISPER_ATTENTION, *WHISPER_MLP]
    if preset == "all-linear":
        return "all-linear"
    modules = list(config.get("target_modules") or [])
    if not modules:
        raise ValueError("target_modules cannot be empty for target_modules_preset='custom'.")
    return modules


def asr_metric_key(config: dict[str, Any]) -> str:
    """Checkpoint and early-stopping metric: the WER that is actually PRODUCED.

    With `report_normalized_wer=False`, `wer_normalized` is never produced;
    a hard-coded key raised KeyError in early stopping (S10).
    """
    return (
        "eval_wer_normalized" if bool(config.get("report_normalized_wer", True)) else "eval_wer_raw"
    )


def build_quantization(config: dict[str, Any]) -> Any:
    """The `quantization` choice from the schema; `8bit` used to be ignored (S10)."""
    quantization = config.get("quantization", "4bit-nf4")
    if quantization == "4bit-nf4":
        return BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            # Hard-coded values made the two choices offered in the
            # schema ineffective: when the user chose float16 or turned
            # double quantization off, nothing changed.
            bnb_4bit_compute_dtype=(
                torch.bfloat16
                if config.get("bnb_4bit_compute_dtype", "bfloat16") == "bfloat16"
                else torch.float16
            ),
            bnb_4bit_use_double_quant=bool(config.get("bnb_4bit_use_double_quant", True)),
        )
    if quantization == "8bit":
        return BitsAndBytesConfig(load_in_8bit=True)
    return None


class AsrDataset(TorchDataset):
    def __init__(
        self,
        rows: list[dict[str, Any]],
        processor: Any,
        *,
        cache: FeatureCache | None,
        max_duration: float,
        min_duration: float,
        apply_vad: bool,
        max_label_length: int,
        sample_rate: int,
    ) -> None:
        self.rows = [
            row
            for row in rows
            if min_duration <= float(row.get("duration", 0) or 0) <= max_duration
        ]
        self.processor = processor
        self.cache = cache
        self.apply_vad = apply_vad
        self.max_label_length = max_label_length
        # The schema offered `target_sample_rate`, the script used a constant.
        # Today both are 16000; keeping the same number in two places means
        # one gets changed and the other is forgotten.
        self.sample_rate = sample_rate

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, index: int) -> dict[str, Any]:
        row = self.rows[index]
        relative = str(row["audio_path"])
        name = safe_name(relative)
        features = self.cache.get(name) if self.cache else None
        if features is None:
            waveform = load_and_resample(audio_path_for(relative), target_sr=self.sample_rate)
            if self.apply_vad:
                waveform = trim_silence(waveform)
            features = self.processor.feature_extractor(
                waveform, sampling_rate=self.sample_rate, return_tensors="np"
            ).input_features[0]
            if self.cache:
                self.cache.put(name, features)
        labels = self.processor.tokenizer(
            str(row["text"]), truncation=True, max_length=self.max_label_length
        ).input_ids
        return {"input_features": np.asarray(features), "labels": labels}


def encoder_input_dtype(model: Any) -> torch.dtype:
    """Dtype of the encoder's first convolution; audio features are cast to it.

    The feature extractor produces fp32. Without quantization the model is loaded
    in bf16 on CUDA and generation during evaluation runs outside autocast:
    fp32 input fed to a bf16 convolution fails the job with `Input type (float) and
    bias type (c10::BFloat16) should be the same` (Arch, RTX 4060,
    2026-10-07). In 4-bit, `prepare_model_for_kbit_training` moves the convolution
    to fp32; the cast has no effect there.
    """
    for name, parameter in model.named_parameters():
        if name.endswith("conv1.weight"):
            return parameter.dtype
    return torch.float32


@dataclass
class AsrCollator:
    processor: Any
    input_dtype: torch.dtype = torch.float32
    # The <|startoftranscript|> at the start of the label is the model's
    # decoder_start_token_id; the Whisper tokenizer's bos is <|endoftext|> (50257 != 50258).
    # It used to be compared with bos: SOT was never dropped, and the model trained on a
    # shifted sequence [SOT, SOT, tr, ...]. The teacher-forced loss went down but
    # generation went into a loop (live, 2026-10-09, FLEURS-tr: validation WER
    # 0.13 -> 0.52, 6.6 in bf16).
    decoder_start_token_id: int | None = None

    def __call__(self, features: list[dict[str, Any]]) -> dict[str, torch.Tensor]:
        batch = self.processor.feature_extractor.pad(
            [{"input_features": f["input_features"]} for f in features],
            return_tensors="pt",
        )
        batch["input_features"] = batch["input_features"].to(self.input_dtype)
        labels_batch = self.processor.tokenizer.pad(
            [{"input_ids": f["labels"]} for f in features], return_tensors="pt"
        )
        labels = labels_batch["input_ids"].masked_fill(labels_batch.attention_mask.ne(1), -100)
        start = self.decoder_start_token_id
        if start is None:
            start = self.processor.tokenizer.convert_tokens_to_ids("<|startoftranscript|>")
        # The model prepends it itself when shifting; it must not appear twice in the label.
        if (labels[:, 0] == start).all().cpu().item():
            labels = labels[:, 1:]
        batch["labels"] = labels
        return batch


def main() -> int:
    spec = load_config()
    config = spec["config"]
    artifact_prefix = spec.get("artifact_prefix", f"runs/{spec['run_id']}")
    reporter = Reporter(ReporterConfig(artifact_prefix=artifact_prefix))
    reporter.stage("loading_model")
    reporter.params(config)

    try:
        set_seed(int(config.get("seed", 42)), deterministic=bool(config.get("deterministic")))
        base_model = spec["base_model"]
        model_ref = base_model.get("local_path") or base_model.get("hf_id")
        language = config.get("language", "tr")
        task = config.get("task", "transcribe")

        processor = AutoProcessor.from_pretrained(
            model_ref,
            language=language,
            task=task,
            token=os.environ.get("HF_TOKEN") or None,
        )

        quantization_config = build_quantization(config)
        model = AutoModelForSpeechSeq2Seq.from_pretrained(
            model_ref,
            # On MPS the SDPA kernel does not support attention dropout.
            **attn_kwarg(),
            quantization_config=quantization_config,
            **dtype_kwarg(model_dtype(config, half=torch.float32)),
            device_map=device_map(),
            token=os.environ.get("HF_TOKEN") or None,
        )
        model.config.forced_decoder_ids = None
        model.config.suppress_tokens = []
        model.config.use_cache = False

        from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training

        if quantization_config is not None:
            model = prepare_model_for_kbit_training(model, use_gradient_checkpointing=True)
        target_modules = whisper_target_modules(config)
        # Keep saving from querying the Hub about embeddings (common/peft_init.py).
        model = pin_embedding_save(
            get_peft_model(
                model,
                LoraConfig(
                    r=int(config.get("lora_r", 16)),
                    lora_alpha=int(config.get("lora_alpha", 32)),
                    lora_dropout=training_backend.lora_dropout(config),
                    bias="none",
                    target_modules=target_modules,
                    modules_to_save=list(config.get("modules_to_save") or []) or None,
                ),
            )
        )
        if config.get("freeze_encoder"):
            for parameter in model.base_model.model.model.encoder.parameters():
                parameter.requires_grad = False

        reporter.stage("preprocessing")
        splits = load_dataset_rows(spec)
        cache = None
        if config.get("use_feature_cache", True):
            cache_key = preprocessing_cache_key(
                str((spec.get("dataset") or {}).get("content_hash", "unknown")),
                {
                    "sample_rate": int(config.get("target_sample_rate", TARGET_SAMPLE_RATE)),
                    "vad": bool(config.get("apply_vad_trim", False)),
                    "model": model_ref,
                },
            )
            cache = FeatureCache(cache_key)
            reporter.log(f"Feature cache: {cache_key}")

        dataset_kwargs = {
            "processor": processor,
            "cache": cache,
            "max_duration": float(config.get("max_duration_seconds", 30.0)),
            "min_duration": float(config.get("min_duration_seconds", 0.3)),
            "apply_vad": bool(config.get("apply_vad_trim", False)),
            "max_label_length": int(config.get("max_label_length", 448)),
            "sample_rate": int(config.get("target_sample_rate", TARGET_SAMPLE_RATE)),
        }
        train_dataset = AsrDataset(splits["train"], **dataset_kwargs)
        eval_dataset = (
            AsrDataset(splits["validation"], **dataset_kwargs) if splits.get("validation") else None
        )
        if len(train_dataset) == 0:
            reporter.error("data_error", {"message": "The training split is empty."})
            return EXIT_ERROR

        total_audio_seconds = sum(float(row.get("duration", 0) or 0) for row in splits["train"])
        reporter.log(
            f"Training: {len(train_dataset)} records, "
            f"{total_audio_seconds / 3600:.2f} hours of audio."
        )

        checkpoints_dir = OUTPUT_DIR / "checkpoints"
        checkpoints_dir.mkdir(parents=True, exist_ok=True)
        batch_size = int(config.get("per_device_batch_size", 1))
        accumulation = int(config.get("gradient_accumulation_steps", 8))

        def compute_metrics(prediction: Any) -> dict[str, float]:
            predicted_ids = (
                np.argmax(prediction.predictions[0], axis=-1)
                if isinstance(prediction.predictions, tuple)
                else prediction.predictions
            )
            label_ids = prediction.label_ids
            label_ids = np.where(label_ids != -100, label_ids, processor.tokenizer.pad_token_id)
            hypotheses = processor.tokenizer.batch_decode(predicted_ids, skip_special_tokens=True)
            references = processor.tokenizer.batch_decode(label_ids, skip_special_tokens=True)
            scores = asr_metrics(
                references,
                hypotheses,
                normalize=bool(config.get("report_normalized_wer", True)),
                # Turkish-specific rules (I/i, spoken numbers) artificially
                # distort WER on non-Turkish data. The field was in the
                # schema but NEVER reached this point.
                turkish=bool(config.get("turkish_normalization", True)),
            )
            return {k: float(v) for k, v in scores.items() if isinstance(v, int | float)}

        # Early stopping uses the SAME metric as best-checkpoint
        # tracking; if they diverged, the model we call "best" and the
        # stopping decision would look at different things.
        early_stop_metric = asr_metric_key(config)
        resume_checkpoint = prepare_resume(spec, reporter)
        early_stop.assert_available(config, has_eval_dataset=eval_dataset is not None)
        arguments = Seq2SeqTrainingArguments(
            output_dir=str(checkpoints_dir),
            per_device_train_batch_size=batch_size,
            per_device_eval_batch_size=batch_size,
            gradient_accumulation_steps=accumulation,
            num_train_epochs=float(config.get("num_epochs", 3)),
            max_steps=int(config["max_steps"]) if config.get("max_steps") else -1,
            learning_rate=float(config.get("learning_rate", 1e-4)),
            lr_scheduler_type=config.get("lr_scheduler", "cosine"),
            # transformers 5: warmup_ratio was removed; a float in [0, 1) is a ratio.
            warmup_steps=float(config.get("warmup_ratio", 0.03)),
            weight_decay=float(config.get("weight_decay", 0.0)),
            max_grad_norm=float(config.get("max_grad_norm", 1.0)),
            # LoRA + gradient checkpointing: in the reentrant variant input tensors
            # do not require grad and backprop fails with "element 0 of tensors does not
            # require grad". `llm_sft_lora` already did this;
            # it had been missed in these two scripts.
            gradient_checkpointing=bool(config.get("gradient_checkpointing", True)),
            gradient_checkpointing_kwargs={"use_reentrant": False},
            bf16=bool(config.get("bf16", True)) and torch.cuda.is_available(),
            optim=config.get("optim", "paged_adamw_8bit"),
            logging_steps=int(config.get("logging_every_n_steps", 5)),
            save_steps=early_stop.aligned_save_steps(config),
            save_strategy="steps",
            predict_with_generate=True,
            generation_max_length=int(config.get("max_label_length", 448)),
            report_to=[],
            seed=int(config.get("seed", 42)),
            remove_unused_columns=False,
            **early_stop.evaluation_arguments(config, has_eval_dataset=eval_dataset is not None),
            **early_stop.training_argument_overrides(config, metric_key=early_stop_metric),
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
            metric_key=early_stop_metric,
            # For the audio modality the throughput indicator is audio_seconds/sec.
            throughput_unit="audio_seconds_per_sec",
            tokens_per_step=int(
                batch_size
                * accumulation
                * max(1.0, total_audio_seconds / max(1, len(train_dataset)))
            ),
        )

        trainer = Seq2SeqTrainer(
            model=model,
            args=arguments,
            train_dataset=train_dataset,
            eval_dataset=eval_dataset,
            data_collator=AsrCollator(
                processor,
                input_dtype=encoder_input_dtype(model),
                decoder_start_token_id=getattr(model.config, "decoder_start_token_id", None),
            ),
            compute_metrics=compute_metrics,
            callbacks=[callback, *early_stop.callbacks(config)],
        )

        write_versions({"model_ref": model_ref, "language": language})
        trainer.train(resume_from_checkpoint=resume_checkpoint)

        reporter.stage("saving")
        final_dir = OUTPUT_DIR / "final"
        trainer.save_model(str(final_dir))
        processor.save_pretrained(str(final_dir))

        # Final evaluation; metrics are written through ONE path, `PlatformCallback.on_log`.
        if eval_dataset and not callback.cancelled:
            early_stop.final_evaluation(trainer)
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
