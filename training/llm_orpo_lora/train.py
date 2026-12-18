"""Preference optimization: ORPO / DPO / KTO (QLoRA).

ORPO needs no reference model; it is the default method on 8 GB VRAM.
If DPO is chosen, the reference log-probabilities can be precomputed, so
no second model is kept in memory during training.
"""

from __future__ import annotations

import json
import os
import sys
from typing import Any

sys.path.insert(0, "/app")

# The training backend (hf | unsloth) is chosen at process start: Unsloth
# must be loaded BEFORE transformers/peft/trl (common/training_backend.py).
import common.backend_bootstrap  # noqa: F401

# isort: split
import torch
from common import early_stop, instruction_guard, training_backend
from common.callbacks import PlatformCallback
from common.data import load_dataset_rows
from common.device import device_map, dtype_kwarg, model_dtype
from common.peft_init import build_peft_model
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
    upload_file,
    write_versions,
)
from common.resume import prepare_resume
from common.sampling import build_sampler

PRESET_TARGET_MODULES = {
    "attention": ["q_proj", "k_proj", "v_proj", "o_proj"],
    "attention+mlp": ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
    "all-linear": "all-linear",
}


def build_rows(
    rows: list[dict[str, Any]], system_prompt: str | None, *, conversational: bool
) -> list[dict[str, Any]]:
    """Converts rows to the {prompt, chosen, rejected} format TRL expects.

    `conversational=True`: rows are given as MESSAGE lists and TRL renders
    the prompt with the tokenizer's chat template (`maybe_apply_chat_template`).
    Rows used to always be plain text (S5): `chat_template_source` and
    `custom_chat_template` had no effect on training, `system_prompt` was prepended
    as raw text - while the sampler used the chat template;
    the measured samples were not in the trained format.
    """
    out: list[dict[str, Any]] = []
    for row in rows:
        prompt = str(row.get("prompt", "")).strip()
        chosen = str(row.get("chosen", "")).strip()
        rejected = str(row.get("rejected", "")).strip()
        system = row.get("system") or system_prompt
        if conversational:
            messages = [{"role": "system", "content": str(system)}] if system else []
            messages.append({"role": "user", "content": prompt})
            out.append(
                {
                    "prompt": messages,
                    "chosen": [{"role": "assistant", "content": chosen}],
                    "rejected": [{"role": "assistant", "content": rejected}],
                }
            )
            continue
        if system:
            prompt = f"{system}\n\n{prompt}"
        out.append({"prompt": prompt, "chosen": chosen, "rejected": rejected})
    return out


def build_quantization_config(config: dict[str, Any]) -> Any:
    from transformers import BitsAndBytesConfig

    quantization = config.get("quantization", "4bit-nf4")
    compute_dtype = (
        torch.bfloat16
        if config.get("bnb_4bit_compute_dtype", "bfloat16") == "bfloat16"
        else torch.float16
    )
    if quantization in {"4bit-nf4", "4bit-fp4"}:
        return BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4" if quantization == "4bit-nf4" else "fp4",
            bnb_4bit_compute_dtype=compute_dtype,
            bnb_4bit_use_double_quant=bool(config.get("bnb_4bit_use_double_quant", True)),
        )
    if quantization == "8bit":
        return BitsAndBytesConfig(load_in_8bit=True)
    return None


def main() -> int:
    spec = load_config()
    config = spec["config"]
    artifact_prefix = spec.get("artifact_prefix", f"runs/{spec['run_id']}")
    reporter = Reporter(ReporterConfig(artifact_prefix=artifact_prefix))
    reporter.stage("loading_model")
    reporter.params({**config, "template": spec.get("template")})

    try:
        from datasets import Dataset
        from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
        from transformers import AutoModelForCausalLM, AutoTokenizer

        set_seed(int(config.get("seed", 42)), deterministic=bool(config.get("deterministic")))

        base_model = spec["base_model"]
        model_ref = base_model.get("local_path") or base_model.get("hf_id")
        if not model_ref:
            reporter.error("data_error", {"message": "No base model reference."})
            return EXIT_ERROR

        tokenizer = AutoTokenizer.from_pretrained(
            model_ref, token=os.environ.get("HF_TOKEN") or None
        )
        if tokenizer.pad_token is None:
            tokenizer.pad_token = tokenizer.eos_token
        tokenizer.padding_side = "left"  # standard for preference training
        if config.get("chat_template_source") == "custom" and config.get("custom_chat_template"):
            tokenizer.chat_template = config["custom_chat_template"]

        preset = config.get("target_modules_preset", "attention+mlp")
        target_modules = (
            list(config.get("target_modules") or [])
            if preset == "custom"
            else PRESET_TARGET_MODULES[preset]
        )
        if training_backend.active() == training_backend.UNSLOTH:
            # Same tokenizer and data; the model is built with Unsloth's kernels.
            model = training_backend.load_lora_model(
                spec,
                config,
                reporter,
                model_ref=model_ref,
                max_seq_length=int(config.get("max_seq_length", 1024)),
                target_modules=target_modules,
                dtype=model_dtype(config),
                device_map=device_map(),
                build_peft_model=build_peft_model,
            )
        else:
            quantization_config = build_quantization_config(config)
            model = AutoModelForCausalLM.from_pretrained(
                model_ref,
                quantization_config=quantization_config,
                **dtype_kwarg(model_dtype(config)),
                device_map=device_map(),
                token=os.environ.get("HF_TOKEN") or None,
            )
            model.config.use_cache = False
            if quantization_config is not None:
                model = prepare_model_for_kbit_training(
                    model,
                    use_gradient_checkpointing=bool(config.get("gradient_checkpointing", True)),
                )

            peft_config = LoraConfig(
                r=int(config.get("lora_r", 16)),
                lora_alpha=int(config.get("lora_alpha", 32)),
                lora_dropout=training_backend.lora_dropout(config),
                bias="none",
                task_type="CAUSAL_LM",
                target_modules=target_modules,
                # `llm-sft-lora` read this, it had been forgotten here: same field,
                # same meaning, ineffective in one of the two templates.
                modules_to_save=list(config.get("modules_to_save") or []) or None,
            )
            model = build_peft_model(
                model,
                spec,
                reporter,
                lora_config=peft_config,
                get_peft_model=get_peft_model,
            )

        reporter.stage("tokenizing")
        splits = load_dataset_rows(spec)
        system_prompt = config.get("system_prompt")
        # If there is a chat template (the base model's or a custom one), training rows
        # are rendered with it; the sampler uses the same template.
        conversational = bool(getattr(tokenizer, "chat_template", None))
        if not conversational:
            reporter.warning(
                "chat_template_missing",
                {
                    "message": (
                        "The tokenizer has no chat template; preference pairs are trained "
                        "as plain text (the system prompt is prepended)."
                    )
                },
            )
        train_rows = build_rows(splits["train"], system_prompt, conversational=conversational)
        eval_rows = build_rows(
            splits.get("validation") or [], system_prompt, conversational=conversational
        )
        if not train_rows:
            reporter.error("data_error", {"message": "The training split is empty."})
            return EXIT_ERROR

        train_dataset = Dataset.from_list(train_rows)
        eval_dataset = Dataset.from_list(eval_rows) if eval_rows else None
        reporter.log(
            f"train={len(train_dataset)} validation={len(eval_dataset) if eval_dataset else 0}"
        )

        method = config.get("method", "orpo")
        checkpoints_dir = OUTPUT_DIR / "checkpoints"
        checkpoints_dir.mkdir(parents=True, exist_ok=True)
        batch_size = int(config.get("per_device_batch_size", 1))
        accumulation = int(config.get("gradient_accumulation_steps", 8))
        effective_batch = batch_size * accumulation
        steps_per_epoch = max(1, len(train_dataset) // max(1, effective_batch))
        total_steps = (
            int(config["max_steps"])
            if config.get("max_steps")
            else int(steps_per_epoch * float(config.get("num_epochs", 1)))
        )

        shared = {
            "output_dir": str(checkpoints_dir),
            "per_device_train_batch_size": batch_size,
            "per_device_eval_batch_size": batch_size,
            "gradient_accumulation_steps": accumulation,
            "num_train_epochs": float(config.get("num_epochs", 1)),
            "max_steps": int(config["max_steps"]) if config.get("max_steps") else -1,
            "learning_rate": float(config.get("learning_rate", 5e-6)),
            "lr_scheduler_type": config.get("lr_scheduler", "cosine"),
            # transformers 5: warmup_ratio was removed; a float in [0, 1) is a ratio.
            "warmup_steps": float(config.get("warmup_ratio", 0.03)),
            "weight_decay": float(config.get("weight_decay", 0.0)),
            "max_grad_norm": float(config.get("max_grad_norm", 1.0)),
            # LoRA + gradient checkpointing: in the reentrant variant input tensors
            # do not require grad and backprop fails with "element 0 of tensors does not
            # require grad". `llm_sft_lora` already did this;
            # it had been missed in these two scripts.
            # Unsloth turns on its own gradient checkpointing during LoRA setup.
            "gradient_checkpointing": training_backend.trainer_gradient_checkpointing(config),
            "gradient_checkpointing_kwargs": {"use_reentrant": False},
            "bf16": bool(config.get("bf16", True)) and torch.cuda.is_available(),
            "optim": config.get("optim", "paged_adamw_8bit"),
            "logging_steps": int(config.get("logging_every_n_steps", 5)),
            "save_steps": early_stop.aligned_save_steps(config),
            **early_stop.evaluation_arguments(config, has_eval_dataset=eval_dataset is not None),
            "save_strategy": "steps",
            "report_to": [],
            "seed": int(config.get("seed", 42)),
            "beta": float(config.get("beta", 0.1)),
            # TRL 1.x takes no prompt budget (max_prompt_length): prompt + response
            # together are truncated from the end at max_length.
            "max_length": int(config.get("max_seq_length", 1024)),
        }

        # Early stopping uses the SAME metric as best-checkpoint
        # tracking; if they diverged, the model we call "best" and the
        # stopping decision would look at different things.
        early_stop.assert_available(config, has_eval_dataset=eval_dataset is not None)
        shared.update(early_stop.training_argument_overrides(config, metric_key="eval_loss"))

        callback = PlatformCallback(
            reporter,
            artifact_prefix=artifact_prefix,
            total_steps=total_steps,
            metric_key="eval_loss",
            throughput_unit="tokens_per_sec",
            tokens_per_step=effective_batch * int(config.get("max_seq_length", 1024)),
            # The sampler comes from the SAME shared module as in SFT. The template
            # advertised this feature but the script had nothing behind it.
            sampler=build_sampler(reporter, config, artifact_prefix),
            sample_every_n_steps=int(config.get("sample_every_n_steps", 0)),
        )

        # Instruction-following guard: preference training can also break instruction following.
        guard, guard_callbacks = instruction_guard.setup(
            reporter, config, platform_callback=callback, tokenizer=tokenizer
        )

        resume_checkpoint = prepare_resume(spec, reporter)
        reporter.stage("training")
        write_versions({"model_ref": model_ref, "method": method})
        # Unsloth's DPO/ORPO/KTO patch is applied BEFORE the trainer is created.
        training_backend.patch_preference_trainers()

        if method == "orpo":
            # TRL 1.x moved ORPO to the experimental modules.
            from trl.experimental.orpo import ORPOConfig, ORPOTrainer

            arguments = ORPOConfig(**shared)
            trainer = ORPOTrainer(
                model=model,
                args=arguments,
                train_dataset=train_dataset,
                eval_dataset=eval_dataset,
                processing_class=tokenizer,
                callbacks=[callback, *guard_callbacks, *early_stop.callbacks(config)],
            )
        elif method == "dpo":
            from trl import DPOConfig, DPOTrainer

            # TRL 1.x removed reference-free DPO (no `reference_free`): DPO
            # always runs with a reference. Reference-free preference training is ORPO.
            arguments = DPOConfig(
                **shared,
                precompute_ref_log_probs=bool(config.get("precompute_ref_log_probs", True)),
                label_smoothing=float(config.get("label_smoothing", 0.0)),
            )
            # In QLoRA the reference model = the base model with adapters
            # disabled. No separate model is loaded; memory does not double.
            trainer = DPOTrainer(
                model=model,
                ref_model=None,
                args=arguments,
                train_dataset=train_dataset,
                eval_dataset=eval_dataset,
                processing_class=tokenizer,
                peft_config=None,
                callbacks=[callback, *guard_callbacks, *early_stop.callbacks(config)],
            )
        else:
            from trl import KTOConfig, KTOTrainer

            # KTO expects a binary label: each row is one response + whether it is desired.
            kto_rows: list[dict[str, Any]] = []
            for row in train_rows:
                kto_rows.append(
                    {"prompt": row["prompt"], "completion": row["chosen"], "label": True}
                )
                kto_rows.append(
                    {"prompt": row["prompt"], "completion": row["rejected"], "label": False}
                )
            arguments = KTOConfig(**shared)
            trainer = KTOTrainer(
                model=model,
                args=arguments,
                train_dataset=Dataset.from_list(kto_rows),
                eval_dataset=eval_dataset,
                processing_class=tokenizer,
                callbacks=[callback, *guard_callbacks, *early_stop.callbacks(config)],
            )

        trainer.train(resume_from_checkpoint=resume_checkpoint)

        reporter.stage("saving")
        restored_step = instruction_guard.restore_last_good(trainer, guard, checkpoints_dir)
        final_dir = OUTPUT_DIR / "final"
        trainer.save_model(str(final_dir))
        tokenizer.save_pretrained(str(final_dir))
        (final_dir / "preference_method.json").write_text(
            json.dumps({"method": method, "beta": config.get("beta")}, indent=2),
            encoding="utf-8",
        )
        upload_file(
            final_dir / "preference_method.json",
            f"{artifact_prefix}/final/preference_method.json",
        )

        # Final evaluation; metrics are written through ONE path, `PlatformCallback.on_log`,
        # and with ONE naming (`eval/...`) (BUG-training-25).
        metrics: dict[str, Any] = {}
        if eval_dataset and not callback.cancelled:
            metrics = early_stop.final_evaluation(trainer, restored_step=restored_step)
        if restored_step is not None:
            instruction_guard.persist_restored(
                guard,
                callback,
                checkpoints_dir,
                trainer.model,
                tokenizer,
                step=restored_step,
                metric_value=metrics.get("eval_loss"),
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
