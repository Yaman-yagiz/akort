"""Tercih optimizasyonu: ORPO / DPO / KTO (QLoRA).

ORPO referans model gerektirmez; 8 GB VRAM'de varsayilan yontem budur.
DPO secilirse referans log-olasiliklari onceden hesaplanabilir, boylece
egitim sirasinda ikinci model bellekte tutulmaz.
"""

from __future__ import annotations

import json
import os
import sys
from typing import Any

sys.path.insert(0, "/app")

# Egitim arka ucu (hf | unsloth) surec basinda secilir: Unsloth,
# transformers/peft/trl'den ONCE yuklenmelidir (common/training_backend.py).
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
    """TRL'nin bekledigi {prompt, chosen, rejected} bicimine cevirir.

    `conversational=True`: satirlar MESAJ listesi olarak verilir ve TRL
    istemi tokenizer'in sohbet sablonuyla render eder (`maybe_apply_chat_template`).
    Eskiden satirlar her zaman duz metindi (S5): `chat_template_source` ve
    `custom_chat_template` egitimi hic etkilemiyor, `system_prompt` ham
    metin olarak basa ekleniyordu - ornekleyici ise sohbet sablonunu
    kullaniyordu; olculen ornekler egitilen bicimde degildi.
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
            reporter.error("data_error", {"message": "Taban model referansi yok."})
            return EXIT_ERROR

        tokenizer = AutoTokenizer.from_pretrained(
            model_ref, token=os.environ.get("HF_TOKEN") or None
        )
        if tokenizer.pad_token is None:
            tokenizer.pad_token = tokenizer.eos_token
        tokenizer.padding_side = "left"  # tercih egitiminde standart
        if config.get("chat_template_source") == "custom" and config.get("custom_chat_template"):
            tokenizer.chat_template = config["custom_chat_template"]

        preset = config.get("target_modules_preset", "attention+mlp")
        target_modules = (
            list(config.get("target_modules") or [])
            if preset == "custom"
            else PRESET_TARGET_MODULES[preset]
        )
        if training_backend.active() == training_backend.UNSLOTH:
            # Ayni tokenizer ve veri; model Unsloth'un cekirdekleriyle kurulur.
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
                # `llm-sft-lora` bunu okuyordu, burada unutulmustu: ayni alan,
                # ayni anlam, iki sablonun birinde etkisiz.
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
        # Sohbet sablonu varsa (taban modelin ya da ozel) egitim satirlari onunla
        # render edilir; ornekleyici de ayni sablonu kullanir.
        conversational = bool(getattr(tokenizer, "chat_template", None))
        if not conversational:
            reporter.warning(
                "chat_template_missing",
                {
                    "message": (
                        "Tokenizer'in sohbet sablonu yok; tercih ciftleri duz metin "
                        "olarak egitilir (sistem istemi basa eklenir)."
                    )
                },
            )
        train_rows = build_rows(splits["train"], system_prompt, conversational=conversational)
        eval_rows = build_rows(
            splits.get("validation") or [], system_prompt, conversational=conversational
        )
        if not train_rows:
            reporter.error("data_error", {"message": "Egitim bolumu bos."})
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
            # transformers 5: warmup_ratio kalkti; [0, 1) araligindaki float orandir.
            "warmup_steps": float(config.get("warmup_ratio", 0.03)),
            "weight_decay": float(config.get("weight_decay", 0.0)),
            "max_grad_norm": float(config.get("max_grad_norm", 1.0)),
            # LoRA + gradient checkpointing: reentrant surumde girdi tensorleri
            # grad gerektirmez ve geri yayilim "element 0 of tensors does not
            # require grad" ile duser. `llm_sft_lora` bunu zaten yapiyordu;
            # bu iki betikte atlanmisti.
            # Unsloth kendi gradient checkpointing'ini LoRA kurulumunda acar.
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
            # TRL 1.x istem butcesi (max_prompt_length) almaz: istem + yanit
            # toplami max_length'te sondan kesilir.
            "max_length": int(config.get("max_seq_length", 1024)),
        }

        # Erken durdurma, en iyi checkpoint takibiyle AYNI metrigi
        # kullanir; ikisi ayrisirsa "en iyi" dedigimiz model ile
        # durdurma karari farkli seylere bakardi.
        early_stop.assert_available(config, has_eval_dataset=eval_dataset is not None)
        shared.update(early_stop.training_argument_overrides(config, metric_key="eval_loss"))

        callback = PlatformCallback(
            reporter,
            artifact_prefix=artifact_prefix,
            total_steps=total_steps,
            metric_key="eval_loss",
            throughput_unit="tokens_per_sec",
            tokens_per_step=effective_batch * int(config.get("max_seq_length", 1024)),
            # Ornekleyici SFT ile AYNI ortak modulden gelir. Sablon bu
            # ozelligi ilan ediyordu ama betikte karsiligi yoktu.
            sampler=build_sampler(reporter, config, artifact_prefix),
            sample_every_n_steps=int(config.get("sample_every_n_steps", 0)),
        )

        # Talimat izleme korumasi: tercih egitimi de talimat izlemeyi bozabilir.
        guard, guard_callbacks = instruction_guard.setup(
            reporter, config, platform_callback=callback, tokenizer=tokenizer
        )

        resume_checkpoint = prepare_resume(spec, reporter)
        reporter.stage("training")
        write_versions({"model_ref": model_ref, "method": method})
        # Unsloth'un DPO/ORPO/KTO yamasi egitici OLUSTURULMADAN uygulanir.
        training_backend.patch_preference_trainers()

        if method == "orpo":
            # TRL 1.x ORPO'yu deneysel modullere tasidi.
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

            # TRL 1.x referanssiz DPO'yu kaldirdi (`reference_free` yok): DPO
            # her zaman referansla kosar. Referanssiz tercih egitimi ORPO'dur.
            arguments = DPOConfig(
                **shared,
                precompute_ref_log_probs=bool(config.get("precompute_ref_log_probs", True)),
                label_smoothing=float(config.get("label_smoothing", 0.0)),
            )
            # QLoRA'da referans model = adaptorleri devre disi birakilmis taban
            # model. Ayri bir model yuklenmez; bellek iki katina cikmaz.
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

            # KTO ikili etiket bekler: her satir tek yanit + istenip istenmedigi.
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

        # Son degerlendirme; metrikler `PlatformCallback.on_log` ile TEK yoldan
        # ve TEK adlandirmayla (`eval/...`) yazilir (BUG-training-25).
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
