"""Continued pretraining — QLoRA on raw text.

Difference from SFT: there is no label mask, all tokens go into the loss. Short
documents are packed to max_seq_length with `packing`; this keeps the GPU from
wasting time computing padding.
"""

from __future__ import annotations

import os
import sys
from typing import Any

sys.path.insert(0, "/app")

# The training backend (hf | unsloth) is chosen at process start: Unsloth
# must be loaded BEFORE transformers/peft/trl (common/training_backend.py).
import common.backend_bootstrap  # noqa: F401

# isort: split
import torch
from common import chunked_loss, early_stop, instruction_guard, training_backend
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
    write_versions,
)
from common.resume import prepare_resume
from torch.utils.data import Dataset as TorchDataset
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    BitsAndBytesConfig,
    Trainer,
    TrainingArguments,
)

IGNORE_INDEX = -100

PRESET_TARGET_MODULES = {
    "attention": ["q_proj", "k_proj", "v_proj", "o_proj"],
    "attention+mlp": ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
    "all-linear": "all-linear",
}


class PackedTextDataset(TorchDataset):
    """Concatenates documents and splits them into fixed-length blocks."""

    def __init__(self, blocks: list[list[int]]) -> None:
        self.blocks = blocks

    def __len__(self) -> int:
        return len(self.blocks)

    def __getitem__(self, index: int) -> dict[str, list[int]]:
        block = self.blocks[index]
        return {"input_ids": block, "attention_mask": [1] * len(block)}


class PlainTextDataset(TorchDataset):
    """Each document is a separate sample; truncated at max_seq_length."""

    def __init__(
        self, rows: list[dict[str, Any]], tokenizer: Any, max_length: int, append_eos: bool
    ) -> None:
        self.rows = rows
        self.tokenizer = tokenizer
        self.max_length = max_length
        self.append_eos = append_eos

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, index: int) -> dict[str, list[int]]:
        text = str(self.rows[index].get("text", ""))
        if self.append_eos and self.tokenizer.eos_token:
            text = f"{text}{self.tokenizer.eos_token}"
        encoded = self.tokenizer(
            text, truncation=True, max_length=self.max_length, add_special_tokens=False
        )
        return {
            "input_ids": encoded["input_ids"],
            "attention_mask": encoded["attention_mask"],
        }


class CausalLmCollator:
    """Builds padding and labels from the ATTENTION MASK, not from the pad token id.

    `DataCollatorForLanguageModeling(mlm=False)` sets every position whose label is
    `pad_token_id` to -100. Models without a pad token get pad = eos;
    so the EOS tokens DELIBERATELY appended to document ends were also dropped
    from the loss and `append_eos` had no effect (S7) - the model never
    learned to end a document.
    """

    def __init__(self, pad_token_id: int) -> None:
        self.pad_token_id = int(pad_token_id)

    def __call__(self, features: list[dict[str, list[int]]]) -> dict[str, torch.Tensor]:
        longest = max(len(feature["input_ids"]) for feature in features)
        input_ids: list[list[int]] = []
        attention: list[list[int]] = []
        labels: list[list[int]] = []
        for feature in features:
            ids = list(feature["input_ids"])
            mask = list(feature.get("attention_mask") or [1] * len(ids))
            padding = longest - len(ids)
            input_ids.append(ids + [self.pad_token_id] * padding)
            attention.append(mask + [0] * padding)
            labels.append(
                [token if keep else IGNORE_INDEX for token, keep in zip(ids, mask, strict=True)]
                + [IGNORE_INDEX] * padding
            )
        return {
            "input_ids": torch.tensor(input_ids, dtype=torch.long),
            "attention_mask": torch.tensor(attention, dtype=torch.long),
            "labels": torch.tensor(labels, dtype=torch.long),
        }


def pack_documents(
    rows: list[dict[str, Any]], tokenizer: Any, block_size: int, append_eos: bool
) -> list[list[int]]:
    """Turns all documents into one stream and splits it into block_size pieces."""
    stream: list[int] = []
    eos = tokenizer.eos_token_id
    for row in rows:
        text = str(row.get("text", ""))
        if not text:
            continue
        ids = tokenizer(text, add_special_tokens=False)["input_ids"]
        stream.extend(ids)
        if append_eos and eos is not None:
            stream.append(eos)
    usable = (len(stream) // block_size) * block_size
    return [stream[i : i + block_size] for i in range(0, usable, block_size)]


def main() -> int:
    spec = load_config()
    config = spec["config"]
    artifact_prefix = spec.get("artifact_prefix", f"runs/{spec['run_id']}")
    reporter = Reporter(ReporterConfig(artifact_prefix=artifact_prefix))
    reporter.stage("loading_model")
    reporter.params({**config, "template": spec.get("template")})

    try:
        from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training

        set_seed(int(config.get("seed", 42)), deterministic=bool(config.get("deterministic")))

        base_model = spec["base_model"]
        model_ref = base_model.get("local_path") or base_model.get("hf_id")
        tokenizer = AutoTokenizer.from_pretrained(
            model_ref, token=os.environ.get("HF_TOKEN") or None
        )
        if tokenizer.pad_token is None:
            tokenizer.pad_token = tokenizer.eos_token

        preset = config.get("target_modules_preset", "attention+mlp")
        target_modules = (
            list(config.get("target_modules") or [])
            if preset == "custom"
            else PRESET_TARGET_MODULES[preset]
        )
        # `train_embeddings` adds these two modules; modules the user lists
        # separately are added too. The `modules_to_save` field used to be
        # in the schema but NEVER reached this point.
        saved_modules = ["embed_tokens", "lm_head"] if config.get("train_embeddings") else []
        for name in config.get("modules_to_save") or []:
            if name not in saved_modules:
                saved_modules.append(name)
        modules_to_save = saved_modules or None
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
                modules_to_save=modules_to_save,
            )
        else:
            quantization = config.get("quantization", "4bit-nf4")
            quantization_config = None
            if quantization in {"4bit-nf4", "4bit-fp4"}:
                quantization_config = BitsAndBytesConfig(
                    load_in_4bit=True,
                    bnb_4bit_quant_type="nf4" if quantization == "4bit-nf4" else "fp4",
                    # A hard-coded bfloat16 made the choice offered in the
                    # schema ineffective: a user choosing float16 still got
                    # bfloat16 and had no way to find out.
                    bnb_4bit_compute_dtype=(
                        torch.bfloat16
                        if config.get("bnb_4bit_compute_dtype", "bfloat16") == "bfloat16"
                        else torch.float16
                    ),
                    bnb_4bit_use_double_quant=bool(config.get("bnb_4bit_use_double_quant", True)),
                )
            elif quantization == "8bit":
                quantization_config = BitsAndBytesConfig(load_in_8bit=True)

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

            model = build_peft_model(
                model,
                spec,
                reporter,
                lora_config=LoraConfig(
                    r=int(config.get("lora_r", 16)),
                    lora_alpha=int(config.get("lora_alpha", 32)),
                    lora_dropout=training_backend.lora_dropout(config),
                    bias="none",
                    task_type="CAUSAL_LM",
                    target_modules=target_modules,
                    modules_to_save=modules_to_save,
                ),
                get_peft_model=get_peft_model,
            )

        # Unsloth uses its own fused loss; on the HF path the logit tensor
        # is built chunk by chunk (common/chunked_loss.py).
        loss_name = (
            "unsloth"
            if training_backend.active() == training_backend.UNSLOTH
            else chunked_loss.apply(model, reporter)
        )

        reporter.stage("tokenizing")
        splits = load_dataset_rows(spec)
        max_seq_length = int(config.get("max_seq_length", 1024))
        append_eos = bool(config.get("append_eos", True))

        if config.get("packing", True):
            blocks = pack_documents(splits["train"], tokenizer, max_seq_length, append_eos)
            train_dataset: TorchDataset = PackedTextDataset(blocks)
            eval_blocks = pack_documents(
                splits.get("validation") or [], tokenizer, max_seq_length, append_eos
            )
            eval_dataset = PackedTextDataset(eval_blocks) if eval_blocks else None
            reporter.log(
                f"Packing on: {len(blocks)} blocks x {max_seq_length} tokens "
                f"= ~{len(blocks) * max_seq_length:,} tokens"
            )
        else:
            train_dataset = PlainTextDataset(splits["train"], tokenizer, max_seq_length, append_eos)
            eval_dataset = (
                PlainTextDataset(splits["validation"], tokenizer, max_seq_length, append_eos)
                if splits.get("validation")
                else None
            )

        if len(train_dataset) == 0:
            reporter.error("data_error", {"message": "The training split is empty."})
            return EXIT_ERROR

        resume_checkpoint = prepare_resume(spec, reporter)

        checkpoints_dir = OUTPUT_DIR / "checkpoints"
        checkpoints_dir.mkdir(parents=True, exist_ok=True)
        batch_size = int(config.get("per_device_batch_size", 1))
        accumulation = int(config.get("gradient_accumulation_steps", 8))
        effective_batch = batch_size * accumulation

        # Early stopping uses the SAME metric as best-checkpoint
        # tracking; if they diverged, the model we call "best" and the
        # stopping decision would look at different things.
        early_stop_metric = "eval_loss"
        if not early_stop_metric.startswith("eval_"):
            early_stop_metric = f"eval_{early_stop_metric}"
        early_stop.assert_available(config, has_eval_dataset=eval_dataset is not None)
        arguments = TrainingArguments(
            output_dir=str(checkpoints_dir),
            per_device_train_batch_size=batch_size,
            per_device_eval_batch_size=batch_size,
            gradient_accumulation_steps=accumulation,
            num_train_epochs=float(config.get("num_epochs", 1)),
            max_steps=int(config["max_steps"]) if config.get("max_steps") else -1,
            learning_rate=float(config.get("learning_rate", 1e-4)),
            lr_scheduler_type=config.get("lr_scheduler", "cosine"),
            # transformers 5: warmup_ratio was removed; a float in [0, 1) is a ratio.
            warmup_steps=float(config.get("warmup_ratio", 0.02)),
            weight_decay=float(config.get("weight_decay", 0.0)),
            max_grad_norm=float(config.get("max_grad_norm", 1.0)),
            # Unsloth turns on its own gradient checkpointing during LoRA setup.
            gradient_checkpointing=training_backend.trainer_gradient_checkpointing(config),
            gradient_checkpointing_kwargs={"use_reentrant": False},
            bf16=bool(config.get("bf16", True)) and torch.cuda.is_available(),
            optim=config.get("optim", "paged_adamw_8bit"),
            logging_steps=int(config.get("logging_every_n_steps", 5)),
            save_steps=early_stop.aligned_save_steps(config),
            save_strategy="steps",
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
                max(1, len(train_dataset) // max(1, effective_batch))
                * float(config.get("num_epochs", 1))
            )
        )
        callback = PlatformCallback(
            reporter,
            artifact_prefix=artifact_prefix,
            total_steps=total_steps,
            metric_key="eval_loss",
            throughput_unit="tokens_per_sec",
            tokens_per_step=effective_batch * max_seq_length,
        )

        # Instruction-following guard: continued pretraining on domain text can break
        # instruction following; the trainer gets no tokenizer, so it is passed explicitly.
        guard, guard_callbacks = instruction_guard.setup(
            reporter, config, platform_callback=callback, tokenizer=tokenizer
        )
        trainer = training_backend.loss_only_eval(Trainer)(
            model=model,
            args=arguments,
            train_dataset=train_dataset,
            eval_dataset=eval_dataset,
            data_collator=CausalLmCollator(tokenizer.pad_token_id),
            callbacks=[callback, *guard_callbacks, *early_stop.callbacks(config)],
        )

        write_versions(
            {
                "model_ref": model_ref,
                "packing": config.get("packing", True),
                "loss_implementation": loss_name,
            }
        )
        reporter.stage("training")
        trainer.train(resume_from_checkpoint=resume_checkpoint)

        reporter.stage("saving")
        restored_step = instruction_guard.restore_last_good(trainer, guard, checkpoints_dir)
        final_dir = OUTPUT_DIR / "final"
        trainer.save_model(str(final_dir))
        tokenizer.save_pretrained(str(final_dir))

        metrics: dict[str, Any] = {}
        if eval_dataset and not callback.cancelled:
            # `evaluate()` writes metrics through ONE path, `PlatformCallback.on_log`;
            # only the perplexity derived from the loss is added here.
            metrics = early_stop.final_evaluation(trainer, restored_step=restored_step)
            early_stop.report_perplexity(reporter, trainer, metrics, restored_step=restored_step)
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
