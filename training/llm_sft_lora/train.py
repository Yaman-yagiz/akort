"""LLM SFT (QLoRA/LoRA) training - the product's primary template (Section 7.3).

Built for the reality of 8 GB VRAM: 4-bit NF4, gradient checkpointing,
paged_adamw_8bit, batch 1 + gradient accumulation.

The label mask uses the SAME logic as the platform's tokenization preview:
only the tokens of assistant turns enter the loss.
"""

from __future__ import annotations

import os
import sys
import time
from typing import Any

sys.path.insert(0, "/app")

# The training backend (hf | unsloth) is chosen at process start: Unsloth
# must be loaded BEFORE transformers/peft/trl (common/training_backend.py).
import common.backend_bootstrap  # noqa: F401

# isort: split
import torch
from common import chunked_loss, early_stop, instruction_guard, training_backend
from common.callbacks import PlatformCallback
from common.data import load_dataset_rows, resolve_chat_format
from common.device import device_map, dtype_kwarg, model_dtype
from common.peft_init import build_peft_model
from common.reporter import (
    DATA_DIR,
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
from common.sampling import build_sampler
from common.sft import (
    IGNORE_INDEX,
    encode_example,
    is_learnable,
    mix_count,
    mix_rows,
    row_options,
    unlearnable_failure,
    unlearnable_message,
)
from torch.utils.data import Dataset as TorchDataset
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    BitsAndBytesConfig,
    DataCollatorForSeq2Seq,
    Trainer,
    TrainingArguments,
)

PRESET_TARGET_MODULES = {
    "attention": ["q_proj", "k_proj", "v_proj", "o_proj"],
    "attention+mlp": [
        "q_proj",
        "k_proj",
        "v_proj",
        "o_proj",
        "gate_proj",
        "up_proj",
        "down_proj",
    ],
    "all-linear": "all-linear",
}


class SftDataset(TorchDataset):
    """Applies the chat template, computes the label mask; filters out unlearnable examples.

    An unlearnable example (whose answer is fully cut at `max_seq_length`) is
    not added to the dataset; the count is kept in `unlearnable`. The logic
    lives in `common.sft` (no torch, backend tests exercise it directly).
    """

    def __init__(
        self,
        rows: list[dict[str, Any]],
        tokenizer: Any,
        *,
        dataset_format: str,
        max_seq_length: int,
        system_prompt: str | None,
        train_on_completions_only: bool,
        chat_template: str | None,
    ) -> None:
        self.tokenizer = tokenizer
        self.options: dict[str, Any] = {
            "dataset_format": dataset_format,
            "max_seq_length": max_seq_length,
            "system_prompt": system_prompt,
            "train_on_completions_only": train_on_completions_only,
            "chat_template": chat_template,
        }
        self.source_count = len(rows)
        self.rows = (
            [row for row in rows if is_learnable(self._build(row))]
            if train_on_completions_only
            else list(rows)
        )
        self.unlearnable = self.source_count - len(self.rows)

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, index: int) -> dict[str, Any]:
        return self._build(self.rows[index])

    def _build(self, row: dict[str, Any]) -> dict[str, Any]:
        return encode_example(self.tokenizer, row, **row_options(row, self.options))


def check_learnable(
    train: SftDataset, evaluation: SftDataset | None, max_seq_length: int, reporter: Any
) -> str | None:
    """Report unlearnable examples; return an error text if they are most of the train split."""
    for name, dataset in (("training", train), ("validation", evaluation)):
        if dataset is not None and dataset.unlearnable:
            reporter.log(
                unlearnable_message(
                    name, dataset.unlearnable, dataset.source_count, max_seq_length
                ),
                level="WARNING",
            )
    return unlearnable_failure(train.unlearnable, train.source_count, max_seq_length)


class PackedSftDataset(TorchDataset):
    """Turns the examples into one stream and splits it into fixed-length blocks.

    The `packing` field was in the config schema, could be toggled in the
    UI, and the script NEVER read it: the same training ran whether it was
    on or off. Users thought they had turned it on for efficiency and read
    the results accordingly.

    The template REJECTS `packing` together with
    `train_on_completions_only`: packing loses document boundaries, and the
    "answer tokens only" mask becomes meaningless. That is why the label is
    the same as the input here.
    """

    def __init__(self, source: SftDataset, block_size: int, eos_token_id: int | None) -> None:
        stream: list[int] = []
        for index in range(len(source)):
            stream.extend(source[index]["input_ids"])
            if eos_token_id is not None:
                stream.append(eos_token_id)
        usable = (len(stream) // block_size) * block_size
        self.blocks = [stream[i : i + block_size] for i in range(0, usable, block_size)]

    def __len__(self) -> int:
        return len(self.blocks)

    def __getitem__(self, index: int) -> dict[str, list[int]]:
        block = self.blocks[index]
        return {
            "input_ids": block,
            "attention_mask": [1] * len(block),
            "labels": list(block),
        }


def build_quantization_config(config: dict[str, Any]) -> BitsAndBytesConfig | None:
    quantization = config.get("quantization", "4bit-nf4")
    compute_dtype = (
        torch.bfloat16
        if config.get("bnb_4bit_compute_dtype", "bfloat16") == "bfloat16"
        else torch.float16
    )
    if quantization == "4bit-nf4":
        return BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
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
        set_seed(int(config.get("seed", 42)), deterministic=bool(config.get("deterministic")))

        base_model = spec["base_model"]
        model_ref = base_model.get("local_path") or base_model.get("hf_id")
        if not model_ref:
            reporter.error("data_error", {"message": "No base model reference."})
            return EXIT_ERROR

        tokenizer = AutoTokenizer.from_pretrained(
            model_ref, token=os.environ.get("HF_TOKEN") or None, trust_remote_code=False
        )
        if config.get("pad_token"):
            tokenizer.pad_token = config["pad_token"]
        if tokenizer.pad_token is None:
            tokenizer.pad_token = tokenizer.eos_token
        if config.get("eos_token"):
            tokenizer.eos_token = config["eos_token"]
        tokenizer.padding_side = config.get("padding_side", "right")

        chat_template = None
        if config.get("chat_template_source") == "custom":
            chat_template = config.get("custom_chat_template")
            # The custom template was used only to render data (S6):
            # generation samples and the saved tokenizer carried the base
            # model's template - the measured sample was not in the trained format.
            tokenizer.chat_template = chat_template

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
                trust_remote_code=False,
            )
            model.config.use_cache = False

            from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training

            if quantization_config is not None:
                model = prepare_model_for_kbit_training(
                    model,
                    use_gradient_checkpointing=bool(config.get("gradient_checkpointing", True)),
                )

            lora_config = LoraConfig(
                r=int(config.get("lora_r", 16)),
                lora_alpha=int(config.get("lora_alpha", 32)),
                lora_dropout=training_backend.lora_dropout(config),
                bias="none",
                task_type="CAUSAL_LM",
                target_modules=target_modules,
                modules_to_save=list(config.get("modules_to_save") or []) or None,
            )
            model = build_peft_model(
                model,
                spec,
                reporter,
                lora_config=lora_config,
                get_peft_model=get_peft_model,
            )
        # Unsloth uses its own fused loss; on the HF path lm_head is computed
        # only on answer tokens (common/chunked_loss.py).
        loss_name = (
            "unsloth"
            if training_backend.active() == training_backend.UNSLOTH
            else chunked_loss.apply(model, reporter)
        )
        trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
        total = sum(p.numel() for p in model.parameters())
        reporter.log(
            f"LoRA parameters: {trainable:,} / {total:,} ({trainable / max(1, total) * 100:.3f}%)"
        )

        reporter.stage("tokenizing")
        splits = load_dataset_rows(spec)
        # Rows are read by the dataset's STORED format (BUG-22):
        # `messages`-format data was trained with empty prompts/answers under
        # the default `instruction` setting.
        dataset_format = resolve_chat_format(spec, config)
        reporter.log(f"Data format: {dataset_format}")
        max_seq_length = int(config.get("max_seq_length", 1024))
        common_kwargs = {
            "tokenizer": tokenizer,
            "dataset_format": dataset_format,
            "max_seq_length": max_seq_length,
            "system_prompt": config.get("system_prompt"),
            "train_on_completions_only": bool(config.get("train_on_completions_only", True)),
            "chat_template": chat_template,
        }
        train_rows = splits["train"]
        mix = spec.get("instruction_mix")
        if mix:
            # Instruction guard: general examples are in their OWN directory (data/mix/).
            general = load_dataset_rows({"dataset": mix}, data_dir=DATA_DIR / str(mix["dir"]))[
                "train"
            ]
            ratio = float(mix["ratio"])
            train_rows, mixed = mix_rows(
                train_rows,
                general,
                ratio=ratio,
                seed=int(config.get("seed", 42)),
                general_format=str(mix["format"]),
            )
            reporter.log(
                f"Instruction guard: mixed in {mixed} general examples (target share "
                f"{ratio * 100:.0f}%, {len(general)} general examples available); "
                f"training set {len(train_rows)} rows."
            )
            wanted = mix_count(len(splits["train"]), ratio, 10**9)
            if mixed < wanted:
                reporter.warning(
                    "instruction_mix_small",
                    {"requested": wanted, "mixed": mixed, "available": len(general)},
                )
        sft_train = SftDataset(train_rows, **common_kwargs)
        sft_eval = (
            SftDataset(splits["validation"], **common_kwargs) if splits.get("validation") else None
        )
        failure = check_learnable(sft_train, sft_eval, max_seq_length, reporter)
        if failure:
            reporter.error("data_error", {"message": failure})
            return EXIT_ERROR
        train_dataset: TorchDataset = sft_train
        eval_dataset: TorchDataset | None = sft_eval if sft_eval and len(sft_eval) else None
        if config.get("packing", False):
            eos_token_id = tokenizer.eos_token_id
            train_dataset = PackedSftDataset(train_dataset, max_seq_length, eos_token_id)
            eval_dataset = (
                PackedSftDataset(eval_dataset, max_seq_length, eos_token_id)
                if eval_dataset is not None
                else None
            )
            reporter.log(f"Packing on: {len(train_dataset)} blocks x {max_seq_length} tokens.")
            if len(train_dataset) == 0:
                reporter.error(
                    "data_error",
                    {
                        "message": (
                            f"With packing on, not even one block was filled: the total "
                            f"token count is below {max_seq_length}. Turn packing off "
                            "or lower max_seq_length."
                        )
                    },
                )
                return EXIT_ERROR
        reporter.log(
            f"train={len(train_dataset)} validation={len(eval_dataset) if eval_dataset else 0} "
            f"test={len(splits.get('test', []))}"
        )
        if len(train_dataset) == 0:
            reporter.error("data_error", {"message": "The training split is empty."})
            return EXIT_ERROR

        resume_checkpoint = prepare_resume(spec, reporter)

        checkpoints_dir = OUTPUT_DIR / "checkpoints"
        checkpoints_dir.mkdir(parents=True, exist_ok=True)

        effective_batch = int(config.get("per_device_batch_size", 1)) * int(
            config.get("gradient_accumulation_steps", 8)
        )
        # Early stopping uses the SAME metric as best-checkpoint
        # tracking; if they diverged, the model we call "best" and the
        # stopping decision would look at different things.
        early_stop_metric = "eval_loss"
        if not early_stop_metric.startswith("eval_"):
            early_stop_metric = f"eval_{early_stop_metric}"
        early_stop.assert_available(config, has_eval_dataset=eval_dataset is not None)
        arguments = TrainingArguments(
            output_dir=str(checkpoints_dir),
            per_device_train_batch_size=int(config.get("per_device_batch_size", 1)),
            per_device_eval_batch_size=int(config.get("per_device_batch_size", 1)),
            gradient_accumulation_steps=int(config.get("gradient_accumulation_steps", 8)),
            num_train_epochs=float(config.get("num_epochs", 3)),
            max_steps=int(config["max_steps"]) if config.get("max_steps") else -1,
            learning_rate=float(config.get("learning_rate", 2e-4)),
            lr_scheduler_type=config.get("lr_scheduler", "cosine"),
            # transformers 5: warmup_ratio was removed; a float in [0, 1) is a ratio.
            warmup_steps=float(config.get("warmup_ratio", 0.03)),
            weight_decay=float(config.get("weight_decay", 0.0)),
            max_grad_norm=float(config.get("max_grad_norm", 1.0)),
            # Unsloth turns on its own gradient checkpointing during LoRA setup.
            gradient_checkpointing=training_backend.trainer_gradient_checkpointing(config),
            gradient_checkpointing_kwargs={"use_reentrant": False},
            bf16=bool(config.get("bf16", True)) and torch.cuda.is_available(),
            # If 0, NO noise is added; transformers expects None.
            neftune_noise_alpha=float(config.get("neftune_noise_alpha") or 0.0) or None,
            optim=config.get("optim", "paged_adamw_8bit"),
            logging_steps=int(config.get("logging_every_n_steps", 5)),
            save_steps=early_stop.aligned_save_steps(config),
            save_total_limit=None,
            **early_stop.evaluation_arguments(config, has_eval_dataset=eval_dataset is not None),
            save_strategy="steps",
            report_to=[],
            seed=int(config.get("seed", 42)),
            # Data is in memory and tokenized: a worker process gives no speed-up
            # and holds ~200 MB host RAM (40 steps: 2.117 -> 1.914 MB, same time).
            dataloader_num_workers=0,
            remove_unused_columns=False,
            **early_stop.training_argument_overrides(config, metric_key=early_stop_metric),
        )

        steps_per_epoch = max(1, len(train_dataset) // max(1, effective_batch))
        total_steps = (
            int(config["max_steps"])
            if config.get("max_steps")
            else int(steps_per_epoch * float(config.get("num_epochs", 3)))
        )

        callback = PlatformCallback(
            reporter,
            artifact_prefix=artifact_prefix,
            total_steps=total_steps,
            metric_key="eval_loss",
            throughput_unit="tokens_per_sec",
            tokens_per_step=effective_batch * max_seq_length,
            sampler=build_sampler(reporter, config, artifact_prefix),
            sample_every_n_steps=int(config.get("sample_every_n_steps", 0)),
        )

        # Instruction-following guard: at eval steps, the same probe as in the
        # session; in 'stop' mode it stops if instruction following falls below the floor.
        guard, guard_callbacks = instruction_guard.setup(
            reporter, config, platform_callback=callback, tokenizer=tokenizer
        )

        trainer = training_backend.loss_only_eval(Trainer)(
            model=model,
            args=arguments,
            train_dataset=train_dataset,
            eval_dataset=eval_dataset,
            data_collator=DataCollatorForSeq2Seq(
                tokenizer, padding=True, label_pad_token_id=IGNORE_INDEX
            ),
            # If not passed to the Trainer, the tokenizer does NOT REACH the
            # callbacks and periodic generation sampling silently never runs.
            # Also the tokenizer is written next to each checkpoint; the
            # checkpoint becomes loadable on its own.
            processing_class=tokenizer,
            callbacks=[callback, *guard_callbacks, *early_stop.callbacks(config)],
        )

        write_versions(
            {
                "model_ref": model_ref,
                "effective_batch_size": effective_batch,
                "loss_implementation": loss_name,
            }
        )
        started = time.time()
        trainer.train(resume_from_checkpoint=resume_checkpoint)

        reporter.stage("saving")
        restored_step = instruction_guard.restore_last_good(trainer, guard, checkpoints_dir)
        final_dir = OUTPUT_DIR / "final"
        trainer.save_model(str(final_dir))
        tokenizer.save_pretrained(str(final_dir))

        # Final evaluation; metrics are written through ONE path,
        # `PlatformCallback.on_log`, and perplexity derived from the loss is added separately.
        metrics: dict[str, Any] = {}
        if eval_dataset and not callback.cancelled:
            metrics = early_stop.final_evaluation(trainer, restored_step=restored_step)
            early_stop.report_perplexity(reporter, trainer, metrics, restored_step=restored_step)
        if restored_step is not None:
            # The state restored from memory gets a checkpoint too: the version
            # and the session open from a checkpoint.
            instruction_guard.persist_restored(
                guard,
                callback,
                checkpoints_dir,
                trainer.model,
                tokenizer,
                step=restored_step,
                metric_value=metrics.get("eval_loss"),
            )
        reporter.log(f"Training finished: {time.time() - started:.1f} s")
        reporter.stage("done")

        if callback.cancelled:
            return EXIT_CANCELLED
        return EXIT_SUCCESS

    except Exception as exc:
        if is_oom_error(exc):
            reporter.error("oom", {"message": str(exc)[:1000]})
            return EXIT_OOM
        reporter.error("runtime", {"message": f"{type(exc).__name__}: {exc}"[:1000]})
        import traceback

        reporter.log(traceback.format_exc(), level="ERROR")
        return EXIT_ERROR
    finally:
        reporter.close()


if __name__ == "__main__":
    sys.exit(main())
