"""Plain library arm: the LoRA SFT script an AI engineer would write with TRL.

No platform: transformers + peft + trl, the standard path from the TRL docs
(`SFTTrainer`, conversational prompt/completion data, loss only on the
completion). Hyperparameters come from the command line; in the benchmark they are
set exactly to the platform job's resolved configuration.

Output: `--out/adapter` (LoRA) and `--out/metrics.json`.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import torch
from datasets import load_dataset
from peft import LoraConfig
from transformers import AutoModelForCausalLM, AutoTokenizer, set_seed
from trl import SFTConfig, SFTTrainer

TARGETS = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]


def to_prompt_completion(row: dict) -> dict:
    messages = row["messages"]
    return {"prompt": messages[:-1], "completion": messages[-1:]}


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--epochs", type=float, default=1.0)
    parser.add_argument("--lr", type=float, default=2e-4)
    parser.add_argument("--batch", type=int, default=1)
    parser.add_argument("--grad-accum", type=int, default=8)
    parser.add_argument("--max-length", type=int, default=1024)
    parser.add_argument("--lora-r", type=int, default=16)
    parser.add_argument("--lora-alpha", type=int, default=32)
    parser.add_argument("--lora-dropout", type=float, default=0.05)
    parser.add_argument("--warmup", type=float, default=0.03)
    parser.add_argument("--optim", default="adamw_torch")
    parser.add_argument("--eval-steps", type=int, default=50)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--max-steps", type=int, default=-1, help="short run for measurement")
    parser.add_argument("--no-gradient-checkpointing", action="store_true")
    args = parser.parse_args()

    started = time.time()
    set_seed(args.seed)
    tokenizer = AutoTokenizer.from_pretrained(args.model)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    model = AutoModelForCausalLM.from_pretrained(
        args.model, dtype=torch.bfloat16, device_map="cuda"
    )
    data = load_dataset(
        "json",
        data_files={
            "train": str(args.data / "train.jsonl"),
            "validation": str(args.data / "validation.jsonl"),
        },
    ).map(to_prompt_completion, remove_columns=["messages"])

    config = SFTConfig(
        output_dir=str(args.out / "checkpoints"),
        num_train_epochs=args.epochs,
        max_steps=args.max_steps,
        learning_rate=args.lr,
        lr_scheduler_type="cosine",
        warmup_steps=args.warmup,
        per_device_train_batch_size=args.batch,
        per_device_eval_batch_size=args.batch,
        gradient_accumulation_steps=args.grad_accum,
        gradient_checkpointing=not args.no_gradient_checkpointing,
        gradient_checkpointing_kwargs={"use_reentrant": False},
        bf16=True,
        optim=args.optim,
        max_length=args.max_length,
        completion_only_loss=True,
        eval_strategy="steps",
        eval_steps=args.eval_steps,
        save_strategy="no",
        logging_steps=5,
        report_to=[],
        seed=args.seed,
    )
    peft_config = LoraConfig(
        r=args.lora_r,
        lora_alpha=args.lora_alpha,
        lora_dropout=args.lora_dropout,
        target_modules=TARGETS,
        task_type="CAUSAL_LM",
    )
    trainer = SFTTrainer(
        model=model,
        args=config,
        train_dataset=data["train"],
        eval_dataset=data["validation"],
        processing_class=tokenizer,
        peft_config=peft_config,
    )
    setup_seconds = time.time() - started
    torch.cuda.reset_peak_memory_stats()
    result = trainer.train()
    final_eval = trainer.evaluate()
    trainer.save_model(str(args.out / "adapter"))
    tokenizer.save_pretrained(str(args.out / "adapter"))

    tokens = sum(len(row["input_ids"]) for row in trainer.train_dataset) * args.epochs
    metrics = {
        "arm": "pure-trl",
        "setup_seconds": round(setup_seconds, 1),
        "train_runtime": round(result.metrics["train_runtime"], 1),
        "train_loss": round(result.metrics["train_loss"], 4),
        "eval_loss": round(final_eval["eval_loss"], 4),
        "global_steps": result.global_step,
        "train_tokens": int(tokens),
        "tokens_per_second": round(tokens / result.metrics["train_runtime"], 1),
        "peak_gpu_allocated_mb": round(torch.cuda.max_memory_allocated() / 2**20),
        "peak_gpu_reserved_mb": round(torch.cuda.max_memory_reserved() / 2**20),
        "wall_seconds": round(time.time() - started, 1),
        "log_history": trainer.state.log_history,
    }
    (args.out / "metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    print(json.dumps({k: v for k, v in metrics.items() if k != "log_history"}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
