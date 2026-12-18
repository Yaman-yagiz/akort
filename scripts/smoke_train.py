#!/usr/bin/env python3
"""Smoke test that REALLY runs the training scripts.

Why it is needed: the `train.py` files pass syntax and lint checks,
but that does not show that they run. The first run of a template
is often its first failure.

For each template this tool sets up a small workspace, downloads a real (but tiny)
model and runs the script for a few steps. The goal is not model quality
but THAT THE PIPELINE WORKS: is the config read, is the data loaded,
is a checkpoint written, is the exit code right.

Usage:
    python scripts/smoke_train.py                 # all
    python scripts/smoke_train.py token-classification tabular-classification
    python scripts/smoke_train.py --keep           # do not delete the workspace
    python scripts/smoke_train.py --backend unsloth llm-sft-lora   # NVIDIA + unsloth
"""

from __future__ import annotations

import json
import os
import random
import shutil
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent.parent
DEMO = ROOT / "scripts" / "demo_data"
TRAINING = ROOT / "training"
# When running inside the training image, pass the image's Python
# (example: SMOKE_TRAINING_PYTHON=python); default is the training env on the host.
_IMAGE_PYTHON = os.environ.get("SMOKE_TRAINING_PYTHON")
PYTHON = (
    shutil.which(_IMAGE_PYTHON) or _IMAGE_PYTHON
    if _IMAGE_PYTHON
    else str(TRAINING / ".venv" / "bin" / "python")
)

# Tiny but REAL models. No quality is expected; the goal is a working pipeline.
TINY_CAUSAL = "hf-internal-testing/tiny-random-LlamaForCausalLM"
# prajjwal1/bert-tiny has no model_type in its config.json: in transformers 5
# AutoTokenizer cannot infer the class (the platform does not import such a repo either).
TINY_BERT = "google/bert_uncased_L-2_H-128_A-2"
TINY_VIT = "WinKawaks/vit-tiny-patch16-224"
TINY_WHISPER = "openai/whisper-tiny"
TINY_AUDIO_CLS = "hf-internal-testing/tiny-random-Wav2Vec2ForSequenceClassification"

# --- Deliberate deviations ---------------------------------------------------
#
# This script shrinks the template defaults: fewer epochs, shorter sequences,
# smaller batches. These are harmless - the same code path runs, only
# faster.
#
# Flipping a BOOLEAN field from its default is different: it CHANGES the code path
# and that path stays untested. In this project it caused real bugs twice:
#
#   - `gradient_checkpointing: False` was set globally; the `use_reentrant` bug
#     in `asr` and `llm-orpo-lora` never showed up. Both
#     templates failed on their first real run with the default setting.
#   - `use_feature_cache: False` was written; `FeatureCache` was never set up and
#     the fixed container path bug only appeared when running through the platform.
#
# So every boolean deviation is written HERE with its reason. An unlisted
# deviation fails the `test_smoke_config_deviations` test.
#
# Key: (template | "*", field name)
BOOLEAN_DEVIATIONS: dict[tuple[str, str], str] = {
    ("*", "bf16"): (
        "No CUDA in CI or on the host path. The training scripts already turn it "
        "off with `torch.cuda.is_available()`; leaving it on here does not change "
        "the behavior, it only produces log noise."
    ),
    ("audio-classification", "spec_augment"): (
        "In a six-step run, time/frequency masking can eat the whole signal "
        "and the loss becomes NaN. The masking ITSELF is not tested here; "
        "what is measured is the data pipeline and the training loop."
    ),
}


BASE_CONFIG: dict[str, Any] = {
    "seed": 42,
    "num_epochs": 1,
    "lr_scheduler": "linear",
    "warmup_ratio": 0.1,
    "weight_decay": 0.0,
    "max_grad_norm": 1.0,
    # `gradient_checkpointing` is NOT SET HERE: each template runs with its own
    # default. It used to be False globally, which made the `use_reentrant` bug
    # in `asr` and `llm-orpo-lora` INVISIBLE.
    "bf16": False,
    "logging_every_n_steps": 1,
    "save_every_n_steps": 5,
    "eval_every_n_steps": 5,
    "deterministic": False,
    "max_steps": 6,
}

LORA = {
    "quantization": "none",
    "bnb_4bit_compute_dtype": "bfloat16",
    "bnb_4bit_use_double_quant": True,
    "optim": "adamw_torch",
    "lora_r": 8,
    "lora_alpha": 16,
    "lora_dropout": 0.05,
    "target_modules_preset": "attention",
    "target_modules": [],
    "modules_to_save": [],
}

CASES: dict[str, dict[str, Any]] = {
    "text-classification": {
        "script": "text_classification/train.py",
        "data": "cyber_logs_classification.jsonl",
        "rows": 120,
        "model": TINY_BERT,
        "config": {
            "max_seq_length": 128,
            "per_device_batch_size": 8,
            "gradient_accumulation_steps": 1,
            "learning_rate": 5e-5,
            "problem_type": "single_label",
            "class_weighting": "balanced",
            "metric_for_best_model": "f1_macro",
            "freeze_encoder_layers": 0,
            "label_smoothing": 0.0,
        },
    },
    "token-classification": {
        "script": "token_classification/train.py",
        "data": "security_ner.jsonl",
        "rows": 120,
        "model": TINY_BERT,
        "config": {
            "max_seq_length": 128,
            "per_device_batch_size": 8,
            "gradient_accumulation_steps": 1,
            "learning_rate": 5e-5,
            "label_scheme": "BIO",
            "label_all_subtokens": False,
            "metric_for_best_model": "f1_micro",
            "class_weighting": "none",
            "ignore_outside_in_metrics": True,
        },
    },
    "cross-encoder-rerank": {
        "script": "cross_encoder_rerank/train.py",
        "data": "security_kb_rerank.jsonl",
        "rows": 90,
        "model": TINY_BERT,
        "config": {
            "max_seq_length": 128,
            "per_device_batch_size": 8,
            "gradient_accumulation_steps": 1,
            "learning_rate": 5e-5,
            "loss": "binary_cross_entropy",
            "margin": 0.1,
            "eval_k_values": [1, 5],
            "negatives_per_query": 4,
            "activation": "sigmoid",
        },
    },
    # --- Audio (Phase 7) ----------------------------------------------------
    # The data is REAL speech (`scripts/generate_demo_audio.py`): Turkish for ASR,
    # English for the alert classifier.
    # No synthetic tone was used: in the `asr-manifest` format the `text` field
    # claims WHAT THE AUDIO SAYS; writing a sentence for a sine wave
    # would be fabricating data.
    "asr-whisper-lora": {
        "script": "asr/train.py",
        "data": "security_asr_manifest.jsonl",
        "rows": 12,
        "model": TINY_WHISPER,
        "assets": "audio",
        "config": {
            **LORA,
            "language": "tr",
            "task": "transcribe",
            "target_sample_rate": 16000,
            "apply_vad_trim": False,
            "max_duration_seconds": 30.0,
            "min_duration_seconds": 0.3,
            "max_label_length": 128,
            "freeze_encoder": False,
            # ON by default. If turned off, `FeatureCache` is never set up and
            # the fixed path bug stays hidden - which is what happened in the first
            # version, and the bug only appeared when running through the platform.
            "use_feature_cache": True,
            "report_normalized_wer": True,
            "turkish_normalization": True,
            "per_device_batch_size": 1,
            "gradient_accumulation_steps": 1,
            "learning_rate": 1e-4,
        },
    },
    "audio-classification": {
        "script": "audio_classification/train.py",
        "data": "security_alert_audio.jsonl",
        "rows": 16,
        "model": TINY_AUDIO_CLS,
        "assets": "audio",
        "config": {
            "target_sample_rate": 16000,
            "max_duration_seconds": 10.0,
            "min_duration_seconds": 0.2,
            "apply_vad_trim": False,
            "use_feature_cache": True,
            "class_weighting": "none",
            "metric_for_best_model": "f1_macro",
            "spec_augment": False,
            "per_device_batch_size": 2,
            "gradient_accumulation_steps": 1,
            "learning_rate": 3e-5,
        },
    },
    "vision-classification": {
        "script": "vision_classification/train.py",
        "data": "ui_screenshots.jsonl",
        "rows": 60,
        "model": TINY_VIT,
        "assets": "screenshots",
        "config": {
            "image_size": 224,
            "problem_type": "single_label",
            "augmentation": "light",
            "random_horizontal_flip": True,
            "random_resized_crop": True,
            "color_jitter": 0.0,
            "mixup_alpha": 0.0,
            "cutmix_alpha": 0.0,
            "class_weighting": "none",
            "metric_for_best_model": "f1_macro",
            "freeze_backbone_layers": 0,
            "label_smoothing": 0.0,
            "per_device_batch_size": 4,
            "gradient_accumulation_steps": 1,
            "learning_rate": 5e-5,
            "dataloader_workers": 0,
        },
    },
    "tabular-classification": {
        "script": "tabular_classification/train.py",
        "data": "network_flows_tabular.jsonl",
        "rows": 400,
        "model": None,
        "config": {
            "algorithm": "lightgbm",
            "seed": 42,
            "n_estimators": 40,
            "learning_rate": 0.1,
            "max_depth": -1,
            "num_leaves": 15,
            "min_child_samples": 5,
            "subsample": 0.9,
            "colsample_bytree": 0.9,
            "reg_lambda": 0.0,
            "early_stopping_rounds": 10,
            "class_weighting": "balanced",
            "categorical_encoding": "native",
            "missing_strategy": "native",
            "metric_for_best_model": "pr_auc",
            "compute_feature_importance": True,
            "compute_permutation_importance": False,
            "retention": {"keep_best_n": 1, "keep_last_n": 2},
        },
        "bare": True,  # does not use the BaseTrainingConfig fields
    },
    "llm-sft-lora": {
        "script": "llm_sft_lora/train.py",
        "expect_dirs": ["output/samples/"],
        "data": "cyber_sft_instruction.jsonl",
        "rows": 40,
        "model": TINY_CAUSAL,
        "config": {
            **LORA,
            "dataset_format": "instruction",
            "max_seq_length": 128,
            "per_device_batch_size": 2,
            "gradient_accumulation_steps": 1,
            "learning_rate": 2e-4,
            "packing": False,
            "train_on_completions_only": True,
            "chat_template_source": "base_model",
            "custom_chat_template": None,
            "system_prompt": None,
            "neftune_noise_alpha": 0.0,
            # Sampling ON: while it was off, the bug where the callback could not
            # find the tokenizer and silently produced no samples stayed hidden.
            "sample_prompts": ["Bu log satirinda hangi saldiri var?"],
            "sample_every_n_steps": 1,
            "sample_max_new_tokens": 8,
            "sample_temperature": 0.7,
            "pad_token": "eos",
            "eos_token": None,
            "padding_side": "right",
        },
    },
    "llm-orpo-lora": {
        "script": "llm_orpo_lora/train.py",
        "data": "soc_preference.jsonl",
        "rows": 40,
        "model": TINY_CAUSAL,
        "config": {
            **LORA,
            "method": "orpo",
            "max_seq_length": 128,
            "beta": 0.1,
            "precompute_ref_log_probs": True,
            "label_smoothing": 0.0,
            "chat_template_source": "base_model",
            "custom_chat_template": None,
            "system_prompt": None,
            "per_device_batch_size": 2,
            "gradient_accumulation_steps": 1,
            "learning_rate": 5e-6,
        },
    },
    # The other two methods of the same script: every method offered in the menu must run.
    # KTO was incompatible with transformers 4.57 on trl==0.13.0 (the menu
    # rejected it); it runs with trl 1.13.0.
    "llm-orpo-lora-dpo": {
        "script": "llm_orpo_lora/train.py",
        "data": "soc_preference.jsonl",
        "rows": 40,
        "model": TINY_CAUSAL,
        "template": "llm-orpo-lora",
        "config": {
            **LORA,
            "method": "dpo",
            "max_seq_length": 128,
            "beta": 0.1,
            "precompute_ref_log_probs": True,
            "label_smoothing": 0.0,
            "chat_template_source": "base_model",
            "custom_chat_template": None,
            "system_prompt": None,
            "per_device_batch_size": 2,
            "gradient_accumulation_steps": 1,
            "learning_rate": 5e-6,
        },
    },
    "llm-orpo-lora-kto": {
        "script": "llm_orpo_lora/train.py",
        "data": "soc_preference.jsonl",
        "rows": 40,
        "model": TINY_CAUSAL,
        "template": "llm-orpo-lora",
        "config": {
            **LORA,
            "method": "kto",
            "max_seq_length": 128,
            "beta": 0.1,
            "precompute_ref_log_probs": True,
            "label_smoothing": 0.0,
            "chat_template_source": "base_model",
            "custom_chat_template": None,
            "system_prompt": None,
            # KTO's KL term looks at the other samples in the batch: > 1 is required.
            "per_device_batch_size": 2,
            "gradient_accumulation_steps": 1,
            "learning_rate": 5e-6,
        },
    },
    "llm-continued-pretrain": {
        "script": "llm_continued_pretrain/train.py",
        "data": "security_corpus_raw_text.jsonl",
        "rows": 60,
        "model": TINY_CAUSAL,
        "config": {
            **LORA,
            "max_seq_length": 128,
            "packing": True,
            "append_eos": True,
            "train_embeddings": False,
            "per_device_batch_size": 2,
            "gradient_accumulation_steps": 1,
            "learning_rate": 1e-4,
        },
    },
    "embedding-finetune": {
        "script": "embedding/train.py",
        "data": "cyber_embedding_triplets.jsonl",
        "rows": 60,
        "model": TINY_BERT,
        "config": {
            "max_seq_length": 128,
            "per_device_batch_size": 8,
            "gradient_accumulation_steps": 1,
            "learning_rate": 2e-5,
            "loss": "multiple_negatives_ranking",
            "triplet_margin": 0.5,
            "pooling": "mean",
            "normalize_embeddings": True,
            "eval_k_values": [1, 5],
        },
    },
}


def build_workspace(root: Path, name: str, case: dict[str, Any]) -> Path:
    workspace = root / name
    for sub in ("data", "output", "logs"):
        (workspace / sub).mkdir(parents=True, exist_ok=True)

    lines = (DEMO / case["data"]).read_text(encoding="utf-8").splitlines()
    rows = lines[: case["rows"]]
    (workspace / "data" / case["data"]).write_text("\n".join(rows) + "\n", encoding="utf-8")

    # The platform computes the split manifest ONCE; it is imitated here.
    indexes = list(range(len(rows)))
    random.Random(42).shuffle(indexes)
    cut = max(1, int(len(rows) * 0.85))
    assignment = {
        index: ("train" if position < cut else "validation")
        for position, index in enumerate(indexes)
    }
    with (workspace / "data" / "_splits.jsonl").open("w", encoding="utf-8") as handle:
        for index in range(len(rows)):
            handle.write(json.dumps({"index": index, "split": assignment[index]}) + "\n")

    if case.get("assets"):
        source = DEMO / str(case["assets"])
        # Image rows carry `image_path`, audio rows carry `audio_path`.
        # The path may be relative with subdirectories (`audio/x.wav`); the SAME
        # relative path is kept at the target, otherwise the training script cannot find the file.
        # Image rows carry `image_path`, audio rows carry `audio_path`.
        # Both are PLAIN file names; the platform also copies media flat
        # under /workspace/data.
        wanted = {
            json.loads(line).get("image_path") or json.loads(line)["audio_path"] for line in rows
        }
        for asset in source.iterdir():
            if asset.is_file() and asset.name in wanted:
                shutil.copy2(asset, workspace / "data" / asset.name)

    config = dict(case["config"]) if case.get("bare") else {**BASE_CONFIG, **case["config"]}
    spec = {
        "run_id": f"smoke-{name}",
        "mlflow_run_id": None,
        "template": case.get("template", name),
        "config": config,
        "dataset": {
            "format": name,
            "files": [{"filename": case["data"], "role": "raw"}],
            "split_manifest": "_splits.jsonl",
        },
        "base_model": {"hf_id": case["model"]} if case["model"] else {},
        "total_steps": config.get("max_steps", 6),
        "resume_from_checkpoint": None,
        # `--backend unsloth`: the LLM scripts run with the Unsloth backend (on an NVIDIA
        # host, with unsloth installed in the training env). Default `hf`.
        "training_backend": BACKEND,
        "output_dir": "/workspace/output",
        "data_dir": "/workspace/data",
        "artifact_bucket": "artifacts",
        "artifact_prefix": f"runs/smoke-{name}",
    }
    (workspace / "config.json").write_text(json.dumps(spec, indent=2), encoding="utf-8")
    return workspace


def run_case(root: Path, name: str, case: dict[str, Any]) -> dict[str, Any]:
    workspace = build_workspace(root, name, case)
    environment = {
        "PATH": os.environ.get("PATH", "/usr/bin:/bin"),
        "HOME": os.environ.get("HOME", str(root)),
        "WORKSPACE": str(workspace),
        "RUN_ID": f"smoke-{name}",
        # Can be shared in container runs so the tiny models download only once.
        "HF_HOME": os.environ.get("SMOKE_HF_HOME") or str(root / "hf"),
        "PYTHONPATH": str(TRAINING),
        "PYTHONUNBUFFERED": "1",
        "TOKENIZERS_PARALLELISM": "false",
        "PYTORCH_ENABLE_MPS_FALLBACK": "1",
        # No S3 and no platform endpoints: Reporter must skip them silently.
    }
    started = time.time()
    result = subprocess.run(
        [PYTHON, "-u", str(TRAINING / case["script"])],
        cwd=str(workspace),
        env=environment,
        capture_output=True,
        text=True,
        timeout=900,
    )
    duration = time.time() - started

    produced = sorted(
        p.relative_to(workspace).as_posix()
        for p in (workspace / "output").rglob("*")
        if p.is_file()
    )
    # Exit code 0 is not enough: the outputs the template turns ON must really be
    # produced. For example, if generation sampling is skipped silently the script still returns 0.
    missing = [
        expected
        for expected in case.get("expect_dirs", [])
        if not any(f.startswith(expected) for f in produced)
    ]
    return {
        "name": name,
        "exit_code": result.returncode,
        "duration": round(duration, 1),
        "files": len(produced),
        "has_final": any(f.startswith("output/final/") for f in produced),
        "has_checkpoint": any("checkpoints/" in f for f in produced),
        "missing": missing,
        "stderr_tail": "\n".join(result.stderr.strip().splitlines()[-25:]),
        "stdout_tail": "\n".join(result.stdout.strip().splitlines()[-25:]),
    }


# Training backend (hf | unsloth); chosen with `--backend`.
BACKEND = "hf"
UNSLOTH_CASES = (
    "llm-sft-lora",
    "llm-orpo-lora",
    "llm-orpo-lora-dpo",
    "llm-orpo-lora-kto",
    "llm-continued-pretrain",
)


def main() -> int:
    global BACKEND
    argv = list(sys.argv[1:])
    if "--backend" in argv:
        position = argv.index("--backend")
        BACKEND = argv[position + 1] if position + 1 < len(argv) else ""
        del argv[position : position + 2]
        if BACKEND not in {"hf", "unsloth"}:
            print("--backend hf | unsloth")
            return 2
    arguments = [a for a in argv if not a.startswith("--")]
    keep = "--keep" in argv
    if BACKEND == "unsloth" and not arguments:
        # Unsloth is a backend only for the LLM LoRA templates.
        arguments = list(UNSLOTH_CASES)
    names = arguments or list(CASES)

    unknown = [n for n in names if n not in CASES]
    if unknown:
        print(f"Unknown template: {', '.join(unknown)}")
        print(f"Choices: {', '.join(CASES)}")
        return 2

    if not Path(PYTHON).is_file():
        print(f"No training environment: {PYTHON}\nSetup: make setup-training-host")
        return 2

    root = Path("/tmp/mtp-smoke")  # noqa: S108 - temporary test area
    root.mkdir(parents=True, exist_ok=True)

    results = []
    for name in names:
        print(f"\n{'=' * 62}\n{name}\n{'=' * 62}", flush=True)
        try:
            outcome = run_case(root, name, CASES[name])
        except subprocess.TimeoutExpired as expired:
            # Keep the partial output: it is the only way to see the stuck step.
            partial = "\n".join(
                (part.decode(errors="replace") if isinstance(part, bytes) else part or "")
                for part in (expired.stdout, expired.stderr)
            )
            outcome = {
                "name": name,
                "exit_code": -1,
                "duration": 900.0,
                "files": 0,
                "has_final": False,
                "has_checkpoint": False,
                "missing": [],
                "stderr_tail": "TIMEOUT\n" + partial[-3000:],
                "stdout_tail": "",
            }
        if outcome["exit_code"] == 0 and outcome["missing"]:
            outcome["exit_code"] = 4
            outcome["stderr_tail"] = (
                f"Expected output not produced: {', '.join(outcome['missing'])}"
            )
        results.append(outcome)
        mark = "PASSED" if outcome["exit_code"] == 0 else "FAILED"
        print(
            f"  -> {mark} (exit={outcome['exit_code']}, {outcome['duration']}s, "
            f"{outcome['files']} files, final={outcome['has_final']})"
        )
        if outcome["exit_code"] != 0:
            print("  --- stderr ---")
            print("  " + outcome["stderr_tail"].replace("\n", "\n  "))
            # The script writes the error to stdout as a Reporter event.
            if outcome.get("stdout_tail"):
                print("  --- stdout ---")
                print("  " + outcome["stdout_tail"].replace("\n", "\n  "))

    print(f"\n{'=' * 62}\nSUMMARY\n{'=' * 62}")
    for outcome in results:
        mark = "OK  " if outcome["exit_code"] == 0 else "FAIL"
        print(
            f"  {mark} {outcome['name']:26} {outcome['duration']:6.1f}s  "
            f"final={'yes' if outcome['has_final'] else 'NO'}"
        )
    failed = [r for r in results if r["exit_code"] != 0]
    print(f"\n{len(results) - len(failed)}/{len(results)} templates ran")

    if not keep:
        shutil.rmtree(root, ignore_errors=True)
        print("Deleted the temporary workspace.")
    else:
        print(f"Workspace kept: {root}")
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
