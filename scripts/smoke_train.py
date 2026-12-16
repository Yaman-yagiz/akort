#!/usr/bin/env python3
"""Egitim betiklerini GERCEKTEN calistiran duman testi.

Neden gerekli: `train.py` dosyalari sozdizimi ve lint kontrolunden gecer,
ama bu onlarin calistigini gostermez. Bir sablonun ilk kez calistirilmasi,
cogu zaman ilk kez hata vermesidir.

Bu arac her sablon icin kucuk bir calisma alani kurar, gercek (ama minik)
bir model indirir ve betigi birkac adim kosturur. Amaci model kalitesi
degil, HATTIN CALISMASIDIR: config okunuyor mu, veri yukleniyor mu,
checkpoint yaziliyor mu, cikis kodu dogru mu.

Kullanim:
    python scripts/smoke_train.py                 # hepsi
    python scripts/smoke_train.py token-classification tabular-classification
    python scripts/smoke_train.py --keep           # calisma alanini silme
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
# Egitim imajinin icinde kosarken imajin Python'u verilir
# (ornek: SMOKE_TRAINING_PYTHON=python); varsayilan host'taki egitim ortami.
_IMAGE_PYTHON = os.environ.get("SMOKE_TRAINING_PYTHON")
PYTHON = (
    shutil.which(_IMAGE_PYTHON) or _IMAGE_PYTHON
    if _IMAGE_PYTHON
    else str(TRAINING / ".venv" / "bin" / "python")
)

# Minik ama GERCEK modeller. Kalite beklenmiyor; amac hattin calismasi.
TINY_CAUSAL = "hf-internal-testing/tiny-random-LlamaForCausalLM"
# prajjwal1/bert-tiny'nin config.json'unda model_type yok: transformers 5'te
# AutoTokenizer sinifi cikaramiyor (platform da boyle depoyu ice aktarmaz).
TINY_BERT = "google/bert_uncased_L-2_H-128_A-2"
TINY_VIT = "WinKawaks/vit-tiny-patch16-224"
TINY_WHISPER = "openai/whisper-tiny"
TINY_AUDIO_CLS = "hf-internal-testing/tiny-random-Wav2Vec2ForSequenceClassification"

# --- Bilincli sapmalar -------------------------------------------------------
#
# Bu betik sablon varsayilanlarini kucultur: daha az epoch, daha kisa dizi,
# daha kucuk batch. Bunlar zararsizdir - ayni kod yolu kosar, sadece daha
# hizli.
#
# BOOLEAN bir alani varsayilanindan cevirmek baskadir: kod yolunu DEGISTIRIR
# ve o yol test edilmemis kalir. Bu, projede iki kez gercek hataya yol acti:
#
#   - `gradient_checkpointing: False` global olarak ayarliydi; `asr` ve
#     `llm-orpo-lora` icindeki `use_reentrant` hatasi hic gorunmedi. Iki
#     sablon da varsayilan ayarla ilk gercek kosuda dustu.
#   - `use_feature_cache: False` yazilmisti; `FeatureCache` hic kurulmadi ve
#     sabit konteyner yolu hatasi ancak platform uzerinden kosarken cikti.
#
# Bu yuzden her boolean sapma BURADA gerekcesiyle yazilir. Yazilmamis bir
# sapma `test_smoke_config_deviations` testini dusurur.
#
# Anahtar: (sablon | "*", alan adi)
BOOLEAN_DEVIATIONS: dict[tuple[str, str], str] = {
    ("*", "bf16"): (
        "CI ve host yolunda CUDA yok. Egitim betikleri zaten "
        "`torch.cuda.is_available()` ile kapatiyor; burada acik birakmak "
        "davranisi degistirmez, yalnizca log gurultusu uretir."
    ),
    ("audio-classification", "spec_augment"): (
        "Alti adimlik bir kosuda zaman/frekans maskeleme butun sinyali "
        "yiyebilir ve loss NaN olur. Maskelemenin KENDISI burada test "
        "edilmez; olculen sey veri hatti ve egitim dongusudur."
    ),
}


BASE_CONFIG: dict[str, Any] = {
    "seed": 42,
    "num_epochs": 1,
    "lr_scheduler": "linear",
    "warmup_ratio": 0.1,
    "weight_decay": 0.0,
    "max_grad_norm": 1.0,
    # `gradient_checkpointing` BURADA AYARLANMAZ: her sablon kendi
    # varsayilaniyla kosar. Eskiden global olarak False idi ve `asr` ile
    # `llm-orpo-lora`daki `use_reentrant` hatasini goruNMEZ kiliyordu.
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
    # --- Ses (Faz 7) --------------------------------------------------------
    # Veriler GERCEK Turkce konusmadir (`scripts/generate_demo_audio.py`).
    # Sentetik ton kullanilmadi: `asr-manifest` formatinda `text` alani
    # sesin NE SOYLEDIGINI iddia eder; bir sinus dalgasina cumle yazmak
    # veri uydurmak olurdu.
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
            # Varsayilan ACIK. Kapatilirsa `FeatureCache` hic kurulmaz ve
            # sabit yol hatasi gorulmez - nitekim ilk yazilista boyle oldu
            # ve hata ancak platform uzerinden kosarken ortaya cikti.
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
        "bare": True,  # BaseTrainingConfig alanlarini kullanmaz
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
            # Ornekleme ACIK: kapaliyken, callback'in tokenizer'i
            # bulamayip sessizce hic ornek uretmedigi hata gorunmuyordu.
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
    # Ayni betigin diger iki yontemi: menude sunulan her yontem kosmali.
    # KTO trl==0.13.0'da transformers 4.57 ile uyumsuzdu (menuden
    # reddediliyordu); trl 1.13.0 ile kosar.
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
            # KTO'nun KL terimi batch icindeki diger orneklere bakar: > 1 sart.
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

    # Split manifest'i platformda BIR KEZ hesaplanir; burada taklit edilir.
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
        # Gorsel satirlari `image_path`, ses satirlari `audio_path` tasir.
        # Yol goreli ve alt dizinli olabilir (`audio/x.wav`); hedefte AYNI
        # goreli yol korunur, aksi halde egitim betigi dosyayi bulamaz.
        # Gorsel satirlari `image_path`, ses satirlari `audio_path` tasir.
        # Ikisi de DUZ dosya adidir; platform da medyayi /workspace/data
        # altina duz kopyalar.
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
        # `--backend unsloth`: LLM betikleri Unsloth arka ucuyla kosar (NVIDIA
        # host'ta, egitim ortaminda unsloth kuruluyken). Varsayilan `hf`.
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
        # Konteyner kosularinda minik modeller bir kez insin diye paylasilabilir.
        "HF_HOME": os.environ.get("SMOKE_HF_HOME") or str(root / "hf"),
        "PYTHONPATH": str(TRAINING),
        "PYTHONUNBUFFERED": "1",
        "TOKENIZERS_PARALLELISM": "false",
        "PYTORCH_ENABLE_MPS_FALLBACK": "1",
        # S3 ve platform uclari yok: Reporter bunlari sessizce atlamali.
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
    # Cikis kodu 0 yetmez: sablonun ACIK ettigi ciktilar gercekten uretilmis
    # olmali. Ornegin uretim ornekleme sessizce atlanirsa betik yine 0 doner.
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


# Egitim arka ucu (hf | unsloth); `--backend` ile secilir.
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
        # Unsloth yalnizca LLM LoRA sablonlarinin arka ucudur.
        arguments = list(UNSLOTH_CASES)
    names = arguments or list(CASES)

    unknown = [n for n in names if n not in CASES]
    if unknown:
        print(f"Bilinmeyen sablon: {', '.join(unknown)}")
        print(f"Secenekler: {', '.join(CASES)}")
        return 2

    if not Path(PYTHON).is_file():
        print(f"Egitim ortami yok: {PYTHON}\nKurulum: make setup-training-host")
        return 2

    root = Path("/tmp/mtp-smoke")  # noqa: S108 - gecici test alani
    root.mkdir(parents=True, exist_ok=True)

    results = []
    for name in names:
        print(f"\n{'=' * 62}\n{name}\n{'=' * 62}", flush=True)
        try:
            outcome = run_case(root, name, CASES[name])
        except subprocess.TimeoutExpired as expired:
            # Kismi cikti kaybolmasin: takilan adim ancak boyle gorulur.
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
                "stderr_tail": "ZAMAN ASIMI\n" + partial[-3000:],
                "stdout_tail": "",
            }
        if outcome["exit_code"] == 0 and outcome["missing"]:
            outcome["exit_code"] = 4
            outcome["stderr_tail"] = f"Beklenen cikti uretilmedi: {', '.join(outcome['missing'])}"
        results.append(outcome)
        mark = "GECTI" if outcome["exit_code"] == 0 else "DUSTU"
        print(
            f"  -> {mark} (exit={outcome['exit_code']}, {outcome['duration']}s, "
            f"{outcome['files']} dosya, final={outcome['has_final']})"
        )
        if outcome["exit_code"] != 0:
            print("  --- stderr ---")
            print("  " + outcome["stderr_tail"].replace("\n", "\n  "))
            # Betik hatayi Reporter olayi olarak stdout'a yazar.
            if outcome.get("stdout_tail"):
                print("  --- stdout ---")
                print("  " + outcome["stdout_tail"].replace("\n", "\n  "))

    print(f"\n{'=' * 62}\nOZET\n{'=' * 62}")
    for outcome in results:
        mark = "OK  " if outcome["exit_code"] == 0 else "HATA"
        print(
            f"  {mark} {outcome['name']:26} {outcome['duration']:6.1f}s  "
            f"final={'evet' if outcome['has_final'] else 'HAYIR'}"
        )
    failed = [r for r in results if r["exit_code"] != 0]
    print(f"\n{len(results) - len(failed)}/{len(results)} sablon calisti")

    if not keep:
        shutil.rmtree(root, ignore_errors=True)
        print("Gecici calisma alani silindi.")
    else:
        print(f"Calisma alani korundu: {root}")
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
