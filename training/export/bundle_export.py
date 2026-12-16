"""Paketli model arsivi: HER sablon icin calisan tek cikti (B13).

Mevcut alti hedefin besi ya bir LoRA adapter'i ya da bir causal LM
gerektiriyordu. Geriye yalnizca Hub'a yayin kaliyordu - yani ic agdaki
bir BERT siniflandiricisini, ViT'i, Whisper'i veya tabular modeli
paketli olarak almanin YOLU YOKTU. On iki sablonun sekizi etkileniyordu.

Agirliklar "hapis" degildi: Dosyalar sekmesinden tek tek indirilebiliyordu
(bir kosuda 12 dosya). Eksik olan, teslim edilebilir TEK bir paketti -
hash'leri, lisansi, metrikleri ve nasil yuklenecegini birlikte tasiyan.

Bu hedef GPU istemez, adapter istemez, mimari istemez: girdi bir
checkpoint dizinidir.
"""

from __future__ import annotations

import json
import zipfile
from typing import Any

from export.common import (
    OUTPUT_DIR,
    fetch_checkpoint,
    human_size,
    is_deliverable,
    log,
    sha256_file,
    tool_versions,
    upload_artifact_file,
    write_license_files,
    write_result,
)

# Gorev tipine gore modelin nasil yuklenecegi. Kullanici paketi acinca
# ne yapacagini bilmeli; "dosyalar burada" demek yetmez.
LOADER_HINT = {
    "text-classification": "AutoModelForSequenceClassification",
    "token-classification": "AutoModelForTokenClassification",
    "image-classification": "AutoModelForImageClassification",
    "audio-classification": "AutoModelForAudioClassification",
    "asr": "AutoModelForSpeechSeq2Seq",
    "embedding": "SentenceTransformer",
    "rerank": "CrossEncoder",
    "llm-sft": "AutoModelForCausalLM",
    "llm-preference": "AutoModelForCausalLM",
    "llm-pretrain": "AutoModelForCausalLM",
}


def loader_for(task_type: str | None) -> str | None:
    return LOADER_HINT.get(str(task_type or ""))


def usage_markdown(spec: dict[str, Any]) -> str:
    version = spec.get("model_version") or {}
    task_type = version.get("task_type")
    loader = loader_for(task_type)
    lines = [
        "",
        "## Kullanim",
        "",
        "Arsivi acin; `model/` dizini dogrudan `from_pretrained` ile yuklenir.",
        "",
    ]
    if loader == "SentenceTransformer":
        lines += [
            "```python",
            "from sentence_transformers import SentenceTransformer",
            'model = SentenceTransformer("model")',
            "```",
        ]
    elif loader == "CrossEncoder":
        lines += [
            "```python",
            "from sentence_transformers import CrossEncoder",
            'model = CrossEncoder("model")',
            "```",
        ]
    elif loader:
        lines += [
            "```python",
            f"from transformers import {loader}, AutoTokenizer",
            f'model = {loader}.from_pretrained("model")',
            'tokenizer = AutoTokenizer.from_pretrained("model")',
            "```",
        ]
    else:
        # Bilinmeyen gorev tipi: uydurma bir yukleyici adi yazmak,
        # hic yazmamaktan kotudur.
        lines += [
            f"> Bu gorev tipi (`{task_type or 'bilinmiyor'}`) icin standart bir",
            "> yukleyici sinifi tanimli degil. `model/config.json` icindeki",
            "> `architectures` alanina bakin.",
        ]
    lines += [
        "",
        "## Icerik",
        "",
        "- `model/` — agirliklar ve konfigurasyon",
        "- `MANIFEST.json` — her dosyanin boyutu ve sha256'si",
        "- `metrics.json` — kosunun nihai metrikleri",
        "- `training_config.json` — egitimi ureten konfigurasyon",
        "- `LICENSE_NOTICE.txt` — taban model lisansi",
        "",
    ]
    return "\n".join(lines)


def run(spec: dict[str, Any]) -> None:
    workspace = OUTPUT_DIR.parent
    staging = workspace / "bundle"
    model_dir = staging / "model"
    model_dir.mkdir(parents=True, exist_ok=True)

    downloaded = fetch_checkpoint(spec, workspace / "input" / "checkpoint")

    # Egitim durumu dosyalari (optimizer.pt, scheduler.pt...) paketten
    # cikarilir: checkpoint'ten devam etmek icin gerekli ama TESLIM
    # EDILEN pakette isleri yok ve agirliklardan buyuk olabilirler.
    copied = 0
    skipped = 0
    for path in sorted(downloaded.rglob("*")):
        if not path.is_file():
            continue
        if not is_deliverable(path.name):
            skipped += 1
            continue
        relative = path.relative_to(downloaded)
        destination = model_dir / relative
        destination.parent.mkdir(parents=True, exist_ok=True)
        destination.write_bytes(path.read_bytes())
        copied += 1
    log(f"Pakete alinan dosya: {copied} (egitim durumu atlandi: {skipped})")

    if copied == 0:
        raise RuntimeError(
            "Checkpoint'te paketlenecek dosya bulunamadi. Agirliklar silinmis "
            "olabilir (saklama politikasi) veya checkpoint bos yazilmis."
        )

    write_license_files(staging, spec)
    (staging / "README.md").write_text(
        (staging / "README.md").read_text(encoding="utf-8") + usage_markdown(spec),
        encoding="utf-8",
    )
    (staging / "metrics.json").write_text(
        json.dumps(spec.get("metrics") or {}, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    (staging / "training_config.json").write_text(
        json.dumps(spec.get("training_config") or {}, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    card = spec.get("model_card")
    if card:
        (staging / "MODEL_CARD.md").write_text(str(card), encoding="utf-8")

    manifest = {
        "model_version": spec.get("model_version"),
        "source_run_id": spec.get("source_run_id"),
        "checkpoint_step": (spec.get("checkpoint") or {}).get("step"),
        "files": [
            {
                "name": p.relative_to(staging).as_posix(),
                "size_bytes": p.stat().st_size,
                "sha256": sha256_file(p),
            }
            for p in sorted(staging.rglob("*"))
            if p.is_file()
        ],
    }
    (staging / "MANIFEST.json").write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8"
    )

    version = spec.get("model_version") or {}
    safe = str(version.get("name", "model")).replace("/", "-").replace(" ", "-")
    archive = OUTPUT_DIR / f"{safe}-v{version.get('version_no', 0)}.zip"
    archive.parent.mkdir(parents=True, exist_ok=True)
    # Agirlik dosyalari zaten sikistirilamaz; DEFLATE onlarda zaman
    # harcayip kazanc saglamaz. Metin dosyalari kucuk. STORED, buyuk
    # modellerde dakikalar kazandirir.
    with zipfile.ZipFile(archive, "w", compression=zipfile.ZIP_STORED, allowZip64=True) as bundle:
        for path in sorted(staging.rglob("*")):
            if path.is_file():
                bundle.write(path, path.relative_to(staging).as_posix())
    log(f"Arsiv olusturuldu: {archive.name} ({human_size(archive.stat().st_size)})")

    artifact = upload_artifact_file(
        archive,
        spec,
        "bundle",
        {"file_count": len(manifest["files"]), "format": "zip"},
    )
    write_result([artifact], tool_versions(), spec)
