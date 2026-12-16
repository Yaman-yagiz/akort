"""GGUF ve Ollama Modelfile export'lari (Bolum 9.1).

llama.cpp `convert_hf_to_gguf.py` + `llama-quantize` kullanilir. Her
quantization AYRI bir artifact olarak kaydedilir.

Kaynak iki turludur: egitilmis bir versiyon (adapter taban modelle CPU'da
birlestirilir) ya da katalogdaki bir taban model (egitimsiz; Hub'dan indirilir).
Istege bagli iki adim:

- imatrix: kalibrasyon metninden onem matrisi (Q8_0 uzerinde hesaplanir);
  dusuk bitli turleri iyilestirir, IQ1/IQ2 turleri onsuz uretilemez.
- degerlendirme: her tur, ayni metinde referansa (BF16/F16) karsi KLD,
  perplexity ve ayni token orani ile olculur (gguf_quality).

Disk: her tur uretilir, olculur, yuklenir ve yerel kopyasi hemen silinir; 9B'lik
bir modelin tam serisi (~100 GB) calisma alaninda birikmez.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

sys.path.insert(0, "/app")

from common.reporter import OUTPUT_DIR, WORKSPACE

from export.common import (
    human_size,
    llama_cpp_commit,
    log,
    tool_versions,
    upload_artifact_file,
    write_license_files,
    write_result,
)
from export.gguf_quality import (
    imatrix_command,
    kld_command,
    parse_final_ppl,
    parse_kld,
    quality_report,
    reference_command,
)

LLAMA_CPP = Path(os.environ.get("LLAMA_CPP_DIR", "/opt/llama.cpp"))
QUANTIZE_BIN = Path(os.environ.get("LLAMA_QUANTIZE", "/opt/llama.cpp/build/bin/llama-quantize"))


def _llama_tool(name: str, variable: str) -> Path:
    """llama.cpp araci: ortamda verilmemisse `llama-quantize` ile ayni dizinde aranir.

    Konteynerde imaj hepsini verir; Mac'te (local-process) yalnizca
    LLAMA_QUANTIZE bildirilir ve Homebrew araclari ayni `bin` dizinine kurar.
    """
    value = os.environ.get(variable)
    return Path(value) if value else QUANTIZE_BIN.with_name(name)


IMATRIX_BIN = _llama_tool("llama-imatrix", "LLAMA_IMATRIX")
PERPLEXITY_BIN = _llama_tool("llama-perplexity", "LLAMA_PERPLEXITY")
INPUT_DIR = WORKSPACE / "input"
# Taban modelden indirilenler: agirlik, yapilandirma, tokenizer ve lisans/bildirim
# dosyalari. Ozel kod (*.py) indirilmez: donusturucu mimariyi kendisi tanir.
SNAPSHOT_PATTERNS = [
    "*.json",
    "*.safetensors",
    "tokenizer*",
    "*.model",
    "*.tiktoken",
    "*.jinja",
    "*.txt",
    "*.md",
    "LICENSE*",
    "NOTICE*",
    "TRADEMARK*",
]
# Yayinda agirliklarla birlikte gitmesi gereken dosyalar (lisans, bildirim, ek kosullar).
LICENSE_PATTERNS = (
    "LICENSE*",
    "NOTICE*",
    "TRADEMARK*",
    "*ADDITIONAL_TERMS*",
    "*prohibited_use*",
    "USE_POLICY*",
)


def _run(command: list[str]) -> str:
    """Komutu calistirir; ciktiyi CANLI yazar ve birlesik ciktiyi dondurur.

    9B'lik bir modelde imatrix ve olcum adimlari saatler surer; cikti adim bitene
    kadar tutulsaydi is kaydinda o sure boyunca hicbir ilerleme gorunmezdi.
    Olcum degerleri (gguf_quality) donen metinden okunur.
    """
    log(" ".join(command))
    lines: list[str] = []
    with subprocess.Popen(
        command,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        errors="replace",
        bufsize=1,
    ) as process:
        assert process.stdout is not None
        for line in process.stdout:
            lines.append(line)
            print(line, end="", flush=True)
        returncode = process.wait()
    if returncode != 0:
        print("".join(lines[-60:]), file=sys.stderr, flush=True)
        raise RuntimeError(f"Komut basarisiz (exit {returncode}): {command[0]}")
    return "".join(lines)


def _threads() -> int:
    return int(os.environ.get("LLAMA_THREADS") or os.cpu_count() or 4)


def _base_model_dir(spec: dict[str, Any]) -> Path:
    """Egitimsiz donusum: taban modelin HF klasoru (yerel ya da Hub'dan indirilen)."""
    base_model = spec["base_model"]
    if base_model.get("local_path"):
        path = Path(base_model["local_path"])
        if not (path / "config.json").is_file():
            raise RuntimeError(f"Yerel model klasorunde config.json yok: {path}")
        return path
    from huggingface_hub import snapshot_download

    log(f"Taban model indiriliyor: {base_model['hf_id']}")
    started = time.time()
    path = Path(
        snapshot_download(
            repo_id=base_model["hf_id"],
            token=os.environ.get("HF_TOKEN") or None,
            allow_patterns=SNAPSHOT_PATTERNS,
        )
    )
    log(f"Indirildi: {path} ({time.time() - started:.0f} sn)")
    return path


def _license_artifacts(source_dir: Path, spec: dict[str, Any]) -> list[dict[str, Any]]:
    """Taban modelin lisans ve bildirim dosyalari ayri artifact olarak saklanir."""
    seen: set[str] = set()
    artifacts: list[dict[str, Any]] = []
    for pattern in LICENSE_PATTERNS:
        for path in sorted(source_dir.glob(pattern)):
            if path.is_file() and path.name not in seen:
                seen.add(path.name)
                artifacts.append(upload_artifact_file(path, spec, "license", {}))
    return artifacts


def _display_name(spec: dict[str, Any], prefix: str) -> str:
    """GGUF'taki model adi: onek verildiyse o; egitilmis versiyonda `<model>-v<n>`."""
    config = spec.get("config") or {}
    version = spec.get("model_version") or {}
    if config.get("file_prefix") or spec.get("source") == "base_model" or not version.get("name"):
        return prefix
    return f"{version['name']}-v{version.get('version_no', '')}".rstrip("-v")


def _gguf_metadata(spec: dict[str, Any], prefix: str) -> dict[str, Any]:
    """GGUF'un `general.*` alanlari (llama.cpp `--metadata` gecersiz kilma dosyasi).

    Donusturucu adi model klasorunden turetir: Hub anlik goruntusunde klasor adi
    commit kimligidir ve `general.name` olarak `80a1afcd...` yaziliyordu; LM
    Studio ve Ollama modeli bu adla gosterir. Egitilmis versiyonda klasor
    `merged`'dir.
    """
    metadata: dict[str, Any] = {
        "general.name": prefix,
        "general.basename": prefix,
        "general.finetune": "",
        "general.quantized_by": "Akort",
    }
    # Donusturulen depo `general.source.*`tir; `general.base_model.*` ise modelin
    # kendi turedigi modeller (donusturucu model kartindan okur, burada degismez).
    hf_id = str((spec.get("base_model") or {}).get("hf_id") or "")
    if spec.get("source") == "base_model" and "/" in hf_id:
        metadata["general.source.repo_url"] = f"https://huggingface.co/{hf_id}"
    return metadata


def _text_input(spec: dict[str, Any], section: str) -> Path:
    """Isci (export_runner) metni konteyner baslamadan calisma alanina yazar."""
    staged = (spec.get("inputs") or {}).get(section) or {}
    path = INPUT_DIR / str(staged.get("file") or f"{section}.txt")
    if not path.is_file():
        raise RuntimeError(f"'{section}' metni calisma alaninda yok: {path}")
    return path


def _merged_model_dir(spec: dict[str, Any]) -> Path:
    """GGUF, birlestirilmis HF modeline ihtiyac duyar.

    Bu image adapter'i kendisi birlestirir (CPU uzerinde, float16).
    """
    import torch
    from common.device import dtype_kwarg  # torch ister: yalnizca birlestirmede yuklenir
    from peft import PeftModel
    from transformers import AutoModelForCausalLM, AutoTokenizer

    from export.common import fetch_checkpoint

    base_model = spec["base_model"]
    base_ref = base_model.get("local_path") or base_model.get("hf_id")
    adapter_dir = fetch_checkpoint(spec, OUTPUT_DIR / "checkpoint")

    log(f"Taban model CPU'da yukleniyor: {base_ref}")
    model = AutoModelForCausalLM.from_pretrained(
        base_ref,
        **dtype_kwarg(torch.float16),
        device_map="cpu",
        token=os.environ.get("HF_TOKEN") or None,
    )
    model = PeftModel.from_pretrained(model, str(adapter_dir))
    model = model.merge_and_unload()

    merged = OUTPUT_DIR / "merged"
    merged.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(str(merged), safe_serialization=True)
    AutoTokenizer.from_pretrained(
        base_ref, token=os.environ.get("HF_TOKEN") or None
    ).save_pretrained(str(merged))
    return merged


def _write_modelfile(spec: dict[str, Any], gguf_name: str) -> Path:
    config = spec.get("config") or {}
    lines = [
        f"FROM ./{gguf_name}",
        f"PARAMETER temperature {config.get('temperature', 0.7)}",
    ]
    if config.get("system_prompt"):
        lines.append(f'SYSTEM """{config["system_prompt"]}"""')
    base_model = spec.get("base_model") or {}
    lines.append(
        f"# Base model: {base_model.get('hf_id') or base_model.get('local_path')} "
        f"({base_model.get('license') or 'lisans belirtilmemis'})"
    )
    path = OUTPUT_DIR / "Modelfile"
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path


def run(spec: dict[str, Any]) -> None:
    config = spec.get("config") or {}
    quantizations = list(config.get("quantizations") or ["Q4_K_M"])
    from_base = spec.get("source") == "base_model"
    reference_type = str(config.get("outtype") or ("bf16" if from_base else "f16")).upper()
    prefix = str(config.get("file_prefix") or "model")
    display_name = _display_name(spec, prefix)
    threads = _threads()

    artifacts: list[dict[str, Any]] = []
    source_info: dict[str, Any] | None = None
    if from_base:
        source_dir = _base_model_dir(spec)
        artifacts += _license_artifacts(source_dir, spec)
        base_model = spec.get("base_model") or {}
        # Hub anlik goruntusunun dizin adi commit'tir (`.../snapshots/<sha>`).
        source_info = {
            "hf_id": base_model.get("hf_id"),
            "revision": source_dir.name if not base_model.get("local_path") else None,
        }
    else:
        source_dir = _merged_model_dir(spec)
        write_license_files(source_dir, spec)

    gguf_dir = OUTPUT_DIR / "gguf"
    gguf_dir.mkdir(parents=True, exist_ok=True)
    reference = gguf_dir / f"{prefix}-{reference_type}.gguf"

    started = time.time()
    metadata = gguf_dir / "metadata.json"
    metadata.write_text(json.dumps(_gguf_metadata(spec, display_name)), encoding="utf-8")
    _run(
        [
            sys.executable,
            str(LLAMA_CPP / "convert_hf_to_gguf.py"),
            str(source_dir),
            "--outfile",
            str(reference),
            "--outtype",
            reference_type.lower(),
            "--model-name",
            display_name,
            "--metadata",
            str(metadata),
        ]
    )
    log(
        f"{reference_type} GGUF uretildi: {human_size(reference.stat().st_size)} "
        f"({time.time() - started:.1f} sn)"
    )

    def quantize(quantization: str, imatrix: Path | None) -> Path:
        target = gguf_dir / f"{prefix}-{quantization}.gguf"
        command = [str(QUANTIZE_BIN)]
        if imatrix is not None:
            command += ["--imatrix", str(imatrix)]
        command += [str(reference), str(target), quantization, str(threads)]
        quant_started = time.time()
        _run(command)
        log(
            f"{quantization} uretildi: {human_size(target.stat().st_size)} "
            f"({time.time() - quant_started:.1f} sn)"
        )
        return target

    # --- imatrix (Q8_0 uzerinde) --------------------------------------------
    imatrix_cfg = config.get("imatrix")
    imatrix_file: Path | None = None
    imatrix_info: dict[str, Any] | None = None
    q8_path: Path | None = None
    if imatrix_cfg:
        q8_path = quantize("Q8_0", None)
        imatrix_file = gguf_dir / f"{prefix}.imatrix.gguf"
        imatrix_started = time.time()
        _run(
            imatrix_command(
                IMATRIX_BIN,
                q8_path,
                _text_input(spec, "imatrix"),
                imatrix_file,
                chunks=int(imatrix_cfg["chunks"]),
                context=int(imatrix_cfg["context"]),
                threads=threads,
            )
        )
        imatrix_info = {
            **((spec.get("inputs") or {}).get("imatrix") or {}),
            "chunks": int(imatrix_cfg["chunks"]),
            "context": int(imatrix_cfg["context"]),
            "computed_on": "Q8_0",
            "seconds": round(time.time() - imatrix_started, 1),
        }
        artifacts.append(upload_artifact_file(imatrix_file, spec, "imatrix", {}))

    # --- referans olasiliklari ---------------------------------------------
    eval_cfg = config.get("evaluation")
    logits: Path | None = None
    reference_info: dict[str, Any] = {"type": reference_type}
    evaluation_info: dict[str, Any] | None = None
    if eval_cfg:
        logits = gguf_dir / "reference-logits.bin"
        eval_started = time.time()
        output = _run(
            reference_command(
                PERPLEXITY_BIN,
                reference,
                _text_input(spec, "evaluation"),
                logits,
                chunks=int(eval_cfg["chunks"]),
                context=int(eval_cfg["context"]),
                threads=threads,
            )
        )
        reference_info["ppl"] = parse_final_ppl(output)
        evaluation_info = {
            **((spec.get("inputs") or {}).get("evaluation") or {}),
            "chunks": int(eval_cfg["chunks"]),
            "context": int(eval_cfg["context"]),
            "reference_seconds": round(time.time() - eval_started, 1),
        }

    # --- turler: uret, olc, yukle, sil --------------------------------------
    rows: dict[str, dict[str, Any]] = {}
    for quantization in quantizations:
        if quantization == reference_type:
            path = reference
        elif quantization == "Q8_0" and q8_path is not None:
            path = q8_path
        else:
            path = quantize(quantization, imatrix_file)
        row: dict[str, Any] = {"size_bytes": path.stat().st_size}
        if logits is not None and path != reference and eval_cfg:
            row.update(
                parse_kld(
                    _run(
                        kld_command(
                            PERPLEXITY_BIN,
                            path,
                            logits,
                            chunks=int(eval_cfg["chunks"]),
                            context=int(eval_cfg["context"]),
                            threads=threads,
                        )
                    )
                )
            )
        rows[quantization] = row
        artifacts.append(upload_artifact_file(path, spec, "gguf", {"quantization": quantization}))
        if path != reference:
            path.unlink(missing_ok=True)
            if path == q8_path:
                q8_path = None
    for leftover in (q8_path, logits, reference):
        if leftover is not None:
            leftover.unlink(missing_ok=True)

    quality: dict[str, Any] = {}
    if imatrix_info or evaluation_info:
        quality = quality_report(
            reference=reference_info,
            rows=rows,
            evaluation=evaluation_info,
            imatrix=imatrix_info,
        )
        if source_info:
            quality["source"] = source_info
        report = gguf_dir / f"{prefix}.quality.json"
        report.write_text(json.dumps(quality, indent=2, ensure_ascii=False), encoding="utf-8")
        artifacts.append(upload_artifact_file(report, spec, "quality-report", {}))

    if spec["target"] == "ollama-modelfile":
        ggufs = [a for a in artifacts if a.get("type") == "gguf"]
        primary = next((a for a in ggufs if a.get("quantization") != reference_type), ggufs[0])
        modelfile = _write_modelfile(spec, Path(primary["s3_key"]).name)
        artifacts.append(
            upload_artifact_file(modelfile, spec, "modelfile", {"gguf": primary["name"]})
        )

    write_result(
        artifacts,
        tool_versions({"llama_cpp_commit": llama_cpp_commit()}),
        spec,
        {"quality": quality},
    )
