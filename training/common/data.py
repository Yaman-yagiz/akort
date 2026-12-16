"""Dataset yukleme ve split uygulama (Bolum 6.3/6.5).

Split'ler platformda BIR KEZ hesaplanir ve `_splits.jsonl` manifest'i olarak
verilir; container onlari yeniden hesaplamaz, yalnizca uygular.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from common.reporter import DATA_DIR

# Satir icermeyen dosya rolleri: platformun split manifest'i ve medya.
NON_DATA_ROLES = frozenset({"manifest", "asset"})


def _split_lines(text: str) -> list[str]:
    """Platformdaki `split_jsonl_lines` ile ayni kural: YALNIZCA satir sonu.

    `str.splitlines()` U+2028 gibi ayiricilarda da boler; dogal metinde
    gecen bu karakterler gecerli bir satiri ikiye bolerdi.
    """
    return text.replace("\r\n", "\n").replace("\r", "\n").split("\n")


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    """Veri dosyasini okur: JSON Lines ya da tek bir JSON dizisi.

    Kodlama `utf-8-sig`: platformun dogrulamasi UTF-8 BOM'u kabul eder;
    egitim de ayni dosyayi okuyabilmelidir. Dogrulama UTF-8 disi dosyayi
    zaten reddeder; burada da kati cozulur (sessizce bozulmaz).
    Satir numaralari platformla aynidir (dizinin N. ogesi = N. satir).
    """
    text = path.read_text(encoding="utf-8-sig")
    stripped = text.lstrip()
    if stripped.startswith("["):
        try:
            array = json.loads(text)
        except ValueError:
            array = None
        if isinstance(array, list):
            rows: list[dict[str, Any]] = []
            for index, item in enumerate(array, start=1):
                if isinstance(item, dict):
                    item["__line__"] = index
                    rows.append(item)
            return rows
    rows = []
    for index, line in enumerate(_split_lines(text), start=1):
        line = line.strip()
        if not line:
            continue
        row = json.loads(line)
        row["__line__"] = index
        rows.append(row)
    return rows


def is_data_file(meta: dict[str, Any]) -> bool:
    """Platformun dogruladigi her satir dosyasi okunur; uzanti belirleyici DEGIL.

    Eskiden yalnizca `.jsonl` okunuyordu: `.json` uzantili bir dosya
    dogrulamada `ready` olup egitimde SESSIZCE atlaniyordu (0 satir).
    """
    return meta.get("role") not in NON_DATA_ROLES


def media_path(relative: str, root: Path | None = None) -> Path:
    """Manifestteki medya yolunun is dizinindeki karsiligi.

    Dogrulama medya dosyasini yolun SON parcasiyla eslestirir
    (`gorseller/0001.png` -> yuklenmis `0001.png`) ve runner varliklari
    `data/` altina duz indirir. Once yazilan goreli yol denenir, yoksa
    dosya adi. Eskiden gorsel egitimi yalnizca goreli yolu aciyordu: alt
    klasorlu her manifest dogrulamadan gecip egitimde FileNotFoundError ile
    dusuyordu (canli, 2026-10-09; kilavuzun kendi ornegi `gorseller/...`).
    """
    base = root if root is not None else DATA_DIR
    candidate = base / relative
    if candidate.exists():
        return candidate
    return base / Path(relative).name


def load_dataset_rows(
    config: dict[str, Any], *, data_dir: Path | None = None
) -> dict[str, list[dict[str, Any]]]:
    """Platform split manifest'ini uygulayarak train/validation/test dondurur.

    `data_dir`: varsayilan veri dizini yerine (or. talimat koruma karisimi
    `data/mix/` altinda).
    """
    base = data_dir or DATA_DIR
    dataset_meta = config.get("dataset") or {}
    files = dataset_meta.get("files") or []

    data_files = [f for f in files if is_data_file(f)]
    rows: list[dict[str, Any]] = []
    for meta in data_files:
        path = base / meta["filename"]
        if path.exists():
            rows.extend(read_jsonl(path))

    manifest_path = base / str(dataset_meta.get("split_manifest", "_splits.jsonl"))
    splits: dict[str, list[dict[str, Any]]] = {
        "train": [],
        "validation": [],
        "test": [],
    }

    if manifest_path.exists():
        assignments = {}
        with manifest_path.open(encoding="utf-8-sig") as handle:
            for line in handle:
                if not line.strip():
                    continue
                entry = json.loads(line)
                assignments[int(entry["index"])] = entry["split"]
        for index, row in enumerate(rows):
            splits.setdefault(assignments.get(index, "train"), []).append(row)
    else:
        # Manifest yoksa dosya rollerine gore ayir.
        for meta in data_files:
            role = meta.get("role", "train")
            target = role if role in splits else "train"
            path = base / meta["filename"]
            if path.exists():
                splits[target].extend(read_jsonl(path))
        if not any(splits.values()):
            splits["train"] = rows

    return splits


# Sohbet mesajina cevrilebilen formatlar. Bunun disindaki bir format
# eskiden SESSIZCE bos liste uretiyor ve `apply_chat_template([])`
# IndexError ile duruyordu (hem SFT egitiminde hem degerlendirmede).
CHAT_FORMATS = frozenset({"instruction", "messages", "sharegpt"})


def resolve_chat_format(spec: dict[str, Any], config: dict[str, Any]) -> str:
    """Satirlarin okunacagi sohbet formati: veri setinin KAYITLI formati.

    Format veri seti dogrulanirken bir kez belirlenir ve `config.json`
    icinde `dataset.format` olarak gelir; tek dogru kaynak odur. Eskiden
    betik `config.dataset_format`i (varsayilan `instruction`) kullaniyordu:
    `messages` bicimli bir veri seti bos istem/yanitlarla egitiliyordu
    (BUG-training-22). Platform artik konfigurasyonu veri setine gore
    dolduruyor; iki deger yine de ayrisirsa egitim SESSIZCE birini secmez,
    durur.
    """
    registered = str((spec.get("dataset") or {}).get("format") or "")
    configured = config.get("dataset_format")
    if registered in CHAT_FORMATS:
        if configured and configured != registered:
            raise ValueError(
                f"Veri seti '{registered}' formatinda kayitli, konfigurasyon "
                f"'{configured}' diyor. Satirlar yanlis okunurdu; "
                f"dataset_format='{registered}' secin."
            )
        return registered
    if configured in CHAT_FORMATS:
        # Kayitli format bilinmiyor (or. elle kurulmus calisma alani).
        return str(configured)
    raise ValueError(
        f"Sohbet formati belirlenemedi (veri seti: '{registered or '-'}', "
        f"konfigurasyon: '{configured or '-'}'). Gecerli: {', '.join(sorted(CHAT_FORMATS))}."
    )


def build_messages(
    row: dict[str, Any], dataset_format: str, system_prompt: str | None
) -> list[dict[str, str]]:
    """Platformdaki `app.services.tokenization.build_messages` ile ayni mantik."""
    if dataset_format not in CHAT_FORMATS:
        raise ValueError(
            f"'{dataset_format}' formati sohbet mesajina cevrilemez. "
            f"Cevrilebilenler: {', '.join(sorted(CHAT_FORMATS))}."
        )
    messages: list[dict[str, str]] = []
    if dataset_format == "instruction":
        # Satirin kendi sistem istemi (`system` alani) once gelir: messages
        # formatinda da satirdaki system mesaji sablondakinin onundedir.
        # Eskiden yok sayiliyordu; ice aktarmada eslenebilen alan egitime
        # hic ulasmiyordu.
        system = str(row.get("system") or "").strip() or system_prompt
        if system:
            messages.append({"role": "system", "content": system})
        content = str(row.get("instruction", "")).strip()
        extra = row.get("input")
        if extra:
            content = f"{content}\n\n{str(extra).strip()}"
        messages.append({"role": "user", "content": content})
        messages.append({"role": "assistant", "content": str(row.get("output", "")).strip()})
        return messages

    raw = row.get("messages") or row.get("conversations") or []
    mapping = {
        "human": "user",
        "gpt": "assistant",
        "system": "system",
        "tool": "tool",
        "function": "tool",
    }
    for item in raw:
        if "role" in item:
            messages.append({"role": str(item["role"]), "content": str(item.get("content", ""))})
        else:
            messages.append(
                {
                    "role": mapping.get(str(item.get("from")), "user"),
                    "content": str(item.get("value", "")),
                }
            )
    if system_prompt and not any(m["role"] == "system" for m in messages):
        messages.insert(0, {"role": "system", "content": system_prompt})
    return messages
