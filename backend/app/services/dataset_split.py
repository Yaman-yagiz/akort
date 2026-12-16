"""Deterministik split ve `split_hash` (Bolum 6.5).

Split'ler `DatasetVersion` olusturulurken BIR KEZ hesaplanir ve kaydedilir;
her run'da yeniden hesaplanmaz. Iki run'in karsilastirilabilir olmasi icin
`content_hash` ve `split_hash` esit olmalidir.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from typing import Any

SPLIT_NAMES = ("train", "validation", "test")


@dataclass(slots=True)
class SplitConfig:
    train_ratio: float = 0.8
    validation_ratio: float = 0.1
    test_ratio: float = 0.1
    seed: int = 42
    # Sinif dengesini korumak icin (yalnizca label tasiyan formatlarda).
    stratify_by: str | None = None
    # Ayni gruba ait ornekler (or. ayni konusmaci) ayni split'te kalsin.
    group_by: str | None = None

    def validate(self) -> None:
        total = self.train_ratio + self.validation_ratio + self.test_ratio
        if abs(total - 1.0) > 1e-6:
            raise ValueError("Split oranlarinin toplami 1.0 olmalidir.")
        for name, value in (
            ("train_ratio", self.train_ratio),
            ("validation_ratio", self.validation_ratio),
            ("test_ratio", self.test_ratio),
        ):
            if not 0.0 <= value <= 1.0:
                raise ValueError(f"{name} 0 ile 1 arasinda olmalidir.")
        if self.train_ratio <= 0:
            raise ValueError("train_ratio sifirdan buyuk olmalidir.")

    def to_dict(self) -> dict[str, Any]:
        return {
            "train_ratio": self.train_ratio,
            "validation_ratio": self.validation_ratio,
            "test_ratio": self.test_ratio,
            "seed": self.seed,
            "stratify_by": self.stratify_by,
            "group_by": self.group_by,
        }


def row_key(row: dict[str, Any]) -> str:
    """Satirin icerige dayali kararli anahtari.

    Satir sirasi degisse bile ayni satir ayni anahtari alir; boylece split
    atamalari yeniden uretilebilir.
    """

    payload = {k: v for k, v in row.items() if not k.startswith("__")}
    canonical = json.dumps(payload, sort_keys=True, ensure_ascii=False, separators=(",", ":"))
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def _bucket(key: str, seed: int) -> float:
    """[0,1) araliginda kararli bir sayi uretir."""
    digest = hashlib.sha256(f"{seed}:{key}".encode()).digest()
    return int.from_bytes(digest[:8], "big") / float(1 << 64)


# Dogrulayicinin sema disinda biraktigi ek alanlar bu anahtarda durur
# (bkz. `dataset_validation.attach_metadata`).
META_KEY = "__meta__"


def _has_field(row: dict[str, Any], field: str) -> bool:
    meta = row.get(META_KEY)
    return field in row or (isinstance(meta, dict) and field in meta)


def split_field_value(row: dict[str, Any], field: str, default: Any = "") -> Any:
    """Split alaninin degeri: once sema alani, sonra ek (meta) alanlar."""
    if field in row:
        return row[field]
    meta = row.get(META_KEY)
    if isinstance(meta, dict) and field in meta:
        return meta[field]
    return default


def _field_names(row: dict[str, Any]) -> set[str]:
    names = {k for k in row if not k.startswith("__")}
    meta = row.get(META_KEY)
    if isinstance(meta, dict):
        names.update(meta)
    return names


def assert_split_field_exists(rows: list[dict[str, Any]], field: str | None, option: str) -> None:
    """Split alani veride GERCEKTEN var mi.

    Yoksa `row.get(field, "")` sessizce varsayilana duser ve sonuc
    yanlis olur ama HATASIZ gorunur:

      - hatali `group_by`: her satir ayni bos gruba duser, TUM veri tek
        bolume gider (120 / 0 / 0) ve kullanici bunu fark etmez;
      - hatali `stratify_by`: tabakalama sessizce devre disi kalir,
        bolunme siradan hash bolunmesine doner ve "tabakali" sanilir.

    Bir yazim hatasi, bolunmenin ANLAMINI degistirir; bunun sessiz
    kalmamasi gerekir.
    """
    if not field or not rows:
        return
    if any(_has_field(row, field) for row in rows):
        return
    available = sorted({name for row in rows[:50] for name in _field_names(row)})
    raise ValueError(
        f"'{option}={field}' veride bulunamadi. Mevcut alanlar: {', '.join(available) or 'yok'}"
    )


def assign_splits(
    rows: list[dict[str, Any]], config: SplitConfig
) -> tuple[list[str], dict[str, Any]]:
    """Her satir icin split adini dondurur (satir sirasiyla ayni indekste).

    Atama kararlidir: ayni icerik + ayni seed => ayni split.
    """

    config.validate()
    assert_split_field_exists(rows, config.group_by, "group_by")
    assert_split_field_exists(rows, config.stratify_by, "stratify_by")
    keys = [row_key(row) for row in rows]

    if config.group_by:
        # Ayni grup ayni split'e: grup anahtarinin bucket'i kullanilir.
        group_values = [str(split_field_value(row, config.group_by)) for row in rows]
        buckets = [_bucket(f"group:{g}", config.seed) for g in group_values]
    elif config.stratify_by:
        # Tabakali: her sinif icin ayri sirala, orana gore kes.
        return _assign_stratified(rows, keys, config)
    else:
        buckets = [_bucket(k, config.seed) for k in keys]

    train_cut = config.train_ratio
    val_cut = config.train_ratio + config.validation_ratio
    assignments = [
        "train" if b < train_cut else ("validation" if b < val_cut else "test") for b in buckets
    ]
    return assignments, _summarize(assignments, config)


def _assign_stratified(
    rows: list[dict[str, Any]], keys: list[str], config: SplitConfig
) -> tuple[list[str], dict[str, Any]]:
    assert config.stratify_by is not None
    by_class: dict[str, list[int]] = {}
    for index, row in enumerate(rows):
        label = str(split_field_value(row, config.stratify_by, "__none__"))
        by_class.setdefault(label, []).append(index)

    assignments = ["train"] * len(rows)
    for label, indices in by_class.items():
        ordered = sorted(indices, key=lambda i: _bucket(f"{label}:{keys[i]}", config.seed))
        n = len(ordered)
        n_train = round(n * config.train_ratio)
        n_val = round(n * config.validation_ratio)
        # Kucuk siniflarda en az bir ornek train'de kalsin.
        n_train = max(1, min(n, n_train)) if n else 0
        n_val = max(0, min(n - n_train, n_val))
        for position, index in enumerate(ordered):
            if position < n_train:
                assignments[index] = "train"
            elif position < n_train + n_val:
                assignments[index] = "validation"
            else:
                assignments[index] = "test"
    return assignments, _summarize(assignments, config)


def _summarize(assignments: list[str], config: SplitConfig | None = None) -> dict[str, Any]:
    counts = {name: assignments.count(name) for name in SPLIT_NAMES}
    total = max(1, len(assignments))
    summary: dict[str, Any] = {
        "counts": counts,
        "ratios": {k: round(v / total, 4) for k, v in counts.items()},
        "total": len(assignments),
    }
    # ISTENEN bir bolum BOS kaldiysa bu soylenmeli. `group_by` ile az
    # sayida grup varken tum gruplarin ayni tarafa dusmesi mumkundur ve
    # sonuc "ready" gorunen ama DEGERLENDIRILEMEYEN bir veri setidir.
    # Degerlendirme kosmayinca checkpoint metriksiz kalir, "en iyi"
    # isaretlenmez ve model versiyonu agirliksiz olusur - bu bosluk
    # asagi dogru bir zincir baslatiyor.
    if config is not None:
        istenen = {
            "train": config.train_ratio,
            "validation": config.validation_ratio,
            "test": config.test_ratio,
        }
        summary["empty_requested_splits"] = [
            name for name, ratio in istenen.items() if ratio > 0 and counts[name] == 0
        ]
    return summary


def compute_split_hash(
    rows: list[dict[str, Any]], assignments: list[str], config: SplitConfig
) -> str:
    """Split atamalarinin deterministik hash'i."""
    pairs = sorted((row_key(row), split) for row, split in zip(rows, assignments, strict=True))
    hasher = hashlib.sha256()
    hasher.update(json.dumps(config.to_dict(), sort_keys=True, separators=(",", ":")).encode())
    for key, split in pairs:
        hasher.update(f"{key}:{split}".encode())
    return hasher.hexdigest()


def compute_content_hash(rows: list[dict[str, Any]]) -> str:
    """Veri icerigine dayali, satir sirasindan bagimsiz hash."""
    keys = sorted(row_key(row) for row in rows)
    hasher = hashlib.sha256()
    for key in keys:
        hasher.update(key.encode())
    return hasher.hexdigest()
