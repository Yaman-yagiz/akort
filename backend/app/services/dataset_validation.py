"""Veri seti format dogrulayicilari (Bolum 6.3).

Dogrulama YUKLEME ANINDA yapilir, egitim baslarken degil. Her sablonun
kabul ettigi format acikca bildirilir ve ayri bir validator'i vardir.
"""

from __future__ import annotations

import itertools
import json
import math
from collections import Counter
from dataclasses import dataclass, field
from typing import Any

from app.models.enums import DatasetFormat

MAX_REPORTED_ERRORS = 100
MIN_TEXT_LENGTH = 3
VALID_MESSAGE_ROLES = {"system", "user", "assistant", "tool"}
VALID_SHAREGPT_ROLES = {"system", "human", "gpt", "user", "assistant", "tool", "function"}


@dataclass(slots=True)
class RowError:
    line: int
    code: str
    message: str

    def to_dict(self) -> dict[str, Any]:
        return {"line": self.line, "code": self.code, "message": self.message}


@dataclass(slots=True)
class ValidationReport:
    format: str
    row_count: int = 0
    valid_row_count: int = 0
    errors: list[RowError] = field(default_factory=list)
    warnings: list[dict[str, Any]] = field(default_factory=list)
    stats: dict[str, Any] = field(default_factory=dict)
    rows: list[dict[str, Any]] = field(default_factory=list)
    # Dosyanin fiziksel bicimi: "jsonl" ya da "json-array". Hat, JSON
    # dizisini tek bicime (JSON Lines) normalize etmek icin buna bakar.
    layout: str = "jsonl"
    # Dosya UTF-8 BOM ile basliyordu (kabul edilir, hat onu kaldirir).
    had_bom: bool = False

    @property
    def is_valid(self) -> bool:
        return not self.errors and self.valid_row_count > 0

    def add_error(self, line: int, code: str, message: str) -> None:
        if len(self.errors) < MAX_REPORTED_ERRORS:
            self.errors.append(RowError(line, code, message))

    def to_dict(self) -> dict[str, Any]:
        return {
            "format": self.format,
            "row_count": self.row_count,
            "valid_row_count": self.valid_row_count,
            "errors": [e.to_dict() for e in self.errors],
            "warnings": self.warnings,
            "stats": self.stats,
            "truncated_errors": len(self.errors) >= MAX_REPORTED_ERRORS,
        }


def split_jsonl_lines(text: str) -> list[str]:
    """JSONL'i YALNIZCA satir besleme karakterinden boler.

    `str.splitlines()` kullanilamaz: o, U+0085 (NEL), U+2028 ve U+2029 gibi
    Unicode ayiricilari da satir sonu sayar. Bu karakterler dogal metinde
    gecer (ornegin IMDB yorumlarinda U+0085 var) ve `json.dumps(...,
    ensure_ascii=False)` onlari HAM birakir - yani gecerli bir JSONL
    dosyasinin tek bir satiri ikiye bolunur ve "Unterminated string"
    hatasi verir. JSONL sozlesmesi satirlari `\n` ile ayirir.
    """
    return text.replace("\r\n", "\n").replace("\r", "\n").split("\n")


UTF8_BOM = b"\xef\xbb\xbf"

# Turkceye ozgu harfler (s, g, i cedilla/breve/noktasiz). UTF-8 olarak
# cozulemeyen bir dosya cp1254 ile cozulup bunlari iceriyorsa buyuk
# olasilikla Windows-1254 kodludur.
_TURKISH_LETTERS = frozenset(chr(code) for code in (0x15F, 0x15E, 0x11F, 0x11E, 0x131, 0x130))


@dataclass(slots=True)
class ParsedContent:
    """Ham dosyanin cozulmus hali (henuz formata gore dogrulanmamis)."""

    rows: list[dict[str, Any]]
    errors: list[RowError]
    layout: str = "jsonl"
    had_bom: bool = False


def _encoding_hint(raw: bytes) -> str:
    try:
        guess = raw.decode("cp1254")
    except UnicodeDecodeError:
        return "Dosya baska bir kodlamayla (or. UTF-16) kaydedilmis gorunuyor."
    if _TURKISH_LETTERS & set(guess):
        return "Dosya buyuk olasilikla Windows-1254 (Turkce) kodlamasiyla kaydedilmis."
    return "Dosya UTF-8 disi bir kodlamayla (or. Windows-1252/Latin-1) kaydedilmis gorunuyor."


def decode_content(content: bytes) -> tuple[str | None, bool, RowError | None]:
    """Icerigi KATI UTF-8 ile cozer: (metin, bom_vardi, hata).

    Eskiden `errors="replace"` kullaniliyordu: cp1254 kodlu bir dosyada
    Turkce etiket sessizce U+FFFD'li bir dizeye donusuyor, veri seti
    `ready` gorunuyor ve egitim ayni dosyayi kati UTF-8 ile acarken
    ORTASINDA UnicodeDecodeError ile dusuyordu. Dogrulamanin kabul
    ettigini egitim de okuyabilmeli; bu yuzden burada da kati cozulur ve
    hata SATIR numarasiyla soylenir.

    UTF-8 BOM kabul edilir (Windows araclari yazar); egitim de `utf-8-sig`
    ile okur ve hat dosyayi BOM'suz bicime normalize eder.
    """
    had_bom = content.startswith(UTF8_BOM)
    raw = content[len(UTF8_BOM) :] if had_bom else content
    try:
        return raw.decode("utf-8"), had_bom, None
    except UnicodeDecodeError as exc:
        line = raw[: exc.start].count(b"\n") + 1
        byte = raw[exc.start] if exc.start < len(raw) else 0
        return (
            None,
            had_bom,
            RowError(
                line,
                "invalid_encoding",
                (
                    f"Dosya UTF-8 kodlamasinda degil (encoding): satir {line}'de gecersiz "
                    f"bayt 0x{byte:02x}. {_encoding_hint(raw)} Dosyayi UTF-8 olarak "
                    "kaydedip yeniden yukleyin (Excel: 'CSV UTF-8', Not Defteri: 'UTF-8')."
                ),
            ),
        )


def _loads(text: str) -> tuple[Any, RowError | None]:
    """Tek bir JSON degeri cozer: (deger, hata). Hata varsa deger None'dir."""
    try:
        return json.loads(text), None
    except json.JSONDecodeError as exc:
        return None, RowError(0, "invalid_json", f"Gecersiz JSON: {exc.msg}")
    except RecursionError:
        # Kotu niyetli (ya da bozuk) tek bir satir eskiden worker'da
        # RecursionError firlatip versiyonu sonsuza dek `validating`de
        # birakiyordu. Artik yalnizca o satirin hatasidir.
        return None, RowError(
            0,
            "too_deeply_nested",
            "JSON cok derin ic ice (yuzlerce seviye); bu satir islenemez.",
        )
    except ValueError as exc:
        # Ornegin 4300 basamaktan uzun tam sayilar.
        return None, RowError(0, "invalid_json", f"Gecersiz JSON: {exc}")


def _try_json_array(text: str) -> list[Any] | None:
    """Tum dosya TEK bir JSON dizisi mi? Degilse None (JSON Lines varsayilir)."""
    if not text.lstrip().startswith("["):
        return None
    value, error = _loads(text)
    return value if error is None and isinstance(value, list) else None


def parse_rows(content: bytes) -> ParsedContent:
    """Dosyayi satirlara cozer: JSON Lines ya da tek bir JSON dizisi.

    `.json` uzantili dosyalar cogu zaman `[{...}, {...}]` bicimindedir.
    Eskiden bunlar satir satir cozulmeye calisilip anlamsiz hatalar
    uretiyor, JSON Lines iceren `.json` dosyalari ise `ready` olup
    egitimde hic okunmuyordu. Iki bicim de burada okunur; hat JSON
    dizisini tek bicime (JSON Lines) normalize eder. Dizi ogelerinin
    `__line__` degeri 1'den baslayan sirasidir; normalize edilmis dosyada
    ayni sayi satir numarasi olur.
    """
    text, had_bom, encoding_error = decode_content(content)
    if encoding_error is not None or text is None:
        errors = [encoding_error] if encoding_error is not None else []
        return ParsedContent(rows=[], errors=errors, had_bom=had_bom)

    array = _try_json_array(text)
    if array is not None:
        rows: list[dict[str, Any]] = []
        errors = []
        for index, item in enumerate(array, start=1):
            if not isinstance(item, dict):
                if len(errors) < MAX_REPORTED_ERRORS:
                    errors.append(
                        RowError(
                            index,
                            "not_an_object",
                            f"JSON dizisinin {index}. ogesi bir JSON nesnesi olmalidir.",
                        )
                    )
                continue
            item["__line__"] = index
            rows.append(item)
        return ParsedContent(rows=rows, errors=errors, layout="json-array", had_bom=had_bom)

    rows, errors = _parse_lines(text)
    return ParsedContent(rows=rows, errors=errors, layout="jsonl", had_bom=had_bom)


def _parse_lines(text: str) -> tuple[list[dict[str, Any]], list[RowError]]:
    rows: list[dict[str, Any]] = []
    errors: list[RowError] = []
    for index, raw_line in enumerate(split_jsonl_lines(text), start=1):
        line = raw_line.strip()
        if not line:
            continue
        parsed, error = _loads(line)
        if error is not None:
            if len(errors) < MAX_REPORTED_ERRORS:
                errors.append(RowError(index, error.code, error.message))
            continue
        if not isinstance(parsed, dict):
            if len(errors) < MAX_REPORTED_ERRORS:
                errors.append(
                    RowError(index, "not_an_object", "Her satir bir JSON nesnesi olmalidir.")
                )
            continue
        parsed["__line__"] = index
        rows.append(parsed)
    return rows, errors


def parse_jsonl(content: bytes) -> tuple[list[dict[str, Any]], list[RowError]]:
    """JSONL'i (ya da tek bir JSON dizisini) cozer; bozuk satirlari hata olarak toplar."""
    parsed = parse_rows(content)
    return parsed.rows, parsed.errors


def _percentiles(
    values: list[float], points: tuple[int, ...] = (50, 90, 95, 99)
) -> dict[str, float]:
    if not values:
        return {}
    ordered = sorted(values)
    out: dict[str, float] = {}
    for p in points:
        index = min(len(ordered) - 1, max(0, math.ceil(p / 100 * len(ordered)) - 1))
        out[f"p{p}"] = round(float(ordered[index]), 2)
    return out


def _length_stats(lengths: list[int]) -> dict[str, Any]:
    if not lengths:
        return {}
    return {
        "min": min(lengths),
        "max": max(lengths),
        "mean": round(sum(lengths) / len(lengths), 2),
        **_percentiles([float(x) for x in lengths]),
        "histogram": _histogram(lengths),
    }


def _histogram(values: list[int], bins: int = 12) -> list[dict[str, Any]]:
    if not values:
        return []
    low, high = min(values), max(values)
    if low == high:
        return [{"from": low, "to": high, "count": len(values)}]
    width = (high - low) / bins
    counts = [0] * bins
    for value in values:
        idx = min(bins - 1, int((value - low) / width))
        counts[idx] += 1
    return [
        {
            "from": round(low + i * width, 2),
            "to": round(low + (i + 1) * width, 2),
            "count": counts[i],
        }
        for i in range(bins)
    ]


# --- Format bazli dogrulayicilar -------------------------------------------


def _multi_label_value(label: list[Any]) -> list[str] | None:
    """Cok etiketli satirin etiket listesi; gecersizse None.

    Etiketleme ciktisi (multi_label proje) `"label": ["a", "b"]` yazar ve
    egitim sablonu (`problem_type=multi_label`) bu bicimi okur. Eskiden
    dogrulayici listeyi reddediyordu: cok etiketli etiketlemenin ciktisi
    HIC kullanilamiyordu.
    """
    if not label or not all(
        isinstance(item, str | int) and not isinstance(item, bool) for item in label
    ):
        return None
    values = [str(item).strip() for item in label]
    if any(not value for value in values):
        return None
    # Sira korunur, tekrar atilir: ["a", "a"] tek etikettir.
    return list(dict.fromkeys(values))


def add_multi_label_summary(
    report: ValidationReport, *, multi_rows: int, label_total: int, total: int
) -> None:
    """Cok etiketli satir varsa istatistige ve uyarilara yazar.

    On kontrol `aggregate.multi_label`a bakar: cok etiketli veriyle
    `problem_type = single_label` egitim betiginde KeyError ile coker.
    """
    if not multi_rows:
        return
    report.stats["multi_label"] = True
    report.stats["multi_label_rows"] = multi_rows
    report.stats["label_cardinality"] = round(label_total / max(1, total), 4)
    report.warnings.append(
        {
            "code": "multi_label",
            "message": (
                f"{multi_rows} satir birden fazla etiket tasiyor (cok etiketli veri). "
                "Egitimde 'problem_type = multi_label' secilmelidir."
            ),
            "multi_label_rows": multi_rows,
        }
    )


def validate_text_classification(rows: list[dict[str, Any]]) -> ValidationReport:
    """JSONL: {"text": str, "label": str | [str, ...]} (liste = cok etiketli)"""
    report = ValidationReport(format=str(DatasetFormat.TEXT_CLASSIFICATION))
    labels: Counter[str] = Counter()
    lengths: list[int] = []
    valid: list[dict[str, Any]] = []
    multi_rows = 0
    label_total = 0

    for row in rows:
        line = int(row.get("__line__", 0))
        report.row_count += 1
        text = row.get("text")
        label = row.get("label")
        if not isinstance(text, str):
            report.add_error(line, "missing_text", "'text' alani zorunlu ve metin olmalidir.")
            continue
        normalized_label: str | list[str]
        if isinstance(label, list):
            multi = _multi_label_value(label)
            if multi is None:
                report.add_error(
                    line,
                    "invalid_label_list",
                    "Cok etiketli satirda 'label' bos olmayan metin/sayi listesi olmalidir.",
                )
                continue
            normalized_label = multi
        elif label is None or (not isinstance(label, str | int | bool)):
            report.add_error(
                line, "missing_label", "'label' alani zorunlu (metin veya sayi) olmalidir."
            )
            continue
        else:
            normalized_label = str(label)
        stripped = text.strip()
        if len(stripped) < MIN_TEXT_LENGTH:
            report.add_error(
                line, "text_too_short", f"Metin en az {MIN_TEXT_LENGTH} karakter olmalidir."
            )
            continue
        if isinstance(normalized_label, list):
            multi_rows += 1
            for value in normalized_label:
                labels[value] += 1
            label_total += len(normalized_label)
        else:
            labels[normalized_label] += 1
            label_total += 1
        lengths.append(len(stripped))
        valid.append({"text": stripped, "label": normalized_label, "__line__": line})

    report.valid_row_count = len(valid)
    report.rows = valid
    total = max(1, report.valid_row_count)
    distribution = dict(labels.most_common())
    report.stats = {
        "label_count": len(labels),
        "label_distribution": distribution,
        "label_ratio": {k: round(v / total, 4) for k, v in distribution.items()},
        "char_length": _length_stats(lengths),
    }
    add_multi_label_summary(report, multi_rows=multi_rows, label_total=label_total, total=total)

    if len(labels) < 2:
        report.warnings.append({"code": "single_class", "message": "Veri setinde tek sinif var."})
    if labels:
        minority = min(labels.values()) / total
        if minority < 0.01:
            report.warnings.append(
                {
                    "code": "severe_class_imbalance",
                    "message": (
                        "Azinlik sinifi orani %1'in altinda. Accuracy yerine "
                        "PR-AUC ve sabit TPR'de FPR raporlanacak."
                    ),
                    "minority_ratio": round(minority, 5),
                }
            )
    return report


def _validate_instruction(rows: list[dict[str, Any]]) -> ValidationReport:
    report = ValidationReport(format=str(DatasetFormat.INSTRUCTION))
    lengths: list[int] = []
    valid: list[dict[str, Any]] = []
    with_input = 0

    for row in rows:
        line = int(row.get("__line__", 0))
        report.row_count += 1
        instruction = row.get("instruction")
        output = row.get("output")
        extra_input = row.get("input")
        if not isinstance(instruction, str) or not instruction.strip():
            report.add_error(line, "missing_instruction", "'instruction' bos olamaz.")
            continue
        if not isinstance(output, str) or not output.strip():
            report.add_error(line, "missing_output", "'output' bos olamaz.")
            continue
        if extra_input is not None and not isinstance(extra_input, str):
            report.add_error(line, "invalid_input", "'input' metin veya null olmalidir.")
            continue
        if extra_input:
            with_input += 1
        total_chars = len(instruction) + len(extra_input or "") + len(output)
        lengths.append(total_chars)
        valid.append(
            {
                "instruction": instruction.strip(),
                "input": (extra_input or "").strip() or None,
                "output": output.strip(),
                "__line__": line,
            }
        )

    report.valid_row_count = len(valid)
    report.rows = valid
    report.stats = {
        "char_length": _length_stats(lengths),
        "with_input_ratio": round(with_input / max(1, len(valid)), 4),
    }
    return report


def _normalize_messages(
    raw: list[Any], line: int, report: ValidationReport
) -> list[dict[str, str]] | None:
    messages: list[dict[str, str]] = []
    for item in raw:
        if not isinstance(item, dict):
            report.add_error(line, "invalid_message", "Mesaj bir nesne olmalidir.")
            return None
        role = item.get("role")
        content = item.get("content")
        if role not in VALID_MESSAGE_ROLES:
            report.add_error(
                line,
                "invalid_role",
                f"Gecersiz rol: {role!r}. Izin verilen: {sorted(VALID_MESSAGE_ROLES)}",
            )
            return None
        if not isinstance(content, str) or not content.strip():
            report.add_error(line, "empty_content", f"'{role}' mesajinin icerigi bos.")
            return None
        messages.append({"role": str(role), "content": content})
    return messages


def _check_role_order(messages: list[dict[str, str]], line: int, report: ValidationReport) -> bool:
    """Rol sirasi gecerliligi: system yalnizca basta, user/assistant donusumlu,
    son mesaj assistant olmalidir (SFT hedefi)."""
    roles = [m["role"] for m in messages]
    if not roles:
        report.add_error(line, "empty_conversation", "Konusma bos.")
        return False
    if "system" in roles[1:]:
        report.add_error(line, "system_not_first", "'system' yalnizca ilk mesaj olabilir.")
        return False
    body = [r for r in roles if r != "system"]
    if not body:
        report.add_error(line, "no_turns", "system disinda mesaj yok.")
        return False
    if body[0] != "user":
        report.add_error(line, "must_start_with_user", "Konusma 'user' ile baslamalidir.")
        return False
    if body[-1] != "assistant":
        report.add_error(line, "must_end_with_assistant", "Konusma 'assistant' ile bitmelidir.")
        return False
    for previous, current in itertools.pairwise(body):
        if previous == current and current in {"user", "assistant"}:
            report.add_error(line, "consecutive_same_role", f"Ard arda iki '{current}' mesaji var.")
            return False
    return True


def _validate_messages(rows: list[dict[str, Any]]) -> ValidationReport:
    report = ValidationReport(format=str(DatasetFormat.MESSAGES))
    lengths: list[int] = []
    turn_counts: list[int] = []
    valid: list[dict[str, Any]] = []

    for row in rows:
        line = int(row.get("__line__", 0))
        report.row_count += 1
        raw = row.get("messages")
        if not isinstance(raw, list) or not raw:
            report.add_error(line, "missing_messages", "'messages' bos olmayan bir dizi olmalidir.")
            continue
        messages = _normalize_messages(raw, line, report)
        if messages is None:
            continue
        if not _check_role_order(messages, line, report):
            continue
        lengths.append(sum(len(m["content"]) for m in messages))
        turn_counts.append(len(messages))
        valid.append({"messages": messages, "__line__": line})

    report.valid_row_count = len(valid)
    report.rows = valid
    report.stats = {
        "char_length": _length_stats(lengths),
        "turns": _length_stats(turn_counts),
    }
    return report


_SHAREGPT_ROLE_MAP = {
    "human": "user",
    "user": "user",
    "gpt": "assistant",
    "assistant": "assistant",
    "system": "system",
    "tool": "tool",
    "function": "tool",
}


def _validate_sharegpt(rows: list[dict[str, Any]]) -> ValidationReport:
    report = ValidationReport(format=str(DatasetFormat.SHAREGPT))
    lengths: list[int] = []
    turn_counts: list[int] = []
    valid: list[dict[str, Any]] = []

    for row in rows:
        line = int(row.get("__line__", 0))
        report.row_count += 1
        raw = row.get("conversations")
        if not isinstance(raw, list) or not raw:
            report.add_error(
                line, "missing_conversations", "'conversations' bos olmayan bir dizi olmalidir."
            )
            continue
        messages: list[dict[str, str]] = []
        broken = False
        for item in raw:
            if not isinstance(item, dict):
                report.add_error(line, "invalid_turn", "Her donus bir nesne olmalidir.")
                broken = True
                break
            source = item.get("from")
            value = item.get("value")
            if source not in VALID_SHAREGPT_ROLES:
                report.add_error(line, "invalid_role", f"Gecersiz 'from' degeri: {source!r}")
                broken = True
                break
            if not isinstance(value, str) or not value.strip():
                report.add_error(line, "empty_content", "Bos 'value' alani.")
                broken = True
                break
            messages.append({"role": _SHAREGPT_ROLE_MAP[str(source)], "content": value})
        if broken:
            continue
        if not _check_role_order(messages, line, report):
            continue
        lengths.append(sum(len(m["content"]) for m in messages))
        turn_counts.append(len(messages))
        valid.append({"messages": messages, "__line__": line})

    report.valid_row_count = len(valid)
    report.rows = valid
    report.stats = {
        "char_length": _length_stats(lengths),
        "turns": _length_stats(turn_counts),
    }
    return report


def validate_embedding(rows: list[dict[str, Any]]) -> ValidationReport:
    """JSONL: {"anchor": str, "positive": str, "negative": str|null}"""
    report = ValidationReport(format=str(DatasetFormat.EMBEDDING_TRIPLET))
    lengths: list[int] = []
    valid: list[dict[str, Any]] = []
    with_negative = 0

    for row in rows:
        line = int(row.get("__line__", 0))
        report.row_count += 1
        anchor = row.get("anchor")
        positive = row.get("positive")
        negative = row.get("negative")
        if not isinstance(anchor, str) or not anchor.strip():
            report.add_error(line, "missing_anchor", "'anchor' bos olamaz.")
            continue
        if not isinstance(positive, str) or not positive.strip():
            report.add_error(line, "missing_positive", "'positive' bos olamaz.")
            continue
        if negative is not None and (not isinstance(negative, str) or not negative.strip()):
            report.add_error(line, "invalid_negative", "'negative' metin veya null olmalidir.")
            continue
        if negative:
            with_negative += 1
        lengths.append(len(anchor) + len(positive) + len(negative or ""))
        valid.append(
            {
                "anchor": anchor.strip(),
                "positive": positive.strip(),
                "negative": (negative or "").strip() or None,
                "__line__": line,
            }
        )

    report.valid_row_count = len(valid)
    report.rows = valid
    report.stats = {
        "char_length": _length_stats(lengths),
        "with_negative_ratio": round(with_negative / max(1, len(valid)), 4),
    }
    if with_negative == 0 and valid:
        report.warnings.append(
            {
                "code": "no_hard_negatives",
                "message": "Hicbir ornekte negatif yok; MNR loss kullanilmali.",
            }
        )
    return report


VALIDATORS = {
    DatasetFormat.TEXT_CLASSIFICATION: validate_text_classification,
    DatasetFormat.INSTRUCTION: _validate_instruction,
    DatasetFormat.MESSAGES: _validate_messages,
    DatasetFormat.SHAREGPT: _validate_sharegpt,
    DatasetFormat.EMBEDDING_TRIPLET: validate_embedding,
}


def validate_content(content: bytes, dataset_format: DatasetFormat) -> ValidationReport:
    """Ham dosya icerigini verilen formata gore dogrular."""
    return validate_parsed(parse_rows(content), dataset_format)


def validate_parsed(parsed: ParsedContent, dataset_format: DatasetFormat) -> ValidationReport:
    """Cozulmus icerigi formata gore dogrular (hat ham satirlari da kullanir)."""
    from app.services.audio_validation import AUDIO_VALIDATORS
    from app.services.dataset_validators_ext import EXTENDED_VALIDATORS

    rows, parse_errors = parsed.rows, parsed.errors
    validator = (
        VALIDATORS.get(dataset_format)
        or AUDIO_VALIDATORS.get(dataset_format)
        or EXTENDED_VALIDATORS.get(dataset_format)
    )
    if validator is None:
        report = ValidationReport(format=str(dataset_format))
        report.add_error(0, "unsupported_format", f"Desteklenmeyen format: {dataset_format}")
        return report

    report = validator(rows)
    report.layout = parsed.layout
    report.had_bom = parsed.had_bom
    attach_metadata(report.rows, rows, consumed=_CONSUMED_FIELDS.get(dataset_format, frozenset()))
    if parse_errors:
        report.errors = (parse_errors + report.errors)[:MAX_REPORTED_ERRORS]
        report.row_count += len(parse_errors)
    elif not rows:
        # Bos dosya eskiden `invalid` oluyor ama hata listesi BOS kaliyordu:
        # arayuz nedeni gosteremiyor, kullanici ne yapacagini bilemiyordu.
        report.add_error(
            0,
            "empty_file",
            "Dosya bos: hic kayit yok (bos satirlar sayilmaz). Dogru dosyayi yuklediginizden "
            "emin olun.",
        )
    return report


# Normalize satirda formatin sema alanlari disinda kalan alanlar burada
# tasinir. Anahtar `__` ile basladigi icin `row_key` / `content_hash` ona
# bakmaz: ek alanlar yuzunden hash ve split atamasi degismez.
META_KEY = "__meta__"

# Dogrulayicinin baska bir ada donusturdugu kaynak alanlar: ek alan
# sayilmazlar (sharegpt `conversations` -> normalize `messages`).
_CONSUMED_FIELDS: dict[DatasetFormat, frozenset[str]] = {
    DatasetFormat.SHAREGPT: frozenset({"conversations"}),
}


def attach_metadata(
    normalized: list[dict[str, Any]],
    raw_rows: list[dict[str, Any]],
    *,
    consumed: frozenset[str] = frozenset(),
) -> None:
    """Dogrulayicinin attigi ek alanlari (kaynak_belge, kullanici...) korur.

    Dogrulayicilar satiri sema alanlarina indirger. `group_by` / `stratify_by`
    ise tam da bu ek alanlari (kaynak belge, konusmaci, kullanici) gosterir:
    alan veride VAR iken "veride bulunamadi" hatasi veriliyordu. Egitim ham
    dosyayi okudugu icin bu alanlar orada zaten mevcuttur; burada yalnizca
    hattin split adimi icin gorunur kilinirlar.
    """
    by_line = {int(row.get("__line__", 0)): row for row in raw_rows}
    for row in normalized:
        raw = by_line.get(int(row.get("__line__", 0)))
        if raw is None:
            continue
        extra = {
            key: value
            for key, value in raw.items()
            if not key.startswith("__") and key not in row and key not in consumed
        }
        if extra:
            row[META_KEY] = extra
