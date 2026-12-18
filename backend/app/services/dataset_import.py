"""Pulling datasets from remote sources (Hugging Face, Kaggle).

Design decision: pulled data enters the platform's OWN validation pipeline.
The remote source only supplies rows; format validation, split, leakage
scan and dataset card go through the same code path. This way "data coming
from outside" does not open a privileged path.

Dependency note: the `datasets` library is NOT USED (together with pyarrow it
would bloat the API image by a few hundred MB). The official datasets-server
REST API is enough for Hugging Face, and the official download endpoint for Kaggle.
"""

from __future__ import annotations

import asyncio
import csv
import io
import json
import re
import zipfile
from typing import Any

import httpx

from app.core.errors import ConflictError, NotFoundError, ValidationError
from app.core.logging import get_logger
from app.models.enums import DatasetFormat

log = get_logger(__name__)

HF_DATASETS_SERVER = "https://datasets-server.huggingface.co"
# datasets-server rate limit: live (2026-10-04) a 4,000-row OpenOrca import got
# 429 on page 31 and the whole job failed. Transient responses (429, 502-504)
# are retried honouring `Retry-After`, otherwise with increasing backoff;
# the total wait does not exceed ~2 minutes.
HF_RETRY_STATUSES = frozenset({429, 502, 503, 504})
HF_RETRY_DELAYS = (2.0, 4.0, 8.0, 16.0, 32.0, 60.0)
HF_RETRY_AFTER_MAX = 60.0
_sleep = asyncio.sleep
KAGGLE_API = "https://www.kaggle.com/api/v1"

# `namespace/name`. On Hugging Face, old aliases without a namespace (like
# `imdb`) return 404 on datasets-server; the full name is required.
REMOTE_REF_PATTERN = re.compile(
    r"^[A-Za-z0-9][A-Za-z0-9._-]{0,95}/[A-Za-z0-9][A-Za-z0-9._-]{0,95}$"
)

PREVIEW_ROW_LIMIT = 20
# Upper limit pulled at once: an import job must not fill the disk.
MAX_IMPORT_ROWS = 200_000
HF_PAGE_SIZE = 100

# REQUIRED fields of platform formats. The mapping must fill these fields;
# if any is missing the import is rejected before it starts.
REQUIRED_FIELDS: dict[DatasetFormat, tuple[str, ...]] = {
    DatasetFormat.TEXT_CLASSIFICATION: ("text", "label"),
    DatasetFormat.INSTRUCTION: ("instruction", "output"),
    DatasetFormat.PREFERENCE: ("prompt", "chosen", "rejected"),
    DatasetFormat.RAW_TEXT: ("text",),
    DatasetFormat.EMBEDDING_TRIPLET: ("anchor", "positive", "negative"),
    DatasetFormat.RERANK_PAIR: ("query", "document", "label"),
    DatasetFormat.TABULAR: ("label",),
}

# In these formats unmapped columns are carried over AS IS: in table data the
# names of feature columns cannot be known in advance and mapping each one
# individually would be pointless. The validator expects at least one feature column.
PASSTHROUGH_FORMATS = frozenset({DatasetFormat.TABULAR})

# Formats with NO field mapping DEFINED, and why. They are rejected explicitly
# instead of silently producing empty rows: when `map_rows` ran without a mapping
# on these formats every row became `{}` and the error only showed up in the
# validation pipeline, with an unclear cause.
UNSUPPORTED_IMPORT_REASONS: dict[DatasetFormat, str] = {
    DatasetFormat.MESSAGES: (
        "It needs a nested chat structure; a flat column mapping cannot produce it. "
        "Import it as 'instruction' first and convert it."
    ),
    DatasetFormat.SHAREGPT: (
        "It needs a nested chat structure; a flat column mapping cannot produce it. "
        "Import it as 'instruction' first and convert it."
    ),
    DatasetFormat.TOKEN_CLASSIFICATION: (
        "Token and tag sequences must be aligned; a flat column mapping cannot keep that alignment."
    ),
    DatasetFormat.ASR_MANIFEST: "It needs audio files; a remote import only takes text rows.",
    DatasetFormat.AUDIO_CLASSIFICATION: (
        "It needs audio files; a remote import only takes text rows."
    ),
    DatasetFormat.IMAGE_CLASSIFICATION: (
        "It needs image files; a remote import only takes text rows."
    ),
}


def assert_importable(target: DatasetFormat) -> None:
    """Can the format be produced by a remote import? If not, says WHY."""
    reason = UNSUPPORTED_IMPORT_REASONS.get(target)
    if reason is not None:
        raise ValidationError(
            f"The '{target}' format cannot be imported from a remote source. {reason}",
            code="format_not_importable",
            detail={"dataset_format": str(target)},
        )
    if target not in REQUIRED_FIELDS:
        # If a new format was added and not listed here, stop instead of silently
        # producing empty rows.
        raise ValidationError(
            f"No field mapping is defined for the '{target}' format.",
            code="format_not_importable",
            detail={"dataset_format": str(target)},
        )


# Supported fields that are not required.
OPTIONAL_FIELDS: dict[DatasetFormat, tuple[str, ...]] = {
    DatasetFormat.INSTRUCTION: ("input", "system"),
    DatasetFormat.TEXT_CLASSIFICATION: ("tags",),
}

# Hints for remote column name -> platform field. Only produces SUGGESTIONS;
# the user can change the mapping in the UI.
FIELD_HINTS: dict[str, tuple[str, ...]] = {
    "text": (
        "text",
        "sentence",
        "content",
        "body",
        "document",
        "review",
        "comment",
        "metin",
        "cumle",
        "icerik",
        "yorum",
    ),
    "label": (
        "label",
        "labels",
        "class",
        "category",
        "target",
        "sentiment",
        "etiket",
        "sinif",
        "kategori",
        "duygu",
    ),
    "instruction": (
        "instruction",
        "prompt",
        "question",
        "query",
        "input_text",
        "talimat",
        "soru",
        "istem",
        "komut",
    ),
    "input": ("input", "context", "passage", "girdi", "baglam"),
    # The instruction-preservation mix (services/instruction_mix.py) uses the row's
    # own system prompt; OpenOrca comes with a `system_prompt` column.
    "system": ("system", "system_prompt", "system_message", "sistem", "sistem_istemi"),
    "output": (
        "output",
        "response",
        "answer",
        "completion",
        "target_text",
        "cevap",
        "yanit",
        "cikti",
    ),
    "prompt": ("prompt", "question", "instruction", "istem", "soru", "talimat"),
    "chosen": ("chosen", "preferred", "response_a", "better", "secilen", "tercih_edilen"),
    "rejected": ("rejected", "dispreferred", "response_b", "worse", "reddedilen"),
    "anchor": ("anchor", "query", "question", "sorgu", "soru"),
    "positive": ("positive", "pos", "relevant", "pozitif", "ilgili"),
    "negative": ("negative", "neg", "irrelevant", "negatif", "ilgisiz"),
    "query": ("query", "question", "anchor", "sorgu", "soru"),
    "document": ("document", "passage", "text", "context", "belge", "metin", "pasaj", "baglam"),
}

_TURKISH_ASCII = str.maketrans("çğıöşüâîûÇĞİÖŞÜ", "cgiosuaiucgiosu")


def _column_key(name: str) -> str:
    """Matching key: Turkish letters to ASCII, lower case, space/dash -> `_`.

    Turkish column names like "Soru", "SORU", "yanıt", "Cevap Metni" also match the
    hints; previously only English names were recognised, and for a Turkish dataset
    the required fields were suggested empty while only `context` -> `input` was suggested.
    """
    return "_".join(name.translate(_TURKISH_ASCII).lower().replace("-", " ").split())


def validate_remote_ref(value: str) -> str:
    candidate = value.strip()
    if not REMOTE_REF_PATTERN.match(candidate):
        raise ValidationError(
            "Invalid source id. Expected format: 'owner/dataset-name'.",
            code="invalid_source_ref",
        )
    return candidate


def suggest_mapping(columns: list[str], target: DatasetFormat) -> dict[str, str]:
    """Produces a PRE-SUGGESTION from remote column names to platform fields.

    Exact equality is tried first; if not found, the names in the hint list are
    searched. A field that cannot be determined with confidence is left EMPTY -
    the user is asked rather than silently accepting a wrong mapping.
    """
    lowered: dict[str, str] = {}
    for column in columns:
        lowered.setdefault(_column_key(column), column)
    wanted = (*REQUIRED_FIELDS.get(target, ()), *OPTIONAL_FIELDS.get(target, ()))
    mapping: dict[str, str] = {}
    used: set[str] = set()
    for field in wanted:
        for candidate in FIELD_HINTS.get(field, (field,)):
            match = lowered.get(candidate)
            if match and match not in used:
                mapping[field] = match
                used.add(match)
                break
    return mapping


def check_keep_columns(
    keep_columns: list[str], *, mapping: dict[str, str], target: DatasetFormat
) -> list[str]:
    """Columns to keep: unique, unmapped, not clashing with a schema field.

    If a column carrying a schema field name (e.g. `output`) were kept it would
    overwrite the mapped value; if a mapped column were kept the same text would be
    written twice. Both would be silent data corruption, so they are rejected.
    """
    schema = set(REQUIRED_FIELDS.get(target, ())) | set(OPTIONAL_FIELDS.get(target, ()))
    used = {column for column in mapping.values() if column}
    unique = list(dict.fromkeys(column.strip() for column in keep_columns if column.strip()))
    clashing = sorted(column for column in unique if column in schema or column.startswith("__"))
    if clashing:
        raise ValidationError(
            f"These columns cannot be kept, they clash with a schema field: {', '.join(clashing)}",
            code="keep_column_clashes",
            detail={"columns": clashing},
        )
    mapped = sorted(column for column in unique if column in used)
    if mapped:
        raise ValidationError(
            f"These columns are already mapped; keeping them too would write the same text "
            f"twice: {', '.join(mapped)}",
            code="keep_column_mapped",
            detail={"columns": mapped},
        )
    return unique


def drop_duplicate_rows(rows: list[dict[str, Any]]) -> tuple[list[dict[str, Any]], int]:
    """Keeps the first of identical rows; returns how many were removed.

    Example: in the law dataset 13,954 questions rest on only 240 law texts;
    when building a corpus from the `context` column each text would appear 58
    times on average and the search would spend the top 5 results on copies of the same text.
    """
    seen: set[str] = set()
    unique: list[dict[str, Any]] = []
    for row in rows:
        key = json.dumps(row, sort_keys=True, ensure_ascii=False, default=str)
        if key in seen:
            continue
        seen.add(key)
        unique.append(row)
    return unique, len(rows) - len(unique)


def map_rows(
    rows: list[dict[str, Any]],
    *,
    mapping: dict[str, str],
    target: DatasetFormat,
    keep_columns: list[str] | None = None,
) -> tuple[list[dict[str, Any]], int]:
    """Converts remote rows to the platform format.

    A row with an empty required field is SKIPPED and the count is reported: writing
    it with an empty field would produce a pile of meaningless errors in the
    validation pipeline. `keep_columns` columns are copied as extra fields under their
    own names (see `check_keep_columns`).
    """
    assert_importable(target)
    required = REQUIRED_FIELDS.get(target, ())
    missing = [field for field in required if not mapping.get(field)]
    if missing:
        raise ValidationError(
            f"The import cannot start before these fields are mapped: {', '.join(missing)}",
            code="mapping_incomplete",
        )

    passthrough = target in PASSTHROUGH_FORMATS
    used_columns = {column for column in mapping.values() if column}

    mapped: list[dict[str, Any]] = []
    skipped = 0
    for row in rows:
        entry: dict[str, Any] = {}
        if passthrough:
            entry.update(
                {
                    key: value
                    for key, value in row.items()
                    # Mapped columns are written below under the target name;
                    # keeping both would count the column twice.
                    if key not in used_columns and not key.startswith("__")
                }
            )
        for field, column in mapping.items():
            if not column:
                continue
            value = row.get(column)
            if value is None:
                continue
            entry[field] = value if isinstance(value, list | dict) else str(value).strip()
        for column in keep_columns or ():
            value = row.get(column)
            if value is not None:
                entry[column] = value.strip() if isinstance(value, str) else value
        if any(not entry.get(field) for field in required):
            skipped += 1
            continue
        mapped.append(entry)
    return mapped, skipped


# --- Hugging Face ------------------------------------------------------------


def _hf_headers(token: str | None) -> dict[str, str]:
    return {"Authorization": f"Bearer {token}"} if token else {}


def _retry_after(response: httpx.Response, fallback: float) -> float:
    """`Retry-After` (seconds) if present, capped; otherwise increasing backoff."""
    raw = response.headers.get("Retry-After", "")
    try:
        return min(max(float(raw), 0.0), HF_RETRY_AFTER_MAX)
    except ValueError:
        return fallback


async def _hf_request(client: httpx.AsyncClient, url: str, token: str | None) -> httpx.Response:
    """A single request. Connection errors (`httpx.TransportError`) are retried in `_hf_get`.

    Live (2026-10-06): a 300-row import failed on the first request with `ConnectError`;
    the user only saw "ConnectError".
    """
    return await client.get(url, headers=_hf_headers(token), timeout=60)


async def _hf_get(client: httpx.AsyncClient, path: str, token: str | None) -> dict[str, Any]:
    url = f"{HF_DATASETS_SERVER}{path}"
    response: httpx.Response | None = None
    error: httpx.TransportError | None = None
    for delay in (*HF_RETRY_DELAYS, None):
        try:
            response, error = await _hf_request(client, url, token), None
        except httpx.TransportError as exc:  # connection, timeout
            response, error = None, exc
        if response is not None and response.status_code not in HF_RETRY_STATUSES:
            break
        if delay is None:
            break
        wait = _retry_after(response, delay) if response is not None else delay
        log.warning(
            "hf.retry",
            status=response.status_code if response is not None else type(error).__name__,
            wait_seconds=wait,
            path=path[:120],
        )
        await _sleep(wait)
    if response is None:
        raise ConflictError(
            f"Hugging Face could not be reached ({type(error).__name__}); check the "
            "connection and try again.",
            code="hf_unreachable",
            detail={"error": type(error).__name__},
        )
    if response.status_code in HF_RETRY_STATUSES:
        raise ConflictError(
            f"Hugging Face is temporarily rate-limiting requests (HTTP {response.status_code}); "
            "try again in a few minutes.",
            code="hf_rate_limited",
            detail={"status": response.status_code},
        )
    if response.status_code == 404:
        raise NotFoundError(
            "The Hugging Face dataset was not found, or the preview (datasets-server) is "
            "not available for this dataset. If it is a gated repository, accept the terms "
            "on Hugging Face and enter a token with access."
        )
    if response.status_code in (401, 403):
        if not token or response.status_code == 401:
            # 401 is ambiguous: Hugging Face also returns 401 for a repo that does not
            # exist (on a request without a token, and also with a narrowly scoped token:
            # Mac, 2026-10-25; Spark got 404 for the same name). A misspelled name was
            # told "dataset is restricted"; both possibilities are stated. 403 means the
            # token is valid but has no access.
            raise ConflictError(
                "The Hugging Face dataset was not found or is gated. Check the name first "
                "(format: owner/dataset); if it is a gated repository, enter a Hugging Face "
                "token with access under Settings > Credentials.",
                code="hf_not_found_or_gated",
            )
        raise ConflictError(
            "The dataset is gated. Enter a Hugging Face token with access under "
            "Settings > Credentials.",
            code="gated_dataset",
        )
    response.raise_for_status()
    return dict(response.json())


def choose_hf_split(
    splits: list[dict[str, Any]], *, config: str | None, split: str | None
) -> dict[str, Any]:
    """Selects the requested config/split; raises a clear error if it DOES NOT EXIST.

    Previously, when a split that does not exist (e.g. `validation`) was requested,
    it silently fell back to the first split (`train`): the user did not notice they
    were looking at different data. For an unspecified field the choice is the SAME
    in inspect and import: no config -> first config, no split -> `train` (else the first).
    """
    if not splits:
        raise ConflictError("The dataset has no readable split.", code="no_splits")
    configs = list(dict.fromkeys(str(item["config"]) for item in splits))
    if config is not None and config not in configs:
        raise ValidationError(
            f"The '{config}' config is not in this dataset. Available: {', '.join(configs[:20])}",
            code="config_not_found",
            detail={"available_configs": configs[:50]},
        )
    chosen_config = config if config is not None else configs[0]
    in_config = [item for item in splits if str(item["config"]) == chosen_config]
    names = [str(item["split"]) for item in in_config]
    if split is not None:
        if split not in names:
            raise ValidationError(
                f"The '{split}' split is not in the '{chosen_config}' config. Available: "
                f"{', '.join(names)}",
                code="split_not_found",
                detail={"config": chosen_config, "available_splits": names},
            )
        chosen_split = split
    else:
        chosen_split = "train" if "train" in names else names[0]
    return {"config": chosen_config, "split": chosen_split}


async def _hf_split_rows(
    client: httpx.AsyncClient, ref: str, chosen: dict[str, str], token: str | None
) -> int | None:
    """Total row count of the selected config/split (datasets-server `/size`).

    The import dialog offers the "take all" option with this number. If the
    endpoint does not answer (old or large dataset), None: the dialog works without a count.
    """
    try:
        payload = await _hf_get(client, f"/size?dataset={ref}", token)
    except Exception:
        return None
    for entry in (payload.get("size") or {}).get("splits") or []:
        if entry.get("config") == chosen["config"] and entry.get("split") == chosen["split"]:
            rows = entry.get("num_rows")
            return int(rows) if isinstance(rows, int) else None
    return None


async def inspect_huggingface(
    ref: str, *, config: str | None, split: str | None, token: str | None
) -> dict[str, Any]:
    """Returns the split list, columns and sample rows. Does not download."""
    ref = validate_remote_ref(ref)
    async with httpx.AsyncClient() as client:
        splits_payload = await _hf_get(client, f"/splits?dataset={ref}", token)
        splits = splits_payload.get("splits") or []
        chosen = choose_hf_split(splits, config=config, split=split)
        rows_payload = await _hf_get(
            client,
            f"/first-rows?dataset={ref}&config={chosen['config']}&split={chosen['split']}",
            token,
        )

        total_rows = await _hf_split_rows(client, ref, chosen, token)

    columns = [feature["name"] for feature in rows_payload.get("features", [])]
    rows = [entry.get("row", {}) for entry in rows_payload.get("rows", [])][:PREVIEW_ROW_LIMIT]
    return {
        "source_type": "huggingface",
        "ref": ref,
        "config": chosen["config"],
        "split": chosen["split"],
        "total_rows": total_rows,
        "available": [{"config": s["config"], "split": s["split"]} for s in splits],
        "columns": columns,
        "rows": rows,
    }


async def fetch_huggingface_rows(
    ref: str, *, config: str | None, split: str | None, limit: int, token: str | None
) -> tuple[list[dict[str, Any]], dict[str, str]]:
    """Pulls rows page by page. Does not need the `datasets` library.

    The second returned value is the config/split ACTUALLY used: the card and the
    provenance record write the source that was pulled, not a guess.
    """
    collected: list[dict[str, Any]] = []
    limit = min(limit, MAX_IMPORT_ROWS)
    async with httpx.AsyncClient() as client:
        splits_payload = await _hf_get(client, f"/splits?dataset={ref}", token)
        chosen = choose_hf_split(splits_payload.get("splits") or [], config=config, split=split)
        config, split = chosen["config"], chosen["split"]
        while len(collected) < limit:
            length = min(HF_PAGE_SIZE, limit - len(collected))
            payload = await _hf_get(
                client,
                f"/rows?dataset={ref}&config={config}&split={split}"
                f"&offset={len(collected)}&length={length}",
                token,
            )
            page = [entry.get("row", {}) for entry in payload.get("rows", [])]
            if not page:
                break
            collected.extend(page)
    return collected, {"config": chosen["config"], "split": chosen["split"]}


# --- Kaggle ------------------------------------------------------------------


def _kaggle_headers(token: str | None) -> dict[str, str]:
    # Kaggle's public datasets also download without a token; a token is only
    # needed for private datasets and competitions.
    return {"Authorization": f"Bearer {token}"} if token else {}


# Kaggle competition ids (`c/<name>` or `competitions/<name>`).
_KAGGLE_COMPETITION_OWNERS = frozenset({"c", "competitions"})


async def _kaggle_download(ref: str, token: str | None) -> bytes:
    ref = validate_remote_ref(ref)
    if ref.split("/", 1)[0].lower() in _KAGGLE_COMPETITION_OWNERS:
        # The code only calls `datasets/download`; competitions have a different
        # download path and rules. It does not work even if a token is entered -
        # saying so is better than sending the user off to find a token.
        raise ConflictError(
            "Kaggle competitions (c/...) cannot be imported; only Kaggle datasets "
            "(owner/dataset) are supported. Entering a token does not change this: download "
            "the competition data from Kaggle and upload it as files.",
            code="kaggle_competition_unsupported",
        )
    # Live (Arch, 2026-12-15): without a network `ConnectError` was not caught and
    # the user saw "an unexpected error" (500); the HF path reported the same case
    # with `hf_unreachable`.
    try:
        async with httpx.AsyncClient(follow_redirects=True, timeout=300) as client:
            response = await client.get(
                f"{KAGGLE_API}/datasets/download/{ref}", headers=_kaggle_headers(token)
            )
    except httpx.TransportError as exc:  # connection, DNS, timeout
        raise ConflictError(
            f"Kaggle could not be reached ({type(exc).__name__}); check the connection "
            "and try again.",
            code="kaggle_unreachable",
            detail={"error": type(exc).__name__},
        ) from exc
    if response.status_code == 404:
        raise NotFoundError(
            f"'{ref}' was not found on Kaggle. Check the id (format: owner/dataset).",
            code="kaggle_not_found",
        )
    if response.status_code in (401, 403):
        if not token:
            # Kaggle returns 403 for requests without a token both for datasets that
            # do not exist and for private ones: both possibilities are stated; saying
            # only "enter a token" misled a user who made a typo.
            raise ConflictError(
                f"'{ref}' was not found on Kaggle or is private. Check the id first "
                "(format: owner/dataset); if it is a private dataset, enter a Kaggle token "
                "under Settings > Credentials.",
                code="kaggle_not_found_or_private",
            )
        raise ConflictError(
            f"Kaggle denied access to '{ref}': the configured token has no access to this "
            "dataset, or you need to accept the dataset's rules on Kaggle.",
            code="kaggle_forbidden",
        )
    if response.status_code >= 400:
        # 429 and 5xx: a temporary problem on Kaggle's side; reported with its reason,
        # not as a 500.
        raise ConflictError(
            f"Kaggle did not answer the request (HTTP {response.status_code}); try again "
            "in a few minutes.",
            code="kaggle_unavailable",
            detail={"status": response.status_code},
        )
    return bytes(response.content)


_INT_PATTERN = re.compile(r"^[+-]?(?:0|[1-9]\d*)$")
_FLOAT_PATTERN = re.compile(r"^[+-]?(?:(?:0|[1-9]\d*)(?:\.\d+)?|\.\d+)(?:[eE][+-]?\d+)?$")


def _column_kind(values: list[str]) -> str:
    """Are ALL non-empty values of a column numbers?

    Leading zeros (postal code "01234", id "007") stay text: converting them to a
    number loses information.
    """
    present = [value.strip() for value in values if value.strip()]
    if not present:
        return "text"
    if all(_INT_PATTERN.match(value) for value in present):
        return "int"
    if all(_FLOAT_PATTERN.match(value) for value in present):
        return "float"
    return "text"


def _infer_types(columns: list[str], rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Converts CSV cells to their type: numbers become numbers, an empty cell None.

    Previously all values stayed text: the table template treated columns like
    `Age`, `Fare` as CATEGORICAL ("22" a category) and learned an empty cell as a
    category "" instead of a missing value.
    """
    kinds = {
        column: _column_kind([str(row.get(column) or "") for row in rows]) for column in columns
    }
    typed: list[dict[str, Any]] = []
    for row in rows:
        entry: dict[str, Any] = {}
        for key, value in row.items():
            if key is None:
                # More cells than the header: the csv module collects them under the `None` key.
                continue
            text = "" if value is None else str(value)
            if not text.strip():
                entry[key] = None
                continue
            kind = kinds.get(key, "text")
            if kind == "int":
                entry[key] = int(text.strip())
            elif kind == "float":
                entry[key] = float(text.strip())
            else:
                entry[key] = text
        typed.append(entry)
    return typed


def _detect_delimiter(text: str, filename: str | None) -> str:
    """Delimiter: tab for `.tsv`; otherwise the most frequent candidate in the header line."""
    if filename and filename.lower().endswith(".tsv"):
        return "\t"
    header = text.split("\n", 1)[0]
    candidates = {",": header.count(","), "\t": header.count("\t"), ";": header.count(";")}
    best = max(candidates, key=lambda key: candidates[key])
    return best if candidates[best] > 0 else ","


def _read_csv(
    data: bytes, limit: int | None, *, filename: str | None = None
) -> tuple[list[str], list[dict[str, Any]]]:
    text = data.decode("utf-8-sig", errors="replace")
    reader = csv.DictReader(io.StringIO(text), delimiter=_detect_delimiter(text, filename))
    columns = list(reader.fieldnames or [])
    rows: list[dict[str, Any]] = []
    for index, row in enumerate(reader):
        if limit is not None and index >= limit:
            break
        rows.append(dict(row))
    return columns, _infer_types(columns, rows)


def _count_csv_rows(data: bytes, *, filename: str | None = None) -> int:
    """Number of data rows in the CSV (header excluded; line breaks inside quotes are one row)."""
    text = data.decode("utf-8-sig", errors="replace")
    reader = csv.reader(io.StringIO(text), delimiter=_detect_delimiter(text, filename))
    return max(0, sum(1 for _ in reader) - 1)


def _pick_csv(archive: zipfile.ZipFile, filename: str | None) -> str:
    """CSV/TSV to read from the archive. If not specified, the first (inspect and import alike)."""
    all_files = [name for name in archive.namelist() if not name.endswith("/")]
    names = [name for name in all_files if name.lower().endswith((".csv", ".tsv"))]
    if not names:
        raise ConflictError(
            "The archive has no CSV file; currently only Kaggle datasets that contain "
            "CSV/TSV can be imported.",
            code="no_csv_in_archive",
        )
    if filename:
        if filename in all_files and filename not in names:
            raise NotFoundError(
                f"'{filename}' is in the archive but is not CSV/TSV; only CSV/TSV files "
                f"can be imported. Options: {', '.join(names[:10])}",
                code="file_not_csv",
            )
        if filename not in names:
            raise NotFoundError(
                f"'{filename}' is not in the archive. Options: {', '.join(names[:10])}"
            )
        return filename
    return names[0]


async def inspect_kaggle(ref: str, *, filename: str | None, token: str | None) -> dict[str, Any]:
    payload = await _kaggle_download(ref, token)
    with zipfile.ZipFile(io.BytesIO(payload)) as archive:
        files = [name for name in archive.namelist() if not name.endswith("/")]
        chosen = _pick_csv(archive, filename)
        with archive.open(chosen) as handle:
            data = handle.read()
        columns, rows = _read_csv(data, PREVIEW_ROW_LIMIT, filename=chosen)
        total_rows = _count_csv_rows(data, filename=chosen)
    return {
        "source_type": "kaggle",
        "ref": ref,
        "file": chosen,
        "total_rows": total_rows,
        "available_files": files[:50],
        "columns": columns,
        "rows": rows,
    }


async def fetch_kaggle_rows(
    ref: str, *, filename: str | None, limit: int, token: str | None
) -> tuple[list[dict[str, Any]], str]:
    """Returns the rows and the name of the file ACTUALLY read.

    If `filename` is empty the same file as in inspect (the first CSV) is chosen;
    import used to look for a file named `''` in the archive and fail.
    """
    payload = await _kaggle_download(ref, token)
    with zipfile.ZipFile(io.BytesIO(payload)) as archive:
        chosen = _pick_csv(archive, filename or None)
        with archive.open(chosen) as handle:
            _, rows = _read_csv(handle.read(), min(limit, MAX_IMPORT_ROWS), filename=chosen)
    return rows, chosen


# `json.dumps(..., ensure_ascii=False)` leaves these three characters RAW; but
# many readers (including Python's `str.splitlines()`) treat them as line breaks
# and split a valid JSONL line in two. They are escaped when written; the
# content does not change, only its representation becomes safe.
_LINE_SEPARATORS = {"\u0085": "\\u0085", "\u2028": "\\u2028", "\u2029": "\\u2029"}


def to_jsonl(rows: list[dict[str, Any]]) -> bytes:
    lines: list[str] = []
    for row in rows:
        line = json.dumps(row, ensure_ascii=False)
        for raw, escaped in _LINE_SEPARATORS.items():
            if raw in line:
                line = line.replace(raw, escaped)
        lines.append(line)
    return ("\n".join(lines) + "\n").encode("utf-8")
