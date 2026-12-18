"""Dataset validation and preparation pipeline (runs on the CPU worker).

Steps: download files -> validate format -> (if needed) normalise to a single
format -> compute statistics -> assign deterministic split -> compute
`split_hash` -> leakage scan -> write the split manifest to MinIO -> set the
version to `ready` / `invalid`.
"""

from __future__ import annotations

import json
import uuid
from typing import Any

from sqlalchemy import select

from app.core.config import settings
from app.core.logging import get_logger
from app.db.session import session_scope
from app.models.dataset import Dataset, DatasetFile, DatasetVersion
from app.models.enums import DatasetFileRole, DatasetFormat, DatasetVersionStatus
from app.services import dataset_assets, storage
from app.services.dataset_card import generate_dataset_card
from app.services.dataset_leakage import scan_internal_duplicates, scan_leakage
from app.services.dataset_split import (
    SplitConfig,
    assign_splits,
    compute_content_hash,
    compute_split_hash,
    row_key,
)
from app.services.dataset_validation import (
    UTF8_BOM,
    ParsedContent,
    ValidationReport,
    parse_rows,
    validate_parsed,
)
from app.services.datasets import MANIFEST_FILENAME, get_or_create_card, version_prefix

log = get_logger(__name__)

# The real analysis of audio files (duration, sample rate, broken files) is done
# in a separate task; the pipeline enqueues it for these formats.
AUDIO_FORMATS = frozenset({DatasetFormat.ASR_MANIFEST, DatasetFormat.AUDIO_CLASSIFICATION})


def _canonical_jsonl(parsed: ParsedContent) -> bytes:
    """Converts a JSON array to one record per line (JSON Lines)."""
    from app.services.dataset_import import to_jsonl

    return to_jsonl(
        [{k: v for k, v in row.items() if not k.startswith("__")} for row in parsed.rows]
    )


async def _normalize_file(
    file_row: DatasetFile,
    version: DatasetVersion,
    content: bytes,
    parsed: ParsedContent,
    report: ValidationReport,
) -> list[dict[str, Any]]:
    """Brings the file to the ONE format training reads: UTF-8 JSON Lines without BOM.

    Training must be able to read every format validation accepts. A `.json` array
    and a file with a BOM are written here as canonical JSON Lines; line numbers do
    not change (the Nth array item becomes line N, the BOM adds no line).
    The returned list holds informational warnings to add to the file report.
    """
    notes: list[dict[str, Any]] = []
    if report.errors:
        return notes
    new_content: bytes | None = None
    if parsed.layout == "json-array":
        new_content = _canonical_jsonl(parsed)
        notes.append(
            {
                "code": "normalized_to_jsonl",
                "message": (
                    f"'{file_row.filename}' was a JSON array; it was converted to JSON Lines "
                    "(jsonl) with one record per line."
                ),
            }
        )
    elif parsed.had_bom:
        new_content = content[len(UTF8_BOM) :]
        notes.append(
            {
                "code": "bom_removed",
                "message": f"The UTF-8 BOM at the start of '{file_row.filename}' was removed.",
            }
        )
    if not file_row.filename.lower().endswith(".jsonl"):
        notes.append(
            {
                "code": "non_jsonl_extension",
                "message": (
                    f"'{file_row.filename}' does not have the .jsonl extension; the content was "
                    "processed as JSON Lines (jsonl) and training reads it the same way."
                ),
            }
        )
    if new_content is not None:
        digest = await storage.put_bytes(
            settings.s3_bucket_datasets,
            file_row.s3_key,
            new_content,
            content_type="application/x-ndjson",
        )
        version.size_bytes = max(
            0, int(version.size_bytes or 0) - int(file_row.size_bytes or 0) + len(new_content)
        )
        file_row.size_bytes = len(new_content)
        file_row.sha256 = digest
    return notes


def _invalid(
    version: DatasetVersion,
    errors: list[dict[str, Any]],
    stats: dict[str, Any],
    row_count: int,
) -> None:
    version.status = str(DatasetVersionStatus.INVALID)
    version.validation_errors_json = errors[:200]
    version.stats_json = stats
    version.row_count = row_count


async def process_version(version_id: uuid.UUID) -> dict[str, Any]:
    """Validates and prepares a DatasetVersion from start to finish."""
    async with session_scope() as session:
        version = (
            await session.execute(select(DatasetVersion).where(DatasetVersion.id == version_id))
        ).scalar_one_or_none()
        if version is None:
            log.warning("dataset_pipeline.version_missing", version_id=str(version_id))
            return {"status": "missing"}

        dataset = (
            await session.execute(select(Dataset).where(Dataset.id == version.dataset_id))
        ).scalar_one()
        # The order is STABLE: `index` in the manifest is written in this order and
        # training reads the files in the same order.
        all_files = list(
            (
                await session.execute(
                    select(DatasetFile)
                    .where(
                        DatasetFile.dataset_version_id == version.id,
                        DatasetFile.role != str(DatasetFileRole.MANIFEST),
                    )
                    .order_by(DatasetFile.created_at, DatasetFile.id)
                )
            ).scalars()
        )
        # Media assets (PNG, WAV...) contain no rows; if they were parsed as JSONL
        # each would produce hundreds of fake "invalid JSON" errors and the dataset
        # would be wrongly marked invalid.
        asset_files = [f for f in all_files if f.role == str(DatasetFileRole.ASSET)]
        files = [f for f in all_files if f.role != str(DatasetFileRole.ASSET)]

        dataset_format = DatasetFormat(dataset.dataset_format)
        raw_config = dict(version.split_config_json or {})
        leakage_threshold = float(raw_config.pop("leakage_threshold", 0.8))
        split_config = SplitConfig(
            train_ratio=float(raw_config.get("train_ratio", 0.8)),
            validation_ratio=float(raw_config.get("validation_ratio", 0.1)),
            test_ratio=float(raw_config.get("test_ratio", 0.1)),
            seed=int(raw_config.get("seed", 42)),
            stratify_by=raw_config.get("stratify_by"),
            group_by=raw_config.get("group_by"),
        )

        if not files:
            # No data file (media only, or no files at all). The reason of a failed
            # import must NOT BE ERASED here: "revalidate" used to replace the error
            # list with an empty one.
            kept = [
                e
                for e in (version.validation_errors_json or [])
                if isinstance(e, dict) and e.get("code") == "import_failed"
            ]
            no_file_errors = kept or [
                {
                    "line": 0,
                    "code": "no_data_files",
                    "message": (
                        "The version has no data file with rows (only media files or no "
                        "files at all). Upload the manifest/JSONL file."
                    ),
                }
            ]
            _invalid(
                version,
                no_file_errors,
                {"files": [], "row_count": 0, "failed_at": "validation"},
                0,
            )
            await session.flush()
            return {"status": "invalid", "errors": len(no_file_errors)}

        # 1) Download files, validate and normalise to one format --------------
        all_rows: list[dict[str, Any]] = []
        row_files: list[str] = []
        file_reports: list[dict[str, Any]] = []
        errors: list[dict[str, Any]] = []
        preassigned: list[str] = []
        has_explicit_splits = any(
            f.role
            in {
                str(DatasetFileRole.TRAIN),
                str(DatasetFileRole.VALIDATION),
                str(DatasetFileRole.TEST),
            }
            for f in files
        )

        for file_row in asset_files:
            # Asset files are only counted; their content is not downloaded.
            file_row.row_count = 0

        for file_row in files:
            content = await storage.get_bytes(settings.s3_bucket_datasets, file_row.s3_key)
            parsed = parse_rows(content)
            report = validate_parsed(parsed, dataset_format)
            report.warnings.extend(
                await _normalize_file(file_row, version, content, parsed, report)
            )
            file_row.row_count = report.valid_row_count
            file_reports.append({"filename": file_row.filename, **report.to_dict()})
            for error in report.errors:
                errors.append({"file": file_row.filename, **error.to_dict()})
            all_rows.extend(report.rows)
            row_files.extend([file_row.filename] * len(report.rows))
            if has_explicit_splits:
                split_name = (
                    file_row.role if file_row.role in {"train", "validation", "test"} else "train"
                )
                preassigned.extend([split_name] * len(report.rows))

        # 1b) Manifest <-> asset cross-check ---------------------------------
        # A missing file used to surface in the MIDDLE of training as a
        # `FileNotFoundError`. Whether the file exists can be known without
        # touching the GPU at all.
        asset_check = dataset_assets.cross_check(
            dataset_format=dataset_format,
            rows=all_rows,
            asset_names={f.filename.rsplit("/", 1)[-1] for f in asset_files},
        )
        errors.extend(
            {"file": "manifest", **error}
            for error in dataset_assets.missing_errors(asset_check, dataset_format)
        )

        if errors or not all_rows:
            _invalid(
                version,
                errors,
                {
                    "files": file_reports,
                    "row_count": len(all_rows),
                    "assets": asset_check,
                    "failed_at": "validation",
                },
                len(all_rows),
            )
            await session.flush()
            log.warning(
                "dataset_pipeline.invalid",
                version_id=str(version_id),
                error_count=len(errors),
            )
            return {"status": "invalid", "errors": len(errors)}

        # 2) Split assignment ------------------------------------------------
        if has_explicit_splits and len(preassigned) == len(all_rows):
            assignments = preassigned
            split_summary: dict[str, Any] = {
                "counts": {
                    name: assignments.count(name) for name in ("train", "validation", "test")
                },
                "total": len(assignments),
                "source": "explicit_files",
            }
        else:
            try:
                assignments, split_summary = assign_splits(all_rows, split_config)
            except ValueError as error:
                # The split configuration does not fit the data (e.g. `group_by`
                # points to a field not in the data). This is a USER error;
                # failing the task would leave the version stuck in `validating`
                # and the user would NEVER learn why.
                _invalid(
                    version,
                    [{"code": "split_config_invalid", "message": str(error)}],
                    {"files": file_reports, "row_count": len(all_rows), "failed_at": "split"},
                    len(all_rows),
                )
                await session.flush()
                log.warning(
                    "dataset_pipeline.split_invalid",
                    version_id=str(version_id),
                    error=str(error),
                )
                return {"status": "invalid", "errors": 1}
            split_summary["source"] = "deterministic"

        content_hash = compute_content_hash(all_rows)
        split_hash = compute_split_hash(all_rows, assignments, split_config)

        # 3) Leakage scan -----------------------------------------------------
        leakage = scan_leakage(
            all_rows, assignments, threshold=leakage_threshold, dataset_format=str(dataset_format)
        )
        duplicates = scan_internal_duplicates(all_rows, dataset_format=str(dataset_format))

        # 4) Split manifest ---------------------------------------------------
        # `file` + `line` locates the row exactly. Matching by `line` alone gave,
        # in a multi-file version, row 1 of the second file the split of row 1 of
        # the first file (preview).
        manifest_lines = [
            json.dumps(
                {
                    "index": index,
                    "file": row_files[index],
                    "line": row.get("__line__"),
                    "split": assignments[index],
                    "key": row_key(row),
                },
                ensure_ascii=False,
            )
            for index, row in enumerate(all_rows)
        ]
        manifest_bytes = ("\n".join(manifest_lines) + "\n").encode("utf-8")
        manifest_key = (
            f"{version_prefix(dataset.project_id, dataset.id, version.version_no)}/"
            f"{MANIFEST_FILENAME}"
        )
        manifest_sha = await storage.put_bytes(
            settings.s3_bucket_datasets,
            manifest_key,
            manifest_bytes,
            content_type="application/x-ndjson",
        )

        existing_manifest = (
            (
                await session.execute(
                    select(DatasetFile).where(
                        DatasetFile.dataset_version_id == version.id,
                        DatasetFile.role == str(DatasetFileRole.MANIFEST),
                    )
                )
            )
            .scalars()
            .first()
        )
        if existing_manifest is None:
            session.add(
                DatasetFile(
                    dataset_version_id=version.id,
                    s3_key=manifest_key,
                    filename=MANIFEST_FILENAME,
                    size_bytes=len(manifest_bytes),
                    sha256=manifest_sha,
                    role=str(DatasetFileRole.MANIFEST),
                    row_count=len(all_rows),
                    content_type="application/x-ndjson",
                )
            )
        else:
            existing_manifest.size_bytes = len(manifest_bytes)
            existing_manifest.sha256 = manifest_sha
            existing_manifest.row_count = len(all_rows)

        # 5) Aggregate statistics ---------------------------------------------
        merged_stats = _merge_stats(file_reports)
        warnings = [w for r in file_reports for w in r.get("warnings", [])]
        if leakage.get("pair_count", 0) > 0:
            warnings.append(
                {
                    "code": "split_leakage",
                    "message": (
                        f"{leakage['pair_count']} train/eval near-duplicates found. "
                        "Evaluation results may be optimistic."
                    ),
                    "leaked_eval_ratio": leakage.get("leaked_eval_ratio", 0),
                }
            )

        # Splits that were requested but stayed EMPTY. With `group_by` and few
        # groups, all groups may fall on the same side; the result is a dataset
        # that looks "ready" but CANNOT BE EVALUATED. If kept silent the chain runs
        # downward: eval does not run -> checkpoint has no metrics -> "best" is not
        # marked -> the model version is created without weights.
        raw_empty = split_summary.get("empty_requested_splits")
        bos = [str(x) for x in raw_empty] if isinstance(raw_empty, list) else []
        if bos:
            warnings.append(
                {
                    "code": "empty_split",
                    "message": (
                        f"Requested split(s) stayed empty: {', '.join(bos)}. "
                        "Training can run with this dataset but it CANNOT BE EVALUATED. "
                        "If you use group_by, the number of groups must be much larger "
                        "than the number of splits."
                    ),
                    "empty_splits": bos,
                    "counts": split_summary.get("counts"),
                }
            )

        # Files uploaded but requested by no row: not an error, but not something
        # to keep quiet about either. Either the wrong file was uploaded or the
        # manifest is incomplete.
        unused = dataset_assets.unused_warning(asset_check)
        if unused is not None:
            warnings.append(unused)

        version.status = str(DatasetVersionStatus.READY)
        version.row_count = len(all_rows)
        version.content_hash = content_hash
        version.split_hash = split_hash
        version.is_immutable = True
        version.validation_errors_json = []
        version.stats_json = {
            "format": str(dataset_format),
            "row_count": len(all_rows),
            "files": file_reports,
            "aggregate": merged_stats,
            "split": {**split_summary, "config": split_config.to_dict()},
            "leakage": leakage,
            "duplicates": duplicates,
            "warnings": warnings,
            # In image/audio datasets the file count matters as much as the row
            # count: a missing asset file blows up in training.
            "asset_count": len(asset_files),
            "asset_bytes": sum(int(f.size_bytes or 0) for f in asset_files),
            "assets": asset_check,
        }
        await session.flush()

        # 6) Dataset card -----------------------------------------------------
        card = await get_or_create_card(session, dataset)
        card.generated_markdown = generate_dataset_card(dataset, version)
        await session.flush()

        log.info(
            "dataset_pipeline.ready",
            version_id=str(version_id),
            rows=len(all_rows),
            leakage_pairs=leakage.get("pair_count", 0),
        )
        return {
            "status": "ready",
            "row_count": len(all_rows),
            "content_hash": content_hash,
            "split_hash": split_hash,
            "leakage_pairs": leakage.get("pair_count", 0),
            # For audio formats the REAL analysis of the files (broken WAV, duration
            # mismatch) is done in a separate task; the caller enqueues it.
            "audio_analysis_needed": dataset_format in AUDIO_FORMATS and bool(asset_files),
        }


async def mark_failed(version_id: uuid.UUID, exc: BaseException) -> bool:
    """On an unexpected error, sets the version to `invalid` with a readable error.

    Previously, when the task failed the version stayed in `validating` forever:
    since `revalidate` only accepts `invalid`, there was no recovery path.
    """
    async with session_scope() as session:
        version = (
            await session.execute(select(DatasetVersion).where(DatasetVersion.id == version_id))
        ).scalar_one_or_none()
        if version is None or version.status != str(DatasetVersionStatus.VALIDATING):
            return False
        detail = str(exc).strip()[:300] or type(exc).__name__
        version.status = str(DatasetVersionStatus.INVALID)
        version.validation_errors_json = [
            {
                "line": 0,
                "code": "internal_error",
                "message": (
                    f"Validation stopped with an unexpected error ({type(exc).__name__}: "
                    f"{detail}). Check the files and try 'Revalidate'; if the problem "
                    "persists, tell an administrator."
                ),
            }
        ]
        version.stats_json = {**(version.stats_json or {}), "failed_at": "internal"}
    log.warning("dataset_pipeline.failed", version_id=str(version_id), error=repr(exc)[:300])
    return True


def _merge_stats(file_reports: list[dict[str, Any]]) -> dict[str, Any]:
    """Combines per-file statistics at dataset level."""
    merged: dict[str, Any] = {}
    label_totals: dict[str, int] = {}
    for report in file_reports:
        stats = report.get("stats") or {}
        for key, value in stats.items():
            if key in {"label_distribution"} and isinstance(value, dict):
                for label, count in value.items():
                    label_totals[label] = label_totals.get(label, 0) + int(count)
            elif key == "multi_label_rows" and isinstance(value, int):
                merged[key] = int(merged.get(key, 0)) + value
            elif key not in merged:
                merged[key] = value
    if label_totals:
        total = sum(label_totals.values()) or 1
        merged["label_distribution"] = dict(sorted(label_totals.items(), key=lambda kv: -kv[1]))
        merged["label_ratio"] = {k: round(v / total, 4) for k, v in label_totals.items()}
        merged["label_count"] = len(label_totals)
    return merged
