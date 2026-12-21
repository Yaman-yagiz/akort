"""Job failure summaries: stable code + SEPARATE raw output (`app.services.failure_text`).

`error_message` carried two things in one text: the server's ASCII Turkish
summary sentence and the raw output of the container/script. In the English UI
the summary showed up in Turkish and the output ran in the same paragraph as the
summary. These tests produce the messages with the REAL writer functions and
show that the summary ends up in a code and the output in a separate field.
"""

from __future__ import annotations

from datetime import UTC, datetime
from types import SimpleNamespace
from typing import Any
from uuid import uuid4

import pytest
from app.compute import local_process
from app.compute.base import EXIT_CODE_TO_ERROR, RunOutcome
from app.services import failure_text
from app.services.failure_text import describe
from app.workers import evaluation_runner, export_runner, rag_runner, runner

RUNTIME = EXIT_CODE_TO_ERROR[1][1]


def test_an_empty_message_has_no_failure() -> None:
    assert describe(failure_text.TRAINING, None) is None
    assert describe(failure_text.TRAINING, "  ") is None


def test_the_provider_sentence_becomes_a_code_without_output() -> None:
    assert describe(failure_text.TRAINING, RUNTIME, "runtime") == {
        "code": "runtime",
        "message": RUNTIME,
        "detail": {},
        "output": None,
    }


def test_the_evaluation_container_tail_is_split_from_the_summary() -> None:
    """The evaluation failure from the live report: summary + "--- last output ---" + log."""
    lines = ["[INFO] stage: loading_model", "[ERROR] RuntimeError: No base model reference."]
    message = evaluation_runner._failure_detail(RUNTIME, lines)
    failure = describe(failure_text.EVALUATION, message)
    assert failure is not None
    assert failure["code"] == "runtime"
    assert failure["message"] == RUNTIME
    assert failure["output"] == "\n".join(lines)
    assert "--- last output ---" not in failure["output"]


def test_an_evaluation_exception_is_raw_output_under_a_generic_summary() -> None:
    failure = describe(failure_text.EVALUATION, "KeyError: 'eval_f1_micro'")
    assert failure is not None
    assert failure["code"] == "evaluation_failed"
    assert failure["message"] == "Evaluation failed."
    assert failure["output"] == "KeyError: 'eval_f1_micro'"


@pytest.mark.parametrize(
    ("provider", "code"),
    [
        (RUNTIME, "runtime"),
        (
            "The training process crashed during cancellation (exit code 5); the "
            "cancellation checkpoint may not have been written.",
            "cancel_crashed",
        ),
    ],
)
def test_the_script_reported_error_is_output_not_summary(provider: str, code: str) -> None:
    """runner.failure_message: the script's error replaces the summary or is appended."""
    message = runner.failure_message(provider, "KeyError: 'eval_f1_micro'")
    failure = describe(failure_text.TRAINING, message, "runtime")
    assert failure is not None
    assert failure["code"] == code
    assert failure["output"] == "KeyError: 'eval_f1_micro'"
    assert "Error reported by the script" not in failure["message"]


def test_the_summary_of_a_raw_training_message_comes_from_the_error_code() -> None:
    failure = describe(failure_text.TRAINING, "The training split is empty.", "data_error")
    assert failure is not None
    assert failure["code"] == "data_error"
    assert failure["output"] == "The training split is empty."
    unknown = describe(failure_text.TRAINING, "boom", "yeni_kod")
    assert unknown is not None and unknown["code"] == "training_failed"


def test_numbers_of_a_provider_sentence_become_detail() -> None:
    run = SimpleNamespace(
        process=SimpleNamespace(pid=1), cancelled=True, force_killed=True, grace_seconds=30
    )
    outcome = local_process.outcome_for_exit(run, -9)  # type: ignore[arg-type]
    failure = describe(failure_text.TRAINING, outcome.error_message, "cancelled")
    assert failure is not None
    assert failure["code"] == "cancel_forced"
    assert failure["detail"] == {"grace_seconds": 30}
    signal = describe(failure_text.TRAINING, "The training process was terminated by signal 9.")
    assert signal is not None and signal["detail"] == {"signal": 9}


def test_prefix_sentences_keep_the_exception_as_output() -> None:
    launch = describe(
        failure_text.TRAINING, "The training container could not be started: no docker"
    )
    assert launch is not None
    assert (launch["code"], launch["message"], launch["output"]) == (
        "training_launch_failed",
        "The training container could not be started.",
        "no docker",
    )
    post = describe(
        failure_text.TRAINING,
        "Training finished, but the post-processing steps failed. "
        "Affected step(s): repro: OSError: disk full",
        "post_processing",
    )
    assert post is not None
    assert post["code"] == "post_processing"
    assert post["output"] == "repro: OSError: disk full"


@pytest.mark.parametrize("code", sorted(export_runner.EXPORT_ERROR_MESSAGES))
def test_every_export_message_has_its_own_code(code: str) -> None:
    message = export_runner.export_failure_message(RunOutcome(exit_code=1, error_code=code))
    failure = describe(failure_text.EXPORT, message, code)
    assert failure is not None
    assert failure["code"] == f"export_{code}"
    assert failure["output"] is None


def test_an_export_over_its_memory_limit_names_the_limit_and_the_settings() -> None:
    outcome = RunOutcome(
        exit_code=2, error_code="oom", detail={"host_oom": True, "memory_limit_mb": 11_141}
    )
    message = export_runner.export_failure_message(outcome)
    assert "11141 MB" in message
    assert "TRAINING_JOB_MEMORY_HEADROOM_MB" in message
    failure = describe(failure_text.EXPORT, message, "oom")
    assert failure is not None
    assert failure["code"] == "export_host_oom"
    assert failure["detail"]["limit_mb"] == 11_141
    assert failure["output"] is None
    # Without the limit (a GPU OOM, or no cgroup limit) the old sentence stays.
    plain = export_runner.export_failure_message(RunOutcome(exit_code=2, error_code="oom"))
    assert plain == export_runner.EXPORT_ERROR_MESSAGES["oom"]


def test_an_export_launch_failure_is_summarized_from_its_error_code() -> None:
    failure = describe(failure_text.EXPORT, "docker: image not found", "launch_failed")
    assert failure is not None
    assert failure["code"] == "export_launch_failed"
    assert failure["output"] == "docker: image not found"


@pytest.mark.parametrize(
    ("purpose", "stage"),
    sorted(failure_text.RAG_STAGES.items()),
)
@pytest.mark.parametrize("reason", sorted(failure_text.RAG_EXIT_REASONS))
def test_a_rag_container_failure_keeps_stage_reason_and_root_cause(
    purpose: str, stage: str, reason: str
) -> None:
    log = "[INFO] model yukleniyor\nOSError: e5-yok is not a valid model identifier"
    exc = rag_runner.ContainerFailure(
        f"{purpose} container exited with code 1: {reason}.", container_log=log
    )
    failure = describe(failure_text.RAG_INDEX, rag_runner.failure_message(exc))
    assert failure is not None
    assert failure["code"] == f"rag_{stage}_exit"
    assert failure["detail"] == {
        "exit_code": 1,
        "variant": failure_text.RAG_EXIT_REASONS[reason],
    }
    # The root cause first, then the container output; no "Root cause:" label.
    assert failure["output"].startswith("OSError: e5-yok is not a valid model identifier")
    assert failure["output"].endswith(log)
    assert "Root cause" not in failure["output"]


def test_a_provider_specific_rag_reason_stays_in_the_output() -> None:
    exc = rag_runner.ContainerFailure(
        "Indexing container exited with code -9: The training process was terminated by signal 9.."
    )
    failure = describe(failure_text.RAG_INDEX, rag_runner.failure_message(exc))
    assert failure is not None
    assert failure["code"] == "rag_indexing_exit"
    assert "variant" not in failure["detail"]
    assert failure["output"] == "The training process was terminated by signal 9."


def test_records_written_before_the_english_messages_keep_their_code() -> None:
    """Failures stored with the ASCII Turkish sentences and separators (before 2026-12)."""
    runtime = describe(
        failure_text.EVALUATION,
        "Egitim calisma zamani hatasiyla sonlandi.\n\n--- son cikti ---\n[ERROR] boom",
    )
    assert runtime is not None
    assert (runtime["code"], runtime["output"]) == ("runtime", "[ERROR] boom")
    cancelled = describe(
        failure_text.EVALUATION, "Degerlendirme kullanici tarafindan iptal edildi."
    )
    assert cancelled is not None and cancelled["code"] == "evaluation_cancelled"
    rag = describe(
        failure_text.RAG_INDEX,
        "Kok neden: OSError: yok\nIndeksleme konteyneri 1 koduyla sonlandi: calisma zamani hatasi.",
    )
    assert rag is not None
    assert (rag["code"], rag["detail"]) == (
        "rag_indexing_exit",
        {"exit_code": 1, "variant": "runtime"},
    )
    assert rag["output"] == "OSError: yok"
    reported = describe(
        failure_text.TRAINING,
        "Egitim calisma zamani hatasiyla sonlandi. Betigin bildirdigi hata: KeyError: 'x'",
    )
    assert reported is not None
    assert (reported["code"], reported["output"]) == ("runtime", "KeyError: 'x'")


def test_a_rag_exception_without_a_container_is_raw_output() -> None:
    failure = describe(
        failure_text.RAG_EVALUATION, rag_runner.failure_message(ValueError("empty query"))
    )
    assert failure is not None
    assert failure["code"] == "rag_evaluation_failed"
    assert failure["output"] == "ValueError: empty query"


@pytest.mark.parametrize(
    ("kind", "message", "code", "detail", "output"),
    [
        (
            failure_text.EVALUATION,
            "Egitim calisma zamani hatasiyla sonlandi.\n\n--- son cikti ---\n[ERROR] boom",
            "runtime",
            {},
            "[ERROR] boom",
        ),
        (
            failure_text.TRAINING,
            "Egitim calisma zamani hatasiyla sonlandi. Betigin bildirdigi hata: KeyError: 'x'",
            "runtime",
            {},
            "KeyError: 'x'",
        ),
        (
            failure_text.TRAINING,
            "Egitim sureci sinyal 9 ile sonlandi.",
            "killed_by_signal",
            {"signal": 9},
            None,
        ),
        (
            failure_text.RAG_INDEX,
            "Kok neden: OSError: yok\nIndeksleme konteyneri 2 koduyla sonlandi: "
            "bellek yetersiz (OOM).\n--- konteyner ciktisinin sonu ---\nlog",
            "rag_indexing_exit",
            {"exit_code": 2, "variant": "oom"},
            "OSError: yok\n\nlog",
        ),
    ],
)
def test_records_written_before_the_english_translation_keep_their_codes(
    kind: str, message: str, code: str, detail: dict[str, Any], output: str | None
) -> None:
    """Jobs that failed on an older version carry the ASCII Turkish sentences."""
    failure = describe(kind, message)
    assert failure is not None
    assert (failure["code"], failure["detail"], failure["output"]) == (code, detail, output)


# --------------------------------------------------------------------------
# API schemas: `failure` in every response; `error_message` does not change.
# --------------------------------------------------------------------------


def _now() -> datetime:
    return datetime.now(UTC)


def test_the_schemas_serialize_failure_next_to_the_unchanged_message() -> None:
    from app.schemas.evaluation import EvaluationRunOut
    from app.schemas.model import ExportJobOut

    message = evaluation_runner._failure_detail(RUNTIME, ["[ERROR] boom"])
    run = EvaluationRunOut.model_validate(
        {
            "id": uuid4(),
            "suite_id": uuid4(),
            "project_id": uuid4(),
            "status": "failed",
            "is_mock": False,
            "error_message": message,
            "created_at": _now(),
        }
    )
    payload: dict[str, Any] = run.model_dump(mode="json")
    assert payload["error_message"] == message
    assert payload["failure"] == {
        "code": "runtime",
        "message": RUNTIME,
        "detail": {},
        "output": "[ERROR] boom",
    }

    export = ExportJobOut.model_validate(
        {
            "id": uuid4(),
            "project_id": uuid4(),
            "model_version_id": uuid4(),
            "target": "gguf",
            "status": "completed",
            "progress_percent": 100.0,
            "requires_gpu": False,
            "created_at": _now(),
        }
    )
    assert export.model_dump()["failure"] is None


def test_the_export_scrubber_runs_before_the_failure_is_built() -> None:
    """The response layer removes the host path from `error_message`; `failure` is built
    afterwards (a computed field), so the path does not leak into the raw output."""
    from app.api.v1.exports import scrub_host_paths
    from app.schemas.model import ExportJobOut

    item = ExportJobOut.model_validate(
        {
            "id": uuid4(),
            "project_id": uuid4(),
            "model_version_id": uuid4(),
            "target": "gguf",
            "status": "failed",
            "progress_percent": 0.0,
            "requires_gpu": False,
            "created_at": _now(),
            "error_code": "launch_failed",
            "error_message": "cannot open /Users/someone/private/workspace/model.bin",
        }
    )
    item.error_message = scrub_host_paths(item.error_message)
    output = item.model_dump()["failure"]["output"]
    assert "/Users/someone" not in output
    assert output == item.error_message
