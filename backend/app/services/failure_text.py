"""Job failure summaries: a stable code, a summary sentence and SEPARATE raw output.

Why it exists
-------------
The `error_message` field of training, evaluation, export and retrieval jobs
carries two things in one text: the server's SUMMARY sentence ("Training exited
with a runtime error.") and the RAW output of the container or script (everything
after the "--- last output ---" separator, a stack trace). The summary used to be
ASCII Turkish and showed up in Turkish in the English UI, and the output ran on in
the same paragraph as the summary.

Contract
--------
The API puts `failure: {code, message, detail, output}` next to every job:

  - `code`: the stable code of the summary sentence; the UI builds the text
    from the `jobFailure.<code>` key.
  - `message`: the server's text of the same sentence (shown if there is no
    translation; for an old record, the text as it was stored).
  - `detail`: the sentence's numbers (`exit_code`, `signal`...) and `variant`.
  - `output`: the raw output (stack trace, the error the script reported, the
    tail of the container output). NOT TRANSLATED; the UI shows it as is in a
    separate block.

`error_message` DOES NOT CHANGE: API clients keep reading it.

Why at read time and not a column
---------------------------------
The code is derived from the SAME sentences the writers use (runner, orphan,
export/evaluation/retrieval executors, providers). That way jobs that failed
BEFORE this change are translated too; a new column would stay empty on old
records. The ASCII Turkish sentences written before the English translation
(2026-12) stay recognised through `LEGACY_SENTENCES` and the legacy markers.
If a new fixed sentence is added to one of the writers,
`tests/test_server_text_contract.py` forces it to be defined here: otherwise the
sentence is taken for "raw output" and the summary falls back to the job's
generic code.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from functools import cache
from typing import Any

from app.compute.base import EXIT_CODE_TO_ERROR, HOST_OOM_LIMIT_MESSAGE, HOST_OOM_MESSAGE

TRAINING = "training"
EVALUATION = "evaluation"
EXPORT = "export"
RAG_INDEX = "rag_index"
RAG_EVALUATION = "rag_evaluation"
INFERENCE = "inference"
KINDS = (TRAINING, EVALUATION, EXPORT, RAG_INDEX, RAG_EVALUATION, INFERENCE)

# Separators the writers use between the summary and the container output
# (evaluation_runner._failure_detail, rag_runner.failure_message).
OUTPUT_MARKERS = (
    "\n\n--- last output ---\n",
    "\n--- end of container output ---\n",
    # Written before the English translation (job records from older versions).
    "\n\n--- son cikti ---\n",
    "\n--- konteyner ciktisinin sonu ---\n",
)
# runner.failure_message: the provider's sentence + the error the script reported
# (the second one is the pre-translation form).
REPORTED_MARKERS = (" Error reported by the script: ", " Betigin bildirdigi hata: ")
# rag_runner.failure_message: the last exception line of the output, at the very start.
ROOT_CAUSE_PREFIXES = ("Root cause: ", "Kok neden: ")

_PLACEHOLDER = re.compile(r"\{(\w+)\}")


@dataclass(frozen=True, slots=True)
class Sentence:
    """A fixed summary sentence built by a writer.

    The `{name}` placeholders in `template` are integers and go into `detail`.
    If `summary` is given, the sentence is a PREFIX: the text after it is raw
    output ("Egitim konteyneri baslatilamadi: <exception>"); the summary itself
    is `summary`.
    """

    code: str
    template: str
    summary: str | None = None

    @property
    def text(self) -> str:
        """Summary sentence without placeholders; empty for a sentence with placeholders."""
        if self.summary is not None:
            return self.summary
        return "" if _PLACEHOLDER.search(self.template) else self.template


def _compile(sentence: Sentence) -> re.Pattern[str]:
    parts = _PLACEHOLDER.split(sentence.template)
    pattern = "".join(
        re.escape(part) if index % 2 == 0 else rf"(?P<{part}>-?\d+)"
        for index, part in enumerate(parts)
    )
    if sentence.summary is not None:
        pattern += r"(?P<_rest>.*)"
    return re.compile(pattern, re.S)


# Provider contract (compute/base.EXIT_CODE_TO_ERROR): read live.
PROVIDER_SENTENCES = tuple(Sentence(code, message) for code, message in EXIT_CODE_TO_ERROR.values())

SENTENCES: tuple[Sentence, ...] = (
    *PROVIDER_SENTENCES,
    # compute/base.host_oom_message: the container exceeded host RAM (OOMKilled)
    Sentence("host_oom", HOST_OOM_LIMIT_MESSAGE),
    Sentence("host_oom_unlimited", HOST_OOM_MESSAGE),
    # compute/local_process.outcome_for_exit (cancellation and signal detail)
    Sentence(
        "cancel_forced",
        "Training was cancelled, but the process did not exit cleanly (no exit within "
        "{grace_seconds} s, force-killed); the checkpoint at cancellation may not have "
        "been written. The last uploaded checkpoint is valid.",
    ),
    Sentence(
        "cancel_signal",
        "Training was cancelled, but the process did not exit cleanly (terminated by "
        "signal {signal}); the checkpoint at cancellation may not have been written. "
        "The last uploaded checkpoint is valid.",
    ),
    Sentence(
        "cancel_crashed",
        "The training process crashed during cancellation (exit code {exit_code}); the "
        "cancellation checkpoint may not have been written.",
    ),
    Sentence("killed_by_signal", "The training process was terminated by signal {signal}."),
    Sentence("process_not_found", "Process not found."),
    # compute/mock (DEMO runs)
    Sentence("cancelled", "Mock run cancelled."),
    Sentence("process_not_found", "Run not found."),
    # workers/runner, services/orphan, services/training_jobs
    Sentence("training_failed", "Training failed."),
    Sentence("cancelled_in_queue", "Cancelled while queued."),
    Sentence("cancelled_after_orphan", "Cancelled after the worker connection was lost."),
    Sentence("orphaned", "Worker heartbeat stopped. You can resume from the last checkpoint."),
    Sentence(
        "queue_lost",
        "The job lost its queue entry a second time and no worker picked it up. "
        "Check the state of Redis and the GPU worker, then restart the job.",
    ),
    Sentence(
        "training_launch_failed",
        "The training container could not be started: ",
        summary="The training container could not be started.",
    ),
    Sentence(
        "post_processing",
        "Training finished, but the post-processing steps failed. Affected step(s): ",
        summary="Training finished, but the post-processing steps failed.",
    ),
    # workers/supervision: a job whose runner was cut off or that was left orphaned
    # (the sentences are the SAME as the constants there; test_supervision checks both).
    Sentence(
        "worker_stopped",
        "The worker was stopped (restart or update); training was interrupted. "
        "You can resume from the last checkpoint.",
    ),
    Sentence(
        "unsupervised_stopped",
        "No worker was running this training; the orphaned training was stopped. "
        "You can resume from the last checkpoint.",
    ),
    Sentence(
        "training_timeout",
        "Training exceeded its {hours}-hour limit and was stopped "
        "(TRAINING_JOB_TIMEOUT_HOURS). You can resume from the last checkpoint.",
    ),
    Sentence(
        "job_worker_stopped",
        "The worker was stopped (restart or update); the job was interrupted. Start it again.",
    ),
    Sentence(
        "job_unsupervised",
        "No worker was running this job; the orphaned job was stopped. Start it again.",
    ),
    Sentence(
        "job_timeout", "The job exceeded its {hours}-hour limit and was stopped. Start it again."
    ),
    Sentence(
        "disk_full",
        "Disk usage reached {percent}%, above the runtime stop threshold ({threshold}%, "
        "DISK_RUNTIME_STOP_PERCENT); training was stopped after writing a checkpoint. "
        "Free some space and resume from the last checkpoint.",
    ),
    Sentence(
        "runner_error",
        "The worker running this training hit an unexpected error; training was stopped. "
        "You can resume from the last checkpoint.",
    ),
    Sentence(
        "job_runner_error",
        "The worker running this job hit an unexpected error; the job was stopped. Start it again.",
    ),
    # workers/inference_runner: inference session
    Sentence(
        "inference_launch_failed",
        "The inference engine could not be started: ",
        summary="The inference engine could not be started.",
    ),
    Sentence(
        "inference_startup_timeout",
        "The inference engine was not ready within {seconds} s and was stopped.",
    ),
    Sentence(
        "inference_exited",
        "The inference engine exited before it was ready. See the engine output for details.",
    ),
    Sentence(
        "inference_crashed",
        "The inference engine exited while running. See the engine output for details.",
    ),
    # workers/inference_benchmark: capacity measurement
    Sentence(
        "inference_benchmark_not_ready", "The session was not ready when the benchmark started."
    ),
    Sentence(
        "inference_benchmark_no_success",
        "No request succeeded: ",
        summary="No request succeeded.",
    ),
    # workers/instruction_probe: instruction-following probe
    Sentence("inference_probe_not_ready", "The session is not ready; the probe could not start."),
    Sentence("inference_probe_no_answer", "No probe got an answer; check the engine output."),
    # workers/evaluation_runner
    Sentence("evaluation_failed", "Evaluation failed."),
    # services/evaluation.mark_cancelled
    Sentence("evaluation_cancelled", "The evaluation was cancelled by the user."),
    # services/rag: cancellation of RAG indexing and its evaluation
    Sentence("rag_index_cancelled", "Indexing was cancelled by the user."),
    Sentence("rag_evaluation_cancelled", "Retrieval evaluation was cancelled by the user."),
    # workers/export_runner (EXPORT_ERROR_MESSAGES), services/orphan
    Sentence("export_runtime", "Export exited with a runtime error. See the log for details."),
    Sentence("export_oom", "Memory ran out during the export (OOM)."),
    Sentence(
        "export_host_oom",
        "Memory ran out during the export: it went over its {limit_mb} MB limit. Free memory "
        "on the machine or raise the limit (TRAINING_JOB_MEMORY_HEADROOM_MB, "
        "TRAINING_JOB_MEMORY_LIMIT_MB).",
    ),
    Sentence("export_cancelled", "Export was cancelled by the user."),
    Sentence("export_failed", "Export failed."),
    Sentence(
        "export_orphaned",
        "The worker running the export stopped responding and the job never finished. "
        "You can restart it.",
    ),
)

# The ASCII Turkish sentences the writers above wrote before the English
# translation (2026-12). Job records from older versions still carry them; they
# keep their codes. Only read: no writer produces them any more.
LEGACY_SENTENCES: tuple[Sentence, ...] = (
    Sentence("runtime", "Egitim calisma zamani hatasiyla sonlandi."),
    Sentence("oom", "GPU bellegi yetersiz (OOM)."),
    Sentence("cancelled", "Egitim kullanici tarafindan iptal edildi."),
    Sentence(
        "host_oom", "Konteyner host RAM sinirini ({limit_mb} MB) asti ve durduruldu (OOMKilled)."
    ),
    Sentence(
        "host_oom_unlimited", "Host'un RAM'i yetmedi; cekirdek konteyneri durdurdu (OOMKilled)."
    ),
    Sentence(
        "cancel_forced",
        "Egitim iptal edildi ancak surec temiz cikis yapmadi ({grace_seconds} sn icinde "
        "cikmadi, zorla sonlandirildi); iptal anindaki checkpoint yazilmamis olabilir. "
        "Son yuklenen checkpoint gecerlidir.",
    ),
    Sentence(
        "cancel_signal",
        "Egitim iptal edildi ancak surec temiz cikis yapmadi (sinyal {signal} ile "
        "sonlandi); iptal anindaki checkpoint yazilmamis olabilir. Son yuklenen "
        "checkpoint gecerlidir.",
    ),
    Sentence(
        "cancel_crashed",
        "Iptal sirasinda egitim sureci hatayla coktu (cikis kodu {exit_code}); iptal "
        "checkpoint'i yazilmamis olabilir.",
    ),
    Sentence("killed_by_signal", "Egitim sureci sinyal {signal} ile sonlandi."),
    Sentence("process_not_found", "Process bulunamadi."),
    Sentence("cancelled", "Mock calistirma iptal edildi."),
    Sentence("process_not_found", "Run bulunamadi."),
    Sentence("training_failed", "Egitim basarisiz oldu."),
    Sentence("cancelled_in_queue", "Kuyruktayken iptal edildi."),
    Sentence("cancelled_after_orphan", "Worker baglantisi koptuktan sonra iptal edildi."),
    Sentence(
        "training_launch_failed",
        "Egitim konteyneri baslatilamadi: ",
        summary="Egitim konteyneri baslatilamadi.",
    ),
    Sentence(
        "post_processing",
        "Egitim tamamlandi ancak son-islem adimlari basarisiz oldu. Etkilenen adim(lar): ",
        summary="Egitim tamamlandi ancak son-islem adimlari basarisiz oldu.",
    ),
    Sentence(
        "worker_stopped",
        "Worker durduruldu (yeniden baslatma ya da guncelleme); egitim yarida kesildi. "
        "Son checkpoint'ten devam edebilirsiniz.",
    ),
    Sentence(
        "unsupervised_stopped",
        "Egitimin kosucusu (worker) yoktu; sahipsiz kalan egitim durduruldu. "
        "Son checkpoint'ten devam edebilirsiniz.",
    ),
    Sentence(
        "training_timeout",
        "Egitim {hours} saatlik sure sinirini asti ve durduruldu "
        "(TRAINING_JOB_TIMEOUT_HOURS). Son checkpoint'ten devam edebilirsiniz.",
    ),
    Sentence(
        "job_worker_stopped",
        "Worker durduruldu (yeniden baslatma ya da guncelleme); is yarida kesildi. "
        "Yeniden baslatin.",
    ),
    Sentence(
        "job_unsupervised",
        "Isin kosucusu (worker) yoktu; sahipsiz kalan is durduruldu. Yeniden baslatin.",
    ),
    Sentence(
        "job_timeout", "Is {hours} saatlik sure sinirini asti ve durduruldu. Yeniden baslatin."
    ),
    Sentence(
        "disk_full",
        "Disk dolulugu %{percent} ile kosu sirasindaki durdurma esigini (%{threshold}, "
        "DISK_RUNTIME_STOP_PERCENT) asti; egitim checkpoint yazilarak durduruldu. "
        "Yer acip son checkpoint'ten devam edebilirsiniz.",
    ),
    Sentence(
        "runner_error",
        "Egitimin kosucusu beklenmedik bir hatayla durdu; egitim durduruldu. "
        "Son checkpoint'ten devam edebilirsiniz.",
    ),
    Sentence(
        "job_runner_error",
        "Isin kosucusu beklenmedik bir hatayla durdu; is durduruldu. Yeniden baslatin.",
    ),
    Sentence(
        "inference_launch_failed",
        "Cikarim motoru baslatilamadi: ",
        summary="Cikarim motoru baslatilamadi.",
    ),
    Sentence(
        "inference_startup_timeout",
        "Cikarim motoru {seconds} sn icinde hazir olmadi; durduruldu.",
    ),
    Sentence(
        "inference_exited",
        "Cikarim motoru hazir olmadan kapandi. Ayrinti icin motorun ciktisina bakin.",
    ),
    Sentence(
        "inference_crashed",
        "Cikarim motoru calisirken kapandi. Ayrinti icin motorun ciktisina bakin.",
    ),
    Sentence("inference_benchmark_not_ready", "Olcum baslarken oturum hazir degildi."),
    Sentence(
        "inference_benchmark_no_success",
        "Hicbir istek basarili olmadi: ",
        summary="Hicbir istek basarili olmadi.",
    ),
    Sentence("inference_probe_not_ready", "Oturum hazir degil; sinama baslatilamadi."),
    Sentence("inference_probe_no_answer", "Hicbir sinama yanit alamadi; motorun ciktisina bakin."),
    Sentence("evaluation_failed", "Degerlendirme basarisiz oldu."),
    Sentence("rag_index_cancelled", "Indeksleme kullanici tarafindan iptal edildi."),
    Sentence(
        "rag_evaluation_cancelled", "Retrieval degerlendirmesi kullanici tarafindan iptal edildi."
    ),
    Sentence(
        "export_runtime",
        "Disa aktarim calisma zamani hatasiyla sonlandi. Ayrinti icin log'a bakin.",
    ),
    Sentence("export_oom", "Disa aktarim sirasinda bellek yetersiz kaldi (OOM)."),
    Sentence("export_cancelled", "Disa aktarim kullanici tarafindan iptal edildi."),
    Sentence("export_failed", "Disa aktarim basarisiz oldu."),
    # services/orphan and services/evaluation: written before the English messages
    Sentence("orphaned", "Worker heartbeat'i kesildi. Son checkpoint'ten devam edebilirsiniz."),
    Sentence(
        "queue_lost",
        "Is kuyruk kaydini ikinci kez kaybetti ve hicbir worker tarafindan alinmadi. "
        "Redis ve GPU worker'inin durumunu kontrol edip isi yeniden baslatin.",
    ),
    Sentence("evaluation_cancelled", "Degerlendirme kullanici tarafindan iptal edildi."),
    Sentence(
        "export_orphaned",
        "Export isini yuruten worker yanit vermedi ve is hicbir zaman tamamlanmadi. "
        "Yeniden baslatabilirsiniz.",
    ),
)

# workers/rag_runner: "{purpose} container exited with code {code}: {reason}."
# The job name and reason are mapped to codes.
RAG_STAGES = {
    "Indexing": "indexing",
    "Evaluation (query embedding)": "query_embedding",
    "Evaluation (reranking)": "reranking",
}
# Inverse of rag_runner._EXIT_REASONS (the contract test checks they match).
RAG_EXIT_REASONS = {
    "runtime error": "runtime",
    "out of memory (OOM)": "oom",
    "cancelled": "cancelled",
}
_RAG_EXIT = re.compile(
    r"(?P<stage>.+?) container exited with code (?P<exit_code>-?\d+): (?P<reason>.*)\.",
    re.S,
)
# The same sentence written in ASCII Turkish before the English translation:
# "{purpose} konteyneri {kod} koduyla sonlandi: {neden}."
LEGACY_RAG_STAGES = {
    "Indeksleme": "indexing",
    "Degerlendirme (sorgu gomme)": "query_embedding",
    "Degerlendirme (yeniden siralama)": "reranking",
}
LEGACY_RAG_EXIT_REASONS = {
    "calisma zamani hatasi": "runtime",
    "bellek yetersiz (OOM)": "oom",
    "iptal edildi": "cancelled",
}
_LEGACY_RAG_EXIT = re.compile(
    r"(?P<stage>.+?) konteyneri (?P<exit_code>-?\d+) koduyla sonlandi: (?P<reason>.*)\.",
    re.S,
)

# Summary for records without a sentence (raw text), from the job's ERROR CODE.
# Example: the error the script reported is the whole `error_message` on its own;
# the summary comes from `error_code` (runtime, data_error...).
FALLBACK_TEXT = {
    "data_error": "The training script reported a data error.",
    "non_finite_loss": (
        "The loss or gradient is not finite (NaN/inf); training was stopped because the "
        "weights broke."
    ),
    "validation": "The training configuration could not be validated.",
    "infrastructure": "The job could not complete because of an infrastructure error.",
    "export_launch_failed": "The export container could not be started.",
    "rag_index_failed": "Indexing failed.",
    "rag_evaluation_failed": "The retrieval evaluation failed.",
    "inference_failed": "The inference session failed.",
}

# Job kind -> (generic code, {job error code: summary code}).
FALLBACK_BY_KIND: dict[str, tuple[str, dict[str, str]]] = {
    TRAINING: (
        "training_failed",
        {
            "runtime": "runtime",
            "oom": "oom",
            "host_oom": "host_oom",
            "cancelled": "cancelled",
            "data_error": "data_error",
            "non_finite_loss": "non_finite_loss",
            "validation": "validation",
            "infrastructure": "infrastructure",
            "orphaned": "orphaned",
            "post_processing": "post_processing",
            "disk_full": "disk_full",
        },
    ),
    EXPORT: (
        "export_failed",
        {
            "runtime": "export_runtime",
            "oom": "export_oom",
            "cancelled": "export_cancelled",
            "orphaned": "export_orphaned",
            "launch_failed": "export_launch_failed",
            "infrastructure": "infrastructure",
        },
    ),
    EVALUATION: ("evaluation_failed", {}),
    RAG_INDEX: ("rag_index_failed", {}),
    RAG_EVALUATION: ("rag_evaluation_failed", {}),
    INFERENCE: ("inference_failed", {"infrastructure": "infrastructure"}),
}


@cache
def _patterns() -> tuple[tuple[Sentence, re.Pattern[str]], ...]:
    return tuple((sentence, _compile(sentence)) for sentence in (*SENTENCES, *LEGACY_SENTENCES))


def code_text(code: str) -> str:
    """The code's summary sentence (for codes without placeholders)."""
    for sentence in SENTENCES:
        if sentence.code == code and sentence.text:
            return sentence.text
    return FALLBACK_TEXT.get(code, "")


def produced_codes() -> dict[str, set[str]]:
    """Summary codes the server can produce -> `detail` fields (for the contract)."""
    codes: dict[str, set[str]] = {}
    for sentence in SENTENCES:
        codes.setdefault(sentence.code, set()).update(_PLACEHOLDER.findall(sentence.template))
    for stage in RAG_STAGES.values():
        codes[f"rag_{stage}_exit"] = {"exit_code"}
    for fallback, mapping in FALLBACK_BY_KIND.values():
        for code in (fallback, *mapping.values()):
            codes.setdefault(code, set())
    return codes


def _join(*parts: str | None) -> str | None:
    kept = [part.strip() for part in parts if part and part.strip()]
    return "\n\n".join(kept) or None


def recognize(head: str) -> tuple[str, str, dict[str, Any], str | None] | None:
    """Summary sentence -> (code, sentence, detail, raw text left after the sentence)."""
    for sentence, pattern in _patterns():
        found = pattern.fullmatch(head)
        if found is None:
            continue
        groups = found.groupdict()
        rest = groups.pop("_rest", None)
        detail: dict[str, Any] = {name: int(value) for name, value in groups.items()}
        return sentence.code, sentence.text or head, detail, rest
    for pattern, stages, reasons in (
        (_RAG_EXIT, RAG_STAGES, RAG_EXIT_REASONS),
        (_LEGACY_RAG_EXIT, LEGACY_RAG_STAGES, LEGACY_RAG_EXIT_REASONS),
    ):
        rag = pattern.fullmatch(head)
        if rag is None or rag["stage"] not in stages:
            continue
        detail = {"exit_code": int(rag["exit_code"])}
        reason = reasons.get(rag["reason"])
        if reason is not None:
            detail["variant"] = reason
        # The provider's specific message (signal, cancellation detail) is not
        # translated; it stays at the start of the raw output.
        return (
            f"rag_{stages[rag['stage']]}_exit",
            head,
            detail,
            (None if reason is not None else rag["reason"]),
        )
    return None


def describe(
    kind: str, message: str | None, error_code: str | None = None
) -> dict[str, Any] | None:
    """Coded summary and raw output of `error_message`; None if there is no message."""
    text = (message or "").strip()
    if not text:
        return None
    head, output = text, None
    for marker in OUTPUT_MARKERS:
        if marker in head:
            head, _, output = head.partition(marker)
            break
    head = head.strip()
    root_cause = None
    for prefix in ROOT_CAUSE_PREFIXES:
        if head.startswith(prefix):
            first, _, head = head.partition("\n")
            root_cause = first.removeprefix(prefix)
            head = head.strip()
            break

    found = recognize(head)
    for marker in REPORTED_MARKERS:
        if found is not None or marker not in head:
            continue
        provider, _, reported = head.partition(marker)
        recognized = recognize(provider.strip())
        if recognized is not None:
            code, summary, detail, rest = recognized
            found = code, summary, detail, _join(rest, reported)
    if found is not None:
        code, summary, detail, rest = found
        return {
            "code": code,
            "message": summary,
            "detail": detail,
            "output": _join(root_cause, rest, output),
        }

    # The sentence was not recognised: the text itself is the raw output (exception,
    # the error the script reported). The summary comes from the job's error code.
    fallback, by_code = FALLBACK_BY_KIND.get(kind, ("training_failed", {}))
    code = by_code.get(error_code or "", fallback)
    return {
        "code": code,
        "message": code_text(code),
        "detail": {},
        "output": _join(root_cause, head, output),
    }


__all__ = [
    "EVALUATION",
    "EXPORT",
    "KINDS",
    "RAG_EVALUATION",
    "RAG_INDEX",
    "SENTENCES",
    "TRAINING",
    "describe",
    "produced_codes",
    "recognize",
]
