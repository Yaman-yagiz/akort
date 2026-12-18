"""Job failure summaries: a stable code, a summary sentence and SEPARATE raw output.

Why it exists
-------------
The `error_message` field of training, evaluation, export and retrieval jobs
carried two things in one text: the server's ASCII Turkish SUMMARY sentence
("Egitim calisma zamani hatasiyla sonlandi.") and the RAW output of the container
or script (everything after the "--- son cikti ---" separator, a stack trace). In
the English UI the summary showed up in Turkish, and the output ran on in the same
paragraph as the summary.

Contract
--------
The API puts `failure: {code, message, detail, output}` next to every job:

  - `code`: the stable code of the summary sentence; the UI builds the text
    from the `jobFailure.<code>` key.
  - `message`: the ASCII Turkish form of the same sentence (shown if there is no
    translation).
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
records. If a new fixed sentence is added to one of the writers,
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
    "\n\n--- son cikti ---\n",
    "\n--- konteyner ciktisinin sonu ---\n",
)
# runner.failure_message: the provider's sentence + the error the script reported.
REPORTED_MARKER = " Betigin bildirdigi hata: "
# rag_runner.failure_message: the last exception line of the output, at the very start.
ROOT_CAUSE_PREFIX = "Kok neden: "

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
    # compute/mock (DEMO runs)
    Sentence("cancelled", "Mock calistirma iptal edildi."),
    Sentence("process_not_found", "Run bulunamadi."),
    # workers/runner, services/orphan, services/training_jobs
    Sentence("training_failed", "Egitim basarisiz oldu."),
    Sentence("cancelled_in_queue", "Kuyruktayken iptal edildi."),
    Sentence("cancelled_after_orphan", "Worker baglantisi koptuktan sonra iptal edildi."),
    Sentence("orphaned", "Worker heartbeat'i kesildi. Son checkpoint'ten devam edebilirsiniz."),
    Sentence(
        "queue_lost",
        "Is kuyruk kaydini ikinci kez kaybetti ve hicbir worker tarafindan alinmadi. "
        "Redis ve GPU worker'inin durumunu kontrol edip isi yeniden baslatin.",
    ),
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
    # workers/supervision: a job whose runner was cut off or that was left orphaned
    # (the sentences are the SAME as the constants there; test_supervision checks both).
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
    # workers/inference_runner: inference session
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
    # workers/inference_benchmark: capacity measurement
    Sentence("inference_benchmark_not_ready", "Olcum baslarken oturum hazir degildi."),
    Sentence(
        "inference_benchmark_no_success",
        "Hicbir istek basarili olmadi: ",
        summary="Hicbir istek basarili olmadi.",
    ),
    # workers/instruction_probe: instruction-following probe
    Sentence("inference_probe_not_ready", "Oturum hazir degil; sinama baslatilamadi."),
    Sentence("inference_probe_no_answer", "Hicbir sinama yanit alamadi; motorun ciktisina bakin."),
    # workers/evaluation_runner
    Sentence("evaluation_failed", "Degerlendirme basarisiz oldu."),
    # services/evaluation.mark_cancelled
    Sentence("evaluation_cancelled", "Degerlendirme kullanici tarafindan iptal edildi."),
    # services/rag: cancellation of RAG indexing and its evaluation
    Sentence("rag_index_cancelled", "Indeksleme kullanici tarafindan iptal edildi."),
    Sentence(
        "rag_evaluation_cancelled", "Retrieval degerlendirmesi kullanici tarafindan iptal edildi."
    ),
    # workers/export_runner (EXPORT_ERROR_MESSAGES), services/orphan
    Sentence(
        "export_runtime",
        "Disa aktarim calisma zamani hatasiyla sonlandi. Ayrinti icin log'a bakin.",
    ),
    Sentence("export_oom", "Disa aktarim sirasinda bellek yetersiz kaldi (OOM)."),
    Sentence("export_cancelled", "Disa aktarim kullanici tarafindan iptal edildi."),
    Sentence("export_failed", "Disa aktarim basarisiz oldu."),
    Sentence(
        "export_orphaned",
        "Export isini yuruten worker yanit vermedi ve is hicbir zaman tamamlanmadi. "
        "Yeniden baslatabilirsiniz.",
    ),
)

# workers/rag_runner: "{purpose} konteyneri {kod} koduyla sonlandi: {neden}."
# The job name and reason are ASCII Turkish too; both are mapped to codes.
RAG_STAGES = {
    "Indeksleme": "indexing",
    "Degerlendirme (sorgu gomme)": "query_embedding",
    "Degerlendirme (yeniden siralama)": "reranking",
}
# Inverse of rag_runner._EXIT_REASONS (the contract test checks they match).
RAG_EXIT_REASONS = {
    "calisma zamani hatasi": "runtime",
    "bellek yetersiz (OOM)": "oom",
    "iptal edildi": "cancelled",
}
_RAG_EXIT = re.compile(
    r"(?P<stage>.+?) konteyneri (?P<exit_code>-?\d+) koduyla sonlandi: (?P<reason>.*)\.",
    re.S,
)

# Summary for records without a sentence (raw text), from the job's ERROR CODE.
# Example: the error the script reported is the whole `error_message` on its own;
# the summary comes from `error_code` (runtime, data_error...).
FALLBACK_TEXT = {
    "data_error": "Egitim betigi bir veri hatasi bildirdi.",
    "non_finite_loss": (
        "Kayip ya da gradyan sonlu degil (NaN/inf); agirliklar bozuldugu icin egitim durduruldu."
    ),
    "validation": "Egitim yapilandirmasi dogrulanamadi.",
    "infrastructure": "Is altyapi hatasi nedeniyle tamamlanamadi.",
    "export_launch_failed": "Disa aktarim konteyneri baslatilamadi.",
    "rag_index_failed": "Indeksleme basarisiz oldu.",
    "rag_evaluation_failed": "Retrieval degerlendirmesi basarisiz oldu.",
    "inference_failed": "Cikarim oturumu basarisiz oldu.",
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
    return tuple((sentence, _compile(sentence)) for sentence in SENTENCES)


def code_text(code: str) -> str:
    """The code's ASCII Turkish summary sentence (for codes without placeholders)."""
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
    rag = _RAG_EXIT.fullmatch(head)
    if rag is not None and rag["stage"] in RAG_STAGES:
        detail = {"exit_code": int(rag["exit_code"])}
        reason = RAG_EXIT_REASONS.get(rag["reason"])
        if reason is not None:
            detail["variant"] = reason
        # The provider's specific message (signal, cancellation detail) is not
        # translated; it stays at the start of the raw output.
        return (
            f"rag_{RAG_STAGES[rag['stage']]}_exit",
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
    if head.startswith(ROOT_CAUSE_PREFIX):
        first, _, head = head.partition("\n")
        root_cause = first.removeprefix(ROOT_CAUSE_PREFIX)
        head = head.strip()

    found = recognize(head)
    if found is None and REPORTED_MARKER in head:
        provider, _, reported = head.partition(REPORTED_MARKER)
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
