"""Is hata ozetleri: kararli kod, ozet cumlesi ve AYRI ham cikti.

Neden var
---------
Egitim, degerlendirme, disa aktarim ve retrieval islerinin `error_message`
alani iki seyi tek metinde tasiyordu: sunucunun ASCII Turkce OZET cumlesi
("Egitim calisma zamani hatasiyla sonlandi.") ve konteynerin ya da betigin
HAM ciktisi ("--- son cikti ---" ayiricisindan sonrasi, yigin izi). Ingilizce
arayuzde ozet Turkce gorunuyor, cikti da ozetle ayni paragrafta akiyordu.

Sozlesme
--------
API her isin yanina `failure: {code, message, detail, output}` koyar:

  - `code`: ozet cumlesinin kararli kodu; arayuz metni
    `jobFailure.<kod>` anahtarindan kurar.
  - `message`: ayni cumlenin ASCII Turkce hali (ceviri yoksa gosterilir).
  - `detail`: cumlenin sayilari (`exit_code`, `signal`...) ve `variant`.
  - `output`: ham cikti (yigin izi, betigin bildirdigi hata, konteyner
    ciktisinin sonu). CEVRILMEZ; arayuz onu ayri bir blokta oldugu gibi
    gosterir.

`error_message` DEGISMEZ: API istemcileri onu okumaya devam eder.

Neden kolon degil de okuma aninda
---------------------------------
Kod, yazicilarin (runner, orphan, export/degerlendirme/retrieval
yurutuculeri, saglayicilar) kullandigi AYNI cumlelerden cikarilir. Boylece
bu degisiklikten ONCE basarisiz olmus isler de cevrilir; yeni bir kolon eski
kayitlarda bos kalirdi. Yazicilardan birine yeni bir sabit cumle eklenirse
`tests/test_server_text_contract.py` onu burada tanimlamayi zorlar: aksi
halde cumle "ham cikti" sanilir ve ozet isin genel koduna duser.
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

# Ozet ile konteyner ciktisini ayiran, yazicilarin kullandigi ayiricilar
# (evaluation_runner._failure_detail, rag_runner.failure_message).
OUTPUT_MARKERS = (
    "\n\n--- son cikti ---\n",
    "\n--- konteyner ciktisinin sonu ---\n",
)
# runner.failure_message: saglayicinin cumlesi + betigin bildirdigi hata.
REPORTED_MARKER = " Betigin bildirdigi hata: "
# rag_runner.failure_message: ciktidaki son istisna satiri, en basta.
ROOT_CAUSE_PREFIX = "Kok neden: "

_PLACEHOLDER = re.compile(r"\{(\w+)\}")


@dataclass(frozen=True, slots=True)
class Sentence:
    """Bir yazicinin kurdugu sabit ozet cumlesi.

    `template`teki `{ad}` yer tutuculari tam sayidir ve `detail`e gecer.
    `summary` verilmisse cumle bir ONEKTIR: arkasindan gelen metin ham
    ciktidir ("Egitim konteyneri baslatilamadi: <istisna>"); ozetin kendisi
    `summary`dir.
    """

    code: str
    template: str
    summary: str | None = None

    @property
    def text(self) -> str:
        """Yer tutucusuz ozet cumlesi; yer tutuculu cumlede bos."""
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


# Saglayici sozlesmesi (compute/base.EXIT_CODE_TO_ERROR): canli okunur.
PROVIDER_SENTENCES = tuple(Sentence(code, message) for code, message in EXIT_CODE_TO_ERROR.values())

SENTENCES: tuple[Sentence, ...] = (
    *PROVIDER_SENTENCES,
    # compute/base.host_oom_message: konteyner host RAM'ini asti (OOMKilled)
    Sentence("host_oom", HOST_OOM_LIMIT_MESSAGE),
    Sentence("host_oom_unlimited", HOST_OOM_MESSAGE),
    # compute/local_process.outcome_for_exit (iptal ve sinyal ayrintisi)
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
    # compute/mock (DEMO kosulari)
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
    # workers/supervision: kosucusu kesilen ya da sahipsiz kalan is
    # (cumleler oradaki sabitlerle AYNI; test_supervision ikisini esitler).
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
    # workers/inference_runner: cikarim oturumu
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
    # workers/inference_benchmark: kapasite olcumu
    Sentence("inference_benchmark_not_ready", "Olcum baslarken oturum hazir degildi."),
    Sentence(
        "inference_benchmark_no_success",
        "Hicbir istek basarili olmadi: ",
        summary="Hicbir istek basarili olmadi.",
    ),
    # workers/instruction_probe: talimat izleme sinamasi
    Sentence("inference_probe_not_ready", "Oturum hazir degil; sinama baslatilamadi."),
    Sentence("inference_probe_no_answer", "Hicbir sinama yanit alamadi; motorun ciktisina bakin."),
    # workers/evaluation_runner
    Sentence("evaluation_failed", "Degerlendirme basarisiz oldu."),
    # services/evaluation.mark_cancelled
    Sentence("evaluation_cancelled", "Degerlendirme kullanici tarafindan iptal edildi."),
    # services/rag: RAG indeksleme ve degerlendirmesi iptali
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
# Is adi ve neden de ASCII Turkcedir; ikisi de koda cevrilir.
RAG_STAGES = {
    "Indeksleme": "indexing",
    "Degerlendirme (sorgu gomme)": "query_embedding",
    "Degerlendirme (yeniden siralama)": "reranking",
}
# rag_runner._EXIT_REASONS'in tersi (sozlesme testi ikisini esitler).
RAG_EXIT_REASONS = {
    "calisma zamani hatasi": "runtime",
    "bellek yetersiz (OOM)": "oom",
    "iptal edildi": "cancelled",
}
_RAG_EXIT = re.compile(
    r"(?P<stage>.+?) konteyneri (?P<exit_code>-?\d+) koduyla sonlandi: (?P<reason>.*)\.",
    re.S,
)

# Cumlesi olmayan (ham metinli) kayitlarin ozeti, isin HATA KODUNDAN.
# Ornek: betigin bildirdigi hata tek basina `error_message`tir; ozet
# `error_code`dan (runtime, data_error...) gelir.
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

# Is turu -> (genel kod, {isin hata kodu: ozet kodu}).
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
    """Kodun ASCII Turkce ozet cumlesi (yer tutucusuz kodlar icin)."""
    for sentence in SENTENCES:
        if sentence.code == code and sentence.text:
            return sentence.text
    return FALLBACK_TEXT.get(code, "")


def produced_codes() -> dict[str, set[str]]:
    """Sunucunun uretebildigi ozet kodlari -> `detail` alanlari (sozlesme icin)."""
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
    """Ozet cumlesi -> (kod, cumle, detay, cumleden sonra kalan ham metin)."""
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
        # Saglayicinin ozgul mesaji (sinyal, iptal ayrintisi) cevrilmez;
        # ham ciktinin basinda kalir.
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
    """`error_message`in kodlu ozeti ve ham ciktisi; mesaj yoksa None."""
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

    # Cumle taninmadi: metnin kendisi ham ciktidir (istisna, betigin
    # bildirdigi hata). Ozet isin hata kodundan.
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
