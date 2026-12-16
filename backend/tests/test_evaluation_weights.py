"""Degerlendirme NEYI olctugunu bilmeli.

Bulunan gercek hata dort halkali bir zincirdi:

  1. Checkpoint `metric_value=None` ile kaydediliyordu (kaydetme ilk
     eval'den once tetiklendiginde).
  2. `_refresh_best_checkpoint` bu kayitlari FILTRELIYOR ve hicbirini
     secmiyordu -> `run.best_checkpoint_id` bos kaliyordu.
  3. `_create_draft_model_version` bu bosu kopyaliyordu -> ModelVersion
     checkpoint'siz olusuyordu, uyari yok.
  4. `evaluate.py` indirecek bir sey bulamayinca SESSIZCE taban modele
     dusuyor ve sonucu ince ayarli modelin sonucuymus gibi raporluyordu.

Canli kanit: egitim `eval/accuracy 0.5366` raporlarken degerlendirme
`accuracy 0.0` dedi; tahminlerin hepsi `LABEL_1` cikti - transformers'in
varsayilan yer tutucusu. 18 model versiyonunun 14'u checkpoint'sizdi.
"""

from __future__ import annotations

import inspect
import uuid

import pytest
from app.core.errors import ConflictError
from app.services.evaluation import assert_has_weights


class _Version:
    def __init__(self, checkpoint_id: uuid.UUID | None) -> None:
        self.source_checkpoint_id = checkpoint_id


# --- Halka 3/4: tiklama aninda red -----------------------------------------


def test_a_version_without_a_checkpoint_is_refused() -> None:
    """Yanlis bir sayi uretmektense hicbir sey uretmemek dogrudur."""
    with pytest.raises(ConflictError) as error:
        assert_has_weights(_Version(None))
    assert error.value.code == "version_without_checkpoint"


def test_the_refusal_explains_what_to_do() -> None:
    """Kod tek basina yetmez; kullanici NE YAPACAGINI bilmeli."""
    with pytest.raises(ConflictError) as error:
        assert_has_weights(_Version(None))
    message = str(error.value)
    assert "checkpoint" in message.lower()
    assert "yeniden" in message.lower() or "geri" in message.lower()


def test_a_version_with_a_checkpoint_passes() -> None:
    assert assert_has_weights(_Version(uuid.uuid4())) is None


def test_a_deleted_checkpoint_is_also_refused() -> None:
    """Baglanti kalir, nesne gider.

    Disk temizligi veya retention politikasi checkpoint'i silebilir;
    `source_checkpoint_id` yine dolu kalir. Canli yasandi: temizlikten
    sonra baslatilan degerlendirme kuyruga alindi, konteyner basladi ve
    hata ancak orada cikti. Kontrol tiklama aninda yapilmali.
    """
    from app.services import evaluation

    source = inspect.getsource(evaluation.assert_weights_present)
    assert "deleted_at is not None" in source
    assert "checkpoint_deleted" in source


def test_the_guard_runs_before_the_run_is_queued() -> None:
    """Kontrol kuyruga almadan ONCE yapilmali.

    Kuyruga alinip konteynerde patlamak da 'sessizce yanlis olcmek'ten
    iyidir ama kullaniciyi bekletir. Kontrol `create_evaluation_run`
    icinde, `session.add` satirindan ONCE durmali.
    """
    from app.services import evaluation

    source = inspect.getsource(evaluation._create_target_run)
    assert "assert_weights_present(session, version)" in source
    assert source.index("assert_weights_present") < source.index("session.add")


# --- Halka 4: kosturucu sessizce baska modeli olcmemeli ---------------------


def _evaluator_source() -> str:
    return (
        __import__("pathlib")
        .Path(__file__)
        .parents[2]
        .joinpath("training/evaluation/evaluate.py")
        .read_text()
    )


def _function_body(name: str) -> str:
    """Bir fonksiyonun GOVDESI, docstring'i cikarilmis halde.

    Dosyanin tamamina bakmak yanilticidir: `resolve_weights`in
    docstring'i eski kusurlu satirlari ALINTILIYOR (neden degistigini
    anlatmak icin). Test o alintiyi "hata hala duruyor" sanmamali.
    """
    import ast

    tree = ast.parse(_evaluator_source())
    node = next(n for n in ast.walk(tree) if isinstance(n, ast.FunctionDef) and n.name == name)
    body = node.body[1:] if ast.get_docstring(node) else node.body
    return "\n".join(ast.unparse(stmt) for stmt in body)


def test_the_evaluator_never_falls_back_to_the_base_model_silently() -> None:
    """Uc gorev tipi uc FARKLI sekilde dusuyordu; hepsi tek sozlesmede.

    - siniflandirma: `adapter_dir.exists() else spec["base_model"]`
    - ASR:           `spec.get("base_model") or str(adapter_dir)`
    - LLM:           adapter yoksa sessizce taban model

    Artik uctu de `resolve_weights` uzerinden gecer ve checkpoint
    ISTENIP inmediyse RuntimeError atar.
    """
    classification = _function_body("evaluate_classification")
    asr = _function_body("evaluate_asr")
    llm = _function_body("load_model_and_tokenizer")

    # Eski kusurlu kaliplar GOVDELERDE yok
    assert "adapter_dir.exists()" not in classification
    assert "spec.get('base_model') or str(adapter_dir)" not in asr
    # Ucu de ayni sozlesmeden geciyor
    for body in (classification, asr, llm):
        assert "resolve_weights" in body


def test_a_missing_download_raises_instead_of_measuring_something_else() -> None:
    body = _function_body("resolve_weights")
    assert "raise RuntimeError" in body
    assert "Checkpoint indirilemedi" in body


def test_measuring_the_base_model_on_purpose_is_written_down() -> None:
    """Checkpoint HIC istenmediyse taban model olculur - ama sessizce degil."""
    body = _function_body("resolve_weights")
    assert "TABAN MODEL olculuyor" in body
    assert "TEMSIL ETMEZ" in body
