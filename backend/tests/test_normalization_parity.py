"""Ayni ayar iki hatta da okunmali.

`turkish_normalization` EGITIM betigine baglanmis, ayri DEGERLENDIRME
hattina baglanmamisti. Sonuc: ayni veri icin egitim bir WER, ayri
degerlendirme baska bir WER uretirdi ve kullanicinin farki aciklamasinin
yolu olmazdi.

Bu, projede defalarca kovalanan hata sinifinin kendisidir - ve bu kez
onu ben urettim.
"""

from __future__ import annotations

import ast
import inspect
import textwrap
from pathlib import Path

from app.services.evaluation import score_asr
from app.services.metrics_compute import asr_metrics, normalize_generic, normalize_turkish

# Ingilizce bir cumle: Turkce kural "I" harfini "ı" yapar ve her "I"
# bozulur. Iki normalizasyonun FARKLI sonuc verdigi somut ornek.
ENGLISH = "I Have Issues"


def test_the_two_normalizers_really_differ() -> None:
    """Ayrim gercek olmazsa asagidaki testler bos yere gecerdi."""
    assert normalize_turkish(ENGLISH) != normalize_generic(ENGLISH)
    assert normalize_turkish(ENGLISH).startswith("ı")
    assert normalize_generic(ENGLISH).startswith("i")


def test_the_flag_changes_the_measured_wer() -> None:
    references = [ENGLISH]
    hypotheses = ["i have issues"]
    turkish = asr_metrics(references, hypotheses, turkish=True)
    generic = asr_metrics(references, hypotheses, turkish=False)
    # Turkce kuralla referans "ı have issues" olur ve hipotezle
    # eslesmez; genel kuralla ikisi de "i have issues" olur.
    assert turkish["wer_normalized"] > 0
    assert generic["wer_normalized"] == 0


def test_the_evaluation_path_honours_the_flag() -> None:
    predictions = [{"y_true": ENGLISH, "y_pred": "i have issues"}]
    assert score_asr(predictions, turkish=False)["wer_normalized"] == 0
    assert score_asr(predictions, turkish=True)["wer_normalized"] > 0


def test_the_flag_defaults_to_turkish() -> None:
    """Platformun hedef dili Turkce; varsayilan degismemeli."""
    predictions = [{"y_true": ENGLISH, "y_pred": "i have issues"}]
    assert score_asr(predictions)["wer_normalized"] > 0


def test_the_scoring_entrypoint_reads_the_suite_config() -> None:
    """Bayrak `score_asr`a ULASMALI; varsayilana birakilmamali."""
    from app.services import evaluation

    source = inspect.getsource(evaluation.score_evaluation_run)
    assert 'turkish=bool(config.get("turkish_normalization", True))' in source


def test_the_bootstrap_uses_the_same_normalizer() -> None:
    """Guven araligi ortalamadan FARKLI kuralla hesaplanamaz.

    Ic fonksiyon bayragi almazsa ortalama genel kuralla, araligi Turkce
    kuralla hesaplanir ve ikisi birbirini tutmaz.
    """
    source = textwrap.dedent(inspect.getsource(score_asr))
    tree = ast.parse(source)
    calls = [
        node
        for node in ast.walk(tree)
        if isinstance(node, ast.Call) and ast.unparse(node.func).endswith("asr_metrics")
    ]
    assert len(calls) == 2, "beklenen iki asr_metrics cagrisi"
    for call in calls:
        keywords = {kw.arg for kw in call.keywords}
        assert "turkish" in keywords, "cagrilardan biri bayragi tasimiyor"


def test_the_training_script_reads_the_same_field() -> None:
    """Egitim tarafi da ayni alan adini okumali."""
    script = (Path(__file__).resolve().parents[2] / "training" / "asr" / "train.py").read_text(
        encoding="utf-8"
    )
    assert 'turkish=bool(config.get("turkish_normalization", True))' in script
