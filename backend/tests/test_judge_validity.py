"""Yargicin GECERLILIGI: pozisyon yanliligi ve uc degerli hukum.

Determinizm olculuyordu ve tutuyordu. Ama 21 yargic, 9 saglayici ve
yaklasik 541.000 yargi uzerinde yapilan calisma (arXiv 2606.19544)
sunu buldu: tekrar-testi guvenilirligi >0.95 olan IKI URETIM
yargicinda, ciddi pozisyon yanliligi (>0.10) ayni anda bulunuyor.

Bizim olctugumuz sey tam olarak tekrar-testi guvenilirligiydi.
"""

from __future__ import annotations

from typing import Any

import pytest
from app.core.errors import ValidationError
from app.services import judge
from app.services.evaluation import apply_judge_validity

MEASURED_BASE: dict[str, Any] = {
    "mean": 3.2,
    "distinct_scores": 3,
    "parse_failure_rate": 0.02,
    "degenerate": False,
    "degenerate_criteria": [],
    "scale": [1, 5],
    "reference_mean": 4.5,
    "position": {
        "measured": True,
        "first_position_rate": 0.5,
        "conflict_rate": 0.0,
        "position_biased": False,
        "inconsistent": False,
    },
    "human_agreement": {
        "kappa": 0.72,
        "meets_floor": True,
        "interpretation": "iyi",
        "raw_agreement": 0.88,
        "inflation": 0.16,
        "floor": 0.6,
    },
}


def _verdict(**overrides: Any) -> dict[str, Any]:
    return apply_judge_validity({**MEASURED_BASE, **overrides})["validity"]


# --- Pozisyon takasinin matematigi ----------------------------------------


def _pairs(first: int | None, second: int | None, count: int = 40) -> list[dict[str, Any]]:
    return [{"first_order": first, "second_order": second} for _ in range(count)]


def test_a_content_driven_judge_shows_no_position_preference() -> None:
    """Icerige bakan yargic, ayni icerigi iki sirada da secer.

    Cevap 1 = model, cevap 2 = altin. Altin her iki sirada da
    kazanirsa ilk konum orani tam 0.50 cikar.
    """
    summary = judge.summarize_position_probe(_pairs(2, 1))
    assert summary is not None
    assert summary["first_position_rate"] == 0.5
    assert summary["conflict_rate"] == 0.0
    assert summary["position_biased"] is False
    assert summary["reference_win_rate"] == 1.0


def test_a_judge_that_always_picks_the_first_slot_is_caught() -> None:
    summary = judge.summarize_position_probe(_pairs(1, 1))
    assert summary is not None
    assert summary["first_position_rate"] == 1.0
    assert summary["position_bias"] == 0.5
    assert summary["position_biased"] is True
    # Ayni cift iki sirada iki farkli icerik secmis: celiski.
    assert summary["conflict_rate"] == 1.0
    assert summary["inconsistent"] is True


def test_a_judge_that_always_picks_the_second_slot_is_caught_too() -> None:
    """Yanlilik iki yone de olabilir; mutlak sapma olculur."""
    summary = judge.summarize_position_probe(_pairs(2, 2))
    assert summary is not None
    assert summary["first_position_rate"] == 0.0
    assert summary["position_bias"] == 0.5
    assert summary["position_biased"] is True


def test_unreadable_decisions_are_counted_not_treated_as_a_preference() -> None:
    """Okunamayan karar bir tercih DEGILDIR.

    Orana katmak, yargicin sessizligini bir yargi saymak olurdu.
    """
    mixed = _pairs(2, 1, count=30) + _pairs(None, None, count=10)
    summary = judge.summarize_position_probe(mixed)
    assert summary is not None
    assert summary["pair_count"] == 30
    assert summary["unreadable_count"] == 10
    assert summary["first_position_rate"] == 0.5


def test_a_judge_that_reads_nothing_is_reported_as_unmeasured() -> None:
    summary = judge.summarize_position_probe(_pairs(None, None, count=5))
    assert summary is not None
    assert summary["measured"] is False
    assert summary["reason"]


def test_a_small_probe_is_marked_underpowered() -> None:
    summary = judge.summarize_position_probe(_pairs(2, 1, count=6))
    assert summary is not None
    assert summary["underpowered"] is True
    assert any("cift karsilastirildi" in w for w in summary["warnings"])


# --- Uc degerli hukum ------------------------------------------------------


def test_all_checks_measured_and_passed_is_trusted() -> None:
    verdict = _verdict()
    assert verdict["verdict"] == "trusted"
    assert verdict["failed"] == []
    assert verdict["not_measured"] == []


def test_an_unmeasured_check_never_counts_as_a_pass() -> None:
    """Bu, fazin tum noktasi.

    Once `trustworthy` olculen iki seye bakip "guvenilir" diyordu.
    Simdi olculmeyen her sey adiyla listelenir ve hukum yukariya
    yuvarlanmaz.
    """
    verdict = _verdict(position=None, human_agreement=None, reference_mean=None)
    assert verdict["verdict"] == "unverified"
    assert verdict["failed"] == []
    assert set(verdict["not_measured"]) == {
        "position_bias",
        "human_agreement",
        "reference_discrimination",
    }


def test_position_bias_alone_makes_the_judge_untrusted() -> None:
    """Diger butun kontroller gecse bile."""
    biased = {
        **MEASURED_BASE["position"],
        "position_biased": True,
        "first_position_rate": 0.78,
        "warnings": ["Yargic ilk siradaki cevabi sistematik olarak tercih ediyor."],
    }
    verdict = _verdict(position=biased)
    assert verdict["verdict"] == "untrusted"
    assert verdict["failed"] == ["position_bias"]


def test_a_kappa_below_the_floor_makes_the_judge_untrusted() -> None:
    verdict = _verdict(
        human_agreement={
            "kappa": 0.31,
            "meets_floor": False,
            "interpretation": "zayif",
            "raw_agreement": 0.72,
            "inflation": 0.41,
            "floor": 0.6,
        }
    )
    assert verdict["verdict"] == "untrusted"
    assert verdict["failed"] == ["human_agreement"]
    # Ham eslesmenin ne kadar sistigi mesajda YAZAR: %72 gorunen uyumun
    # 41 puani sansa dusuyor.
    detail = next(c["detail"] for c in verdict["checks"] if c["name"] == "human_agreement")
    assert "41" in detail and "72" in detail


def test_the_reference_check_is_actually_performed_now() -> None:
    """Modul aciklamasi bu kontrolu VAAT EDIYORDU ama yapilmiyordu.

    `reference_mean` hesaplaniyor, ekranda gosteriliyor ve modelin
    ortalamasiyla hic karsilastirilmiyordu.
    """
    # Altin cevap modelin cevabindan yuksek puanlanmis: gecer.
    assert _verdict(reference_mean=4.5)["verdict"] == "trusted"
    # Ayni puanlanmis: yargic ikisini AYIRAMIYOR.
    verdict = _verdict(reference_mean=3.2)
    assert verdict["verdict"] == "untrusted"
    assert verdict["failed"] == ["reference_discrimination"]


def test_the_reference_failure_names_both_readings() -> None:
    """Iki okumasi var ve ikisi de yazilmali.

    Yargic ayirt etmiyor OLABILIR; model gercekten referans duzeyinde
    de OLABILIR. Tek okumayi yazmak, digerini gizlemek olurdu.
    """
    verdict = _verdict(reference_mean=3.0)
    detail = next(c["detail"] for c in verdict["checks"] if c["name"] == "reference_discrimination")
    assert "ayirt etmiyor" in detail
    assert "referans duzeyinde" in detail


def test_every_check_appears_with_a_status_and_a_reason() -> None:
    """Gerekcesiz hukum, hukum degildir."""
    verdict = _verdict(position=None)
    names = {c["name"] for c in verdict["checks"]}
    assert names == {
        "discrimination",
        "readability",
        "reference_discrimination",
        "position_bias",
        "human_agreement",
    }
    for check in verdict["checks"]:
        assert check["status"] in {"passed", "failed", "not_measured"}
        assert check["detail"], f"{check['name']} gerekcesiz"


def test_every_check_carries_a_code_and_the_numbers_of_its_sentence() -> None:
    """Arayuz cumleyi kendi dilinde kurar; sunucunun metni ASCII Turkce yedektir.

    Eskiden yalnizca `detail` vardi ("Orneklerin %38'i puanlanamadi") ve
    Ingilizce arayuzde de Turkce gorunuyordu; sayi da dile gore
    bicimlenemiyordu.
    """
    verdict = _verdict(parse_failure_rate=0.375)
    by_name = {check["name"]: check for check in verdict["checks"]}
    for check in verdict["checks"]:
        assert check["code"], f"{check['name']} kodsuz"
        assert isinstance(check["params"], dict)
    readability = by_name["readability"]
    assert readability["code"] == "parse_failures_high"
    assert readability["params"] == {"unreadable_fraction": 0.375}
    assert "%38" in readability["detail"]  # eski metin yedek olarak kalir
    assert by_name["discrimination"]["params"] == {"distinct_scores": 3}
    assert by_name["human_agreement"]["params"]["interpretation"] == "iyi"


def test_a_failed_position_check_names_each_reason_by_code() -> None:
    position = judge.summarize_position_probe(_pairs(1, 1, count=8))
    assert position is not None
    # Her iki sirada da ilk konumu secen yargic: yanli, celiskili ve 8 cift
    # az. Uyari metinleri ve kodlari ayni sirada uretilir.
    assert [item["code"] for item in position["warning_items"]] == [
        "position_biased",
        "position_inconsistent",
        "position_underpowered",
    ]
    assert len(position["warning_items"]) == len(position["warnings"])
    biased = position["warning_items"][0]
    assert biased == {
        "code": "position_biased",
        "params": {"variant": "first", "first_position_rate": 1.0},
    }

    check = next(c for c in _verdict(position=position)["checks"] if c["name"] == "position_bias")
    assert check["code"] == "position_failed"
    codes = [part["code"] for part in check["parts"]]
    assert codes[: len(position["warning_items"])] == [i["code"] for i in position["warning_items"]]
    # 8 cift en az 20'nin altinda: gerekcenin sonunda cekince var.
    assert codes[-1] == "position_caveat"
    assert check["parts"][-1]["params"]["minimum_pairs"] == judge.MIN_POSITION_PROBE


def test_a_legacy_position_block_without_codes_keeps_the_server_sentence() -> None:
    """Kodsuz (eski) pozisyon blogunda gerekceler kurulamaz; `parts` bos kalir."""
    legacy = {
        **MEASURED_BASE["position"],
        "position_biased": True,
        "first_position_rate": 0.8,
        "pair_count": 30,
        "warnings": ["Yargic ilk siradaki cevabi sistematik olarak tercih ediyor."],
    }
    check = next(c for c in _verdict(position=legacy)["checks"] if c["name"] == "position_bias")
    assert check["code"] == "position_failed"
    assert "parts" not in check
    assert check["detail"].startswith("Yargic ilk siradaki")


def test_an_unreadable_position_probe_carries_a_reason_code() -> None:
    summary = judge.summarize_position_probe(_pairs(None, None, count=5))
    assert summary is not None
    assert summary["reason_code"] == "position_no_decision"
    assert summary["reason"]  # ASCII Turkce yedek


def test_applying_the_verdict_twice_gives_the_same_answer() -> None:
    """Fonksiyon gozlemler gelmeden once ve sonra cagirilir.

    Idempotent olmasaydi ikinci cagri birinciden farkli bir hukum
    uretebilir ve hangisinin gecerli oldugu belirsiz olurdu.
    """
    once = apply_judge_validity(dict(MEASURED_BASE))
    twice = apply_judge_validity(once)
    assert once["validity"] == twice["validity"]
    assert once["trustworthy"] == twice["trustworthy"]


def test_the_pairwise_prompt_is_not_part_of_the_fingerprint() -> None:
    """Parmak izi PUANLARIN karsilastirilabilirligini isaretler.

    Takas istemi puan uretmez, yargicin kendisini olcer. Iceri
    alinsaydi bu olcumun eklenmesi TUM gecmis puanlari
    karsilastirilamaz gosterirdi - oysa puanlar degismedi.
    """
    rubric = [{"key": "dogruluk", "description": "Cevap dogru mu"}]
    config = {"judge": {"enabled": True, "rubric": rubric}}
    resolved = judge.resolve(config, model_ref="test/model")
    assert resolved is not None
    assert resolved["pairwise_template"] == judge.PAIRWISE_TEMPLATE

    without_pairwise = {k: v for k, v in resolved.items() if k != "pairwise_template"}
    assert judge.fingerprint(without_pairwise) == resolved["fingerprint"]


def test_the_position_probe_can_be_turned_off_but_not_set_negative() -> None:
    rubric = [{"key": "dogruluk", "description": "Cevap dogru mu"}]
    off = judge.resolve(
        {"judge": {"enabled": True, "rubric": rubric, "position_probe": 0}},
        model_ref="test/model",
    )
    assert off is not None and off["position_probe"] == 0

    with pytest.raises(ValidationError):
        judge.resolve(
            {"judge": {"enabled": True, "rubric": rubric, "position_probe": -1}},
            model_ref="test/model",
        )
