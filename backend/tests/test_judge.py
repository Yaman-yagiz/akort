"""LLM-as-judge: yargic da bir modeldir ve OLCULMELIDIR.

Bu ozellik bilincli olarak geciktirilmisti. Gerekcesi soyleydi:
`exact_match` ve ROUGE-L talimat takibi icin zayif vekiller, o yuzden
rubrikli puanlama gerekli; ama yargicin urettigi sayinin bir sey olctugu
VARSAYILAMAZ.

Bu yuzden uc sart kodda zorunlu:

1. **Deterministiklik** - sicaklik ayarlanamaz, ornekleme kapali.
2. **Kimlik** - model + rubrik + olcek + istem bir parmak izine baglanir;
   biri degisirse puanlar oncekilerle karsilastirilamaz.
3. **Gecerlilik** - okunamayan cevap orani, puan dagilimi ve referans
   kontrolu raporlanir. Ayirt etmeyen yargic ACIKCA isaretlenir.
"""

from __future__ import annotations

import pytest
from app.core.errors import ValidationError
from app.services import judge
from app.services.evaluation import assert_judge_config, score_judge

RUBRIC = [
    {"key": "dogruluk", "description": "Cevap teknik olarak dogru mu?"},
    {"key": "eksiksizlik", "description": "Sorunun tamamini yanitliyor mu?"},
]
ENABLED = {"enabled": True, "rubric": RUBRIC}


def _resolve(**overrides):
    config = {"judge": {**ENABLED, **overrides}}
    return judge.resolve(config, model_ref="Qwen/Qwen2.5-0.5B-Instruct")


# --- 1. Deterministiklik ---------------------------------------------------


def test_the_judge_is_deterministic_and_temperature_is_not_configurable() -> None:
    """Ayni cevap iki kez ayni puani almali.

    Rastgelelik, iki kez bakilan bir raporun iki farkli sonuc gostermesi
    demektir. Sicaklik konfigurasyonda YOKTUR; kullanici acamaz.
    """
    resolved = _resolve(temperature=0.9)
    assert resolved["deterministic"] is True
    assert "temperature" not in resolved


def test_the_runner_never_samples() -> None:
    source = (
        __import__("pathlib")
        .Path(__file__)
        .parents[2]
        .joinpath("training/evaluation/evaluate.py")
        .read_text()
    )
    block = source[source.index("def run_judge") : source.index("# --- LLM-as-judge") + 20000]
    assert "do_sample=False" in block
    assert "do_sample=True" not in block


# --- 2. Kimlik -------------------------------------------------------------


def test_the_fingerprint_changes_when_the_judge_changes() -> None:
    """Yargic degisirse puanlar KARSILASTIRILAMAZ."""
    base = _resolve()["fingerprint"]
    assert judge.resolve({"judge": ENABLED}, model_ref="baska/model")["fingerprint"] != base
    assert _resolve(rubric=[RUBRIC[0]])["fingerprint"] != base
    assert _resolve(scale=[1, 10])["fingerprint"] != base


def test_the_fingerprint_is_stable_for_the_same_judge() -> None:
    assert _resolve()["fingerprint"] == _resolve()["fingerprint"]


def test_the_fingerprint_ignores_irrelevant_settings() -> None:
    """Olcum biciminde degisiklik yoksa parmak izi degismemeli."""
    assert _resolve(max_new_tokens=8)["fingerprint"] == _resolve(max_new_tokens=16)["fingerprint"]


# --- 3. Yapilandirma dogrulamasi -------------------------------------------


def test_an_enabled_judge_without_a_model_is_refused() -> None:
    """Sessizce kapatmak, istenen olcumu yapmadan rapor uretmek olurdu."""
    with pytest.raises(ValidationError) as error:
        judge.resolve({"judge": ENABLED}, model_ref=None)
    assert error.value.code == "judge_model_required"


def test_a_disabled_judge_resolves_to_nothing() -> None:
    assert judge.resolve({"judge": {"enabled": False}}, model_ref="x") is None
    assert judge.resolve({}, model_ref="x") is None


@pytest.mark.parametrize(
    "rubric", [[], [{"key": "a"}], [{"description": "b"}], [{"key": "a", "description": "x"}] * 2]
)
def test_a_malformed_rubric_is_refused(rubric: list) -> None:
    with pytest.raises(ValidationError):
        judge.resolve({"judge": {"enabled": True, "rubric": rubric}}, model_ref="x")


@pytest.mark.parametrize("scale", [[0, 5], [1, 1], [5, 1], [1, 99], "1-5"])
def test_an_invalid_scale_is_refused(scale) -> None:
    """Alt sinir 1: 0 'puanlanamadi' icin ayrilmistir."""
    with pytest.raises(ValidationError):
        _resolve(scale=scale)


def test_the_judge_is_refused_on_classification() -> None:
    """Siniflandirmada dogru/yanlis zaten var; rubrik gurultu olur."""
    with pytest.raises(ValidationError) as error:
        assert_judge_config("text-classification", {"judge": {**ENABLED, "model_ref": "x"}})
    assert error.value.code == "judge_task_unsupported"


def test_the_judge_is_allowed_on_generative_tasks() -> None:
    assert assert_judge_config("llm-sft", {"judge": {**ENABLED, "model_ref": "x"}}) is None


# --- 4. Gecerlilik ---------------------------------------------------------


def _rows(scores: list[float | None]) -> list[dict]:
    rows = []
    for index, value in enumerate(scores):
        row: dict = {"id": index, "y_pred": "x"}
        if value is not None:
            row["judge_score"] = value
            row["judge_scores"] = {"dogruluk": value}
        rows.append(row)
    return rows


def test_the_summary_reports_uncertainty() -> None:
    summary = score_judge(_rows([1, 2, 3, 4, 5] * 8))
    assert summary is not None
    interval = summary["confidence"]["intervals"]["judge_score"]
    assert interval[0] < summary["mean"] < interval[1]


def test_a_judge_that_gives_everyone_the_same_score_is_flagged() -> None:
    """Yuksek ortalama uretse bile ayirt etmeyen yargic ise yaramaz."""
    summary = score_judge(_rows([5] * 20))
    assert summary is not None
    assert summary["mean"] == 5.0
    assert summary["degenerate"] is True
    assert "ayirt etmiyor" in summary["warning"]


def test_a_discriminating_judge_is_not_flagged() -> None:
    summary = score_judge(_rows([1, 3, 5, 2, 4] * 4))
    assert summary is not None
    assert summary["degenerate"] is False
    assert summary["std_dev"] > 0


def test_unparsed_answers_are_counted_not_scored_as_zero() -> None:
    """Sifir 'cok kotu' demek; 'yargic bir sey soylemedi' DEGIL.

    Ikisini karistirmak ortalamayi sessizce asagi ceker.
    """
    summary = score_judge(_rows([4, 4, None, None, 4]))
    assert summary is not None
    assert summary["scored_count"] == 3
    assert summary["unscored_count"] == 2
    assert summary["mean"] == 4.0


def test_no_scores_at_all_produces_nothing() -> None:
    assert score_judge(_rows([None, None])) is None
    assert score_judge([]) is None


def test_the_runner_parses_only_in_range_integers() -> None:
    path = (
        __import__("pathlib").Path(__file__).parents[2].joinpath("training/evaluation/evaluate.py")
    )
    source = path.read_text()
    namespace: dict = {}
    start = source.index("def _parse_score")
    end = source.index("def run_judge")
    exec(compile(source[start:end], str(path), "exec"), namespace)  # noqa: S102
    parse = namespace["_parse_score"]

    assert parse("4", 1, 5) == 4
    assert parse("PUAN: 3", 1, 5) == 3
    assert parse("9", 1, 5) is None, "olcek disi deger kabul edilmemeli"
    assert parse("cok iyi", 1, 5) is None, "sayi yoksa None"
    assert parse("-2", 1, 5) is None


def test_the_judge_prompt_turns_thinking_off() -> None:
    """Qwen3 yargic once `<think>` yazar; 8 token puana yetmez (her cagri okunamaz)."""
    path = (
        __import__("pathlib").Path(__file__).parents[2].joinpath("training/evaluation/evaluate.py")
    )
    source = path.read_text()
    namespace: dict = {"Any": object}
    start = source.index("def _judge_prompt")
    end = source.index("def run_judge")
    exec(compile(source[start:end], str(path), "exec"), namespace)  # noqa: S102

    class Tokenizer:
        def apply_chat_template(self, messages, **kwargs):  # type: ignore[no-untyped-def]
            self.seen = (messages, kwargs)
            return "istem"

    tokenizer = Tokenizer()
    assert namespace["_judge_prompt"](tokenizer, "puanla") == "istem"
    messages, kwargs = tokenizer.seen
    assert messages == [{"role": "user", "content": "puanla"}]
    assert kwargs == {"tokenize": False, "add_generation_prompt": True, "enable_thinking": False}
    local = source[source.index("def _local_completer") :]
    local = local[: local.index("\ndef ", 10)]
    assert "_judge_prompt(tokenizer, text)" in local
    # Oturumdaki yargic da dusunmeden puanlar (motora sablon degiskeni olarak).
    remote = source[source.index("def _session_completer") :]
    remote = remote[: remote.index("\ndef ", 10)]
    assert '"chat_template_kwargs"] = {"enable_thinking": False}' in remote
    assert '"temperature": 0' in remote


def test_the_reasoning_block_is_not_scored_as_the_answer() -> None:
    """Qwen3 ince ayari cevabinin basina bos `<think></think>` yazar (Spark, 2026-10-14)."""
    path = (
        __import__("pathlib").Path(__file__).parents[2].joinpath("training/evaluation/evaluate.py")
    )
    source = path.read_text()
    namespace: dict = {}
    start = source.index("def split_reasoning")
    end = source.index("def evaluate_llm(")
    exec(compile(source[start:end], str(path), "exec"), namespace)  # noqa: S102
    split = namespace["split_reasoning"]

    assert split("<think>\n\n</think>\n\nAnkara.") == ("Ankara.", "\n\n")
    assert split("  <think>once sunu dusuneyim</think> Cevap: 4") == (
        "Cevap: 4",
        "once sunu dusuneyim",
    )
    # Butce dusunurken bitti: cevap uretilmedi.
    assert split("<think>uzun bir dusunme") == ("", "uzun bir dusunme")
    # Dusunme blogu olmayan cevap hic degismez (ortasindaki etiket dahil).
    assert split("Cevap <think> degil") == ("Cevap <think> degil", None)
    assert source.count("split_reasoning(completion)") == 2, "yerel ve oturum yolu"


# --- 5. Guvenilirlik sinyalleri (canli kosudan cikan) ----------------------


def test_a_high_parse_failure_rate_is_warned_about() -> None:
    """Canli kosuda gercekten yasandi.

    qwen2.5-0.5b yargic olarak kullanildiginda 28 ornegin 15'ine
    okunabilir bir sayi uretemedi. Ortalama 1.27 cikti ama o ortalama
    veri setini degil, yargicin AYRISTIRABILDIGI azinligi temsil ediyor.
    Bunu soylemeyen bir rapor yaniltir.
    """
    summary = score_judge(_rows([4, 5, 3] + [None] * 12))
    assert summary is not None
    assert summary["parse_failure_rate"] == pytest.approx(0.8, abs=0.01)
    assert summary["trustworthy"] is False
    assert any("puanlanamadi" in w for w in summary["warnings"])


def test_a_clean_run_alone_is_not_enough_to_be_called_trustworthy() -> None:
    """Puanlari temiz olan bir yargic, GECERLI oldugunu kanitlamis olmaz.

    Bu test eskiden `trustworthy is True` bekliyordu: okunabilirlik ve
    ayirt etme gectiyse yargic guvenilir sayiliyordu. Ama olculmeyen
    seyler vardi - pozisyon yanliligi, referans ayirt etmesi, insan
    uyumu.

    21 yargic uzerinde yapilan calisma (arXiv 2606.19544), tekrar-testi
    guvenilirligi >0.95 olan iki URETIM yargicinda ciddi pozisyon
    yanliligi buldu. Yani gecen testlerin hepsini gecip yine de yanli
    olmak mumkundur.

    "Olculmedi" ile "gecti" ayni sey degildir; damga bunu soylemelidir.
    """
    summary = score_judge(_rows([1, 2, 3, 4, 5] * 6))
    assert summary is not None
    assert summary["parse_failure_rate"] == 0.0

    validity = summary["validity"]
    assert validity["verdict"] == "unverified"
    assert validity["failed"] == [], "hicbir kontrol dusmedi"
    assert set(validity["not_measured"]) == {
        "position_bias",
        "reference_discrimination",
        "human_agreement",
    }
    assert summary["trustworthy"] is False


def test_the_stamp_is_derived_from_the_verdict_not_computed_twice() -> None:
    """Iki yerde tutulan bir durum zamanla ayrisir.

    `trustworthy` ayri bir kosulla hesaplansaydi, hukum degistiginde
    bayrak eski kalabilirdi - bu depoda tekrar eden hata sinifi.
    """
    for scores in ([1, 2, 3, 4, 5] * 6, [3] * 30, [4, 5, 3] + [None] * 12):
        summary = score_judge(_rows(scores))
        assert summary is not None
        assert summary["trustworthy"] == (summary["validity"]["verdict"] == "trusted")


def test_a_constant_criterion_is_named_even_when_the_total_varies() -> None:
    """Genel ortalama degisken gorunurken tek olcut sabit kalabilir.

    Canli kosuda 'dogruluk' olcutu TUM orneklere 1.0 verdi ama genel
    ortalama 'aciklik' sayesinde degisken gorundu. O olcut hicbir sey
    olcmuyordu ve bu, toplam sayiya bakan kisiden gizliydi.
    """
    rows = []
    for index, aciklik in enumerate([1, 2, 3, 4, 5, 4, 3, 2]):
        rows.append(
            {
                "id": index,
                "judge_scores": {"dogruluk": 1, "aciklik": aciklik},
                "judge_score": (1 + aciklik) / 2,
            }
        )
    summary = score_judge(rows)
    assert summary is not None
    assert summary["degenerate"] is False, "genel ortalama degisken"
    assert summary["degenerate_criteria"] == ["dogruluk"]
    assert summary["trustworthy"] is False
    assert any("dogruluk" in w for w in summary["warnings"])


def test_every_criterion_varying_is_clean() -> None:
    rows = [
        {"id": i, "judge_scores": {"a": (i % 5) + 1, "b": ((i + 2) % 5) + 1}, "judge_score": 3.0}
        for i in range(20)
    ]
    summary = score_judge(rows)
    assert summary is not None
    assert summary["degenerate_criteria"] == []
