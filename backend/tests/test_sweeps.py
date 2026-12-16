"""Hiperparametre taramasi.

Bolum 18 bunu kapsam disi birakiyordu; karar kullanici tarafindan acildi.
Tasarim kararinin kendisi test edilir: **ayri bir kosturucu yoktur.**
Her deneme normal bir egitim isidir ve on-ucus, VRAM kapisi, disk esigi,
kuyruk ve retention dahil butun kurallardan aynen gecer. Bir kapiyi iki
yerde tutmak, bu projede defalarca ayni hataya yol acti: biri
guncellenir, digeri unutulur.
"""

from __future__ import annotations

import pytest
from app.core.errors import ValidationError
from app.services import sweeps

# --- Arama uzayinin acilmasi -----------------------------------------------


def test_a_grid_is_the_full_cartesian_product() -> None:
    trials = sweeps.expand({"a": [1, 2], "b": ["x", "y", "z"]}, strategy="grid", max_trials=10)
    assert len(trials) == 6
    assert {(t["a"], t["b"]) for t in trials} == {
        (1, "x"),
        (1, "y"),
        (1, "z"),
        (2, "x"),
        (2, "y"),
        (2, "z"),
    }


def test_a_grid_larger_than_the_limit_is_refused_not_trimmed() -> None:
    """Sessizce kirpmak, istenen taramayi yapmadigimiz halde yaptik demek.

    Kullanici 24 kombinasyon tarif ettiyse ve sinir 6 ise, 6 tanesini
    secip "tarama bitti" demek yanlis olurdu.
    """
    with pytest.raises(ValidationError) as error:
        sweeps.expand({"a": [1, 2, 3, 4], "b": [1, 2, 3], "c": [1, 2]}, max_trials=6)
    assert error.value.code == "sweep_grid_too_large"
    assert "24" in str(error.value)


def test_random_sampling_is_seeded_and_repeatable() -> None:
    space = {"a": [1, 2, 3, 4], "b": [1, 2, 3]}
    first = sweeps.expand(space, strategy="random", max_trials=5, seed=7)
    second = sweeps.expand(space, strategy="random", max_trials=5, seed=7)
    assert first == second, "ayni seed ayni denemeleri vermeli"
    assert sweeps.expand(space, strategy="random", max_trials=5, seed=8) != first


def test_random_sampling_does_not_repeat_a_combination() -> None:
    trials = sweeps.expand({"a": [1, 2, 3], "b": [1, 2]}, strategy="random", max_trials=6, seed=1)
    assert len({tuple(sorted(t.items())) for t in trials}) == len(trials)


def test_a_numeric_range_is_expanded_evenly() -> None:
    trials = sweeps.expand({"lr": {"min": 0.0, "max": 1.0, "count": 5}}, max_trials=10)
    assert sorted(t["lr"] for t in trials) == [0.0, 0.25, 0.5, 0.75, 1.0]


def test_an_integer_range_stays_integer() -> None:
    """`lora_r: 8.0` sablon dogrulamasina takilirdi."""
    trials = sweeps.expand({"lora_r": {"min": 8, "max": 32, "count": 3}}, max_trials=10)
    values = sorted(t["lora_r"] for t in trials)
    assert all(isinstance(v, int) for v in values), values


def test_a_float_field_with_whole_number_bounds_is_not_rounded() -> None:
    """Arayuz 0 ve 1'i tam sayi gonderir: `weight_decay` 0-1 eskiden 0, 1 oluyordu."""
    space = sweeps.normalize_ranges(
        "llm-sft-lora",
        {
            "weight_decay": {"min": 0, "max": 1, "count": 3},
            "lora_r": {"min": 8.0, "max": 32.0, "count": 3},
            "learning_rate": [1e-4, 2e-4],
        },
    )
    trials = sweeps.expand(space, max_trials=20)
    assert sorted({t["weight_decay"] for t in trials}) == [0.0, 0.5, 1.0]
    lora = sorted({t["lora_r"] for t in trials})
    assert lora == [8, 20, 32] and all(isinstance(v, int) for v in lora)
    assert space["learning_rate"] == [1e-4, 2e-4]


@pytest.mark.parametrize(
    "space",
    [
        {},
        {"a": []},
        {"a": {"min": 5, "max": 1}},
        {"a": {"min": 1, "max": 5, "count": 1}},
        {"a": "liste degil"},
        {"a": list(range(20))},
    ],
)
def test_a_malformed_search_space_is_refused(space: dict) -> None:
    with pytest.raises(ValidationError):
        sweeps.expand(space, max_trials=10)


def test_an_unknown_strategy_is_refused() -> None:
    with pytest.raises(ValidationError) as error:
        sweeps.expand({"a": [1]}, strategy="bayesian", max_trials=5)
    assert error.value.code == "sweep_strategy_unknown"


def test_a_field_the_template_does_not_accept_is_refused_upfront() -> None:
    """Her deneme tek tek reddedilip tarama yine de 201 donuyordu.

    Kullanici "tarama basladi" gorup hic gelmeyecek sonuclari bekliyordu.
    Uretilecek hicbir deneme calismayacaksa tarama HIC olusturulmamali.
    """
    with pytest.raises(ValidationError) as error:
        sweeps.assert_fields_exist("text-classification", {"uydurma_alan": [1, 2]})
    assert error.value.code == "sweep_unknown_field"
    assert "learning_rate" in str(error.value), "kabul edilenler listelenmeli"


def test_a_real_field_passes() -> None:
    assert (
        sweeps.assert_fields_exist(
            "text-classification", {"learning_rate": [1e-5], "class_weighting": ["none"]}
        )
        is None
    )


# --- Siralama --------------------------------------------------------------


def _trial(name: str, value: float | None, status: str = "completed") -> dict:
    return {"job_id": name, "name": name, "status": status, "metric_value": value, "config": {}}


def test_higher_is_better_for_f1() -> None:
    ranked = sweeps.rank_trials(
        [_trial("a", 0.1), _trial("b", 0.5), _trial("c", 0.3)], "eval/f1_macro"
    )
    assert [t["name"] for t in ranked] == ["b", "c", "a"]


def test_lower_is_better_for_loss() -> None:
    ranked = sweeps.rank_trials([_trial("a", 0.1), _trial("b", 0.5), _trial("c", 0.3)], "eval/loss")
    assert [t["name"] for t in ranked] == ["a", "c", "b"]


def test_a_trial_without_a_metric_is_kept_but_unranked() -> None:
    """'Kotu sonuc' ile 'sonuc yok' ayni sey degildir.

    Duseni listeden atmak, taramanin kac denemeden olustugunu gizler.
    """
    ranked = sweeps.rank_trials(
        [_trial("a", 0.5), _trial("bos", None, status="failed")], "eval/f1_macro"
    )
    assert len(ranked) == 2
    assert ranked[0]["rank"] == 1
    assert ranked[-1]["rank"] is None
    assert ranked[-1]["name"] == "bos"


# --- Ozet ------------------------------------------------------------------


def test_a_narrow_margin_is_flagged() -> None:
    """Kazanan ile ikinci arasindaki fark kucukse siralama gurultu olabilir."""
    trials = [_trial("a", 0.500), _trial("b", 0.499), _trial("c", 0.100)]
    summary = sweeps.summarize(trials, "eval/f1_macro")
    assert summary["best"]["name"] == "a"
    assert summary["margin"] == pytest.approx(0.001, abs=1e-6)
    assert summary["margin_is_narrow"] is True


def test_a_clear_winner_is_not_flagged() -> None:
    summary = sweeps.summarize([_trial("a", 0.9), _trial("b", 0.2)], "eval/f1_macro")
    assert summary["margin_is_narrow"] is False


def test_the_summary_counts_every_status() -> None:
    summary = sweeps.summarize(
        [_trial("a", 0.5), _trial("b", None, "failed"), _trial("c", None, "queued")],
        "eval/f1_macro",
    )
    assert summary["trial_count"] == 3
    assert summary["scored_count"] == 1
    assert summary["statuses"] == {"completed": 1, "failed": 1, "queued": 1}


def test_a_sweep_with_no_results_has_no_best() -> None:
    summary = sweeps.summarize([_trial("a", None, "queued")], "eval/loss")
    assert summary["best"] is None
    assert "margin" not in summary


# --- Tasarim karari --------------------------------------------------------


def test_a_trial_is_an_ordinary_training_job() -> None:
    """Ayri bir kosturucu YOK: her deneme `create_job`tan gecer.

    Boylece on-ucus, VRAM kapisi, disk esigi ve kuyruk tek yerde kalir.
    Ikinci bir yurutme yolu, kapilarin ikinci kez uygulanmasini gerektirir
    ve biri guncellenip digeri unutulur.
    """
    import inspect

    from app.services.training_jobs import create_sweep

    source = inspect.getsource(create_sweep)
    assert "await create_job(session, create, user_id=user_id)" in source
    assert "rejected.append" in source, "on-ucusun reddi sessizce atilmamali"


def test_the_trial_limit_protects_a_single_gpu() -> None:
    """Tek GPU'da denemeler SIRAYLA kosar; 50 deneme saatler eder."""
    assert sweeps.MAX_TRIALS == 50
    with pytest.raises(ValidationError):
        sweeps.expand({"a": [1]}, max_trials=sweeps.MAX_TRIALS + 1)


# --- Butce, tekrarlanabilirlik ve belirsizlik (B4) -------------------------


class _Sweep:
    """Ozetin okudugu alanlari tasiyan sahte tarama kaydi."""

    strategy = "random"
    seed = 7
    requested_trials = 12
    queued_trials = 9
    search_space_json = {"learning_rate": [1e-5, 2e-5, 5e-5]}
    rejected_json = [{"config": {"lora_r": 64}, "reason": "VRAM kapasitesi asiliyor"}]


def _budget_trial(name: str, value: float | None, **extra: object) -> dict:
    return {
        "job_id": name,
        "name": name,
        "status": extra.pop("status", "completed"),
        "config": {},
        "metric_value": value,
        "duration_seconds": extra.pop("duration_seconds", 100),
        "error_code": extra.pop("error_code", None),
        **extra,
    }


def test_the_summary_reports_what_the_search_actually_cost() -> None:
    """Butce olmadan "en iyi konfigurasyon bu" cumlesi eksiktir.

    Yarisi OOM ile dusmus bir taramanin kazanani, aramanin kazanani
    degil AYAKTA KALANIN kazananidir.
    """
    trials = [
        _budget_trial("a", 0.90, duration_seconds=120),
        _budget_trial("b", 0.80, duration_seconds=300),
        _budget_trial("c", None, status="failed", error_code="oom", duration_seconds=40),
        _budget_trial("d", None, status="failed", error_code="oom", duration_seconds=35),
    ]
    summary = sweeps.summarize(trials, "eval/f1_macro", sweep=_Sweep())

    assert summary["budget"]["measured_trials"] == 4
    assert summary["budget"]["total_seconds"] == 495
    assert summary["budget"]["max_seconds"] == 300
    assert summary["failures"]["count"] == 2
    assert summary["failures"]["by_code"] == {"oom": 2}
    # "Kotu sonuc" ile "sonuc yok" ayni sey degildir.
    assert summary["failures"]["unscored_count"] == 2


def test_the_summary_carries_what_is_needed_to_run_it_again() -> None:
    """Strateji ve seed yazili olmadan ayni tarama ikinci kez uretilemez.

    `random` stratejisinde seed dogrudan hangi kombinasyonlarin
    denendigini belirler.
    """
    summary = sweeps.summarize([_budget_trial("a", 0.9)], "eval/f1_macro", sweep=_Sweep())
    repro = summary["reproduction"]
    assert repro["strategy"] == "random"
    assert repro["seed"] == 7
    assert repro["requested_trials"] == 12
    assert repro["queued_trials"] == 9
    assert repro["search_space"] == {"learning_rate": [1e-5, 2e-5, 5e-5]}
    # On-ucusun reddettigi kombinasyonlar: aramanin GERCEKLESMEYEN kismi.
    assert repro["rejected_count"] == 3
    assert repro["rejected"][0]["reason"]


def test_a_narrow_margin_is_named_and_the_tied_candidates_are_counted() -> None:
    """Dar farkta kac adayin gercekte ayirt edilemedigi soylenmeli.

    "Kazanan" tek basina sunulursa bu adaylar gorunmez olur.
    """
    trials = [
        _budget_trial("a", 0.9000),
        _budget_trial("b", 0.8999),
        _budget_trial("c", 0.8998),
        _budget_trial("d", 0.5000),
    ]
    summary = sweeps.summarize(trials, "eval/f1_macro", sweep=_Sweep())
    assert summary["margin_is_narrow"] is True
    assert summary["indistinguishable_count"] == 1
    assert "bir sonraki seed" in summary["margin_note"]


def test_a_decisive_win_is_not_flagged_as_noise() -> None:
    trials = [_budget_trial("a", 0.90), _budget_trial("b", 0.60), _budget_trial("c", 0.55)]
    summary = sweeps.summarize(trials, "eval/f1_macro", sweep=_Sweep())
    assert summary["margin_is_narrow"] is False
    assert "margin_note" not in summary


def test_unmeasured_duration_is_left_empty_not_zeroed() -> None:
    """Sifir yazmak "hic surmedi" demek olurdu."""
    trials = [_budget_trial("a", 0.9, duration_seconds=None)]
    summary = sweeps.summarize(trials, "eval/f1_macro")
    assert summary["budget"]["measured_trials"] == 0
    assert summary["budget"]["total_seconds"] is None
    assert summary["budget"]["mean_seconds"] is None


def test_the_summary_works_without_the_sweep_record() -> None:
    """Kayit verilmezse tekrarlanabilirlik blogu UYDURULMAZ, hic olmaz."""
    summary = sweeps.summarize([_budget_trial("a", 0.9)], "eval/f1_macro")
    assert "reproduction" not in summary
    assert summary["budget"]["measured_trials"] == 1


# --- Degerin kendisi, aralik bicimi ve siralama metrigi -----------------------


@pytest.mark.parametrize(
    ("spec", "code"),
    [
        ({"min": 1e-5, "max": 1e-4, "count": "abc"}, "sweep_range_invalid"),
        ({"min": "x", "max": 1e-4}, "sweep_range_invalid"),
        ({"min": 1e-5, "max": 1e-4, "count": 2.5}, "sweep_range_invalid"),
        ({"min": 1e-5, "max": 1e-4, "count": 11}, "sweep_space_too_wide"),
        ({"min": 1e-5, "max": 1e-4, "steps": 3}, "sweep_space_invalid"),
        ({"min": 0, "max": 1, "scale": "log"}, "sweep_range_invalid"),
        ({"min": 1, "max": 2, "scale": "karesel"}, "sweep_space_invalid"),
    ],
)
def test_a_malformed_range_is_a_validation_error_not_a_crash(spec: dict, code: str) -> None:
    """Sayi olmayan sinir eskiden `float("x")` ile 500 donuyordu."""
    with pytest.raises(ValidationError) as error:
        sweeps.expand({"learning_rate": spec}, max_trials=10)
    assert error.value.code == code
    assert error.value.detail["field"] == "learning_rate"


def test_a_log_range_covers_each_order_of_magnitude() -> None:
    """Dogrusal bolme 1e-5..1e-3'te ortadaki buyuklugu (1e-4) hic denemez."""
    trials = sweeps.expand(
        {"learning_rate": {"min": 1e-5, "max": 1e-3, "count": 3, "scale": "log"}}, max_trials=10
    )
    assert [t["learning_rate"] for t in trials] == [1e-5, 1e-4, 1e-3]


def test_the_same_value_twice_is_refused() -> None:
    with pytest.raises(ValidationError) as error:
        sweeps.expand({"learning_rate": [5e-5, 5e-5]}, max_trials=10)
    assert error.value.code == "sweep_duplicate_values"


@pytest.mark.parametrize(
    ("space", "field"),
    [
        ({"learning_rate": ["hizli"]}, "learning_rate"),
        ({"per_device_batch_size": [0, 8]}, "per_device_batch_size"),
        ({"class_weighting": ["none", "agirlikli"]}, "class_weighting"),
    ],
)
def test_a_value_the_field_does_not_accept_is_named(space: dict, field: str) -> None:
    with pytest.raises(ValidationError) as error:
        sweeps.assert_values_valid("text-classification", space)
    assert error.value.code == "sweep_value_invalid"
    assert error.value.detail["field"] == field


def test_valid_values_pass() -> None:
    sweeps.assert_values_valid(
        "text-classification",
        {"learning_rate": [2e-5, 5e-5], "class_weighting": ["none", "balanced"]},
    )


def test_an_unknown_fixed_setting_is_refused() -> None:
    with pytest.raises(ValidationError) as error:
        sweeps.assert_base_config("text-classification", {"num_epochs": 1, "uydurma": 2})
    assert error.value.code == "sweep_base_config_invalid"
    assert error.value.detail["unknown"] == ["uydurma"]


def test_a_field_that_binds_the_preview_cannot_be_swept() -> None:
    """Tek onizleme onayi butun denemeleri kapsar; bu alanlar denemeden denemeye degisemez."""
    with pytest.raises(ValidationError) as error:
        sweeps.assert_not_preview_bound("llm-sft-lora", {"packing": [True, False]})
    assert error.value.code == "sweep_preview_bound_field"
    # Onizleme istemeyen sablonda kural yok.
    sweeps.assert_not_preview_bound("text-classification", {"learning_rate": [1e-5]})


def test_every_trainable_template_has_sweep_metrics() -> None:
    from app.services.training_jobs import NON_TRAINING_TEMPLATES
    from app.templates import all_templates

    trainable = {spec.key for spec in all_templates()} - set(NON_TRAINING_TEMPLATES)
    assert trainable == set(sweeps.SWEEP_METRICS)
    assert all(key.startswith("eval/") for keys in sweeps.SWEEP_METRICS.values() for key in keys)


def test_the_default_metric_is_the_templates_natural_metric() -> None:
    """Varsayilan eskiden `eval/loss` idi; tablo sablonu bu metrigi hic uretmez."""
    from app.services.metric_semantics import _TEMPLATE_PRIMARY

    for template, keys in sweeps.SWEEP_METRICS.items():
        assert sweeps.normalize_metric_key(template, None) == keys[0]
        assert keys[0] == f"eval/{_TEMPLATE_PRIMARY[template][0]}", template


@pytest.mark.parametrize("raw", ["f1_macro", "eval_f1_macro", "eval/f1_macro", " F1_MACRO "])
def test_metric_spellings_are_the_same_metric(raw: str) -> None:
    assert sweeps.normalize_metric_key("text-classification", raw) == "eval/f1_macro"


def test_a_metric_the_template_does_not_report_is_refused() -> None:
    with pytest.raises(ValidationError) as error:
        sweeps.normalize_metric_key("tabular-classification", "eval/loss")
    assert error.value.code == "sweep_metric_unknown"
    assert "eval/logloss" in error.value.detail["available"]


def test_configurable_k_metrics_are_accepted() -> None:
    assert sweeps.normalize_metric_key("cross-encoder-rerank", "ndcg_at_3") == "eval/ndcg_at_3"
    assert sweeps.normalize_metric_key("embedding-finetune", "recall@20") == "eval/recall@20"


def test_the_metric_is_read_in_either_spelling() -> None:
    assert sweeps.metric_value({"eval_loss": 0.5}, "eval/loss") == 0.5
    assert sweeps.metric_value({"eval/loss": 0.4, "eval_loss": 0.5}, "eval/loss") == 0.4
    assert sweeps.metric_value({"eval/loss": True}, "eval/loss") is None


def test_reported_metrics_leave_out_system_numbers() -> None:
    reported = sweeps.reported_metrics(
        [{"eval/f1_macro": 0.8, "eval/runtime": 3.0, "train/loss": 0.2, "eval/note": "x"}]
    )
    assert reported == ["eval/f1_macro"]
