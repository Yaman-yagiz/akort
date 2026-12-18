"""LLM-as-judge: the judge is a model too and MUST BE MEASURED.

This feature was deliberately delayed. The reasoning was:
`exact_match` and ROUGE-L are weak proxies for instruction following, so
rubric-based scoring is needed; but it CANNOT BE ASSUMED that the number the
judge produces measures anything.

So three conditions are enforced in code:

1. **Determinism** - temperature cannot be set, sampling is off.
2. **Identity** - model + rubric + scale + prompt are bound to a fingerprint;
   if one changes, scores are not comparable with earlier ones.
3. **Validity** - the unparseable answer rate, score distribution and reference
   check are reported. A judge that does not discriminate is flagged EXPLICITLY.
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


# --- 1. Determinism --------------------------------------------------------


def test_the_judge_is_deterministic_and_temperature_is_not_configurable() -> None:
    """The same answer must get the same score twice.

    Randomness means a report looked at twice shows two different results.
    Temperature is NOT in the configuration; the user cannot turn it on.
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


# --- 2. Identity -----------------------------------------------------------


def test_the_fingerprint_changes_when_the_judge_changes() -> None:
    """If the judge changes, scores are NOT COMPARABLE."""
    base = _resolve()["fingerprint"]
    assert judge.resolve({"judge": ENABLED}, model_ref="baska/model")["fingerprint"] != base
    assert _resolve(rubric=[RUBRIC[0]])["fingerprint"] != base
    assert _resolve(scale=[1, 10])["fingerprint"] != base


def test_the_fingerprint_is_stable_for_the_same_judge() -> None:
    assert _resolve()["fingerprint"] == _resolve()["fingerprint"]


def test_the_fingerprint_ignores_irrelevant_settings() -> None:
    """If the measurement format did not change, the fingerprint must not change."""
    assert _resolve(max_new_tokens=8)["fingerprint"] == _resolve(max_new_tokens=16)["fingerprint"]


# --- 3. Configuration validation -------------------------------------------


def test_an_enabled_judge_without_a_model_is_refused() -> None:
    """Silently turning it off would produce a report without the requested measurement."""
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
    """Lower bound 1: 0 is reserved for 'puanlanamadi' (could not be scored)."""
    with pytest.raises(ValidationError):
        _resolve(scale=scale)


def test_the_judge_is_refused_on_classification() -> None:
    """Classification already has right/wrong; a rubric would be noise."""
    with pytest.raises(ValidationError) as error:
        assert_judge_config("text-classification", {"judge": {**ENABLED, "model_ref": "x"}})
    assert error.value.code == "judge_task_unsupported"


def test_the_judge_is_allowed_on_generative_tasks() -> None:
    assert assert_judge_config("llm-sft", {"judge": {**ENABLED, "model_ref": "x"}}) is None


# --- 4. Validity -----------------------------------------------------------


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
    """A judge that does not discriminate is useless even with a high average."""
    summary = score_judge(_rows([5] * 20))
    assert summary is not None
    assert summary["mean"] == 5.0
    assert summary["degenerate"] is True
    assert "does not discriminate" in summary["warning"]


def test_a_discriminating_judge_is_not_flagged() -> None:
    summary = score_judge(_rows([1, 3, 5, 2, 4] * 4))
    assert summary is not None
    assert summary["degenerate"] is False
    assert summary["std_dev"] > 0


def test_unparsed_answers_are_counted_not_scored_as_zero() -> None:
    """Zero means 'very bad'; it does NOT mean 'the judge said nothing'.

    Mixing the two silently drags the average down.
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
    assert parse("9", 1, 5) is None, "an out-of-scale value must not be accepted"
    assert parse("cok iyi", 1, 5) is None, "None when there is no number"
    assert parse("-2", 1, 5) is None


def test_the_judge_prompt_turns_thinking_off() -> None:
    """A Qwen3 judge writes `<think>` first; 8 tokens are too few for a score (all unparseable)."""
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
    # The session judge also scores without thinking (as a template variable to the engine).
    remote = source[source.index("def _session_completer") :]
    remote = remote[: remote.index("\ndef ", 10)]
    assert '"chat_template_kwargs"] = {"enable_thinking": False}' in remote
    assert '"temperature": 0' in remote


def test_the_reasoning_block_is_not_scored_as_the_answer() -> None:
    """A Qwen3 fine-tune starts its answer with an empty `<think></think>` (Spark, 2026-10-14)."""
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
    # The budget ran out while thinking: no answer was produced.
    assert split("<think>uzun bir dusunme") == ("", "uzun bir dusunme")
    # An answer without a thinking block does not change at all (including a tag in the middle).
    assert split("Cevap <think> degil") == ("Cevap <think> degil", None)
    assert source.count("split_reasoning(completion)") == 2, "local and session path"


# --- 5. Reliability signals (from the live run) ----------------------------


def test_a_high_parse_failure_rate_is_warned_about() -> None:
    """This really happened in a live run.

    With qwen2.5-0.5b as the judge, 15 of 28 examples got no readable number.
    The average came out as 1.27, but that average represents the minority the
    judge COULD PARSE, not the dataset.
    A report that does not say this is misleading.
    """
    summary = score_judge(_rows([4, 5, 3] + [None] * 12))
    assert summary is not None
    assert summary["parse_failure_rate"] == pytest.approx(0.8, abs=0.01)
    assert summary["trustworthy"] is False
    assert any("could not be scored" in w for w in summary["warnings"])


def test_a_clean_run_alone_is_not_enough_to_be_called_trustworthy() -> None:
    """A judge with clean scores has not proven that it is VALID.

    This test used to expect `trustworthy is True`: if readability and
    discrimination passed, the judge was considered trustworthy. But some
    things were not measured - position bias, reference discrimination,
    human agreement.

    A study of 21 judges (arXiv 2606.19544) found serious position bias in two
    PRODUCTION judges with test-retest reliability >0.95. So it is possible to
    pass all of the tests and still be biased.

    "Not measured" and "passed" are not the same thing; the stamp must say so.
    """
    summary = score_judge(_rows([1, 2, 3, 4, 5] * 6))
    assert summary is not None
    assert summary["parse_failure_rate"] == 0.0

    validity = summary["validity"]
    assert validity["verdict"] == "unverified"
    assert validity["failed"] == [], "no check failed"
    assert set(validity["not_measured"]) == {
        "position_bias",
        "reference_discrimination",
        "human_agreement",
    }
    assert summary["trustworthy"] is False


def test_the_stamp_is_derived_from_the_verdict_not_computed_twice() -> None:
    """State kept in two places drifts apart over time.

    Had `trustworthy` been computed with a separate condition, the flag could
    stay stale when the verdict changed - a recurring bug class in this repository.
    """
    for scores in ([1, 2, 3, 4, 5] * 6, [3] * 30, [4, 5, 3] + [None] * 12):
        summary = score_judge(_rows(scores))
        assert summary is not None
        assert summary["trustworthy"] == (summary["validity"]["verdict"] == "trusted")


def test_a_constant_criterion_is_named_even_when_the_total_varies() -> None:
    """A single criterion can stay constant while the overall average looks varied.

    In a live run the 'dogruluk' criterion gave 1.0 to ALL examples, but the overall
    average looked varied thanks to 'aciklik'. That criterion measured nothing,
    and this was hidden from anyone looking at the total.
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
    assert summary["degenerate"] is False, "the overall mean varies"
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
