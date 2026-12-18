"""Hyperparameter sweep: generating trials from a search space, and ranking.

Design decision: **there is no separate runner.** A trial is a normal
training job. So every trial goes through preflight, the VRAM gate, the disk
threshold, the queue and the retention policy EXACTLY as usual; the
single-GPU constraint is preserved automatically too (trials run in order).

The alternative -- a library like Optuna with its own execution loop --
would force us to implement all of the platform's gates a second time,
along a different path. Keeping a gate in two places has caused the same
bug many times in this project: one gets updated, the other is forgotten.

The search does NOT GUESS. Grid is the full cartesian product, random is a
seeded sample. Bayesian search (like Optuna TPE) finds better results with
fewer trials but carries a surrogate model; adding it would also require
measuring how reliable the added thing is. The current form is HONEST: it
can explain what it found and how it found it.
"""

from __future__ import annotations

import itertools
import json
import math
import random
import re
from typing import Any

from app.core.errors import ValidationError

# Maximum number of trials one sweep can queue. On a single GPU trials run ONE
# AFTER ANOTHER; 50 trials x 5 minutes = more than 4 hours. The limit prevents
# accidentally creating a day-long queue.
MAX_TRIALS = 50

# Maximum number of values per field. Three fields x 5 values = 125 combinations;
# the cartesian product grows fast.
MAX_VALUES_PER_FIELD = 10

STRATEGIES = frozenset({"grid", "random"})

# Range definition keys. If an unknown key (e.g. `steps`) were silently ignored,
# the default would be generated instead of the range the user asked for.
RANGE_KEYS = frozenset({"min", "max", "count", "scale"})


def _number(field: str, spec: dict[str, Any], key: str) -> float:
    """Numeric value of a range bound; 422 if it is not a number (it used to return 500)."""
    value = spec.get(key)
    if isinstance(value, bool) or not isinstance(value, int | float) or not math.isfinite(value):
        raise ValidationError(
            f"In the '{field}' range, {key} must be a number.",
            code="sweep_range_invalid",
            detail={"field": field},
        )
    return float(value)


def _range_values(field: str, spec: dict[str, Any]) -> list[Any]:
    """Values that split the `{"min", "max", "count", "scale"}` range evenly.

    `scale: "log"` is for fields swept over orders of magnitude (learning rate):
    splitting 1e-5 to 1e-3 linearly gives 1e-5, 5.05e-4, 1e-3 and the middle
    magnitude is never tried; logarithmic splitting gives 1e-5, 1e-4, 1e-3.
    """
    unknown = sorted(set(spec) - RANGE_KEYS)
    if unknown:
        raise ValidationError(
            f"Unknown key(s) in the '{field}' range: {', '.join(unknown)}. "
            f"Accepted: {', '.join(sorted(RANGE_KEYS))}.",
            code="sweep_space_invalid",
            detail={"field": field},
        )
    low, high = _number(field, spec, "min"), _number(field, spec, "max")
    raw_count = spec.get("count", 3)
    if (
        isinstance(raw_count, bool)
        or not isinstance(raw_count, int | float)
        or raw_count != int(raw_count)
    ):
        raise ValidationError(
            f"In the '{field}' range, count must be an integer.",
            code="sweep_range_invalid",
            detail={"field": field},
        )
    count = int(raw_count)
    if count < 2:
        raise ValidationError(
            f"In the '{field}' range, count must be at least 2.",
            code="sweep_range_invalid",
            detail={"field": field},
        )
    if count > MAX_VALUES_PER_FIELD:
        raise ValidationError(
            f"At most {MAX_VALUES_PER_FIELD} values can be tried for '{field}'; {count} requested.",
            code="sweep_space_too_wide",
            detail={"field": field},
        )
    if not low < high:
        raise ValidationError(
            f"In the '{field}' range, min must be less than max.",
            code="sweep_range_invalid",
            detail={"field": field},
        )
    scale = spec.get("scale", "linear")
    if scale not in {"linear", "log"}:
        raise ValidationError(
            f"In the '{field}' range, scale must be 'linear' or 'log'.",
            code="sweep_space_invalid",
            detail={"field": field},
        )
    if scale == "log":
        if low <= 0:
            raise ValidationError(
                f"In the logarithmic '{field}' range, min must be greater than zero.",
                code="sweep_range_invalid",
                detail={"field": field},
            )
        ratio = high / low
        values = [float(f"{low * ratio ** (i / (count - 1)):.6g}") for i in range(count)]
    else:
        step = (high - low) / (count - 1)
        values = [round(low + step * i, 10) for i in range(count)]
    # If integer bounds were given, integers are generated; otherwise values
    # like `lora_r: 8.0` fail template validation.
    if isinstance(spec["min"], int) and isinstance(spec["max"], int):
        values = sorted({round(v) for v in values})
    return values


def _values(field: str, spec: Any) -> list[Any]:
    """Values to try for a field.

    Two forms are accepted:
      - list: values to try directly,
      - {"min", "max", "count", "scale"}: numeric values that split the range
        evenly (or logarithmically).
    """
    if isinstance(spec, list):
        values = spec
    elif isinstance(spec, dict) and {"min", "max"} <= set(spec):
        values = _range_values(field, spec)
    else:
        raise ValidationError(
            f"The search space for '{field}' must be a list or {{min, max, count}}.",
            code="sweep_space_invalid",
            detail={"field": field},
        )

    if not values:
        raise ValidationError(
            f"No values given for '{field}'.", code="sweep_space_empty", detail={"field": field}
        )
    if len(values) > MAX_VALUES_PER_FIELD:
        raise ValidationError(
            f"At most {MAX_VALUES_PER_FIELD} values can be tried for '{field}'; "
            f"{len(values)} given.",
            code="sweep_space_too_wide",
            detail={"field": field},
        )
    # The same value twice: the same trial runs twice, GPU hours are wasted and
    # the same configuration becomes two rows in the ranking.
    seen: set[str] = set()
    for value in values:
        key = json.dumps(value, sort_keys=True, default=str)
        if key in seen:
            raise ValidationError(
                f"The value {key} was given more than once for '{field}'.",
                code="sweep_duplicate_values",
                detail={"field": field, "value": key},
            )
        seen.add(key)
    return values


def assert_fields_exist(template_key: str, search_space: dict[str, Any]) -> None:
    """Are the searched fields fields that the template ACCEPTS?

    When a missing field was swept, every trial was rejected one by one because
    of `extra="forbid"`, the sweep was created as "failed" but the response
    still returned 201: the user saw "sweep started" and waited for results.
    If none of the trials to be generated would run, the sweep must NOT BE
    CREATED AT ALL.
    """
    from app.templates import get_template

    spec = get_template(template_key)
    allowed = set(spec.config_model.model_fields)
    unknown = sorted(set(search_space) - allowed)
    if unknown:
        raise ValidationError(
            f"Fields the '{template_key}' template does not have cannot be swept: "
            f"{', '.join(unknown)}. Accepted fields: {', '.join(sorted(allowed))}",
            code="sweep_unknown_field",
            detail={"unknown": unknown, "available": sorted(allowed)},
        )


def _field_adapter(spec: Any, field: str) -> Any:
    """Validator using the field's type AND bounds (ge/le) in the template."""
    from typing import Annotated

    from pydantic import TypeAdapter

    info = spec.config_model.model_fields[field]
    annotation = info.annotation
    if info.metadata:
        annotation = Annotated[annotation, *info.metadata]
    return TypeAdapter(annotation)


def _is_integer_field(spec: Any, field: str) -> bool:
    """Whether the field is an integer (`int` or `int | None`); not bool."""
    from typing import get_args

    annotation = spec.config_model.model_fields[field].annotation
    options = get_args(annotation) or (annotation,)
    kinds = {option for option in options if option is not type(None)}
    return kinds == {int}


def normalize_ranges(template_key: str, search_space: dict[str, Any]) -> dict[str, Any]:
    """Adjusts range bounds to the field's TYPE.

    `_range_values` generates integers if both bounds were written as integers.
    Because the UI sends `0` and `1` as integers in JSON, a float field
    (`weight_decay` 0-1, 3 values) tried only 0 and 1 instead of 0, 0.5, 1.
    On a float field the bounds are converted to float, on an integer field
    (`lora_r: 8.0`) to int; the list form and unknown fields stay as they
    are.
    """
    from app.templates import get_template

    spec = get_template(template_key)
    normalized: dict[str, Any] = {}
    for field, value in search_space.items():
        bounded = (
            isinstance(value, dict)
            and {"min", "max"} <= set(value)
            and field in spec.config_model.model_fields
            and all(
                isinstance(value[key], int | float) and not isinstance(value[key], bool)
                for key in ("min", "max")
            )
        )
        if not bounded:
            normalized[field] = value
            continue
        if _is_integer_field(spec, field):
            if all(float(value[key]).is_integer() for key in ("min", "max")):
                value = {**value, "min": int(value["min"]), "max": int(value["max"])}
        else:
            value = {**value, "min": float(value["min"]), "max": float(value["max"])}
        normalized[field] = value
    return normalized


def assert_values_valid(template_key: str, search_space: dict[str, Any]) -> None:
    """Does every value to try fit the field's type and bounds?

    Previously an invalid value (`learning_rate: "hizli"`, `lora_r: -1`) was
    rejected in every trial separately as "Sablon konfigurasyonu gecersiz"
    (invalid template configuration), without saying which value of which
    field was the problem.
    """
    from pydantic import ValidationError as PydanticValidationError

    from app.templates import get_template

    spec = get_template(template_key)
    for field in sorted(search_space):
        adapter = _field_adapter(spec, field)
        for value in _values(field, search_space[field]):
            try:
                adapter.validate_python(value)
            except PydanticValidationError as exc:
                reason = exc.errors()[0].get("msg", "") if exc.errors() else str(exc)
                shown = json.dumps(value, default=str)
                raise ValidationError(
                    f"The value {shown} is invalid for '{field}': {reason}",
                    code="sweep_value_invalid",
                    detail={"field": field, "value": shown},
                ) from exc


def assert_base_config(template_key: str, base_config: dict[str, Any]) -> None:
    """Are the fixed settings fields of the template?

    An unknown key would fail every trial with `extra="forbid"`; the sweep
    would be rejected as "no trial could be queued" but the reason would not
    be clear.
    """
    from app.templates import get_template

    spec = get_template(template_key)
    unknown = sorted(set(base_config) - set(spec.config_model.model_fields))
    if unknown:
        raise ValidationError(
            f"The fixed settings contain field(s) the '{template_key}' template does not have: "
            f"{', '.join(unknown)}.",
            code="sweep_base_config_invalid",
            detail={"unknown": unknown},
        )


def assert_not_preview_bound(template_key: str, search_space: dict[str, Any]) -> None:
    """Fields that determine the tokenization preview cannot be swept.

    Preview approval is tied to the dataset + base model + these fields; a
    sweep carries ONE approval. If one of these fields changed from trial to
    trial, the approval would match none of them and every trial would be
    rejected with `tokenization_preview_invalid`.
    """
    from app.services.tokenization import PREVIEW_BINDING_FIELDS
    from app.templates import get_template

    if not get_template(template_key).requires_tokenization_preview:
        return
    bound = sorted(set(search_space) & set(PREVIEW_BINDING_FIELDS))
    if bound:
        raise ValidationError(
            "Fields that determine the tokenization preview cannot be swept: "
            f"{', '.join(bound)}. Set them in the fixed settings; a single preview "
            "approval covers all trials.",
            code="sweep_preview_bound_field",
            detail={"fields": bound},
        )


def prepare(
    template_key: str,
    search_space: dict[str, Any],
    base_config: dict[str, Any],
    *,
    strategy: str,
    max_trials: int,
    seed: int,
) -> list[dict[str, Any]]:
    """Validates the sweep against the template and expands the trials.

    If none of the trials to be generated would run, or the problem is in the
    value itself (type, bound, duplicate), the sweep is NOT CREATED AT ALL and
    the field is named; trial-specific rejections (VRAM, early stopping) are
    written to the sweep with their reasons.
    """
    assert_fields_exist(template_key, search_space)
    assert_base_config(template_key, base_config)
    assert_not_preview_bound(template_key, search_space)
    search_space = normalize_ranges(template_key, search_space)
    combinations = expand(search_space, strategy=strategy, max_trials=max_trials, seed=seed)
    assert_values_valid(template_key, search_space)
    return combinations


# --- Ranking metric -----------------------------------------------------------

# Metrics the template REALLY reports in evaluation; the first is the default
# ranking metric (same order as `metric_semantics._TEMPLATE_PRIMARY`).
# The metric used to be free text and the default was `eval/loss`: the tabular
# template does not produce `eval/loss` (`eval/logloss`), and a misspelled name
# was accepted too. The sweep finished and no trial was ranked.
SWEEP_METRICS: dict[str, tuple[str, ...]] = {
    "text-classification": (
        "eval/f1_macro",
        "eval/f1_micro",
        "eval/accuracy",
        "eval/pr_auc",
        "eval/loss",
    ),
    "token-classification": (
        "eval/f1_micro",
        "eval/f1_macro",
        "eval/precision",
        "eval/recall",
        "eval/accuracy",
        "eval/loss",
    ),
    "vision-classification": ("eval/f1_macro", "eval/accuracy", "eval/loss"),
    "audio-classification": ("eval/f1_macro", "eval/accuracy", "eval/loss"),
    "tabular-classification": (
        "eval/pr_auc",
        "eval/f1_macro",
        "eval/roc_auc",
        "eval/accuracy",
        "eval/f1_micro",
        "eval/logloss",
    ),
    "asr-whisper-lora": (
        "eval/wer_normalized",
        "eval/cer_normalized",
        "eval/wer_raw",
        "eval/cer_raw",
        "eval/loss",
    ),
    "cross-encoder-rerank": (
        "eval/ndcg_at_10",
        "eval/mrr_at_10",
        "eval/ndcg_at_5",
        "eval/mrr_at_5",
        "eval/pair_accuracy",
        "eval/pair_f1",
        "eval/loss",
    ),
    "embedding-finetune": (
        "eval/mrr",
        "eval/recall@10",
        "eval/recall@5",
        "eval/recall@1",
        "eval/loss",
    ),
    "llm-sft-lora": ("eval/loss", "eval/perplexity"),
    "llm-continued-pretrain": ("eval/perplexity", "eval/loss"),
    "llm-orpo-lora": (
        "eval/rewards/accuracies",
        "eval/rewards/margins",
        "eval/loss",
        "eval/nll_loss",
    ),
}

# Metric families whose k is configurable (the evaluation k list is in the config).
_METRIC_FAMILIES: dict[str, tuple[re.Pattern[str], ...]] = {
    "cross-encoder-rerank": (re.compile(r"^eval/(ndcg|mrr)_at_\d+$"),),
    "embedding-finetune": (re.compile(r"^eval/recall@\d+$"),),
}


def metric_options(template_key: str) -> list[str]:
    return list(SWEEP_METRICS.get(template_key, ("eval/loss",)))


def normalize_metric_key(template_key: str, key: str | None) -> str:
    """Normalizes the ranking metric to `eval/<name>`; 422 if the template does not produce it.

    `f1_macro`, `eval_f1_macro` and `eval/f1_macro` are the same metric. If
    empty, the template's natural metric is chosen.
    """
    from app.services.metric_semantics import strip_prefix

    options = metric_options(template_key)
    raw = (key or "").strip()
    if not raw:
        return options[0]
    candidate = f"eval/{strip_prefix(raw)}"
    if candidate in options or any(
        pattern.match(candidate) for pattern in _METRIC_FAMILIES.get(template_key, ())
    ):
        return candidate
    raise ValidationError(
        f"The '{raw}' metric is not one the '{template_key}' template reports. "
        f"Options: {', '.join(options)}.",
        code="sweep_metric_unknown",
        detail={"metric": raw, "available": ", ".join(options)},
    )


def metric_value(metrics: dict[str, Any], key: str) -> float | None:
    """The ranking metric in the trial's last metrics (`eval/x` or `eval_x`)."""
    for candidate in (key, key.replace("eval/", "eval_", 1)):
        value = metrics.get(candidate)
        if isinstance(value, int | float) and not isinstance(value, bool):
            return float(value)
    return None


def reported_metrics(metrics_by_trial: list[dict[str, Any]]) -> list[str]:
    """Evaluation metrics the trials actually produced (system numbers excluded)."""
    from app.services.metric_semantics import is_system_metric

    found: set[str] = set()
    for metrics in metrics_by_trial:
        for key, value in metrics.items():
            if not key.startswith("eval/") or is_system_metric(key):
                continue
            if isinstance(value, int | float) and not isinstance(value, bool):
                found.add(key)
    return sorted(found)


def expand(
    search_space: dict[str, Any],
    *,
    strategy: str = "grid",
    max_trials: int = MAX_TRIALS,
    seed: int = 42,
) -> list[dict[str, Any]]:
    """Expands the search space into trial configurations.

    `grid` is the full cartesian product and is REJECTED if it exceeds the
    limit - silently truncating would mean claiming we ran the sweep the user
    asked for when we did not. `random` is a seeded sample WITHOUT REPEATS.
    """
    if strategy not in STRATEGIES:
        raise ValidationError(
            f"Unknown strategy: '{strategy}'. Options: {', '.join(sorted(STRATEGIES))}.",
            code="sweep_strategy_unknown",
        )
    if not search_space:
        raise ValidationError("The search space is empty.", code="sweep_space_empty")
    if not 1 <= max_trials <= MAX_TRIALS:
        raise ValidationError(
            f"max_trials must be between 1 and {MAX_TRIALS}.", code="sweep_trials_invalid"
        )

    fields = sorted(search_space)
    grids = [_values(field, search_space[field]) for field in fields]
    total = 1
    for values in grids:
        total *= len(values)

    if strategy == "grid":
        if total > max_trials:
            raise ValidationError(
                f"The full cartesian product yields {total} trials; the limit is {max_trials}. "
                "Narrow the search space or choose strategy='random'.",
                code="sweep_grid_too_large",
            )
        combinations = list(itertools.product(*grids))
    else:
        rng = random.Random(seed)
        combinations = list(itertools.product(*grids))
        rng.shuffle(combinations)
        combinations = combinations[:max_trials]

    return [dict(zip(fields, combo, strict=True)) for combo in combinations]


# Trial statuses not decided yet. `orphaned` is here too: the runner may come
# back and finish the job; the sweep is not called "done" early.
_UNDECIDED_TRIAL_STATUSES = frozenset({"queued", "preparing", "running", "orphaned"})


def final_sweep_status(trial_statuses: list[str]) -> str | None:
    """The sweep's final status if all trials are decided; otherwise None.

    `completed` if at least one trial completed (the search produced a result;
    failed ones are counted in the `failures` section of the summary), `failed`
    if none completed.
    """
    if not trial_statuses or any(s in _UNDECIDED_TRIAL_STATUSES for s in trial_statuses):
        return None
    return "completed" if "completed" in trial_statuses else "failed"


async def refresh_status(session: Any, sweep_id: Any) -> str | None:
    """Updates the sweep's status if the trials are done (BUG-18).

    The status used to be written only at creation: the sweep still showed
    `running` after all trials had finished. Called whenever a trial moves to
    a terminal status (runner verdict, cancel in the queue).
    """
    from sqlalchemy import select

    from app.db.base import utcnow
    from app.models.sweep import HyperparameterSweep
    from app.models.training import TrainingJob

    sweep = (
        await session.execute(select(HyperparameterSweep).where(HyperparameterSweep.id == sweep_id))
    ).scalar_one_or_none()
    if sweep is None:
        return None
    rows = await session.execute(select(TrainingJob.status).where(TrainingJob.sweep_id == sweep_id))
    statuses = [str(status) for status in rows.scalars()]
    final = final_sweep_status(statuses)
    if final is None:
        # A new trial joined a finished sweep (shrunk retry after OOM): the sweep
        # is reopened and decided again when the trial finishes.
        if sweep.status in {"completed", "failed"}:
            sweep.status = "running"
            sweep.finished_at = None
        return str(sweep.status)
    if sweep.status != final:
        sweep.status = final
        sweep.finished_at = utcnow()
    return final


def rank_trials(trials: list[dict[str, Any]], metric_key: str) -> list[dict[str, Any]]:
    """Ranks trials by the metric; the direction comes from `registry.is_better`.

    Trials without the metric are NOT DROPPED FROM THE LIST; they go last and
    get no `rank`: "bad result" and "no result" are not the same thing.
    """
    from app.services.metric_semantics import lower_is_better as _lower

    lower_is_better = _lower(metric_key)
    scored = [t for t in trials if isinstance(t.get("metric_value"), int | float)]
    unscored = [t for t in trials if not isinstance(t.get("metric_value"), int | float)]
    scored.sort(key=lambda t: float(t["metric_value"]), reverse=not lower_is_better)
    for index, trial in enumerate(scored, start=1):
        trial["rank"] = index
    for trial in unscored:
        trial["rank"] = None
    return scored + unscored


# If the winner's margin is smaller than this fraction of the spread between
# trials, the ranking may change with the next seed.
NARROW_MARGIN_RATIO = 0.10


def summarize(
    trials: list[dict[str, Any]],
    metric_key: str,
    *,
    sweep: Any | None = None,
) -> dict[str, Any]:
    """Summary of the sweep: what was found, at WHAT COST, and how certain.

    Naming the best trial is not enough. Three more things are needed:

    **Budget.** How many trials the sweep asked for, how many it could queue,
    how many failed and how long it took in total. Without these numbers the
    sentence "this is the best configuration" hides how much of the search
    actually happened. The winner of a sweep where half the trials died with
    OOM is not the winner of the search but the winner of THE SURVIVORS.

    **Reproducibility.** Without the strategy and seed written down, the same
    sweep cannot be produced a second time. With the `random` strategy the
    seed directly determines which combinations were tried.

    **Uncertainty.** If the gap between the winner and the runner-up is small
    next to the spread between trials, the ranking may be noise. This was
    already said through `margin_is_narrow`; now a count of "how many trials
    are closer than the winner's margin" was added - with a narrow margin it
    shows how many candidates really cannot be told apart.
    """
    ranked = rank_trials(trials, metric_key)
    scored = [t for t in ranked if t.get("rank")]
    statuses: dict[str, int] = {}
    for trial in trials:
        statuses[str(trial.get("status"))] = statuses.get(str(trial.get("status")), 0) + 1

    # Failed trials are not skipped SILENTLY: how many and WHY. A trial the user
    # cancelled does not count as failed; it shows in the status counts.
    failures: dict[str, int] = {}
    for trial in trials:
        code = trial.get("error_code")
        if code and code != "cancelled":
            failures[str(code)] = failures.get(str(code), 0) + 1

    durations = [
        float(t["duration_seconds"])
        for t in trials
        if isinstance(t.get("duration_seconds"), int | float)
    ]

    from app.services.comparison import lower_is_better

    summary: dict[str, Any] = {
        "metric_key": metric_key,
        # The direction comes from the backend; if the UI kept its own list the
        # two would drift apart over time.
        "lower_is_better": lower_is_better(metric_key),
        "trial_count": len(trials),
        "scored_count": len(scored),
        "statuses": statuses,
        "best": scored[0] if scored else None,
        "trials": ranked,
        "budget": {
            # An unmeasured duration is NOT made up; how many trials measured it is written.
            "measured_trials": len(durations),
            "total_seconds": round(sum(durations)) if durations else None,
            "mean_seconds": round(sum(durations) / len(durations)) if durations else None,
            "max_seconds": round(max(durations)) if durations else None,
        },
        "failures": {
            "count": sum(failures.values()),
            "by_code": failures,
            # Trials without a score that did not fail: they may still be running
            # or may not have produced the metric. "Bad result" and "no result"
            # are not the same thing.
            "unscored_count": len(trials) - len(scored),
        },
    }

    if sweep is not None:
        summary["reproduction"] = {
            "strategy": getattr(sweep, "strategy", None),
            "seed": getattr(sweep, "seed", None),
            "requested_trials": getattr(sweep, "requested_trials", None),
            "queued_trials": getattr(sweep, "queued_trials", None),
            "search_space": getattr(sweep, "search_space_json", None),
            # Combinations rejected by preflight: the part of the search that
            # DID NOT HAPPEN.
            "rejected": list(getattr(sweep, "rejected_json", None) or []),
        }
        requested = getattr(sweep, "requested_trials", 0) or 0
        queued = getattr(sweep, "queued_trials", 0) or 0
        summary["reproduction"]["coverage"] = (
            round(len(scored) / requested, 4) if requested else None
        )
        summary["reproduction"]["rejected_count"] = max(0, requested - queued)

    if len(scored) >= 2:
        first = float(scored[0]["metric_value"])
        second = float(scored[1]["metric_value"])
        spread = [float(t["metric_value"]) for t in scored]
        margin = abs(first - second)
        value_range = max(spread) - min(spread)
        summary["margin"] = round(margin, 6)
        summary["range"] = round(value_range, 6)
        summary["margin_is_narrow"] = value_range > 0 and margin < value_range * NARROW_MARGIN_RATIO
        # Trials that are CLOSER to the winner than the winner's margin.
        # In practice these are candidates that cannot be told apart; if the
        # "winner" were presented alone, these candidates would be invisible.
        summary["indistinguishable_count"] = sum(
            1 for value in spread[1:] if abs(value - first) <= margin
        )
        if summary["margin_is_narrow"]:
            summary["margin_note"] = (
                f"The winner's margin ({margin:.6g}) is less than "
                f"{NARROW_MARGIN_RATIO * 100:.0f}% of the spread across trials "
                f"({value_range:.6g}). This ranking may change with the next seed; "
                "do not treat the winner as a final decision."
            )
    return summary
