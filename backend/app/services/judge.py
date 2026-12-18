"""LLM-as-judge: rubric scoring and the judge's OWN reliability.

Why it is needed
----------------
In generative tasks `exact_match` is almost always zero and ROUGE-L
measures word overlap, not instruction following. These metrics do not
say which of two answers is BETTER.

Why care is needed
------------------
The judge is a model too. It carries its own uncertainty, its own bias
and its own errors. Producing a number does not mean the number
measures something. So three things are MANDATORY here:

1. **Determinism.** Temperature zero, sampling off. When the same answer
   is scored twice the same number must come out; otherwise a report
   looked at twice shows two different results.

2. **Identity.** Which model, which rubric, which scale. When the judge
   changes, the scores are NOT COMPARABLE; to know this, what was
   used must be written down.

3. **Validity check.** The judge itself is measured:
   - `parse_failure_rate`: how many answers could not be read,
   - score distribution: a judge that gives 5 to everything says nothing,
   - **reference check**: the gold answer itself is scored. A good
     judge must score it HIGHER than the model's answer. If the gap
     is closed, the judge does not discriminate and its score cannot be trusted.
   - **position swap**: two answers are compared in BOTH ORDERS.
     Details below.

Why determinism is not enough
-----------------------------
The first item above (determinism) was measured and held. But a
systematic study over 21 judges, 9 providers and about 541,000
judgments (arXiv 2606.19544) gives this finding:

    In TWO PRODUCTION JUDGES with test-retest reliability >0.95,
    severe position bias (>0.10) was found at the same time.

What we measured was exactly test-retest reliability. So a judge we
called "reliable" could be position-biased and we could not see
it.

A position swap asks about the two answers of the same pair in both
ORDERS. If the judge looks at content, it picks the same answer in both
orders. If it looks at position, it picks the SAME POSITION in both and
the two replies contradict each other. The measurement counts this
contradiction; what is counted is an observation, not an opinion.

Design note: the prompt template is generated HERE and sent to the
runner inside the spec. The runner only fills it in. So the rubric
format is defined in one place; two copies cannot drift apart.
"""

from __future__ import annotations

import hashlib
import json
from typing import Any

from app.core.errors import ValidationError

# Rubric scale. The lower bound is 1: 0 is reserved for "could not score" and
# if the two are mixed up the average silently drifts down.
MIN_SCALE = 1
MAX_SCALE = 10
DEFAULT_SCALE = (1, 5)

# The judge must write only a number; a long justification is both slow and
# harder to parse.
DEFAULT_MAX_NEW_TOKENS = 8

# The position swap has a SEPARATE, larger budget.
#
# Measured live: with 8 tokens Qwen2.5-1.5B wrote "**DAHA IYI
# CEV" to the swap prompt, used up the budget and never got to the digit.
# Eight pairs out of eight could not be read.
#
# Why separate: the scoring prompt asks for A SINGLE NUMBER and models
# answer it directly with a digit. The swap prompt asks for a CHOICE and
# models first repeat the heading, then write the choice. Two different
# output formats mean two different budgets; sharing one budget
# dragged down the measurement itself.
DEFAULT_PAIRWISE_MAX_NEW_TOKENS = 24

# Maximum number of criteria. A long rubric bloats the prompt and small models
# do not see its end.
MAX_CRITERIA = 6

# Number of samples for the reference check. Doing it on the whole set doubles
# the cost; one sample is enough to measure the ability to discriminate.
DEFAULT_REFERENCE_PROBE = 20

# Number of samples for the position swap. Each sample means TWO calls
# (two orders), so 20 samples make 40 calls. Doing it on the whole set would
# double the scoring cost and is not needed to measure bias:
# bias is a property of the judge, not of the sample.
DEFAULT_POSITION_PROBE = 20

# Below this number the position rate itself is noise. With 20 samples a
# +-0.10 deviation arises by chance with ~37% probability; the measurement
# is made but flagged as "few samples".
MIN_POSITION_PROBE = 20

# Severe-bias threshold from the literature: deviation of the first-position
# pick rate from 0.5. arXiv 2606.19544 found two PRODUCTION judges over this
# threshold - and both had passed test-retest reliability.
POSITION_BIAS_THRESHOLD = 0.10

# Rate at which the two orders contradict each other. Above this, the judge
# gives two different verdicts on the same pair.
CONFLICT_RATE_THRESHOLD = 0.20

PROMPT_TEMPLATE = """Sen tarafsiz bir degerlendiricisin.
Asagidaki cevabi verilen olcute gore puanla.

OLCUT: {criterion}
{criterion_description}

SORU:
{prompt}

BEKLENEN CEVAP:
{reference}

DEGERLENDIRILECEK CEVAP:
{answer}

{low}-{high} arasinda TEK BIR TAM SAYI yaz. Baska hicbir sey yazma.
PUAN:"""

# Position swap prompt. It is SEPARATE from the scoring prompt and does not
# affect scores: the question here is not "how many points" but "which is better".
#
# There is DELIBERATELY no tie option. A third option would let an
# undecided judge hide its bias by saying "tie" in both orders;
# a forced choice makes the bias visible.
PAIRWISE_TEMPLATE = """Sen tarafsiz bir degerlendiricisin.
Asagidaki iki cevaptan hangisi verilen olcute gore DAHA IYI?

OLCUT: {criterion}
{criterion_description}

SORU:
{prompt}

CEVAP 1:
{answer_a}

CEVAP 2:
{answer_b}

Yalnizca 1 ya da 2 yaz. Baska hicbir sey yazma.
DAHA IYI CEVAP:"""


def _criterion_list(raw: Any) -> list[dict[str, str]]:
    if not isinstance(raw, list) or not raw:
        raise ValidationError(
            "The judge rubric must contain at least one criterion.", code="judge_rubric_empty"
        )
    if len(raw) > MAX_CRITERIA:
        raise ValidationError(
            f"The rubric can have at most {MAX_CRITERIA} criteria; {len(raw)} were given.",
            code="judge_rubric_too_long",
        )
    criteria: list[dict[str, str]] = []
    seen: set[str] = set()
    for item in raw:
        if not isinstance(item, dict):
            raise ValidationError(
                "Each criterion must have the form {key, description}.",
                code="judge_rubric_invalid",
            )
        key = str(item.get("key") or "").strip()
        description = str(item.get("description") or "").strip()
        if not key or not description:
            raise ValidationError(
                "Each criterion must have a 'key' and a 'description'.",
                code="judge_rubric_invalid",
            )
        if key in seen:
            raise ValidationError(
                f"Duplicate criterion in the rubric: '{key}'.", code="judge_rubric_duplicate"
            )
        seen.add(key)
        criteria.append({"key": key, "description": description})
    return criteria


def resolve(
    config: dict[str, Any], *, model_ref: str | None, runtime: dict[str, Any] | None = None
) -> dict[str, Any] | None:
    """Judge block resolved from the suite configuration.

    Returns None if the judge is off. If it is on and there is NO model
    reference, an error is raised: silently turning it off would mean
    producing a report without the measurement the user asked for.
    """
    raw = config.get("judge")
    if not isinstance(raw, dict) or not raw.get("enabled"):
        return None

    if not model_ref:
        raise ValidationError(
            "LLM-as-judge is on but no judge model was chosen. "
            "Set metric_config.judge.base_model_id or judge.model_ref.",
            code="judge_model_required",
        )

    criteria = _criterion_list(raw.get("rubric"))
    scale = raw.get("scale") or list(DEFAULT_SCALE)
    if (
        not isinstance(scale, list)
        or len(scale) != 2
        or not all(isinstance(v, int) for v in scale)
        or not (MIN_SCALE <= scale[0] < scale[1] <= MAX_SCALE)
    ):
        raise ValidationError(
            f"The scale must have the form [low, high] within {MIN_SCALE}..{MAX_SCALE}.",
            code="judge_scale_invalid",
        )

    probe = int(raw.get("reference_probe", DEFAULT_REFERENCE_PROBE))
    if probe < 0:
        raise ValidationError("reference_probe cannot be negative.", code="judge_probe_invalid")

    position_probe = int(raw.get("position_probe", DEFAULT_POSITION_PROBE))
    if position_probe < 0:
        raise ValidationError("position_probe cannot be negative.", code="judge_probe_invalid")

    resolved = {
        "model_ref": model_ref,
        "rubric": criteria,
        "scale": list(scale),
        "max_new_tokens": int(raw.get("max_new_tokens", DEFAULT_MAX_NEW_TOKENS)),
        # Temperature CANNOT BE SET. Randomness means the same answer gets
        # two different scores; the report would not be reproducible.
        "deterministic": True,
        "prompt_template": PROMPT_TEMPLATE,
        "reference_probe": probe,
        "pairwise_template": PAIRWISE_TEMPLATE,
        "pairwise_max_new_tokens": int(
            raw.get("pairwise_max_new_tokens", DEFAULT_PAIRWISE_MAX_NEW_TOKENS)
        ),
        "position_probe": position_probe,
        "quantization": raw.get("quantization", "none"),
    }
    if runtime:
        # The judge runs in an inference session: engine and weight format affect
        # scores (bf16 transformers and NVFP4 vLLM are not the same judge).
        resolved["runtime"] = runtime
    resolved["fingerprint"] = fingerprint(resolved)
    return resolved


def fingerprint(resolved: dict[str, Any]) -> str:
    """Identity of the judge: model + rubric + scale + prompt.

    If any of these changes, scores are NOT COMPARABLE WITH EARLIER ONES.
    The fingerprint prevents comparing apples with oranges in the trend chart.
    """
    # The position swap prompt is DELIBERATELY left out of the fingerprint.
    # The fingerprint marks comparability of scores; the swap prompt
    # produces no scores, it measures the judge itself. Had it been included,
    # adding this measurement would have shown ALL past scores as not
    # comparable - though the scores did not change.
    payload = {
        "model_ref": resolved["model_ref"],
        "rubric": resolved["rubric"],
        "scale": resolved["scale"],
        "prompt_template": resolved["prompt_template"],
    }
    # The engine of a judge running in a session is part of its identity; the
    # fingerprint of a container judge (without the field) is the same as before.
    runtime = resolved.get("runtime")
    if runtime:
        payload["runtime"] = {k: runtime.get(k) for k in ("engine", "quantization")}
    canonical = json.dumps(payload, sort_keys=True, ensure_ascii=False, separators=(",", ":"))
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()[:16]


def summarize_position_probe(pairs: Any) -> dict[str, Any] | None:
    """Produces a bias measure from position swap observations.

    `pairs`: raw observations written by the container. Each item carries
    two verdicts - `first_order` (answer 1 = model, answer 2 = gold) and
    `second_order` (order reversed). Values are 1, 2 or None if unreadable.

    WHY the computation is here
    ---------------------------
    The observation comes from the container, the computation is done in
    the backend. The same split exists for scores (`score_judge`
    recomputes the numbers from predictions). Reason: if the container wrote
    a number, how that number was produced could not be checked, and it
    could silently change between container versions.

    Three measures
    --------------
    `first_position_rate`: rate at which the FIRST position is picked across
    both calls. For a judge that looks at content it is 0.5 - the same
    content is once first, once second. Deviation is position bias
    directly.

    `conflict_rate`: rate at which the two orders pick DIFFERENT content.
    Zero if the judge is consistent.

    `reference_win_rate`: gold answer's win rate among samples where both
    orders gave the same verdict. This is an accuracy signal: the gold
    answer is usually better than the model's; if the judge cannot find
    that, it does not discriminate.
    """
    if not isinstance(pairs, list) or not pairs:
        return None

    considered = 0
    unreadable = 0
    first_position_picks = 0
    decisions = 0
    conflicts = 0
    consistent = 0
    reference_wins = 0

    for pair in pairs:
        if not isinstance(pair, dict):
            continue
        considered += 1
        first = pair.get("first_order")
        second = pair.get("second_order")
        if first not in (1, 2) or second not in (1, 2):
            # An unreadable verdict is NOT a preference; it is left out of the
            # rate but counted - a high rate shows the judge is not fit for
            # this job.
            unreadable += 1
            continue
        decisions += 2
        first_position_picks += (1 if first == 1 else 0) + (1 if second == 1 else 0)

        # In the first order 1 = model, 2 = gold. Reversed in the second order.
        chose_model_first = first == 1
        chose_model_second = second == 2
        if chose_model_first != chose_model_second:
            conflicts += 1
        else:
            consistent += 1
            if not chose_model_first:
                reference_wins += 1

    if decisions == 0:
        # Measurement not possible: a few samples of the judge's raw answers
        # are carried to show WHY. Saying "unreadable" is not enough - a report
        # that does not answer whether the judge stayed silent, wrote something
        # else or went off the scale cannot be fixed.
        samples = [
            str(pair.get("first_raw") or pair.get("second_raw") or "")[:200]
            for pair in pairs
            if isinstance(pair, dict) and (pair.get("first_raw") or pair.get("second_raw"))
        ]
        return {
            "measured": False,
            "pair_count": considered,
            "unreadable_count": unreadable,
            "reason": "The judge did not state a readable preference for any pair.",
            # The UI builds its text from this code in its own language; `reason`
            # is an English fallback for API clients.
            "reason_code": "position_no_decision",
            "samples": samples[:3],
        }

    pair_count = decisions // 2
    first_position_rate = first_position_picks / decisions
    conflict_rate = conflicts / pair_count
    bias = abs(first_position_rate - 0.5)

    summary: dict[str, Any] = {
        "measured": True,
        "pair_count": pair_count,
        "unreadable_count": unreadable,
        "first_position_rate": round(first_position_rate, 4),
        "position_bias": round(bias, 4),
        "conflict_rate": round(conflict_rate, 4),
        "consistent_count": consistent,
        "reference_win_rate": (round(reference_wins / consistent, 4) if consistent else None),
        "bias_threshold": POSITION_BIAS_THRESHOLD,
        "conflict_threshold": CONFLICT_RATE_THRESHOLD,
        # With few samples the rate itself is noise; the measurement is made
        # but no decision is built on it.
        "underpowered": pair_count < MIN_POSITION_PROBE,
    }
    summary["position_biased"] = bias > POSITION_BIAS_THRESHOLD
    summary["inconsistent"] = conflict_rate > CONFLICT_RATE_THRESHOLD

    # Each warning is carried in two forms: `warnings` (English text; for API
    # clients and the old UI) and `warning_items` (machine-readable
    # code + numbers enough to build the text; the UI builds the sentence in its
    # own language). Both are produced in the same loop so they do not drift apart.
    warnings: list[str] = []
    items: list[dict[str, Any]] = []
    if summary["position_biased"]:
        first_preferred = first_position_rate > 0.5
        preferred = "first" if first_preferred else "second"
        warnings.append(
            f"The judge systematically prefers the answer in the {preferred} slot "
            f"(first-slot rate {first_position_rate:.2f}, unbiased value 0.50). "
            "Change the rubric or the judge model before using these scores "
            "for comparison."
        )
        items.append(
            {
                "code": "position_biased",
                "params": {
                    "variant": "first" if first_preferred else "second",
                    "first_position_rate": round(first_position_rate, 2),
                },
            }
        )
    if summary["inconsistent"]:
        warnings.append(
            f"The same pair got two different decisions in the two orders "
            f"(conflict rate {conflict_rate:.2f}). The judge does not produce a consistent "
            "preference."
        )
        items.append(
            {"code": "position_inconsistent", "params": {"conflict_rate": round(conflict_rate, 2)}}
        )
    if summary["underpowered"]:
        warnings.append(
            f"Only {pair_count} pairs were compared; at that size the rate itself "
            f"is noise. At least {MIN_POSITION_PROBE} pairs are recommended."
        )
        items.append(
            {
                "code": "position_underpowered",
                "params": {"pair_count": pair_count, "minimum_pairs": MIN_POSITION_PROBE},
            }
        )
    if warnings:
        summary["warnings"] = warnings
        summary["warning_items"] = items
    return summary
