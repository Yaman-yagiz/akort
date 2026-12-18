"""Make or buy: does this hardware pay for itself?

Why not the price of a single run
---------------------------------
"This run cost $0.14" is true but does not drive a decision;
electricity cost is noise at this scale. The USEFUL form of a comparison in
currency is not a single run but RECURRING volume: "if I train 50M tokens a
month, my own machine or the cloud".

The difference: on own hardware the BULK of the cost is upfront and sunk
(the card), the marginal part is small (electricity). In the cloud it is the
opposite: zero upfront cost, high marginal cost. The two lines cross at a
point, and that point together with your volume makes the decision.

    own    = depreciation/month + hours x (power_kW x electricity_price)
    cloud  = hours x hourly_rent            (GPU rental)
             or tokens x token_price        (managed fine-tuning API)

Break-even point: depreciation / (cloud hourly cost - own hourly
marginal cost).

What this module does not make up
---------------------------------
Prices vary by machine, country and date; so the electricity price and
the hardware cost are taken FROM THE USER. Throughput is not made up: it is
MEASURED from the platform's own runs. If it has not been measured, no
calculation is made and "not measured" is reported.

Reference cloud prices are below, together with their date. They are not a
PRICE QUOTE but an order-of-magnitude marker; the user can override them
with their own quote.
"""

from __future__ import annotations

import statistics
import uuid
from dataclasses import dataclass
from typing import Any, Literal

# Hours per month. 365/12 x 24 = 730.
HOURS_PER_MONTH = 730.0

# In practice a machine does not spend the whole month training: cooling,
# maintenance, data preparation and idle hours exist. Demand above this
# ratio is flagged as "possible but not realistic".
PRACTICAL_DUTY_CYCLE = 0.70


@dataclass(frozen=True, slots=True)
class CloudOption:
    """The cloud option being compared."""

    key: str
    name: str
    kind: Literal["per_hour", "per_token"]
    price: float
    """Hourly USD for `per_hour`; USD per 1M tokens for `per_token`."""

    note: str
    as_of: str


# Reference prices. They change; that is why `as_of` is a required field.
CLOUD_OPTIONS: list[CloudOption] = [
    CloudOption(
        key="rtx-4090-community",
        name="RTX 4090 rental (community cloud)",
        kind="per_hour",
        price=0.35,
        note="Vast.ai / RunPod community tier; spot-like, may be interrupted.",
        as_of="2025-06",
    ),
    CloudOption(
        key="a100-40gb",
        name="A100 40 GB rental",
        kind="per_hour",
        price=1.29,
        note="RunPod secure cloud, typical price.",
        as_of="2025-06",
    ),
    CloudOption(
        key="h100-80gb",
        name="H100 80 GB rental",
        kind="per_hour",
        price=2.49,
        note="RunPod secure cloud, typical price.",
        as_of="2025-06",
    ),
    CloudOption(
        key="together-lora-16b",
        name="Together AI LoRA fine-tuning (<=16B)",
        kind="per_token",
        price=0.48,
        note="Managed service: you CANNOT run your own training script.",
        as_of="2025-06",
    ),
    CloudOption(
        key="openai-4o-mini",
        name="OpenAI gpt-4o-mini fine-tuning",
        kind="per_token",
        price=3.00,
        note="Managed service; you cannot download the model weights.",
        as_of="2025-06",
    ),
]
CLOUD_INDEX = {o.key: o for o in CLOUD_OPTIONS}


# A rented GPU may be faster than our machine and finish the job in less
# time. Since we have NOT MEASURED that speed the default is 1.0: the
# calculation assumes the cloud runs for the same time. This assumption is BIASED
# toward the cloud (in reality fewer hours, less money) and is stated openly in the reply.
DEFAULT_CLOUD_RELATIVE_SPEED = 1.0


def _per_hour_cost(option: CloudOption, tokens_per_second: float) -> float:
    """HOURLY cost of the option.

    Token-priced options are converted to hours with the measured speed: as many
    tokens as this machine processes in an hour, that many tokens are paid for in
    the cloud. A comparison is only possible on the cost of the same JOB.
    """
    if option.kind == "per_hour":
        return option.price
    tokens_per_hour = tokens_per_second * 3600.0
    return option.price * tokens_per_hour / 1_000_000.0


def analyze(
    *,
    tokens_per_second: float,
    tokens_per_month: float,
    hardware_price: float,
    amortization_months: int,
    electricity_price_per_kwh: float,
    power_watts: float,
    options: list[CloudOption] | None = None,
    currency: str = "USD",
    cloud_relative_speed: float = DEFAULT_CLOUD_RELATIVE_SPEED,
) -> dict[str, Any]:
    """Break-even calculation.

    `tokens_per_second` must be MEASURED from the platform's own runs;
    a made-up speed makes the whole table wrong.
    """
    if tokens_per_second <= 0:
        raise ValueError("A measured throughput is required.")
    if amortization_months <= 0:
        raise ValueError("The amortization period must be positive.")

    options = options or CLOUD_OPTIONS
    tokens_per_hour = tokens_per_second * 3600.0
    hours_needed = tokens_per_month / tokens_per_hour if tokens_per_hour else None

    monthly_amortization = hardware_price / amortization_months
    own_per_hour = (power_watts / 1000.0) * electricity_price_per_kwh
    own_electricity = (hours_needed or 0.0) * own_per_hour
    own_total = monthly_amortization + own_electricity

    comparisons: list[dict[str, Any]] = []
    for option in options:
        # With hourly rental a speed difference shortens the DURATION; with token
        # pricing it makes no difference (paid per token).
        speed = cloud_relative_speed if option.kind == "per_hour" else 1.0
        cloud_hours = (hours_needed or 0.0) / speed
        cloud_per_hour = _per_hour_cost(option, tokens_per_second)
        cloud_total = cloud_hours * cloud_per_hour
        # Our own machine does not get faster: the comparison is based on the same JOB,
        # so the margin is measured against our hours.
        margin = cloud_per_hour / speed - own_per_hour
        if margin > 0:
            breakeven_hours = monthly_amortization / margin
            breakeven_tokens = breakeven_hours * tokens_per_hour
        else:
            # The cloud's marginal cost is cheaper than electricity: at any
            # volume the hardware does NOT pay for itself.
            breakeven_hours = None
            breakeven_tokens = None
        comparisons.append(
            {
                "key": option.key,
                "name": option.name,
                "kind": option.kind,
                "price": option.price,
                "as_of": option.as_of,
                "note": option.note,
                "cloud_cost_per_hour": round(cloud_per_hour, 4),
                "cloud_hours_per_month": round(cloud_hours, 1),
                "cloud_cost_per_month": round(cloud_total, 2),
                "delta_per_month": round(cloud_total - own_total, 2),
                "own_is_cheaper": cloud_total > own_total,
                "breakeven_hours_per_month": (
                    round(breakeven_hours, 1) if breakeven_hours is not None else None
                ),
                "breakeven_tokens_per_month": (
                    int(breakeven_tokens) if breakeven_tokens is not None else None
                ),
                "breakeven_reachable": (
                    None
                    if breakeven_hours is None
                    else breakeven_hours <= HOURS_PER_MONTH * PRACTICAL_DUTY_CYCLE
                ),
            }
        )

    capacity_tokens = tokens_per_hour * HOURS_PER_MONTH * PRACTICAL_DUTY_CYCLE
    return {
        "currency": currency,
        # Known bias of the calculation. A reader should not trust the result
        # without seeing it; if the rented card is faster the cloud is cheaper.
        "assumptions": {
            "cloud_relative_speed": cloud_relative_speed,
            "cloud_speed_is_measured": False,
            "bias": (
                "The rented GPU's speed was not measured; it is assumed to run for the same "
                "time. In reality a faster card finishes the job sooner, so the calculation "
                "is biased in favour of YOUR OWN HARDWARE."
                if cloud_relative_speed <= 1
                else "The rented GPU's speed was not measured; the ratio the user entered "
                f"({cloud_relative_speed:g}x) was used."
            ),
            "practical_duty_cycle": PRACTICAL_DUTY_CYCLE,
        },
        "measured": {
            "tokens_per_second": round(tokens_per_second, 2),
            "tokens_per_hour": int(tokens_per_hour),
            "power_watts": power_watts,
        },
        "demand": {
            "tokens_per_month": int(tokens_per_month),
            "hours_per_month": round(hours_needed, 1) if hours_needed is not None else None,
            # If demand exceeds the machine's realistic capacity, the problem is the
            # HARDWARE, not the math; that must be said before the price.
            "exceeds_capacity": (
                hours_needed is not None and hours_needed > HOURS_PER_MONTH * PRACTICAL_DUTY_CYCLE
            ),
            "practical_capacity_tokens_per_month": int(capacity_tokens),
        },
        "own": {
            "monthly_amortization": round(monthly_amortization, 2),
            "electricity_per_month": round(own_electricity, 2),
            "marginal_cost_per_hour": round(own_per_hour, 4),
            "total_per_month": round(own_total, 2),
            "cost_per_million_tokens": (
                round(own_total / (tokens_per_month / 1_000_000.0), 4)
                if tokens_per_month > 0
                else None
            ),
        },
        "cloud": comparisons,
    }


async def measured_throughput(
    session: Any,
    *,
    project_id: uuid.UUID | None = None,
    base_model_id: uuid.UUID | None = None,
    gpu_model: str | None = None,
) -> dict[str, Any]:
    """Tokens/second MEASURED from the platform's OWN runs.

    The median is used: a single fast or slow run skews the average.
    Without a measurement no value is produced; the caller should tell the
    user "run a training first".

    Speed depends on the model and the card: if `base_model_id` is given only
    runs of that model, if `gpu_model` is given only runs of jobs on that card
    are counted. Previously the median over all projects, all models and machines
    was taken (0.5B mixed with 32B).
    """
    from sqlalchemy import select

    from app.models.enums import JobStatus
    from app.models.infra import ComputeNode
    from app.models.training import TrainingJob, TrainingRun

    stmt = (
        select(TrainingRun.throughput_json, TrainingRun.peak_vram_mb)
        .join(TrainingJob, TrainingJob.id == TrainingRun.job_id)
        .where(TrainingRun.is_mock.is_(False))
        # Only completed runs: the speed of an interrupted or failed run carries
        # warm-up and loading overhead (the UI also says "completed runs").
        .where(TrainingJob.status == str(JobStatus.COMPLETED))
    )
    if project_id is not None:
        stmt = stmt.where(TrainingRun.project_id == project_id)
    if base_model_id is not None:
        stmt = stmt.where(TrainingJob.base_model_id == base_model_id)
    if gpu_model:
        stmt = stmt.join(ComputeNode, ComputeNode.id == TrainingJob.node_id).where(
            ComputeNode.gpu_model == gpu_model
        )
    rows = (await session.execute(stmt)).all()

    values = [
        float(throughput["tokens_per_sec"])
        for throughput, _ in rows
        if isinstance(throughput, dict)
        and isinstance(throughput.get("tokens_per_sec"), int | float)
        and float(throughput["tokens_per_sec"]) > 0
    ]
    scope = {
        "base_model_id": str(base_model_id) if base_model_id else None,
        "gpu_model": gpu_model,
    }
    if not values:
        return {"measured": False, "run_count": 0, "tokens_per_second": None, **scope}
    return {
        **scope,
        "measured": True,
        "run_count": len(values),
        "tokens_per_second": round(statistics.median(values), 2),
        "min": round(min(values), 2),
        "max": round(max(values), 2),
    }
