"""The sequence length limit comes from the model, not a fixed schema value (GitHub #3).

Previously preference training and evaluation were fixed at 4,096 tokens and
encoders at 512; on a long-context model the "en fazla 4096 olmali" error
blocked queueing. The schema limit now only guards the schema; the real limit
is the model's context: a warning for causal LMs, an error for encoders with
an absolute position table.
"""

from __future__ import annotations

from types import SimpleNamespace
from typing import Any

import pytest

from .conftest import requires_docker
from .test_training_pipeline_fixes import _dataset, _model_id

CAUSAL = ("llm-sft-lora", "llm-continued-pretrain", "llm-orpo-lora")
ENCODERS = (
    "text-classification",
    "token-classification",
    "embedding-finetune",
    "cross-encoder-rerank",
)


def _schema_max(template_key: str) -> int:
    from app.templates import get_template

    schema = get_template(template_key).config_model.model_json_schema()
    return int(schema["properties"]["max_seq_length"]["maximum"])


@pytest.mark.parametrize("template_key", CAUSAL)
def test_causal_templates_accept_long_contexts(template_key: str) -> None:
    from app.templates import get_template
    from app.templates.common_config import CAUSAL_LM_MAX_SEQ_LENGTH

    assert _schema_max(template_key) == CAUSAL_LM_MAX_SEQ_LENGTH
    # The case in the issue: 8K was rejected for preference training.
    config = get_template(template_key).config_model.model_validate({"max_seq_length": 16384})
    assert config.max_seq_length == 16384


@pytest.mark.parametrize("template_key", ENCODERS)
def test_encoder_templates_go_up_to_long_position_tables(template_key: str) -> None:
    from app.templates.common_config import ENCODER_MAX_SEQ_LENGTH

    assert _schema_max(template_key) == ENCODER_MAX_SEQ_LENGTH


def test_evaluation_suite_is_not_capped_at_4096() -> None:
    from app.templates.common_config import CAUSAL_LM_MAX_SEQ_LENGTH

    assert _schema_max("evaluation-only") == CAUSAL_LM_MAX_SEQ_LENGTH


def _model(family: str, context: int) -> Any:
    return SimpleNamespace(family=family, context_length=context)


def test_an_encoder_cannot_go_past_its_position_table() -> None:
    from app.services.training_jobs import encoder_positions_issue

    fields = {"max_seq_length"}
    issue = encoder_positions_issue(_model("bert", 512), seq_len=1024, config_fields=fields)
    assert issue is not None
    assert (issue.code, issue.severity, issue.field) == (
        "seq_exceeds_model_positions",
        "error",
        "max_seq_length",
    )
    assert issue.fix == {"max_seq_length": 512}
    assert encoder_positions_issue(_model("bert", 512), seq_len=512, config_fields=fields) is None


def test_roberta_family_loses_two_positions_to_the_padding_offset() -> None:
    from app.services.training_jobs import encoder_positions_issue

    fields = {"max_seq_length"}
    roberta = _model("xlm-roberta", 514)
    assert encoder_positions_issue(roberta, seq_len=512, config_fields=fields) is None
    issue = encoder_positions_issue(roberta, seq_len=513, config_fields=fields)
    assert issue is not None and issue.fix == {"max_seq_length": 512}


def test_unknown_position_table_is_not_guessed() -> None:
    from app.services.training_jobs import encoder_positions_issue

    assert encoder_positions_issue(_model("bert", 0), seq_len=8192, config_fields=set()) is None


def test_the_evaluator_clamps_an_encoder_to_its_tokenizer_limit() -> None:
    from .test_evaluation_split import _evaluator_namespace

    clamp = _evaluator_namespace("encoder_max_length")["encoder_max_length"]
    logged: list[str] = []
    reporter = SimpleNamespace(log=logged.append)

    assert clamp(4096, SimpleNamespace(model_max_length=512), reporter) == 512
    assert "512 kullanildi" in logged[0]
    # A tokenizer that reports no ceiling (transformers writes a huge number) does not limit.
    assert clamp(4096, SimpleNamespace(model_max_length=int(1e30)), reporter) == 4096
    assert clamp(256, SimpleNamespace(model_max_length=512), reporter) == 256
    assert len(logged) == 1


@requires_docker
@pytest.mark.integration
async def test_preflight_blocks_a_bert_run_longer_than_its_positions(
    client: Any, researcher_headers: dict[str, str], seeded: dict[str, Any]
) -> None:
    project_id = str(seeded["project_id"])
    rows = [
        {"text": f"ornek metin {i} {'saldiri' if i % 2 else 'normal'}", "label": ["a", "b"][i % 2]}
        for i in range(40)
    ]
    version_id = await _dataset(
        client,
        researcher_headers,
        project_id,
        task_type="text-classification",
        dataset_format="text-classification",
        rows=rows,
    )
    encoder = await _model_id("bert-base-turkish-cased")

    async def preflight(seq: int) -> dict[str, Any]:
        response = await client.post(
            "/api/v1/training/preflight",
            json={
                "project_id": project_id,
                "template_key": "text-classification",
                "config": {"max_seq_length": seq, "per_device_batch_size": 8},
                "dataset_version_id": version_id,
                "base_model_id": encoder,
            },
            headers=researcher_headers,
        )
        assert response.status_code == 200, response.text
        return response.json()

    too_long = await preflight(1024)
    issues = {issue["code"]: issue for issue in too_long["issues"]}
    assert too_long["can_queue"] is False
    assert issues["seq_exceeds_model_positions"]["fix"] == {"max_seq_length": 512}

    fits = await preflight(512)
    assert "seq_exceeds_model_positions" not in {issue["code"] for issue in fits["issues"]}
