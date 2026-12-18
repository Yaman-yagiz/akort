"""The same setting must be read by both pipelines.

`turkish_normalization` was wired to the TRAINING script but not to the separate
EVALUATION pipeline. Result: for the same data, training would produce one WER and
the separate evaluation another, and the user would have no way to explain the
difference.

This is the very bug class chased many times in this project - and this time
I introduced it myself.
"""

from __future__ import annotations

import ast
import inspect
import textwrap
from pathlib import Path

from app.services.evaluation import score_asr
from app.services.metrics_compute import asr_metrics, normalize_generic, normalize_turkish

# An English sentence: the Turkish rule turns "I" into "ı" and every "I"
# breaks. A concrete example where the two normalizations give DIFFERENT results.
ENGLISH = "I Have Issues"


def test_the_two_normalizers_really_differ() -> None:
    """If the difference were not real, the tests below would pass for nothing."""
    assert normalize_turkish(ENGLISH) != normalize_generic(ENGLISH)
    assert normalize_turkish(ENGLISH).startswith("ı")
    assert normalize_generic(ENGLISH).startswith("i")


def test_the_flag_changes_the_measured_wer() -> None:
    references = [ENGLISH]
    hypotheses = ["i have issues"]
    turkish = asr_metrics(references, hypotheses, turkish=True)
    generic = asr_metrics(references, hypotheses, turkish=False)
    # With the Turkish rule the reference becomes "ı have issues" and does not
    # match the hypothesis; with the generic rule both become "i have issues".
    assert turkish["wer_normalized"] > 0
    assert generic["wer_normalized"] == 0


def test_the_evaluation_path_honours_the_flag() -> None:
    predictions = [{"y_true": ENGLISH, "y_pred": "i have issues"}]
    assert score_asr(predictions, turkish=False)["wer_normalized"] == 0
    assert score_asr(predictions, turkish=True)["wer_normalized"] > 0


def test_the_flag_defaults_to_turkish() -> None:
    """The platform's target language is Turkish; the default must not change."""
    predictions = [{"y_true": ENGLISH, "y_pred": "i have issues"}]
    assert score_asr(predictions)["wer_normalized"] > 0


def test_the_scoring_entrypoint_reads_the_suite_config() -> None:
    """The flag must REACH `score_asr`; it must not be left to the default."""
    from app.services import evaluation

    source = inspect.getsource(evaluation.score_evaluation_run)
    assert 'turkish=bool(config.get("turkish_normalization", True))' in source


def test_the_bootstrap_uses_the_same_normalizer() -> None:
    """The confidence interval cannot be computed with a DIFFERENT rule than the mean.

    If the inner function does not receive the flag, the mean is computed with the
    generic rule and the interval with the Turkish rule, and the two do not agree.
    """
    source = textwrap.dedent(inspect.getsource(score_asr))
    tree = ast.parse(source)
    calls = [
        node
        for node in ast.walk(tree)
        if isinstance(node, ast.Call) and ast.unparse(node.func).endswith("asr_metrics")
    ]
    assert len(calls) == 2, "two asr_metrics calls expected"
    for call in calls:
        keywords = {kw.arg for kw in call.keywords}
        assert "turkish" in keywords, "one of the calls does not carry the flag"


def test_the_training_script_reads_the_same_field() -> None:
    """The training side must read the same field name too."""
    script = (Path(__file__).resolve().parents[2] / "training" / "asr" / "train.py").read_text(
        encoding="utf-8"
    )
    assert 'turkish=bool(config.get("turkish_normalization", True))' in script
