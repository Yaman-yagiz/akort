"""`tabular-classification` — tabular data classification (gradient boosting).

NEEDS NO GPU: LightGBM / XGBoost run on CPU and for problems of this size they
are both faster and more accurate than deep learning. Suitable for flow/event
tables in cybersecurity and lab results in healthcare.
"""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

from app.models.enums import DatasetFormat, Modality, TaskType
from app.templates.base import TemplateSpec, register
from app.templates.common_config import RetentionConfig

# "native" = "let the algorithm do this itself". LightGBM and XGBoost handle
# both categorical variables and missing values natively; the scikit-learn
# side (logistic_regression, random_forest) DOES NOT.
#
# This rule was written for categorical encoding, but its SIBLING for missing
# values was FORGOTTEN: logistic_regression + missing_strategy="native" passed
# preflight, then failed mid-training with "ValueError: Input X contains NaN".
NATIVE_CAPABLE_ALGORITHMS = frozenset({"lightgbm", "xgboost"})


class TabularClassificationConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")

    algorithm: Literal["lightgbm", "xgboost", "random_forest", "logistic_regression"] = "lightgbm"
    seed: int = Field(default=42, ge=0, le=2**31 - 1)
    n_estimators: int = Field(default=400, ge=10, le=10_000)
    learning_rate: float = Field(default=0.05, ge=0.0001, le=1.0)
    max_depth: int = Field(default=-1, ge=-1, le=64)
    num_leaves: int = Field(default=31, ge=2, le=4096)
    min_child_samples: int = Field(default=20, ge=1, le=10_000)
    subsample: float = Field(default=0.9, gt=0.0, le=1.0)
    colsample_bytree: float = Field(default=0.9, gt=0.0, le=1.0)
    reg_lambda: float = Field(default=0.0, ge=0.0, le=100.0)

    early_stopping_rounds: int = Field(default=50, ge=0, le=1000)
    # Class imbalance is typical in cybersecurity and healthcare (Section 12.2).
    class_weighting: Literal["none", "balanced"] = "balanced"
    categorical_encoding: Literal["native", "ordinal", "one_hot"] = "native"
    missing_strategy: Literal["native", "median", "zero"] = "native"
    metric_for_best_model: Literal["f1_macro", "pr_auc", "roc_auc", "logloss"] = "pr_auc"

    # Explainability: feature importance is produced in every run.
    compute_feature_importance: bool = True
    compute_permutation_importance: bool = Field(
        default=False,
        description="More reliable but expensive; turn it off for large datasets.",
    )
    retention: RetentionConfig = Field(default_factory=RetentionConfig)

    @model_validator(mode="after")
    def _check(self) -> TabularClassificationConfig:
        if self.algorithm not in NATIVE_CAPABLE_ALGORITHMS:
            if self.categorical_encoding == "native":
                raise ValueError(
                    f"'{self.algorithm}' cannot handle categorical variables natively; "
                    "choose 'ordinal' or 'one_hot'."
                )
            if self.missing_strategy == "native":
                raise ValueError(
                    f"'{self.algorithm}' cannot handle missing values natively "
                    "(scikit-learn does not accept NaN); choose 'median' or 'zero'."
                )
        return self


SPEC = register(
    TemplateSpec(
        key="tabular-classification",
        name="Tabular Classification (Gradient Boosting)",
        description=(
            "Tabular data classification with LightGBM / XGBoost. Needs no "
            "GPU; the container gets no GPU and goes through the training queue."
        ),
        modality=Modality.TABULAR,
        task_type=TaskType.TABULAR_CLASSIFICATION,
        config_model=TabularClassificationConfig,
        image_ref="akort/training-tabular-classification:1",
        entrypoint="python -u /app/train.py",
        accepted_formats=(DatasetFormat.TABULAR,),
        requires_base_model=False,
        requires_gpu=False,
        supports_resume=False,
        tags=("tabular", "gradient-boosting", "cpu"),
    )
)
