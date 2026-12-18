"""Tabular data classification — gradient boosting (CPU).

This template does NOT USE the GPU. On structured tables with tens of thousands
of rows deep learning rarely beats gradient boosting; in exchange, training takes
hours instead of minutes. So the job runs on the `cpu` queue and
leaves the VRAM budget to LLM training.

Class imbalance is the rule in this domain (fraud, intrusion detection, rare
diagnoses). That is why the default metric is PR-AUC, not ROC-AUC: on a dataset
that is 99.9% negative ROC-AUC looks optimistic, PR-AUC does not.
"""

from __future__ import annotations

import contextlib
import json
import math
import sys
import time
from typing import Any

import numpy as np

sys.path.insert(0, "/app")

from common.data import load_dataset_rows
from common.reporter import (
    EXIT_CANCELLED,
    EXIT_ERROR,
    EXIT_OOM,
    EXIT_SUCCESS,
    OUTPUT_DIR,
    Reporter,
    ReporterConfig,
    directory_size,
    load_config,
    set_seed,
    upload_directory,
    write_versions,
)

MISSING_SENTINEL = "__missing__"

# Metrics PRODUCED during evaluation (see `classification_metrics`).
# The `metric_for_best_model` options in the schema must be a subset of these.
EVAL_METRICS = ("f1_macro", "f1_micro", "accuracy", "logloss", "roc_auc", "pr_auc")

# The metric early stopping tracks: the library's BUILT-IN equivalent.
# Those without one (f1_macro, multi-class PR-AUC in LightGBM) are tracked
# with a custom evaluation function.
_LGBM_BUILTIN = {
    ("pr_auc", True): "average_precision",
    ("roc_auc", True): "auc",
    ("roc_auc", False): "auc_mu",
    ("logloss", True): "binary_logloss",
    ("logloss", False): "multi_logloss",
}
_XGB_BUILTIN = {
    ("pr_auc", True): "aucpr",
    ("pr_auc", False): "aucpr",
    ("roc_auc", True): "auc",
    ("roc_auc", False): "auc",
    ("logloss", True): "logloss",
    ("logloss", False): "mlogloss",
}


def _metric_from_probabilities(
    name: str, y_true: np.ndarray, probabilities: np.ndarray, class_count: int
) -> float:
    """Custom metric for early stopping; the SAME computation as the reported metric."""
    probabilities = np.asarray(probabilities, dtype=np.float64)
    if probabilities.ndim == 1:
        probabilities = np.column_stack([1.0 - probabilities, probabilities])
    labels = [str(index) for index in range(class_count)]
    values = classification_metrics(np.asarray(y_true).astype(int), probabilities, labels)
    return float(values.get(name, 0.0))


def collect_columns(splits: dict[str, list[dict[str, Any]]]) -> list[str]:
    """Union of the feature columns across all splits (ordered)."""
    seen: dict[str, None] = {}
    for rows in splits.values():
        for row in rows:
            for key in row:
                if key != "label" and not key.startswith("__"):
                    seen.setdefault(key, None)
    return list(seen)


def classify_columns(rows: list[dict[str, Any]], columns: list[str]) -> tuple[list[str], list[str]]:
    """Separates numeric and categorical columns.

    A column is numeric if ALL its non-empty values are numbers. A single text
    value makes the column categorical; silently turning it into NaN loses information.
    """
    numeric: list[str] = []
    categorical: list[str] = []
    for column in columns:
        values = [row.get(column) for row in rows]
        present = [v for v in values if v is not None]
        if present and all(isinstance(v, int | float) and not isinstance(v, bool) for v in present):
            numeric.append(column)
        else:
            categorical.append(column)
    return numeric, categorical


def build_matrix(
    rows: list[dict[str, Any]],
    numeric: list[str],
    categorical: list[str],
    category_maps: dict[str, dict[str, int]],
    medians: dict[str, float],
    missing_strategy: str,
    encoding: str,
    one_hot_columns: list[str],
) -> np.ndarray:
    features: list[list[float]] = []
    for row in rows:
        vector: list[float] = []
        for column in numeric:
            value = row.get(column)
            if value is None or (isinstance(value, float) and math.isnan(value)):
                if missing_strategy == "median":
                    vector.append(medians.get(column, 0.0))
                elif missing_strategy == "zero":
                    vector.append(0.0)
                else:
                    vector.append(float("nan"))
            else:
                vector.append(float(value))

        if encoding == "one_hot":
            for name in one_hot_columns:
                column, _, level = name.partition("=")
                vector.append(1.0 if str(row.get(column, MISSING_SENTINEL)) == level else 0.0)
        else:
            for column in categorical:
                value = row.get(column)
                key = MISSING_SENTINEL if value is None else str(value)
                code = category_maps[column].get(key)
                if code is None:
                    # A level not seen in training. In native categorical mode it counts as
                    # missing (NaN): LightGBM already treats a negative code as missing,
                    # while XGBoost does not accept a negative category code.
                    # In ordinal mode -1 stays a separate value.
                    vector.append(float("nan") if encoding == "native" else -1.0)
                else:
                    vector.append(float(code))
        features.append(vector)
    return np.asarray(features, dtype=np.float64)


def classification_metrics(
    y_true: np.ndarray, probabilities: np.ndarray, label_names: list[str]
) -> dict[str, float]:
    """Metric set independent of the number of classes (with sklearn)."""
    from sklearn.metrics import (
        average_precision_score,
        f1_score,
        log_loss,
        roc_auc_score,
    )

    predictions = probabilities.argmax(axis=1)
    metrics: dict[str, float] = {
        "f1_macro": float(f1_score(y_true, predictions, average="macro", zero_division=0)),
        "f1_micro": float(f1_score(y_true, predictions, average="micro", zero_division=0)),
        "accuracy": float((predictions == y_true).mean()),
    }
    with contextlib.suppress(ValueError):
        metrics["logloss"] = float(
            log_loss(y_true, probabilities, labels=list(range(len(label_names))))
        )

    if len(label_names) == 2:
        positive = probabilities[:, 1]
        # AUC is undefined if the split has a single class; the metric is skipped.
        with contextlib.suppress(ValueError):
            metrics["roc_auc"] = float(roc_auc_score(y_true, positive))
            metrics["pr_auc"] = float(average_precision_score(y_true, positive))
    else:
        one_hot = np.eye(len(label_names))[y_true]
        with contextlib.suppress(ValueError):
            metrics["roc_auc"] = float(roc_auc_score(one_hot, probabilities, average="macro"))
            metrics["pr_auc"] = float(
                average_precision_score(one_hot, probabilities, average="macro")
            )
    return metrics


def _class_weights(y_train: np.ndarray, class_count: int) -> dict[int, float]:
    counts = np.bincount(y_train, minlength=class_count).astype(np.float64)
    counts = np.maximum(counts, 1.0)
    return {i: float(counts.sum() / (class_count * counts[i])) for i in range(class_count)}


def train_model(
    config: dict[str, Any],
    x_train: np.ndarray,
    y_train: np.ndarray,
    x_eval: np.ndarray | None,
    y_eval: np.ndarray | None,
    class_count: int,
    categorical_indices: list[int],
    reporter: Reporter,
) -> tuple[Any, int]:
    """Trains the chosen algorithm; returns (model, number_of_trees_used)."""
    algorithm = str(config.get("algorithm", "lightgbm"))
    seed = int(config.get("seed", 42))
    balanced = config.get("class_weighting") == "balanced"
    n_estimators = int(config.get("n_estimators", 400))
    early_stopping = int(config.get("early_stopping_rounds", 50))
    max_depth = int(config.get("max_depth", -1))

    # `metric_for_best_model` DRIVES early stopping. The libraries'
    # default (logloss) used to be tracked; the chosen metric was
    # only used in the report (S12).
    primary = str(config.get("metric_for_best_model", "pr_auc"))
    binary = class_count == 2

    if algorithm == "lightgbm":
        import lightgbm as lgb

        builtin = _LGBM_BUILTIN.get((primary, binary))

        def lgbm_metric(y_true: np.ndarray, y_pred: np.ndarray) -> tuple[str, float, bool]:
            value = _metric_from_probabilities(primary, y_true, y_pred, class_count)
            return primary, value, primary != "logloss"

        model = lgb.LGBMClassifier(
            n_estimators=n_estimators,
            learning_rate=float(config.get("learning_rate", 0.05)),
            max_depth=max_depth,
            num_leaves=int(config.get("num_leaves", 31)),
            min_child_samples=int(config.get("min_child_samples", 20)),
            subsample=float(config.get("subsample", 0.9)),
            subsample_freq=1,
            colsample_bytree=float(config.get("colsample_bytree", 0.9)),
            reg_lambda=float(config.get("reg_lambda", 0.0)),
            class_weight="balanced" if balanced else None,
            random_state=seed,
            n_jobs=-1,
            verbose=-1,
            # The ONLY tracked metric is the chosen one; the default logloss is turned off.
            metric=builtin or "None",
        )
        callbacks = []
        fit_kwargs: dict[str, Any] = {}
        if x_eval is not None and early_stopping:
            callbacks.append(
                lgb.early_stopping(early_stopping, first_metric_only=True, verbose=False)
            )
            fit_kwargs["eval_set"] = [(x_eval, y_eval)]
            if builtin is None:
                fit_kwargs["eval_metric"] = lgbm_metric
            reporter.log(f"Early stopping metric: {primary} ({builtin or 'custom'})")
        if categorical_indices and config.get("categorical_encoding") == "native":
            fit_kwargs["categorical_feature"] = categorical_indices
        model.fit(x_train, y_train, callbacks=callbacks or None, **fit_kwargs)
        used = int(getattr(model, "best_iteration_", 0) or n_estimators)
        return model, used

    if algorithm == "xgboost":
        import xgboost as xgb

        weights = None
        if balanced:
            mapping = _class_weights(y_train, class_count)
            weights = np.array([mapping[int(label)] for label in y_train])
        builtin = _XGB_BUILTIN.get((primary, binary))
        use_early_stopping = x_eval is not None and bool(early_stopping)
        xgb_callbacks: list[Any] = []
        eval_metric: Any = builtin or ("mlogloss" if class_count > 2 else "logloss")
        if use_early_stopping and builtin is None:

            def xgb_metric(y_true: np.ndarray, y_pred: np.ndarray) -> float:
                return _metric_from_probabilities(primary, y_true, y_pred, class_count)

            xgb_metric.__name__ = primary
            eval_metric = xgb_metric
            xgb_callbacks.append(
                xgb.callback.EarlyStopping(
                    rounds=early_stopping, metric_name=primary, maximize=True, save_best=True
                )
            )
        if use_early_stopping:
            reporter.log(f"Early stopping metric: {primary} ({builtin or 'custom'})")
        # `categorical_encoding="native"`: categorical columns are declared to XGBoost
        # as CATEGORICAL. They used not to be, and `native` silently
        # gave the same training as `ordinal` (S12).
        native_categorical: dict[str, Any] = {}
        if categorical_indices and config.get("categorical_encoding") == "native":
            categorical_set = set(categorical_indices)
            native_categorical = {
                "enable_categorical": True,
                "feature_types": [
                    "c" if index in categorical_set else "q" for index in range(x_train.shape[1])
                ],
            }
            reporter.log(f"XGBoost native categorical: {len(categorical_set)} columns.")
        model = xgb.XGBClassifier(
            n_estimators=n_estimators,
            learning_rate=float(config.get("learning_rate", 0.05)),
            max_depth=max_depth if max_depth > 0 else 6,
            min_child_weight=1,
            subsample=float(config.get("subsample", 0.9)),
            colsample_bytree=float(config.get("colsample_bytree", 0.9)),
            reg_lambda=float(config.get("reg_lambda", 0.0)),
            random_state=seed,
            n_jobs=-1,
            tree_method="hist",
            # Handles NaN natively; this is the 'native' missing-value strategy.
            missing=float("nan"),
            early_stopping_rounds=(
                early_stopping if (use_early_stopping and not xgb_callbacks) else None
            ),
            eval_metric=eval_metric,
            callbacks=xgb_callbacks or None,
            **native_categorical,
        )
        model.fit(
            x_train,
            y_train,
            sample_weight=weights,
            eval_set=[(x_eval, y_eval)] if x_eval is not None else None,
            verbose=False,
        )
        # In XGBoost `best_iteration` is 0-based and defined only with early stopping;
        # 0 used to be treated as "none" and n_estimators was written as the tree count.
        best_iteration = getattr(model, "best_iteration", None)
        used = int(best_iteration) + 1 if isinstance(best_iteration, int) else n_estimators
        if xgb_callbacks:
            # The custom metric and callback must not go into the saved model: a local
            # function cannot be pickled (model.joblib could not be written), and even if
            # it could, it would be missing where the model is loaded. Trained trees do not change.
            model.set_params(eval_metric=None, callbacks=None)
        return model, max(used, 1)

    # Missing values are filled for sklearn models that cannot handle NaN.
    if np.isnan(x_train).any():
        reporter.log(
            f"'{algorithm}' cannot handle NaN; missing numeric values were filled with 0.",
            level="WARNING",
        )
        x_train = np.nan_to_num(x_train, nan=0.0)
        if x_eval is not None:
            x_eval = np.nan_to_num(x_eval, nan=0.0)

    if algorithm == "random_forest":
        from sklearn.ensemble import RandomForestClassifier

        model = RandomForestClassifier(
            n_estimators=n_estimators,
            max_depth=max_depth if max_depth > 0 else None,
            min_samples_leaf=int(config.get("min_child_samples", 20)),
            max_features="sqrt",
            class_weight="balanced" if balanced else None,
            random_state=seed,
            n_jobs=-1,
        )
        model.fit(x_train, y_train)
        return model, n_estimators

    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler

    model = make_pipeline(
        StandardScaler(),
        LogisticRegression(
            C=1.0 / max(float(config.get("reg_lambda", 0.0)), 1e-6)
            if float(config.get("reg_lambda", 0.0)) > 0
            else 1.0,
            class_weight="balanced" if balanced else None,
            max_iter=1000,
            random_state=seed,
        ),
    )
    model.fit(x_train, y_train)
    return model, 1


def feature_importance(model: Any, feature_names: list[str]) -> list[dict[str, Any]]:
    estimator = model.steps[-1][1] if hasattr(model, "steps") else model
    values: np.ndarray | None = None
    if hasattr(estimator, "feature_importances_"):
        values = np.asarray(estimator.feature_importances_, dtype=np.float64)
    elif hasattr(estimator, "coef_"):
        # In logistic regression, importance is the absolute size of the coefficients.
        values = np.abs(np.asarray(estimator.coef_, dtype=np.float64)).mean(axis=0)
    if values is None or len(values) != len(feature_names):
        return []
    total = float(values.sum()) or 1.0
    ranked = sorted(
        (
            {"feature": name, "importance": float(value), "share": float(value / total)}
            for name, value in zip(feature_names, values, strict=True)
        ),
        key=lambda item: item["importance"],
        reverse=True,
    )
    return ranked


def main() -> int:
    spec = load_config()
    config = spec["config"]
    artifact_prefix = spec.get("artifact_prefix", f"runs/{spec['run_id']}")
    reporter = Reporter(ReporterConfig(artifact_prefix=artifact_prefix))
    reporter.stage("preparing")
    reporter.params(config)
    started = time.time()

    try:
        # torch is NOT IMPORTED: this template does not use the GPU, and on macOS
        # torch + LightGBM in the same process load two separate libomp copies and
        # cause SIGSEGV. In the container, the tabular image has no torch anyway.
        set_seed(int(config.get("seed", 42)), use_torch=False)
        splits = load_dataset_rows(spec)
        train_rows = splits.get("train") or []
        if not train_rows:
            reporter.error("data_error", {"message": "The training split is empty."})
            return EXIT_ERROR

        label_names = sorted(
            {str(row["label"]) for rows in splits.values() for row in rows if "label" in row}
        )
        label_to_id = {name: index for index, name in enumerate(label_names)}
        if len(label_names) < 2:
            reporter.error("data_error", {"message": "At least two classes are required."})
            return EXIT_ERROR

        columns = collect_columns(splits)
        numeric, categorical = classify_columns(train_rows, columns)
        encoding = str(config.get("categorical_encoding", "native"))
        missing_strategy = str(config.get("missing_strategy", "native"))
        reporter.log(
            f"{len(columns)} features ({len(numeric)} numeric, {len(categorical)} categorical), "
            f"{len(label_names)} classes, {len(train_rows)} training rows."
        )

        medians = {
            column: float(
                np.median(
                    [
                        float(row[column])
                        for row in train_rows
                        if isinstance(row.get(column), int | float)
                        and not isinstance(row.get(column), bool)
                    ]
                    or [0.0]
                )
            )
            for column in numeric
        }
        category_maps: dict[str, dict[str, int]] = {}
        for column in categorical:
            levels = sorted(
                {
                    MISSING_SENTINEL if row.get(column) is None else str(row.get(column))
                    for row in train_rows
                }
            )
            category_maps[column] = {level: index for index, level in enumerate(levels)}

        one_hot_columns: list[str] = []
        if encoding == "one_hot":
            for column in categorical:
                one_hot_columns.extend(f"{column}={level}" for level in category_maps[column])
            if len(one_hot_columns) > 2000:
                reporter.warning(
                    "high_cardinality",
                    {
                        "message": (
                            f"One-hot encoding produced {len(one_hot_columns)} columns; "
                            "memory use and training time will grow."
                        ),
                        "columns": len(one_hot_columns),
                    },
                )

        feature_names = numeric + (one_hot_columns if encoding == "one_hot" else categorical)
        categorical_indices = (
            [] if encoding == "one_hot" else list(range(len(numeric), len(feature_names)))
        )

        def matrix(rows: list[dict[str, Any]]) -> np.ndarray:
            return build_matrix(
                rows,
                numeric,
                categorical,
                category_maps,
                medians,
                missing_strategy,
                encoding,
                one_hot_columns,
            )

        def targets(rows: list[dict[str, Any]]) -> np.ndarray:
            return np.array([label_to_id[str(row["label"])] for row in rows], dtype=np.int64)

        x_train, y_train = matrix(train_rows), targets(train_rows)
        eval_rows = splits.get("validation") or []
        x_eval = matrix(eval_rows) if eval_rows else None
        y_eval = targets(eval_rows) if eval_rows else None

        if reporter.should_stop():
            return EXIT_CANCELLED

        reporter.stage("training")
        reporter.progress(step=0, epoch=0.0, total_steps=1)
        model, used_estimators = train_model(
            config,
            x_train,
            y_train,
            x_eval,
            y_eval,
            len(label_names),
            categorical_indices,
            reporter,
        )
        elapsed = time.time() - started
        reporter.log(
            f"Training finished: {used_estimators} trees/iterations, {elapsed:.1f} seconds."
        )
        reporter.progress(
            step=1,
            epoch=1.0,
            total_steps=1,
            throughput={"rows_per_sec": round(len(train_rows) / max(elapsed, 1e-6), 2)},
        )
        reporter.metric("train/estimators_used", float(used_estimators), step=1)

        reporter.stage("evaluating")
        train_metrics = classification_metrics(y_train, model.predict_proba(x_train), label_names)
        for key, value in train_metrics.items():
            reporter.metric(f"train/{key}", value, step=1)
        eval_metrics: dict[str, float] = {}
        if x_eval is not None and y_eval is not None:
            eval_metrics = classification_metrics(y_eval, model.predict_proba(x_eval), label_names)
            for key, value in eval_metrics.items():
                reporter.metric(f"eval/{key}", value, step=1)
            primary = str(config.get("metric_for_best_model", "pr_auc"))
            gap = train_metrics.get("f1_macro", 0.0) - eval_metrics.get("f1_macro", 0.0)
            if gap > 0.15:
                reporter.warning(
                    "overfitting_suspected",
                    {
                        "message": (
                            f"Training/validation F1 gap {gap:.2f}. Try reducing the tree "
                            "depth or increasing regularization."
                        ),
                        "train_f1_macro": round(train_metrics.get("f1_macro", 0.0), 4),
                        "eval_f1_macro": round(eval_metrics.get("f1_macro", 0.0), 4),
                    },
                )
            if primary not in eval_metrics:
                reporter.warning(
                    "metric_unavailable",
                    {
                        "message": (
                            f"'{primary}' could not be computed on this dataset "
                            "(the validation split may have a single class)."
                        )
                    },
                )

        reporter.stage("saving")
        final_dir = OUTPUT_DIR / "final"
        final_dir.mkdir(parents=True, exist_ok=True)

        import joblib

        joblib.dump(model, final_dir / "model.joblib")
        (final_dir / "labels.json").write_text(
            json.dumps(label_names, ensure_ascii=False, indent=2), encoding="utf-8"
        )
        (final_dir / "preprocessing.json").write_text(
            json.dumps(
                {
                    "numeric_columns": numeric,
                    "categorical_columns": categorical,
                    "feature_names": feature_names,
                    "category_maps": category_maps,
                    "medians": medians,
                    "missing_strategy": missing_strategy,
                    "categorical_encoding": encoding,
                    "missing_sentinel": MISSING_SENTINEL,
                },
                ensure_ascii=False,
                indent=2,
            ),
            encoding="utf-8",
        )

        importance: list[dict[str, Any]] = []
        if config.get("compute_feature_importance", True):
            importance = feature_importance(model, feature_names)
            (final_dir / "feature_importance.json").write_text(
                json.dumps(importance[:200], ensure_ascii=False, indent=2), encoding="utf-8"
            )
            for entry in importance[:10]:
                reporter.log(f"  {entry['feature']}: {entry['share'] * 100:.1f}%")

        if config.get("compute_permutation_importance") and x_eval is not None:
            from sklearn.inspection import permutation_importance

            reporter.log("Computing permutation importance (expensive)...")
            result = permutation_importance(
                model,
                x_eval,
                y_eval,
                n_repeats=5,
                random_state=int(config.get("seed", 42)),
                n_jobs=-1,
            )
            permutation_rows = sorted(
                (
                    {
                        "feature": name,
                        "importance_mean": float(mean),
                        "importance_std": float(std),
                    }
                    for name, mean, std in zip(
                        feature_names,
                        result.importances_mean,
                        result.importances_std,
                        strict=True,
                    )
                ),
                key=lambda item: item["importance_mean"],
                reverse=True,
            )
            (final_dir / "permutation_importance.json").write_text(
                json.dumps(permutation_rows[:200], ensure_ascii=False, indent=2), encoding="utf-8"
            )

        write_versions(
            {
                "algorithm": config.get("algorithm", "lightgbm"),
                "feature_count": len(feature_names),
                "label_count": len(label_names),
                "estimators_used": used_estimators,
            }
        )

        prefix = f"{artifact_prefix}/checkpoints/step-1"
        uploaded = upload_directory(final_dir, prefix)
        reporter.checkpoint(
            step=1,
            path=prefix,
            size_bytes=uploaded or directory_size(final_dir),
            metric_key=f"eval/{config.get('metric_for_best_model', 'pr_auc')}",
            metric_value=eval_metrics.get(str(config.get("metric_for_best_model", "pr_auc"))),
            manifest={
                "step": 1,
                "algorithm": config.get("algorithm", "lightgbm"),
                "files": sorted(path.name for path in final_dir.iterdir()),
            },
        )

        reporter.stage("done")
        return EXIT_CANCELLED if reporter.should_stop() else EXIT_SUCCESS

    except MemoryError as exc:
        # CPU template: system memory runs out, not VRAM; the exit code is the same (2).
        reporter.error("oom", {"message": str(exc)[:1000], "resource": "system_memory"})
        return EXIT_OOM
    except Exception as exc:
        import traceback

        reporter.error("runtime", {"message": f"{type(exc).__name__}: {exc}"[:1000]})
        reporter.log(traceback.format_exc(), level="ERROR")
        return EXIT_ERROR
    finally:
        reporter.close()


if __name__ == "__main__":
    sys.exit(main())
