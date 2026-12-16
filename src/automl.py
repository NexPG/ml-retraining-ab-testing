"""PyCaret AutoML + MLflow logging + Registry registration.

Pipeline per training run:
    load data -> stratified holdout split -> PyCaret setup(log_experiment=True)
    -> compare_models (multiple algorithms, CV) -> finalize_model
    -> holdout evaluation -> save_model (local .pkl)
    -> log run/params/metrics/model artifact to MLflow
    -> register new version in MLflow Model Registry (stage is assigned later)
"""
from __future__ import annotations

import json
import logging
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import mlflow
import mlflow.sklearn
import numpy as np
import pandas as pd
from mlflow.models import infer_signature
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split

from src.config import FEATURE_COLUMNS, MODELS_DIR, settings
from src.registry import (
    configure_mlflow,
    ensure_registered_model,
    get_production_version_info,
    set_version_tags,
    transition_stage,
)

logger = logging.getLogger(__name__)

# PyCaret's compare_models expects its own metric display names.
_PYCARET_SORT_METRICS = {
    "f1": "F1",
    "roc_auc": "AUC",
    "auc": "AUC",
    "accuracy": "Accuracy",
    "recall": "Recall",
    "precision": "Precision",
}


def evaluate_predictions(y_true: np.ndarray, y_pred: np.ndarray, y_prob: np.ndarray | None = None) -> dict[str, Any]:
    """Compute standard classification metrics + confusion matrix."""
    result: dict[str, Any] = {
        "accuracy": round(float(accuracy_score(y_true, y_pred)), 6),
        "precision": round(float(precision_score(y_true, y_pred, zero_division=0)), 6),
        "recall": round(float(recall_score(y_true, y_pred, zero_division=0)), 6),
        "f1": round(float(f1_score(y_true, y_pred, zero_division=0)), 6),
    }
    if y_prob is not None:
        result["roc_auc"] = round(float(roc_auc_score(y_true, y_prob)), 6)
    cm = confusion_matrix(y_true, y_pred, labels=[0, 1])
    result["confusion_matrix"] = {
        "labels": [0, 1],
        "tn": int(cm[0, 0]),
        "fp": int(cm[0, 1]),
        "fn": int(cm[1, 0]),
        "tp": int(cm[1, 1]),
    }
    result["n_samples"] = int(len(y_true))
    return result


def _model_positive_proba(model: Any, X: pd.DataFrame) -> np.ndarray:
    """Return P(class=1); fallback to sigmoid(decision_function) for margin models."""
    try:
        proba = np.asarray(model.predict_proba(X))
        if proba.ndim == 2 and proba.shape[1] == 2:
            return proba[:, 1]
        return proba.ravel()
    except (AttributeError, NotImplementedError):
        scores = np.asarray(model.decision_function(X), dtype=float).ravel()
        return 1.0 / (1.0 + np.exp(-np.clip(scores, -30, 30)))


def evaluate_model(model: Any, X: pd.DataFrame, y: pd.Series) -> dict[str, Any]:
    y_pred = np.asarray(model.predict(X)).ravel().astype(int)
    y_prob = _model_positive_proba(model, X)
    return evaluate_predictions(y.to_numpy().astype(int), y_pred, y_prob)


def split_holdout(df: pd.DataFrame, test_size: float = 0.2, random_state: int = 42):
    """Deterministic stratified split shared by training and validation tasks."""
    X = df[list(FEATURE_COLUMNS)].copy()
    y = df[settings.target_column].astype(int).copy()
    return train_test_split(X, y, test_size=test_size, random_state=random_state, stratify=y)


def _best_algorithm_name(model: Any) -> str:
    try:
        final_estimator = model.steps[-1][1]
        return final_estimator.__class__.__name__
    except Exception:  # pragma: no cover - defensive
        return model.__class__.__name__


def train_automl(
    data_path: str | Path,
    run_name: str,
    register_model: bool = True,
    model_name: str | None = None,
    drift_report: dict[str, Any] | None = None,
    extra_tags: dict[str, str] | None = None,
) -> dict[str, Any]:
    """Train a challenger model with PyCaret and register it in MLflow.

    The new Registry version is created in stage "None"; the Airflow validation
    task decides whether to move it to "Staging".
    """
    # Imported lazily so that lightweight modules (drift, analysis) do not pay
    # the heavy PyCaret import cost.
    from pycaret.classification import compare_models, finalize_model, pull, save_model, setup

    data_path = Path(data_path)
    abs_data_path = settings.resolve_path(data_path)
    df = pd.read_csv(abs_data_path)
    model_name = model_name or settings.model_name
    target = settings.target_column
    features = list(FEATURE_COLUMNS)

    print(f"[AutoML] data: {data_path} ({len(df)} rows, {df[target].mean():.2%} positive)")
    X_train, X_test, y_train, y_test = split_holdout(df)
    train_df = pd.concat([X_train, y_train], axis=1)
    print(f"[AutoML] train rows: {len(train_df)}, holdout rows: {len(X_test)}")

    configure_mlflow()
    mlflow.set_experiment(settings.mlflow_experiment_name)

    # ---- Stage 2: PyCaret AutoML with automatic MLflow logging ----
    # log_experiment=True makes PyCaret log every compared algorithm (metrics,
    # hyperparameters, tags) to MLflow automatically.
    t0 = time.time()
    setup(
        data=train_df,
        target=target,
        session_id=42,
        train_size=0.8,
        fold=settings.automl_fold,
        n_jobs=1,
        verbose=False,
        html=False,
        system_log=False,
        log_experiment=True,
        experiment_name=settings.mlflow_experiment_name,
        log_plots=False,
        log_profile=False,
        log_data=False,
        imputation_type="simple",
        numeric_imputation="median",
    )
    sort_metric = _PYCARET_SORT_METRICS.get(settings.automl_optimize_metric.lower(), "F1")
    # Explicit list guarantees the algorithms mentioned in the assignment
    # (Logistic Regression, Random Forest, XGBoost, LightGBM, etc.) are tried.
    candidate_models = [
        "lr", "rf", "xgboost", "lightgbm", "et", "gbc",
        "ada", "knn", "nb", "lda", "dt", "qda",
    ]
    print(f"[AutoML] compare_models(sort={sort_metric!r}, fold={settings.automl_fold}, include={candidate_models}) — trying multiple algorithms...")
    best_model = compare_models(
        include=candidate_models,
        sort=sort_metric,
        fold=settings.automl_fold,
        n_select=1,
        verbose=True,
    )
    try:
        comparison_table = pull().copy()
        comparison_records = comparison_table.reset_index().to_dict(orient="records")
    except Exception:  # pragma: no cover
        comparison_records = []
    best_algorithm = _best_algorithm_name(best_model)
    print(f"[AutoML] best model selected by PyCaret: {best_algorithm}")

    final_model = finalize_model(best_model)
    holdout_metrics = evaluate_model(final_model, X_test, y_test)
    train_seconds = round(time.time() - t0, 2)
    print(f"[AutoML] holdout metrics: {json.dumps(holdout_metrics, ensure_ascii=False)}")

    # Save best model locally with PyCaret's save_model (as required by the spec).
    safe_run_name = "".join(c if c.isalnum() or c in "-_" else "_" for c in run_name)
    local_model_base = MODELS_DIR / f"{model_name}_{safe_run_name}"
    save_model(final_model, str(local_model_base))
    local_model_path = Path(f"{local_model_base}.pkl")
    print(f"[AutoML] best model saved locally: {local_model_path}")

    # ---- Explicit MLflow run with deployment artifact + Registry version ----
    # PyCaret's dashboard logger may leave its last MLflow run active; close it
    # before starting the deployment run that holds the packaged model artifact.
    while mlflow.active_run() is not None:
        mlflow.end_run()
    signature = infer_signature(X_test, final_model.predict(X_test))
    with mlflow.start_run(run_name=run_name) as run:
        run_id = run.info.run_id
        params = {
            "data_path": str(data_path),
            "n_rows": len(df),
            "n_train_rows": len(train_df),
            "n_holdout_rows": len(X_test),
            "target": target,
            "features": ",".join(features),
            "optimize_metric": sort_metric,
            "cv_fold": settings.automl_fold,
            "best_algorithm": best_algorithm,
            "session_id": 42,
        }
        if drift_report:
            params["drift_max_psi"] = round(float(drift_report.get("max_psi", 0.0)), 6)
            params["drift_max_psi_feature"] = drift_report.get("max_psi_feature", "")
            params["drift_detected"] = bool(drift_report.get("drift_detected", False))
            params["drift_trigger_reason"] = drift_report.get("decision_reason", "")
        mlflow.log_params(params)
        mlflow.set_tags(
            {
                "pipeline": "pycaret_automl",
                "source_run": run_name,
                **(extra_tags or {}),
            }
        )
        mlflow.log_metrics({f"holdout_{k}": v for k, v in holdout_metrics.items() if isinstance(v, (int, float))})
        mlflow.log_metric("train_seconds", train_seconds)
        mlflow.log_dict(holdout_metrics, "evaluation/holdout_metrics.json")
        mlflow.log_dict(
            {"best_algorithm": best_algorithm, "comparison": comparison_records},
            "evaluation/pycaret_compare_models.json",
        )
        mlflow.log_artifact(str(local_model_path), artifact_path="pycaret_model")
        mlflow.sklearn.log_model(
            final_model,
            artifact_path="model",
            signature=signature,
            input_example=X_test.head(2),
            registered_model_name=None,
        )

    model_version = None
    if register_model:
        client = configure_mlflow()
        ensure_registered_model(client, model_name)
        registered = mlflow.register_model(model_uri=f"runs:/{run_id}/model", name=model_name)
        model_version = str(registered.version)
        # Newly registered versions start in stage "None"; validation task moves
        # the challenger to "Staging" only after checking offline metrics.
        set_version_tags(
            model_name,
            model_version,
            {
                "best_algorithm": best_algorithm,
                "holdout_f1": holdout_metrics["f1"],
                "holdout_roc_auc": holdout_metrics.get("roc_auc", 0.0),
                "source_run_id": run_id,
                "source_data": str(data_path),
                "registered_at": datetime.now(timezone.utc).isoformat(),
            },
        )
        print(f"[MLflow] registered {model_name} version v{model_version} (run_id={run_id})")

    result = {
        "run_id": run_id,
        "run_name": run_name,
        "model_name": model_name,
        "model_version": model_version,
        "best_algorithm": best_algorithm,
        "holdout_metrics": holdout_metrics,
        "train_seconds": train_seconds,
        "data_path": str(data_path),
        "local_model_path": str(local_model_path),
        "comparison_rows": len(comparison_records),
    }
    return result


def validate_candidate(
    model_name: str,
    version: str,
    data_path: str | Path,
    validation_report_path: str | Path = "reports/validation_report.json",
) -> dict[str, Any]:
    """Offline validation of the challenger vs gates and current Production model.

    If the candidate passes all checks it is moved to "Staging" in Registry.
    """
    client = configure_mlflow()
    df = pd.read_csv(settings.resolve_path(data_path))
    X_train, X_test, y_train, y_test = split_holdout(df)

    challenger_uri = f"models:/{model_name}/{version}"
    challenger = mlflow.sklearn.load_model(challenger_uri)
    challenger_metrics = evaluate_model(challenger, X_test, y_test)

    champion_info = get_production_version_info(client, model_name)
    champion_metrics: dict[str, Any] | None = None
    if champion_info:
        try:
            champion = mlflow.sklearn.load_model(f"models:/{model_name}/Production")
            champion_metrics = evaluate_model(champion, X_test, y_test)
        except Exception as exc:  # pragma: no cover - defensive
            logger.warning("Could not evaluate champion model: %s", exc)

    checks = {
        "f1_above_min": challenger_metrics["f1"] >= settings.min_holdout_f1,
        "roc_auc_above_min": challenger_metrics.get("roc_auc", 0.0) >= settings.min_holdout_roc_auc,
        "f1_beats_champion_on_new_data": (
            True
            if champion_metrics is None
            else challenger_metrics["f1"] > champion_metrics["f1"]
        ),
    }
    passed = all(checks.values())

    report = {
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "model_name": model_name,
        "candidate_version": str(version),
        "data_path": str(data_path),
        "holdout_rows": int(len(X_test)),
        "thresholds": {
            "min_f1": settings.min_holdout_f1,
            "min_roc_auc": settings.min_holdout_roc_auc,
        },
        "champion": {
            "version": champion_info["version"] if champion_info else None,
            "metrics": champion_metrics,
        },
        "challenger": {"version": str(version), "metrics": challenger_metrics},
        "checks": checks,
        "passed": passed,
    }

    stage_result = None
    if passed:
        stage_result = transition_stage(
            model_name,
            version,
            "Staging",
            archive_existing_versions=False,
            reason=(
                f"Offline validation passed on new data: challenger F1={challenger_metrics['f1']:.4f}, "
                f"AUC={challenger_metrics.get('roc_auc', 0):.4f}"
                + (
                    f" vs champion F1={champion_metrics['f1']:.4f}"
                    if champion_metrics
                    else ""
                )
                + ". Ready for A/B test."
            ),
        )
        report["transition"] = stage_result
    else:
        set_version_tags(model_name, str(version), {"validation_status": "rejected"})
        report["transition"] = None

    out = settings.resolve_path(validation_report_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")

    print("=" * 72)
    print("CANDIDATE VALIDATION")
    print(f"candidate: {model_name} v{version} | data: {data_path}")
    if champion_metrics:
        print(
            "champion (Production) holdout metrics: "
            + ", ".join(f"{k}={champion_metrics[k]:.4f}" for k in ("accuracy", "precision", "recall", "f1", "roc_auc"))
        )
    print(
        "challenger holdout metrics:              "
        + ", ".join(f"{k}={challenger_metrics[k]:.4f}" for k in ("accuracy", "precision", "recall", "f1", "roc_auc"))
    )
    for check, ok in checks.items():
        print(f"  [{'PASS' if ok else 'FAIL'}] {check}")
    print(f"validation passed = {passed}")
    if passed:
        print(f"[Registry] {model_name} v{version} -> Staging (awaiting A/B test)")
    else:
        print(f"[Registry] {model_name} v{version} stays in None (rejected)")
    print("=" * 72)
    return report


def train_baseline() -> dict[str, Any]:
    """Train the initial Production model (v1) on the reference dataset."""
    report_path = settings.resolve_path("reports/drift_report.json")
    drift_report = None
    if report_path.exists():
        try:
            # Do not attach drifted-batch info to baseline; only keep it simple.
            drift_report = None
        except Exception:
            drift_report = None

    result = train_automl(
        data_path=settings.reference_data_path,
        run_name="baseline-v1-reference",
        register_model=True,
        drift_report=drift_report,
        extra_tags={"role": "baseline_champion", "dataset": "reference_train"},
    )
    model_name = settings.model_name
    version = result["model_version"]
    transition_stage(
        model_name,
        version,
        "Production",
        archive_existing_versions=True,
        reason=(
            f"Baseline model trained on reference data ({settings.reference_data_path}); "
            f"holdout F1={result['holdout_metrics']['f1']:.4f}, "
            f"ROC-AUC={result['holdout_metrics']['roc_auc']:.4f}. Initial Production champion."
        ),
    )
    result["stage"] = "Production"
    out = settings.resolve_path("reports/baseline_training.json")
    out.write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"[baseline] {model_name} v{version} registered and moved to Production")
    return result
