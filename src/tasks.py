"""Task callables used by the Airflow retraining DAG.

Kept in a separate module so they can be unit-tested / invoked locally without
an Airflow runtime.
"""
from __future__ import annotations

import json
from typing import Any

from src.automl import train_automl, validate_candidate
from src.config import settings
from src.drift import run_drift_detection
from src.notify import send_notification


def resolve_current_path(context: dict[str, Any]) -> str:
    dag_run = context.get("dag_run")
    conf = getattr(dag_run, "conf", None) or {}
    return str(conf.get("current_data_path", settings.current_data_path))


def detect_drift_task(**context: Any) -> dict[str, Any]:
    """Check PSI/KS drift of the current batch vs the reference dataset."""
    current_path = resolve_current_path(context)
    print(f"[drift_task] current batch: {current_path}")
    report = run_drift_detection(
        reference_path=settings.reference_data_path,
        current_path=current_path,
        report_path="reports/drift_report.json",
        make_plots=True,
    )
    context["ti"].xcom_push(key="drift_report", value=report)
    print(f"[drift_task] drift_detected={report['drift_detected']} max_psi={report['max_psi']}")
    return report


def branch_on_drift(**context: Any) -> str:
    report = context["ti"].xcom_pull(task_ids="detect_drift", key="drift_report")
    if report is None:
        report = context["ti"].xcom_pull(task_ids="detect_drift")
    drift = bool(report and report.get("drift_detected"))
    print(f"[branch_on_drift] drift_detected={drift} -> {'retrain_automl' if drift else 'skip_retraining_no_drift'}")
    return "retrain_automl" if drift else "skip_retraining_no_drift"


def retrain_automl_task(**context: Any) -> dict[str, Any]:
    """Run PyCaret AutoML on the new data and register the challenger in MLflow."""
    drift_report = context["ti"].xcom_pull(task_ids="detect_drift", key="drift_report")
    if drift_report is None:
        drift_report = context["ti"].xcom_pull(task_ids="detect_drift")
    current_path = resolve_current_path(context)
    ds_nodash = context.get("ds_nodash", "run")
    run_id = context.get("run_id", "manual")
    run_name = f"retrain-{ds_nodash}-{run_id[:8]}"
    result = train_automl(
        data_path=current_path,
        run_name=run_name,
        register_model=True,
        drift_report=drift_report,
        extra_tags={"role": "challenger", "dataset": current_path, "airflow_run_id": run_id},
    )
    context["ti"].xcom_push(key="candidate", value=result)
    print(f"[retrain_automl] candidate v{result['model_version']} algorithm={result['best_algorithm']}")
    return result


def validate_candidate_task(**context: Any) -> dict[str, Any]:
    """Offline validation of challenger metrics; moves version to Staging if passed."""
    candidate = context["ti"].xcom_pull(task_ids="retrain_automl", key="candidate")
    if candidate is None:
        candidate = context["ti"].xcom_pull(task_ids="retrain_automl")
    current_path = resolve_current_path(context)
    report = validate_candidate(
        model_name=candidate["model_name"],
        version=str(candidate["model_version"]),
        data_path=current_path,
        validation_report_path="reports/validation_report.json",
    )
    context["ti"].xcom_push(key="validation_report", value=report)
    print(f"[validate_candidate] passed={report['passed']}")
    return report


def branch_on_validation(**context: Any) -> str:
    report = context["ti"].xcom_pull(task_ids="validate_candidate", key="validation_report")
    if report is None:
        report = context["ti"].xcom_pull(task_ids="validate_candidate")
    passed = bool(report and report.get("passed"))
    print(f"[branch_on_validation] passed={passed} -> {'notify_staging_ready' if passed else 'reject_candidate'}")
    return "notify_staging_ready" if passed else "reject_candidate"


def notify_staging_ready_task(**context: Any) -> dict[str, Any]:
    candidate = context["ti"].xcom_pull(task_ids="retrain_automl", key="candidate") or {}
    drift_report = context["ti"].xcom_pull(task_ids="detect_drift", key="drift_report") or {}
    validation = context["ti"].xcom_pull(task_ids="validate_candidate", key="validation_report") or {}
    payload = {
        "message": "Challenger passed offline validation and is ready for A/B traffic (Staging).",
        "model_name": candidate.get("model_name", settings.model_name),
        "model_version": candidate.get("model_version"),
        "stage": "Staging",
        "best_algorithm": candidate.get("best_algorithm"),
        "holdout_metrics": candidate.get("holdout_metrics"),
        "drift_max_psi": drift_report.get("max_psi"),
        "drift_max_psi_feature": drift_report.get("max_psi_feature"),
        "validation_passed": validation.get("passed", True),
        "next_step": "Run Flask A/B test: Production (A) vs Staging (B), collect feedback, analyze.",
    }
    return send_notification("challenger_ready_for_ab", payload)


def skip_retraining_no_drift_task(**context: Any) -> dict[str, Any]:
    drift_report = context["ti"].xcom_pull(task_ids="detect_drift", key="drift_report") or {}
    payload = {
        "message": "No significant drift; retraining skipped.",
        "drift_detected": drift_report.get("drift_detected", False),
        "max_psi": drift_report.get("max_psi"),
        "max_psi_feature": drift_report.get("max_psi_feature"),
        "threshold": drift_report.get("psi_threshold"),
    }
    return send_notification("drift_check_no_retraining", payload)


def reject_candidate_task(**context: Any) -> dict[str, Any]:
    candidate = context["ti"].xcom_pull(task_ids="retrain_automl", key="candidate") or {}
    validation = context["ti"].xcom_pull(task_ids="validate_candidate", key="validation_report") or {}
    payload = {
        "message": "Challenger failed offline validation; stays out of Staging/Production.",
        "model_name": candidate.get("model_name", settings.model_name),
        "model_version": candidate.get("model_version"),
        "checks": validation.get("checks"),
    }
    return send_notification("challenger_rejected", payload)
