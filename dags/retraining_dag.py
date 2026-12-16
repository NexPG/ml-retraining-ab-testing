"""Airflow DAG: automatic data-drift monitoring and model retraining.

Flow:
    wait_for_current_data (FileSensor)
      -> detect_drift (PSI / KS) -> branch_on_drift
           |-- no drift --> skip_retraining_no_drift ----------------------> pipeline_complete
           |-- drift --> retrain_automl (PyCaret + MLflow)
                           -> validate_candidate (vs production + gates)
                           -> branch_on_validation
                                |-- passed --> notify_staging_ready (Staging) -> pipeline_complete
                                |-- failed --> reject_candidate -------------> pipeline_complete

Schedule: daily (@daily); can also be triggered manually (optionally with
conf {"current_data_path": "data/current_batch_stable.csv"} to demonstrate the
no-drift branch).
"""
from __future__ import annotations

import sys
from datetime import datetime, timedelta

PROJECT_DIR = "/opt/airflow/project"
if PROJECT_DIR not in sys.path:
    sys.path.insert(0, PROJECT_DIR)

from airflow import DAG  # noqa: E402
from airflow.operators.empty import EmptyOperator  # noqa: E402
from airflow.operators.python import BranchPythonOperator, PythonOperator  # noqa: E402
from airflow.sensors.filesystem import FileSensor  # noqa: E402

from src import tasks  # noqa: E402

default_args = {
    "owner": "ml-platform",
    "depends_on_past": False,
    "retries": 0,
    "retry_delay": timedelta(minutes=1),
    "email_on_failure": False,
}

with DAG(
    dag_id="retraining_pipeline",
    description="Data drift detection -> PyCaret AutoML retraining -> MLflow Registry Staging",
    default_args=default_args,
    start_date=datetime(2026, 1, 1),
    schedule="@daily",
    catchup=False,
    max_active_runs=1,
    tags=["mlops", "hw5", "drift", "pycaret", "mlflow"],
    doc_md=__doc__,
) as dag:
    # Sensor waits until the current data batch file arrives.
    wait_for_current_data = FileSensor(
        task_id="wait_for_current_data",
        filepath=(
            "/opt/airflow/project/"
            "{{ (dag_run.conf or {}).get('current_data_path', 'data/current_batch.csv') }}"
        ),
        poke_interval=5,
        timeout=120,
        mode="poke",
        doc_md="Sensor: waits for the current data batch file to appear before checking drift.",
    )

    detect_drift = PythonOperator(
        task_id="detect_drift",
        python_callable=tasks.detect_drift_task,
        doc_md="Computes PSI and KS statistics per feature and saves reports/drift_report.json + plots.",
    )

    branch_on_drift = BranchPythonOperator(
        task_id="branch_on_drift",
        python_callable=tasks.branch_on_drift,
        doc_md="Retraining is triggered ONLY when max PSI > DRIFT_PSI_THRESHOLD.",
    )

    retrain_automl = PythonOperator(
        task_id="retrain_automl",
        python_callable=tasks.retrain_automl_task,
        execution_timeout=timedelta(minutes=30),
        doc_md="Runs PyCaret setup(log_experiment=True) -> compare_models -> finalize_model -> save_model, logs to MLflow and registers a new Registry version.",
    )

    validate_candidate = PythonOperator(
        task_id="validate_candidate",
        python_callable=tasks.validate_candidate_task,
        doc_md="Evaluates challenger on drift-data holdout vs absolute gates and current Production champion; on success transitions version to Staging.",
    )

    branch_on_validation = BranchPythonOperator(
        task_id="branch_on_validation",
        python_callable=tasks.branch_on_validation,
        doc_md="Routes passed challenger to notification, failed one to rejection.",
    )

    notify_staging_ready = PythonOperator(
        task_id="notify_staging_ready",
        python_callable=tasks.notify_staging_ready_task,
        doc_md="Emits notification that challenger is in Staging and ready for Flask A/B test.",
    )

    reject_candidate = PythonOperator(
        task_id="reject_candidate",
        python_callable=tasks.reject_candidate_task,
        doc_md="Notification for a rejected challenger (kept out of Staging/Production).",
    )

    skip_retraining_no_drift = PythonOperator(
        task_id="skip_retraining_no_drift",
        python_callable=tasks.skip_retraining_no_drift_task,
        doc_md="Called when drift is below threshold; no retraining happens.",
    )

    pipeline_complete = EmptyOperator(
        task_id="pipeline_complete",
        trigger_rule="none_failed_min_one_success",
        doc_md="Convergence point of all branches.",
    )

    wait_for_current_data >> detect_drift >> branch_on_drift
    branch_on_drift >> retrain_automl
    branch_on_drift >> skip_retraining_no_drift
    retrain_automl >> validate_candidate >> branch_on_validation
    branch_on_validation >> notify_staging_ready
    branch_on_validation >> reject_candidate
    [notify_staging_ready, reject_candidate, skip_retraining_no_drift] >> pipeline_complete
