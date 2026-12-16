"""MLflow Model Registry helpers (Python API).

Stages used by the homework:
    None -> Staging (after offline validation of the challenger)
    Staging -> Production (only after a successful A/B test)
    old Production version -> Archived
"""
from __future__ import annotations

import logging
import warnings
from typing import Any

import mlflow

# MLflow 2.x emits FutureWarnings for the stage-based Registry API; the homework
# explicitly requires stage transitions (Staging/Production/Archived).
warnings.filterwarnings("ignore", message=".*Model registry stages will be removed.*", category=FutureWarning)
from mlflow import MlflowClient
from mlflow.exceptions import MlflowException

from src.config import settings

logger = logging.getLogger(__name__)


def configure_mlflow() -> MlflowClient:
    mlflow.set_tracking_uri(settings.mlflow_tracking_uri)
    return MlflowClient(tracking_uri=settings.mlflow_tracking_uri)


def ensure_registered_model(client: MlflowClient, name: str | None = None) -> None:
    name = name or settings.model_name
    try:
        client.get_registered_model(name)
    except MlflowException:
        client.create_registered_model(
            name,
            description=(
                "Conversion prediction model for the automatic retraining / A/B testing homework. "
                "Trained with PyCaret AutoML, registered via MLflow Python API."
            ),
        )


def get_stage_versions(client: MlflowClient, stage: str, name: str | None = None) -> list[Any]:
    name = name or settings.model_name
    try:
        return client.get_latest_versions(name, stages=[stage])
    except MlflowException:
        return []


def get_production_version_info(client: MlflowClient | None = None, name: str | None = None) -> dict[str, Any] | None:
    client = client or configure_mlflow()
    name = name or settings.model_name
    versions = get_stage_versions(client, "Production", name)
    if not versions:
        return None
    v = max(versions, key=lambda x: int(x.version))
    return {
        "name": name,
        "version": str(v.version),
        "stage": v.current_stage,
        "run_id": v.run_id,
        "status": v.status,
        "description": v.description,
    }


def get_staging_version_info(client: MlflowClient | None = None, name: str | None = None) -> dict[str, Any] | None:
    client = client or configure_mlflow()
    name = name or settings.model_name
    versions = get_stage_versions(client, "Staging", name)
    if not versions:
        return None
    v = max(versions, key=lambda x: int(x.version))
    return {
        "name": name,
        "version": str(v.version),
        "stage": v.current_stage,
        "run_id": v.run_id,
        "status": v.status,
        "description": v.description,
    }


def transition_stage(
    model_name: str,
    version: str | int,
    stage: str,
    archive_existing_versions: bool = False,
    reason: str | None = None,
) -> dict[str, Any]:
    """Transition a model version to a stage and persist an audit description/tag."""
    client = configure_mlflow()
    version = str(version)
    client.transition_model_version_stage(
        name=model_name,
        version=version,
        stage=stage,
        archive_existing_versions=archive_existing_versions,
    )
    tags = {"last_transition_reason": reason or f"transitioned to {stage}"}
    for key, value in tags.items():
        client.set_model_version_tag(model_name, version, key, value)
    if reason:
        try:
            client.update_model_version(model_name, version, description=reason)
        except MlflowException:
            pass
    logger.info("Model %s v%s -> %s (%s)", model_name, version, stage, reason)
    return {"model_name": model_name, "version": version, "stage": stage, "reason": reason}


def set_version_tags(model_name: str, version: str | int, tags: dict[str, str]) -> None:
    client = configure_mlflow()
    for key, value in tags.items():
        client.set_model_version_tag(model_name, str(version), key, str(value))


def list_model_versions(model_name: str | None = None) -> list[dict[str, Any]]:
    client = configure_mlflow()
    name = model_name or settings.model_name
    try:
        versions = client.search_model_versions(f"name='{name}'")
    except MlflowException:
        return []
    result = []
    for v in sorted(versions, key=lambda x: int(x.version)):
        result.append(
            {
                "version": str(v.version),
                "stage": v.current_stage,
                "status": v.status,
                "run_id": v.run_id,
                "creation_timestamp": v.creation_timestamp,
                "description": v.description,
            }
        )
    return result
