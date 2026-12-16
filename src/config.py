"""Central configuration loaded from environment variables / .env file.

All modules use this single source of truth so that Airflow, AutoML, the Flask
router and the analysis scripts share the same feature list, paths, thresholds
and business constants.
"""
from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

from dotenv import load_dotenv

BASE_DIR = Path(__file__).resolve().parent.parent
load_dotenv(BASE_DIR / ".env", override=False)

DATA_DIR = BASE_DIR / "data"
MODELS_DIR = BASE_DIR / "models"
LOGS_DIR = BASE_DIR / "logs"
REPORTS_DIR = BASE_DIR / "reports"
FIGURES_DIR = REPORTS_DIR / "figures"
RUNTIME_DIR = BASE_DIR / "runtime"

for _d in (DATA_DIR, MODELS_DIR, LOGS_DIR, REPORTS_DIR, FIGURES_DIR, RUNTIME_DIR):
    _d.mkdir(parents=True, exist_ok=True)


def _env_bool(name: str, default: bool = False) -> bool:
    return os.getenv(name, str(default)).strip().lower() in {"1", "true", "yes", "on"}


@dataclass(frozen=True)
class Settings:
    # MLflow
    mlflow_tracking_uri: str
    mlflow_experiment_name: str
    model_name: str

    # Data
    target_column: str
    feature_columns: tuple[str, ...]
    reference_data_path: Path
    current_data_path: Path
    stable_data_path: Path

    # Drift
    drift_psi_threshold: float
    drift_ks_alpha: float

    # AutoML
    automl_optimize_metric: str
    automl_fold: int
    min_holdout_f1: float
    min_holdout_roc_auc: float

    # Flask router
    flask_host: str
    flask_port: int
    traffic_split_b: float
    routing_salt: str

    # Business
    revenue_per_conversion: float
    offer_discount_cost: float
    significance_alpha: float

    # Paths
    base_dir: Path = field(default=BASE_DIR)
    logs_dir: Path = field(default=LOGS_DIR)
    reports_dir: Path = field(default=REPORTS_DIR)
    figures_dir: Path = field(default=FIGURES_DIR)
    runtime_dir: Path = field(default=RUNTIME_DIR)

    def resolve_path(self, value: str | Path) -> Path:
        """Resolve a path relative to the repository root."""
        p = Path(value)
        return p if p.is_absolute() else (self.base_dir / p)


FEATURE_COLUMNS: tuple[str, ...] = (
    "age",
    "tenure_months",
    "monthly_spend",
    "usage_hours",
    "support_calls",
    "num_logins",
    "discount_rate",
    "engagement_score",
)


def load_settings() -> Settings:
    """Build Settings from the current environment (called at import time)."""
    return Settings(
        mlflow_tracking_uri=os.getenv("MLFLOW_TRACKING_URI", "http://localhost:5000"),
        mlflow_experiment_name=os.getenv("MLFLOW_EXPERIMENT_NAME", "conversion_retraining"),
        model_name=os.getenv("MODEL_NAME", "conversion_churn_model"),
        target_column=os.getenv("TARGET_COLUMN", "converted"),
        feature_columns=FEATURE_COLUMNS,
        reference_data_path=Path(os.getenv("REFERENCE_DATA_PATH", "data/reference_train.csv")),
        current_data_path=Path(os.getenv("CURRENT_DATA_PATH", "data/current_batch.csv")),
        stable_data_path=Path(os.getenv("STABLE_DATA_PATH", "data/current_batch_stable.csv")),
        drift_psi_threshold=float(os.getenv("DRIFT_PSI_THRESHOLD", "0.2")),
        drift_ks_alpha=float(os.getenv("DRIFT_KS_ALPHA", "0.05")),
        automl_optimize_metric=os.getenv("AUTOML_OPTIMIZE_METRIC", "f1"),
        automl_fold=int(os.getenv("AUTOML_FOLD", "5")),
        min_holdout_f1=float(os.getenv("MIN_HOLDOUT_F1", "0.60")),
        min_holdout_roc_auc=float(os.getenv("MIN_HOLDOUT_ROC_AUC", "0.70")),
        flask_host=os.getenv("FLASK_HOST", "0.0.0.0"),
        flask_port=int(os.getenv("FLASK_PORT", "8000")),
        traffic_split_b=float(os.getenv("TRAFFIC_SPLIT_B", "0.5")),
        routing_salt=os.getenv("ROUTING_SALT", "hw5-ab-experiment-2026"),
        revenue_per_conversion=float(os.getenv("REVENUE_PER_CONVERSION", "120.0")),
        offer_discount_cost=float(os.getenv("OFFER_DISCOUNT_COST", "15.0")),
        significance_alpha=float(os.getenv("SIGNIFICANCE_ALPHA", "0.05")),
    )


settings = load_settings()
