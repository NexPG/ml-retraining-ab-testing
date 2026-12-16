"""Synthetic marketing-conversion dataset generator.

The dataset is intentionally synthetic so the homework focuses on MLOps
infrastructure rather than data wrangling.  It models a binary classification
task: will a customer convert after receiving an offer?

We generate three files:
* ``reference_train.csv`` — stable "old" distribution used to train the first
  Production model and as the drift reference;
* ``current_batch.csv`` — a new batch with strong covariate drift AND concept
  drift (feature/target relationship changed), which should trigger retraining;
* ``current_batch_stable.csv`` — a fresh sample from the reference distribution
  used to demonstrate the "no drift -> no retraining" branch of the DAG.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from src.config import FEATURE_COLUMNS, settings

TARGET_COLUMN = settings.target_column


def _sigmoid(x: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.clip(x, -30, 30)))


def _bernoulli(rng: np.random.Generator, prob: np.ndarray) -> np.ndarray:
    return (rng.random(len(prob)) < prob).astype(int)


def _sample_reference_features(n: int, rng: np.random.Generator) -> pd.DataFrame:
    age = np.clip(rng.normal(38, 10, n), 18, 70)
    tenure_months = rng.uniform(1, 60, n)
    monthly_spend = np.clip(rng.lognormal(np.log(45), 0.45, n), 5, 300)
    usage_hours = np.clip(rng.normal(20, 8, n), 0, 60)
    support_calls = np.clip(rng.poisson(1.5, n), 0, 10)
    num_logins = np.clip(rng.poisson(12, n), 1, 40)
    discount_rate = rng.uniform(0.0, 0.3, n)
    engagement_score = np.clip(rng.normal(50 + (usage_hours - 20) * 0.7, 10, n), 0, 100)
    return pd.DataFrame(
        {
            "age": age,
            "tenure_months": tenure_months,
            "monthly_spend": monthly_spend,
            "usage_hours": usage_hours,
            "support_calls": support_calls,
            "num_logins": num_logins,
            "discount_rate": discount_rate,
            "engagement_score": engagement_score,
        }
    )


def _reference_probability(df: pd.DataFrame) -> np.ndarray:
    logit = (
        -0.70
        + 0.042 * (df["age"] - 38)
        - 0.026 * (df["tenure_months"] - 30)
        + 0.020 * (df["monthly_spend"] - 45)
        + 0.076 * (df["usage_hours"] - 20)
        - 0.47 * (df["support_calls"] - 1.5)
        + 0.125 * (df["num_logins"] - 12)
        + 4.2 * (df["discount_rate"] - 0.15)
        + 0.051 * (df["engagement_score"] - 50)
    )
    return _sigmoid(logit.to_numpy())


def _sample_drifted_features(n: int, rng: np.random.Generator) -> pd.DataFrame:
    """New population after a marketing campaign / customer-profile shift."""
    age = np.clip(rng.normal(50, 12, n), 18, 75)
    tenure_months = np.clip(rng.normal(14, 7, n), 1, 40)
    monthly_spend = np.clip(rng.lognormal(np.log(75), 0.5, n), 10, 450)
    usage_hours = np.clip(rng.normal(30, 10, n), 0, 65)
    support_calls = np.clip(rng.poisson(3.2, n), 0, 12)
    num_logins = np.clip(rng.poisson(8, n), 0, 35)
    discount_rate = rng.uniform(0.10, 0.55, n)
    engagement_score = np.clip(rng.normal(38, 14, n), 0, 100)
    return pd.DataFrame(
        {
            "age": age,
            "tenure_months": tenure_months,
            "monthly_spend": monthly_spend,
            "usage_hours": usage_hours,
            "support_calls": support_calls,
            "num_logins": num_logins,
            "discount_rate": discount_rate,
            "engagement_score": engagement_score,
        }
    )


def _drifted_probability(df: pd.DataFrame) -> np.ndarray:
    """Concept drift: the sign/strength of several drivers has changed."""
    logit = (
        -0.95
        - 0.051 * (df["age"] - 50)
        - 0.060 * (df["tenure_months"] - 14)
        + 0.005 * (df["monthly_spend"] - 75)
        + 0.135 * (df["usage_hours"] - 30)
        - 0.76 * (df["support_calls"] - 3.2)
        + 0.085 * (df["num_logins"] - 8)
        + 5.4 * (df["discount_rate"] - 0.325)
        + 0.034 * (df["engagement_score"] - 38)
    )
    return _sigmoid(logit.to_numpy())


def generate_datasets(
    seed: int = 42,
    n_reference: int = 4000,
    n_current: int = 4000,
    n_stable: int = 2000,
) -> dict[str, pd.DataFrame]:
    rng = np.random.default_rng(seed)

    ref = _sample_reference_features(n_reference, rng)
    ref[TARGET_COLUMN] = _bernoulli(rng, _reference_probability(ref))
    ref.insert(0, "user_id", [f"ref-{i:06d}" for i in range(1, n_reference + 1)])

    cur = _sample_drifted_features(n_current, rng)
    cur[TARGET_COLUMN] = _bernoulli(rng, _drifted_probability(cur))
    cur.insert(0, "user_id", [f"cur-{i:06d}" for i in range(1, n_current + 1)])

    stable = _sample_reference_features(n_stable, rng)
    stable[TARGET_COLUMN] = _bernoulli(rng, _reference_probability(stable))
    stable.insert(0, "user_id", [f"stb-{i:06d}" for i in range(1, n_stable + 1)])

    return {"reference": ref, "current": cur, "stable": stable}


def write_datasets(seed: int = 42) -> dict[str, Path]:
    datasets = generate_datasets(seed=seed)
    paths = {
        "reference": settings.resolve_path(settings.reference_data_path),
        "current": settings.resolve_path(settings.current_data_path),
        "stable": settings.resolve_path(settings.stable_data_path),
    }
    for name, df in datasets.items():
        path = paths[name]
        path.parent.mkdir(parents=True, exist_ok=True)
        df.to_csv(path, index=False)

    meta = {
        "seed": seed,
        "n_rows": {k: int(len(v)) for k, v in datasets.items()},
        "conversion_rate": {
            k: round(float(v[TARGET_COLUMN].mean()), 4) for k, v in datasets.items()
        },
        "feature_columns": list(FEATURE_COLUMNS),
        "target_column": TARGET_COLUMN,
        "drift_description": (
            "current_batch: covariate shift (age +12, tenure -16, spend x1.65, "
            "usage +10, calls +1.7, logins -4, discount +0.18, engagement -12) "
            "plus concept drift (changed signs/weights for age, tenure, spend)"
        ),
    }
    (settings.resolve_path("data/dataset_meta.json")).write_text(
        json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    return paths


def load_dataset(path: str | Path) -> pd.DataFrame:
    return pd.read_csv(settings.resolve_path(path))
