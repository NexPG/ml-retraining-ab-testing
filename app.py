"""Flask A/B traffic router for Champion (A, Production) vs Challenger (B, Staging).

Features
--------
* Sticky routing by hash(user_id + salt) -> same user always lands in the same group
  for a given traffic split (best practice from the lecture).
* Dynamic traffic split: POST /admin/traffic {"b_share": 0.3} updates the share of
  traffic routed to model B at runtime and persists it in runtime/traffic.json.
* Full request logging to logs/ab_requests.csv (version, stage, features, prediction,
  probability, latency). Ground-truth feedback is logged to logs/ab_feedback.csv and
  joined by request_id during the A/B analysis.
"""
from __future__ import annotations

import csv
import hashlib
import json
import logging
import threading
import time
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import mlflow.sklearn
import pandas as pd
from flask import Flask, jsonify, request

from src.config import FEATURE_COLUMNS, LOGS_DIR, RUNTIME_DIR, settings
from src.registry import (
    configure_mlflow,
    get_production_version_info,
    get_staging_version_info,
)

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
logger = logging.getLogger("ab_router")

REQUESTS_LOG = LOGS_DIR / "ab_requests.csv"
FEEDBACK_LOG = LOGS_DIR / "ab_feedback.csv"
TRAFFIC_FILE = RUNTIME_DIR / "traffic.json"

REQUEST_COLUMNS = [
    "request_id",
    "timestamp",
    "user_id",
    "group",
    "model_name",
    "model_version",
    "model_stage",
    "bucket",
    "traffic_split_b",
    "prediction",
    "probability",
    "latency_ms",
    "features_json",
]
FEEDBACK_COLUMNS = ["request_id", "timestamp", "actual", "revenue"]


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


class ModelManager:
    """Loads Production (A) and Staging (B) models from MLflow Registry."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self.models: dict[str, Any] = {"A": None, "B": None}
        self.meta: dict[str, dict[str, Any] | None] = {"A": None, "B": None}
        self.last_loaded: str | None = None
        self.load_error: str | None = None

    def load(self) -> dict[str, Any]:
        with self._lock:
            configure_mlflow()
            loaded: dict[str, Any] = {"A": None, "B": None}
            meta: dict[str, dict[str, Any] | None] = {"A": None, "B": None}
            self.load_error = None
            for group, stage, info_fn in (
                ("A", "Production", get_production_version_info),
                ("B", "Staging", get_staging_version_info),
            ):
                info = info_fn()
                if not info:
                    continue
                try:
                    model = mlflow.sklearn.load_model(
                        f"models:/{settings.model_name}/{info['version']}"
                    )
                    loaded[group] = model
                    meta[group] = info
                except Exception as exc:  # pragma: no cover - defensive
                    self.load_error = f"{stage}: {exc}"
                    logger.exception("Failed to load %s model v%s", stage, info["version"])
            self.models = loaded
            self.meta = meta
            self.last_loaded = utc_now()
            logger.info(
                "Models loaded from registry: A=%s, B=%s",
                meta["A"]["version"] if meta["A"] else None,
                meta["B"]["version"] if meta["B"] else None,
            )
            return self.summary()

    def ensure_loaded(self) -> None:
        if self.models["A"] is None and self.models["B"] is None and self.load_error is None:
            self.load()

    def summary(self) -> dict[str, Any]:
        return {
            "tracking_uri": settings.mlflow_tracking_uri,
            "model_name": settings.model_name,
            "last_loaded": self.last_loaded,
            "load_error": self.load_error,
            "A": {"role": "champion", **self.meta["A"]} if self.meta["A"] else {"role": "champion", "available": False},
            "B": {"role": "challenger", **self.meta["B"]} if self.meta["B"] else {"role": "challenger", "available": False},
        }


class TrafficController:
    """Persistent, thread-safe holder for the B traffic share."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self.b_share = self._load()

    def _load(self) -> float:
        if TRAFFIC_FILE.exists():
            try:
                data = json.loads(TRAFFIC_FILE.read_text(encoding="utf-8"))
                share = float(data.get("b_share", settings.traffic_split_b))
                if 0.0 <= share <= 1.0:
                    return share
            except Exception:
                pass
        self._persist(settings.traffic_split_b)
        return float(settings.traffic_split_b)

    def _persist(self, share: float) -> None:
        TRAFFIC_FILE.parent.mkdir(parents=True, exist_ok=True)
        payload = {"b_share": share, "a_share": round(1.0 - share, 6), "updated_at": utc_now()}
        tmp = TRAFFIC_FILE.with_suffix(".tmp")
        tmp.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        tmp.replace(TRAFFIC_FILE)

    def get(self) -> float:
        with self._lock:
            return self.b_share

    def set(self, share: float) -> float:
        share = float(share)
        if not 0.0 <= share <= 1.0:
            raise ValueError("b_share must be between 0.0 and 1.0")
        with self._lock:
            self.b_share = share
            self._persist(share)
            return self.b_share


class ABLogger:
    """Append-only CSV logs with thread-safe writes."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        LOGS_DIR.mkdir(parents=True, exist_ok=True)
        self._ensure_header(REQUESTS_LOG, REQUEST_COLUMNS)
        self._ensure_header(FEEDBACK_LOG, FEEDBACK_COLUMNS)
        self.known_requests: set[str] = set()
        if REQUESTS_LOG.exists():
            try:
                with REQUESTS_LOG.open("r", encoding="utf-8", newline="") as f:
                    for row in csv.DictReader(f):
                        if row.get("request_id"):
                            self.known_requests.add(row["request_id"])
            except Exception:
                pass

    @staticmethod
    def _ensure_header(path: Path, columns: list[str]) -> None:
        if not path.exists() or path.stat().st_size == 0:
            with path.open("w", encoding="utf-8", newline="") as f:
                csv.DictWriter(f, fieldnames=columns).writeheader()

    def log_request(self, row: dict[str, Any]) -> None:
        with self._lock:
            with REQUESTS_LOG.open("a", encoding="utf-8", newline="") as f:
                csv.DictWriter(f, fieldnames=REQUEST_COLUMNS).writerow(row)
            self.known_requests.add(str(row["request_id"]))

    def log_feedback(self, request_id: str, actual: int) -> dict[str, Any]:
        if request_id not in self.known_requests:
            raise KeyError(f"Unknown request_id: {request_id}")
        actual = int(actual)
        if actual not in (0, 1):
            raise ValueError("actual must be 0 or 1")
        row = {
            "request_id": request_id,
            "timestamp": utc_now(),
            "actual": actual,
            "revenue": round(actual * settings.revenue_per_conversion, 4),
        }
        with self._lock:
            with FEEDBACK_LOG.open("a", encoding="utf-8", newline="") as f:
                csv.DictWriter(f, fieldnames=FEEDBACK_COLUMNS).writerow(row)
        return row


def assign_group(user_id: str, b_share: float, salt: str) -> tuple[str, float]:
    """Deterministic sticky bucketing: hash(salt:user_id) -> [0, 1)."""
    digest = hashlib.sha256(f"{salt}:{user_id}".encode("utf-8")).hexdigest()
    bucket = int(digest[:12], 16) % 10000 / 10000.0
    return ("B" if bucket < b_share else "A"), bucket


def _extract_features(payload: dict[str, Any]) -> dict[str, float]:
    source = payload.get("features") if isinstance(payload.get("features"), dict) else payload
    missing = [f for f in FEATURE_COLUMNS if f not in source]
    if missing:
        raise ValueError(f"Missing features: {missing}")
    features: dict[str, float] = {}
    for f in FEATURE_COLUMNS:
        try:
            features[f] = float(source[f])
        except (TypeError, ValueError) as exc:
            raise ValueError(f"Feature {f!r} must be numeric") from exc
    return features


def _positive_proba(model: Any, X: pd.DataFrame) -> float:
    try:
        proba = model.predict_proba(X)
        if hasattr(proba, "shape") and len(proba.shape) == 2 and proba.shape[1] == 2:
            return float(proba[0, 1])
        return float(proba[0])
    except (AttributeError, NotImplementedError):
        import numpy as np

        score = float(np.asarray(model.decision_function(X)).ravel()[0])
        return float(1.0 / (1.0 + np.exp(-max(min(score, 30.0), -30.0))))


def create_app() -> Flask:
    app = Flask(__name__)
    app.json.ensure_ascii = False
    manager = ModelManager()
    traffic = TrafficController()
    ab_logger = ABLogger()

    # Try to preload models at startup; failures are reported via /health.
    import os

    if os.getenv("AB_SKIP_PRELOAD", "0") != "1":
        try:
            manager.load()
        except Exception as exc:  # pragma: no cover - allows starting before MLflow
            manager.load_error = str(exc)
            logger.warning("Initial model load failed: %s", exc)

    @app.get("/health")
    def health():
        share = traffic.get()
        payload = {
            "status": "ok" if manager.meta["A"] else "degraded",
            "service": "conversion-ab-router",
            "time": utc_now(),
            "traffic": {"b_share": share, "a_share": round(1.0 - share, 6)},
            "models": manager.summary(),
            "logs": {"requests": str(REQUESTS_LOG), "feedback": str(FEEDBACK_LOG)},
        }
        return jsonify(payload), (200 if manager.meta["A"] else 503)

    @app.post("/predict")
    def predict():
        payload = request.get_json(silent=True)
        if not isinstance(payload, dict):
            return jsonify({"error": "JSON body is required"}), 400
        if "user_id" not in payload:
            return jsonify({"error": "user_id is required"}), 400
        try:
            features = _extract_features(payload)
        except ValueError as exc:
            return jsonify({"error": str(exc)}), 400

        manager.ensure_loaded()
        if manager.models["A"] is None:
            return jsonify({"error": "No Production model available", "details": manager.load_error}), 503

        user_id = str(payload["user_id"])
        b_share = traffic.get()
        group, bucket = assign_group(user_id, b_share, settings.routing_salt)
        # Fallback to champion if challenger is not currently deployed.
        if group == "B" and manager.models["B"] is None:
            group = "A"

        model = manager.models[group]
        meta = manager.meta[group]
        X = pd.DataFrame([[features[f] for f in FEATURE_COLUMNS]], columns=list(FEATURE_COLUMNS))
        t0 = time.perf_counter()
        prediction = int(model.predict(X)[0])
        probability = _positive_proba(model, X)
        latency_ms = round((time.perf_counter() - t0) * 1000, 3)

        request_id = uuid.uuid4().hex
        row = {
            "request_id": request_id,
            "timestamp": utc_now(),
            "user_id": user_id,
            "group": group,
            "model_name": meta["name"],
            "model_version": meta["version"],
            "model_stage": meta["stage"],
            "bucket": bucket,
            "traffic_split_b": b_share,
            "prediction": prediction,
            "probability": round(probability, 6),
            "latency_ms": latency_ms,
            "features_json": json.dumps(features, separators=(",", ":")),
        }
        ab_logger.log_request(row)
        response = {
            "request_id": request_id,
            "user_id": user_id,
            "group": group,
            "role": "champion" if group == "A" else "challenger",
            "model_name": meta["name"],
            "model_version": meta["version"],
            "model_stage": meta["stage"],
            "bucket": round(bucket, 4),
            "traffic_split_b": b_share,
            "prediction": prediction,
            "probability": round(probability, 6),
            "latency_ms": latency_ms,
            "timestamp": row["timestamp"],
        }
        return jsonify(response)

    @app.post("/feedback")
    def feedback():
        payload = request.get_json(silent=True)
        if not isinstance(payload, dict) or "request_id" not in payload:
            return jsonify({"error": "request_id and actual are required"}), 400
        if "actual" not in payload:
            return jsonify({"error": "actual is required"}), 400
        try:
            row = ab_logger.log_feedback(str(payload["request_id"]), payload["actual"])
        except KeyError as exc:
            return jsonify({"error": str(exc)}), 404
        except (TypeError, ValueError) as exc:
            return jsonify({"error": str(exc)}), 400
        return jsonify({"status": "recorded", **row})

    @app.get("/admin/traffic")
    def get_traffic():
        share = traffic.get()
        return jsonify({"b_share": share, "a_share": round(1.0 - share, 6), "routing": "sticky sha256(user_id+salt)"})

    @app.post("/admin/traffic")
    def set_traffic():
        payload = request.get_json(silent=True)
        if not isinstance(payload, dict) or "b_share" not in payload:
            return jsonify({"error": "JSON body with b_share (0..1) is required"}), 400
        old = traffic.get()
        try:
            new = traffic.set(float(payload["b_share"]))
        except (TypeError, ValueError) as exc:
            return jsonify({"error": str(exc)}), 400
        logger.info("Traffic split changed: B share %.3f -> %.3f", old, new)
        return jsonify(
            {
                "status": "updated",
                "previous_b_share": old,
                "b_share": new,
                "a_share": round(1.0 - new, 6),
                "updated_at": utc_now(),
            }
        )

    @app.get("/models")
    def models():
        return jsonify(manager.summary())

    @app.post("/admin/reload")
    def reload_models():
        try:
            summary = manager.load()
            return jsonify({"status": "reloaded", "models": summary})
        except Exception as exc:
            return jsonify({"status": "error", "error": str(exc)}), 500

    @app.get("/stats")
    def stats():
        summary: dict[str, Any] = {
            "traffic": {"b_share": traffic.get(), "a_share": round(1.0 - traffic.get(), 6)},
            "groups": {},
            "feedback_rows": 0,
        }
        try:
            if REQUESTS_LOG.exists() and REQUESTS_LOG.stat().st_size > 0:
                req = pd.read_csv(REQUESTS_LOG)
                for group, part in req.groupby("group"):
                    summary["groups"][str(group)] = {
                        "requests": int(len(part)),
                        "model_versions": sorted(part["model_version"].astype(str).unique().tolist()),
                        "positive_rate": round(float(part["prediction"].mean()), 4),
                        "avg_probability": round(float(part["probability"].mean()), 4),
                        "avg_latency_ms": round(float(part["latency_ms"].mean()), 3),
                    }
            if FEEDBACK_LOG.exists() and FEEDBACK_LOG.stat().st_size > 0:
                fb = pd.read_csv(FEEDBACK_LOG)
                summary["feedback_rows"] = int(len(fb))
                summary["unique_feedback_requests"] = int(fb["request_id"].nunique())
        except Exception as exc:  # pragma: no cover
            summary["error"] = str(exc)
        return jsonify(summary)

    return app


app = create_app()


if __name__ == "__main__":
    app.run(host=settings.flask_host, port=settings.flask_port, debug=False, threaded=True)
