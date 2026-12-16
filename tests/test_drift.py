"""Unit tests for drift detection, routing and analysis helpers."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.ab_analysis import analyze_logs  # noqa: E402
from src.drift import compute_psi, detect_drift  # noqa: E402


def test_psi_identical_distributions_is_near_zero():
    rng = np.random.default_rng(0)
    x = rng.normal(0, 1, 3000)
    assert compute_psi(x, x.copy()) == pytest.approx(0.0, abs=1e-3)


def test_psi_detects_strong_shift():
    rng = np.random.default_rng(1)
    ref = rng.normal(0, 1, 3000)
    cur = rng.normal(2.5, 1, 3000)
    assert compute_psi(ref, cur) > 0.5


def test_detect_drift_triggers_when_psi_above_threshold():
    rng = np.random.default_rng(2)
    ref = pd.DataFrame({"age": rng.normal(40, 5, 2000), "spend": rng.normal(50, 10, 2000)})
    cur = pd.DataFrame({"age": rng.normal(60, 5, 1000), "spend": rng.normal(50, 10, 1000)})
    report = detect_drift(ref, cur, features=["age", "spend"], psi_threshold=0.2)
    assert report["drift_detected"] is True
    assert report["max_psi_feature"] == "age"
    assert "age" in report["drifted_features"]
    assert "spend" not in report["drifted_features"]


def test_detect_drift_no_drift():
    rng = np.random.default_rng(3)
    ref = pd.DataFrame({"age": rng.normal(40, 5, 3000), "spend": rng.normal(50, 10, 3000)})
    cur = pd.DataFrame({"age": rng.normal(40, 5, 2000), "spend": rng.normal(50, 10, 2000)})
    report = detect_drift(ref, cur, features=["age", "spend"], psi_threshold=0.2)
    assert report["drift_detected"] is False
    assert report["retraining_triggered"] is False


def test_routing_is_sticky_and_respects_split():
    from app import assign_group

    salt = "test-salt"
    # Same user always maps to the same bucket/group.
    g1, b1 = assign_group("user-42", 0.5, salt)
    g2, b2 = assign_group("user-42", 0.5, salt)
    assert (g1, b1) == (g2, b2)

    # With 0.0 share all traffic goes to A; with 1.0 all goes to B.
    assert {assign_group(f"u{i}", 0.0, salt)[0] for i in range(200)} == {"A"}
    assert {assign_group(f"u{i}", 1.0, salt)[0] for i in range(200)} == {"B"}

    # Distribution is approximately 70/30 with a large sample.
    b_count = sum(assign_group(f"u{i}", 0.3, salt)[0] == "B" for i in range(5000))
    assert 0.27 < b_count / 5000 < 0.33


def test_ab_analysis_end_to_end(tmp_path):
    rng = np.random.default_rng(7)
    n_per_group = 300
    rows = []
    feedback = []
    for group, version, skill in (("A", "1", 0.70), ("B", "2", 0.85)):
        for i in range(n_per_group):
            actual = int(rng.random() < 0.4)
            pred = actual if rng.random() < skill else 1 - actual
            prob = min(0.99, max(0.01, (0.75 if pred == 1 else 0.25) + rng.normal(0, 0.05)))
            rid = f"{group}-{i}"
            import json

            rows.append(
                {
                    "request_id": rid,
                    "timestamp": "2026-01-01T00:00:00+00:00",
                    "user_id": f"{group}-u{i}",
                    "group": group,
                    "model_name": "test_model",
                    "model_version": version,
                    "model_stage": "Production" if group == "A" else "Staging",
                    "bucket": 0.1,
                    "traffic_split_b": 0.5,
                    "prediction": pred,
                    "probability": prob,
                    "latency_ms": 1.0,
                    "features_json": json.dumps(
                        {"usage_hours": 20.0, "engagement_score": 50.0}
                    ),
                }
            )
            feedback.append(
                {"request_id": rid, "timestamp": "2026-01-01T00:00:01+00:00", "actual": actual, "revenue": actual * 120.0}
            )
    req_path = tmp_path / "requests.csv"
    fb_path = tmp_path / "feedback.csv"
    pd.DataFrame(rows).to_csv(req_path, index=False)
    pd.DataFrame(feedback).to_csv(fb_path, index=False)

    report = analyze_logs(
        requests_path=req_path,
        feedback_path=fb_path,
        reports_dir=tmp_path / "reports",
        figures_dir=tmp_path / "reports" / "figures",
    )
    assert report["groups"]["A"]["n_feedback"] == n_per_group
    assert report["groups"]["B"]["n_feedback"] == n_per_group
    assert report["groups"]["B"]["accuracy"] > report["groups"]["A"]["accuracy"]
    assert report["decision"]["promote_to_production"] is True
    assert (tmp_path / "reports" / "ab_report.json").exists()
    assert (tmp_path / "reports" / "ab_report.html").exists()
    assert (tmp_path / "reports" / "figures" / "ab_metrics.png").exists()
