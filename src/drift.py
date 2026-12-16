"""Data-drift detection: Population Stability Index (PSI) + KS test.

Decision rule (per the homework spec):
    retraining is triggered when max PSI across features > DRIFT_PSI_THRESHOLD.
KS test is reported as an additional statistical signal (p-value < alpha).
"""
from __future__ import annotations

import json
import logging
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from scipy import stats  # noqa: E402

from src.config import FEATURE_COLUMNS, settings  # noqa: E402
from src.data import load_dataset  # noqa: E402

logger = logging.getLogger(__name__)
EPS = 1e-6


def compute_psi(
    expected: np.ndarray | pd.Series,
    actual: np.ndarray | pd.Series,
    bins: int = 10,
) -> float:
    """Compute PSI using expected-distribution quantile buckets.

    Buckets are built on the reference distribution; out-of-range values in the
    new batch fall into the edge buckets (thanks to -inf/+inf boundaries), so
    previously unseen extreme values are correctly treated as drift.
    """
    expected = np.asarray(expected, dtype=float)
    actual = np.asarray(actual, dtype=float)
    expected = expected[~np.isnan(expected)]
    actual = actual[~np.isnan(actual)]
    if len(expected) == 0 or len(actual) == 0:
        return 0.0

    quantiles = np.linspace(0, 1, bins + 1)
    edges = np.unique(np.quantile(expected, quantiles))
    if len(edges) < 2:
        # Constant feature: drift only if actual has a different value.
        return 0.0 if np.allclose(expected[0], actual[0]) else 1.0
    # Make sure every expected bucket is non-empty and cover the whole line.
    inner = edges[1:-1]
    bin_edges = np.concatenate(([-np.inf], inner, [np.inf]))
    expected_counts, _ = np.histogram(expected, bins=bin_edges)
    actual_counts, _ = np.histogram(actual, bins=bin_edges)

    expected_pct = np.clip(expected_counts / len(expected), EPS, None)
    actual_pct = np.clip(actual_counts / len(actual), EPS, None)
    psi = float(np.sum((actual_pct - expected_pct) * np.log(actual_pct / expected_pct)))
    return round(psi, 6)


def feature_drift_stats(
    reference: pd.DataFrame,
    current: pd.DataFrame,
    feature: str,
    bins: int = 10,
) -> dict[str, Any]:
    ref_values = reference[feature].astype(float)
    cur_values = current[feature].astype(float)
    psi = compute_psi(ref_values, cur_values, bins=bins)
    ks = stats.ks_2samp(ref_values.dropna(), cur_values.dropna())
    return {
        "psi": psi,
        "ks_statistic": round(float(ks.statistic), 6),
        "ks_pvalue": float(ks.pvalue),
        "reference_mean": round(float(ref_values.mean()), 4),
        "current_mean": round(float(cur_values.mean()), 4),
        "reference_median": round(float(ref_values.median()), 4),
        "current_median": round(float(cur_values.median()), 4),
        "mean_change_pct": round(
            float((cur_values.mean() - ref_values.mean()) / max(abs(ref_values.mean()), EPS) * 100),
            2,
        ),
    }


def detect_drift(
    reference: pd.DataFrame,
    current: pd.DataFrame,
    features: tuple[str, ...] | list[str] = FEATURE_COLUMNS,
    psi_threshold: float | None = None,
    ks_alpha: float | None = None,
) -> dict[str, Any]:
    """Compare reference and current data and return a JSON-serializable report."""
    psi_threshold = settings.drift_psi_threshold if psi_threshold is None else psi_threshold
    ks_alpha = settings.drift_ks_alpha if ks_alpha is None else ks_alpha

    missing = [f for f in features if f not in reference.columns or f not in current.columns]
    if missing:
        raise ValueError(f"Missing features for drift detection: {missing}")

    per_feature: dict[str, dict[str, Any]] = {}
    for feature in features:
        per_feature[feature] = feature_drift_stats(reference, current, feature)

    max_feature = max(per_feature, key=lambda f: per_feature[f]["psi"])
    max_psi = per_feature[max_feature]["psi"]
    drifted_features = [f for f, m in per_feature.items() if m["psi"] > psi_threshold]
    ks_significant = [f for f, m in per_feature.items() if m["ks_pvalue"] < ks_alpha]
    drift_detected = max_psi > psi_threshold

    score = (
        "significant drift"
        if max_psi > psi_threshold
        else ("moderate drift" if max_psi > 0.1 else "stable")
    )

    return {
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "drift_detected": bool(drift_detected),
        "retraining_triggered": bool(drift_detected),
        "decision_reason": (
            f"max PSI {max_psi:.4f} ({max_feature}) > threshold {psi_threshold}"
            if drift_detected
            else f"max PSI {max_psi:.4f} ({max_feature}) <= threshold {psi_threshold}"
        ),
        "psi_threshold": psi_threshold,
        "ks_alpha": ks_alpha,
        "max_psi": max_psi,
        "max_psi_feature": max_feature,
        "max_psi_interpretation": score,
        "drifted_features": drifted_features,
        "ks_significant_features": ks_significant,
        "n_reference": int(len(reference)),
        "n_current": int(len(current)),
        "features": per_feature,
    }


def plot_drift_report(
    report: dict[str, Any],
    reference: pd.DataFrame,
    current: pd.DataFrame,
    output_dir: Path | None = None,
) -> list[Path]:
    """Create (1) PSI bar chart with threshold and (2) top-feature distributions."""
    output_dir = output_dir or settings.figures_dir
    output_dir.mkdir(parents=True, exist_ok=True)
    saved: list[Path] = []

    features = list(report["features"].keys())
    psis = [report["features"][f]["psi"] for f in features]
    threshold = report["psi_threshold"]
    colors = ["#d62728" if v > threshold else "#2ca02c" for v in psis]

    fig, ax = plt.subplots(figsize=(10, 5.5), dpi=130)
    bars = ax.bar(features, psis, color=colors, alpha=0.9, edgecolor="black", linewidth=0.4)
    ax.axhline(threshold, color="#1f77b4", linestyle="--", linewidth=1.6,
               label=f"threshold PSI = {threshold}")
    ax.axhline(0.1, color="orange", linestyle=":", linewidth=1.2, label="PSI = 0.1 (minor)")
    for bar, val in zip(bars, psis):
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.02,
                f"{val:.3f}", ha="center", va="bottom", fontsize=9)
    ax.set_ylabel("PSI")
    ax.set_title(
        f"Population Stability Index: reference vs current batch\n"
        f"decision: {'DRIFT DETECTED → retraining' if report['drift_detected'] else 'NO DRIFT → skip retraining'}"
    )
    ax.tick_params(axis="x", rotation=25)
    ax.legend(loc="upper right", fontsize=8)
    ax.grid(axis="y", alpha=0.25)
    fig.tight_layout()
    psi_plot = output_dir / "drift_psi.png"
    fig.savefig(psi_plot)
    plt.close(fig)
    saved.append(psi_plot)

    # Distribution comparison for the top-3 most drifted features.
    top_features = sorted(features, key=lambda f: report["features"][f]["psi"], reverse=True)[:3]
    fig, axes = plt.subplots(1, len(top_features), figsize=(15, 4.2), dpi=130)
    if len(top_features) == 1:
        axes = [axes]
    for ax, feature in zip(axes, top_features):
        ref_vals = reference[feature].astype(float).dropna()
        cur_vals = current[feature].astype(float).dropna()
        lo, hi = np.quantile(pd.concat([ref_vals, cur_vals]), [0.005, 0.995])
        bins = np.linspace(lo, hi, 35)
        ax.hist(ref_vals, bins=bins, density=True, alpha=0.55, label="reference", color="#1f77b4")
        ax.hist(cur_vals, bins=bins, density=True, alpha=0.55, label="current", color="#d62728")
        ax.set_title(f"{feature}: PSI={report['features'][feature]['psi']:.3f}")
        ax.legend(fontsize=8)
        ax.grid(alpha=0.2)
    fig.suptitle("Top drifted features: reference vs current distribution", fontsize=13)
    fig.tight_layout()
    dist_plot = output_dir / "drift_distributions.png"
    fig.savefig(dist_plot)
    plt.close(fig)
    saved.append(dist_plot)
    return saved


def run_drift_detection(
    reference_path: str | Path | None = None,
    current_path: str | Path | None = None,
    report_path: str | Path | None = None,
    make_plots: bool = True,
) -> dict[str, Any]:
    """End-to-end drift check used both by the Airflow task and CLI scripts."""
    reference_path = reference_path or settings.reference_data_path
    current_path = current_path or settings.current_data_path
    report_path = report_path or "reports/drift_report.json"

    reference = load_dataset(reference_path)
    current = load_dataset(current_path)

    report = detect_drift(
        reference,
        current,
        features=settings.feature_columns,
        psi_threshold=settings.drift_psi_threshold,
        ks_alpha=settings.drift_ks_alpha,
    )
    report["reference_path"] = str(reference_path)
    report["current_path"] = str(current_path)

    if make_plots:
        plot_drift_report(report, reference, current)

    out = settings.resolve_path(report_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")

    print("=" * 72)
    print("DATA DRIFT REPORT")
    print(f"reference: {reference_path} ({report['n_reference']} rows)")
    print(f"current:   {current_path} ({report['n_current']} rows)")
    print(f"PSI threshold: {settings.drift_psi_threshold} | KS alpha: {settings.drift_ks_alpha}")
    print("-" * 72)
    print(f"{'feature':<18}{'PSI':>10}{'KS stat':>10}{'KS p-value':>12}{'drift?':>9}")
    for feat, m in report["features"].items():
        print(
            f"{feat:<18}{m['psi']:>10.4f}{m['ks_statistic']:>10.4f}"
            f"{m['ks_pvalue']:>12.4g}{'YES' if m['psi'] > settings.drift_psi_threshold else 'no':>9}"
        )
    print("-" * 72)
    print(f"max PSI = {report['max_psi']:.4f} ({report['max_psi_feature']})")
    print(f"decision: {report['decision_reason']}")
    print(f"drift_detected = {report['drift_detected']} -> retraining_triggered = {report['retraining_triggered']}")
    print(f"report saved to {out}")
    print("=" * 72)
    return report


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    run_drift_detection()
