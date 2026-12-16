"""A/B test analysis: ML metrics, business metrics, statistical significance.

Inputs:
    logs/ab_requests.csv  — one row per prediction request (with model version)
    logs/ab_feedback.csv  — ground-truth outcomes joined by request_id

Outputs:
    reports/ab_report.json / ab_report.md / ab_report.html
    reports/ab_requests_enriched.csv (unified requests + feedback table)
    reports/figures/ab_*.png
"""
from __future__ import annotations

import base64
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
from sklearn.metrics import (  # noqa: E402
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)

from src.config import LOGS_DIR, REPORTS_DIR, settings  # noqa: E402
from src.registry import transition_stage  # noqa: E402

logger = logging.getLogger(__name__)
REQUESTS_LOG = LOGS_DIR / "ab_requests.csv"
FEEDBACK_LOG = LOGS_DIR / "ab_feedback.csv"


def _wilson_ci(successes: int, n: int, z: float = 1.959963984540054) -> tuple[float, float]:
    if n == 0:
        return (0.0, 0.0)
    p = successes / n
    denom = 1 + z * z / n
    center = (p + z * z / (2 * n)) / denom
    half = (z / denom) * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n))
    return (max(0.0, center - half), min(1.0, center + half))


def _load_logs(
    requests_path: Path | str | None = None,
    feedback_path: Path | str | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    requests_path = Path(requests_path) if requests_path else REQUESTS_LOG
    feedback_path = Path(feedback_path) if feedback_path else FEEDBACK_LOG
    if not requests_path.exists() or requests_path.stat().st_size == 0:
        raise FileNotFoundError(f"Requests log not found or empty: {requests_path}")
    req = pd.read_csv(requests_path, dtype={"request_id": str, "user_id": str, "model_version": str})
    if feedback_path.exists() and feedback_path.stat().st_size > 0:
        fb = pd.read_csv(feedback_path, dtype={"request_id": str})
        fb = fb.sort_values("timestamp").drop_duplicates(subset=["request_id"], keep="last")
    else:
        fb = pd.DataFrame(columns=["request_id", "timestamp", "actual", "revenue"])
    enriched = req.merge(fb[["request_id", "actual", "revenue", "timestamp"]], on="request_id", how="left", suffixes=("", "_feedback"))
    enriched = enriched.rename(columns={"timestamp_feedback": "feedback_timestamp"})
    enriched["actual"] = pd.to_numeric(enriched["actual"], errors="coerce")
    labeled = enriched.dropna(subset=["actual"]).copy()
    labeled["actual"] = labeled["actual"].astype(int)
    return req, fb, labeled


def _group_metrics(df: pd.DataFrame) -> dict[str, Any]:
    y_true = df["actual"].astype(int).to_numpy()
    y_pred = df["prediction"].astype(int).to_numpy()
    y_prob = df["probability"].astype(float).to_numpy()

    cm = confusion_matrix(y_true, y_pred, labels=[0, 1])
    tn, fp, fn, tp = [int(x) for x in cm.ravel()]
    n = int(len(df))
    correct = tn + tp
    acc = float(accuracy_score(y_true, y_pred))
    acc_lo, acc_hi = _wilson_ci(correct, n)

    revenue_per_user = y_true * settings.revenue_per_conversion - y_pred * settings.offer_discount_cost
    targeted = y_pred == 1
    targeted_n = int(targeted.sum())
    targeted_conversions = int(y_true[targeted].sum())
    overall_conversions = int(y_true.sum())

    metrics = {
        "n_requests": n,
        "n_feedback": n,
        "accuracy": round(acc, 6),
        "accuracy_ci95": [round(acc_lo, 6), round(acc_hi, 6)],
        "precision": round(float(precision_score(y_true, y_pred, zero_division=0)), 6),
        "recall": round(float(recall_score(y_true, y_pred, zero_division=0)), 6),
        "f1": round(float(f1_score(y_true, y_pred, zero_division=0)), 6),
        "roc_auc": round(float(roc_auc_score(y_true, y_prob)), 6),
        "log_loss": round(float(-np.mean(y_true * np.log(np.clip(y_prob, 1e-6, 1 - 1e-6)) + (1 - y_true) * np.log(np.clip(1 - y_prob, 1e-6, 1 - 1e-6)))), 6),
        "confusion_matrix": {"tn": tn, "fp": fp, "fn": fn, "tp": tp},
        "correct": int(correct),
        "incorrect": int(n - correct),
        "positive_predictions": int(y_pred.sum()),
        "positive_rate": round(float(y_pred.mean()), 6),
        "avg_probability": round(float(y_prob.mean()), 6),
        "avg_latency_ms": round(float(df["latency_ms"].mean()), 3),
        "business": {
            "conversion_rate": round(float(y_true.mean()), 6),
            "targeted_conversion_rate": round(float(targeted_conversions / targeted_n), 6) if targeted_n else 0.0,
            "targeted_users": targeted_n,
            "captured_conversions": targeted_conversions,
            "total_conversions": overall_conversions,
            "offer_cost_total": round(float(y_pred.sum() * settings.offer_discount_cost), 4),
            "gross_revenue_total": round(float(overall_conversions * settings.revenue_per_conversion), 4),
            "net_revenue_total": round(float(revenue_per_user.sum()), 4),
            "revenue_per_user": round(float(revenue_per_user.mean()), 6),
            "user_engagement_usage_hours": round(float(df["features_json"].map(lambda s: json.loads(s)["usage_hours"]).mean()), 4),
            "user_engagement_score": round(float(df["features_json"].map(lambda s: json.loads(s)["engagement_score"]).mean()), 4),
        },
        "_arrays": {
            "y_true": y_true,
            "y_pred": y_pred,
            "y_prob": y_prob,
            "revenue_per_user": revenue_per_user,
        },
    }
    return metrics


def _chi_square(table: list[list[int]]) -> dict[str, Any]:
    arr = np.asarray(table, dtype=float)
    if arr.sum() == 0 or np.any(arr.sum(axis=0) == 0) or np.any(arr.sum(axis=1) == 0):
        return {"chi2": None, "p_value": None, "dof": None, "significant": False}
    chi2, p, dof, _ = stats.chi2_contingency(arr, correction=False)
    return {
        "table": table,
        "chi2": round(float(chi2), 6),
        "p_value": float(p),
        "dof": int(dof),
        "significant": bool(p < settings.significance_alpha),
    }


def _welch_t_test(a: np.ndarray, b: np.ndarray) -> dict[str, Any]:
    if len(a) < 2 or len(b) < 2:
        return {"t_stat": None, "p_value": None, "significant": False}
    t, p = stats.ttest_ind(b, a, equal_var=False)
    return {
        "t_stat": round(float(t), 6),
        "p_value": float(p),
        "significant": bool(p < settings.significance_alpha),
        "mean_a": round(float(a.mean()), 6),
        "mean_b": round(float(b.mean()), 6),
        "mean_diff_b_minus_a": round(float(b.mean() - a.mean()), 6),
    }


def _bootstrap_diff(
    a_correct: np.ndarray,
    b_correct: np.ndarray,
    n_boot: int = 2000,
    seed: int = 42,
) -> tuple[float, float]:
    rng = np.random.default_rng(seed)
    diffs = np.empty(n_boot)
    for i in range(n_boot):
        a_s = rng.choice(a_correct, size=len(a_correct), replace=True)
        b_s = rng.choice(b_correct, size=len(b_correct), replace=True)
        diffs[i] = b_s.mean() - a_s.mean()
    return (float(np.quantile(diffs, 0.025)), float(np.quantile(diffs, 0.975)))


def analyze_logs(
    requests_path: Path | str | None = None,
    feedback_path: Path | str | None = None,
    save_artifacts: bool = True,
    reports_dir: Path | str | None = None,
    figures_dir: Path | str | None = None,
) -> dict[str, Any]:
    """Run full A/B analysis and (optionally) save reports / charts."""
    req, fb, labeled = _load_logs(requests_path, feedback_path)

    reports_dir = Path(reports_dir) if reports_dir else REPORTS_DIR
    figures_dir = Path(figures_dir) if figures_dir else (reports_dir / "figures")
    reports_dir.mkdir(parents=True, exist_ok=True)
    figures_dir.mkdir(parents=True, exist_ok=True)

    labeled = labeled.copy()
    labeled["correct"] = (labeled["actual"].astype(int) == labeled["prediction"].astype(int)).astype(int)

    groups: dict[str, Any] = {}
    for group in ["A", "B"]:
        part = labeled[labeled["group"] == group]
        if len(part) == 0:
            continue
        groups[group] = _group_metrics(part)

    if "A" not in groups or "B" not in groups:
        raise ValueError(
            f"Both groups A and B need labeled feedback. Got: A={len(labeled[labeled['group']=='A'])}, "
            f"B={len(labeled[labeled['group']=='B'])}"
        )

    A, B = groups["A"], groups["B"]

    # Version mapping (group -> model version observed in logs)
    version_map = {}
    for group in ["A", "B"]:
        part = labeled[labeled["group"] == group]
        version_map[group] = {
            "model_version": str(part["model_version"].mode().iloc[0]),
            "model_stage": str(part["model_stage"].mode().iloc[0]),
            "model_name": str(part["model_name"].mode().iloc[0]),
        }
    a_arr, b_arr = A["_arrays"], B["_arrays"]

    # ---- Statistical significance ----
    correctness_chi2 = _chi_square(
        [
            [A["correct"], A["incorrect"]],
            [B["correct"], B["incorrect"]],
        ]
    )
    conversions_chi2 = _chi_square(
        [
            [int(a_arr["y_true"].sum()), int(len(a_arr["y_true"]) - a_arr["y_true"].sum())],
            [int(b_arr["y_true"].sum()), int(len(b_arr["y_true"]) - b_arr["y_true"].sum())],
        ]
    )
    targeted_chi2 = _chi_square(
        [
            [A["confusion_matrix"]["tp"], A["confusion_matrix"]["fp"]],
            [B["confusion_matrix"]["tp"], B["confusion_matrix"]["fp"]],
        ]
    )
    revenue_ttest = _welch_t_test(a_arr["revenue_per_user"], b_arr["revenue_per_user"])
    accuracy_diff = B["accuracy"] - A["accuracy"]
    f1_diff = B["f1"] - A["f1"]
    acc_diff_ci = _bootstrap_diff(a_arr["y_true"] == a_arr["y_pred"], b_arr["y_true"] == b_arr["y_pred"])

    pre_alpha = settings.significance_alpha
    # Promotion criteria: statistically significant accuracy improvement, better F1,
    # no degradation in precision (offer efficiency) and business revenue metrics.
    # Recall may legitimately trade off (champion over-targets and wastes offers).
    checks = {
        "b_accuracy_better": B["accuracy"] > A["accuracy"],
        "accuracy_diff_significant_chi2": bool(correctness_chi2["significant"]),
        "b_f1_better": B["f1"] > A["f1"],
        "b_precision_not_worse": B["precision"] >= A["precision"],
        "b_net_revenue_not_worse": B["business"]["net_revenue_total"] >= A["business"]["net_revenue_total"],
        "b_revenue_per_user_not_worse": B["business"]["revenue_per_user"] >= A["business"]["revenue_per_user"],
        "traffic_balance_ok": not conversions_chi2["significant"],
    }
    promote = all(checks.values())
    reasons: list[str] = []
    if promote:
        reasons.append(
            f"Challenger B (v{version_map['B']['model_version']}) statistically significantly "
            f"improves accuracy: {A['accuracy']:.4f} → {B['accuracy']:.4f} "
            f"(Δ={accuracy_diff:+.4f}, 95% bootstrap CI [{acc_diff_ci[0]:+.4f}, {acc_diff_ci[1]:+.4f}], "
            f"chi-square p={correctness_chi2['p_value']:.4g} < {pre_alpha})."
        )
        reasons.append(
            f"F1 {A['f1']:.4f} → {B['f1']:.4f} (+{f1_diff:.4f}), precision {A['precision']:.4f} → "
            f"{B['precision']:.4f} (+{B['precision']-A['precision']:.4f}). "
            f"Recall changed {A['recall']:.4f} → {B['recall']:.4f}: champion over-targeted low-intent users "
            f"(many false positives); the precision/revenue gain outweighs this trade-off."
        )
        reasons.append(
            f"Business impact: net revenue {A['business']['net_revenue_total']:.0f} → "
            f"{B['business']['net_revenue_total']:.0f} ({B['business']['revenue_per_user']:+.2f} per user), "
            f"targeted conversion rate {A['business']['targeted_conversion_rate']:.2%} → "
            f"{B['business']['targeted_conversion_rate']:.2%}."
        )
        reasons.append("Random split sanity check passed: overall conversion rates between groups are not significantly different.")
    else:
        failed = [k for k, v in checks.items() if not v]
        reasons.append("Challenger B did NOT meet all promotion criteria; keep Production model A.")
        reasons.append(f"Failed checks: {failed}")

    report: dict[str, Any] = {
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "traffic": {
            "total_requests": int(len(req)),
            "unique_users": int(req["user_id"].nunique()),
            "requests_with_feedback": int(len(labeled)),
            "feedback_coverage": round(float(len(labeled) / len(req)), 4) if len(req) else 0.0,
            "groups": {
                "A": {"requests": int(len(req[req["group"] == "A"])), "labeled": int(A["n_feedback"])},
                "B": {"requests": int(len(req[req["group"] == "B"])), "labeled": int(B["n_feedback"])},
            },
            "traffic_split_b_config_history": sorted(req["traffic_split_b"].astype(float).unique().tolist()),
        },
        "version_map": version_map,
        "groups": {
            g: {k: v for k, v in m.items() if k != "_arrays"} for g, m in groups.items()
        },
        "differences_b_minus_a": {
            "accuracy": round(accuracy_diff, 6),
            "accuracy_bootstrap_ci95": [round(acc_diff_ci[0], 6), round(acc_diff_ci[1], 6)],
            "f1": round(f1_diff, 6),
            "f1_relative_pct": round(f1_diff / max(A["f1"], 1e-9) * 100, 2),
            "precision": round(B["precision"] - A["precision"], 6),
            "recall": round(B["recall"] - A["recall"], 6),
            "roc_auc": round(B["roc_auc"] - A["roc_auc"], 6),
            "net_revenue": round(B["business"]["net_revenue_total"] - A["business"]["net_revenue_total"], 4),
            "revenue_per_user": round(B["business"]["revenue_per_user"] - A["business"]["revenue_per_user"], 6),
        },
        "statistical_tests": {
            "alpha": pre_alpha,
            "accuracy_chi_square_correctness": correctness_chi2,
            "conversion_rate_sanity_chi_square": conversions_chi2,
            "targeted_conversion_chi_square": targeted_chi2,
            "revenue_per_user_welch_t_test": revenue_ttest,
            "bootstrap_accuracy_diff_ci95": [round(acc_diff_ci[0], 6), round(acc_diff_ci[1], 6)],
        },
        "checks": checks,
        "decision": {
            "winner": "B" if promote else ("A" if B["accuracy"] < A["accuracy"] and correctness_chi2["significant"] else "inconclusive"),
            "promote_to_production": promote,
            "promotion_criteria": (
                f"B accuracy > A accuracy AND chi-square p < {pre_alpha} AND B F1 better, "
                "precision/net revenue/revenue per user not worse, traffic balance OK"
            ),
            "reasons": reasons,
        },
        "config": {
            "revenue_per_conversion": settings.revenue_per_conversion,
            "offer_discount_cost": settings.offer_discount_cost,
            "significance_alpha": pre_alpha,
        },
    }

    # Attach actual model versions to groups for report readability.
    for g in ["A", "B"]:
        report["groups"][g]["model_version"] = version_map[g]["model_version"]
        report["groups"][g]["model_stage"] = version_map[g]["model_stage"]
        report["groups"][g]["model_name"] = version_map[g]["model_name"]

    if save_artifacts:
        figures = _plot_ab_charts(report, groups, figures_dir)
        labeled_out = labeled.drop(columns=["_arrays"], errors="ignore")
        labeled_out.to_csv(reports_dir / "ab_requests_enriched.csv", index=False)
        (reports_dir / "ab_report.json").write_text(
            json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8"
        )
        markdown = render_markdown_report(report)
        (reports_dir / "ab_report.md").write_text(markdown, encoding="utf-8")
        html = render_html_report(report, figures)
        (reports_dir / "ab_report.html").write_text(html, encoding="utf-8")
        report["artifacts"] = {
            "report_json": str(reports_dir / "ab_report.json"),
            "report_md": str(reports_dir / "ab_report.md"),
            "report_html": str(reports_dir / "ab_report.html"),
            "enriched_csv": str(reports_dir / "ab_requests_enriched.csv"),
            "figures": [str(p) for p in figures.values()],
        }

    return report


def _plot_ab_charts(report: dict[str, Any], groups: dict[str, Any], figures_dir: Path) -> dict[str, Path]:
    figures_dir.mkdir(parents=True, exist_ok=True)
    A, B = groups["A"], groups["B"]
    saved: dict[str, Path] = {}
    colors = {"A": "#1f77b4", "B": "#ff7f0e"}

    # 1) ML metric comparison
    metric_names = ["accuracy", "precision", "recall", "f1", "roc_auc"]
    x = np.arange(len(metric_names))
    width = 0.36
    fig, ax = plt.subplots(figsize=(9.5, 5.2), dpi=140)
    vals_a = [A[m] for m in metric_names]
    vals_b = [B[m] for m in metric_names]
    bars_a = ax.bar(x - width / 2, vals_a, width, label=f"A: Production v{report['version_map']['A']['model_version']}", color=colors["A"])
    bars_b = ax.bar(x + width / 2, vals_b, width, label=f"B: Staging v{report['version_map']['B']['model_version']}", color=colors["B"])
    for bars in (bars_a, bars_b):
        for bar in bars:
            ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.01, f"{bar.get_height():.3f}", ha="center", fontsize=8)
    ax.set_xticks(x, [m.upper() for m in metric_names])
    ax.set_ylim(0, 1.08)
    ax.set_ylabel("Score")
    ax.set_title("A/B test — ML metrics comparison (champion vs challenger)")
    ax.legend(loc="lower right")
    ax.grid(axis="y", alpha=0.25)
    fig.tight_layout()
    p = figures_dir / "ab_metrics.png"
    fig.savefig(p)
    plt.close(fig)
    saved["metrics"] = p

    # 2) Confusion matrices
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.3), dpi=140)
    for ax, g in zip(axes, ["A", "B"]):
        cm = groups[g]["confusion_matrix"]
        mat = np.array([[cm["tn"], cm["fp"]], [cm["fn"], cm["tp"]]])
        im = ax.imshow(mat, cmap="Blues")
        for i in range(2):
            for j in range(2):
                ax.text(j, i, str(mat[i, j]), ha="center", va="center", fontsize=13,
                        color="white" if mat[i, j] > mat.max() / 2 else "black")
        ax.set_xticks([0, 1], ["pred 0", "pred 1"])
        ax.set_yticks([0, 1], ["actual 0", "actual 1"])
        ax.set_title(
            f"{g}: v{report['version_map'][g]['model_version']} ({report['version_map'][g]['model_stage']})\n"
            f"acc={groups[g]['accuracy']:.3f}, F1={groups[g]['f1']:.3f}"
        )
    fig.suptitle("Confusion matrices on A/B feedback")
    fig.tight_layout()
    p = figures_dir / "ab_confusion_matrices.png"
    fig.savefig(p)
    plt.close(fig)
    saved["confusion"] = p

    # 3) ROC curves
    fig, ax = plt.subplots(figsize=(7.2, 5.6), dpi=140)
    for g in ["A", "B"]:
        arr = groups[g]["_arrays"]
        fpr, tpr, _ = roc_curve(arr["y_true"], arr["y_prob"])
        ax.plot(fpr, tpr, linewidth=2.2, color=colors[g],
                label=f"{g} v{report['version_map'][g]['model_version']} (AUC={groups[g]['roc_auc']:.3f})")
    ax.plot([0, 1], [0, 1], "k--", alpha=0.4)
    ax.set_xlabel("False Positive Rate")
    ax.set_ylabel("True Positive Rate")
    ax.set_title("ROC curves: champion A vs challenger B")
    ax.legend(loc="lower right")
    ax.grid(alpha=0.25)
    fig.tight_layout()
    p = figures_dir / "ab_roc_curves.png"
    fig.savefig(p)
    plt.close(fig)
    saved["roc"] = p

    # 4) Accuracy with Wilson 95% CI
    fig, ax = plt.subplots(figsize=(6.4, 4.8), dpi=140)
    for i, g in enumerate(["A", "B"]):
        acc = groups[g]["accuracy"]
        lo, hi = groups[g]["accuracy_ci95"]
        err = [[acc - lo], [hi - acc]]
        ax.bar(i, acc, width=0.5, color=colors[g], yerr=err, capsize=8)
        ax.text(i, acc + 0.02, f"{acc:.4f}\n[{lo:.3f}, {hi:.3f}]", ha="center", fontsize=9)
    ax.set_xticks([0, 1], [f"A: v{report['version_map']['A']['model_version']} Production",
                            f"B: v{report['version_map']['B']['model_version']} Staging"])
    ax.set_ylim(0, 1)
    ax.set_ylabel("Accuracy")
    pval = report["statistical_tests"]["accuracy_chi_square_correctness"]["p_value"]
    ax.set_title(f"Accuracy with 95% Wilson CI\nchi-square p = {pval:.3g} (α={report['statistical_tests']['alpha']})")
    ax.grid(axis="y", alpha=0.25)
    fig.tight_layout()
    p = figures_dir / "ab_accuracy_ci.png"
    fig.savefig(p)
    plt.close(fig)
    saved["accuracy_ci"] = p

    # 5) Business metrics
    fig, axes = plt.subplots(1, 3, figsize=(13.5, 4.3), dpi=140)
    biz_specs = [
        ("targeted_conversion_rate", "Targeted conversion rate", "{:.3f}"),
        ("net_revenue_total", "Net revenue (total)", "{:.0f}"),
        ("revenue_per_user", "Revenue per user", "{:.2f}"),
    ]
    for ax, (key, title, fmt) in zip(axes, biz_specs):
        va = A["business"][key]
        vb = B["business"][key]
        bars = ax.bar(["A (Prod)", "B (Staging)"], [va, vb], color=[colors["A"], colors["B"]], width=0.55)
        for bar, val in zip(bars, [va, vb]):
            ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height(), fmt.format(val),
                    ha="center", va="bottom", fontsize=10)
        ax.set_title(title)
        ax.grid(axis="y", alpha=0.25)
        ax.margins(y=0.18)
    fig.suptitle("Business metrics: conversion rate & revenue impact")
    fig.tight_layout()
    p = figures_dir / "ab_business_metrics.png"
    fig.savefig(p)
    plt.close(fig)
    saved["business"] = p

    return saved


def _fmt_p(p: float | None) -> str:
    if p is None:
        return "n/a"
    return f"{p:.4g}" if p >= 1e-4 else f"{p:.2e}"


def render_markdown_report(report: dict[str, Any]) -> str:
    A, B = report["groups"]["A"], report["groups"]["B"]
    tests = report["statistical_tests"]
    vm = report["version_map"]
    d = report["differences_b_minus_a"]
    lines: list[str] = []
    lines.append("# Отчёт по A/B тестированию моделей")
    lines.append("")
    lines.append(f"Дата анализа (UTC): {report['timestamp']}")
    lines.append("")
    lines.append("## 1. Конфигурация эксперимента")
    lines.append("")
    lines.append(f"- Всего запросов: **{report['traffic']['total_requests']}**, уникальных пользователей: **{report['traffic']['unique_users']}**")
    lines.append(f"- Запросов с ground-truth feedback: **{report['traffic']['requests_with_feedback']}** ({report['traffic']['feedback_coverage']:.1%})")
    lines.append(f"- Группа A (champion, Production): **v{vm['A']['model_version']}**, запросов {report['traffic']['groups']['A']['requests']}, с метками {report['traffic']['groups']['A']['labeled']}")
    lines.append(f"- Группа B (challenger, Staging): **v{vm['B']['model_version']}**, запросов {report['traffic']['groups']['B']['requests']}, с метками {report['traffic']['groups']['B']['labeled']}")
    lines.append(f"- Маршрутизация: sticky hash(user_id + salt); доли трафика B, встречавшиеся в логах: {report['traffic']['traffic_split_b_config_history']}")
    lines.append(f"- Экономика: выручка с конверсии {report['config']['revenue_per_conversion']}, стоимость оффера {report['config']['offer_discount_cost']}")
    lines.append("")
    lines.append("## 2. ML-метрики")
    lines.append("")
    lines.append("| Метрика | A (Production) | B (Staging) | Δ (B − A) |")
    lines.append("|---|---:|---:|---:|")
    for key, label in [
        ("accuracy", "Accuracy"),
        ("precision", "Precision"),
        ("recall", "Recall"),
        ("f1", "F1-score"),
        ("roc_auc", "ROC-AUC"),
        ("log_loss", "Log loss"),
    ]:
        lines.append(f"| {label} | {A[key]:.4f} | {B[key]:.4f} | {d.get(key, round(B[key]-A[key], 4)):+.4f} |" if key in d else f"| {label} | {A[key]:.4f} | {B[key]:.4f} | {B[key]-A[key]:+.4f} |")
    lines.append("")
    lines.append(f"- Accuracy 95% Wilson CI: A [{A['accuracy_ci95'][0]:.4f}; {A['accuracy_ci95'][1]:.4f}], B [{B['accuracy_ci95'][0]:.4f}; {B['accuracy_ci95'][1]:.4f}]")
    lines.append(f"- Разница accuracy (B − A): **{d['accuracy']:+.4f}**, bootstrap 95% CI **[{d['accuracy_bootstrap_ci95'][0]:+.4f}; {d['accuracy_bootstrap_ci95'][1]:+.4f}]**")
    lines.append(f"- Average latency: A {A['avg_latency_ms']:.2f} ms, B {B['avg_latency_ms']:.2f} ms")
    lines.append("")
    lines.append("### Confusion matrices")
    lines.append("")
    lines.append("| Группа | TN | FP | FN | TP |")
    lines.append("|---|---:|---:|---:|---:|")
    for g in ["A", "B"]:
        cm = report["groups"][g]["confusion_matrix"]
        lines.append(f"| {g} | {cm['tn']} | {cm['fp']} | {cm['fn']} | {cm['tp']} |")
    lines.append("")
    lines.append("## 3. Статистическая значимость")
    lines.append("")
    c2 = tests["accuracy_chi_square_correctness"]
    lines.append(f"- **Chi-square (correctness A vs B)**: χ² = {c2['chi2']}, p-value = **{_fmt_p(c2['p_value'])}**, significant = **{c2['significant']}** (α = {tests['alpha']})")
    lines.append(f"  - Таблица: A [correct={A['correct']}, wrong={A['incorrect']}], B [correct={B['correct']}, wrong={B['incorrect']}]")
    cv = tests["conversion_rate_sanity_chi_square"]
    lines.append(f"- **Chi-square (sanity: overall conversion rate)**: χ² = {cv['chi2']}, p-value = **{_fmt_p(cv['p_value'])}**, significant = {cv['significant']} (ожидаемо не значимо — трафик разделён случайно)")
    tc = tests["targeted_conversion_chi_square"]
    lines.append(f"- **Chi-square (targeted conversion among predicted positives)**: χ² = {tc['chi2']}, p-value = **{_fmt_p(tc['p_value'])}**, significant = {tc['significant']}")
    tt = tests["revenue_per_user_welch_t_test"]
    lines.append(f"- **Welch t-test (revenue per user)**: t = {tt['t_stat']}, p-value = **{_fmt_p(tt['p_value'])}**, significant = {tt['significant']}; mean A = {tt['mean_a']}, mean B = {tt['mean_b']}, diff = {tt['mean_diff_b_minus_a']:+.4f}")
    lines.append("")
    lines.append("## 4. Бизнес-метрики")
    lines.append("")
    lines.append("| Метрика | A | B | Δ (B − A) |")
    lines.append("|---|---:|---:|---:|")
    lines.append(f"| Conversion rate (факт. конверсия в группе) | {A['business']['conversion_rate']:.4f} | {B['business']['conversion_rate']:.4f} | {B['business']['conversion_rate'] - A['business']['conversion_rate']:+.4f} |")
    lines.append(f"| Targeted conversion rate (конверсия среди получивших оффер) | {A['business']['targeted_conversion_rate']:.4f} | {B['business']['targeted_conversion_rate']:.4f} | {B['business']['targeted_conversion_rate'] - A['business']['targeted_conversion_rate']:+.4f} |")
    lines.append(f"| Captured conversions | {A['business']['captured_conversions']} | {B['business']['captured_conversions']} | {B['business']['captured_conversions'] - A['business']['captured_conversions']:+d} |")
    lines.append(f"| Offer cost total | {A['business']['offer_cost_total']:.1f} | {B['business']['offer_cost_total']:.1f} | {B['business']['offer_cost_total'] - A['business']['offer_cost_total']:+.1f} |")
    lines.append(f"| Net revenue total | {A['business']['net_revenue_total']:.1f} | {B['business']['net_revenue_total']:.1f} | {B['business']['net_revenue_total'] - A['business']['net_revenue_total']:+.1f} |")
    lines.append(f"| Revenue per user | {A['business']['revenue_per_user']:.3f} | {B['business']['revenue_per_user']:.3f} | {B['business']['revenue_per_user'] - A['business']['revenue_per_user']:+.3f} |")
    lines.append(f"| User engagement (avg usage_hours) | {A['business']['user_engagement_usage_hours']:.2f} | {B['business']['user_engagement_usage_hours']:.2f} | {B['business']['user_engagement_usage_hours'] - A['business']['user_engagement_usage_hours']:+.2f} |")
    lines.append("")
    lines.append("## 5. Вывод и решение")
    lines.append("")
    lines.append(f"- **Winner:** `{report['decision']['winner']}`")
    lines.append(f"- **Promote challenger B to Production:** `{report['decision']['promote_to_production']}`")
    lines.append(f"- Критерий: {report['decision']['promotion_criteria']}")
    lines.append("")
    for reason in report["decision"]["reasons"]:
        lines.append(f"- {reason}")
    lines.append("")
    lines.append("### Проверки (checks)")
    lines.append("")
    for key, ok in report["checks"].items():
        lines.append(f"- [{'x' if ok else ' '}] `{key}`")
    lines.append("")
    if report["decision"]["promote_to_production"]:
        lines.append(
            f"**Решение:** новая модель v{vm['B']['model_version']} может быть переведена из Staging в Production, "
            f"старая Production-версия v{vm['A']['model_version']} переводится в Archived. "
            "Перевод выполняется скриптом `scripts/promote_model.py` (python-API MLflow Registry)."
        )
    else:
        lines.append("**Решение:** новая модель не переводится в Production; оставляем текущую Production-версию.")
    lines.append("")
    return "\n".join(lines)


def _img_data_uri(path: Path) -> str:
    data = base64.b64encode(path.read_bytes()).decode("ascii")
    return f"data:image/png;base64,{data}"


def render_html_report(report: dict[str, Any], figures: dict[str, Path] | None = None) -> str:
    """Styled standalone HTML dashboard — also used for screenshots in the deck."""
    A, B = report["groups"]["A"], report["groups"]["B"]
    tests = report["statistical_tests"]
    vm = report["version_map"]
    d = report["differences_b_minus_a"]
    figures = figures or {}
    decision = report["decision"]
    accent = "#16a34a" if decision["promote_to_production"] else "#dc2626"

    def metric_rows():
        rows = []
        for key, label in [
            ("accuracy", "Accuracy"),
            ("precision", "Precision"),
            ("recall", "Recall"),
            ("f1", "F1-score"),
            ("roc_auc", "ROC-AUC"),
            ("log_loss", "Log loss"),
        ]:
            diff = B[key] - A[key]
            cls = "pos" if diff > 0 else ("neg" if diff < 0 else "")
            if key == "log_loss":
                cls = "pos" if diff < 0 else "neg"
            rows.append(
                f"<tr><td>{label}</td><td>{A[key]:.4f}</td><td>{B[key]:.4f}</td>"
                f"<td class='{cls}'>{diff:+.4f}</td></tr>"
            )
        return "\n".join(rows)

    def biz_rows():
        specs = [
            ("conversion_rate", "Conversion rate", "{:.4f}"),
            ("targeted_conversion_rate", "Targeted conversion rate", "{:.4f}"),
            ("captured_conversions", "Captured conversions", "{:d}"),
            ("offer_cost_total", "Offer cost total", "{:.1f}"),
            ("net_revenue_total", "Net revenue total", "{:.1f}"),
            ("revenue_per_user", "Revenue per user", "{:.3f}"),
            ("user_engagement_usage_hours", "Avg usage hours (engagement)", "{:.2f}"),
        ]
        rows = []
        for key, label, fmt in specs:
            va, vb = A["business"][key], B["business"][key]
            diff = vb - va
            cls = "pos" if diff > 0 else ("neg" if diff < 0 else "")
            if key == "offer_cost_total":
                cls = ""
            rows.append(f"<tr><td>{label}</td><td>{fmt.format(va)}</td><td>{fmt.format(vb)}</td><td class='{cls}'>{diff:+.4f}</td></tr>")
        return "\n".join(rows)

    c2 = tests["accuracy_chi_square_correctness"]
    tt = tests["revenue_per_user_welch_t_test"]
    cv = tests["conversion_rate_sanity_chi_square"]
    tc = tests["targeted_conversion_chi_square"]

    def fig_block(key: str, caption: str) -> str:
        if key not in figures or not Path(figures[key]).exists():
            return ""
        return (
            f"<div class='fig'><img src='{_img_data_uri(Path(figures[key]))}' alt='{caption}'/>"
            f"<div class='caption'>{caption}</div></div>"
        )

    reasons_html = "".join(f"<li>{r}</li>" for r in decision["reasons"])
    checks_html = "".join(
        f"<span class='badge {'ok' if ok else 'fail'}'>{'✓' if ok else '✗'} {k}</span>"
        for k, ok in report["checks"].items()
    )
    return f"""<!doctype html>
<html lang="ru"><head><meta charset="utf-8">
<title>A/B Test Report</title>
<style>
  body {{ font-family: 'Segoe UI', Arial, sans-serif; margin: 0; background:#f3f6fb; color:#0f172a; }}
  .wrap {{ max-width: 1180px; margin: 0 auto; padding: 28px 32px 48px; }}
  h1 {{ margin: 0 0 4px; font-size: 28px; }}
  .sub {{ color:#64748b; margin-bottom: 18px; }}
  .grid {{ display:grid; grid-template-columns: 1fr 1fr; gap: 18px; }}
  .card {{ background:#fff; border-radius:12px; padding:18px 20px; box-shadow:0 1px 3px rgba(15,23,42,.08); }}
  .kpi {{ display:flex; gap:14px; flex-wrap:wrap; margin-bottom:18px; }}
  .kpi .box {{ background:#fff; border-radius:12px; padding:14px 18px; min-width:190px; box-shadow:0 1px 3px rgba(15,23,42,.08); }}
  .kpi .label {{ color:#64748b; font-size:12px; text-transform:uppercase; letter-spacing:.05em; }}
  .kpi .value {{ font-size:23px; font-weight:700; margin-top:4px; }}
  table {{ border-collapse:collapse; width:100%; font-size:14px; }}
  th, td {{ padding:8px 10px; border-bottom:1px solid #e2e8f0; text-align:right; }}
  th:first-child, td:first-child {{ text-align:left; }}
  th {{ color:#475569; font-weight:600; font-size:12px; text-transform:uppercase; }}
  .pos {{ color:#16a34a; font-weight:600; }} .neg {{ color:#dc2626; font-weight:600; }}
  .decision {{ border-left:8px solid {accent}; }}
  .decision h2 {{ margin-top:0; }}
  .badge {{ display:inline-block; margin:3px 4px 3px 0; padding:4px 9px; border-radius:999px; font-size:12px; }}
  .badge.ok {{ background:#dcfce7; color:#166534; }} .badge.fail {{ background:#fee2e2; color:#991b1b; }}
  .fig img {{ width:100%; border-radius:8px; border:1px solid #e2e8f0; }}
  .caption {{ color:#64748b; font-size:13px; margin-top:6px; }}
  .pill {{ display:inline-block; padding:4px 10px; border-radius:999px; background:#e0e7ff; color:#3730a3; font-weight:600; font-size:12px; margin-right:6px; }}
  ul {{ margin:8px 0 0 18px; padding:0; }} li {{ margin:5px 0; }}
</style></head><body><div class="wrap">
<h1>Отчёт по A/B тестированию: Champion A vs Challenger B</h1>
<div class="sub">Автоматическое переобучение · PyCaret AutoML · MLflow Registry · Flask router · {report['timestamp']}</div>
<div class="kpi">
  <div class="box"><div class="label">Group A · Production</div><div class="value">v{vm['A']['model_version']}</div><div>{report['traffic']['groups']['A']['labeled']} labeled requests</div></div>
  <div class="box"><div class="label">Group B · Staging</div><div class="value">v{vm['B']['model_version']}</div><div>{report['traffic']['groups']['B']['labeled']} labeled requests</div></div>
  <div class="box"><div class="label">Accuracy uplift (B−A)</div><div class="value" style="color:{accent}">{d['accuracy']:+.4f}</div><div>95% CI [{d['accuracy_bootstrap_ci95'][0]:+.4f}; {d['accuracy_bootstrap_ci95'][1]:+.4f}]</div></div>
  <div class="box"><div class="label">Chi-square p-value</div><div class="value">{_fmt_p(c2['p_value'])}</div><div>α = {tests['alpha']} · significant = {c2['significant']}</div></div>
  <div class="box"><div class="label">Total traffic</div><div class="value">{report['traffic']['total_requests']}</div><div>{report['traffic']['requests_with_feedback']} with feedback ({report['traffic']['feedback_coverage']:.1%})</div></div>
</div>
<div class="card decision">
  <h2>Решение: <span style="color:{accent}">{'PROMOTE B → PRODUCTION' if decision['promote_to_production'] else 'KEEP A IN PRODUCTION'}</span></h2>
  <p><span class="pill">winner = {decision['winner']}</span><span class="pill">promote_to_production = {str(decision['promote_to_production']).lower()}</span></p>
  <ul>{reasons_html}</ul>
  <div style="margin-top:10px">{checks_html}</div>
</div>
<div class="grid" style="margin-top:18px">
  <div class="card"><h3>ML metrics</h3><table><tr><th>Metric</th><th>A v{vm['A']['model_version']}</th><th>B v{vm['B']['model_version']}</th><th>Δ</th></tr>{metric_rows()}</table></div>
  <div class="card"><h3>Statistical tests</h3>
    <table>
      <tr><th>Test</th><th>Statistic</th><th>p-value</th><th>Significant</th></tr>
      <tr><td>Chi-square: correctness A/B</td><td>{c2['chi2']}</td><td>{_fmt_p(c2['p_value'])}</td><td>{c2['significant']}</td></tr>
      <tr><td>Chi-square: overall conversion (sanity)</td><td>{cv['chi2']}</td><td>{_fmt_p(cv['p_value'])}</td><td>{cv['significant']}</td></tr>
      <tr><td>Chi-square: targeted conversion</td><td>{tc['chi2']}</td><td>{_fmt_p(tc['p_value'])}</td><td>{tc['significant']}</td></tr>
      <tr><td>Welch t-test: revenue/user</td><td>{tt['t_stat']}</td><td>{_fmt_p(tt['p_value'])}</td><td>{tt['significant']}</td></tr>
    </table>
    <p style="color:#64748b;font-size:13px;margin-top:10px">Accuracy 95% Wilson CI: A [{A['accuracy_ci95'][0]:.4f}; {A['accuracy_ci95'][1]:.4f}], B [{B['accuracy_ci95'][0]:.4f}; {B['accuracy_ci95'][1]:.4f}]</p>
  </div>
</div>
<div class="card" style="margin-top:18px"><h3>Business metrics</h3><table><tr><th>Metric</th><th>A</th><th>B</th><th>Δ</th></tr>{biz_rows()}</table></div>
<div class="card" style="margin-top:18px">{fig_block('metrics', 'ML metrics comparison')}</div>
<div class="grid" style="margin-top:18px">
  <div class="card">{fig_block('accuracy_ci', 'Accuracy with 95% Wilson CI and chi-square p-value')}</div>
  <div class="card">{fig_block('roc', 'ROC curves')}</div>
</div>
<div class="grid" style="margin-top:18px">
  <div class="card">{fig_block('confusion', 'Confusion matrices')}</div>
  <div class="card">{fig_block('business', 'Business metrics')}</div>
</div>
</div></body></html>"""


def print_summary(report: dict[str, Any]) -> None:
    A, B = report["groups"]["A"], report["groups"]["B"]
    tests = report["statistical_tests"]
    print("=" * 78)
    print("A/B TEST ANALYSIS SUMMARY")
    print(
        f"traffic: {report['traffic']['total_requests']} requests, "
        f"{report['traffic']['requests_with_feedback']} labeled "
        f"({report['traffic']['feedback_coverage']:.1%})"
    )
    print(f"model A: v{report['version_map']['A']['model_version']} ({report['version_map']['A']['model_stage']})")
    print(f"model B: v{report['version_map']['B']['model_version']} ({report['version_map']['B']['model_stage']})")
    print("-" * 78)
    print(f"{'metric':<16}{'A':>12}{'B':>12}{'diff':>12}")
    for m in ["accuracy", "precision", "recall", "f1", "roc_auc"]:
        print(f"{m:<16}{A[m]:>12.4f}{B[m]:>12.4f}{B[m]-A[m]:>+12.4f}")
    print("-" * 78)
    c2 = tests["accuracy_chi_square_correctness"]
    tt = tests["revenue_per_user_welch_t_test"]
    print(f"chi-square correctness: chi2={c2['chi2']} p={c2['p_value']:.4g} significant={c2['significant']}")
    print(f"welch t-test revenue/user: t={tt['t_stat']} p={tt['p_value']:.4g} significant={tt['significant']}")
    print(f"accuracy diff (B-A): {report['differences_b_minus_a']['accuracy']:+.4f} CI95={report['differences_b_minus_a']['accuracy_bootstrap_ci95']}")
    print(
        f"business net revenue: A={A['business']['net_revenue_total']:.1f} B={B['business']['net_revenue_total']:.1f} "
        f"| revenue/user: A={A['business']['revenue_per_user']:.3f} B={B['business']['revenue_per_user']:.3f}"
    )
    print("-" * 78)
    print(f"DECISION: winner={report['decision']['winner']} promote_to_production={report['decision']['promote_to_production']}")
    for r in report["decision"]["reasons"]:
        safe = (
            r.replace("→", "->")
            .replace("Δ", "delta")
            .replace("χ²", "chi2")
            .replace("α", "alpha")
            .replace("−", "-")
        )
        print(f"  - {safe}")
    print("=" * 78)


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    rep = analyze_logs()
    print_summary(rep)
