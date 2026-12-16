"""Generate the architecture diagram used in README / presentation."""
from __future__ import annotations

import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.config import FIGURES_DIR  # noqa: E402

NAVY = "#0f172a"
BLUE = "#2563eb"
LIGHT_BLUE = "#dbeafe"
GREEN = "#16a34a"
LIGHT_GREEN = "#dcfce7"
ORANGE = "#ea580c"
LIGHT_ORANGE = "#ffedd5"
PURPLE = "#7c3aed"
LIGHT_PURPLE = "#ede9fe"
GRAY = "#64748b"
LIGHT_GRAY = "#f1f5f9"


def box(ax, x, y, w, h, title, subtitle="", fc=LIGHT_BLUE, ec=BLUE, title_size=10.5, sub_size=8.3):
    patch = FancyBboxPatch(
        (x, y), w, h, boxstyle="round,pad=0.010,rounding_size=0.018",
        linewidth=1.4, edgecolor=ec, facecolor=fc, zorder=2,
    )
    ax.add_patch(patch)
    if subtitle:
        ax.text(x + w / 2, y + h * 0.66, title, ha="center", va="center", fontsize=title_size,
                fontweight="bold", color=NAVY, zorder=3)
        ax.text(x + w / 2, y + h * 0.29, subtitle, ha="center", va="center", fontsize=sub_size,
                color="#334155", zorder=3, linespacing=1.25)
    else:
        ax.text(x + w / 2, y + h / 2, title, ha="center", va="center", fontsize=title_size,
                fontweight="bold", color=NAVY, zorder=3)


def arrow(ax, p1, p2, color=GRAY, label=None, style="-|>", rad=0.0, lw=1.6, label_offset=(0, 0.012),
          label_size=7.8):
    arr = FancyArrowPatch(
        p1, p2, arrowstyle=style, mutation_scale=13, linewidth=lw, color=color,
        connectionstyle=f"arc3,rad={rad}", zorder=1,
    )
    ax.add_patch(arr)
    if label:
        mx, my = (p1[0] + p2[0]) / 2 + label_offset[0], (p1[1] + p2[1]) / 2 + label_offset[1]
        ax.text(mx, my, label, ha="center", va="center", fontsize=label_size, color=color,
                fontweight="bold", zorder=5,
                bbox=dict(boxstyle="round,pad=0.15", fc="white", ec="none", alpha=0.85))


def draw(out_path: Path) -> Path:
    fig, ax = plt.subplots(figsize=(16, 9), dpi=120)
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")
    fig.patch.set_facecolor("white")

    ax.text(0.5, 0.965, "ML-процесс: мониторинг дрейфа → AutoML → MLflow Registry → A/B тест → Production",
            ha="center", va="center", fontsize=16.5, fontweight="bold", color=NAVY)

    # Data
    box(ax, 0.02, 0.715, 0.155, 0.145, "Данные", "reference_train.csv\ncurrent_batch.csv\ncurrent_batch_stable.csv",
        fc=LIGHT_GRAY, ec=GRAY, title_size=10.5, sub_size=7.8)

    # Airflow DAG band
    add_patch = FancyBboxPatch((0.02, 0.49), 0.96, 0.365, boxstyle="round,pad=0.012,rounding_size=0.02",
                               linewidth=1.2, edgecolor="#93c5fd", facecolor="#f8fbff", linestyle="--", zorder=0)
    ax.add_patch(add_patch)
    ax.text(0.215, 0.835, "Apache Airflow DAG  retraining_pipeline  (@daily / manual trigger)", fontsize=10.0,
            fontweight="bold", color=BLUE)

    y_task, h_task = 0.665, 0.115
    box(ax, 0.20, y_task, 0.13, h_task, "wait_for_current_data", "FileSensor", fc=LIGHT_BLUE, ec=BLUE, title_size=8.6, sub_size=7.6)
    box(ax, 0.36, y_task, 0.13, h_task, "detect_drift", "PSI + KS\nreports/drift_report.json", fc=LIGHT_BLUE, ec=BLUE, title_size=9.0, sub_size=7.4)
    box(ax, 0.52, y_task, 0.085, h_task, "branch_on_drift", "PSI > 0.2?", fc=LIGHT_ORANGE, ec=ORANGE, title_size=8.0, sub_size=7.4)
    box(ax, 0.64, y_task, 0.145, h_task, "retrain_automl", "PyCaret setup →\ncompare_models → save", fc=LIGHT_PURPLE, ec=PURPLE, title_size=9.0, sub_size=7.2)
    box(ax, 0.815, y_task, 0.155, h_task, "validate_candidate", "gates + champion compare\n→ Staging", fc=LIGHT_GREEN, ec=GREEN, title_size=8.8, sub_size=7.2)
    box(ax, 0.815, 0.515, 0.155, 0.085, "notify_staging_ready", "webhook / notification\n→ запуск A/B", fc=LIGHT_GREEN, ec=GREEN, title_size=8.4, sub_size=7.2)
    box(ax, 0.175, 0.515, 0.19, 0.085, "skip_retraining_no_drift", "no drift → no retraining", fc=LIGHT_GRAY, ec=GRAY, title_size=8.2, sub_size=7.2)

    # arrows inside DAG
    arrow(ax, (0.175, 0.785), (0.20, 0.735), color=GRAY)
    arrow(ax, (0.33, y_task + h_task / 2), (0.36, y_task + h_task / 2))
    arrow(ax, (0.49, y_task + h_task / 2), (0.52, y_task + h_task / 2))
    arrow(ax, (0.605, y_task + h_task / 2), (0.64, y_task + h_task / 2), color=GREEN, label="yes", label_offset=(0, 0.03))
    arrow(ax, (0.5625, y_task), (0.36, 0.60), color=GRAY, label="no", label_offset=(0.015, 0.025))
    arrow(ax, (0.785, y_task + h_task / 2), (0.815, y_task + h_task / 2))
    arrow(ax, (0.8925, y_task), (0.8925, 0.60), color=GREEN)

    # MLflow band
    band = FancyBboxPatch((0.02, 0.265), 0.44, 0.195, boxstyle="round,pad=0.012,rounding_size=0.02",
                          linewidth=1.2, edgecolor="#c4b5fd", facecolor="#faf5ff", zorder=0)
    ax.add_patch(band)
    box(ax, 0.04, 0.292, 0.40, 0.142, "MLflow Tracking + Model Registry",
        "Experiment: PyCaret runs + deployment runs (holdout, model artifact)\n"
        "Model: conversion_churn_model\nv1 Production → v2 Staging → v2 Production / v1 Archived",
        fc=LIGHT_PURPLE, ec=PURPLE, title_size=10.0, sub_size=7.4)
    arrow(ax, (0.69, y_task), (0.34, 0.432), color=PURPLE, style="<|-|>", lw=1.8)

    # Flask / A/B band
    box(ax, 0.52, 0.285, 0.46, 0.165, "Flask A/B router (app.py, :8000)",
        "sticky routing: hash(user_id+salt) · dynamic split POST /admin/traffic (70/30 ↔ 50/50)\n"
        "/predict → A Production / B Staging · /feedback → ground truth · /admin/reload\n"
        "models:/conversion_churn_model/Production (A) | Staging (B)",
        fc="#e0f2fe", ec="#0284c7", title_size=10.8, sub_size=7.7)
    arrow(ax, (0.46, 0.367), (0.52, 0.367), color=PURPLE, style="<|-|>", lw=1.8)

    # Analysis / promotion row
    box(ax, 0.03, 0.06, 0.20, 0.135, "Логи A/B",
        "logs/ab_requests.csv\nlogs/ab_feedback.csv\nrequest_id · version · features", fc=LIGHT_GRAY, ec=GRAY, title_size=9.8, sub_size=7.6)
    box(ax, 0.26, 0.06, 0.25, 0.135, "A/B анализ (src/ab_analysis.py)",
        "Accuracy / Precision / Recall / F1 / ROC-AUC\nχ² · Welch t-test · bootstrap CI\nconversion · revenue · engagement",
        fc=LIGHT_ORANGE, ec=ORANGE, title_size=9.4, sub_size=7.6)
    box(ax, 0.54, 0.06, 0.19, 0.135, "Решение",
        "p < 0.05 и нет деградации\n→ promote B\nProduction / Archived", fc=LIGHT_GREEN, ec=GREEN, title_size=9.8, sub_size=7.6)
    box(ax, 0.76, 0.06, 0.22, 0.135, "Отчёты и презентация",
        "reports/ab_report.html · .md · .json\nreports/figures/*.png\ndocs/screenshots + PPTX", fc=LIGHT_BLUE, ec=BLUE, title_size=9.8, sub_size=7.6)

    arrow(ax, (0.23, 0.1275), (0.26, 0.1275), color=GRAY)
    arrow(ax, (0.51, 0.1275), (0.54, 0.1275), color=GRAY)
    arrow(ax, (0.73, 0.1275), (0.76, 0.1275), color=GRAY)
    arrow(ax, (0.60, 0.285), (0.21, 0.195), color="#0284c7", lw=1.7)
    arrow(ax, (0.635, 0.195), (0.38, 0.265), color=GREEN, lw=1.7)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    return out_path


if __name__ == "__main__":
    out = draw(FIGURES_DIR / "architecture.png")
    print(f"Architecture diagram saved: {out}")
