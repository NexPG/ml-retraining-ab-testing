"""Build the homework presentation (PPTX) from real pipeline screenshots.

Requires: python-pptx, Pillow. Run:
    python scripts/build_presentation.py
Output: presentation/HW5_retraining_ab_presentation.pptx
"""
from __future__ import annotations

import json
import re
from pathlib import Path

from PIL import Image
from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.shapes import MSO_SHAPE
from pptx.enum.text import MSO_ANCHOR, PP_ALIGN
from pptx.util import Inches, Pt

ROOT = Path(__file__).resolve().parent.parent
SHOTS = ROOT / "docs" / "screenshots"
OUT = ROOT / "presentation" / "HW5_retraining_ab_presentation.pptx"
REPORT = json.loads((ROOT / "reports" / "ab_report.json").read_text(encoding="utf-8"))
META = json.loads((ROOT / "data" / "dataset_meta.json").read_text(encoding="utf-8"))

# ---------- palette ----------
NAVY = RGBColor(15, 23, 42)
SLATE = RGBColor(51, 65, 85)
GRAY = RGBColor(100, 116, 139)
LIGHT_GRAY = RGBColor(148, 163, 184)
WHITE = RGBColor(255, 255, 255)
BG = RGBColor(248, 250, 252)
BORDER = RGBColor(226, 232, 240)
BLUE = RGBColor(37, 99, 235)
PALE_BLUE = RGBColor(239, 246, 255)
ORANGE = RGBColor(234, 88, 12)
PALE_ORANGE = RGBColor(255, 247, 237)
GREEN = RGBColor(22, 163, 74)
PALE_GREEN = RGBColor(240, 253, 244)
PURPLE = RGBColor(124, 58, 237)
PALE_PURPLE = RGBColor(245, 243, 255)
RED = RGBColor(220, 38, 38)
PALE_RED = RGBColor(254, 242, 242)
CYAN = RGBColor(8, 145, 178)

FONT = "Segoe UI"
MONO = "Consolas"

prs = Presentation()
prs.slide_width = Inches(13.333)
prs.slide_height = Inches(7.5)
BLANK = prs.slide_layouts[6]
SLIDE_NO = 0


# ---------- helpers ----------
def _rgb(hex_str: str) -> RGBColor:
    hex_str = hex_str.lstrip("#")
    return RGBColor(int(hex_str[0:2], 16), int(hex_str[2:4], 16), int(hex_str[4:6], 16))


def add_rect(slide, x, y, w, h, fill=None, line=None, rounded=False, radius=0.06, line_width=1.0):
    shape_type = MSO_SHAPE.ROUNDED_RECTANGLE if rounded else MSO_SHAPE.RECTANGLE
    sh = slide.shapes.add_shape(shape_type, Inches(x), Inches(y), Inches(w), Inches(h))
    if rounded:
        try:
            sh.adjustments[0] = radius
        except Exception:
            pass
    if fill is None:
        sh.fill.background()
    else:
        sh.fill.solid()
        sh.fill.fore_color.rgb = fill
    if line is None:
        sh.line.fill.background()
    else:
        sh.line.color.rgb = line
        sh.line.width = Pt(line_width)
    sh.shadow.inherit = False
    return sh


def _add_runs(paragraph, text, size, color, bold=False, font=FONT):
    """Very small inline markup: **bold** and `code`."""
    parts = re.split(r"(\*\*.*?\*\*|`.*?`)", text)
    for part in parts:
        if not part:
            continue
        run = paragraph.add_run()
        if part.startswith("**") and part.endswith("**"):
            run.text = part[2:-2]
            run.font.bold = True
            run.font.name = font
            run.font.size = Pt(size)
            run.font.color.rgb = color
        elif part.startswith("`") and part.endswith("`"):
            run.text = part[1:-1]
            run.font.name = MONO
            run.font.size = Pt(max(8.0, size - 0.8))
            run.font.color.rgb = RGBColor(185, 28, 28)
            run.font.bold = bold
        else:
            run.text = part
            run.font.bold = bold
            run.font.name = font
            run.font.size = Pt(size)
            run.font.color.rgb = color


def add_text(slide, x, y, w, h, text, size=12, bold=False, color=NAVY, align=PP_ALIGN.LEFT,
             anchor=MSO_ANCHOR.TOP, font=FONT, italic=False, margin=0.02, line_spacing=1.0):
    tb = slide.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h))
    tf = tb.text_frame
    tf.word_wrap = True
    tf.margin_left = Inches(margin)
    tf.margin_right = Inches(margin)
    tf.margin_top = Inches(margin)
    tf.margin_bottom = Inches(margin)
    tf.vertical_anchor = anchor
    lines = str(text).split("\n")
    for i, line in enumerate(lines):
        p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        p.alignment = align
        p.line_spacing = line_spacing
        _add_runs(p, line, size, color, bold=bold, font=font)
        if italic:
            for r in p.runs:
                r.font.italic = True
    return tb


def add_bullets(slide, x, y, w, h, items, size=11.0, color=NAVY, bullet_color=BLUE,
                space_after=4, line_spacing=0.98, bullet="•"):
    tb = slide.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h))
    tf = tb.text_frame
    tf.word_wrap = True
    tf.margin_left = Inches(0.03)
    tf.margin_right = Inches(0.03)
    tf.margin_top = Inches(0.02)
    tf.margin_bottom = Inches(0.02)
    for i, item in enumerate(items):
        if isinstance(item, tuple):
            text, level = item
        else:
            text, level = item, 0
        p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        p.line_spacing = line_spacing
        p.space_after = Pt(space_after)
        prefix = (bullet + " ") if level == 0 else "– "
        bullet_run = p.add_run()
        bullet_run.text = ("   " * level) + prefix
        bullet_run.font.size = Pt(size)
        bullet_run.font.name = FONT
        bullet_run.font.color.rgb = bullet_color if level == 0 else GRAY
        bullet_run.font.bold = level == 0
        _add_runs(p, text, size, color)
    return tb


def add_card(slide, x, y, w, h, title=None, items=None, accent=BLUE, fill=WHITE,
             title_size=13, body_size=10.5, body_text=None, text_color=NAVY,
             line=BORDER, top_accent=True, padding=0.16):
    add_rect(slide, x, y, w, h, fill=fill, line=line, rounded=True, radius=0.07)
    if top_accent:
        add_rect(slide, x + 0.02, y + 0.02, w - 0.04, 0.065, fill=accent, line=None, rounded=True, radius=0.5)
    cy = y + 0.16
    if title:
        add_text(slide, x + padding, cy, w - 2 * padding, 0.32, title, size=title_size, bold=True, color=accent)
        cy += 0.36
    if body_text:
        add_text(slide, x + padding, cy, w - 2 * padding, h - (cy - y) - 0.08, body_text, size=body_size, color=text_color)
    if items:
        add_bullets(slide, x + padding, cy, w - 2 * padding, h - (cy - y) - 0.08, items, size=body_size,
                    bullet_color=accent, color=text_color)


def add_screenshot(slide, filename, x, y, w, h, crop=(0.0, 0.0, 0.0, 0.0), card=True, border=BORDER,
                   align_x="center", align_y="center"):
    """Fit screenshot into box preserving aspect ratio (optionally cropping fractions l,t,r,b)."""
    path = SHOTS / filename
    im = Image.open(path)
    iw, ih = im.size
    cl, ct, cr, cb = crop
    eff_w = iw * (1 - cl - cr)
    eff_h = ih * (1 - ct - cb)
    aspect = eff_w / eff_h
    box_aspect = w / h
    if aspect > box_aspect:
        dw = w
        dh = w / aspect
    else:
        dh = h
        dw = h * aspect
    dx = x + (w - dw) / 2 if align_x == "center" else (x if align_x == "left" else x + w - dw)
    dy = y + (h - dh) / 2 if align_y == "center" else (y if align_y == "top" else y + h - dh)
    if card:
        pad = 0.05
        add_rect(slide, dx - pad, dy - pad, dw + 2 * pad, dh + 2 * pad, fill=WHITE, line=border,
                 rounded=True, radius=0.03)
    pic = slide.shapes.add_picture(str(path), Inches(dx), Inches(dy), Inches(dw), Inches(dh))
    if any(crop):
        pic.crop_left = cl
        pic.crop_top = ct
        pic.crop_right = cr
        pic.crop_bottom = cb
    return dx, dy, dw, dh


def new_slide(title, subtitle=None, accent=BLUE):
    global SLIDE_NO
    SLIDE_NO += 1
    slide = prs.slides.add_slide(BLANK)
    add_rect(slide, 0, 0, 13.333, 7.5, fill=BG, line=None)
    add_rect(slide, 0, 0, 13.333, 1.12, fill=WHITE, line=None)
    add_rect(slide, 0, 1.115, 13.333, 0.012, fill=BORDER, line=None)
    add_rect(slide, 0.34, 0.22, 0.075, 0.66, fill=accent, line=None, rounded=True, radius=0.4)
    add_text(slide, 0.55, 0.13, 12.35, 0.5, title, size=22, bold=True, color=NAVY)
    if subtitle:
        add_text(slide, 0.56, 0.64, 12.3, 0.36, subtitle, size=11.2, color=GRAY)
    add_rect(slide, 0.34, 7.16, 12.65, 0.01, fill=BORDER, line=None)
    add_text(slide, 0.34, 7.19, 9.5, 0.22,
             "ДЗ №5 · ML-процесс: мониторинг → AutoML → A/B тест → Production", size=8.5, color=LIGHT_GRAY)
    add_text(slide, 11.85, 7.19, 1.15, 0.22, f"{SLIDE_NO:02d}", size=8.5, color=LIGHT_GRAY, align=PP_ALIGN.RIGHT)
    return slide


def caption(slide, x, y, w, text, size=9.5, color=GRAY, align=PP_ALIGN.CENTER):
    add_text(slide, x, y, w, 0.26, text, size=size, color=color, align=align, italic=True)


A, B = REPORT["groups"]["A"], REPORT["groups"]["B"]
TESTS = REPORT["statistical_tests"]
DIFF = REPORT["differences_b_minus_a"]

# =====================================================================
# 1. TITLE
# =====================================================================
SLIDE_NO += 1
s = prs.slides.add_slide(BLANK)
add_rect(s, 0, 0, 13.333, 7.5, fill=_rgb("0B1220"), line=None)
# decorative shapes
add_rect(s, 9.3, -1.6, 5.8, 5.8, fill=_rgb("172554"), line=None, rounded=True, radius=0.5)
add_rect(s, 10.9, 4.3, 4.0, 4.0, fill=_rgb("3B1D0A"), line=None, rounded=True, radius=0.5)
add_rect(s, -1.2, 5.8, 4.2, 3.0, fill=_rgb("0C2A22"), line=None, rounded=True, radius=0.5)
add_text(s, 0.75, 0.8, 8.0, 0.3, "ДОМАШНЕЕ ЗАДАНИЕ №5  ·  MLOPS / PRODUCTION ML", size=12, bold=True, color=_rgb("60A5FA"))
add_text(s, 0.75, 1.35, 8.4, 1.8, "ML-процесс: от мониторинга\nдо A/B теста", size=40, bold=True, color=WHITE, line_spacing=0.95)
add_text(s, 0.78, 3.28, 7.7, 0.95,
         "Автоматическое переобучение при data drift: Airflow → PyCaret AutoML → MLflow Registry → Flask A/B-роутер → промоушен победителя",
         size=15.5, color=_rgb("CBD5E1"), line_spacing=1.05)
chips = [
    ("PSI + KS drift", _rgb("1E3A8A"), _rgb("BFDBFE")),
    ("PyCaret: 12 алгоритмов", _rgb("4C1D95"), _rgb("DDD6FE")),
    ("MLflow: Staging → Production", _rgb("14532D"), _rgb("BBF7D0")),
    ("Flask: sticky routing + dynamic split", _rgb("7C2D12"), _rgb("FED7AA")),
]
cx, cy = 0.78, 4.55
for text, bg, fg in chips:
    w = 0.24 + len(text) * 0.074
    add_rect(s, cx, cy, w, 0.42, fill=bg, line=None, rounded=True, radius=0.4)
    add_text(s, cx + 0.1, cy + 0.06, w - 0.2, 0.3, text, size=10.5, bold=True, color=fg, align=PP_ALIGN.CENTER)
    cx += w + 0.14
    if cx > 11.8:
        cx = 0.78
        cy += 0.52
# key result numbers
kpis = [
    ("+13.9 п.п.", "Accuracy B vs A"),
    ("p = 2.24e-23", "χ² значимость"),
    ("+37.7%", "Net revenue"),
    ("4001", "запрос с feedback"),
]
kx = 0.78
for val, label in kpis:
    add_text(s, kx, 5.62, 2.2, 0.36, val, size=18, bold=True, color=WHITE)
    add_text(s, kx, 5.98, 2.2, 0.25, label, size=9.5, color=_rgb("94A3B8"))
    kx += 2.28
add_text(s, 0.78, 6.8, 8.0, 0.3, "Максим Федулаев  ·  16.12.2026", size=10.5, color=_rgb("64748B"))

# =====================================================================
# 2. ARCHITECTURE
# =====================================================================
s = new_slide("Архитектура пайплайна", "Один репозиторий: Airflow DAG, PyCaret AutoML, MLflow Registry, Flask A/B-роутер, анализ и промоушен", accent=BLUE)
add_screenshot(s, "01_architecture.png", 0.4, 1.28, 9.25, 5.72)
cards = [
    ("1 · DRIFT", "FileSensor → PSI/KS → branch: retrain только при PSI > 0.2", BLUE),
    ("2 · AUTOML", "PyCaret setup(log_experiment=True) → compare_models → save_model", PURPLE),
    ("3 · REGISTRY", "MLflow runs + модель v1/v2; Staging → Production → Archived", GREEN),
    ("4 · A/B + PROMOTE", "Flask sticky routing, dynamic split, feedback, статтесты, promote", ORANGE),
]
cy = 1.3
for title, body, color in cards:
    add_card(s, 9.88, cy, 3.05, 1.28, title=title, body_text=body, accent=color, title_size=11.5, body_size=9.8)
    cy += 1.42

# =====================================================================
# 3. DATA
# =====================================================================
s = new_slide("Данные и постановка задачи", "Синтетический датасет конверсии: 8 числовых признаков, бинарная цель converted · seed=42", accent=BLUE)
ref_rate = META["conversion_rate"]["reference"] * 100
cur_rate = META["conversion_rate"]["current"] * 100
stb_rate = META["conversion_rate"]["stable"] * 100
add_card(s, 0.4, 1.3, 4.0, 2.28, title="reference_train.csv · 4000", accent=BLUE, body_size=10.3,
         items=[
             "Исходное стабильное распределение",
             "База для drift-сравнения и обучения baseline v1 (Production)",
             f"Доля конверсий: {ref_rate:.1f}%",
         ])
add_card(s, 4.67, 1.3, 4.0, 2.28, title="current_batch.csv · 4000", accent=ORANGE, body_size=10.3,
         items=[
             "**Covariate + concept drift**: сдвиг возраста, tenure, spend, usage, calls, discount, engagement",
             "Изменились знаки/веса части драйверов конверсии",
             f"Доля конверсий: {cur_rate:.1f}% · max PSI = 4.78",
         ])
add_card(s, 8.93, 1.3, 4.0, 2.28, title="current_batch_stable.csv · 2000", accent=GREEN, body_size=10.3,
         items=[
             "Новая выборка из reference-распределения",
             "Контрольный батч для ветки «дрейфа нет → retrain пропущен»",
             f"Доля конверсий: {stb_rate:.1f}% · max PSI = 0.011",
         ])
add_card(s, 0.4, 3.8, 6.1, 3.15, title="Признаки и бизнес-логика", accent=PURPLE, body_size=10.4,
         items=[
             "Признаки: `age`, `tenure_months`, `monthly_spend`, `usage_hours`, `support_calls`, `num_logins`, `discount_rate`, `engagement_score`",
             "Цель: `converted` ∈ {0, 1}; положительное предсказание = пользователю показан персональный оффер",
             "Экономика: выручка с конверсии **120**, стоимость оффера **15**",
             "`net revenue per user = actual × 120 − prediction × 15`",
             "Бизнес-метрики: conversion rate, targeted conversion rate, captured conversions, revenue, engagement",
         ])
add_card(s, 6.83, 3.8, 6.1, 3.15, title="Стек и инфраструктура", accent=CYAN, body_size=10.4,
         items=[
             "**Airflow 2.10.5** (Docker, standalone, метаданные в PostgreSQL)",
             "**PyCaret 3.3.2** + Logistic Regression, Random Forest, XGBoost, LightGBM и ещё 8 алгоритмов",
             "**MLflow 2.16.2**: Tracking + Model Registry (SQLite + artifact store)",
             "**Flask 3.1** роутер A/B, **Python 3.11**, Docker Compose",
             "Конфигурация — только через `.env` (шаблон `.env.example`), секреты и артефакты в `.gitignore`",
         ])

# =====================================================================
# 4. DRIFT DETECTION
# =====================================================================
s = new_slide("Этап 1. Мониторинг data drift: PSI + KS",
              "detect_drift считает PSI по 10 квантильным корзинам эталонного распределения и KS-тест по каждому признаку", accent=BLUE)
add_screenshot(s, "02_drift_console.png", 0.4, 1.35, 6.35, 4.3)
caption(s, 0.4, 5.7, 6.35, "Реальный вывод: python -m src.drift (reference vs current_batch)")
add_card(s, 0.4, 5.98, 6.35, 0.98, title=None, accent=BLUE, top_accent=False, body_size=9.8,
         body_text="PSI = Σ (actual% − expected%) · ln(actual% / expected%)   ·   решение: max PSI > DRIFT_PSI_THRESHOLD (0.2)")
add_screenshot(s, "03_drift_psi.png", 7.05, 1.32, 5.88, 3.35)
caption(s, 7.05, 4.72, 5.88, "reports/figures/drift_psi.png — PSI по признакам и порог 0.2")
add_card(s, 7.05, 5.02, 5.88, 1.95, title="Результат проверки дрейфа", accent=BLUE, body_size=10.2,
         items=[
             "`max PSI = 4.7774` (tenure_months) > 0.2; все 8 признаков выше порога",
             "KS-тест: p-value ≈ 0 по всем признакам",
             "`drift_detected = True` → `retraining_triggered = True`",
             "Отчёт: `reports/drift_report_drifted.json` + графики",
         ])

# =====================================================================
# 5. DRIFT DISTRIBUTIONS + STABLE
# =====================================================================
s = new_slide("Дрейф распределений и контрольный stable-батч",
              "Сдвиг затронул все признаки; на батче из reference-распределения дрейфа нет → retraining не запускается", accent=ORANGE)
add_screenshot(s, "04_drift_distributions.png", 0.4, 1.3, 12.53, 3.4)
caption(s, 0.4, 4.67, 12.53, "reports/figures/drift_distributions.png — top-3 дрейфующих признака: reference (синий) vs current (красный)")
add_screenshot(s, "drift_psi_stable.png", 0.4, 4.98, 4.05, 2.03)
caption(s, 0.4, 7.0, 4.05, "stable batch: max PSI = 0.0111 (порог 0.2)", size=8.8)
add_card(s, 4.72, 4.95, 8.2, 2.1, title="Контрольный запуск DAG с current_batch_stable.csv", accent=GREEN, body_size=10.3,
         items=[
             "`detect_drift`: max PSI = 0.0111 (discount_rate) ≤ 0.2; `drifted_features = []`",
             "`branch_on_drift` → `skip_retraining_no_drift` (success), `retrain_automl` — skipped",
             "Новая версия модели в Registry не создавалась — переобучение строго условное",
             "Скриншот графа этого запуска — на следующем слайде",
         ])

# =====================================================================
# 6. AIRFLOW DRIFT GRAPH
# =====================================================================
s = new_slide("Airflow DAG: drift обнаружен → переобучение запущено",
              "retraining_pipeline · @daily + ручной trigger · Airflow 2.10.5 · метаданные в PostgreSQL", accent=GREEN)
add_screenshot(s, "06_airflow_graph_drift_run.png", 0.4, 1.28, 9.55, 5.7)
add_card(s, 10.1, 1.3, 2.83, 5.65, title="Drift run", accent=GREEN, body_size=9.9,
         items=[
             "`wait_for_current_data` (FileSensor) — success",
             "`detect_drift` — success (PSI/KS)",
             "`branch_on_drift` → `retrain_automl`",
             "`validate_candidate` — passed → `notify_staging_ready`",
             "`skip_retraining_no_drift` и `reject_candidate` — skipped (розовые)",
             "`pipeline_complete` — success",
             "Run: `scheduled__2026-12-15`",
         ])

# =====================================================================
# 7. AIRFLOW NO-DRIFT GRAPH
# =====================================================================
s = new_slide("Условность retraining: без дрейфа переобучение пропускается",
              "Ручной trigger с conf: current_data_path = data/current_batch_stable.csv · max PSI = 0.0111 ≤ 0.2", accent=GRAY)
add_screenshot(s, "07_airflow_graph_no_drift_run.png", 0.4, 1.28, 9.55, 5.7)
add_card(s, 10.1, 1.3, 2.83, 5.65, title="Stable run", accent=GRAY, body_size=9.9,
         items=[
             "`detect_drift` — success: дрейф не обнаружен",
             "`branch_on_drift` → `skip_retraining_no_drift` — success (зелёный)",
             "`retrain_automl`, `validate_candidate`, `branch_on_validation`, `notify_staging_ready` — skipped (розовые)",
             "`pipeline_complete` — success",
             "Run: `manual__2026-12-16 08:59:42 UTC`",
             "Подтверждает: retrain запускается только при PSI > threshold",
         ])

# =====================================================================
# 8. AIRFLOW RETRAIN LOGS
# =====================================================================
s = new_slide("AutoML внутри Airflow: задача retrain_automl",
              "PyCaret setup(log_experiment=True) → compare_models (12 алгоритмов, 5-fold CV) → finalize_model → save_model → MLflow", accent=PURPLE)
add_screenshot(s, "08_airflow_retrain_logs.png", 0.4, 1.28, 9.55, 5.7)
add_card(s, 10.1, 1.3, 2.83, 5.65, title="Что в логе", accent=PURPLE, body_size=9.8,
         items=[
             "compare_models(sort='F1', fold=5) по 12 алгоритмам",
             "Лучший: **LogisticRegression**",
             "Holdout: accuracy **0.8100**, F1 **0.7406**, ROC-AUC **0.8745**",
             "`save_model` → локальный `.pkl`",
             "MLflow run `retrain-20261215-schedule`",
             "`Created version '2'` → candidate v2 зарегистрирована",
         ])

# =====================================================================
# 9. VALIDATION LOGS
# =====================================================================
s = new_slide("Валидация challenger и перевод в Staging",
              "validate_candidate: гейты F1 ≥ 0.55, ROC-AUC ≥ 0.70 и превосходство над текущим Production на новых данных", accent=GREEN)
add_screenshot(s, "09_airflow_validate_logs.png", 0.4, 1.28, 9.55, 5.7)
add_card(s, 10.1, 1.3, 2.83, 5.65, title="Validation", accent=GREEN, body_size=9.6,
         items=[
             "Champion v1 на current holdout: acc 0.6613, F1 0.6494, AUC 0.7679",
             "Challenger v2: acc 0.8100, F1 0.7406, AUC 0.8745",
             "[PASS] f1_above_min",
             "[PASS] roc_auc_above_min",
             "[PASS] f1_beats_champion_on_new_data",
             "→ `conversion_churn_model v2` переведена в **Staging**",
             "Описание и теги версии сохранены для аудита",
         ])

# =====================================================================
# 10. PYCARET MLFLOW
# =====================================================================
s = new_slide("PyCaret → MLflow: все эксперименты и гиперпараметры",
              "log_experiment=True: каждый алгоритм — отдельный run с CV-метриками; дочерние runs раскрыты под Session Initialized", accent=PURPLE)
add_screenshot(s, "11_mlflow_experiment_pycaret_runs.png", 0.4, 1.28, 9.55, 5.7, crop=(0, 0, 0, 0.2))
add_card(s, 10.1, 1.3, 2.83, 5.65, title="MLflow experiment", accent=PURPLE, body_size=9.6,
         items=[
             "12 алгоритмов: Logistic Regression, Random Forest, XGBoost, LightGBM, Extra Trees, Gradient Boosting, AdaBoost, KNN, Naive Bayes, LDA, QDA, Decision Tree",
             "Лучший по F1: Logistic Regression (AUC 0.878, Acc 0.804, F1 0.7325 CV)",
             "Метрики/параметры залогированы автоматически (PyCaret → MLflow)",
             "Отдельные deployment-runs: baseline v1 и retrain v2",
         ])

# =====================================================================
# 11. MLFLOW RUNS V1 VS V2
# =====================================================================
s = new_slide("MLflow runs: baseline v1 и challenger v2",
              "Deployment-run содержит holdout-метрики, параметры, теги роли и зарегистрированную версию модели", accent=BLUE)
add_screenshot(s, "12_mlflow_run_baseline_v1.png", 0.4, 1.3, 6.12, 4.78)
add_screenshot(s, "13_mlflow_run_retrain_v2.png", 6.81, 1.3, 6.12, 4.78)
caption(s, 0.4, 6.12, 6.12, "baseline-v1-reference · scripts/train_baseline.py · role=baseline_champion · model v1")
caption(s, 6.81, 6.12, 6.12, "retrain-20261215-schedule · Airflow · role=challenger · dataset=current_batch.csv · model v2")
add_card(s, 0.4, 6.44, 12.53, 0.58, accent=BLUE, top_accent=False, body_size=10.2,
         body_text="v1 (reference holdout): Accuracy **0.7175** · F1 **0.6130** · ROC-AUC **0.7963**     →     v2 (current holdout): Accuracy **0.8100** · F1 **0.7406** · ROC-AUC **0.8745**")

# =====================================================================
# 12. REGISTRY V2 STAGING
# =====================================================================
s = new_slide("MLflow Model Registry: challenger v2 в Staging",
              "Python API: register_model → validate_candidate → transition_model_version_stage('Staging')", accent=GREEN)
add_screenshot(s, "14_mlflow_registry_v2_staging.png", 0.4, 1.3, 7.95, 5.65)
add_card(s, 8.55, 1.3, 4.38, 2.75, title="Версия 2 · Staging", accent=GREEN, body_size=10.0,
         items=[
             "Stage: **Staging** (ожидает A/B тест)",
             "Source run: `retrain-20261215-schedule`",
             "Description: offline validation passed, challenger F1=0.7406, AUC=0.8745 vs champion F1=0.6494",
             "Tags: `best_algorithm=LogisticRegression`, `holdout_f1=0.7406`, `holdout_roc_auc=0.8745`",
         ])
add_card(s, 8.55, 4.22, 4.38, 2.73, title="Следующий шаг — A/B тест", accent=ORANGE, body_size=10.0,
         items=[
             "Flask-роутер загружает A = Production (v1) и B = Staging (v2)",
             "Трафик делится sticky hash(user_id + salt)",
             "Промоушен в Production возможен только после статзначимого выигрыша B в A/B",
             "Старая версия при промоушене уходит в Archived",
         ])

# =====================================================================
# 13. FLASK API
# =====================================================================
s = new_slide("Этап 4. Flask A/B-роутер: API и динамический split",
              "app.py :8000 · sticky routing sha256(salt:user_id) · /admin/traffic меняет долю B без перезапуска", accent=CYAN)
add_screenshot(s, "19_flask_api_compact.png", 0.4, 1.28, 6.3, 5.65)
add_card(s, 6.95, 1.3, 5.98, 2.85, title="Эндпоинты и маршрутизация", accent=CYAN, body_size=10.1,
         items=[
             "`POST /predict` → `{user_id, features}` → группа A/B по `sha256(salt:user_id) % 10000 / 10000 < b_share`",
             "Ответ содержит `request_id`, `group`, `model_version`, `model_stage`, `prediction`, `probability`, `latency_ms`",
             "`POST /feedback` → `{request_id, actual}` (ground truth)",
             "`GET /health`, `GET /models`, `GET /stats`, `POST /admin/reload`",
         ])
add_card(s, 6.95, 4.3, 5.98, 2.65, title="Динамический split 70/30 ↔ 50/50", accent=ORANGE, body_size=10.1,
         items=[
             "`POST /admin/traffic {\"b_share\": 0.3}` → 70/30, затем `{\"b_share\": 0.7}` → 30/70, `0.5` → 50/50",
             "Значение сохраняется в `runtime/traffic.json`, применяется сразу",
             "В демо split изменён с 70/30 на 50/50 после 800 запросов",
             "Sticky routing: один пользователь стабильно попадает в одну группу",
         ])

# =====================================================================
# 14. LOGS + SIMULATION
# =====================================================================
s = new_slide("Логирование всех запросов и живой A/B-трафик",
              "4001 запрос с feedback · prediction, probability, model_version, features_json, latency_ms", accent=ORANGE)
add_screenshot(s, "26_logs_preview.png", 0.4, 1.3, 6.12, 3.7)
add_screenshot(s, "18_simulation_console.png", 6.81, 1.3, 6.12, 3.7)
caption(s, 0.4, 5.02, 6.12, "reports/ab_requests_enriched.csv — единый лог requests + feedback по request_id")
caption(s, 6.81, 5.02, 6.12, "scripts/simulate_traffic.py — 4000 HTTP-запросов, 132 req/s, dynamic split change")
add_card(s, 0.4, 5.35, 6.12, 1.65, title="Где хранятся логи", accent=BLUE, body_size=9.8,
         items=[
             "`logs/ab_requests.csv`: request_id, timestamp, user_id, group, model_name/version/stage, bucket, traffic_split_b, prediction, probability, latency_ms, features_json",
             "`logs/ab_feedback.csv`: request_id, actual, revenue",
         ])
add_card(s, 6.81, 5.35, 6.12, 1.65, title="Контроль качества трафика", accent=ORANGE, body_size=9.8,
         items=[
             "Группа A (v1 Production): 1810 запросов; группа B (v2 Staging): 2191 запрос",
             "Feedback coverage 100% (4001/4001), средняя latency ~4.5 мс",
             "История split в логах: [0.5, 0.7] — подтверждение динамического изменения доли",
         ])

# =====================================================================
# 15. AB REPORT DASHBOARD TOP
# =====================================================================
s = new_slide("Этап 5. A/B тест: единый отчёт и решение",
              "reports/ab_report.html (также .md/.json): ML-метрики, статтесты, бизнес-метрики и автоматический вывод", accent=GREEN)
add_screenshot(s, "20_ab_report_dashboard_top.png", 0.4, 1.28, 8.35, 5.7)
add_card(s, 8.9, 1.3, 4.03, 5.65, title="Ключевые результаты", accent=GREEN, body_size=9.9,
         items=[
             f"Accuracy: **{A['accuracy']:.4f} → {B['accuracy']:.4f}** (Δ **+{DIFF['accuracy']:.4f}**; 95% CI [{DIFF['accuracy_bootstrap_ci95'][0]:+.4f}; {DIFF['accuracy_bootstrap_ci95'][1]:+.4f}])",
             f"F1: **{A['f1']:.4f} → {B['f1']:.4f}** (Δ {DIFF['f1']:+.4f})",
             f"Precision: **{A['precision']:.4f} → {B['precision']:.4f}**; Recall: {A['recall']:.4f} → {B['recall']:.4f} (champion over-targeted)",
             f"ROC-AUC: **{A['roc_auc']:.4f} → {B['roc_auc']:.4f}**",
             f"χ² правильности: χ²={TESTS['accuracy_chi_square_correctness']['chi2']:.3f}, **p={TESTS['accuracy_chi_square_correctness']['p_value']:.2e}**",
             f"Welch t-test revenue/user: **p={TESTS['revenue_per_user_welch_t_test']['p_value']:.4f}**",
             f"Net revenue: **{A['business']['net_revenue_total']:.0f} → {B['business']['net_revenue_total']:.0f}** (+{(B['business']['net_revenue_total']/A['business']['net_revenue_total']-1)*100:.1f}%)",
             "**Решение: PROMOTE B → PRODUCTION**",
         ])

# =====================================================================
# 16. AB CHARTS
# =====================================================================
s = new_slide("A/B тест: графики и бизнес-эффект",
              "Accuracy с 95% Wilson CI, ROC-кривые, confusion matrices и рост целевой конверсии/выручки", accent=ORANGE)
add_screenshot(s, "22b_ab_report_charts.png", 0.4, 1.28, 8.35, 5.7)
add_card(s, 8.9, 1.3, 4.03, 2.78, title="Статистическая значимость", accent=BLUE, body_size=9.8,
         items=[
             f"χ² правильности A vs B: **p={TESTS['accuracy_chi_square_correctness']['p_value']:.2e}** < 0.05",
             f"χ² targeted conversion: **p={TESTS['targeted_conversion_chi_square']['p_value']:.2e}**",
             f"Welch t-test revenue/user: t={TESTS['revenue_per_user_welch_t_test']['t_stat']:.3f}, **p={TESTS['revenue_per_user_welch_t_test']['p_value']:.4f}**",
             f"Sanity-check общей конверсии: p={TESTS['conversion_rate_sanity_chi_square']['p_value']:.3f} (не значимо — сплит корректен)",
         ])
add_card(s, 8.9, 4.24, 4.03, 2.71, title="Бизнес-эффект", accent=GREEN, body_size=9.8,
         items=[
             f"Targeted conversion rate: **{A['business']['targeted_conversion_rate']:.1%} → {B['business']['targeted_conversion_rate']:.1%}**",
             f"Captured conversions: {A['business']['captured_conversions']} → **{B['business']['captured_conversions']}**",
             f"Offer cost: {A['business']['offer_cost_total']:.0f} → **{B['business']['offer_cost_total']:.0f}**",
             f"Revenue per user: **{A['business']['revenue_per_user']:.2f} → {B['business']['revenue_per_user']:.2f}**",
             f"Engagement (usage_hours): {A['business']['user_engagement_usage_hours']:.2f} → {B['business']['user_engagement_usage_hours']:.2f}",
         ])

# =====================================================================
# 17. AB ANALYSIS CONSOLE
# =====================================================================
s = new_slide("A/B анализ: консольный отчёт и вывод",
              "scripts/run_ab_analysis.py — метрики, статтесты, bootstrap CI, бизнес-вывод и проверки", accent=GREEN)
add_screenshot(s, "21_ab_analysis_console.png", 0.4, 1.3, 8.15, 5.6)
add_card(s, 8.78, 1.32, 4.15, 5.58, title="Вывод анализа", accent=GREEN, body_size=10.0,
         items=[
             f"**Winner = {REPORT['decision']['winner']}**, `promote_to_production = {str(REPORT['decision']['promote_to_production']).lower()}`",
             f"Accuracy +{DIFF['accuracy']:.4f} (95% bootstrap CI [{DIFF['accuracy_bootstrap_ci95'][0]:+.4f}; {DIFF['accuracy_bootstrap_ci95'][1]:+.4f}])",
             f"χ² p = {TESTS['accuracy_chi_square_correctness']['p_value']:.2e}",
             f"F1 +{DIFF['f1']:.4f}, precision +{DIFF['precision']:.4f}",
             "Recall ниже (0.808 → 0.697): champion чаще ошибался в сторону ложных офферов; precision/revenue/F1 выросли",
             "Все проверки промоушена — PASS (7/7)",
             "Отчёт сохранён: `reports/ab_report.html`",
         ])

# =====================================================================
# 18. PROMOTION
# =====================================================================
s = new_slide("Промоушен победителя: v2 → Production, v1 → Archived",
              "scripts/promote_model.py читает ab_report.json, проверяет решение и переводит стадии через MLflow Python API", accent=GREEN)
add_screenshot(s, "23_promotion_console.png", 0.4, 1.3, 6.12, 3.85)
add_screenshot(s, "15_mlflow_registry_v2_production.png", 6.81, 1.3, 6.12, 3.85)
caption(s, 0.4, 5.2, 6.12, "PROMOTION COMPLETE: v2 → Production; old champion v1 → Archived")
caption(s, 6.81, 5.2, 6.12, "MLflow Registry: Version 2 · Stage: Production · audit-теги A/B")
add_card(s, 0.4, 5.55, 12.53, 1.42, accent=GREEN, body_size=10.0,
         title="Аудит промоушена",
         items=[
             "`transition_stage(model, 2, 'Production', archive_existing_versions=True)` + `v1 → Archived`",
             "В описание и теги версии v2 записаны: accuracy A=0.6619, B=0.8010, Δ=+0.1391, χ² p=2.239e-23, F1 0.6396→0.7299, время промоушена",
             "`reports/promotion_record.json` фиксирует результат и версии Registry после перехода",
         ])

# =====================================================================
# 19. REGISTRY AFTER
# =====================================================================
s = new_slide("Registry после промоушена",
              "Победитель v2 — Production, прежний champion v1 — Archived; все версии и теги доступны в UI", accent=BLUE)
add_screenshot(s, "16_mlflow_registry_v1_archived.png", 0.4, 1.3, 6.12, 3.9)
add_screenshot(s, "17_mlflow_registry_model_versions.png", 6.81, 1.3, 6.12, 3.9)
caption(s, 0.4, 5.25, 6.12, "Version 1 · Stage: Archived · replaced by Production v2")
caption(s, 6.81, 5.25, 6.12, "conversion_churn_model: Versions 2 (Production) и 1 (Archived), теги и описания")
add_card(s, 0.4, 5.6, 12.53, 1.37, title=None, accent=BLUE, top_accent=False, body_size=10.3,
         body_text="MLflow Registry хранит полную историю: source run, метрики holdout, drift-параметры, описания переходов и audit-теги. "
                   "Старые версии не удаляются — возможен rollback/rollforward. После `POST /admin/reload` Flask загрузил новую Production-модель v2.")

# =====================================================================
# 20. FLASK AFTER PROMOTION
# =====================================================================
s = new_slide("Flask после промоушена: reload и работа Production v2",
              "POST /admin/reload перечитывает Registry: A = Production v2, Staging пуст (fallback всех запросов на A)", accent=CYAN)
add_screenshot(s, "24_flask_after_promotion_compact.png", 0.4, 1.28, 6.3, 5.65)
add_card(s, 6.95, 1.3, 5.98, 2.85, title="Что вернул /admin/reload", accent=CYAN, body_size=10.1,
         items=[
             "Группа A (champion): `version=2`, `stage=Production`, run `b4bc59a7…`",
             "Группа B (challenger): Staging пуст → `available: false`; запросы с bucket < b_share безопасно fallback на A",
             "`/health` → `status: ok`, traffic 50/50, model_name conversion_churn_model",
             "`/stats` → 4001 запрос, 4001 feedback, группы A/B по версиям модели",
         ])
add_card(s, 6.95, 4.3, 5.98, 2.65, title="Итог жизненного цикла модели", accent=GREEN, body_size=10.1,
         items=[
             "v1: обучена на reference → Production (champion) → Archived",
             "v2: drift → PyCaret retrain на current → Staging → успешный A/B → Production",
             "Следующий цикл: снова drift → следующий challenger v3 → A/B → Production/Archived",
             "Rollback возможен переводом v1 обратно в Production (Registry хранит артефакт)",
         ])

# =====================================================================
# 21. TESTS & REPRODUCIBILITY
# =====================================================================
s = new_slide("Тесты и воспроизводимость",
              "pytest: drift (PSI/KS), sticky routing и доли трафика, end-to-end анализ A/B", accent=PURPLE)
add_screenshot(s, "25_tests_console.png", 0.4, 1.3, 6.9, 1.15)
add_card(s, 0.4, 2.65, 6.9, 1.75, title="Покрытие тестами", accent=PURPLE, body_size=10.0,
         items=[
             "`tests/test_drift.py`: PSI одинаковых/сдвинутых распределений, drift trigger/no-drift",
             "`assign_group`: sticky routing, границы 0/1, распределение ~70/30",
             "`analyze_logs`: end-to-end синтетические логи → метрики → promote decision → HTML/PNG отчёты",
         ])
add_card(s, 0.4, 4.6, 6.9, 2.37, title="Структура репозитория", accent=GRAY, body_size=9.9,
         items=[
             "`app.py` — Flask A/B-роутер; `dags/retraining_dag.py` — Airflow DAG",
             "`src/` — config, data, drift, automl, registry, ab_analysis, tasks, notify",
             "`scripts/` — generate_data, train_baseline, simulate_traffic, run_ab_analysis, promote_model, build_presentation",
             "`tests/` — pytest; `reports/` — отчёты и графики; `docs/screenshots/` — 30+ скриншотов; `presentation/` — PPTX + PDF",
             "`data/` — reference / drifted / stable CSV; `.env.example` — все параметры пайплайна",
         ])
add_card(s, 7.55, 1.3, 5.38, 5.67, title="Как воспроизвести", accent=BLUE, body_size=10.0,
         items=[
             "`docker compose up -d --build` → Postgres + Airflow (8080) + MLflow (5000)",
             "`scripts/generate_data.py` → данные (seed=42, уже в репо)",
             "`scripts/train_baseline.py` → v1 Production",
             "Trigger DAG `retraining_pipeline` → drift → PyCaret → v2 Staging",
             "`python app.py` → Flask A/B (8000)",
             "`scripts/simulate_traffic.py` → 4000 запросов + feedback",
             "`scripts/run_ab_analysis.py` → отчёт и графики",
             "`scripts/promote_model.py` → v2 Production, v1 Archived",
             "Параметры — в `.env` (`.env.example`); README, docs/ARCHITECTURE.md, docs/REPORT.md",
             "Дневник разработки `.dev-diary/` в `.gitignore` — не попадает в удалённый репозиторий",
         ])

# =====================================================================
# 22. CONCLUSIONS / CHECKLIST
# =====================================================================
s = new_slide("Итоги и чек-лист самопроверки", "Все требования ТЗ выполнены и подтверждены реальными скриншотами работы пайплайна", accent=GREEN)
add_card(s, 0.4, 1.3, 6.12, 5.67, title="Чек-лист ТЗ", accent=GREEN, body_size=10.8,
         items=[
             "✓ Airflow DAG: sensor ждёт батч, drift (PSI/KS) инициирует retraining только при PSI > 0.2 (stable run — skipped)",
             "✓ PyCaret автоматизация без ручных шагов: setup → compare_models → save_model; 12 алгоритмов",
             "✓ Все эксперименты и параметры логируются в MLflow (log_experiment=True, 29 runs)",
             "✓ Новая модель в MLflow Registry с метриками и стадиями: None → Staging → Production (v1 → Archived)",
             "✓ Flask-роутер делит трафик sticky hash, доли меняются динамически (70/30 ↔ 50/50), все заявки логируются с версией модели",
             "✓ Единый log/report и business-контроль: accuracy, precision, recall, F1, ROC-AUC, conversion, revenue, engagement",
             "✓ Конфиги через `.env`; версионирование кода (git), README и документация",
             "✓ Презентация со скриншотами и отдельный публичный репозиторий",
         ])
add_card(s, 6.81, 1.3, 6.12, 5.67, title="Главные результаты", accent=BLUE, body_size=10.8,
         items=[
             f"Drift detection: max PSI = **4.7774** > 0.2 → retrain; stable batch max PSI = **0.0111** → skip",
             "AutoML: challenger v2 (LogisticRegression), holdout Accuracy **0.8100**, F1 **0.7406**, ROC-AUC **0.8745**",
             "A/B тест: 4001 запрос, 100% feedback; Accuracy **0.6619 → 0.8010** (+13.9 п.п.)",
             "Значимость: χ² p = **2.24e-23**, Welch t-test p = **0.0046**, bootstrap 95% CI **[+0.112; +0.168]**",
             "Бизнес: net revenue **65 250 → 89 865 (+37.7%)**, revenue/user **36.05 → 41.02**, targeted conversion **52.9% → 76.6%**",
             "Решение: **winner = B, promote_to_production = true**; v2 → Production, v1 → Archived; Flask reload выполнен",
             "Ограничения: синтетические данные; standalone Airflow; webhooks заменены записью в notifications.jsonl",
         ])

OUT.parent.mkdir(parents=True, exist_ok=True)
prs.save(str(OUT))
print(f"Presentation saved: {OUT} ({SLIDE_NO} slides)")
