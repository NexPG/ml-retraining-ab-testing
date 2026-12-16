# ДЗ №5 — ML-процесс от мониторинга до A/B теста

Полный учебный production-пайплайн автоматического переобучения модели при обнаружении data drift:

**Airflow DAG (PSI/KS drift → условный retrain) → PyCaret AutoML → MLflow Tracking + Model Registry (Staging → Production) → Flask A/B-роутер со sticky routing и динамической долей трафика → анализ ML/бизнес-метрик и статистической значимости → промоушен победителя.**

![Архитектура решения](docs/screenshots/01_architecture.png)

## Что сделано (соответствие ТЗ)

| Этап ТЗ | Реализация | Где смотреть |
|---|---|---|
| 1. Мониторинг data drift и запуск retraining | `dags/retraining_dag.py`: `FileSensor` → `detect_drift` (PSI по квантильным корзинам + KS-тест) → `BranchPythonOperator`; переобучение запускается **только** при `max PSI > 0.2` | `dags/retraining_dag.py`, `src/drift.py`, `reports/drift_report_drifted.json`, `reports/drift_report_stable.json` |
| 2. AutoML с PyCaret | `src/automl.py`: `setup(log_experiment=True)` → `compare_models(sort="F1", fold=5, include=[...])` по 12 алгоритмам (Logistic Regression, Random Forest, XGBoost, LightGBM, Extra Trees, Gradient Boosting, AdaBoost, KNN, Naive Bayes, LDA, QDA, Decision Tree) → `finalize_model` → `save_model` | `11_mlflow_experiment_pycaret_runs.png`, `08_airflow_retrain_logs.png` |
| 3. Регистрация в MLflow Model Registry | Python API: `mlflow.register_model("runs:/<run_id>/model", "conversion_churn_model")`; офлайн-валидация → `Staging`; после успешного A/B → `Production`, старая версия → `Archived` | `src/registry.py`, `src/automl.py`, `scripts/promote_model.py`, скриншоты `14`–`17` |
| 4. A/B тест через Flask | `app.py`: sticky routing `sha256(salt:user_id)`, `POST /admin/traffic {"b_share": ...}` для динамического изменения доли трафика, `/predict`, `/feedback`, `/admin/reload`, `/health`, `/models`, `/stats`; логирование версии/стадии модели, фич, предсказания, вероятности и latency | `app.py`, `19_flask_api_routes.png`, `26_logs_preview.png` |
| 5. Сбор метрик и анализ | `src/ab_analysis.py`: Accuracy/Precision/Recall/F1/ROC-AUC/Log loss, confusion matrix, 95% Wilson CI, χ²-тесты, Welch t-test, bootstrap CI, бизнес-метрики (conversion rate, targeted conversion, revenue, engagement); единый отчёт `reports/ab_report.{json,md,html}` + графики | `reports/ab_report.html`, `20_ab_report_dashboard_top.png`, `22a_...png`, `22b_...png` |
| Бонус | нотификации в `reports/notifications.jsonl` (точка интеграции с webhook), unit-тесты, Docker Compose (Postgres для метаданных Airflow, MLflow с artifact proxy), диаграмма архитектуры | `src/notify.py`, `tests/`, `docker-compose.yml` |

## Результаты демонстрации (фактические цифры)

**Данные:** синтетический датасет конверсии (`data/`): 8 числовых признаков, бинарная цель `converted`; 4000 строк reference, 4000 строк current с сильным covariate+concept drift (PSI до 4.78), 2000 строк stable-батча для демонстрации ветки «дрейфа нет».

**Дрейф (Airflow):**
- Drifted batch: `max PSI = 4.7774` (`tenure_months`) > 0.2 → `retrain_automl` запущен, ветка `skip_retraining_no_drift` пропущена.
- Stable batch (`data/current_batch_stable.csv`): `max PSI = 0.0111` ≤ 0.2 → `skip_retraining_no_drift` выполнен, `retrain_automl` пропущен.
- PyCaret выбрал `LogisticRegression`; challenger v2: holdout accuracy **0.8100**, F1 **0.7406**, ROC-AUC **0.8745** (у champion v1 на новых данных: accuracy 0.6613, F1 0.6494, ROC-AUC 0.7679). Валидация пройдена → `v2` переведён в **Staging**.

**A/B тест (4001 запрос, 100% ground-truth feedback; группа A — v1 Production, группа B — v2 Staging; доля трафика динамически менялась 70/30 → 50/50 после 800 запросов):**

| Метрика | A: v1 Production | B: v2 Staging | Δ (B − A) |
|---|---:|---:|---:|
| Accuracy | 0.6619 | **0.8010** | **+0.1391** |
| Precision | 0.5292 | **0.7659** | +0.2367 |
| Recall | **0.8080** | 0.6970 | −0.1110 |
| F1-score | 0.6396 | **0.7299** | +0.0903 |
| ROC-AUC | 0.7700 | **0.8782** | +0.1082 |
| Net revenue (total) | 65 250 | **89 865** | **+24 615** |
| Revenue per user | 36.05 | **41.02** | +4.97 |
| Targeted conversion rate | 52.92% | **76.59%** | +23.67 п.п. |

**Статистическая значимость:**
- χ²-тест правильности (A vs B): χ² = **99.238**, **p = 2.24e-23** < 0.05;
- χ² sanity-check общей конверсии: p = 0.350 (не значимо — трафик разделён корректно);
- χ² targeted conversion: p = 8.51e-25;
- Welch t-test revenue per user: t = 2.833, **p = 0.0046** < 0.05;
- bootstrap 95% CI для Accuracy uplift: **[+0.1119; +0.1677]**.

**Решение:** `winner = B`, `promote_to_production = true`. Recall у B ниже, потому что champion v1 слишком агрессивно выдавал офферы (483 FP против 180 FP у B); precision/F1/выручка значимо выросли. `scripts/promote_model.py` перевёл **v2 → Production**, **v1 → Archived**; Flask перечитал модели через `POST /admin/reload`.

## Структура репозитория

```
.
├── app.py                      # Flask A/B-роутер (sticky routing, dynamic traffic split, логирование)
├── dags/retraining_dag.py      # Airflow DAG: sensor → drift → branch → PyCaret → validation → notify
├── src/
│   ├── config.py               # конфигурация из .env
│   ├── data.py                 # генератор синтетических данных (reference / drifted / stable)
│   ├── drift.py                # PSI, KS-тест, отчёт и графики дрейфа
│   ├── automl.py               # PyCaret AutoML + MLflow logging + Registry + валидация
│   ├── registry.py             # MLflow Model Registry helpers (Staging/Production/Archived)
│   ├── ab_analysis.py          # метрики, статтесты, бизнес-метрики, отчёты JSON/MD/HTML, графики
│   ├── tasks.py                # callables для Airflow-задач
│   └── notify.py               # уведомления (файл + опциональный webhook)
├── scripts/
│   ├── generate_data.py        # генерация данных
│   ├── train_baseline.py       # обучение baseline v1 → Production
│   ├── simulate_traffic.py     # генерация HTTP-трафика + feedback для A/B
│   ├── run_ab_analysis.py      # анализ A/B (--promote — опционально сразу промоутить)
│   ├── promote_model.py        # Staging → Production по результатам A/B отчёта
│   └── make_architecture_diagram.py
├── tests/                      # pytest: drift, routing, A/B analysis
├── data/                       # reference_train.csv, current_batch.csv, current_batch_stable.csv
├── reports/                    # drift_report*.json, validation_report.json, ab_report.{json,md,html}, figures/
├── docs/
│   ├── ARCHITECTURE.md         # подробное описание архитектуры и этапов
│   ├── REPORT.md               # отчёт по результатам A/B теста
│   └── screenshots/            # скриншоты работы пайплайна (используются в презентации)
├── presentation/
│   └── HW5_retraining_ab_presentation.pptx / .pdf
├── Dockerfile.airflow, Dockerfile.mlflow, docker-compose.yml
├── requirements.txt, requirements-airflow.txt
├── .env.example
└── README.md
```

## Быстрый запуск

### 1. Инфраструктура (Docker)

```bash
cp .env.example .env        # Windows: Copy-Item .env.example .env
docker compose up -d --build
```

Поднимаются:
- **Postgres** (метаданные Airflow — надёжнее SQLite при одновременной работе scheduler/webserver);
- **MLflow** `http://localhost:5000` (SQLite + artifact proxy, volume `./mlflow`);
- **Airflow** `http://localhost:8080` (standalone, DAG `retraining_pipeline`, `@daily`).

Если pip в Docker не достаёт pypi.org, пересоберите с зеркалом (переменная `PIP_INDEX_URL` пробрасывается как build arg):
```bash
# Linux / macOS:
PIP_INDEX_URL=https://mirrors.aliyun.com/pypi/simple/ docker compose build
# Windows PowerShell:
$env:PIP_INDEX_URL="https://mirrors.aliyun.com/pypi/simple/"; docker compose build
```
(в Dockerfile'ах также добавлены `libgomp1` для LightGBM/XGBoost и совместимые с Airflow 2.10.5 версии `cryptography`/`cffi`).

Создайте известного администратора Airflow (пароль `admin`):
```bash
docker compose exec airflow airflow users create --username admin2 --firstname Admin --lastname User --role Admin --email admin2@example.com --password admin
```
(пользователь `admin` с random-паролем создаётся standalone автоматически и печатается в `docker compose logs airflow`).

### 2. Python-окружение для скриптов и Flask

```bash
uv venv .venv --python 3.11      # или python -m venv .venv
uv pip install --python .venv/Scripts/python.exe -r requirements.txt   # pip install -r requirements.txt
```

### 3. Baseline-модель v1 → Production

```bash
.venv/Scripts/python.exe scripts/generate_data.py     # данные уже в репо, шаг воспроизводимости
.venv/Scripts/python.exe scripts/train_baseline.py    # PyCaret + MLflow → conversion_churn_model v1 Production
```

### 4. Запуск пайплайна переобучения в Airflow

- Через UI: `http://localhost:8080` → DAG `retraining_pipeline` → **Trigger DAG** (без conf = drifted `data/current_batch.csv`).
- Или CLI (Linux/macOS/WSL):
```bash
docker compose exec airflow airflow dags trigger retraining_pipeline
# демонстрация ветки «дрейфа нет»:
docker compose exec airflow airflow dags trigger retraining_pipeline \
  --conf '{"current_data_path": "data/current_batch_stable.csv"}'
```
В Windows PowerShell проще указать conf в UI (Trigger DAG → Config JSON) или использовать REST API/CLI внутри контейнера.

В результате DAG создаст `conversion_churn_model` v2 и переведёт её в **Staging** (`reports/validation_report.json`). Уведомления пишутся в `reports/notifications.jsonl`.

### 5. Flask A/B-роутер

```bash
.venv/Scripts/python.exe app.py       # http://localhost:8000, модели A=Production, B=Staging
```

Проверка:
```bash
curl http://localhost:8000/health
curl http://localhost:8000/admin/traffic
curl -X POST http://localhost:8000/admin/traffic -H "Content-Type: application/json" -d "{\"b_share\": 0.3}"
```

### 6. Симуляция трафика, анализ и промоушен

```bash
.venv/Scripts/python.exe scripts/simulate_traffic.py --b-share 0.7 --change-split-at 800 --new-b-share 0.5 --workers 4
.venv/Scripts/python.exe scripts/run_ab_analysis.py     # reports/ab_report.html + figures
.venv/Scripts/python.exe scripts/promote_model.py       # v2 → Production, v1 → Archived
curl -X POST http://localhost:8000/admin/reload
```

Тесты:
```bash
.venv/Scripts/python.exe -m pytest -q
```

## Основные эндпоинты Flask

| Метод | Путь | Назначение |
|---|---|---|
| GET | `/health` | статус, доли трафика, загруженные версии/стадии моделей |
| GET | `/models` | подробная информация о моделях A/B и их версиях |
| POST | `/predict` | `{"user_id": "...", "features": {...}}` → sticky routing, предсказание, логирование |
| POST | `/feedback` | `{"request_id": "...", "actual": 0/1}` → ground truth |
| GET | `/admin/traffic` | текущая доля трафика B |
| POST | `/admin/traffic` | `{"b_share": 0.3}` — динамическое изменение доли (70/30 ↔ 50/50) |
| POST | `/admin/reload` | перечитать Production/Staging из MLflow Registry |
| GET | `/stats` | агрегаты по логам: запросы, версии, positive rate, latency, feedback |

Логи: `logs/ab_requests.csv` (каждый запрос с версией/стадией модели, фичами, предсказанием, вероятностью, latency) и `logs/ab_feedback.csv` (факт); при анализе объединяются по `request_id` в `reports/ab_requests_enriched.csv`.

## Конфигурация (`.env`)

Все параметры вынесены в `.env` (шаблон — `.env.example`): `MLFLOW_TRACKING_URI`, `MLFLOW_EXPERIMENT_NAME`, `MODEL_NAME`, пути к данным, `DRIFT_PSI_THRESHOLD=0.2`, `DRIFT_KS_ALPHA=0.05`, `AUTOML_OPTIMIZE_METRIC=f1`, `AUTOML_FOLD=5`, `MIN_HOLDOUT_F1=0.55`, `MIN_HOLDOUT_ROC_AUC=0.70`, `TRAFFIC_SPLIT_B=0.5`, `ROUTING_SALT`, `REVENUE_PER_CONVERSION=120`, `OFFER_DISCOUNT_COST=15`, `SIGNIFICANCE_ALPHA=0.05`.

## Документация и презентация

- Подробное описание архитектуры и этапов: [`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md)
- Отчёт по A/B тесту: [`docs/REPORT.md`](docs/REPORT.md) и [`reports/ab_report.md`](reports/ab_report.md), интерактивный dashboard [`reports/ab_report.html`](reports/ab_report.html)
- Презентация со скриншотами: [`presentation/HW5_retraining_ab_presentation.pptx`](presentation/HW5_retraining_ab_presentation.pptx) и PDF-версия [`presentation/HW5_retraining_ab_presentation.pdf`](presentation/HW5_retraining_ab_presentation.pdf) (22 слайда)
- Скриншоты: [`docs/screenshots/`](docs/screenshots/) — Airflow UI (DAG, графы drift/stable, логи задач), MLflow UI (эксперимент PyCaret, runs v1/v2, Registry), Flask API и логи, дашборд A/B отчёта, консольные выводы
- Пересобрать презентацию из скриншотов: `pip install -r requirements-presentation.txt && python scripts/build_presentation.py`

## Разработка

Дневник разработки ведётся локально в `.dev-diary/` и исключён из репозитория через `.gitignore` (в удалённый репозиторий не попадает).
