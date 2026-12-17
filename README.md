# ML-процесс: мониторинг дрейфа, переобучение и A/B тест

Учебный проект: пайплайн автоматического переобучения модели при data drift.

Схема работы:

```
reference/current data
        │
        ▼
Airflow DAG: FileSensor → detect_drift (PSI + KS) → branch
                                              │
                          PSI > 0.2 ──────────┴────────── PSI <= 0.2
                              │                                │
                              ▼                                ▼
                    PyCaret AutoML                  skip_retraining_no_drift
                              │
                              ▼
              validate_candidate → MLflow Registry (Staging)
                              │
                              ▼
              Flask A/B router (A=Production, B=Staging)
                              │
                              ▼
          сбор логов и feedback → статтесты → promote_model.py
```

## Стек

- Python 3.11
- Apache Airflow 2.10.5 (Docker, PostgreSQL для метаданных)
- PyCaret 3.3.2
- MLflow 2.16.2 (Tracking + Model Registry)
- Flask 3
- scikit-learn, pandas, numpy, scipy, matplotlib
- Docker Compose

## Запуск

### 1. Инфраструктура

```bash
cp .env.example .env
docker compose up -d --build
```

Сервисы:

- MLflow UI — http://localhost:5000
- Airflow UI — http://localhost:8080
- PostgreSQL — внутри docker-сети

Если pip в Docker не может достучаться до pypi.org, можно передать зеркало:

```bash
# Linux / macOS
PIP_INDEX_URL=https://mirrors.aliyun.com/pypi/simple/ docker compose build

# Windows PowerShell
$env:PIP_INDEX_URL="https://mirrors.aliyun.com/pypi/simple/"; docker compose build
```

Создать пользователя Airflow для входа в UI:

```bash
docker compose exec airflow airflow users create \
  --username admin2 --firstname Admin --lastname User \
  --role Admin --email admin2@example.com --password admin
```

### 2. Python-окружение

```bash
uv venv .venv --python 3.11
uv pip install --python .venv/Scripts/python.exe -r requirements.txt
```

На Linux/macOS путь к интерпретатору будет `.venv/bin/python`.

### 3. Baseline-модель

```bash
python scripts/generate_data.py
python scripts/train_baseline.py
```

`train_baseline.py` обучает модель на `data/reference_train.csv`, логирует эксперимент в MLflow и регистрирует версию v1 в стадии Production.

### 4. Переобучение через Airflow

Через UI: открыть DAG `retraining_pipeline` и нажать Trigger DAG — будет использован `data/current_batch.csv` с дрейфом.

Через CLI:

```bash
docker compose exec airflow airflow dags trigger retraining_pipeline

# запуск без дрейфа (ветка skip_retraining_no_drift)
docker compose exec airflow airflow dags trigger retraining_pipeline \
  --conf '{"current_data_path": "data/current_batch_stable.csv"}'
```

После успешной валидации новая версия модели попадает в Staging.

### 5. Flask A/B-роутер

```bash
python app.py
```

Сервис поднимается на http://localhost:8000.

Проверка:

```bash
curl http://localhost:8000/health
curl http://localhost:8000/admin/traffic

curl -X POST http://localhost:8000/admin/traffic \
  -H "Content-Type: application/json" \
  -d '{"b_share": 0.3}'
```

### 6. Симуляция трафика, анализ и промоушен

```bash
python scripts/simulate_traffic.py --b-share 0.7 --change-split-at 800 --new-b-share 0.5 --workers 4
python scripts/run_ab_analysis.py
python scripts/promote_model.py
curl -X POST http://localhost:8000/admin/reload
```

`run_ab_analysis.py` объединяет `logs/ab_requests.csv` и `logs/ab_feedback.csv`, считает метрики и статтесты, сохраняет отчёты в `reports/`:

- `reports/ab_report.json`
- `reports/ab_report.md`
- `reports/ab_report.html`
- `reports/figures/ab_*.png`

`promote_model.py` читает решение из `reports/ab_report.json`: если challenger значимо лучше, версия из Staging переводится в Production, а старая Production-версия — в Archived.

## API

| Метод | Путь | Описание |
|---|---|---|
| GET | `/health` | статус сервиса, доли трафика, версии моделей |
| GET | `/models` | информация о моделях A и B |
| POST | `/predict` | `{"user_id": "...", "features": {...}}` |
| POST | `/feedback` | `{"request_id": "...", "actual": 0/1}` |
| GET | `/admin/traffic` | текущая доля трафика B |
| POST | `/admin/traffic` | `{"b_share": 0.3}` — изменить долю трафика B |
| POST | `/admin/reload` | перечитать модели из MLflow Registry |
| GET | `/stats` | агрегированная статистика по логам |

Маршрутизация sticky: группа определяется по `sha256(salt:user_id)`, поэтому один пользователь стабильно попадает в одну и ту же группу при заданной доле трафика.

## Структура проекта

```
├── app.py                      # Flask A/B-роутер
├── dags/retraining_dag.py      # Airflow DAG
├── src/
│   ├── config.py               # настройки из .env
│   ├── data.py                 # генерация синтетических данных
│   ├── drift.py                # PSI, KS-тест, отчёт и графики
│   ├── automl.py               # PyCaret + MLflow + регистрация модели
│   ├── registry.py             # работа со стадиями MLflow Registry
│   ├── ab_analysis.py          # расчёт метрик, статтесты, отчёты
│   ├── tasks.py                # функции для задач Airflow
│   └── notify.py               # уведомления
├── scripts/
│   ├── generate_data.py
│   ├── train_baseline.py
│   ├── simulate_traffic.py
│   ├── run_ab_analysis.py
│   ├── promote_model.py
│   ├── make_architecture_diagram.py
│   └── build_presentation.py
├── tests/                      # pytest
├── data/                       # reference / drifted / stable CSV
├── reports/                    # отчёты и графики
├── docs/
│   ├── ARCHITECTURE.md
│   └── REPORT.md
├── Dockerfile.airflow
├── Dockerfile.mlflow
├── docker-compose.yml
├── requirements.txt
├── requirements-airflow.txt
├── .env.example
└── README.md
```

## Конфигурация

Параметры задаются через `.env` (пример — `.env.example`):

| Переменная | Значение по умолчанию | Назначение |
|---|---|---|
| `MLFLOW_TRACKING_URI` | `http://localhost:5000` | адрес MLflow |
| `MODEL_NAME` | `conversion_churn_model` | имя модели в Registry |
| `DRIFT_PSI_THRESHOLD` | `0.2` | порог PSI для запуска переобучения |
| `DRIFT_KS_ALPHA` | `0.05` | уровень значимости KS-теста |
| `AUTOML_OPTIMIZE_METRIC` | `f1` | метрика выбора лучшей модели |
| `AUTOML_FOLD` | `5` | число фолдов CV |
| `MIN_HOLDOUT_F1` | `0.55` | минимальный F1 для Staging |
| `MIN_HOLDOUT_ROC_AUC` | `0.70` | минимальный ROC-AUC для Staging |
| `TRAFFIC_SPLIT_B` | `0.5` | начальная доля трафика на модель B |
| `ROUTING_SALT` | `hw5-ab-experiment-2026` | соль для sticky routing |
| `REVENUE_PER_CONVERSION` | `120` | выручка с конверсии |
| `OFFER_DISCOUNT_COST` | `15` | стоимость оффера |
| `SIGNIFICANCE_ALPHA` | `0.05` | уровень значимости статтестов |

## Тесты

```bash
pytest -q
```

Проверяются PSI/drift-детектор, sticky routing и доли трафика, а также расчёт A/B-метрик и решение о промоушене.

## Документация

- [`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md) — описание этапов и архитектуры
- [`docs/REPORT.md`](docs/REPORT.md) — отчёт по A/B тесту
- [`reports/ab_report.html`](reports/ab_report.html) — HTML-отчёт с графиками

Презентация и скриншоты хранятся локально и не коммитятся в репозиторий.
