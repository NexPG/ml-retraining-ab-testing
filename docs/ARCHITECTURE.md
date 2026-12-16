# Архитектура решения и описание этапов

## 1. Общая схема

```
                     ┌──────────────────────────────────────────────────────────────┐
                     │                    Docker Compose (локально)                 │
                     │                                                              │
  data/reference ───▶│  Airflow 2.10.5 (standalone, LocalExecutor/Sequential)       │
  data/current   ───▶│  DAG retraining_pipeline (@daily + manual trigger)           │
                     │    wait_for_current_data (FileSensor)                        │
                     │      → detect_drift (PSI + KS)                               │
                     │      → branch_on_drift                                       │
                     │          ├─ no drift → skip_retraining_no_drift               │
                     │          └─ drift    → retrain_automl (PyCaret)               │
                     │                         → validate_candidate (gates+champion)│
                     │                         → branch_on_validation                │
                     │                              ├─ passed → notify_staging_ready  │
                     │                              └─ failed → reject_candidate       │
                     │                              → pipeline_complete              │
                     └───────────────────────┬──────────────────────────────────────┘
                                             │ MLflow REST / artifacts proxy
                                             ▼
                     ┌──────────────────────────────────────────────────────────────┐
                     │  MLflow 2.16.2 server (SQLite + artifact store volume)        │
                     │  Experiment "conversion_retraining"                           │
                     │    • PyCaret model comparison runs (metrics/params)           │
                     │    • deployment runs (holdout metrics, drift params, model)   │
                     │  Model Registry "conversion_churn_model"                      │
                     │    v1 Production → v2 Staging → v2 Production / v1 Archived   │
                     └───────────────────────┬──────────────────────────────────────┘
                                             │ models:/name/Production|Staging
                                             ▼
                     ┌──────────────────────────────────────────────────────────────┐
                     │  Flask A/B router (app.py, порт 8000)                         │
                     │    /predict  → sticky hash(user_id+salt) → A(P) / B(S)       │
                     │    /feedback → ground truth по request_id                     │
                     │    /admin/traffic → динамическая доля трафика B               │
                     │    /admin/reload  → перечитывает Production/Staging из MLflow │
                     │    logs/ab_requests.csv + logs/ab_feedback.csv                │
                     └───────────────────────┬──────────────────────────────────────┘
                                             │
                     scripts/simulate_traffic.py (реальные HTTP-запросы + feedback)
                                             ▼
                     scripts/run_ab_analysis.py → reports/ab_report.{json,md,html}
                                                → reports/figures/ab_*.png
                     scripts/promote_model.py   → Staging → Production, old → Archived
```

## 2. Этапы пайплайна и соответствие ТЗ

### Этап 1. Мониторинг data drift и условный запуск retraining
- `dags/retraining_dag.py`: `FileSensor` ждёт появления батча, `detect_drift` считает PSI и KS по каждому из 8 признаков, `BranchPythonOperator` запускает `retrain_automl` **только** если `max PSI > DRIFT_PSI_THRESHOLD` (по умолчанию 0.2).
- `src/drift.py`: PSI по квантильным корзинам эталонного распределения (с границами ±∞, чтобы экстремальные новые значения не терялись), KS-тест (`scipy.stats.ks_2samp`), отчёт `reports/drift_report.json` и графики `reports/figures/drift_psi.png`, `drift_distributions.png`.
- Ветка «дрейфа нет» (`skip_retraining_no_drift`) демонстрируется запуском DAG с `{"current_data_path": "data/current_batch_stable.csv"}`.

### Этап 2. AutoML с PyCaret
- `src/automl.py`: `setup(data=train_df, target="converted", log_experiment=True, experiment_name=...)` → `compare_models(sort="F1", fold=5)` → `finalize_model` → `save_model`.
- PyCaret автоматически сравнивает 14 алгоритмов (Logistic Regression, Random Forest, XGBoost, LightGBM, Extra Trees, Gradient Boosting, KNN, Naive Bayes, LDA, Ridge, Decision Tree, AdaBoost, QDA, SVM, Dummy) с кросс-валидацией; все метрики/параметры пишутся в MLflow благодаря `log_experiment=True`.
- Дополнительно создаётся deployment-run с holdout-метриками, параметрами дрейфа, `sklearn`-моделью (signature + input_example) и локальным `.pkl` из `save_model`.

### Этап 3. Регистрация в MLflow Model Registry
- `src/registry.py` + `src/automl.py`: `mlflow.register_model("runs:/<run_id>/model", "conversion_churn_model")` через Python API.
- Новая версия создаётся в стадии `None`; задача `validate_candidate` проверяет holdout F1 ≥ 0.55, ROC-AUC ≥ 0.70 и превосходство над текущим Production на новых данных, после чего переводит версию в `Staging`.
- `scripts/promote_model.py`: после успешного A/B теста переводит победившего challenger из `Staging` в `Production`, а старую версию — в `Archived` (`archive_existing_versions=True`), с audit-описанием и тегами (accuracy, p-value, дата).

### Этап 4. A/B тест через Flask
- `app.py`:
  - sticky routing: `bucket = int(sha256(salt:user_id)[:12], 16) % 10000 / 10000`, группа B если `bucket < b_share`;
  - `POST /admin/traffic {"b_share": 0.3}` — динамическое изменение доли трафика (сохраняется в `runtime/traffic.json`), `GET /admin/traffic` — текущие доли;
  - `/predict` логирует `request_id`, timestamp, user_id, group, model_name/version/stage, bucket, traffic_split_b, prediction, probability, latency_ms и все входные признаки в `logs/ab_requests.csv`;
  - `/feedback` пишет факт (ground truth) в `logs/ab_feedback.csv`, `revenue = actual * REVENUE_PER_CONVERSION`;
  - `/health`, `/models`, `/stats`, `/admin/reload`.

### Этап 5. Сбор метрик и анализ
- `src/ab_analysis.py` объединяет запросы и feedback по `request_id` в единый enriched-лог (`reports/ab_requests_enriched.csv`), считает:
  - **ML**: Accuracy, Precision, Recall, F1, ROC-AUC, Log loss, confusion matrix, 95% Wilson CI, latency;
  - **Статзначимость**: χ²-тест на правильность (accuracy), χ² на общую конверсию (sanity-check случайности сплита), χ² на целевую конверсию, Welch t-тест на revenue per user, bootstrap 95% CI для разницы accuracy;
  - **Бизнес**: conversion rate, targeted conversion rate (конверсия среди пользователей, получивших оффер), captured conversions, offer cost, net revenue, revenue per user, user engagement (usage_hours, engagement_score);
  - **Решение**: challenger переводится в Production только если accuracy B > accuracy A, χ² p-value < 0.05 и ни одна из ключевых метрик (F1, precision, recall, net revenue) не деградировала.
- Отчёты: `reports/ab_report.json`, `reports/ab_report.md`, `reports/ab_report.html` (dashboard для скриншотов) + графики `reports/figures/ab_*.png`.

## 3. Бизнес-интерпретация метрик

Модель предсказывает вероятность конверсии `converted`. В production положительное предсказание означает показ пользователю персонального оффера со скидкой.

- `REVENUE_PER_CONVERSION = 120` — выручка с одной состоявшейся конверсии;
- `OFFER_DISCOUNT_COST = 15` — стоимость скидки/оффера для каждого пользователя, которому показали оффер (prediction = 1);
- `net revenue per user = actual * 120 − prediction * 15`;
- `targeted conversion rate = TP / (TP + FP)` — доля реальных конверсий среди получивших оффер (бизнес-аналог precision);
- `user engagement` — средние `usage_hours` и `engagement_score` в группе (контроль отсутствия побочных эффектов).

## 4. Конфигурация

Все параметры задаются через `.env` (шаблон — `.env.example`), в Airflow-контейнере пробрасываются через `docker-compose.yml`. Секреты и локальные артефакты (`mlflow/`, `runtime/`, `logs/*.csv`, `.dev-diary/`) в репозиторий не коммитятся.
