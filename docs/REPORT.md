# Отчёт по домашнему заданию №5: ML-процесс от мониторинга до A/B теста

## 1. Цель и постановка

Цель — построить полный production-процесс автоматического переобучения ML-модели при обнаружении data drift: Airflow DAG отслеживает дрейф и условно запускает PyCaret AutoML, модель регистрируется в MLflow Model Registry, проходит офлайн-валидацию и A/B тест через Flask-роутер; по результатам статистического анализа принимается решение о переводе challenger-модели в Production.

**Задача:** бинарная классификация конверсии клиента (`converted`) по 8 числовым признакам: `age`, `tenure_months`, `monthly_spend`, `usage_hours`, `support_calls`, `num_logins`, `discount_rate`, `engagement_score`.

**Данные (синтетические, seed=42):**
- `data/reference_train.csv` — 4000 строк, исходное распределение (используется как reference для drift и для обучения baseline v1);
- `data/current_batch.csv` — 4000 строк с covariate drift (сдвиг средних/распределений по всем признакам) и concept drift (изменение знаков/весов части драйверов конверсии);
- `data/current_batch_stable.csv` — 2000 строк из исходного распределения для демонстрации ветки «дрейфа нет → переобучение не запускается».

## 2. Этап 1. Мониторинг data drift (Airflow + PSI/KS)

DAG `retraining_pipeline` (`dags/retraining_dag.py`, `@daily` + ручной запуск):

```
wait_for_current_data (FileSensor)
  → detect_drift (PSI + KS по каждому признаку)
  → branch_on_drift (max PSI > 0.2?)
      ├─ нет  → skip_retraining_no_drift → pipeline_complete
      └─ да   → retrain_automl (PyCaret + MLflow)
                  → validate_candidate (гейты + сравнение с Production)
                  → branch_on_validation
                      ├─ passed → notify_staging_ready (Staging) → pipeline_complete
                      └─ failed → reject_candidate → pipeline_complete
```

PSI считается по 10 квантильным корзинам эталонного распределения с границами ±∞ (экстремальные значения нового батча не теряются), KS-тест используется как дополнительный статистический сигнал.

**Результат на drifted-батче (`reports/drift_report_drifted.json`):**

| Признак | PSI | KS statistic | KS p-value | Drift? |
|---|---:|---:|---:|---|
| age | 1.0739 | 0.4285 | 0 | YES |
| tenure_months | **4.7774** | 0.5327 | 0 | YES |
| monthly_spend | 1.0247 | 0.4093 | 4.658e-300 | YES |
| usage_hours | 1.0757 | 0.4308 | 0 | YES |
| support_calls | 1.0409 | 0.4397 | 0 | YES |
| num_logins | 1.4995 | 0.4805 | 0 | YES |
| discount_rate | 4.5590 | 0.5615 | 0 | YES |
| engagement_score | 0.7794 | 0.3710 | 2.599e-245 | YES |

`max PSI = 4.7774 (tenure_months) > 0.2` → `drift_detected = True`, `retraining_triggered = True`.

**Контрольный запуск на stable-батче (`reports/drift_report_stable.json`):** `max PSI = 0.0111 (discount_rate) <= 0.2` → `drift_detected = False`; в Airflow задача `retrain_automl` получила статус `skipped`, выполнилась только `skip_retraining_no_drift`. Это подтверждает, что переобучение условное, а не запускается всегда.

## 3. Этап 2–3. AutoML (PyCaret) и регистрация в MLflow Registry

### Baseline v1 (Production)
`scripts/train_baseline.py` обучил модель на `reference_train.csv`: `setup(log_experiment=True)` → `compare_models(sort="F1", fold=5)` → `finalize_model` → `save_model`. Победитель — **LogisticRegression**. Holdout (800 строк): accuracy **0.7175**, precision 0.6557, recall 0.5756, F1 **0.6130**, ROC-AUC **0.7963**. Версия **v1** зарегистрирована в Registry и переведена в **Production**.

### Переобучение v2 (Challenger → Staging)
Задача `retrain_automl` (Airflow) обучила модель на `current_batch.csv` (4000 строк) — том же батче, на котором обнаружен drift. PyCaret сравнил 12 алгоритмов (Logistic Regression, Random Forest, XGBoost, LightGBM, Extra Trees, Gradient Boosting, AdaBoost, KNN, Naive Bayes, LDA, QDA, Decision Tree); все запуски с метриками и гиперпараметрами автоматически залогированы в MLflow благодаря `log_experiment=True`. Лучший алгоритм — **LogisticRegression** (CV F1 0.7325).

Holdout challenger v2 на новых данных (800 строк): accuracy **0.8100**, precision **0.7668**, recall **0.7162**, F1 **0.7406**, ROC-AUC **0.8745**.

Задача `validate_candidate` сравнила challenger с текущим Production на одном holdout:
- champion v1: accuracy 0.6613, precision 0.5340, recall 0.8284, F1 0.6494, ROC-AUC 0.7679;
- challenger v2: accuracy 0.8100, precision 0.7668, recall 0.7162, F1 0.7406, ROC-AUC 0.8745;
- проверки: `f1_above_min` (≥0.55) PASS, `roc_auc_above_min` (≥0.70) PASS, `f1_beats_champion_on_new_data` PASS.
- Версия **v2** переведена в **Staging** с audit-описанием и тегами (`best_algorithm`, `holdout_f1`, `holdout_roc_auc`, `source_data`, `last_transition_reason`).

## 4. Этап 4. Flask A/B-роутер

`app.py` загружает из MLflow Registry две модели: A = Production (v1) и B = Staging (v2).

- **Sticky routing:** `bucket = int(sha256(f"{salt}:{user_id}")[:12], 16) % 10000 / 10000`; пользователь попадает в B, если `bucket < b_share`; один и тот же `user_id` стабильно попадает в одну группу.
- **Динамическое изменение доли трафика:** `POST /admin/traffic {"b_share": 0.3}` / `0.7` / `0.5`; значение сохраняется в `runtime/traffic.json` и применяется к последующим запросам без перезапуска. В демо доля B менялась с 70/30 на 50/50 после первых 800 запросов (видно в истории `traffic_split_b` в логах и отчёте).
- **Логирование:** каждый запрос пишется в `logs/ab_requests.csv`: `request_id`, timestamp, user_id, group, model_name, model_version, model_stage, bucket, traffic_split_b, prediction, probability, latency_ms, features_json. Ground-truth `actual` и `revenue` — в `logs/ab_feedback.csv`.
- Дополнительно: `/health`, `/models`, `/stats`, `/admin/reload`.

В ходе демо отправлено **4001 запрос** (1 проверочный + 4000 из `current_batch.csv`), для всех получен feedback (100% покрытие). Группа A (v1 Production): 1810 запросов, группа B (v2 Staging): 2191 запрос; средняя latency ~4.5 мс.

## 5. Этап 5. Анализ A/B теста

Единый enriched-лог: `reports/ab_requests_enriched.csv`. Отчёты: `reports/ab_report.json`, `reports/ab_report.md`, `reports/ab_report.html`, графики в `reports/figures/ab_*.png`.

### ML-метрики

| Метрика | A: v1 Production | B: v2 Staging | Δ (B − A) |
|---|---:|---:|---:|
| Accuracy | 0.6619 | **0.8010** | **+0.1391** |
| Precision | 0.5292 | **0.7659** | +0.2367 |
| Recall | **0.8080** | 0.6970 | −0.1110 |
| F1-score | 0.6396 | **0.7299** | +0.0903 |
| ROC-AUC | 0.7700 | **0.8782** | +0.1082 |
| Log loss | 0.6769 | **0.4220** | −0.2550 |

- Accuracy 95% Wilson CI: A [0.6398; 0.6833], B [0.7838; 0.8172].
- Разница accuracy (B − A): **+0.1391**, bootstrap 95% CI **[+0.1119; +0.1677]**.
- Confusion matrices: A TN=655, FP=483, FN=129, TP=543; B TN=1166, FP=180, FN=256, TP=589.
- Recall у B ниже, так как champion v1 слишком агрессивно выдавал положительные предсказания (483 ложных срабатывания против 180 у B); при этом precision, F1, accuracy и выручка значительно выросли.

### Статистическая значимость (α = 0.05)

| Тест | Статистика | p-value | Значимо? |
|---|---:|---:|---|
| χ²-тест правильности (A vs B) | χ² = 99.238 | **2.24e-23** | **Да** |
| χ² sanity-check общей конверсии | χ² = 0.873 | 0.350 | Нет (ожидаемо — сплит случайный) |
| χ² targeted conversion (TP vs FP) | χ² = 105.715 | **8.51e-25** | **Да** |
| Welch t-test revenue per user | t = 2.833 | **0.0046** | **Да** |

### Бизнес-метрики

Модель предсказывает конверсию; положительное предсказание = показ персонального оффера. `REVENUE_PER_CONVERSION = 120`, `OFFER_DISCOUNT_COST = 15`, `net revenue per user = actual * 120 − prediction * 15`.

| Метрика | A | B | Δ (B − A) |
|---|---:|---:|---:|
| Conversion rate (факт. конверсия в группе) | 0.3713 | 0.3857 | +0.0144 |
| Targeted conversion rate (конверсия среди получивших оффер) | 0.5292 | **0.7659** | +0.2367 |
| Captured conversions | 543 | **589** | +46 |
| Offer cost total | 15 390 | **11 535** | −3 855 |
| Net revenue total | 65 250 | **89 865** | **+24 615** |
| Revenue per user | 36.05 | **41.02** | +4.97 |
| User engagement (avg usage_hours) | 29.93 | 30.10 | +0.17 |

## 6. Решение и промоушен

Критерий промоушена: accuracy B > accuracy A, χ² p-value < 0.05, F1 улучшился, precision / net revenue / revenue per user не хуже, баланс трафика корректен. Все проверки выполнены → **winner = B, promote_to_production = true**.

`scripts/promote_model.py` перевёл `conversion_churn_model` **v2 → Production**, а старую версию **v1 → Archived**; в описание и теги версии записаны accuracy A/B, Δ accuracy, p-value, F1 и дата промоушена (`reports/promotion_record.json`). После `POST /admin/reload` Flask-роутер загрузил Production v2 (Staging пуст, fallback на A).

## 7. Выводы и ограничения

- Пайплайн полностью автоматизирован: обнаружение дрейфа → переобучение → валидация → регистрация → A/B тест → промоушен; ручных шагов внутри DAG нет.
- Переобучение действительно условное: на drifted-батче оно запускается, на stable-батче задача пропускается.
- Новая модель v2 значимо превосходит champion v1 по accuracy (+13.9 п.п., p < 0.05), F1 (+0.090), ROC-AUC (+0.108) и бизнес-эффекту (+37.7% net revenue, +23.7 п.п. targeted conversion), при этом снижая стоимость офферов.
- Ограничения учебного стенда: синтетические данные; один статический holdout для офлайн-валидации; Airflow запускается в standalone-режиме с SequentialExecutor; реальные webhooks/алерты заменены записью в `reports/notifications.jsonl` (точка расширения — `NOTIFY_WEBHOOK_URL`); для production-нагрузки имеет смысл вынести артефакты в S3/MinIO, а метаданные — в управляемую БД и добавить мониторинг drift в реальном времени.
