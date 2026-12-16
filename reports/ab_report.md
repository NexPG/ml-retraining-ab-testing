# Отчёт по A/B тестированию моделей

Дата анализа (UTC): 2026-12-16T09:01:38.865740+00:00

## 1. Конфигурация эксперимента

- Всего запросов: **4001**, уникальных пользователей: **4000**
- Запросов с ground-truth feedback: **4001** (100.0%)
- Группа A (champion, Production): **v1**, запросов 1810, с метками 1810
- Группа B (challenger, Staging): **v2**, запросов 2191, с метками 2191
- Маршрутизация: sticky hash(user_id + salt); доли трафика B, встречавшиеся в логах: [0.5, 0.7]
- Экономика: выручка с конверсии 120.0, стоимость оффера 15.0

## 2. ML-метрики

| Метрика | A (Production) | B (Staging) | Δ (B − A) |
|---|---:|---:|---:|
| Accuracy | 0.6619 | 0.8010 | +0.1391 |
| Precision | 0.5292 | 0.7659 | +0.2367 |
| Recall | 0.8080 | 0.6970 | -0.1110 |
| F1-score | 0.6396 | 0.7299 | +0.0903 |
| ROC-AUC | 0.7700 | 0.8782 | +0.1082 |
| Log loss | 0.6769 | 0.4220 | -0.2550 |

- Accuracy 95% Wilson CI: A [0.6398; 0.6833], B [0.7838; 0.8172]
- Разница accuracy (B − A): **+0.1391**, bootstrap 95% CI **[+0.1119; +0.1677]**
- Average latency: A 4.54 ms, B 4.53 ms

### Confusion matrices

| Группа | TN | FP | FN | TP |
|---|---:|---:|---:|---:|
| A | 655 | 483 | 129 | 543 |
| B | 1166 | 180 | 256 | 589 |

## 3. Статистическая значимость

- **Chi-square (correctness A vs B)**: χ² = 99.238277, p-value = **2.24e-23**, significant = **True** (α = 0.05)
  - Таблица: A [correct=1198, wrong=612], B [correct=1755, wrong=436]
- **Chi-square (sanity: overall conversion rate)**: χ² = 0.872875, p-value = **0.3502**, significant = False (ожидаемо не значимо — трафик разделён случайно)
- **Chi-square (targeted conversion among predicted positives)**: χ² = 105.715353, p-value = **8.51e-25**, significant = True
- **Welch t-test (revenue per user)**: t = 2.833033, p-value = **0.004635**, significant = True; mean A = 36.049724, mean B = 41.015518, diff = +4.9658

## 4. Бизнес-метрики

| Метрика | A | B | Δ (B − A) |
|---|---:|---:|---:|
| Conversion rate (факт. конверсия в группе) | 0.3713 | 0.3857 | +0.0144 |
| Targeted conversion rate (конверсия среди получивших оффер) | 0.5292 | 0.7659 | +0.2367 |
| Captured conversions | 543 | 589 | +46 |
| Offer cost total | 15390.0 | 11535.0 | -3855.0 |
| Net revenue total | 65250.0 | 89865.0 | +24615.0 |
| Revenue per user | 36.050 | 41.016 | +4.966 |
| User engagement (avg usage_hours) | 29.93 | 30.10 | +0.17 |

## 5. Вывод и решение

- **Winner:** `B`
- **Promote challenger B to Production:** `True`
- Критерий: B accuracy > A accuracy AND chi-square p < 0.05 AND B F1 better, precision/net revenue/revenue per user not worse, traffic balance OK

- Challenger B (v2) statistically significantly improves accuracy: 0.6619 → 0.8010 (Δ=+0.1391, 95% bootstrap CI [+0.1119, +0.1677], chi-square p=2.239e-23 < 0.05).
- F1 0.6396 → 0.7299 (+0.0903), precision 0.5292 → 0.7659 (+0.2367). Recall changed 0.8080 → 0.6970: champion over-targeted low-intent users (many false positives); the precision/revenue gain outweighs this trade-off.
- Business impact: net revenue 65250 → 89865 (+41.02 per user), targeted conversion rate 52.92% → 76.59%.
- Random split sanity check passed: overall conversion rates between groups are not significantly different.

### Проверки (checks)

- [x] `b_accuracy_better`
- [x] `accuracy_diff_significant_chi2`
- [x] `b_f1_better`
- [x] `b_precision_not_worse`
- [x] `b_net_revenue_not_worse`
- [x] `b_revenue_per_user_not_worse`
- [x] `traffic_balance_ok`

**Решение:** новая модель v2 может быть переведена из Staging в Production, старая Production-версия v1 переводится в Archived. Перевод выполняется скриптом `scripts/promote_model.py` (python-API MLflow Registry).
