"""Lightweight notification helper used by the Airflow DAG.

In a real production setup this would send a Slack/Teams webhook or trigger
MLflow webhook.  For the homework it writes a notification record to
reports/notifications.jsonl and optionally POSTs to NOTIFY_WEBHOOK_URL.
"""
from __future__ import annotations

import json
import os
from datetime import datetime, timezone

import requests

from src.config import REPORTS_DIR


def send_notification(event: str, payload: dict) -> dict:
    record = {
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "event": event,
        **payload,
    }
    out = REPORTS_DIR / "notifications.jsonl"
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("a", encoding="utf-8") as f:
        f.write(json.dumps(record, ensure_ascii=False) + "\n")

    webhook = os.getenv("NOTIFY_WEBHOOK_URL", "").strip()
    if webhook:
        try:
            requests.post(webhook, json=record, timeout=5)
        except Exception as exc:  # pragma: no cover
            print(f"[notify] webhook failed: {exc}")

    print(f"[notify] {event}: {json.dumps(payload, ensure_ascii=False)}")
    return record
