"""Send production-like traffic to the Flask A/B router and report ground truth.

For every row of the dataset (default: drifted current_batch.csv) the script:
1. POST /predict with user_id + features;
2. POST /feedback with the real label (simulating delayed ground truth).

It can also dynamically change the B traffic share mid-run to demonstrate
runtime reconfiguration of the router.
"""
from __future__ import annotations

import argparse
import json
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import pandas as pd
import requests
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.config import FEATURE_COLUMNS, settings  # noqa: E402

_thread_local = threading.local()


def _session() -> requests.Session:
    sess = getattr(_thread_local, "session", None)
    if sess is None:
        sess = requests.Session()
        retry = Retry(total=3, backoff_factor=0.2, status_forcelist=[502, 503, 504])
        adapter = HTTPAdapter(max_retries=retry, pool_connections=16, pool_maxsize=16)
        sess.mount("http://", adapter)
        _thread_local.session = sess
    return sess


def _send_one(base_url: str, row: dict, target_column: str, send_feedback: bool) -> dict:
    payload = {"user_id": row["user_id"], "features": {f: float(row[f]) for f in FEATURE_COLUMNS}}
    r = _session().post(f"{base_url}/predict", json=payload, timeout=30)
    r.raise_for_status()
    resp = r.json()
    if send_feedback:
        fb = _session().post(
            f"{base_url}/feedback",
            json={"request_id": resp["request_id"], "actual": int(row[target_column])},
            timeout=30,
        )
        fb.raise_for_status()
    return resp


def main() -> None:
    parser = argparse.ArgumentParser(description="Simulate A/B traffic with feedback")
    parser.add_argument("--url", default="http://127.0.0.1:8000")
    parser.add_argument("--data", default=str(settings.current_data_path))
    parser.add_argument("--limit", type=int, default=0, help="0 = all rows")
    parser.add_argument("--offset", type=int, default=0)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--b-share", type=float, default=None, help="Set B traffic share before run")
    parser.add_argument("--change-split-at", type=int, default=0, help="Change B share after N requests")
    parser.add_argument("--new-b-share", type=float, default=0.5)
    parser.add_argument("--no-feedback", action="store_true")
    args = parser.parse_args()

    base_url = args.url.rstrip("/")
    data_path = settings.resolve_path(args.data)
    df = pd.read_csv(data_path)
    if args.offset:
        df = df.iloc[args.offset:]
    if args.limit:
        df = df.head(args.limit)
    df = df.reset_index(drop=True)
    print(f"Loaded {len(df)} rows from {data_path}")

    health = requests.get(f"{base_url}/health", timeout=10)
    print(f"Router health: HTTP {health.status_code} ({health.json().get('status')})")
    models = requests.get(f"{base_url}/models", timeout=10).json()
    print(f"A (Production): {models['A'].get('version')} | B (Staging): {models['B'].get('version')}")

    if args.b_share is not None:
        res = requests.post(f"{base_url}/admin/traffic", json={"b_share": args.b_share}, timeout=10)
        res.raise_for_status()
        print(f"Traffic split set: {json.dumps(res.json())}")

    split_changed = False
    counts = {"A": 0, "B": 0}
    version_counts: dict[tuple[str, str], int] = {}
    t0 = time.time()
    done = 0
    with ThreadPoolExecutor(max_workers=max(1, args.workers)) as pool:
        batch_size = min(200, max(1, len(df)))
        for start in range(0, len(df), batch_size):
            batch = df.iloc[start : start + batch_size].to_dict(orient="records")
            futures = [
                pool.submit(_send_one, base_url, row, settings.target_column, not args.no_feedback)
                for row in batch
            ]
            for fut in as_completed(futures):
                resp = fut.result()
                group = resp["group"]
                counts[group] = counts.get(group, 0) + 1
                key = (group, str(resp["model_version"]))
                version_counts[key] = version_counts.get(key, 0) + 1
                done += 1
            if args.change_split_at and not split_changed and done >= args.change_split_at:
                res = requests.post(
                    f"{base_url}/admin/traffic",
                    json={"b_share": args.new_b_share},
                    timeout=10,
                )
                res.raise_for_status()
                print(f"DYNAMIC SPLIT CHANGE at {done} requests: {json.dumps(res.json())}")
                split_changed = True
            if done % 500 == 0 or done == len(df):
                elapsed = time.time() - t0
                print(f"  sent {done}/{len(df)} requests ({done/elapsed:.1f} req/s) counts={counts}")

    elapsed = time.time() - t0
    stats = requests.get(f"{base_url}/stats", timeout=10).json()
    print("=" * 70)
    print(f"Traffic simulation finished: {done} requests in {elapsed:.1f}s ({done/elapsed:.1f} req/s)")
    print(f"Group counts (this run): {counts}")
    print(f"Group/model-version counts: {version_counts}")
    print(f"Router /stats: {json.dumps(stats, ensure_ascii=False)}")
    print("=" * 70)


if __name__ == "__main__":
    main()
