"""Train and register the initial Production baseline model (v1) on reference data."""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.automl import train_baseline  # noqa: E402


if __name__ == "__main__":
    result = train_baseline()
    print(f"Baseline done: {result['model_name']} v{result['model_version']} stage={result['stage']}")
