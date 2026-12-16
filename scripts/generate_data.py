"""Regenerate the synthetic reference / drifted / stable datasets."""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.data import write_datasets  # noqa: E402


def main() -> None:
    paths = write_datasets(seed=42)
    print("Datasets generated:")
    for name, path in paths.items():
        print(f"  {name:9s} -> {path}")


if __name__ == "__main__":
    main()
