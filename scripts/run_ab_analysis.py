"""Run A/B analysis and optionally promote winner to Production."""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.ab_analysis import analyze_logs, print_summary  # noqa: E402
from scripts.promote_model import promote_from_report  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(description="Analyze A/B logs and build report")
    parser.add_argument("--promote", action="store_true", help="Promote winner B if decision allows")
    args = parser.parse_args()

    report = analyze_logs(save_artifacts=True)
    print_summary(report)
    print(f"Report saved: {report['artifacts']['report_html']}")
    if args.promote:
        if report["decision"]["promote_to_production"]:
            promote_from_report(report)
        else:
            print("Promotion skipped: A/B decision says challenger did not win.")


if __name__ == "__main__":
    main()
