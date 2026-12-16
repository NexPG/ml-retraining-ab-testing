"""Promote the winning challenger from Staging to Production based on A/B report.

Usage:
    python scripts/promote_model.py                # reads reports/ab_report.json
    python scripts/promote_model.py --force        # override decision (for demos only)
"""
from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.config import settings  # noqa: E402
from src.registry import (  # noqa: E402
    configure_mlflow,
    list_model_versions,
    set_version_tags,
    transition_stage,
)


def promote_from_report(report: dict, force: bool = False) -> dict:
    decision = report["decision"]
    if not decision["promote_to_production"] and not force:
        raise RuntimeError("A/B decision does not approve promotion of challenger B.")

    model_name = report["version_map"]["B"]["model_name"]
    new_version = str(report["version_map"]["B"]["model_version"])
    old_version = str(report["version_map"]["A"]["model_version"])
    tests = report["statistical_tests"]
    diff = report["differences_b_minus_a"]
    reason = (
        f"A/B test passed: challenger v{new_version} vs champion v{old_version}, "
        f"accuracy {report['groups']['A']['accuracy']:.4f} -> {report['groups']['B']['accuracy']:.4f} "
        f"(+{diff['accuracy']:.4f}), chi-square p={tests['accuracy_chi_square_correctness']['p_value']:.4g}, "
        f"F1 {report['groups']['A']['f1']:.4f} -> {report['groups']['B']['f1']:.4f}. "
        f"Promoted to Production; previous champion v{old_version} archived."
    )

    set_version_tags(
        model_name,
        new_version,
        {
            "ab_winner": "B",
            "ab_accuracy_a": report["groups"]["A"]["accuracy"],
            "ab_accuracy_b": report["groups"]["B"]["accuracy"],
            "ab_accuracy_diff": diff["accuracy"],
            "ab_chi2_pvalue": tests["accuracy_chi_square_correctness"]["p_value"],
            "ab_promoted_at": datetime.now(timezone.utc).isoformat(),
        },
    )
    result = transition_stage(
        model_name,
        new_version,
        "Production",
        archive_existing_versions=True,
        reason=reason,
    )
    # Explicitly make sure the old champion is Archived even if archive_existing_versions
    # behaved unexpectedly.
    configure_mlflow()
    versions = list_model_versions(model_name)
    for v in versions:
        if v["version"] == old_version and v["stage"] != "Archived":
            transition_stage(model_name, old_version, "Archived", archive_existing_versions=False,
                             reason=f"Replaced by new Production version v{new_version} after successful A/B test.")

    record = {
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "promotion": result,
        "model_versions_after": list_model_versions(model_name),
        "evidence": {
            "accuracy_a": report["groups"]["A"]["accuracy"],
            "accuracy_b": report["groups"]["B"]["accuracy"],
            "accuracy_diff": diff["accuracy"],
            "chi_square_p_value": tests["accuracy_chi_square_correctness"]["p_value"],
            "f1_a": report["groups"]["A"]["f1"],
            "f1_b": report["groups"]["B"]["f1"],
            "net_revenue_a": report["groups"]["A"]["business"]["net_revenue_total"],
            "net_revenue_b": report["groups"]["B"]["business"]["net_revenue_total"],
        },
    }
    out = settings.resolve_path("reports/promotion_record.json")
    out.write_text(json.dumps(record, indent=2, ensure_ascii=False), encoding="utf-8")

    print("=" * 72)
    print(f"PROMOTION COMPLETE: {model_name} v{new_version} -> Production")
    print(f"Old champion v{old_version} -> Archived")
    print(f"Reason: {reason}")
    print("Registry versions after promotion:")
    for v in record["model_versions_after"]:
        print(f"  v{v['version']:>2}  stage={v['stage']:<10} run_id={v['run_id']}")
    print(f"Promotion record saved to {out}")
    print("=" * 72)
    return record


def main() -> None:
    parser = argparse.ArgumentParser(description="Promote challenger model after successful A/B test")
    parser.add_argument("--report", default="reports/ab_report.json")
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()
    report_path = settings.resolve_path(args.report)
    report = json.loads(report_path.read_text(encoding="utf-8"))
    promote_from_report(report, force=args.force)


if __name__ == "__main__":
    main()
