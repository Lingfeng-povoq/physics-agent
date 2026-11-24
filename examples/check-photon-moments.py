"""Compare one completed photon case with saved member values and Table 3.1.

Usage: python examples/check-photon-moments.py RUN_DIRECTORY
This case checker does not turn failed physical/tail diagnostics into passes.
"""

import csv
import hashlib
import json
from pathlib import Path
import sys


def check(run):
    repository = Path(__file__).resolve().parents[1]
    run = Path(run)
    manifest = json.loads((run / "manifest.json").read_text())
    if manifest["status"] != "completed":
        raise ValueError("The moment calculation did not complete")
    expected_task = json.loads((repository / "configs/photon-moments-v1.json").read_text())
    if json.loads((run / "task.json").read_text()) != expected_task:
        raise ValueError("Run configuration differs from the registered photon case")
    for artifact in manifest["artifacts"]:
        path = run / artifact["path"]
        if len(path.read_bytes()) != artifact["bytes"] or hashlib.sha256(path.read_bytes()).hexdigest() != artifact["sha256"]:
            raise ValueError(f"Changed or missing run artifact: {path}")
    rows = list(csv.DictReader((run / "members.csv").open()))
    reference = json.loads((repository / "tests/fixtures/photon-moment-members.json").read_text())
    summaries = json.loads((run / "summary.json").read_text())
    checks, reference_checks = [], []
    targets = [.229, .420, .421]
    for group, central_target in zip(reference["groups"], targets):
        prefix = "photon-nnpdf" if group["error_type"] == "replicas" else "photon-lux"
        selected = sorted([r for r in rows if r["moment"] == prefix and r["pdf"] == group["pdf"] and float(r["Q_GeV"]) == group["Q_GeV"]],
                          key=lambda r: int(r["member"]))
        if [int(r["member"]) for r in selected] != list(range(len(group["values"]))):
            raise ValueError("Missing or duplicated photon member results")
        difference = max(abs(float(r["value"])-old) for r, old in zip(selected, group["values"]))
        checks.append({"pdf": group["pdf"], "Q_GeV": group["Q_GeV"], "members": len(selected),
                       "max_absolute_difference": difference, "atol": 1e-7, "passed": difference <= 1e-7})
        summary = next(s for s in summaries if s["moment"] == prefix and s["Q_GeV"] == group["Q_GeV"])["value"]
        for field, target in (("central", central_target), ("error", .003)):
            value = 100*summary[field]
            reference_checks.append({"pdf": group["pdf"], "Q_GeV": group["Q_GeV"], "quantity": field,
                                     "computed_percent": value, "reference_percent": target,
                                     "atol_percentage_points": .00052, "passed": abs(value-target) <= .00052})
    diagnostics = json.loads((run / "diagnostics.json").read_text())
    return {"member_regression": checks, "table_3_1": reference_checks,
            "reference_passed": all(c["passed"] for c in reference_checks),
            "member_regression_passed": all(c["passed"] for c in checks),
            "numerical_passed": diagnostics["numerical_passed"],
            "native_statistics_passed": diagnostics["native_statistics_passed"],
            "requested_tail_checks_passed": diagnostics["requested_tail_checks_passed"],
            "requested_physical_checks_passed": diagnostics["requested_physical_checks_passed"]}


if __name__ == "__main__":
    result = check(sys.argv[1])
    print(json.dumps(result, indent=2, allow_nan=False))
    sys.exit(0 if all(result[k] for k in ("reference_passed", "member_regression_passed", "numerical_passed", "native_statistics_passed")) else 1)
