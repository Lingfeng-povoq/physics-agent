"""Validate the scientific task before importing expensive numerical packages."""

import json
import math
from pathlib import Path
import re


class TaskError(ValueError):
    pass


def require(condition, message):
    if not condition:
        raise TaskError(message)


def number(value):
    return type(value) in (int, float) and math.isfinite(value)


def load_task(path):
    with Path(path).open() as stream:
        task = json.load(stream, parse_constant=lambda value: (_ for _ in ()).throw(TaskError(value)))
    validate_task(task)
    return task


def validate_task(task):
    require(isinstance(task, dict), "Task must be an object")
    required = {"schema_version", "name", "objective", "reference", "backend", "inputs", "execution", "validation", "assets"}
    require(set(task) == required, f"Task keys must be exactly {sorted(required)}")
    require(type(task["schema_version"]) is int and task["schema_version"] == 1, "Unsupported schema_version")
    require(isinstance(task["name"], str) and re.fullmatch(r"[a-z0-9][a-z0-9-]{0,79}", task["name"]), "Invalid task name")
    require(isinstance(task["objective"], str) and bool(task["objective"].strip()), "An objective is required")
    require(isinstance(task["reference"], dict) and all(task["reference"].get(k) for k in ["url", "target", "scope"]), "Reference needs url, target and scope")
    require(task["backend"] in {"pdf_compare", "dataset_chi2"}, "Unsupported backend; no automatic fit implementation yet")
    inp = task["inputs"]
    require(isinstance(inp, dict), "inputs must be an object")
    require(isinstance(inp.get("pdfs"), list) and 1 <= len(inp["pdfs"]) <= 4, "Supply one to four PDF names")
    require(all(isinstance(p, str) and re.fullmatch(r"[A-Za-z0-9_+-]+", p) for p in inp["pdfs"]), "Invalid PDF name")
    require(len(set(inp["pdfs"])) == len(inp["pdfs"]), "PDF names must be distinct")
    if task["backend"] == "pdf_compare":
        require(set(inp) == {"pdfs", "Q_GeV", "flavours", "x"}, "Unexpected PDF comparison input")
        require(number(inp["Q_GeV"]) and inp["Q_GeV"] > 0, "Q_GeV must be positive; this interface takes Q, not Q squared")
        flavours = inp["flavours"]
        require(isinstance(flavours, list) and 1 <= len(flavours) <= 12, "Supply flavour PDG IDs")
        require(all(type(p) is int and p in {-5,-4,-3,-2,-1,1,2,3,4,5,21} for p in flavours), "Unsupported flavour")
        require(len(set(flavours)) == len(flavours), "Flavours must be distinct")
        x = inp["x"]
        require(isinstance(x, dict) and set(x) == {"min", "max", "points"}, "x needs min, max, points")
        require(number(x["min"]) and number(x["max"]) and 0 < x["min"] < x["max"] < 1, "Require 0 < xmin < xmax < 1")
        require(type(x["points"]) is int and 3 <= x["points"] <= 1001, "Use 3 to 1001 logarithmic x points")
    else:
        require(set(inp) == {"pdfs", "dataset_input", "theoryid", "use_cuts", "use_t0"}, "Unexpected chi2 input")
        require(len(inp["pdfs"]) == 1, "The dataset backend takes one PDF set")
        require(isinstance(inp["dataset_input"], dict) and isinstance(inp["dataset_input"].get("dataset"), str), "Specify dataset_input.dataset")
        require(set(inp["dataset_input"]) <= {"dataset", "variant", "cfac"}, "Unsupported dataset input field")
        require(type(inp["theoryid"]) is int and inp["theoryid"] > 0, "Specify a positive theoryid")
        require(inp["use_cuts"] in {"nocuts", "internal"}, "Unsupported cuts policy")
        require(inp["use_t0"] is False, "This first backend implements experimental covariance with use_t0=false only")
    execution = task["execution"]
    require(isinstance(execution, dict) and set(execution) == {"timeout_seconds", "threads", "versions"}, "Invalid execution fields")
    require(type(execution["timeout_seconds"]) is int and 1 <= execution["timeout_seconds"] <= 3600, "Timeout must be 1 to 3600 seconds")
    require(type(execution["threads"]) is int and 1 <= execution["threads"] <= 16, "threads must be 1 to 16")
    require(isinstance(execution["versions"], dict) and set(execution["versions"]) == {"nnpdf", "lhapdf"}, "Pin nnpdf and lhapdf versions")
    require(all(isinstance(v, str) and v for v in execution["versions"].values()), "Version pins must be strings")
    checks = task["validation"]
    require(isinstance(checks, dict) and set(checks) == {"native_rtol", "native_atol", "expected"}, "Invalid validation fields")
    for key in ["native_rtol", "native_atol"]:
        require(number(checks[key]) and 0 <= checks[key] <= 1e-4, "Native tolerance must be finite and between 0 and 1e-4")
    require(isinstance(checks["expected"], dict), "expected must be a mapping of named published quantities")
    for key, spec in checks["expected"].items():
        require(isinstance(spec, dict) and set(spec) == {"value", "atol"}, f"Invalid reference quantity {key}")
        require(number(spec["value"]) and number(spec["atol"]) and spec["atol"] >= 0, f"Invalid reference tolerance {key}")
    require(isinstance(task["assets"], list), "assets must be a list")
    for asset in task["assets"]:
        require(set(asset) == {"name", "url", "sha256", "destination", "archive_root", "select", "max_bytes", "max_expanded_bytes"}, "Invalid asset fields")
        require(re.fullmatch(r"[A-Za-z0-9_.-]+", asset["name"]) is not None, "Invalid archive filename")
        require(re.fullmatch(r"[0-9a-f]{64}", asset["sha256"]) is not None, "Assets require a SHA256 pin")
        require(asset["url"].startswith("https://"), "Assets require HTTPS")
        require(asset["destination"] in {"pdfsets", "nnpdf/theories"}, "Unsupported asset destination")
        require(re.fullmatch(r"[A-Za-z0-9_+-]+", asset["archive_root"]) is not None, "Invalid archive root")
        require(isinstance(asset["select"], str), "select must be an explicit filename substring, or empty for all files")
        for key in ["max_bytes", "max_expanded_bytes"]:
            require(type(asset[key]) is int and 0 < asset[key] <= 4 * 1024**3, "Asset budget must be positive and <=4 GiB")
    require(len({a["name"] for a in task["assets"]}) == len(task["assets"]), "Duplicate asset filenames")
    return task


def compare_reference(metrics, expected):
    checks = {}
    for name, spec in expected.items():
        actual = metrics.get(name)
        passed = number(actual) and abs(actual - spec["value"]) <= spec["atol"]
        checks[name] = {"actual": actual, **spec, "passed": bool(passed)}
    return {"status": "not_assessed" if not checks else ("passed" if all(c["passed"] for c in checks.values()) else "failed"), "checks": checks}
