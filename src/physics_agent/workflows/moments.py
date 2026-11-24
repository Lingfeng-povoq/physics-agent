"""Offline, member-resolved moments of locally installed LHAPDF grids.

This is a separate scientific operation, not a replacement for the frozen
validphys benchmark contract. References and their tolerances live in studies.
"""

import csv
import importlib
import json
import math
from pathlib import Path
import platform
import re

from physics_agent.state.records import files_record, now, sha256, write_json
from physics_agent.tools.pdf_moments import Moment, grid_x_knots, integrate_moment
from physics_agent.tools.pdf_statistics import ERROR_TYPES, ONE_SIGMA_CL, summarize_members


def _keys(value, required, optional=()):
    if not isinstance(value, dict) or set(value) - set(required) - set(optional) or set(required) - set(value):
        raise ValueError(f"Expected keys {sorted(required)}, optional {sorted(optional)}; got {value!r}")


def _number(value, label, minimum=None):
    if type(value) not in (int, float) or not math.isfinite(value) or (minimum is not None and value < minimum):
        raise ValueError(f"Invalid {label}: {value!r}")
    return value


def load_moment_task(path):
    task = json.loads(Path(path).read_text())
    _keys(task, {"schema_version", "name", "pdf_sets", "moments", "numerics", "statistics", "positivity"}, {"lhapdf_version"})
    if type(task["schema_version"]) is not int or task["schema_version"] != 1:
        raise ValueError("Unsupported moment task schema")
    if not isinstance(task["name"], str) or not task["name"].strip():
        raise ValueError("Task name must be nonempty")
    if task["positivity"] not in ("native", "signed"):
        raise ValueError("positivity must be native or signed")
    if "lhapdf_version" in task and not isinstance(task["lhapdf_version"], str):
        raise ValueError("lhapdf_version must be a string")
    sets = task["pdf_sets"]
    if not isinstance(sets, list) or not sets:
        raise ValueError("Supply at least one PDF set")
    for item in sets:
        _keys(item, {"name", "data_version"})
        if not isinstance(item["name"], str) or not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.+-]*", item["name"]):
            raise ValueError("Use a local LHAPDF set name, not a path")
        if type(item["data_version"]) is not int or item["data_version"] < 0:
            raise ValueError("Pin the PDF DataVersion as a nonnegative integer")
    names = {item["name"] for item in sets}
    if len(names) != len(sets):
        raise ValueError("Duplicate PDF sets")
    numerics = task["numerics"]
    _keys(numerics, {"absolute_tolerance", "relative_tolerance", "panels_per_decade", "linear_panels"})
    for key in ("absolute_tolerance", "relative_tolerance"):
        _number(numerics[key], key, 0)
    if numerics["absolute_tolerance"] == numerics["relative_tolerance"] == 0:
        raise ValueError("A nonzero numerical tolerance is required")
    if type(numerics["panels_per_decade"]) is not int or not 1 <= numerics["panels_per_decade"] <= 1000:
        raise ValueError("Use 1..1000 log panels per decade")
    if type(numerics["linear_panels"]) is not int or not 2 <= numerics["linear_panels"] <= 4096 or numerics["linear_panels"] % 2:
        raise ValueError("Use an even 2..4096 Simpson panel count")
    _keys(task["statistics"], {"replica_ddof", "confidence_level"})
    stats = task["statistics"]
    _number(stats["confidence_level"], "confidence_level")
    # Validate the statistics even before loading a PDF; the actual error type
    # and its native CL are obtained from that set, never from a filename.
    summarize_members([1, 2, 3], "hessian", **stats)
    if not isinstance(task["moments"], list) or not task["moments"]:
        raise ValueError("Supply at least one moment")
    labels = set()
    for item in task["moments"]:
        _keys(item, {"name", "pdf", "flavours", "order", "scales_GeV", "x_min", "x_max", "extrapolation", "cutoffs"},
              {"tail_budget", "physical_check"})
        if not isinstance(item["name"], str) or not item["name"].strip() or item["name"] in labels:
            raise ValueError("Moment names must be nonempty and unique")
        labels.add(item["name"])
        if item["pdf"] not in names:
            raise ValueError("Moment refers to an undeclared PDF set")
        if item["flavours"] == "all":
            coefficients = {21: 1.0}  # domain validation only; resolve actual IDs at runtime
        else:
            if not isinstance(item["flavours"], dict) or not item["flavours"]:
                raise ValueError("flavours must be a PDG-coefficient object or 'all'")
            coefficients = {}
            for pid, coefficient in item["flavours"].items():
                if not re.fullmatch(r"-?[1-9][0-9]*", pid):
                    raise ValueError("Use canonical nonzero PDG IDs; the gluon is 21")
                coefficients[int(pid)] = coefficient
        scales = item["scales_GeV"]
        if not isinstance(scales, list) or not scales or len(set(scales)) != len(scales):
            raise ValueError("Scales must be a nonempty list without duplicates")
        if not isinstance(item["cutoffs"], list):
            raise ValueError("cutoffs must be a list")
        for q in scales:
            Moment(coefficients, item["order"], q, item["x_min"], item["x_max"], item["extrapolation"], tuple(item["cutoffs"]))
        if "tail_budget" in item:
            _number(item["tail_budget"], "tail_budget", 0)
        if "physical_check" in item:
            _keys(item["physical_check"], {"target", "atol"})
            _number(item["physical_check"]["target"], "physical target")
            _number(item["physical_check"]["atol"], "physical tolerance", 0)
    if {item["pdf"] for item in task["moments"]} != names:
        raise ValueError("Every declared set must be used")
    return task


def _value(obj, name):
    value = getattr(obj, name)
    return value() if callable(value) else value


def _file(path):
    return {"path": str(path), "bytes": path.stat().st_size, "sha256": sha256(path)}


def _evaluate(task, output, lhapdf, paths):
    """Run using native LHAPDF; caller restores process-global search paths."""
    lhapdf.setPaths(paths)
    version = lhapdf.version()
    if task.get("lhapdf_version", version) != version:
        raise ValueError(f"Expected LHAPDF {task['lhapdf_version']}, found {version}")
    identity = {"lhapdf": version, "python": platform.python_version(), "search_paths": paths,
                "positivity": task["positivity"], "sets": [], "configuration_files": []}
    for path in paths:
        config = Path(path) / "lhapdf.conf"
        if config.is_file():
            identity["configuration_files"].append(_file(config))
    inputs_path = output / "inputs.json"
    write_json(inputs_path, identity)
    summaries, checks = [], []
    fields = ["moment", "pdf", "Q_GeV", "member", "value", "gauss4", "linear_simpson", "in_grid",
              "below_grid", "above_grid", "outside_grid", "quadrature_error_estimate",
              "segment_absolute_error_sum", "segments", "evaluations", "cutoff_values"]
    with (output / "members.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        for specification in task["pdf_sets"]:
            name = specification["name"]
            directory = next((Path(root) / name for root in paths if (Path(root) / name / f"{name}.info").is_file()), None)
            if directory is None:
                raise FileNotFoundError(f"Local PDF set {name} is missing; prepare it before running moments")
            pdfset = lhapdf.getPDFSet(name)
            error_type, count = _value(pdfset, "errorType"), _value(pdfset, "size")
            data_version = _value(pdfset, "dataversion")
            native_cl = _value(pdfset, "errorConfLevel") if error_type != "replicas" else None
            if error_type not in ERROR_TYPES:
                raise ValueError(f"Unsupported error type {error_type!r}; compound/custom prescriptions are not inferred")
            if data_version != specification["data_version"]:
                raise ValueError(f"DataVersion mismatch for {name}: {data_version}")
            summarize_members([1.0] * count, error_type, native_confidence_level=native_cl, **task["statistics"])
            member_files = [directory / f"{name}_{i:04d}.dat" for i in range(count)]
            record = {"name": name, "data_version": data_version, "error_type": error_type, "members": count,
                      "native_confidence_level": native_cl,
                      "files": [_file(p) for p in [directory / f"{name}.info", *member_files]], "member_metadata": []}
            identity["sets"].append(record)
            write_json(inputs_path, identity)
            selected = [item for item in task["moments"] if item["pdf"] == name]
            groups = {(item["name"], q): [] for item in selected for q in item["scales_GeV"]}
            for member, member_file in enumerate(member_files):
                # The module factory translates native exceptions to Python;
                # PDFSet.mkPDF in the 6.5.4 binding lacks that exception guard.
                pdf = lhapdf.mkPDF(name, member)
                info = pdf.info()
                expected_type = "central" if member == 0 else ("replica" if error_type == "replicas" else "error")
                if _value(pdf, "type") != expected_type:
                    raise ValueError(f"Unexpected member type for {name}/{member}")
                native_force = int(info.get_entry("ForcePositive", 0))
                if task["positivity"] == "signed":
                    # In the 6.5.x Python binding there is no setForcePositive.
                    # Set metadata on this freshly loaded member BEFORE its
                    # first xfxQ call; the native C++ getter caches it lazily.
                    info.set_entry("ForcePositive", 0)
                flavours = pdf.flavors()
                bounds = {"grid_x_min": _value(pdf, "xMin"), "grid_x_max": _value(pdf, "xMax"),
                          "q_min": math.sqrt(_value(pdf, "q2Min")), "q_max": math.sqrt(_value(pdf, "q2Max"))}
                record["member_metadata"].append({"member": member, "flavours": flavours, **bounds,
                    "native_force_positive": native_force, "effective_force_positive": int(info.get_entry("ForcePositive", 0)),
                    "interpolator": info.get_entry("Interpolator", "logcubic"),
                    "extrapolator": info.get_entry("Extrapolator", "continuation")})
                knots = grid_x_knots(member_file)
                for item in selected:
                    coefficients = ({pid: 1.0 for pid in flavours} if item["flavours"] == "all" else
                                    {int(pid): c for pid, c in item["flavours"].items()})
                    for q in item["scales_GeV"]:
                        moment = Moment(coefficients, item["order"], q, item["x_min"], item["x_max"], item["extrapolation"], tuple(item["cutoffs"]))
                        result = integrate_moment(pdf.xfxQ, moment, x_knots=knots, flavours=flavours, **bounds,
                            panels_per_decade=task["numerics"]["panels_per_decade"], linear_panels=task["numerics"]["linear_panels"])
                        groups[item["name"], q].append(result)
                        row = {key: result[key] for key in fields if key in result}
                        row.update(moment=item["name"], pdf=name, Q_GeV=q, member=member,
                                   cutoff_values=json.dumps(result["cutoff_values"], sort_keys=True, allow_nan=False))
                        writer.writerow(row)
                stream.flush()
            write_json(inputs_path, identity)
            for item in selected:
                for q in item["scales_GeV"]:
                    results = groups[item["name"], q]
                    def summarize(values):
                        return summarize_members(values, error_type, native_confidence_level=native_cl, **task["statistics"])
                    variants = {key: summarize([r[key] for r in results]) for key in ("value", "gauss4", "linear_simpson", "in_grid")}
                    for cutoff in item["cutoffs"]:
                        variants[f"cutoff_{cutoff}"] = summarize([r["cutoff_values"][str(cutoff)] for r in results])
                    summary = {"moment": item["name"], "pdf": name, "Q_GeV": q, "order": item["order"],
                               "x_min": item["x_min"], "x_max": item["x_max"], "flavours": item["flavours"], **variants}
                    summaries.append(summary)
                    checks.append(_check_group(item, q, results, variants, task, pdfset))
    diagnostics = {"groups": checks, "numerical_passed": all(c["numerical"]["passed"] for c in checks),
                   "native_statistics_passed": all(c["native_statistics"].get("passed", True) for c in checks),
                   "requested_physical_checks_passed": all(c["physical"].get("passed", True) for c in checks),
                   "requested_tail_checks_passed": all(c["tail"].get("passed", True) for c in checks),
                   "scope": "Finite requested x ranges; omitted endpoint regions have no automatic error bound. Tail shifts are diagnostics, not physical uncertainty estimates."}
    write_json(output / "summary.json", summaries)
    write_json(output / "diagnostics.json", diagnostics)
    return diagnostics


def _check_group(item, q, results, variants, task, pdfset):
    numerical = task["numerics"]
    def tolerance(value):
        return numerical["absolute_tolerance"] + numerical["relative_tolerance"] * abs(value)
    failed = [i for i, r in enumerate(results) if
              max(r["quadrature_error_estimate"], r["segment_absolute_error_sum"]) > tolerance(r["value"])]
    main = variants["value"]
    statistic_shifts = {key: {field: abs(variants[key][field]-main[field]) for field in ("central", "error", "error_plus", "error_minus")}
                        for key in ("gauss4", "linear_simpson")}
    stats_ok = all(shift <= tolerance(main[field]) for differences in statistic_shifts.values() for field, shift in differences.items())
    if main["error_type"] == "replicas" and task["statistics"]["replica_ddof"] != 1:
        native = {"status": "not_applicable", "reason": "LHAPDF's standard-deviation prescription uses ddof=1"}
    else:
        upstream = pdfset.uncertainty([r["value"] for r in results], task["statistics"]["confidence_level"])
        differences = {field: abs(main[field]-_value(upstream, native_field)) for field, native_field in
                       (("central", "central"), ("error", "errsymm"), ("error_plus", "errplus"), ("error_minus", "errminus"))}
        native = {"status": "checked", "absolute_differences": differences,
                  "passed": all(d <= 1e-12 + 1e-9*abs(main[k]) for k, d in differences.items())}
    outside = {"central_shift": main["central"]-variants["in_grid"]["central"],
               "error_shift": main["error"]-variants["in_grid"]["error"],
               "max_member_absolute_contribution": max(abs(r["outside_grid"]) for r in results)}
    cutoff_shifts = {key: {"central_shift": val["central"]-main["central"], "error_shift": val["error"]-main["error"],
                           "max_member_absolute_shift": max(abs(r["cutoff_values"][str(c)]-r["value"]) for r in results)}
                     for c in item["cutoffs"] for key, val in [(f"cutoff_{c}", variants[f"cutoff_{c}"]) ]}
    tail = {"status": "not_assessed", "outside_grid": outside, "cutoff_shifts": cutoff_shifts}
    if "tail_budget" in item:
        shifts = [abs(v) for v in outside.values()] + [abs(v) for group in cutoff_shifts.values() for v in group.values()]
        tail.update(status="checked", budget=item["tail_budget"], passed=all(v <= item["tail_budget"] for v in shifts))
    physical = {"status": "not_assessed"}
    if "physical_check" in item:
        target, atol = item["physical_check"]["target"], item["physical_check"]["atol"]
        residuals = [r["value"]-target for r in results]
        bad = [i for i, residual in enumerate(residuals) if abs(residual) > atol]
        center_ok = abs(main["central"]-target) <= atol
        physical = {"status": "checked", "target": target, "atol": atol, "central_residual": main["central"]-target,
                    "central_passed": center_ok, "member_residuals": residuals, "failed_members": bad,
                    "passed": center_ok and not bad}
    return {"moment": item["name"], "pdf": item["pdf"], "Q_GeV": q,
            "numerical": {"passed": not failed and stats_ok, "failed_members": failed, "statistic_shifts": statistic_shifts,
                          "max_member_error_estimate": max(max(r["quadrature_error_estimate"], r["segment_absolute_error_sum"]) for r in results)},
            "native_statistics": native, "tail": tail, "physical": physical}


def run_moments(task_path, output, pdf_paths=()):
    task = load_moment_task(task_path)
    output = Path(output).resolve()
    output.mkdir(parents=True, exist_ok=False)
    write_json(output / "task.json", task)
    source_root = Path(__file__).resolve().parents[1]
    manifest = {"schema_version": 1, "task": task["name"], "status": "running", "started_at": now(),
                "run_directory": str(output), "task_sha256": sha256(output / "task.json"),
                "source_files": files_record([source_root / "workflows/moments.py", source_root / "tools/pdf_moments.py",
                                              source_root / "tools/pdf_statistics.py", source_root / "state/records.py"], source_root),
                "reference_validation": "not_assessed", "agent_autonomy_evaluation": "not_assessed"}
    write_json(output / "manifest.json", manifest)
    lhapdf, old_paths, old_verbosity = None, None, None
    try:
        lhapdf = importlib.import_module("lhapdf")
        old_paths = lhapdf.paths()
        old_verbosity = lhapdf.verbosity()
        lhapdf.setVerbosity(0)
        paths = list(dict.fromkeys([str(Path(p).resolve()) for p in pdf_paths] + old_paths))
        checks = _evaluate(task, output, lhapdf, paths)
        passed = all(checks[k] for k in ("numerical_passed", "native_statistics_passed", "requested_physical_checks_passed", "requested_tail_checks_passed"))
        code = 0 if passed else 3
        manifest.update(status="completed", requested_checks_passed=passed)
    except (Exception, KeyboardInterrupt) as exc:
        code = 130 if isinstance(exc, KeyboardInterrupt) else 2
        manifest.update(status="interrupted" if code == 130 else "failed", error={"type": type(exc).__name__, "message": str(exc)})
        write_json(output / "error.json", manifest["error"])
    finally:
        if lhapdf is not None and old_paths is not None:
            lhapdf.setPaths(old_paths)
        if lhapdf is not None and old_verbosity is not None:
            lhapdf.setVerbosity(old_verbosity)
    manifest.update(finished_at=now(), returncode=code)
    manifest["artifacts"] = files_record((p for p in output.iterdir() if p.name != "manifest.json"), output)
    write_json(output / "manifest.json", manifest)
    return manifest, code
