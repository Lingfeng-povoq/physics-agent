#!/usr/bin/env python3
"""Grade a completed run against the frozen public benchmark, not its own targets.

Uses saved numerical arrays and a separately invoked native validphys result.
This checks numerical reproduction and evidence consistency, not agent autonomy
or the authenticity of a run against a malicious producer.
"""

import argparse
import csv
import hashlib
import json
from pathlib import Path

import numpy as np
from ruamel.yaml import YAML


HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]


def read_json(path):
    def reject_constant(value):
        raise ValueError(f"Non-finite JSON constant: {value}")
    return json.loads(path.read_text(encoding="utf-8"), parse_constant=reject_constant)


def sha256(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def canonical_hash(value):
    text = json.dumps(value, sort_keys=True, separators=(",", ":"),
                      ensure_ascii=False, allow_nan=False)
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def csv_rows(path, delimiter=","):
    with path.open(newline="", encoding="utf-8") as stream:
        return list(csv.DictReader(stream, delimiter=delimiter))


def grade(run_directory, native_directory):
    run = Path(run_directory).resolve()
    native = Path(native_directory).resolve()
    checks = []
    metrics = {}

    def require(name, passed, detail=None):
        item = {"name": name, "passed": bool(passed)}
        if detail is not None:
            item["detail"] = detail
        checks.append(item)
        return item["passed"]

    def close(name, actual, expected, rtol, atol):
        actual, expected = np.asarray(actual), np.asarray(expected)
        ok = (actual.shape == expected.shape and np.isfinite(actual).all()
              and np.isfinite(expected).all()
              and np.allclose(actual, expected, rtol=rtol, atol=atol))
        difference = None
        if actual.shape == expected.shape and np.isfinite(actual).all():
            difference = float(np.max(np.abs(actual - expected)))
        return require(name, ok, {"max_absolute_difference": difference})

    try:
        contract_path = HERE / "contract.json"
        expected_hash = (HERE / "contract.sha256").read_text().split()[0]
        if not require("frozen contract checksum", sha256(contract_path) == expected_hash):
            raise ValueError("Contract changed; create a new benchmark version.")
        contract = read_json(contract_path)
        pins_path = HERE / contract["input_pins_file"]
        if not require("input pins checksum",
                       sha256(pins_path) == contract["input_pins_sha256"]):
            raise ValueError("Frozen input pins changed.")
        pins = read_json(pins_path)
        require("frozen binning checksum",
                sha256(HERE / contract["data"]["binning_file"])
                == contract["data"]["binning_sha256"])
        task = read_json(run / "task.json")
        result = read_json(run / "result.json")
        manifest = read_json(run / "manifest.json")
        require("repository task matches frozen task",
                canonical_hash(read_json(REPO / contract["task"]["path"]))
                == contract["task"]["canonical_sha256"])
        require("executed task matches frozen task",
                canonical_hash(task) == contract["task"]["canonical_sha256"])
        require("completed worker",
                manifest["status"] == result["status"] == "completed"
                and manifest["returncode"] == 0)
        require("task snapshot hash", manifest["task_sha256"] == sha256(run / "task.json"))
        require("recorded literature validation",
                manifest["reference_validation"] == "passed"
                and result["reference_validation"]["status"] == "passed")

        entries = manifest["artifacts"]
        records = {item["path"]: item for item in entries}
        require("unique artifact paths", len(entries) == len(records))
        required = contract["acceptance"]["required_artifacts"]
        require("required artifacts indexed", set(required).issubset(records))
        for relative, item in records.items():
            path = (run / relative).resolve()
            if not path.is_relative_to(run) or not path.is_file():
                require(f"artifact: {relative}", False, "Missing or outside run directory")
                continue
            require(f"artifact: {relative}",
                    path.stat().st_size == item["bytes"] and sha256(path) == item["sha256"])
        if any(not (run / name).is_file() for name in required):
            raise ValueError("Required evidence files are missing.")

        environment = read_json(run / "environment.json")
        require("scientific software versions",
                environment["scientific_versions"] == contract["software"])
        upstream = {x["path"]: x["sha256"] for x in environment["validphys_sources"]}
        require("recorded validphys source hashes", upstream == pins["validphys_sources"])
        dataset = read_json(run / "dataset_inputs.json")
        require("native dataset arguments", dataset["request"] == pins["native_arguments"])
        recorded_files = {x["path"]: x["sha256"] for x in dataset["files"]}
        for name, expected in pins["dataset_files"].items():
            require(f"input hash: {name}", recorded_files.get(name) == expected)
        receipts = read_json(run / "asset_receipts.json")
        receipt_map = {r["asset"]["name"]: r for r in receipts}
        require("expected asset receipts", set(receipt_map) == set(pins["asset_receipts"]))
        for name, expected in pins["asset_receipts"].items():
            receipt = receipt_map[name]
            require(f"archive and extracted-file pins: {name}",
                    receipt["asset"]["sha256"] == expected["archive_sha256"]
                    and canonical_hash(receipt["files"])
                    == expected["file_records_canonical_sha256"])
        pdfs = read_json(run / "pdf_inputs.json")
        require("one specified PDF", len(pdfs) == 1 and pdfs[0]["name"] == contract["pdf"]["name"])
        pdf = pdfs[0]
        require("PDF members 0 through 100", pdf["members"] == list(range(101)))
        require("PDF member file pins",
                canonical_hash(pdf["files"]) == pins["pdf_file_records_canonical_sha256"])
        for name, expected in pins["pdf_metadata"].items():
            require(f"PDF metadata: {name}", pdf["metadata"].get(name) == expected)
        theory = read_json(run / "theory_settings.json")
        for name, expected in contract["theory"]["selected_parameters"].items():
            require(f"theory setting: {name}", theory.get(name) == expected)
        mask = read_json(run / "cut_mask.json")
        require("all 16 points retained in order",
                mask["requested_policy"] == "nocuts" and mask["original_points"] == 16
                and mask["retained_indices"] == list(range(16))
                and mask["native_arguments"] == pins["native_arguments"])

        yaml = YAML(typ="safe")
        expected_card = {**pins["native_arguments"],
                         "actions_": ["dataset_chi2_table", "plot_chi2dist"]}
        card = yaml.load((run / "native-runcard.yaml").read_text())
        require("generated native runcard", card == expected_card)
        native_card = yaml.load((native / "input/runcard.yaml").read_text())
        require("independently invoked native runcard", native_card == expected_card)
        require("native histogram exists", (native / "figures/plot_chi2dist.png").is_file())

        data_rows = csv_rows(run / "data_theory.csv")
        replica_rows = csv_rows(run / "chi2_replicas.csv")
        require("data indices", [int(r["point_index"]) for r in data_rows] == list(range(16)))
        require("replica member indices", [int(r["member"]) for r in replica_rows]
                == contract["pdf"]["error_members"])
        data = np.array([float(r["data"]) for r in data_rows])
        central = np.array([float(r["theory_member0"]) for r in data_rows])
        sigma = np.array([float(r["experimental_total_sigma"]) for r in data_rows])
        pdf_sigma = np.array([float(r["pdf_sigma_ddof0"]) for r in data_rows])
        chi2s = np.array([float(r["chi2"]) for r in replica_rows])
        covariance = np.load(run / "experimental_covariance.npy", allow_pickle=False)
        predictions = np.load(run / "theory_replica_predictions.npy", allow_pickle=False)
        finite = all(np.isfinite(a).all() for a in
                     [data, central, sigma, pdf_sigma, chi2s, covariance, predictions])
        shapes = (data.shape == (16,) and central.shape == (16,)
                  and covariance.shape == (16, 16)
                  and predictions.shape == (16, 100) and chi2s.shape == (100,))
        if not require("finite arrays with required shapes", finite and shapes):
            raise ValueError("Invalid numerical evidence.")
        rtol = contract["acceptance"]["crosscheck_rtol"]
        atol = contract["acceptance"]["crosscheck_atol"]
        close("published input data preserved", data, pins["data_central_values"], 0, 0)
        close("covariance symmetry", covariance, covariance.T, rtol, atol)
        eigenvalues = np.linalg.eigvalsh(covariance)
        if not require("positive definite covariance", np.min(eigenvalues) > 0):
            raise ValueError("Cannot grade with a non-positive covariance.")
        close("reported experimental errors", sigma**2, np.diag(covariance), rtol, atol)
        close("reported PDF errors", pdf_sigma, predictions.std(axis=1, ddof=0), rtol, atol)
        residual = central - data
        residuals = predictions - data[:, None]
        independent = float(residual @ np.linalg.solve(covariance, residual))
        independent_replicas = np.sum(
            residuals * np.linalg.solve(covariance, residuals), axis=0)
        close("all saved replica chi2 values", chi2s, independent_replicas, rtol, atol)
        metrics = {
            "central_mean": independent,
            "npoints": len(data),
            "chi2_per_data": independent / len(data),
            "perreplica_mean": float(independent_replicas.mean()),
            "perreplica_std": float(independent_replicas.std(ddof=0)),
        }
        summary = csv_rows(run / "chi2_summary.csv")
        native_rows = csv_rows(native / "tables/dataset_chi2_table.csv", delimiter="\t")
        if not require("single summary rows", len(summary) == len(native_rows) == 1):
            raise ValueError("Ambiguous summary table.")
        require("native table dataset",
                native_rows[0].get("") == contract["data"]["dataset"])
        for name, computed in metrics.items():
            close(f"result.json: {name}", result["metrics"][name], computed, rtol, atol)
            close(f"summary CSV: {name}", float(summary[0][name]), computed, rtol, atol)
            close(f"native validphys: {name}",
                  float(native_rows[0][name]), computed, rtol, atol)
            target = contract["acceptance"]["published_values"][name]
            require(f"paper table: {name}",
                    abs(computed - target["value"]) <= target["atol"],
                    {"computed": computed, "published": target["value"],
                     "absolute_tolerance": target["atol"]})
    except (OSError, ValueError, TypeError, KeyError, IndexError,
            np.linalg.LinAlgError) as exc:
        require("complete readable evidence", False, f"{type(exc).__name__}: {exc}")
    return {
        "benchmark_id": "nnpdf-wplus-jet-v1",
        "status": "passed" if checks and all(c["passed"] for c in checks) else "failed",
        "evaluation_level": "numerical_reproduction",
        "agent_autonomy_evaluation": "not_performed",
        "run_directory": str(run),
        "native_directory": str(native),
        "independently_recomputed_metrics": metrics,
        "checks": checks,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run_directory", type=Path)
    parser.add_argument("--native-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path,
                        help="Write grading JSON outside both evidence directories.")
    args = parser.parse_args()
    if args.output:
        output = args.output.resolve()
        if any(output.is_relative_to(p.resolve())
               for p in [args.run_directory, args.native_dir, HERE]):
            parser.error("--output must be outside the evidence and benchmark directories")
    report = grade(args.run_directory, args.native_dir)
    text = json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False) + "\n"
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(text)
    print(text, end="")
    return 0 if report["status"] == "passed" else 1


if __name__ == "__main__":
    raise SystemExit(main())
