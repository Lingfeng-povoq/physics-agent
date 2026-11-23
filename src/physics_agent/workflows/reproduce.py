"""One bounded numerical worker, called by the CLI or an external agent harness."""

import os
from pathlib import Path
import sys
import traceback

from physics_agent.state.records import environment, event, files_record, write_json
from physics_agent.tools.assets import verify_assets
from physics_agent.validation.contracts import compare_reference, load_task


def execute(task_path, output, assets):
    task = load_task(task_path)
    output, assets = Path(output), Path(assets).resolve()
    event(output, "input_verification")
    receipts = verify_assets(task, assets)
    write_json(output / "asset_receipts.json", receipts)
    # Put this task's pinned assets first; retain LHAPDF's installation config.
    os.environ["LHAPDF_DATA_PATH"] = str(assets / "pdfsets") + ":" + os.environ.get("LHAPDF_DATA_PATH", "")
    os.environ["MPLBACKEND"] = "Agg"
    from physics_agent.tools.nnpdf import check_versions, dataset_arguments, dataset_chi2, pdf_compare

    versions = check_versions(task["execution"]["versions"])
    import nnpdf_data
    import validphys
    from ruamel.yaml import YAML

    yaml = YAML(typ="safe")
    profile = yaml.load((Path(nnpdf_data.__file__).parent / "nnprofile_default.yaml").read_text())
    (assets / "nnpdf").mkdir(exist_ok=True)
    profile["nnpdf_share"] = str(assets / "nnpdf")
    profile["lhapdf_urls"] = ["https://lhapdfsets.web.cern.ch/current/"]
    with (output / "nnprofile.yaml").open("w") as stream:
        yaml.dump(profile, stream)
    os.environ["NNPDF_PROFILE_PATH"] = str(output / "nnprofile.yaml")
    # The native runcard is emitted for review and independent validphys reruns.
    inp = task["inputs"]
    if task["backend"] == "dataset_chi2":
        runcard = dataset_arguments(inp)
        runcard["actions_"] = ["dataset_chi2_table", "plot_chi2dist"]
    else:
        runcard = {"pdfs": inp["pdfs"], "Q": inp["Q_GeV"], "basis": "flavour", "flavours": inp["flavours"],
                   "normalize_to": 1, "show_mc_errors": True,
                   "xmin": inp["x"]["min"], "xmax": inp["x"]["max"], "npoints": inp["x"]["points"], "scale": "log",
                   "actions_": ["plot_pdfs", "plot_pdf_uncertainties"]}
    with (output / "native-runcard.yaml").open("w") as stream:
        yaml.dump(runcard, stream)
    record = environment()
    record["scientific_versions"] = versions
    package = Path(validphys.__file__).parent
    record["validphys_sources"] = files_record([package / f for f in ["api.py", "core.py", "pdfgrids.py", "convolution.py", "covmats.py", "results.py"]], package)
    import lhapdf
    config_paths = [Path(p) / "lhapdf.conf" for p in lhapdf.paths() if (Path(p)/"lhapdf.conf").is_file()]
    record["lhapdf_configs"] = [{"directory": str(p.parent), **files_record([p], p.parent)[0]} for p in config_paths]
    write_json(output / "environment.json", record)
    event(output, "compute", backend=task["backend"])
    result = {"pdf_compare": pdf_compare, "dataset_chi2": dataset_chi2}[task["backend"]](task, output)
    event(output, "validate")
    result["reference_validation"] = compare_reference(result["metrics"], task["validation"]["expected"])
    result["reference"] = task["reference"]
    result["objective"] = task["objective"]
    result["status"] = "validation_failed" if result["reference_validation"]["status"] == "failed" else "completed"
    write_json(output / "result.json", result)
    report = [f"# {task['name']}", "", task["objective"], "", f"Execution: {result['status']}",
              f"Published-reference validation: {result['reference_validation']['status']}", "",
              f"Scope: {task['reference']['scope']}", "", f"Reference: {task['reference']['url']}", "",
              "## Metrics", "", "| Quantity | Value |", "| --- | ---: |"]
    report.extend(f"| {key} | {value} |" for key,value in result["metrics"].items())
    report += ["", "## Limitations", "", *[f"- {item}" for item in result["limitations"]], "",
               "See result.json, environment.json, asset_receipts.json and the CSV files for the evidence.", ""]
    (output / "report.md").write_text("\n".join(report))
    event(output, result["status"])
    return 3 if result["status"] == "validation_failed" else 0


if __name__ == "__main__":
    try:
        sys.exit(execute(*sys.argv[1:]))
    except Exception as exc:
        output = Path(sys.argv[2])
        write_json(output / "error.json", {"type": type(exc).__name__, "message": str(exc)})
        event(output, "failed", error_type=type(exc).__name__)
        traceback.print_exc()
        sys.exit(2)
