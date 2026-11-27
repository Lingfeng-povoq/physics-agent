"""Convert the H1+ZEUS combined NC e+p publication table to a private overlay."""

import argparse
import csv
import json
from math import isfinite
from pathlib import Path
import re

import yaml

from physics_agent.tools.commondata_ingestion import ErrorColumn, require_source, validate_error_columns


def error_columns(settings):
    first = settings["correlated_first_index"]
    published = {
        f"{settings['correlated_prefix']}{first + i}": f"{settings['registered_correlated_prefix']}{i + 1}"
        for i in range(settings["correlated_count"])
    }
    named = {**published, **settings["procedural"]}
    return [
        ErrorColumn(settings["statistical"], "stat", "ADD", "UNCORR", "percent"),
        ErrorColumn(settings["uncorrelated_systematic"], "sys_corr_0", "MULT", "UNCORR", "percent"),
        *(ErrorColumn(source, f"sys_corr_{i}", "MULT", settings["shared_type_prefix"] + label, "percent")
          for i, (source, label) in enumerate(named.items(), start=1)),
    ]


def publication_header(stream, source):
    declarations = {}
    for line_number, line in enumerate(stream, start=1):
        if line.startswith(source["data_marker"]):
            break
        key, separator, value = line.partition("=")
        if separator and key.strip() in {"ColumnName", "NData", "NColumn", "IndexDataset", "Percent"}:
            name = key.strip()
            if name in declarations:
                raise ValueError(f"Duplicate HERAFitter declaration {name}")
            declarations[name] = value.strip()
    else:
        raise ValueError("Missing HERAFitter data marker")
    columns = re.findall(r'"([^"]+)"', declarations.get("ColumnName", ""))
    if (declarations.get("NData") != str(source["rows"])
            or declarations.get("NColumn") != str(len(columns))
            or declarations.get("IndexDataset") != str(source["xfitter_index"])
            or declarations.get("Percent") != f"{len(columns) - 4}*true"):
        raise ValueError("Unexpected publication column count, row count, table ID or percent mode")
    return columns, line_number


def convert(config, raw, output):
    source = config["source"]
    obs = config["observable"]
    native = config["native"]
    errors = error_columns(config["errors"])
    raw = require_source(raw, source["sha256"])
    variables = obs["kinematic_variables"]
    central_name = obs["central_column"]
    values, bins, uncertainties, points = [], [], [], []
    seen = set()
    with raw.open(encoding="ascii") as stream:
        header, marker_line = publication_header(stream, source)
        validate_error_columns(header, (*variables, central_name), errors,
                               config["errors"]["excluded_totals"])
        for line_number, line in enumerate(stream, start=marker_line + 1):
            fields = line.split()
            if len(fields) != len(header):
                raise ValueError(f"Invalid field count on publication line {line_number}")
            row = dict(zip(header, map(float, fields), strict=True))
            x, q2, y = (row[k] for k in ("x", "Q2", "y"))
            point = (x, q2, y)
            if not (0 < x < 1 and isfinite(q2) and q2 > 0 and 0 < y < 1) or point in seen:
                raise ValueError(f"Invalid or duplicate DIS kinematics on line {line_number}")
            seen.add(point)
            central = row[central_name]
            point_id = len(values)
            values.append(central)
            bins.append({name: {"min": None, "mid": row[name], "max": None} for name in variables})
            uncertainties.append({error.key: error.absolute(central, row[error.source])
                                  for error in errors})
            points.append({
                "table": source["table"], "table_id": source["xfitter_index"],
                "source_line": line_number, "point_id": point_id,
                "commondata_entry": point_id + 1, "x": x, "Q2_GeV2": q2, "y": y,
            })
    if len(values) != source["rows"]:
        raise ValueError("Published row count differs from the declared release")

    setname, observable = obs["dataset"].rsplit("_", 1)
    data_file, kin_file, unc_file = (f"{kind}_{observable}.yaml"
                                    for kind in ("data", "kinematics", "uncertainties"))
    metadata = {
        "setname": setname, "version": 1,
        "version_comment": "Project-local reconstruction from the H1 and ZEUS ASCII table",
        "nnpdf_metadata": {"nnpdf31_process": "DIS NC", "experiment": "HERACOMB"},
        "arXiv": {"url": f"https://arxiv.org/abs/{source['arxiv']}", "journal": source["publication"]},
        "iNSPIRE": {"url": "https://inspirehep.net/literature/1377206"},
        "implemented_observables": [{
            "observable_name": observable, "process_type": obs["process_type"],
            "observable": {"description": obs["description"], "label": obs["label"], "units": ""},
            "tables": [], "ndata": len(values),
            "kinematic_coverage": list(variables), "kinematics": {"variables": variables, "file": kin_file},
            "plotting": {"dataset_label": obs["label"], "y_label": r"$\sigma_{r,\mathrm{NC}}^{+}$",
                         "x_scale": "log", "plot_x": "x", "line_by": ["Q2"], "figure_by": ["Q2"]},
            "theory": {"conversion_factor": native["conversion_factor"], "operation": native["operation"],
                       "FK_tables": [[native["fk"]]]},
            "data_central": data_file, "data_uncertainties": [unc_file],
            "ported_from": "HERACOMBNCEP920",
        }],
    }
    dataset_dir = output / "commondata" / setname
    dataset_dir.mkdir(parents=True)
    for name, content in (
        ("metadata.yaml", metadata), (data_file, {"data_central": values}),
        (kin_file, {"bins": bins}), (unc_file, {
            "definitions": {err.key: {"description": f"Published {err.source} (%)",
                                     "treatment": err.treatment, "type": err.correlation_type} for err in errors},
            "bins": uncertainties,
        }),
    ):
        with (dataset_dir / name).open("x") as stream:
            yaml.safe_dump(content, stream, sort_keys=False)
    with (output / "points.csv").open("x", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(points[0]))
        writer.writeheader()
        writer.writerows(points)
    with (output / "error-columns.json").open("x") as stream:
        json.dump({"columns": [vars(error) for error in errors],
                   "excluded_totals": config["errors"]["excluded_totals"]}, stream, indent=2)
        stream.write("\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--raw", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    convert(json.loads(args.config.read_text()), args.raw, args.output)


if __name__ == "__main__":
    main()
