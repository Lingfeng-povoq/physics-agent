"""Cross-check the archived raw science table against arXiv Table 10."""

import argparse
from decimal import Decimal
from hashlib import sha256
import json
from pathlib import Path
import re
import tarfile

import numpy as np

from verify import publication


def appendix_values(tex):
    first = tex.index(r"% \input{tables/tab_105_1}")
    following = tex.index(r"% \input{tables/tab_104_1}", first)
    rows = []
    for line in tex[first:following].splitlines():
        if re.match(r"^[0-9.]+\s+&", line):
            fields = line.split(r"\\")[0].replace("$", "").strip().split("&")
            values = [Decimal(field.replace(" ", "").replace(r"\times10^{", "e").replace("}", ""))
                      for field in fields]
            rows.append(values)
    return rows


def audit(config, raw, archive):
    with tarfile.open(archive, "r:gz") as src:
        tex = src.extractfile("desy15-039.tex").read().decode()
    printed = appendix_values(tex)
    raw_row, _, _ = publication(config, raw)
    e = config["errors"]
    # Table 10 prints individual component sizes and two error aggregates.
    procedures = ["proc_nrl", "proc_gp", "proc_had",
                  "proc_tb21", "proc_tb22", "proc_tb23", "proc_tb24"]
    stat = raw_row[e["statistical"]]
    uncor = raw_row[e["uncorrelated_systematic"]]
    total_without_procedure = raw_row[e["excluded_totals"][0]]
    signed = np.column_stack([raw_row[name] for name in procedures])
    corr_published = np.sqrt(total_without_procedure**2 - stat**2 - uncor**2)
    total = np.sqrt(total_without_procedure**2 + (signed**2).sum(axis=1))
    measured = np.column_stack((raw_row["Q2"], raw_row["x"], raw_row["Sigma"],
                                stat, uncor, corr_published, signed, total))
    np.testing.assert_equal(measured.shape, (len(printed), len(printed[0])))
    displayed = np.array(printed, dtype=float)
    rounding = np.array([[float(Decimal(5).scaleb(value.as_tuple().exponent - 1))
                          for value in row] for row in printed])
    absolute = np.abs(measured - displayed)
    # Scientific notation on the source values rounds once before printing.
    # The total and its derived correlated term were also rounded upstream.
    raw_rounding = np.maximum(5e-6, np.abs(measured) * 5e-5)
    pass_mask = absolute <= rounding + raw_rounding
    discrepancies = [
        {"point_id": int(row), "column_index": int(col), "ascii": float(measured[row, col]),
         "paper": float(displayed[row, col])}
        for row, col in np.argwhere(~pass_mask)
    ]
    return {
        "paper": "https://arxiv.org/abs/1506.06042v3", "table": config["source"]["publication_table"],
        "arxiv_source_sha256": sha256(archive.read_bytes()).hexdigest(),
        "source_rows": len(printed), "paper_fields_checked": measured.size,
        "columns": ["Q2", "x", "sigma_reduced", "stat_pct", "uncor_pct", "corr_pct_from_ignore",
                    *procedures, "total_pct_from_ignore_and_procedural"],
        "maximum_absolute_difference_by_column": absolute.max(axis=0).tolist(),
        "outside_display_and_raw_rounding": discrepancies,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("config", "raw", "arxiv-source", "output"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    args = parser.parse_args()
    config = json.loads(args.config.read_text())
    result = audit(config, args.raw, args.arxiv_source)
    with args.output.open("x") as stream:
        json.dump(result, stream, indent=2, allow_nan=False)
        stream.write("\n")


if __name__ == "__main__":
    main()
