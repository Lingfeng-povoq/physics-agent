"""Run one native validphys conversion in an isolated LHAPDF path."""

import argparse
import os
from pathlib import Path
import re
import sys

import lhapdf
import numpy as np
from ruamel.yaml import YAML
from validphys.core import PDF
from validphys.mc2hessian import _get_X, mc2hessian_xgrid

from physics_agent.tools.lhapdf_members import native_value
from physics_agent.tools.pdf_statistics import ONE_SIGMA_CL


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("card", type=Path)
    parser.add_argument("--grid-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--rank-relative-threshold", type=float, default=1e-7)
    args = parser.parse_args()
    card = YAML(typ="safe").load(args.card)
    root = args.grid_root.resolve(strict=True)
    output = args.output.resolve()
    if output.exists() or not (root / "lhapdf.conf").is_file():
        parser.error("Use a new validphys output directory and an isolated grid root containing lhapdf.conf")
    # LHAPDF adds the install path by default. Native writers choose the
    # last writable path, so explicitly disable the install-path fallback.
    os.environ["LHAPDF_DATA_PATH"] = str(root) + "::"
    if lhapdf.paths() != [str(root)] or not os.access(root, os.W_OK):
        parser.error("The installed LHAPDF did not bind the isolated writable grid root")
    lhapdf.setVerbosity(0)
    pdf_name = card["pdf"]
    action, = card["actions_"]
    is_compression = action == "mc2hessian"
    name = card["mc2hname" if is_compression else "mc_pdf_name"]
    for label in (name, pdf_name):
        if re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.+-]*", label) is None:
            parser.error("Use standalone LHAPDF set names")
    if (name == pdf_name or (root / name).exists() or (root / name).is_symlink()
            or card.get("installgrid", False)):
        parser.error("Require a unique output name and installgrid: false")
    source_dir = root / pdf_name
    if not (source_dir / f"{pdf_name}.info").is_file():
        parser.error(f"Source .info is missing in the isolated root: {pdf_name}")
    pdf = PDF(pdf_name)

    extra = []
    if is_compression:
        if pdf.error_type != "replicas" or len(pdf) < 3:
            parser.error("mc2hessian requires an ordinary replica set")
        xparams = {key: card[key] for key in ("xmin", "xminlin", "xmax", "nplog", "nplin") if key in card}
        x = mc2hessian_xgrid(**xparams)
        matrix = _get_X(pdf, card["Q"], x, reshape=True)
        singular = np.linalg.svd(matrix, compute_uv=False)
        threshold = args.rank_relative_threshold
        if not 0 < threshold < 1:
            parser.error("Require 0 < rank-relative-threshold < 1")
        rank = int(np.count_nonzero(singular > singular[0] * threshold))
        print(f"SVD rank {rank}, threshold {threshold:g} of max; requested {card['Neig']}", flush=True)
        if not 1 <= card["Neig"] <= rank:
            parser.error("Requested directions exceed the effective rank or are empty")
    else:
        if action not in ("write_hessian_to_mc_watt_thorne", "write_symmetric_hessian_to_mc"):
            parser.error("Unrecognised conversion action")
        expected_type = "hessian" if action == "write_hessian_to_mc_watt_thorne" else "symmhessian"
        minimum_members = 3 if expected_type == "hessian" else 2
        if pdf.error_type != expected_type or len(pdf) < minimum_members:
            parser.error(f"{action} requires an ordinary {expected_type} grid")
        if expected_type == "hessian":
            if (len(pdf) - 1) % 2:
                parser.error("Malformed paired member count")
            effective_cl = native_value(lhapdf.getPDFSet(pdf_name), "errorConfLevel")
            if not np.isclose(effective_cl, ONE_SIGMA_CL, rtol=0, atol=1e-8):
                parser.error("The direct native paired action needs a one-sigma source grid")
            # NNPDF 4.1.6 joins a Path to the resolver's string return.
            # Adapt this one binding in this process, keeping the native action.
            from validphys import hessian2mc, lhaindex

            def native_writer_path():
                return Path(lhaindex.get_lha_datapath())

            hessian2mc.get_lha_datapath = native_writer_path
        else:
            extra = ["-x", "physics_agent.tools.pdf_representation"]
        nrep = card["num_members"]
        seed = card["watt_thorne_rnd_seed"]
        if type(nrep) is not int or not 2 <= nrep <= 9999 or type(seed) is not int or not 0 <= seed < 2**32:
            parser.error("Require a valid replica count and explicit MT19937 seed")

    from validphys.app import main as validphys_main

    sys.argv = ["validphys", str(args.card.resolve()), "-o", str(output),
                "--no-net", "--no-parallel", *extra]
    validphys_main()


if __name__ == "__main__":
    main()
