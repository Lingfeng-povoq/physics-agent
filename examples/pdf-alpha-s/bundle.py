"""Preflight two compatible alpha_s variations and run the native validphys action."""

import argparse
import os
from pathlib import Path
import re
import sys

import lhapdf
from ruamel.yaml import YAML

from physics_agent.tools.lhapdf_members import native_value


def check_sources(root, names):
    yaml = YAML(typ="safe")
    if len(names) != 3 or len(set(names)) != 3:
        raise ValueError("Require baseline, low-alpha_s and high-alpha_s source sets")
    records = []
    for name in names:
        if re.fullmatch(r"[A-Za-z0-9_]+", name) is None:
            raise ValueError("Supply source set names without presentation labels")
        directory = root / name
        meta = yaml.load(directory / f"{name}.info")
        if (meta["ErrorType"] != "replicas" or meta["NumMembers"] < 3
                or meta["AlphaS_Type"] != "ipol"):
            raise ValueError("This example requires ordinary replica sets with tabulated alpha_s")
        central = lhapdf.mkPDF(name, 0)
        if native_value(central, "memberID") != 0 or native_value(central, "type") != "central":
            raise ValueError(f"Missing native central member for {name}")
        if len(meta["AlphaS_Qs"]) != len(meta["AlphaS_Vals"]):
            raise ValueError(f"Incomplete alpha_s table for {name}")
        records.append(meta)
    nominal, low, high = [record["AlphaS_MZ"] for record in records]
    if not 0 < low < nominal < high:
        raise ValueError("Order variation grids low then high around the nominal alpha_s(MZ)")
    # The native writer adds AlphaS_MZ and AlphaS_Vals, inheriting other
    # evaluator settings from the baseline.
    inherited = ("AlphaS_Type", "AlphaS_Qs", "AlphaS_OrderQCD", "MZ", "Particle", "OrderQCD",
                 "FlavorScheme", "NumFlavors", "Flavors", "MUp", "MDown", "MStrange",
                 "MCharm", "MBottom", "MTop", "Interpolator", "Extrapolator", "ForcePositive")
    for key in inherited:
        if any(item.get(key) != records[0].get(key) for item in records[1:]):
            raise ValueError(f"Incompatible inherited setting: {key}")
    return nominal, low, high


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("card", type=Path)
    parser.add_argument("--source-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    root = args.source_root.resolve(strict=True)
    output = args.output.resolve()
    card = YAML(typ="safe").load(args.card)
    if card["actions_"] != ["alpha_s_bundle_pdf"]:
        parser.error("Supply a single native alpha_s_bundle_pdf action")
    target = card["target_name"]
    names = [card["pdf"], *card["pdfs"]]
    if (re.fullmatch(r"[A-Za-z0-9_]+", target) is None or target in names
            or (root / target).exists() or output.exists() or args.output.is_symlink()):
        parser.error("Use a new output directory and a distinct bundle name")
    os.environ["LHAPDF_DATA_PATH"] = str(root) + "::"
    if lhapdf.paths() != [str(root)] or not (root / "lhapdf.conf").is_file():
        parser.error("Use an isolated source root with lhapdf.conf")
    lhapdf.setVerbosity(0)
    print("Baseline, low, high alpha_s(MZ):", check_sources(root, names), flush=True)
    from validphys.app import main as native_main

    sys.argv = ["validphys", str(args.card.resolve()), "-o", str(output), "--no-net", "--no-parallel"]
    native_main()


if __name__ == "__main__":
    main()
