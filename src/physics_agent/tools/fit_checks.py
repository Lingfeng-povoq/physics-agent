"""Native fit checks in fresh Python processes (isolated LHAPDF search paths)."""

import math
import shutil
import subprocess
import sys
import tarfile
from importlib import metadata
from pathlib import Path

from physics_agent.state.records import sha256, write_json
from physics_agent.workflows.recovery import read_json


def check_tools():
    flags = {
        "vp-setupfit": ("--no-net", "--no-parallel", "--no-eko-download"),
        "n3fit": ("--no-net", "--output"),
        "evolven3fit": ("--no-net", "evolve"),
        "evolven3fit evolve": ("--load",),
        "postfit": (
            "--at-least-nrep",
            "--chi2-threshold",
            "--arclength-threshold",
            "--integrability-threshold",
        ),
    }
    tools = {}
    for command, required in flags.items():
        exe, *args = command.split()
        path = shutil.which(exe)
        if not path:
            raise FileNotFoundError(exe)
        result = subprocess.run(
            [path, *args, "--help"],
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            check=True,
        )
        if not all(flag in result.stdout for flag in required):
            raise ValueError(f"incompatible {command}, expected {required}")
        tools[exe] = {"path": path, "sha256": sha256(path)}
    return tools


def cold_pdf(pdf, name, lhapdf):
    if pdf.get_members() < 2:
        raise ValueError("t0 must support ordinary member loading")
    files = {pdf.infopath}
    lhapdf.setVerbosity(0)
    for i in range(pdf.get_members()):
        files.add(pdf.infopath.parent / f"{name}_{i:04d}.dat")
        member = lhapdf.mkPDF(name, i)
        if member.memberID != i or not math.isfinite(member.xfxQ(21, 0.1, 10.0)):
            raise ValueError(f"invalid t0 member {i}")
    return files


def check_card(study, card):
    tid = study["theory"]["ID"]
    if (
        card["theory"]["theoryid"] != tid
        or card["theory"]["t0theoryid"] != tid
        or card["datacuts"]["t0pdfset"] != study["t0"]
    ):
        raise ValueError("runcard theory or t0 conflicts with study")
    if any(
        card.get(key)
        for key in (
            "closuretest",
            "theorycovmatconfig",
            "separate_multiplicative",
            "resample_negative_pseudodata",
            "diagonal_basis",
        )
    ):
        raise ValueError("unsupported real-data sampling or covariance")
    if card["maxcores"] != 1 or not card["fitting"]["savepseudodata"]:
        raise ValueError("require maxcores=1 and saved pseudodata")


def inspect_inputs(study, source):
    import lhapdf
    from validphys.loader import Loader

    from physics_agent.tools.fit_preflight import yaml

    if metadata.version("nnpdf") != "4.1.6":
        raise ValueError("requires NNPDF 4.1.6")
    card = yaml(source)
    theory = study["theory"]
    tid = theory["ID"]
    check_card(study, card)
    loader = Loader()
    description = loader.check_theoryID(tid).get_description()
    if any(description[k] != v for k, v in theory.items()) or description["QED"]:
        raise ValueError("incompatible theory card")
    operator = loader.check_eko(tid)
    with tarfile.open(operator) as archive:
        members = {entry.name.removeprefix("./"): entry for entry in archive}
        th = yaml(archive.extractfile(members["theory.yaml"]))
        op = yaml(archive.extractfile(members["operator.yaml"]))
    if (
        th["order"] != [theory["PTO"] + 1, 0]
        or op["configs"]["polarized"]
        or op["configs"]["time_like"]
        or not math.isclose(th["couplings"]["alphas"], theory["alphas"])
        or not math.isclose(th["couplings"]["scale"], description["Qref"])
        or not math.isclose(op.get("mu0", op.get("init", [None])[0]), description["Q0"])
    ):
        raise ValueError("incompatible EKO cards")
    pdf = loader.check_pdf(study["t0"])
    files = {operator, *cold_pdf(pdf, study["t0"], lhapdf)}
    datasets = []
    for item in card["dataset_inputs"]:
        args = {k: item[k] for k in ("variant", "cfac") if k in item}
        datasets.append(loader.check_dataset(item["dataset"], theoryid=tid, cuts=None, **args))
    for kind, key, method in (
        ("positivity", "posdatasets", loader.check_posset),
        ("integrability", "integdatasets", loader.check_integset),
    ):
        for item in card.get(kind, {}).get(key, []):
            datasets.append(method(tid, item["dataset"], item["maxlambda"], None))
    for dataset in datasets:
        meta = dataset.commondata.metadata
        files.update([meta.path_kinematics, meta.path_kinematics.parent / "metadata.yaml"])
        if not meta.is_nnpdf_special:
            files.update([meta.path_data_central, *meta.paths_uncertainties])
        for fk in dataset.fkspecs:
            files.update(fk.fkpath)
            for group in fk.cfactors:
                files.update(group)
    return {
        "commands": check_tools(),
        "theory": description,
        "operator": str(operator),
        "files": {str(p): sha256(p) for p in sorted(files)},
        "lhapdf": lhapdf.version(),
        "python": sys.version,
        "versions": {
            p: metadata.version(p)
            for p in ("nnpdf", "eko", "pineappl", "tensorflow", "keras", "numpy", "pandas", "scipy")
        },
    }


def screen(study, fit, preparation):
    """Reconcile the saved pseudodata and apply the native joint veto before evolution."""
    import numpy as np
    import pandas as pd
    from validphys import fitdata, fitveto

    from physics_agent.tools.fit_preflight import yaml

    paths = sorted((fit / "nnfit").glob("replica_*"))
    order = [int(path.name.split("_")[1]) for path in paths]
    if sorted(order) != list(range(1, len(paths) + 1)) or not paths:
        raise ValueError("non-contiguous candidate pool")
    infos = []
    with np.load(preparation / "pretrain.npz") as data:
        axis = pd.MultiIndex.from_arrays([data[k] for k in ("experiment", "dataset", "point_id")])
        for path, i in zip(paths, order, strict=True):
            mask = data["training_mask"][i - 1]
            expected = data["expected_pseudodata"][i - 1]
            for suffix, selected in (
                ("pseudodata_table.csv", np.ones(len(axis), dtype=bool)),
                ("training_pseudodata.csv", mask),
                ("validation_pseudodata.csv", ~mask),
            ):
                (table,) = path.glob("*" + suffix)
                frame = pd.read_csv(table, sep="\t", index_col=[0, 1, 2])
                if not frame.index.equals(axis[selected]):
                    raise ValueError(f"pseudodata axis mismatch: {table}")
                np.testing.assert_allclose(
                    frame[f"replica {i}"], expected[selected], rtol=1e-13, atol=1e-14
                )
            grid = yaml(path / f"{fit.name}.exportgrid")
            if grid["replica"] != i or not np.isfinite(grid["pdfgrid"]).all():
                raise ValueError(f"invalid export grid {i}")
            info = fitdata.load_fitinfo(path, fit.name)
            if not np.isfinite(
                [info.training, info.validation, info.chi2, *info.arclengths, *info.integnumbers]
            ).all():
                raise ValueError(f"non-finite training result {i}")
            infos.append(info)
    v = study["veto"]
    masks = fitveto.determine_vetoes(infos, v["chi2_nsigma"], v["arclength_nsigma"], v["integrability"])
    return {
        "order": order,
        "masks": {k: val.tolist() for k, val in masks.items()},
        "accepted": [r for r, keep in zip(order, masks["Total"], strict=True) if keep],
    }


def verify_roster(study, fit, pool):
    post = fit / "postfit"
    name = fit.name
    v = study["veto"]
    native = read_json(post / "veto_count.json")
    expected = dict(
        pool["masks"],
        chi2_threshold=v["chi2_nsigma"],
        arclength_threshold=v["arclength_nsigma"],
        integrability_threshold=v["integrability"],
    )
    if native != expected:
        raise ValueError("postfit thresholds or masks changed")
    selected = [r for r, keep in zip(pool["order"], native["Total"], strict=True) if keep]
    if selected != pool["accepted"] or len(selected) < study["pool"]["minimum"]:
        raise ValueError("postfit acceptance mismatch")
    if len(list(post.glob("replica_*"))) != len(selected):
        raise ValueError("postfit replica count mismatch")
    for i, r in enumerate(selected, 1):
        source = fit / "nnfit" / f"replica_{r}"
        link = post / f"replica_{i}"
        grid = post / name / f"{name}_{i:04d}.dat"
        if (
            not link.is_symlink()
            or link.resolve(strict=True) != source.resolve(strict=True)
            or not grid.is_symlink()
            or grid.resolve(strict=True) != (source / f"{name}.dat").resolve(strict=True)
        ):
            raise ValueError(f"published member {i} does not point to candidate {r}")
    return selected


def readback(study, fit, pool, destination):
    import lhapdf
    import numpy as np

    selected = verify_roster(study, fit, pool)
    name = fit.name
    shutil.copytree(fit / "postfit" / name, destination / name)
    size = 1 + len(selected)
    folder = destination / name
    if {p.name for p in folder.glob("*.dat")} != {f"{name}_{i:04d}.dat" for i in range(size)}:
        raise ValueError("unexpected LHAPDF member files")
    lhapdf.setVerbosity(0)
    lhapdf.pathsPrepend(str(destination))
    pdf = lhapdf.getPDFSet(name)
    if pdf.size != size or pdf.errorType != "replicas":
        raise ValueError("LHAPDF member count or error type mismatch")
    probes = [
        (pid, x, q) for q in (10.0, 100.0) for x in (0.001, 0.01, 0.1, 0.4) for pid in (-2, 1, 2, 21)
    ]
    values = []
    count = 0
    for i in range(size):
        with (folder / f"{name}_{i:04d}.dat").open() as stream:
            # Subgrid axes and flavours occupy the first three lines after each separator.
            lines = None
            for line in stream:
                if line.strip() == "---":
                    lines = 0
                elif lines is not None and line.strip():
                    lines += 1
                    if lines > 3:
                        row = [float(s) for s in line.split()]
                        if not all(map(math.isfinite, row)):
                            raise ValueError(f"non-finite grid {i}")
                        count += len(row)
        member = pdf.mkPDF(i)
        if member.memberID != i:
            raise ValueError("member identity mismatch")
        values.append([member.xfxQ(*point) for point in probes])
    data = np.array(values)
    if not count or not np.isfinite(data).all():
        raise ValueError("invalid grid or readback")
    mean = data[1:].mean(axis=0)
    np.testing.assert_allclose(data[0], mean, atol=3e-6, rtol=3e-6)
    return {
        "set": name,
        "error_members": len(selected),
        "grid_values": count,
        "member_to_candidate": {str(i): r for i, r in enumerate(selected, 1)},
        "columns": ["pdg_id", "x", "Q_GeV"],
        "probes": probes,
        "xf": values,
        "max_abs_central_minus_mean": float(np.max(np.abs(data[0] - mean))),
        "quantiles_16_84": np.quantile(data[1:], [0.16, 0.84], axis=0).tolist() if size > 2 else None,
    }


if __name__ == "__main__":
    action, target, *args = sys.argv[1:]
    study = read_json("study.json")
    if action == "inspect":
        result = inspect_inputs(study, Path(args[0]))
    elif action == "screen":
        result = screen(study, Path(args[0]), Path(args[1]))
    elif action == "readback":
        result = readback(study, Path(args[0]), read_json(args[1]), Path.cwd() / "pdfsets")
    else:
        raise ValueError(action)
    write_json(target, result)
