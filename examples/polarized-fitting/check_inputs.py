"""Reconstruct source covariance, recorded draws, splits, TSR and fixed boundaries."""

import argparse
from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path
from zipfile import ZipFile

from eko.basis_rotation import flavor_basis_pids, rotate_flavor_to_evolution
import numpy as np
import pandas as pd
from validphys.api import API
from validphys.convolution import central_predictions
from validphys.utils import yaml_safe


def read_yaml(path):
    return yaml_safe.load(path.read_text())


def read_npz(path):
    with np.load(path) as archive:
        if not path.name.startswith("sampling-") or "has_positivity_mask" in archive:
            return dict(archive)
        try:
            return dict(archive)
        except ValueError:
            # Early captures serialized None. Compare its bytes without loading a pickle.
            expected = BytesIO()
            np.save(expected, np.asarray(None), allow_pickle=True)
            with ZipFile(path) as packed:
                if packed.read("positivity_mask.npy") != expected.getvalue():
                    raise ValueError(f"unexpected serialized mask in {path}") from None
            values = {key: archive[key] for key in archive if key != "positivity_mask"}
            values["positivity_mask"] = np.zeros(len(values["target"]), dtype=bool)
            values["has_positivity_mask"] = np.asarray(False)
            return values


def dataset_inputs(fit, card):
    args = dict(theoryid=card["theory"]["theoryid"], use_cuts="internal",
                filter_defaults={k: card["datacuts"][k] for k in ("q2min", "w2min")})
    resolved = [API.dataset(dataset_input=item, **args) for item in card["dataset_inputs"]]
    datasets = {d.name: d for d in resolved}
    (path,) = (fit / "tables").glob("*fitting_covmat_table.csv")
    frame = pd.read_csv(path, sep="\t", header=[0, 1, 2], index_col=[0, 1, 2],
                        float_precision="round_trip")
    axis = list(frame.index)
    assert axis == [(g, d, int(i)) for g, d, i in frame.columns]
    return args, datasets, axis, frame.to_numpy()


def reference_pdfs(card):
    cuts = card["datacuts"]
    bc = API.pdf(pdf=cuts["unpolarized_bc"])
    pos_bc = API.pdf(pdf=card["positivity_bound"]["unpolarized_bc"])
    t0 = API.pdf(pdf=cuts["t0pdfset"])
    t0.register_boundary(bc)
    assert t0.is_polarized and not bc.is_polarized
    return bc, pos_bc, t0


def source_covariance(datasets, axis, t0_pdf):
    data, t0, variance, sources, legacy = np.zeros(len(axis)), np.zeros(len(axis)), np.zeros(len(axis)), {}, {}
    for name, ds in datasets.items():
        take = np.array([j for j, (_, d, _) in enumerate(axis) if d == name])
        ids = np.array([axis[j][2] for j in take])
        meta = ds.commondata.metadata
        np.testing.assert_array_equal(ds.cuts.load(), ids)
        raw = read_yaml(meta.path_data_central)["data_central"]
        data[take] = np.asarray(raw)[ids]
        cd = ds.load_commondata()
        legacy[name] = cd.legacy_names[0] if cd.legacy_names is not None else cd.setname
        assert cd.commondataproc.endswith("_POL")
        np.testing.assert_array_equal(data[take], cd.central_values)
        predicted = central_predictions(ds, t0_pdf)
        np.testing.assert_array_equal(predicted.index, ids)
        t0[take] = predicted[0]
        for path in meta.paths_uncertainties:
            block = read_yaml(path)
            for key, definition in block["definitions"].items():
                kind = definition["type"]
                values = np.array([block["bins"][i][key] for i in ids])
                if kind == "SKIP":
                    continue
                if definition["treatment"] == "MULT":
                    values = values / data[take] * t0[take]
                else:
                    assert definition["treatment"] == "ADD"
                if key == "stat" or kind in ("UNCORR", "THEORYUNCORR"):
                    variance[take] += values**2
                else:
                    label = (name, path.name, key) if kind in ("CORR", "THEORYCORR") else kind
                    sources.setdefault(label, np.zeros(len(axis)))[take] = values
    matrix = np.diag(variance)
    for shifts in sources.values():
        matrix += np.outer(shifts, shifts)
    return data, t0, matrix, legacy, variance, sources


def pdf_basis(pdf, x, q0, all_members=False):
    storage = pdf.load() if all_members else pdf.load_t0()
    grid = storage.grid_values(list(flavor_basis_pids), x, [q0])[..., 0]
    return np.einsum("bf,mfx->mbx", rotate_flavor_to_evolution, grid)


def max_abs(value):
    return float(np.max(np.abs(value), initial=0.0))


def boundaries(capture, card, bc, pos_bc, tolerance):
    boundaries = {}
    checks = []
    for path in sorted(capture.glob("boundary-*.json")):
        identity = json.loads(path.read_text())
        item = read_npz(path.with_suffix(".npz"))
        name, operand = identity["dataset"], identity["operand"]
        pos = identity["op"].startswith("SUBTRACT_ABS")
        source = pos_bc if pos else bc
        n_std = card["positivity_bound"]["n_std"] if pos else 0
        assert (identity["pdf_axis"] == 0 and identity["convolution_types"] == ["UnpolPDF"]
                and identity["pdf"] == source.name and identity["n_std"] == n_std)
        members = pdf_basis(source, item["x"], identity["q0"], all_members=True)
        expected = members[0] + n_std * members[1:].std(axis=0, ddof=0)
        observed = item["tensor"][0, 0].T
        np.testing.assert_allclose(observed, expected, rtol=0, atol=tolerance)
        boundaries[name, operand] = (item["x"], observed, expected)
        checks.append(dict(identity, max_abs_reconstruction=max_abs(observed - expected)))
    if not checks:
        raise ValueError("no fixed boundary tensors were captured")
    return boundaries, checks


def seed_from(base, replica):
    return int(np.random.RandomState(base).randint(2**31, size=replica)[-1])


def salt(name):
    return int(sha256(name.encode()).hexdigest(), 16) % 10**8


def training_arrays(root, fit, card, replica, axis, datasets, matrix, data, legacy, tol):
    capture = root / f"capture-{replica}"
    repdir = fit / "nnfit" / f"replica_{replica}"
    files = sorted(capture.glob("fitting-*.npz"))
    mask = np.zeros(len(axis), dtype=bool)
    pseudo = np.empty(len(axis))
    tr_precision, vl_precision = [], []
    groups = []
    for path in files:
        a = read_npz(path)
        group = str(a["group"])
        groups.append(group)
        take = np.array([j for j, (g, _, _) in enumerate(axis) if g == group])
        sub = matrix[np.ix_(take, take)]
        np.testing.assert_allclose(sub, a["covariance"], rtol=tol["matrix_rtol"], atol=tol["matrix_atol"])
        np.testing.assert_array_equal(data[take], a["experimental_data"])
        tr, vl = a["training_mask"], a["validation_mask"]
        np.testing.assert_array_equal(vl, ~tr)
        rng = np.random.default_rng(seed_from(card["trvlseed"], replica) + salt(group))
        split = []
        for name in dict.fromkeys(axis[j][1] for j in take):
            n = sum(axis[j][1] == name for j in take)
            local = np.arange(n) < int(n * datasets[name].frac)
            rng.shuffle(local)
            split.extend(local)
        np.testing.assert_array_equal(tr, split)
        mask[take] = tr
        pseudo[take[tr]] = a["training_target"]
        pseudo[take[vl]] = a["validation_target"]
        tr_precision.append(a["training_precision"])
        vl_precision.append(a["validation_precision"])
        for key, subset in (("true_precision", np.full(len(tr), True)),
                            ("training_precision", tr), ("validation_precision", vl)):
            cov = sub[np.ix_(subset, subset)]
            np.testing.assert_allclose(a[key] @ cov, np.eye(len(cov)), atol=1e-10, rtol=0)
    assert groups == list(dict.fromkeys(g for g, _, _ in axis))
    sample_checks = []
    all_groups = [np.array([j for j, (gg, _, _) in enumerate(axis) if gg == g]) for g in groups]
    all_groups.append(np.arange(len(axis)))
    for path in sorted(capture.glob("sampling-*.npz")):
        a = read_npz(path)
        take, = [indices for indices in all_groups
                  if len(a["target"]) == len(indices) and np.array_equal(a["target"], data[indices])]
        names = dict.fromkeys(axis[j][1] for j in take)
        seed = seed_from(card["mcseed"], replica) + salt("-".join(legacy[name] for name in names))
        assert a["seed"] == seed
        assert not np.any(a["positivity_mask"])
        sub = matrix[np.ix_(take, take)]
        np.testing.assert_allclose(a["covariance"], sub, rtol=tol["matrix_rtol"], atol=tol["matrix_atol"])
        root_cov = np.linalg.cholesky(sub)
        np.testing.assert_allclose(root_cov, a["factor"], rtol=tol["matrix_rtol"], atol=tol["matrix_atol"])
        expected = data[take] + root_cov @ np.random.default_rng(seed).normal(size=len(take))
        np.testing.assert_allclose(a["generated"], expected, atol=1e-12, rtol=0)
        sample_checks.append({"seed": seed, "n": len(take), "negative": int((expected < 0).sum()),
                              "matches_training": bool(np.allclose(expected, pseudo[take],
                                                               rtol=0, atol=tol["pseudodata_atol"]))})
    assert sum(record["n"] for record in sample_checks if record["matches_training"]) in (len(axis), 2*len(axis))
    for ending, keep in (("pseudodata_table.csv", np.ones(len(axis), dtype=bool)),
                         ("training_pseudodata.csv", mask), ("validation_pseudodata.csv", ~mask)):
        (path,) = repdir.glob("*" + ending)
        saved = pd.read_csv(path, sep="\t", index_col=[0, 1, 2], float_precision="round_trip")
        assert list(saved.index) == [axis[j] for j in np.flatnonzero(keep)]
        np.testing.assert_allclose(saved[f"replica {replica}"], pseudo[keep], rtol=0, atol=tol["pseudodata_atol"])
    tsr_files = sorted(capture.glob("tsr-*.npz"))
    assert tsr_files
    tsr_seed = seed_from(card["nnseed"], replica)
    rng = np.random.default_rng(tsr_seed)
    target = np.array([rng.normal(1.2756, 0.0013), rng.normal(0.5850, 0.025)])
    trained = read_npz(tsr_files[0])
    np.testing.assert_array_equal(trained["seed"], [tsr_seed])
    np.testing.assert_array_equal(trained["targets"].ravel(), target.astype("float32"))
    return pseudo, mask, target, tr_precision, vl_precision, sample_checks


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("root", "study", "output"):
        parser.add_argument(name, type=Path)
    parser.add_argument("replica", type=int)
    cli = parser.parse_args()
    study = json.loads(cli.study.read_text())
    tol = study["tolerances"]
    fit = cli.root / study["fit_name"]
    card = read_yaml(fit / "filter.yml")
    _, datasets, axis, native_matrix = dataset_inputs(fit, card)
    bc, pos_bc, t0 = reference_pdfs(card)
    data, _, matrix, legacy, _, _ = source_covariance(datasets, axis, t0)
    np.testing.assert_allclose(matrix, native_matrix, atol=tol["matrix_atol"], rtol=tol["matrix_rtol"])
    assert card["fitting"]["fitbasis"] == "POLARIZED_EVOL_CMP"
    assert card["fitting"]["sum_rules"] == "TSR" and card["parameters"]["nodes_per_layer"][-1] == 6
    cap = cli.root / f"capture-{cli.replica}"
    _, b = boundaries(cap, card, bc, pos_bc, tol["boundary_tensor_atol"])
    assert {r["op"] for r in b} >= {"RATIO", "SUBTRACT_ABS", "SUBTRACT_ABSPAIR"}
    pseudo, mask, targets, _, _, samples = training_arrays(
        cli.root, fit, card, cli.replica, axis, datasets, matrix, data, legacy, tol)
    record = {"replica": cli.replica, "data_points": len(axis), "training_points": int(mask.sum()),
              "negative_pseudodata": int((pseudo < 0).sum()), "tsr_targets": targets.tolist(),
              "sampling": samples, "boundaries": b, "covariance_max_abs": max_abs(matrix - native_matrix),
              "native_export_tsr_seed": read_npz(cap / "tsr-01.npz")["seed"].tolist(),
              "native_export_tsr_targets": read_npz(cap / "tsr-01.npz")["targets"].ravel().tolist()}
    with cli.output.open("x") as out:
        json.dump(record, out, indent=2)
        out.write("\n")


if __name__ == "__main__":
    main()
