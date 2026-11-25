"""Check the local native dataset interface against validphys and frozen references."""

import argparse
import io
import json
import os
from pathlib import Path
import resource
import tarfile
import time

import lhapdf
import nnpdf_data
import numpy as np
import pandas as pd
from ruamel.yaml import YAML
from validphys.calcutils import calc_chi2
from validphys.convolution import central_predictions, predictions
from validphys.covmats import sqrt_covmat
from validphys.results import abs_chi2_data

from physics_agent.state.records import sha256
from physics_agent.tools.dataset_comparison import ExperimentalData, MemberPredictions, compare_dataset
from physics_agent.tools.nnpdf import dataset_arguments, local_api
from physics_agent.tools.pdf_derived import Ensemble
from physics_agent.tools.nnpdf_comparison import compare_nnpdf_dataset, prepare_nnpdf_dataset
from physics_agent.validation.contracts import load_task

PDFS = ("NNPDF31_nnlo_as_0118", "NNPDF40_nnlo_as_01180")
HERA = "HERA_NC_318GEV_EP-SIGMARED"
BCDMS = "BCDMS_NC_NOTFIXED_P_EM-F2"
TOLERANCES = {
    "data": {"atol": 0, "rtol": 0},
    "prediction": {"atol": 2e-14, "rtol": 2e-12},
    "legacy_direct": {"atol": 0, "rtol": 1e-5},  # Frozen T3 independent FK threshold.
    "covariance": {"atol": 1e-17, "rtol": 1e-11},
    "chi2": {"atol": 1e-8, "rtol": 1e-9},
}


def dump(path, payload):
    with path.open("x") as stream:
        json.dump(payload, stream, indent=2, allow_nan=False)
        stream.write("\n")


def check(actual, expected, kind):
    actual, expected = np.asarray(actual), np.asarray(expected)
    assert actual.shape == expected.shape, (actual.shape, expected.shape)
    np.testing.assert_allclose(actual, expected, **TOLERANCES[kind])
    return float(np.max(np.abs(actual - expected)))


def chi_values(group):
    return np.array(list(group["chi2_members"].values()))


def eig_chi2(data, prediction, cov):
    scales = np.sqrt(np.diag(cov))
    matrix = (cov / scales[:, None]) / scales[None, :]
    ev, vectors = np.linalg.eigh(matrix)
    assert ev.min() > 0
    projected = vectors.T @ ((prediction - data[:, None]) / scales[:, None])
    return np.sum(projected**2 / ev[:, None], axis=0)


def independent_groups(result, raw_cov):
    row_ids = result["point_ids"]
    data, pred = np.asarray(result["data"]), np.asarray(result["predictions"])
    summary, arrays = {}, {}
    for name, group in result["groups"].items():
        idx = [row_ids.index(p) for p in group["point_ids"]]
        c = raw_cov[np.ix_(idx, idx)]
        from_eig = eig_chi2(data[idx], pred[idx], c)
        mean_chi = eig_chi2(data[idx], pred[idx, 1:].mean(axis=1)[:, None], c)[0]
        summary[name] = {
            "npoints": group["npoints"],
            "eig_member_chi2_difference": check(chi_values(group), from_eig, "chi2"),
            "member0_chi2": group["chi2_member0"],
            "replica_mean_chi2": group["chi2_member_summary"]["central"],
            "replica_chi2_std": group["chi2_member_summary"]["error"],
            "chi2_at_mean_prediction": group["chi2_at_replica_mean_prediction"],
            "eig_mean_prediction_chi2_difference": check(group["chi2_at_replica_mean_prediction"], mean_chi, "chi2"),
            "covariance_condition_number": float(np.linalg.cond(c)),
            "scaled_covariance_condition_number": group["scaled_covariance_condition_number"],
        }
        arrays[f"point_id_{name}"] = np.asarray(group["point_ids"])
        arrays[f"covariance_{name}"] = c
        arrays[f"chi2_{name}"] = chi_values(group)
        arrays[f"eig_chi2_{name}"] = from_eig
    return summary, arrays


def native_results(api, args):
    d, t = api.results(**args)
    stats = abs_chi2_data((d, t))
    return np.asarray(d.central_value), np.asarray(d.covmat), np.asarray(t.rawdata), np.asarray(stats.replica_result.data).ravel()


def save_case(out, name, prepared, result, checks, extra_arrays=None):
    directory = out / name
    directory.mkdir()
    metadata = {key: result[key] for key in ("dataset", "point_mapping", "pdf_inputs")}
    dump(directory / "inputs.json", metadata)
    cov = prepared.experimental.covariance
    payload = {"data": prepared.experimental.values, "point_id": prepared.experimental.point_ids,
               "commondata_entry": np.asarray(prepared.experimental.point_ids) + 1, "covariance": cov}
    if extra_arrays:
        payload.update(extra_arrays)
    all_stats = {}
    for name, compare in result["comparisons"].items():
        groups, arrays = independent_groups(compare, cov)
        payload[f"predictions_{name}"] = compare["predictions"]
        payload[f"member_id_{name}"] = compare["member_ids"]
        for k, data in arrays.items():
            payload[f"{k}_{name}"] = data
        all_stats[name] = groups
    np.savez_compressed(directory / "arrays.npz", **payload)
    dump(directory / "checks.json", {"scientific": checks, "statistics": all_stats})
    return all_stats


def wjet(out, workflow):
    task = load_task(Path("configs/atlas-wplus-jet.json"))
    config = task["inputs"]
    input_ = config["dataset_input"]
    case = prepare_nnpdf_dataset(input_["dataset"], theoryid=config["theoryid"], variant=input_["variant"],
                                 unit="fb/GeV", cfactors=input_["cfac"], cuts="nocuts")
    result = compare_nnpdf_dataset(case, PDFS[0], replica_ddof=0)
    r = result["comparisons"][PDFS[0]]
    assert r["point_ids"] == list(range(16))
    args = dataset_arguments(config)
    args["use_pdferr"] = False
    api = local_api()
    d, c, p, chi = native_results(api, args)
    grade = json.loads((workflow / "grade.json").read_text())
    assert grade["status"] == "passed" and len(grade["checks"]) == 104 and all(k["passed"] for k in grade["checks"])
    table = pd.read_csv(workflow / "native/tables/dataset_chi2_table.csv", sep="\t", index_col=0)
    binning = pd.read_csv("benchmarks/nnpdf-wplus-jet-v1/binning.csv")
    native_bins = case.native_dataset.commondata.metadata.load_kinematics(fill_to_three=False, drop_minmax=False)
    assert list(native_bins.index) == list(binning.point_index + 1)
    group = r["groups"]["all"]
    extracted = {
        "central_mean": group["chi2_member0"], "npoints": group["npoints"],
        "chi2_per_data": group["chi2_member0_per_point"], "perreplica_mean": group["chi2_member_summary"]["central"],
        "perreplica_std": group["chi2_member_summary"]["error"],
    }
    metrics = {}
    for k, actual in extracted.items():
        expected = task["validation"]["expected"][k]
        assert abs(actual - expected["value"]) <= expected["atol"]
        metrics[k] = {"value": actual, "native_cli_difference": check(actual, table.iloc[0][k], "chi2"),
                      "frozen": expected}
    checks = {"native_data": check(r["data"], d, "data"), "native_covariance": check(r["covariance"], c, "covariance"),
              "native_member_predictions": check(r["predictions"], p, "prediction"),
              "native_member_chi2": check(chi_values(group), chi, "chi2"),
              "published_data_bins": check(d, binning.data_fb_per_GeV, "data"),
              "bin_edges": check(native_bins.loc[:, [("pT", "min"), ("pT", "max")]].to_numpy(),
                                 binning[["pT_W_min_GeV", "pT_W_max_GeV"]], "data"), "metrics": metrics}
    return save_case(out, "wjet", case, result, checks, {"native_predictions": p, "native_chi2": chi,
                                                       "native_covariance": c, "native_data": d})


def direct_hera_fixture(path, ids, name, members):
    """Independent contraction for this one frozen legacy DIS fixture.

    Adapted from T3-B2's independent raw FK check. The adapter under test
    never uses this reader or basis construction.
    """
    with tarfile.open(path) as archive:
        entry, = archive.getmembers()
        with archive.extractfile(entry) as stream:
            raw = stream.read().decode("ascii")
    sections = {}
    for line in raw.splitlines():
        if line.startswith(("{", "_")):
            section = line.lstrip("{").strip("_")
            sections[section] = []
        else:
            sections[section].append(line)
    grid = dict(line[1:].split(":", 1) for line in sections["GridInfo"])
    theory = dict(line[1:].split(":", 1) for line in sections["TheoryInfo"])
    assert grid["SETNAME"].strip() == "HERACOMBNCEP920" and int(grid["HADRONIC"]) == 0
    assert (int(theory["ID"]), int(theory["PTO"]), float(theory["alphas"])) == (200, 2, .118)
    x, q = np.array(sections["xGrid"], dtype=float), float(theory["Q0"])
    rows = np.loadtxt(io.StringIO("\n".join(sections["FastKernel"])))
    coords = rows[:, :2].astype(int)
    np.testing.assert_array_equal(coords, rows[:, :2])
    assert len(x) == int(grid["NX"]) and np.all(np.diff(x) > 0)
    assert len(np.unique(coords, axis=0)) == len(coords)
    assert np.all((coords >= 0) & (coords < [int(grid["NDATA"]), len(x)]))
    assert set(ids) <= set(coords[:, 0])
    active = np.array(" ".join(sections["FlavourMap"]).split(), dtype=int).astype(bool)
    assert rows.shape[1] == 2 + len(active) and not np.any(rows[:, 2:][:, ~active])
    kernel = np.zeros((int(grid["NDATA"]), len(x), len(active)))
    kernel[coords[:, 0], coords[:, 1]] = rows[:, 2:]

    def basis(pdf, xx):
        assert pdf.inRangeXQ(float(xx), q)
        f = pdf.xfxQ(float(xx), q)
        pids = (2, 1, 3, 4, 5)
        plus = [f[p] + f[-p] for p in pids]
        minus = [f[p] - f[-p] for p in pids]
        v = [sum(minus[:i]) - i * minus[i] for i in range(1, 5)] + [sum(minus)]
        t = [sum(plus[:i]) - i * plus[i] for i in range(1, 5)] + [sum(plus)]
        return [0.0, sum(plus), f[21], sum(minus), *v, *t]

    grids = []
    for member in members:
        pdf = lhapdf.mkPDF(name, int(member))
        assert pdf.memberID == member
        grids.append([basis(pdf, j) for j in x])
    return kernel[list(ids)].reshape(len(ids), -1) @ np.asarray(grids).reshape(len(members), -1).T


def check_input_pins(case, result, source):
    with (source / "input_hashes.json").open() as f:
        pins = json.load(f)["verified_files"]
    known = {Path(pin["path"]).name: pin["sha256"] for pin in pins}
    provenance = case.provenance
    records = [*provenance["dataset_files"], provenance["theory_card"]]
    records.extend(file for table in provenance["fk_tables"] for file in table["fk_files"])
    for pdf in result["pdf_inputs"].values():
        records.extend([pdf["set_file"], *pdf["member_files"].values()])
    assert all(known[Path(record["path"]).name] == record["sha256"] for record in records)
    return len(records)


def hera(out, source):
    case = prepare_nnpdf_dataset(HERA, theoryid=200, variant="legacy", unit="1", cuts="nocuts",
                                 select=lambda k: k["Q2"] >= 10, selection_label="Q2 >= 10 GeV^2")
    groups = {
        "low": case.kinematics.index[case.kinematics["Q2"] < 100],
        "high": case.kinematics.index[case.kinematics["Q2"] >= 100],
    }
    result = compare_nnpdf_dataset(case, PDFS, groups=groups, replica_ddof=0)
    reference = np.load(source / "arrays.npz", allow_pickle=False)
    ref_chi = pd.read_csv(source / "chi2_members.csv").set_index(["pdf", "scope", "member_id"]).sort_index()
    assert len(ref_chi) == 606 and ref_chi.index.is_unique
    frozen_kin = pd.read_csv(source / "points.csv")
    assert frozen_kin.commondata_entry.to_numpy().tolist() == [p + 1 for p in case.experimental.point_ids]
    common_checks = {"pins_matched": check_input_pins(case, result, source),
                     "kinematics": check(case.kinematics[["x", "Q2", "y"]], frozen_kin[["x", "Q2_GeV2", "y"]], "prediction"),
                     "data": check(case.experimental.values, reference["data_sigma_red"], "data")}
    arrays = {"frozen_data": reference["data_sigma_red"]}
    scientific = {"common": common_checks}
    api = local_api()
    rules = {"all": "Q2 >= 10", "low": "(Q2 >= 10) & (Q2 < 100)", "high": "Q2 >= 100"}
    sizes = {"all": 317, "low": 142, "high": 175}
    for name, compared in result["comparisons"].items():
        ids, member_ids = compared["point_ids"], compared["member_ids"]
        np.testing.assert_array_equal(ids, reference["point_id_all"])
        np.testing.assert_array_equal(member_ids, reference["member_id"])
        actual = np.asarray(compared["predictions"])
        frozen = reference[f"predictions_{name}"]
        direct = direct_hera_fixture(case.provenance["fk_tables"][0]["fk_files"][0]["path"], ids, name, member_ids)
        check_direct = check(actual, direct, "legacy_direct")
        arrays[f"independent_fk_predictions_{name}"] = direct
        arrays[f"frozen_predictions_{name}"] = frozen
        pdf_checks = {"frozen_members": check(actual, frozen, "prediction"), "direct_fk_max_abs": check_direct,
                      "direct_fk_max_rel": float(np.max(np.abs((actual-direct)/direct))), "groups": {}}
        for scope, group in compared["groups"].items():
            points = group["point_ids"]
            assert group["npoints"] == sizes[scope]
            np.testing.assert_array_equal(points, reference[f"point_id_{scope}"])
            idx = [ids.index(i) for i in points]
            c = case.experimental.covariance[np.ix_(idx, idx)]
            args = dict(dataset_input=dict(dataset=HERA, variant="legacy"), pdf=name, theoryid=200,
                        use_cuts="internal", filter_rules=[dict(dataset=HERA, rule=rules[scope])],
                        use_t0=False, use_pdferr=False)
            native_spec = api.dataset(**args)
            np.testing.assert_array_equal(native_spec.cuts.load(), points)
            d, nc, p, chi = native_results(api, args)
            historical = ref_chi.loc[(name, scope)].loc[member_ids, "chi2"].to_numpy()
            arrays[f"frozen_covariance_{scope}"] = reference[f"covariance_{scope}"]
            arrays[f"native_chi2_{scope}_{name}"] = chi
            arrays[f"frozen_chi2_{scope}_{name}"] = historical
            pdf_checks["groups"][scope] = {
                "native_data": check(case.experimental.values[idx], d, "data"),
                "native_prediction": check(actual[idx], p, "prediction"),
                "native_covariance": check(c, nc, "covariance"),
                "frozen_covariance": check(c, reference[f"covariance_{scope}"], "covariance"),
                "native_chi2": check(chi_values(group), chi, "chi2"),
                "frozen_chi2": check(chi_values(group), historical, "chi2"),
            }
        scientific[name] = pdf_checks
    low, high = ([result["comparisons"][PDFS[0]]["point_ids"].index(i) for i in groups[key]] for key in ("low", "high"))
    common_checks["nonzero_cross_group_covariance_cells"] = int(np.count_nonzero(case.experimental.covariance[np.ix_(low, high)]))
    assert common_checks["nonzero_cross_group_covariance_cells"] > 0
    reference.close()
    return save_case(out, "hera", case, result, scientific, arrays)


def rejects(operation, match):
    try:
        operation()
    except ValueError as exc:
        assert match in str(exc), str(exc)
        return str(exc)
    raise AssertionError(f"Expected rejection containing {match!r}")


def bcdms(out):
    api = local_api()
    inp = dict(dataset=BCDMS, variant="legacy")
    args = dict(dataset_input=inp, theoryid=200, use_cuts="internal", use_pdferr=False)
    spec = api.dataset(**args)
    native_ids = spec.cuts.load()
    chosen = [int(i) for i in native_ids[::3]][::-1]
    opts = dict(theoryid=200, variant="legacy", unit="1", cuts="internal", point_ids=chosen,
                covariance="t0", t0_pdf=PDFS[0])
    case = prepare_nnpdf_dataset(BCDMS, **opts)
    result = compare_nnpdf_dataset(case, PDFS, replica_ddof=0, confidence_level=90)
    assert set(case.experimental.point_ids) == set(chosen)
    assert all(r["groups"]["all"]["chi2_member_summary"]["replica_ddof"] == 0
               for r in result["comparisons"].values())
    frame = central_predictions(spec, api.pdf(pdf=PDFS[0]))
    native_cov = api.covariance_matrix(**args, use_t0=True, t0pdfset=PDFS[0])
    exp_cov = api.covariance_matrix(**args, use_t0=False)
    order = [list(native_ids).index(i) for i in case.experimental.point_ids]
    expected = native_cov[np.ix_(order, order)]
    ref = frame.loc[list(case.experimental.point_ids), 0].to_numpy()
    covariance = case.experimental.covariance
    checks = {
        "native_cut_count": len(native_ids), "total_original": spec.commondata.ndata, "selected_count": len(order),
        "native_t0_cov": check(covariance, expected, "covariance"),
        "native_t0_reference": check(case.provenance["covariance"]["t0_reference"]["predictions"], ref, "prediction"),
        "data_vs_t0_max_delta": float(np.max(np.abs(exp_cov[np.ix_(order, order)] - covariance))),
        "ensembles_independent": result["comparisons"][PDFS[0]]["ensemble"]["identity"]
                                != result["comparisons"][PDFS[1]]["ensemble"]["identity"],
    }
    assert checks["ensembles_independent"] and checks["data_vs_t0_max_delta"] > 0
    native_arrays = {}
    for name, compared in result["comparisons"].items():
        raw = predictions(spec, api.pdf(pdf=name)).loc[list(case.experimental.point_ids)]
        np.testing.assert_array_equal(raw.columns, compared["member_ids"])
        native_chi = calc_chi2(sqrt_covmat(expected), raw.to_numpy() - case.experimental.values[:, None])
        checks[name] = {"predictions": check(compared["predictions"], raw, "prediction"),
                        "native_chi2": check(chi_values(compared["groups"]["all"]), native_chi, "chi2")}
        native_arrays[f"native_chi2_{name}"] = native_chi

    ids = case.experimental.point_ids
    original = result["comparisons"][PDFS[0]]
    stable = MemberPredictions(case.experimental.identity, Ensemble(**original["ensemble"]), ids,
                               original["member_ids"], original["predictions"])
    reversed_ = MemberPredictions(stable.dataset_identity, stable.ensemble, ids[::-1], stable.member_ids[::-1],
                                  stable.values[::-1, ::-1])
    permuted = ExperimentalData(case.experimental.identity, ids, case.experimental.values, ids[::-1],
                                covariance[::-1, ::-1], case.experimental.covariance_label)
    checks["permuted_axes_chi2"] = check(chi_values(original["groups"]["all"]),
                                        chi_values(compare_dataset(permuted, reversed_)["groups"]["all"]), "chi2")
    checks["rejections"] = {
        "unknown_point": rejects(lambda: prepare_nnpdf_dataset(BCDMS, **(opts | {"point_ids": [-1]})), "nonnegative"),
        "absent_point": rejects(lambda: prepare_nnpdf_dataset(BCDMS, **(opts | {"point_ids": [999999]})), "outside"),
        "duplicate_point": rejects(lambda: prepare_nnpdf_dataset(BCDMS, **(opts | {"point_ids": [chosen[0]] * 2})), "unique"),
        "bool_id": rejects(lambda: prepare_nnpdf_dataset(BCDMS, **(opts | {"point_ids": [True, chosen[0]]})), "integer"),
        "missing_member": rejects(lambda: MemberPredictions(stable.dataset_identity, stable.ensemble, stable.point_ids,
                                                             stable.member_ids[:-1], stable.values[:, :-1]), "Complete"),
    }
    nonsymmetric = covariance.copy()
    nonsymmetric[0, 1] += covariance[0, 0]
    notpd = np.eye(len(ids))
    notpd[:2, :2] = [[1, 2], [2, 1]]
    for label, matrix, match in (("asymmetric", nonsymmetric, "not symmetric"), ("non_pd", notpd, "not positive definite")):
        checks["rejections"][label] = rejects(lambda: ExperimentalData(
            case.experimental.identity, ids, case.experimental.values, ids, matrix, label), match)
    return save_case(out, "bcdms", case, result, checks, {**native_arrays, "native_t0_covariance": expected,
                                                       "fixed_t0_prediction": ref,
                                                       "data_centred_covariance": exp_cov[np.ix_(order, order)]})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--theory-share", required=True, type=Path)
    parser.add_argument("--pdf-path", required=True, type=Path)
    parser.add_argument("--wjet-workflow", required=True, type=Path)
    parser.add_argument("--t3-reference", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    args.output.mkdir(parents=True)
    yaml = YAML(typ="safe")
    profile = yaml.load((Path(nnpdf_data.__file__).parent / "nnprofile_default.yaml").read_text())
    profile["nnpdf_share"] = str(args.theory_share.resolve(strict=True))
    profile_file = args.output.resolve() / "nnprofile.yaml"
    with profile_file.open("x") as stream:
        yaml.dump(profile, stream)
    os.environ["NNPDF_PROFILE_PATH"] = str(profile_file)
    lhapdf.setPaths([str(args.pdf_path.resolve(strict=True)), *lhapdf.paths()])
    lhapdf.setVerbosity(0)
    t3_files = [args.t3_reference / n for n in ("arrays.npz", "chi2_members.csv", "input_hashes.json", "points.csv")]
    pins = {str(p): sha256(p) for p in t3_files}
    dump(args.output / "preflight.json", {"tolerances": TOLERANCES, "frozen_t3": pins})
    all_cases = {"status": "passed"}
    for name, operation in (
        ("wjet", lambda: wjet(args.output, args.wjet_workflow)),
        ("hera", lambda: hera(args.output, args.t3_reference)),
        ("bcdms", lambda: bcdms(args.output)),
    ):
        print(name, flush=True)
        started = time.monotonic()
        all_cases[name] = {"statistics": operation(), "seconds": time.monotonic() - started}
    assert all(sha256(Path(p)) == digest for p, digest in pins.items())
    all_cases["max_rss_KiB"] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    dump(args.output / "validation.json", all_cases)


if __name__ == "__main__":
    main()
