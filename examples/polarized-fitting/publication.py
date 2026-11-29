"""Audit the published LHAPDF flavours, EKO contraction and native DIS predictions."""

import argparse
import json
import os
from pathlib import Path

from eko import EKO
from eko.basis_rotation import flavor_basis_pids
from evolven3fit.evolve import ExportGrid
import lhapdf
import numpy as np
from validphys.api import API

from analyse import axial_and_spin, data_prediction, first_moments, fk_reduce, score, whiten
from check_inputs import dataset_inputs, max_abs, pdf_basis, read_yaml, reference_pdfs


def selection(fit, name, planned):
    post = fit / "postfit"
    veto = json.loads((post / "veto_count.json").read_text())
    links = sorted((int(p.name.split("_")[-1]), int(p.resolve().name.split("_")[-1]))
                   for p in post.glob("replica_*") if p.is_symlink())
    expected = [r for r, passed in zip(sorted(planned, key=lambda r: f"replica_{r}"), veto["Total"], strict=True)
                if passed]
    assert links == list(enumerate(expected, 1))
    card = read_yaml(post / name / f"{name}.info")
    assert card["NumMembers"] == len(links) + 1 and card["ErrorType"] == "replicas"
    assert card["ForcePositive"] == 0 and card["OrderQCD"] == 1
    return links, veto


def member_aliases(fit, out, replicas):
    name = fit.name
    info = (fit / "nnfit" / f"{name}.info").read_text()
    result = {}
    for i in replicas:
        alias = f"{name}_preselection_{i}"
        location = out / alias
        location.mkdir(parents=True)
        (location / f"{alias}.info").write_text(info.replace("REPLACE_NREP", "1"))
        source = fit / "nnfit" / f"replica_{i}" / f"{name}.dat"
        (location / f"{alias}_0000.dat").symlink_to(os.path.relpath(source, location))
        result[i] = alias
    return result


def lhapdf_xf(member, pids, x, q):
    return np.array([[member.xfxQ(int(pid), float(z), float(q)) for z in x] for pid in pids])


def audit_evolution(fit, operator, supplied_theory, replicas, aliases, study, arrays):
    tol = study["tolerances"]
    pids = tuple(map(int, flavor_basis_pids))
    grids = [ExportGrid(**read_yaml(fit / "nnfit" / f"replica_{r}" / f"{fit.name}.exportgrid"))
             for r in replicas]
    assert [grid.replica for grid in grids] == replicas
    assert all(grid.q20 == supplied_theory["Q0"]**2 for grid in grids)
    record = []
    with EKO.read(operator) as eko:
        theory, op = eko.theory_card, eko.operator_card
        cfg = op.configs
        assert cfg.polarized and not cfg.time_like and theory.order == (2, 0)
        assert op.init == (supplied_theory["Q0"], supplied_theory["nf0"])
        assert theory.couplings.alphas == supplied_theory["alphas"]
        assert theory.couplings.ref == (supplied_theory["Qref"], supplied_theory["nfref"])
        assert theory.heavy.masses_scheme.name.upper() == supplied_theory["HQ"]
        np.testing.assert_array_equal([value.value for value in theory.heavy.masses],
                                      [supplied_theory[k] for k in ("mc", "mb", "mt")])
        np.testing.assert_array_equal(list(theory.heavy.matching_ratios)[:2],
                                      [supplied_theory["kcThr"], supplied_theory["kbThr"]])
        assert cfg.evolution_method.value.lower() == "truncated"
        x = eko.xgrid.raw
        np.testing.assert_array_equal(op.xgrid.raw, x)
        for grid in grids:
            np.testing.assert_array_equal(grid.xgrid, x)
        initial = np.asarray([g.pdfvalues[[g.pids.index(pid) for pid in pids]] for g in grids])
        assert supplied_theory["IC"] == 0
        assert not np.any(initial[:, [abs(pid) in (4, 5, 6, 22) for pid in pids], :])
        candidates = list(eko)
        targets = [min(candidates, key=lambda k: abs(np.log(np.sqrt(k[0])/q))) for q in study["scales_GeV"]]
        expected_list, observed_list = [], []
        for q2, nf in targets:
            q = q2**0.5
            with eko.operator((q2,nf)) as native:
                kernel = native.operator
                assert kernel.shape == (len(pids), len(x), len(pids), len(x))
                # Flatten input and output spaces independently of ekobox.apply.
                expected = (initial.reshape(len(grids), -1) @ kernel.reshape(initial[0].size, -1).T)
                expected = expected.reshape(len(grids), len(pids), len(x)) * x
            observed = np.array([lhapdf_xf(lhapdf.mkPDF(aliases[r], 0), pids, x, q) for r in replicas])
            np.testing.assert_allclose(observed, expected, atol=tol["grid_node_atol"], rtol=tol["grid_node_rtol"])
            expected_list.append(expected)
            observed_list.append(observed)
            record.append({"Q_GeV": q, "nf": nf, "flavour_node_max_abs": max_abs(expected-observed),
                           "entries_per_replica": len(pids)*len(x)})
        assert targets[0] == (supplied_theory["Q0"]**2, supplied_theory["nf0"])
        np.testing.assert_allclose(observed_list[0], initial*x, atol=tol["grid_node_atol"], rtol=tol["grid_node_rtol"])
        arrays.update(node_x=x, node_flavours=pids, node_expected=expected_list, node_observed=observed_list)
        identity = {"operator_card": op.raw, "theory_card": theory.raw,
                    "operator_targets": [list(ep) for ep in candidates],
                    "stored_version": eko.metadata.version, "PDG_pids": list(pids), "x_nodes": x.tolist()}
    return record, identity


def split_fks(datasets, axis, pdf, on_nodes, reference, tol):
    """Split a grid-vs-network difference into on- and off-node numerator terms."""
    entries, arrays = [], {}
    for name, ds in datasets.items():
        spec = ds.fkspecs[0]
        fk = spec.load_with_cuts(ds.cuts)
        grid = pdf_basis(pdf, fk.xgrid, fk.Q0)
        ids, new = fk_reduce(fk, grid)
        np.testing.assert_array_equal(ids, [i for _, n, i in axis if n == name])
        xmask = np.any(np.isclose(fk.xgrid[:, None], on_nodes, atol=0, rtol=1e-12), axis=1)
        delta = grid - reference[f"{name}.operand0_basis"]
        _, at_nodes = fk_reduce(fk, delta*xmask)
        _, off_nodes = fk_reduce(fk, delta*~xmask)
        denom_key = f"{name}.operand1"
        denominator = reference[denom_key] if denom_key in reference.files else 1.0
        at_nodes, off_nodes = at_nodes / denominator, off_nodes / denominator
        np.testing.assert_allclose(at_nodes + off_nodes, (new - reference[f"{name}.operand0"]) / denominator,
                                   atol=tol["fk_arithmetic_atol"], rtol=0)
        arrays[f"{name}.delta_node"] = at_nodes
        arrays[f"{name}.delta_off_node"] = off_nodes
        entries.append({"dataset": name, "fk_x_nodes": fk.xgrid.tolist(), "on_node_mask": xmask.tolist(),
                        "on_node_count": int(xmask.sum()), "off_node_count": int((~xmask).sum()),
                        "max_abs_on_node_observable_difference": max_abs(at_nodes),
                        "max_abs_off_node_observable_difference": max_abs(off_nodes)})
    return entries, arrays


def run(root, study, operator, analysis, out):
    name = study["fit_name"]
    fit = root / name
    tol = study["tolerances"]
    planned = study["replicas"]
    card = read_yaml(fit / "filter.yml")
    _, datasets, axis, covariance = dataset_inputs(fit, card)
    theory = API.theoryid(theoryid=card["theory"]["theoryid"]).get_description()
    bc, _, prior = reference_pdfs(card)
    out.mkdir()
    aliases = member_aliases(fit, out / "preselection-lhapdf", planned)
    lhapdf.pathsPrepend(str(out / "preselection-lhapdf"))
    lhapdf.pathsPrepend(str(fit / "postfit"))
    lhapdf.setVerbosity(0)
    links, veto = selection(fit, name, planned)
    good = [r for _, r in links]
    assert len(good) >= study["postfit"]["minimum"]
    with np.load(analysis / "inputs.npz") as z:
        data = z["data"]
    arrays = {"release_member": np.arange(len(good)+1), "release_error_to_original": good,
              "preselection_member": planned, "data": data, "covariance": covariance}
    node_checks, operator_id = audit_evolution(fit, operator, theory, planned, aliases, study, arrays)
    losses, differences = {}, []
    individual = []
    for r in planned:
        pdf = API.pdf(pdf=aliases[r])
        pdf.register_boundary(bc)
        y, terms = data_prediction(datasets, axis, pdf, bc, tol, keep_arrays=True)
        individual.append(y[0])
        arrays.update({f"preselection_{r}.{key}": value for key, value in terms.items()})
        with np.load(analysis / f"replica-{r}.npz") as ref:
            network = ref["data_prediction"]
            delta = y[0] - network
            w = whiten(delta, covariance)
            interpolation, split_arrays = split_fks(datasets, axis, pdf, arrays["node_x"], ref, tol)
            arrays.update({f"preselection_{r}.{k}": v for k, v in split_arrays.items()})
        differences.append(delta)
        losses[r] = {"absolute_max": max_abs(delta), "abs_whitened_max": max_abs(w),
                     "chi2_per_point": score(y[0]-data, covariance), "fk_node_coverage": interpolation}
        np.testing.assert_array_less(max_abs(w), tol["fk_off_node_abs_whitened_max"])
    arrays["grid_minus_network"] = differences

    released = API.pdf(pdf=name)
    released.register_boundary(bc)
    result, terms = data_prediction(datasets, axis, released, bc, tol, all_members=True, keep_arrays=True)
    selected = np.asarray(individual)[[planned.index(r) for r in good]]
    np.testing.assert_allclose(result[1:], selected, rtol=0, atol=tol["grid_node_atol"])
    np.testing.assert_allclose(result[0], selected.mean(axis=0), rtol=0, atol=tol["grid_node_atol"])
    arrays.update({f"released.{k}": v for k,v in terms.items()})
    arrays["published_data_predictions"] = result
    arrays["prior_data_predictions"] = data_prediction(datasets, axis, prior, bc, tol)[0][0]
    q0 = theory["Q0"]
    xoff = np.geomspace(*study["off_node_x_interval"], 201)
    curves, reference = [], []
    docs = [lhapdf.mkPDF(name, i) for i in range(len(links)+1)]
    prior_cv = lhapdf.mkPDF(prior.name, 0)
    bc_cv = lhapdf.mkPDF(bc.name, 0)
    pids = [-3,-2,-1,1,2,3,21]
    for q in study["scales_GeV"]:
        curves.append([lhapdf_xf(p, pids, xoff, q) for p in docs])
        reference.append(lhapdf_xf(prior_cv, pids, xoff, q))
    curves = np.asarray(curves)
    with np.load(analysis / "replica-1.npz") as constraint:
        constraint_scales = [constraint[f"{pos['dataset']}.q2"] for pos in card["positivity"]["posdatasets"]]
        probe_scales = sorted({q0, *np.sqrt(np.unique(np.concatenate(constraint_scales)))})
    residual = np.array([
        lhapdf_xf(bc_cv, pids, xoff, q) - np.abs([lhapdf_xf(p, pids, xoff, q) for p in docs])
        for q in probe_scales
    ])
    arrays.update(off_node_x=xoff, off_node_pids=pids, off_node_curves=curves, off_node_prior=reference,
                  off_node_flavour_diagnostic=residual)
    assert np.any(curves < 0)
    grid_moments = []
    for i, member in enumerate(docs):
        diag, mat = first_moments(lambda x: (
            axial_and_spin(pdf_basis(released, x, q0, all_members=True)[i])
        ), study)
        grid_moments.append(diag)
        arrays.update({f"published_{i}.{key}": value for key, value in mat.items()})
    result_json = dict(
        member_mapping=links, veto=veto, evolution_checks=node_checks, off_node_observables=losses,
        released_chi2_per_point=[score(row-data,covariance) for row in result],
        prior_chi2_per_point=score(arrays["prior_data_predictions"]-data, covariance),
        mean_observable_max_abs=max_abs(result[0]-selected.mean(axis=0)),
        published_grid_moments=grid_moments,
        pdf_level_central_boundary_probe={"Q_GeV": probe_scales, "x_range": study["off_node_x_interval"],
            "negative_by_scale_and_member": (residual < -tol["boundary_tensor_atol"]).sum(axis=(2,3)).tolist()},
    )
    with operator.open("rb") as source:
        from hashlib import file_digest
        operator_id["archive_sha256"] = file_digest(source, "sha256").hexdigest()
    np.savez_compressed(out / "publication.npz", **arrays)
    (out / "publication.json").write_text(json.dumps(result_json, indent=2) + "\n")
    import yaml
    (out / "operator.yml").write_text(yaml.safe_dump(operator_id, sort_keys=False))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for key in ("root", "study", "operator", "analysis", "output"):
        cli.add_argument(key, type=Path)
    args = cli.parse_args()
    run(args.root, json.loads(args.study.read_text()), args.operator, args.analysis, args.output)
