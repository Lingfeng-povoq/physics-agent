"""Audits based on protected source data, stored training arrays and recovered weights."""

import argparse
from hashlib import sha256
import json
from pathlib import Path

import numpy as np
import yaml
from pineappl.grid import Grid
from scipy.integrate import simpson
from scipy.linalg import cholesky, solve_triangular
from validphys.api import API
from validphys.convolution import central_predictions, predictions
from validphys.core import FKTableSpec

from check_inputs import (boundaries, dataset_inputs, max_abs, pdf_basis, read_yaml,
                          reference_pdfs, source_covariance, training_arrays)
from restore import network


def digest(path):
    return {"path": str(path), "sha256": sha256(path.read_bytes()).hexdigest()}


def fk_reduce(fk, basis):
    table = fk.sigma
    row_ids = table.index.get_level_values(0).to_numpy()
    x_index = table.index.get_level_values(1).to_numpy()
    arrays = basis[:, table.columns.to_numpy(), :][:, :, x_index]
    contributions = np.einsum("mcr,rc->mr", arrays, table.to_numpy())
    ids = fk.data_index
    result = np.array([contributions[:, row_ids == i].sum(axis=1) for i in ids]).T
    return np.asarray(ids), result


def data_prediction(datasets, axis, pdf, boundary, tol, *, all_members=False, keep_arrays=False):
    total, arrays = [], {}
    for name, ds in datasets.items():
        ids = [i for _, nm, i in axis if nm == name]
        terms = []
        for j, spec in enumerate(ds.fkspecs):
            fk = spec.load_with_cuts(ds.cuts)
            (conv,) = fk.convolution_types
            assert conv == ("PolPDF" if j == 0 else "UnpolPDF")
            own_pdf = pdf if conv == "PolPDF" else boundary
            vals = pdf_basis(own_pdf, fk.xgrid, fk.Q0, all_members and conv == "PolPDF")
            point, term = fk_reduce(fk, vals)
            np.testing.assert_array_equal(ids, point)
            terms.append(term)
            if keep_arrays:
                arrays[f"{name}.operand{j}"] = term
                arrays[f"{name}.operand{j}_basis"] = vals
                if spec.cfactors:
                    ((factor,),) = spec.load_cfactors()
                    bare_spec = FKTableSpec(spec.fkpath, None, spec.metadata)
                    _, bare = fk_reduce(bare_spec.load_with_cuts(ds.cuts), vals)
                    np.testing.assert_allclose(term, bare * factor.central_value[point],
                                               rtol=0, atol=tol["fk_arithmetic_atol"])
                    arrays[f"{name}.operand{j}_uncorrected"] = bare
                    arrays[f"{name}.operand{j}_correction"] = factor.central_value[point]
                    arrays[f"{name}.operand{j}_correction_uncertainty"] = factor.uncertainty[point]
                else:
                    arrays[f"{name}.operand{j}_correction"] = np.ones(len(ids))
        if ds.op == "NULL":
            (result,) = terms
        elif ds.op == "RATIO":
            numerator, denominator = terms
            if np.any(~np.isfinite(denominator) | (np.abs(denominator) <= tol["denominator_floor"])):
                raise ValueError(f"undefined or small denominator in {name}")
            result = numerator / denominator
        else:
            raise ValueError(f"unsupported polarized DIS operation: {ds.op}")
        native = (predictions if all_members else central_predictions)(ds, pdf)
        np.testing.assert_array_equal(native.index, ids)
        np.testing.assert_allclose(result, native.to_numpy().T, rtol=0, atol=tol["fk_arithmetic_atol"])
        total.append(result)
        if keep_arrays:
            arrays[f"{name}.prediction"] = result
            arrays[f"{name}.native_prediction"] = native.to_numpy().T
    return np.concatenate(total, axis=1), arrays


def data_identity(datasets, arrays):
    evidence = {}
    for name, ds in datasets.items():
        ids = ds.cuts.load()
        meta = ds.commondata.metadata
        kine = meta.load_kinematics(fill_to_three=False).xs("mid", axis=1, level=1)
        arrays[f"{name}.point_id"] = ids
        arrays[f"{name}.kine_x"] = kine["x"].to_numpy()[ids]
        arrays[f"{name}.kine_q2"] = kine["Q2"].to_numpy()[ids]
        operands = []
        for spec in ds.fkspecs:
            (path,) = spec.fkpath
            grid = Grid.read(str(path))
            metadata = grid.metadata
            idx = [metadata[f"x{j+1}_label"] for j in range(len(grid.bin_limits()[0]))]
            for j, key in enumerate(idx):
                if key in kine:
                    observed = np.array(grid.bin_limits())[ids, j]
                    expected = kine[key].to_numpy()[ids]
                    np.testing.assert_allclose(observed, np.repeat(expected[:, None], 2, axis=1),
                                               atol=1e-14, rtol=0)
            raw = json.loads(metadata["runcard"])
            fk = spec.load_with_cuts(ds.cuts)
            operands.append(dict(
                digest(path), q0=fk.Q0, convolution_types=list(fk.convolution_types),
                channel_indices=list(map(int, fk.sigma.columns)), fk_x_nodes=fk.xgrid.tolist(), axes=idx,
                target=raw["TargetDIS"], observable=list(raw["observables"]), description=metadata["description"],
                factors=[digest(cf) for group in spec.cfactors for cf in group], y_unit=metadata["y_unit"],
                theory_card=yaml.safe_load(metadata["theory_card"]),
                evolution_flags=yaml.safe_load(metadata["eko_operator_card"])["configs"],
            ))
        paths = [meta.path_data_central, meta.path_kinematics, *meta.paths_uncertainties,
                 meta.path_data_central.with_name("metadata.yaml")]
        evidence[name] = {"operation": ds.op, "retained_ids": ids.tolist(), "raw_points": meta.ndata,
                          "variant": meta.applied_variant, "source_files": [digest(p) for p in paths],
                          "operands": operands}
    return evidence


def constraint_diagnostics(net, pos, integ, bound, tol):
    results, arrays = [], {}
    for ds in [*pos, *integ]:
        terms = []
        for j, spec in enumerate(ds.fkspecs):
            fk = spec.load_with_cuts(ds.cuts)
            sources = bound.get((ds.name, j))
            if sources is None:
                basis = pdf_basis(net, fk.xgrid, fk.Q0)
            else:
                x, _, shifted = sources
                np.testing.assert_array_equal(x, fk.xgrid)
                basis = shifted[None, ...]
            ids, value = fk_reduce(fk, basis)
            terms.append(value[0])
            arrays[f"{ds.name}.operand{j}.x"] = fk.xgrid
        if ds.op == "SUBTRACT_ABS":
            a, b = terms
            residual = a - np.abs(b)
        elif ds.op == "SUBTRACT_ABSPAIR":
            a, b, c, d = terms
            residual = (a + b) - np.abs(c + d)
        elif ds.op == "NULL":
            (residual,) = terms
        else:
            raise ValueError(f"unsupported constraint operation: {ds.op}")
        if ds.op.startswith("SUBTRACT"):
            # For the native training comparison the unpolarized boundary is a fixed
            # shifted FK-basis tensor. The public validphys comparison uses member 0.

            tabs = [spec.load_with_cuts(ds.cuts) for spec in ds.fkspecs]
            native_values = []
            for j, table in enumerate(tabs):
                dense = table.get_np_fktable()
                basis = bound.get((ds.name, j))
                grid = (basis[1] if basis is not None else pdf_basis(net, table.xgrid, table.Q0)[0])
                selected = grid[table.luminosity_mapping].T
                native_values.append(np.einsum("dfx,xf->d", dense.astype("float32"), selected))
            from n3fit.backends import operations

            native_result = np.asarray(operations.c_to_py_fun(ds.op)(native_values))
            np.testing.assert_allclose(residual, native_result, atol=tol["boundary_tensor_atol"], rtol=0)
        else:
            native_result = central_predictions(ds, net)[0].to_numpy()
            np.testing.assert_allclose(residual, native_result, atol=tol["fk_arithmetic_atol"], rtol=0)
        paths = [digest(path) for spec in ds.fkspecs for path in spec.fkpath]
        arrays[f"{ds.name}.point_id"] = ids
        arrays[f"{ds.name}.terms"] = np.asarray(terms)
        arrays[f"{ds.name}.residual"] = residual
        arrays[f"{ds.name}.native_operation_residual"] = native_result
        kine = ds.commondata.metadata.load_kinematics(fill_to_three=False).xs("mid", axis=1, level=1)
        arrays[f"{ds.name}.x"] = kine["x"].to_numpy()[ids]
        arrays[f"{ds.name}.q2"] = kine["Q2"].to_numpy()[ids]
        results.append({"dataset": ds.name, "operation": ds.op, "n": len(ids), "fk": paths,
                        "negative": int((residual < -tol["boundary_tensor_atol"]).sum()),
                        "smallest": float(residual.min()), "max_abs_operand_replay": max_abs(residual-native_result)})
    return results, arrays


def axial_and_spin(grid):
    """FK basis ordering is photon, singlet, g, V... then nonsinglet plus."""
    return grid[[9, 10, 1, 2]]


def first_moments(evaluate, study):
    # dy = dx / x. The integrand is x*Delta f evaluated at exp(y).
    rows, integration = [], {}
    stops = [*study["moment_xmin"], study["moment_xmax"]]
    for lower, upper in [*((x, study["moment_xmax"]) for x in study["moment_xmin"]),
                         *zip(stops[:-1], stops[1:]), (study["moment_xmax"], 1)]:
        log_grid = np.linspace(np.log(lower), np.log(upper), 2001)
        vals = evaluate(np.exp(log_grid))
        fine = simpson(vals, x=log_grid)
        coarse = simpson(vals[:, ::2], x=log_grid[::2])
        rows.append({"xmin": lower, "xmax": upper, "first_moments": fine.tolist(),
                     "mesh_change": np.abs(fine - coarse).tolist()})
        integration[f"moment_{len(rows)-1:02d}"] = np.vstack((np.exp(log_grid), vals))
    return rows, integration


def whiten(residual, cov):
    return solve_triangular(cholesky(cov, lower=True), residual, lower=True)


def score(residual, cov):
    w = whiten(residual, cov)
    return float(w @ w / len(w))


def run(root, study, out):
    from n3fit.backends import set_initial_state
    from n3fit.msr import gen_integration_input
    import keras

    set_initial_state(debug=False, max_cores=1, double_precision=False)
    name = study["fit_name"]
    fit = root / name
    tol = study["tolerances"]
    card = read_yaml(fit / "filter.yml")
    q0 = API.theoryid(theoryid=card["theory"]["theoryid"]).get_description()["Q0"]
    args, datasets, axis, c_native = dataset_inputs(fit, card)
    bc, pos_bc, prior = reference_pdfs(card)
    experimental, t0, cov, legacy, diag, sources = source_covariance(datasets, axis, prior)
    np.testing.assert_allclose(c_native, cov, atol=tol["matrix_atol"], rtol=tol["matrix_rtol"])
    out.mkdir()
    arrays = dict(
        group=[g for g, _, _ in axis], dataset=[d for _, d, _ in axis],
        point_id=[i for _, _, i in axis], data=experimental, t0=t0, covariance=cov,
        native_covariance=c_native, independent_variance=diag, error_source_names=list(map(str, sources)),
        error_vectors=np.asarray(list(sources.values())),
    )
    metadata = data_identity(datasets, arrays)
    prior_replay, prior_arrays = data_prediction(datasets, axis, prior, bc, tol, keep_arrays=True)
    np.testing.assert_allclose(prior_replay[0], t0, rtol=0, atol=tol["fk_arithmetic_atol"])
    arrays.update({f"t0.{k}":v for k, v in prior_arrays.items()})
    np.savez_compressed(out / "inputs.npz", **arrays)
    (out / "fk-inputs.json").write_text(json.dumps(metadata, indent=2) + "\n")

    pos = API.posdatasets(positivity=card["positivity"], **args)
    integ = API.integdatasets(integrability=card["integrability"], **args)
    rows = []
    for replica in study["replicas"]:
        cap = root / f"capture-{replica}"
        repdir = fit / "nnfit" / f"replica_{replica}"
        native = json.loads((repdir / f"{name}.json").read_text())
        pseudo, mask, targets, _, _, sample = training_arrays(
            root, fit, card, replica, axis, datasets, cov, experimental, legacy, tol)
        b, boundary_checks = boundaries(cap, card, bc, pos_bc, tol["boundary_tensor_atol"])
        net, recovered_targets = network(card, replica, repdir / card["save"], q0, bc)
        np.testing.assert_array_equal(recovered_targets, targets.astype("float32"))
        predicted, terms = data_prediction(datasets, axis, net, bc, tol, keep_arrays=True)
        y = predicted[0]
        scores = [score((y-pseudo)[take], cov[np.ix_(take, take)]) for take in (mask, ~mask)]
        scores.append(score(y-experimental, cov))
        np.testing.assert_allclose(scores, [native[k] for k in ("erf_tr", "erf_vl", "chi2")],
                                   rtol=tol["loss_rtol"], atol=tol["loss_atol"])
        x, w = [z.ravel() for z in gen_integration_input(2000)]
        ax = axial_and_spin(pdf_basis(net, x, q0)[0])
        finite = (ax / x) @ w
        np.testing.assert_allclose(finite[:2], targets, rtol=0, atol=tol["tsr_native_atol"])
        cont, integ_arrays = first_moments(lambda x: axial_and_spin(pdf_basis(net,x,q0)[0]), study)
        constraints, constraint_arrays = constraint_diagnostics(net, pos, integ, b, tol)
        np.savez_compressed(out / f"replica-{replica}.npz", data_prediction=y, pseudo=pseudo, train_mask=mask,
                            msr_x=x, msr_weights=w, msr_xf=ax, targets=targets,
                            **terms, **constraint_arrays, **integ_arrays)
        rows.append({
            "replica": replica, "native": native, "restored_chi2_per_point": scores,
            "training_points": int(mask.sum()), "negative_pseudodata": int((pseudo < 0).sum()),
            "training_targets": targets.tolist(), "native_grid_first_moments": finite.tolist(),
            "continuous_first_moments": cont, "sampling": sample, "boundaries": boundary_checks,
            "constraint_diagnostics": constraints,
        })
        keras.backend.clear_session()
    (out / "network-validation.json").write_text(json.dumps(rows, indent=2) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("root", "study", "output"):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    run(args.root, json.loads(args.study.read_text()), args.output)
