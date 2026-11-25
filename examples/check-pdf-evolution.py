"""Reproduce native EKO validation from the preregistered operators."""

import argparse
import csv
from dataclasses import replace
import json
import math
from pathlib import Path
import runpy
import time

import lhapdf
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.integrate import quad
from numpy.polynomial.legendre import leggauss
import yaml

from eko import EKO
from eko.interpolation import InterpolatorDispatcher, XGrid
from ekobox.apply import apply_pdf
from physics_agent.state.records import sha256
from physics_agent.tools.lhapdf_derived import LHAPDFEnsemble
from physics_agent.tools.pdf_derived import Ensemble
from physics_agent.tools.pdf_evolution import EvolutionOperator, prepare_operator
from physics_agent.tools.pdf_evolution_results import BoundaryEnsemble, active_pids, apply_operator, lhapdf_boundary
from physics_agent.tools.pdf_luminosity import Luminosity, symmetric_pair
from physics_agent.tools.pdf_moments import Moment

COMBINATIONS = {
    "u_v": {2: 1, -2: -1}, "d_v": {1: 1, -1: -1}, "L_m": {-1: 1, -2: -1},
    "L_p": {-1: 2, -2: 2}, "s_p": {3: 1, -3: 1}, "c_p": {4: 1, -4: 1},
    "b_p": {5: 1, -5: 1}, "g": {21: 1},
}


def dump(path, data):
    with path.open("x") as f:
        json.dump(data, f, indent=2, allow_nan=False)
        f.write("\n")


def csv_rows(path, header, rows):
    with path.open("x", newline="") as stream:
        out = csv.writer(stream)
        out.writerow(header)
        out.writerows(rows)


def toy(member, pid, x):
    # Les Houches published XF input functions, without renormalization.
    dbar = .1939875 * x**(-.1) * (1-x)**6
    ubar = dbar * (1-x)
    values = {-1: dbar, -2: ubar, -3: .2*(dbar+ubar),
              1: 3.064320*x**.8*(1-x)**4 + dbar, 2: 5.107200*x**.8*(1-x)**3 + ubar,
              3: .2*(dbar+ubar), 21: 1.7*x**(-.1)*(1-x)**5}
    value = values.get(pid, 0.0)
    return value * (1, 1.04, 1.02)[member] if pid == 21 else value


def toy_boundary(q, nf):
    return BoundaryEnsemble(Ensemble("lha-toy:central-and-gluon-linearity-checks", 3, "replicas"),
                            q, nf, (1e-9, 1), active_pids(nf), toy,
                            {"initial": "published Les Houches analytic XF input",
                             "roles": {"0": "published toy", "1": "gluon times 1.04", "2": "mean of 0 and 1"}})


def compare(a, b, atol, rtol):
    a, b = np.asarray(a), np.asarray(b)
    assert a.shape == b.shape and a.size
    error = abs(a-b)
    nonzero = b != 0
    return {"max_abs": float(error.max()),
            "max_relative_nonzero": float((error[nonzero]/abs(b[nonzero])).max()) if nonzero.any() else None,
            "passed": bool(np.all(error <= atol + rtol*abs(b)))}


def require(result, label):
    if not result["passed"]:
        raise AssertionError(f"{label}: {result}")
    return result


def values_at(snapshot, coefficients, xs):
    return np.array([snapshot.point(coefficients, x).members.values for x in xs]).T


def raw_at(evolved, q, nf, pid, xs):
    # Diagnostic access to archived EKO rows, including inactive heavy output.
    matrix = InterpolatorDispatcher(XGrid(evolved.x_grid, log=evolved.log_grid),
                                    evolved.degree, mode_N=False).get_interpolation(xs)
    return (evolved.values[q, nf][:, evolved.pids.index(pid)] @ matrix.T) * np.asarray(xs)


def sum_rule_rows(result, q, nf, cutoff):
    grid = result.x_grid
    breaks = np.log([cutoff, *(x for x in grid if cutoff < x < 1), 1.])
    z, w = leggauss(10)
    mid = (breaks[1:]+breaks[:-1])/2
    half = np.diff(breaks)/2
    nodes = np.exp((mid[:, None]+half[:, None]*z).ravel())
    widths = (half[:, None]*w).ravel()
    interp = InterpolatorDispatcher(XGrid(grid, log=result.log_grid), result.degree,
                                    mode_N=False).get_interpolation(nodes)
    data = result.values[q, nf]
    idx = {pid: j for j, pid in enumerate(result.pids)}
    momentum_weights = interp.T @ (nodes**2 * widths)
    number_weights = interp.T @ (nodes * widths)
    mom = data[:, [idx[pid] for pid in active_pids(nf)]].sum(axis=1) @ momentum_weights
    return np.column_stack((mom, *[(data[:, idx[p]]-data[:, idx[-p]]) @ number_weights for p in (2, 1)]))


def toy_sum_rules(result, q, nf, tol):
    mom = lambda x: sum(toy(0,p,x) for p in active_pids(3))
    uv = lambda x: (toy(0,2,x)-toy(0,-2,x))/x
    dv = lambda x: (toy(0,1,x)-toy(0,-1,x))/x
    full = [quad(f, 0, 1, epsabs=2e-10)[0] for f in (mom, uv, dv)]
    retained = sum_rule_rows(result, q, nf, result.x_grid[0])[0]
    shorter = sum_rule_rows(result, q, nf, 1e-5)[0]
    return {"sum_rule_labels": ["momentum", "uv", "dv"], "toy_input_full": full,
            "toy_input_below_grid": [quad(f,0,result.x_grid[0],epsabs=1e-12)[0] for f in (mom,uv,dv)],
            "retained": retained.tolist(), "raised_cutoff": shorter.tolist(),
            "raised_cutoff_shift": (shorter-retained).tolist(),
            "check": require(compare(retained, full, tol, 0), f"sum rules at Q={q} nf={nf}")}


def benchmark(config, reference, operators, out):
    r, t = config["reference"], config["tolerances"]
    assert sha256(reference) == r["source_sha256"]
    table = yaml.safe_load(reference.read_text())[r["table"]]
    xs = r["x"]
    csv_data, records = [], {}
    for prefix, nf, nff, truth in (("ff", 4, 4, table[r["fixed"]]), ("vf", 3, 5, table[r["variable"]])):
        truth["Sigma"] = np.sum([truth[p] for p in ("u_v", "d_v", "L_p", "s_p", "c_p", "b_p")], axis=0).tolist()
        run, actuals = {}, {}
        for grid in ("coarse", "fine", "tail-dense"):
            name = f"{prefix}-{grid}"
            source = toy_boundary(math.sqrt(2), nf)
            evolved = apply_operator(operators[name], source)
            snap = evolved.at(100, nff)
            cols = {**COMBINATIONS, "Sigma": {p: 1 for p in active_pids(nff) if p != 21}}
            result = {}
            actuals[grid] = {}
            for label, co in cols.items():
                got = (sum(raw_at(evolved,100,nff,p,xs)[0]*coef for p,coef in co.items())
                       if any(p not in snap.flavours for p in co) else values_at(snap,co,xs)[0])
                actuals[grid][label] = got
                want = np.asarray(truth[label])
                mask = (np.array(xs)>=1e-6) & (np.array(xs)<=.5)
                result[label] = {
                    "core": require(compare(got[mask],want[mask],t["lha_atol"],t["lha_core_rtol"]), f"{name} {label} core"),
                    "tails": compare(got[~mask],want[~mask],t["lha_atol"],t["lha_tail_rtol"])}
                if grid == "tail-dense":
                    require(result[label]["tails"], f"{name} {label} tails")
                csv_data.extend([name,label,x,a,b,a-b] for x,a,b in zip(xs,got,want,strict=True))
            if grid == "tail-dense":
                result["conservation"] = toy_sum_rules(evolved,100,nff,t["sum_rule_toy_atol"])
            run[grid] = result
        run["40_vs_60_grid_core"] = {
            key: require(compare(actuals["coarse"][key][mask], actuals["fine"][key][mask],
                                 t["lha_atol"], t["lha_refinement_core_rtol"]), f"{prefix} refinement {key}")
            for key in actuals["fine"]
        }
        records[prefix] = run
    csv_rows(out/"lha-reference-comparison.csv",["operator","combination","x","eko_xf","published_xf","delta"],csv_data)

    v = apply_operator(operators["vf-fine"], toy_boundary(math.sqrt(2),3))
    start = v.at(math.sqrt(2),3)
    expect = np.array([[toy(0,p,x) for x in v.x_grid] for p in start.flavours])
    got = np.array([values_at(start,{p:1},v.x_grid)[0] for p in start.flavours])
    identity = require(compare(got,expect,5e-13,5e-13),"same-scale boundary identity")

    class ToyMember:
        def hasFlavor(self, pid):
            return int(pid) in active_pids(3)
        def xfxQ2(self, pid, x, q2):
            assert math.isclose(q2, 2.0)
            return toy(0, int(pid), x)

    with EKO.read(operators["vf-fine"].path) as native_operator:
        native, _ = apply_pdf(native_operator, ToyMember())
    actual = np.array([v.values[100.,5][0,v.pids.index(p)] for p in v.pids])
    reference_values = np.array([native[10000.,5][p] for p in v.pids])
    native_adapter = require(compare(actual, reference_values, 2e-8, 5e-13),
                             "native apply_pdf convention and PDG map")
    endpoint = v.values[100.,5]
    linearity = require(compare(endpoint[2], (endpoint[0]+endpoint[1])*.5, 2e-6,5e-13), "full-member linear superposition")
    records["identity"] = identity
    records["linearity"] = linearity
    records["native_apply_pdf_adapter"] = native_adapter
    records["source_ensemble"] = v.provenance
    return records


def roundtrip(config, refinement, operators, out):
    t = config["tolerances"]
    source = toy_boundary(1.3,3)
    forward = apply_operator(operators["round-forward"], source)
    data = []
    for q,nf in sorted(forward.values):
        xa = .01
        measured = raw_at(forward,q,nf,4,[xa])[0,0] + raw_at(forward,q,nf,-4,[xa])[0,0]
        gluon = raw_at(forward,q,nf,21,[xa])[0,0]
        alpha = next(row["alpha_s"] for row in forward.provenance["targets"] if (row["Q_GeV"],row["nf"])==(q,nf))
        data.append([q,nf,alpha,measured,gluon])
    csv_rows(out/"thresholds.csv",["Q_GeV","nf","alpha_s","charm_plus_xf_at_0.01","gluon_xf_at_0.01"],data)
    assert data[1][0] == data[2][0] and data[1][1:2] == [3] and data[2][1:2] == [4]
    assert data[1][3] == 0 and data[2][3] != 0 and data[1][2] != data[2][2]
    high = forward.at(2,4)
    starts = high.boundary()
    xs = t["roundtrip_x"]
    expected = np.array([[toy(0,p,x) for x in xs] for p in active_pids(3)])
    records, points, candidates = {}, [], {}
    for inversion in ("exact","expanded"):
        artifact = operators["round-back-" + inversion]
        try:
            apply_operator(artifact, starts)
        except ValueError as exc:
            assert "perturbative" in str(exc)
        else:
            raise AssertionError("Unsupported backward assumption was accepted")
        try:
            apply_operator(artifact,replace(starts,intrinsic_heavy=(4,)),backward_matching="perturbative")
        except ValueError as exc:
            assert "intrinsic" in str(exc)
        else:
            raise AssertionError("Downward matching through an intrinsic direction was accepted")
        back = apply_operator(artifact,starts,backward_matching="perturbative")
        actual = np.array([values_at(back.at(1.3,3),{p:1},xs)[0] for p in active_pids(3)])
        candidates[inversion] = actual
        records[inversion] = require(compare(actual,expected,t["roundtrip_xf_atol"],t["roundtrip_core_rtol"]),
                                     f"{inversion} cross-threshold round trip")
        records[inversion]["inactive_charm_output_xf_max_abs"] = float(
            np.max(abs(raw_at(back,1.3,3,4,xs)[0]+raw_at(back,1.3,3,-4,xs)[0])))
        points.extend([inversion,p,x,a,b,a-b] for p,as_,bs in zip(active_pids(3),actual,expected,strict=True)
                      for x,a,b in zip(xs,as_,bs,strict=True))
    csv_rows(out/"roundtrip.csv",["inversion","pid","x","recovered_xf","input_xf","delta"],points)
    extra = apply_operator(operators["round-forward-precision"], source).at(2,4)
    a = np.array([values_at(extra,{p:1},xs)[0] for p in active_pids(4)])
    b = np.array([values_at(high,{p:1},xs)[0] for p in active_pids(4)])
    prec = refinement["precision"]
    return {"threshold_points":data, "inversions":records,
            "exact_vs_expanded_xf_max_abs":float(np.max(abs(candidates["exact"]-candidates["expanded"]))),
            "iteration_refinement":require(compare(a,b,prec["xf_atol"],prec["rtol"]),"NNLO iteration refinement"),
            "forward_provenance":forward.provenance}


def release_study(config, operators, out, cache, iteration_plan=None):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    t = config["tolerances"]
    pdf = LHAPDFEnsemble(config["released_pdf"], positivity=config["release_input"]["positivity"],
                        data_version=config["release_input"]["data_version"])
    source = lhapdf_boundary(pdf, 1.65, 4, intrinsic_heavy=tuple(config["release_input"]["intrinsic_heavy"]))
    cards = runpy.run_path(str(Path(__file__).with_name("prepare-pdf-evolution.py")))["cards"]
    settings = dict(config["operators"]["release"])
    if iteration_plan and "grid" in iteration_plan:
        settings["grid"] = iteration_plan["grid"]
    theory, operator = cards(settings)
    case = "release"
    if iteration_plan is not None:
        operator.configs.ev_op_iterations = iteration_plan["iterations"]
        case = iteration_plan.get("name","release-refined")
    reused = prepare_operator(theory,operator,cache)
    assert reused.reused and reused.identity == operators[case].identity
    result = apply_operator(reused, source)
    assert result.ensemble.identity != pdf.ensemble.identity and result.ensemble.size == len(pdf.provenance["member_settings"])
    assert result.ensemble.error_type == pdf.ensemble.error_type
    name = config["released_pdf"]
    native = [pdf.member_evaluator(i) for i in range(pdf.ensemble.size)]
    xs = t["release_x"]
    pids = [21, 2, -2, 4, 5]
    comparisons, measurements, conserved = {}, [], {}
    for q,nf in sorted(result.values):
        cut = result.x_grid[0]
        rule = sum_rule_rows(result,q,nf,cut)
        conserved[str(q)] = {"member0":rule[0].tolist(), "full_member_count":len(rule),
                             "member0_raised_cutoff":sum_rule_rows(result,q,nf,1e-5)[0].tolist()}
        if q == 1.65:
            continue
        snap = result.at(q,nf)
        info = {}
        for pid in pids:
            if pid not in snap.flavours:
                continue
            evolved = values_at(snap,{pid:1},xs)
            published = np.array([[ev(pid,x,q) for x in xs] for ev in native])
            info[str(pid)] = compare(evolved,published,t["release_xf_atol"],t["release_core_rtol"])
            measurements.extend([q,nf,pid,x,i,a,b,a-b]
                                for i,(es,ps) in enumerate(zip(evolved,published,strict=True))
                                for x,a,b in zip(xs,es,ps,strict=True))
        comparisons[str(q)] = info
    csv_rows(out/"release-reference.csv",["Q_GeV","nf","pid","x","member_id","evolved_xf","published_xf","delta"],measurements)
    dump(out/"release-comparison.json", comparisons)
    comparison_passed = all(check["passed"] for flavours in comparisons.values() for check in flavours.values())
    # The full evolved member fibre, with native errors, remains available.
    np.savez_compressed(out/"release-ensemble.npz", x_grid=result.x_grid, pids=result.pids,
                        point_keys=np.array(list(result.values)), members=list(range(result.ensemble.size)),
                        pdfs=np.stack(list(result.values.values())),
                        native_error=np.stack([result.integration_errors[k] for k in result.values]))
    high = result.at(100.,5)
    point = high.point({21:1},.01)
    moment = high.moment(Moment({21:1},2,100.,max(1e-3,result.x_grid[0]),1.))
    lumi = high.luminosity(Luminosity(13000,100,symmetric_pair(21,21),y_min=-.8,y_max=.8))
    dump(out/"release-observables.json",{
        label:{"record":observable.as_dict(),"statistics":observable.members.summary()}
        for label,observable in [("gluon_point",point),("gluon_moment",moment),("gg_luminosity",lumi)]
    })
    fig, axes = plt.subplots(1,3,figsize=(13,4.1),layout="constrained")
    for ax,q in zip(axes,[3.,10.,100.],strict=True):
        nf = 4 if q < 4.92 else 5
        e = values_at(result.at(q,nf),{21:1},xs)
        ref = np.array([native[0](21,x,q) for x in xs])
        ax.plot(xs,e[0],color="#126782",label="EKO member 0")
        ax.plot(xs,ref,ls="--",color="#884521",label="Published member 0")
        mean, sd = e[1:].mean(axis=0), e[1:].std(axis=0,ddof=1)
        ax.fill_between(xs,mean-sd,mean+sd,color="#126782",alpha=.20,label="Evolved replica spread")
        ax.set(xscale="log",xlabel="$x$",ylabel="$xg(x,Q)$",title=f"Q = {q:g} GeV")
        ax.legend(frameon=False,fontsize=8)
    fig.savefig(out/"released-gluon.pdf")
    fig.savefig(out/"released-gluon.png",dpi=160)
    plt.close(fig)
    return {"provenance":result.provenance, "evolved_ensemble":result.ensemble.identity,
            "reuse":reused.reused,"release_iteration_plan":iteration_plan,
            "comparisons":comparisons,"release_comparison_passed":comparison_passed,"truncated_sum_rules":conserved,
            "native_alpha_s":{str(q):float(lhapdf.mkPDF(name,0).alphasQ(q)) for q in (1.65,3.,10.,100.)}}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for flag in ("config","refinement","cache","reference","pdf-path","output"):
        parser.add_argument("--"+flag,type=Path,required=True)
    parser.add_argument("--records",type=Path,nargs="+",required=True)
    parser.add_argument("--phase",choices=("bench","round","release","all"),default="all")
    parser.add_argument("--release-plan",type=Path,help="Optional preregistered native solve refinement")
    a = parser.parse_args()
    a.output.mkdir(parents=True)
    config,refinement = (json.loads(p.read_text()) for p in (a.config,a.refinement))
    ops = {}
    for records in a.records:
        for line in records.read_text().splitlines():
            r = json.loads(line)
            ops[r["name"]] = EvolutionOperator(Path(r["path"]),r["identity"],r["archive_sha256"],True)
    lhapdf.setPaths([str(a.pdf_path.resolve(strict=True)),*lhapdf.paths()])
    lhapdf.setVerbosity(0)
    start = time.monotonic()
    result = {}
    release_plan = json.loads(a.release_plan.read_text()) if a.release_plan else None
    for label,work in (
        ("bench",lambda: benchmark(config,a.reference,ops,a.output)),
        ("round",lambda: roundtrip(config,refinement,ops,a.output)),
        ("release",lambda: release_study(config,ops,a.output,a.cache,release_plan)),
    ):
        if a.phase in (label,"all"):
            print(f"validating {label}",flush=True)
            result[label] = work()
            dump(a.output/(label+".json"),result[label])
    passed = "release" not in result or result["release"]["release_comparison_passed"]
    dump(a.output/"validation.json",{"status":"passed" if passed else "release_comparison_failed",
                                     "stages":list(result),"seconds":time.monotonic()-start,
                                     "config_sha256":sha256(a.config),"refinement_sha256":sha256(a.refinement),
                                     "reference_sha256":sha256(a.reference),
                                     "release_plan_sha256":sha256(a.release_plan) if a.release_plan else None,
                                     "lhapdf":lhapdf.version()})
    if not passed:
        raise SystemExit("Published-grid comparison missed the declared tolerance")


if __name__ == "__main__":
    main()
