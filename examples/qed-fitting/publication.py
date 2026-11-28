"""Check the native QCD+QED EKO export and compute signed PDF moments."""

import argparse
import json
import math
from pathlib import Path

import lhapdf
import numpy as np
from eko.io import EKO
from eko.basis_rotation import flavor_basis_pids
from evolven3fit.evolve import ExportGrid
from validphys.config import Config, Environment
from validphys.utils import yaml_safe

from photon import metadata_record
from physics_agent.state.records import sha256
from physics_agent.tools.lhapdf_members import native_value
from physics_agent.tools.pdf_moments import Moment, grid_x_knots, integrate_moment


def forward_export(study, root, analysis, output, theory_path):
    loader = Config({},environment=Environment(net=False)).loader
    path = loader.check_eko(study["theoryid"])
    fit = root/study["name"]
    members = study["members"]
    pids = list(flavor_basis_pids)
    photon_idx = pids.index(22)
    folder = analysis/"preselection_lhapdf"
    lhapdf.pathsPrepend(str(folder))
    grids = [ExportGrid(**yaml_safe.load((fit/"nnfit"/f"replica_{i}"/f"{fit.name}.exportgrid").read_text()))
             for i in members]
    x = np.array(grids[0].xgrid)
    for e in grids:
        np.testing.assert_array_equal(e.xgrid,x)
        np.testing.assert_allclose(e.q20,study["q0"]**2,atol=2e-14,rtol=0)
    initial = np.stack([g.pdfvalues[[g.pids.index(i) for i in pids]] for g in grids])
    published = [lhapdf.mkPDF(f"{fit.name}_diagnostic_{i}",0) for i in members]
    limits = study["tolerances"]
    checks = []
    computed,readbacks = [],[]
    with EKO.read(path) as eko:
        np.testing.assert_allclose(eko.mu20,study["q0"]**2,atol=2e-14,rtol=0.)
        np.testing.assert_array_equal(eko.xgrid.raw,x)
        if tuple(eko.theory_card.order) != (3,2):
            raise ValueError("The native forward EKO is not NNLO QCD with QED order 2")
        # Pick actual archived nodes nearest the declared study scales.
        chosen = list(dict.fromkeys(min(eko.evolgrid,key=lambda target:abs(np.sqrt(target[0])-scale))
                      for scale in study["moment_scales"]))
        for q2,nf in chosen:
            at_q = float(np.sqrt(q2))
            with eko.operator((q2,nf)) as parcel:
                tensor = parcel.operator
                values=(tensor.reshape(len(pids)*len(x),-1)@initial.reshape(len(members),-1).T).T
                values=values.reshape(len(members),len(pids),len(x))*x[None,None,:]
                got=np.array([[[pdf.xfxQ(pid,float(coordinate),at_q) for coordinate in x]
                                for pid in pids] for pdf in published])
                np.testing.assert_allclose(got,values,atol=limits["qed_output_node_atol"],
                                           rtol=limits["qed_output_node_rtol"])
                computed.append(values)
                readbacks.append(got)
                checks.append({"Q_GeV":at_q,"nf":int(nf),
                               "all_flavor_max_abs":float(np.max(np.abs(got-values))),
                               "photon_max_abs":float(np.max(np.abs(got[:,photon_idx]-values[:,photon_idx])))})
        desc={"archive":str(path.resolve()),"archive_bytes":path.stat().st_size,"archive_sha256":sha256(path),
              "source_couplings":metadata_record(eko.theory_card.raw),"operator":metadata_record(eko.operator_card.raw),
              "targets":[list(item) for item in eko.evolgrid],"fk_theory":str(theory_path),
              "checks":checks,"basis_pids":pids}
    np.savez_compressed(output/"forward-nodes.npz",x=x,pids=pids,members=members,initial_f=initial,
                        independent_xf=computed,lhapdf_xf=readbacks,
                        q_GeV=[item["Q_GeV"] for item in checks])
    (output/"forward.json").write_text(json.dumps(desc,indent=2,allow_nan=False,default=str)+"\n")
    return published


def integrate(pdf, gridfile, study, label):
    pdf.info().set_entry("ForcePositive",0)
    keys = list(map(int,pdf.flavors()))
    if 22 not in keys or 21 not in keys:
        raise ValueError("Published grid lacks photon or gluon")
    bounds = {"grid_x_min":float(native_value(pdf,"xMin")),"grid_x_max":float(native_value(pdf,"xMax")),
              "q_min":math.sqrt(native_value(pdf,"q2Min")),"q_max":math.sqrt(native_value(pdf,"q2Max"))}
    if bounds["grid_x_max"] != 1.:
        raise ValueError("This endpoint audit expects the grid to end at x=1")
    lo=bounds["grid_x_min"]
    x_nodes=grid_x_knots(gridfile)
    lower=study["tolerances"]["finite_low_x_probe_min"]
    options=study["tolerances"]
    xf=lambda pid,x,q:pdf.xfxQ(pid,x,q)
    results=[]
    for q in study["moment_scales"]:
        row={"member":label,"Q_GeV":q,**bounds}
        for term,coeffs in (("photon",{22:1.}),("total",{pid:1. for pid in keys})):
            definition=Moment(coeffs,2.,q,lower,1.,extrapolation="native",cutoffs=(lo,1e-7,.99))
            total=integrate_moment(xf,definition,x_knots=x_nodes,flavours=keys,**bounds)
            if total["quadrature_error_estimate"] > options["moment_atol"]+options["moment_rtol"]*abs(total["value"]):
                raise ValueError(f"Quadrature convergence failed for {label} at Q={q} GeV ({term})")
            row[term]=total
        row["total_grid_momentum_diagnostic_pass"]=bool(
            abs(row["total"]["in_grid"]-1)<options["grid_momentum_diagnostic_atol"])
        row["lowest_signed_photon_xf_at_nodes"]=float(min(pdf.xfxQ(22,x,q) for x in x_nodes))
        results.append(row)
    return results


def study_publication(study, root, analysis, out, moments_only=False):
    lhapdf.setVerbosity(0)
    fit=root/study["name"]
    if moments_only:
        # The verified forward-node calculation has its own independent outputs.
        for name in ("forward.json","forward-nodes.npz"):
            if not (out/name).is_file():
                raise FileNotFoundError(out/name)
        lhapdf.pathsPrepend(str(analysis/"preselection_lhapdf"))
        evolved = [lhapdf.mkPDF(f"{fit.name}_diagnostic_{i}",0) for i in study["members"]]
    else:
        out.mkdir(parents=True)
        forward_export(study,root,analysis,out,study["theoryid"])
        evolved = [lhapdf.mkPDF(f"{fit.name}_diagnostic_{i}",0) for i in study["members"]]
    pubfolder=fit/"postfit"/fit.name
    readback = lhapdf.getPDFSet(fit.name)
    count=readback.size
    records=json.loads((analysis/"analysis.json").read_text())
    mapping=dict(records["postfit_original_ids"])
    if count!=len(mapping)+1 or readback.errorType!="replicas":
        raise ValueError("Unexpected published QED PDF representation")
    central=lhapdf.mkPDF(fit.name,0)
    if central.memberID!=0:
        raise ValueError("Expected separate released member 0")
    moments=integrate(central,pubfolder/f"{fit.name}_0000.dat",study,"published_0")
    for i,pdf in zip(study["members"],evolved,strict=True):
        grid_file=fit/"nnfit"/f"replica_{i}"/f"{fit.name}.dat"
        moments.extend(integrate(pdf,grid_file,study,f"training_{i}"))
    all_public=[lhapdf.mkPDF(fit.name,j) for j in range(count)]
    x=np.geomspace(1e-7,.999,110)
    scales=study["figure_scales"]
    photon=np.array([[[p.xfxQ(22,float(t),q) for t in x] for q in scales] for p in all_public])
    np.testing.assert_allclose(photon[0],photon[1:].mean(axis=0),rtol=2.5e-6,atol=3e-8)
    (out/"moments.json").write_text(json.dumps(moments,indent=2,allow_nan=False)+"\n")
    np.savez_compressed(out/"figure-photons.npz",x=x,q_GeV=scales,xgamma=photon,
                       postfit_members=np.arange(count))
    print("Verified native QCD+QED grids and resolved signed momentum at the declared scales",flush=True)


if __name__ == "__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    for name in ("root","study","analysis","output"):
        parser.add_argument(name,type=Path)
    parser.add_argument("--moments-only",action="store_true")
    a=parser.parse_args()
    study_publication(json.loads(a.study.read_text()),a.root,a.analysis,a.output,a.moments_only)
