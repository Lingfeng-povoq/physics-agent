"""Generate a scoped native FiatLux cache and verify the complete Q_in to Q0 map."""

import argparse
from hashlib import sha256
from importlib.metadata import version
import json
import math
from pathlib import Path
import tempfile
from types import SimpleNamespace
import os

import fiatlux
import lhapdf
import numpy as np
from scipy.integrate import trapezoid
from eko import basis_rotation
from eko.io import EKO
from validphys.config import Config, Environment
from validphys.photon.compute import Photon, XGRID
import yaml


def fingerprint(path):
    path = Path(path).resolve(strict=True)
    return {"path":str(path),"bytes":path.stat().st_size,"sha256":sha256(path.read_bytes()).hexdigest()}


def metadata_record(obj):
    """Keep special EKO card values as strings while numerical checks stay finite."""
    if isinstance(obj,dict):
        return {key:metadata_record(value) for key,value in obj.items()}
    if isinstance(obj,(list,tuple)):
        return [metadata_record(value) for value in obj]
    if isinstance(obj,float) and not math.isfinite(obj):
        return repr(obj)
    return obj


def native_inputs(study):
    config = Config({},environment=Environment(net=False))
    theory = config.parse_theoryid(study["theoryid"])
    luxset = config.parse_luxset(study["luxset"])
    params = {"luxset":luxset,"additional_errors":config.parse_additional_errors(study["additional_errors"]),
              "luxseed":study["luxseed"],"eps_base":study["eps_base"],"compute_in_setupfit":False}
    return theory, params, config.loader


class NodeCheckpoint:
    """Commit each completed integrator point under one physical-input identity."""

    def __init__(self, path, identity):
        self.path = path
        self.identity = identity
        if path.exists():
            state = json.loads(path.read_text())
            if state["identity"] != identity:
                raise ValueError(f"Input identity changed for {path}")
            self.values = state["nodes"]
        else:
            self.values = {}

    def value(self, x, q2, epsilon, evaluate):
        key = f"{epsilon.hex()}:{x.hex()}:{q2.hex()}"
        if key in self.values:
            return self.values[key]
        result = float(evaluate())
        temporary = self.path.with_suffix(".writing")
        self.values[key] = result
        with temporary.open("w") as stream:
            json.dump({"identity":self.identity,"nodes":self.values},stream,allow_nan=False)
            stream.flush()
            os.fsync(stream.fileno())
        temporary.replace(self.path)
        if len(self.values) % 16 == 0:
            print(f"Committed {len(self.values)} FiatLux evaluations",flush=True)
        return result


class FiatLuxCapture:
    """Record the original integrator's calls while preserving its computation."""

    setup_methods = {"PlugAlphaQED","InsertInelasticSplitQ","PlugStructureFunctions"}

    def __init__(self, factory, card_path, checkpoint, recovered):
        self.factory = factory
        self.card = yaml.safe_load(Path(card_path).read_text())
        self.engine = factory(card_path)
        self.checkpoint = checkpoint
        self.recovered = recovered
        self.calls = []
        self.values = []

    def EvaluatePhoton(self, x, q2):
        x, q2 = float(x), float(q2)
        if self.recovered is None:
            total = self.checkpoint.value(x,q2,float(self.card["eps_base"]),
                                           lambda: self.engine.EvaluatePhoton(x,q2).total)
        else:
            index = len(self.values)
            if x != XGRID[index]:
                raise ValueError("Recovered native cache is on a different x grid")
            total = self.recovered[index]*x
        self.values.append((x,q2,total))
        return SimpleNamespace(total=total)

    def __getattr__(self, name):
        method = getattr(self.engine,name)
        if name not in self.setup_methods:
            return method

        def configured(*args):
            self.calls.append((name,args))
            return method(*args)

        return configured

    def finer(self, indices, eps):
        cfg = dict(self.card,eps_base=eps)
        with tempfile.NamedTemporaryFile(mode="w",suffix=".yml") as stream:
            yaml.safe_dump(cfg,stream)
            stream.flush()
            engine = self.factory(stream.name)
        for name,args in self.calls:
            getattr(engine,name)(*args)
        pairs = [self.values[i][:2] for i in indices]
        return np.array([self.checkpoint.value(x,q2,float(eps),lambda: engine.EvaluatePhoton(x,q2).total)
                         for x,q2 in pairs])


def independent_evolution(theory, study, source_pdf, source_member, gamma):
    """Contract the full flavor-vector; retain the photon row including QCD feeding."""
    path = theory.path/"eko_photon.tar"
    pids = tuple(basis_rotation.flavor_basis_pids)
    photon_id = pids.index(22)
    qin = study["q_in"]
    boundary = np.zeros((len(pids),len(XGRID)))
    flavors = set(source_pdf.flavors())
    for j,pid in enumerate(pids):
        if pid == 22:
            boundary[j] = gamma
        elif pid in flavors:
            boundary[j] = [source_pdf.xfxQ(pid,float(x),qin)/x for x in XGRID]
    with EKO.read(path) as eko:
        if not np.isclose(eko.mu20,qin**2,rtol=0,atol=1e-10):
            raise ValueError("Official backward EKO initial scale differs from the requested Q_in")
        np.testing.assert_allclose(eko.xgrid.raw,XGRID,rtol=0,atol=1e-15)
        if tuple(eko.theory_card.order) != (3,2):
            raise ValueError("Expected official NNLO QCD / QED order 2 operator")
        (key,) = list(eko.evolgrid)
        if not np.isclose(key[0],study["q0"]**2,rtol=0,atol=1e-12):
            raise ValueError("Unexpected target scale of the backward EKO")
        item = eko[key]
        native = item.operator
        if native.shape != (len(pids),len(XGRID),len(pids),len(XGRID)):
            raise ValueError("Mismatched flavor or x axes of the official photon EKO")
        photon_row = native[photon_id].reshape(len(XGRID),-1)
        full = photon_row @ boundary.ravel()
        diagonal = native[photon_id,:,photon_id,:] @ gamma
        rec = {"q2_initial":float(eko.mu20),"q2_target":float(key[0]),"nf_target":int(key[1]),
               "order":list(eko.theory_card.order),"file":fingerprint(path),"shape":list(native.shape),
               "input_and_output_basis":"EKO flavor_basis_pids","source_member":source_member,
               "native_theory_card":metadata_record(eko.theory_card.raw),
               "native_operator_card":metadata_record(eko.operator_card.raw)}
        return full,diagonal,boundary,photon_row,rec


def generate(study, replica, destination, recover_cache=False):
    lhapdf.setVerbosity(0)
    theory, params, loader = native_inputs(study)
    if replica not in study["members"] or params["additional_errors"]:
        raise ValueError("Run one preregistered member without final-iteration LUX errors")
    n = params["luxset"].get_members()-1
    mapped = replica % n or n
    if mapped != replica or n != 100:
        raise ValueError("The complete preregistered source set must provide distinct error members 1–4")
    cache = loader._photons_qed_path / f"photon_theoryID_{theory.id}_fit_{study['luxset']}"
    cachefile = cache/f"replica_{mapped}.npz"
    recovered = None
    if recover_cache:
        if not cachefile.is_file():
            raise FileNotFoundError(cachefile)
        with np.load(cachefile) as source:
            recovered = source["photon_qin"]
        if recovered.shape != XGRID.shape or not np.isfinite(recovered).all():
            raise ValueError("Invalid recovered native cache")
    elif cachefile.exists():
        raise FileExistsError(cachefile)
    destination.mkdir(parents=True,exist_ok=True)
    if (destination/"identity.json").exists():
        raise FileExistsError(destination/"identity.json")
    from validphys.photon import compute
    source_info = params["luxset"].infopath
    identity = {"study":study,"source_member":mapped,"fiatlux":version("fiatlux"),
                "provider":fingerprint(compute.__file__),
                "source":fingerprint(source_info.parent/f"{study['luxset']}_{mapped:04d}.dat"),
                "backward":fingerprint(theory.path/"eko_photon.tar"),
                "structure_functions":[fingerprint(theory.path/"fastkernel"/f"FIATLUX_DIS_{sf}.pineappl.lz4")
                                       for sf in ("F2","FL")]}
    checkpoint_path = destination/"integrator-checkpoint.json"
    if recover_cache:
        stored = json.loads(checkpoint_path.read_text()) if checkpoint_path.exists() else None
        if stored is None or "original_native_cache" in stored["identity"]:
            identity["original_native_cache"] = fingerprint(cachefile)
    checkpoint = NodeCheckpoint(checkpoint_path,identity)
    if recover_cache and "original_native_cache" not in identity:
        q2 = float(study["q_in"]**2)
        epsilon = float(study["eps_base"])
        values = np.array([checkpoint.values[f"{epsilon.hex()}:{float(x).hex()}:{q2.hex()}"] for x in XGRID])
        np.testing.assert_array_equal(values/XGRID,recovered)
    captures = []
    factory = fiatlux.FiatLux

    def record(path):
        cfg = FiatLuxCapture(factory,path,checkpoint,recovered)
        captures.append(cfg)
        return cfg

    fiatlux.FiatLux = record
    try:
        photon = Photon(theory,params,[replica],save_to_disk=not recover_cache,
                        force_computation=True,q_in=study["q_in"])
    finally:
        fiatlux.FiatLux = factory
    (raw,) = captures
    values = np.asarray(raw.values)
    np.testing.assert_array_equal(values[:,0],XGRID)
    np.testing.assert_array_equal(values[:,1],np.full(len(XGRID),study["q_in"]**2))
    with np.load(cachefile) as saved:
        gamma = saved["photon_qin"]
    if recover_cache:
        np.testing.assert_allclose(photon.photon_qin[replica],gamma,rtol=3e-16,atol=0)
        photon = Photon(theory,params,[replica],q_in=study["q_in"])
    else:
        np.testing.assert_array_equal(gamma,photon.photon_qin[replica])
        np.testing.assert_array_equal(gamma,values[:,2]/XGRID)
    (destination/"fiatlux-effective.yml").write_text(yaml.safe_dump(raw.card,sort_keys=False))
    print(f"Generated and read back native FiatLux input for source member {mapped}",flush=True)
    limits = study["tolerances"]
    indices = np.array(study["fine_indices"] if replica == study["fine_member"] else [],dtype=int)
    fine = raw.finer(indices,study["eps_fine"]) if indices.size else np.empty(0)
    if indices.size:
        np.testing.assert_allclose(fine,values[indices,2],rtol=limits["fiatlux_rtol"],atol=limits["fiatlux_atol"])
    config = raw.card
    (alpha_fn,alpha_reference_q) = next(args for name,args in raw.calls if name == "PlugAlphaQED")
    scale_probes = (study["q0"],float(alpha_reference_q),study["q_in"])
    running_alpha = {str(scale):float(alpha_fn(scale)) for scale in scale_probes}
    f2,fl,f2lo = next(args for name,args in raw.calls if name == "PlugStructureFunctions")
    sf_values = [{"x":x,"Q_GeV":q,"F2":float(f2(x,q)),"FL":float(fl(x,q)),"F2_LO":float(f2lo(x,q))}
                 for x,q in ((.01,10.),(.1,100.))]
    del alpha_fn,f2,fl,f2lo
    captures.clear()
    del raw
    native_xgamma = photon.interpolator[0](XGRID)
    source = lhapdf.mkPDF(study["luxset"],mapped)
    full,diagonal,boundary,operator_row,operator = independent_evolution(theory,study,source,mapped,gamma)
    np.testing.assert_allclose(native_xgamma,XGRID*full,rtol=limits["photon_evolution_rtol"],
                               atol=limits["photon_evolution_atol"])
    native_momentum = float(photon.integral[0])
    np.testing.assert_allclose(native_momentum,trapezoid(XGRID*full,XGRID),atol=limits["photon_evolution_atol"],rtol=0.)
    np.savez_compressed(destination/"arrays.npz",x=XGRID,gamma_qin=gamma,xgamma_qin=values[:,2],
                        xgamma_q0=native_xgamma,gamma_q0_independent=full,
                        gamma_q0_photon_only=diagonal,complete_input_f=boundary,photon_operator_row=operator_row,
                        pids=basis_rotation.flavor_basis_pids,precision_indices=indices,xgamma_fine=fine,
                        p_gamma_native_q0=native_momentum)
    (destination/"fiatlux-effective.yml").write_text(yaml.safe_dump(config,sort_keys=False))
    fields = {"theory":theory.get_description(),"fit_member":replica,"source_member":mapped,
              "source_member_count":n+1,"luxset":study["luxset"],"luxseed":study["luxseed"],
              "additional_errors":False,"q_in_GeV":study["q_in"],"q0_GeV":study["q0"],
              "recovered_native_cache":recover_cache,"checkpoint":fingerprint(checkpoint.path),
              "fiatlux_version":version("fiatlux"),"backward_operator":operator,"cache":fingerprint(cachefile),
              "alpha_em_at_probe_scales":running_alpha,"native_F2_FL_probes":sf_values,
              "source_pdf_info":fingerprint(params["luxset"].infopath),
              "structure_functions":[fingerprint(theory.path/"fastkernel"/f"FIATLUX_DIS_{sf}.pineappl.lz4")
                                     for sf in ("F2","FL")]}
    (destination/"identity.json").write_text(json.dumps(fields,indent=2,allow_nan=False,default=str)+"\n")


if __name__ == "__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("study",type=Path)
    parser.add_argument("member",type=int)
    parser.add_argument("output",type=Path)
    parser.add_argument("--recover-cache",action="store_true")
    args=parser.parse_args()
    generate(json.loads(args.study.read_text()),args.member,args.output,args.recover_cache)
