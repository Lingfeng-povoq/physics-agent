"""Record the complete Q_in QCD boundary of the declared public source members."""

import argparse
import json
from pathlib import Path

import lhapdf
import numpy as np
from eko.basis_rotation import flavor_basis_pids
from n3fit.io.writer import XGRID


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("study",type=Path)
    parser.add_argument("output",type=Path)
    a = parser.parse_args()
    study = json.loads(a.study.read_text())
    lhapdf.setVerbosity(0)
    names = {"lux":study["luxset"],"t0":study["t0_pdf"]}
    source_ids = study["members"]
    for name in names.values():
        info = lhapdf.getPDFSet(name)
        if info.size != 101 or info.errorType != "replicas":
            raise ValueError("Unexpected public source set representation")
    pdfs = [lhapdf.mkPDF(names["lux"],member) for member in source_ids]
    t0 = lhapdf.mkPDF(names["t0"],0)
    if [pdf.memberID for pdf in pdfs] != source_ids or t0.memberID != 0:
        raise ValueError("Public source members do not match the frozen identities")
    qin = study["q_in"]
    qcd = np.array([[[pdf.xfxQ(pid,float(x),qin) / x if pid in pdf.flavors() else 0.
                      for x in XGRID] for pid in flavor_basis_pids] for pdf in pdfs])
    photon_index = flavor_basis_pids.index(22)
    np.testing.assert_array_equal(qcd[:,photon_index],0.)
    alphas_qin = [pdf.alphasQ(qin) for pdf in pdfs]
    # The QCD source and QED t0 can have distinct running at the same nominal alpha_s(MZ).
    np.testing.assert_array_equal(alphas_qin,np.repeat(alphas_qin[0],len(alphas_qin)))
    with a.output.open("xb") as stream:
        np.savez_compressed(stream,x=XGRID,pids=flavor_basis_pids,members=source_ids,qin=qin,
                            source_qcd_f= qcd,alphas_qin=alphas_qin,
                            t0_xgamma_qin=[t0.xfxQ(22,float(x),qin) for x in XGRID],
                            t0_alphas_qin=t0.alphasQ(qin),**names)
    print(f"Read four complete {len(flavor_basis_pids)}-flavour native NNLO boundaries at Q_in={qin:g} GeV")


if __name__ == "__main__":
    main()
