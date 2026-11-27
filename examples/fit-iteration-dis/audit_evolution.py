"""Apply the verified two-scale EKO slice to a new fit's saved boundaries."""

import argparse
import json
from pathlib import Path

from eko import EKO
from evolven3fit.evolve import ExportGrid
import lhapdf
import numpy as np

from physics_agent.state.records import sha256
from physics_agent.tools.pdf_derived import Ensemble
from physics_agent.tools.pdf_evolution import EvolutionOperator
from physics_agent.tools.pdf_evolution_results import BoundaryEnsemble, apply_operator
from analyse import selection
from preflight import yaml


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("fit","study","operator_dir","out"):
        parser.add_argument(arg,type=Path)
    a = parser.parse_args()
    study=json.loads(a.study.read_text())
    mapping,_=selection(a.fit,study["replicas"])
    upstream=json.loads((a.operator_dir/"manifest.json").read_text())
    archive=a.operator_dir/"operator.tar"
    assert sha256(archive)==upstream["archive_sha256"]
    operation=EvolutionOperator(archive,upstream["identity"],upstream["archive_sha256"],True)
    with EKO.read(archive) as eko:
        q0,nf0=eko.operator_card.init
        xnodes=eko.xgrid.raw.copy()
    card=yaml(a.fit/"filter.yml")
    assert card["theory"]["theoryid"]==40000001
    pairs=list(mapping.items())[:2]
    contracts=[]
    for _,rep in pairs:
        file=a.fit/"nnfit"/f"replica_{rep}"/f"{a.fit.name}.exportgrid"
        item=ExportGrid(**yaml(file))
        assert item.replica==rep and item.q20==q0*q0
        np.testing.assert_array_equal(item.xgrid,xnodes)
        contracts.append((file,item))
    pids=tuple(contracts[0][1].pids)
    assert tuple(contracts[1][1].pids)==pids
    members=np.asarray([item.pdfgrid for _,item in contracts])
    members=np.concatenate([members.mean(axis=0, keepdims=True),members])
    ix={x:i for i,x in enumerate(xnodes)}
    ip={pid:i for i,pid in enumerate(pids)}
    evidence={"card_sha256":sha256(a.fit/"filter.yml"),
              "exports": [{"file":str(file),"sha256":sha256(file)} for file,_ in contracts]}

    def evaluate(member,pid,x):
        return members[member,ix[x],ip[pid]]

    boundary=BoundaryEnsemble(Ensemble(a.fit.name+":two-saved-fit-boundaries",3,"replicas"),
                            q0,nf0,(xnodes[0],xnodes[-1]),pids,evaluate,evidence,(nf0,))
    evolved=apply_operator(operation,boundary)
    rows=[]
    for q,nf in upstream["selected_targets"]:
        snap=evolved.at(q,nf)
        for local,(member,orig) in enumerate(pairs,1):
            pdf=lhapdf.mkPDF(a.fit.name,member)
            values=np.array([[snap.xfxQ(local,pid,float(x),q) for pid in snap.flavours] for x in xnodes])
            expected=np.array([[pdf.xfxQ(pid,float(x),q) for pid in snap.flavours] for x in xnodes])
            np.testing.assert_allclose(values,expected,atol=3e-6,rtol=3e-6)
            rows.append({"q":q,"nf":nf,"member":member,"replica":orig,
                         "max_abs":float(np.max(abs(values-expected))),"entries":values.size})
    with a.out.open("x") as stream:
        json.dump({"checks":rows,"operator_dir":str(a.operator_dir),
                   "archive_sha256":upstream["archive_sha256"],"boundary":evidence},stream,indent=2)
    print(f"{a.fit.name}: {len(rows)} member/scale checks of saved EKO boundary")


if __name__=="__main__":
    main()
