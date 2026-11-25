#!/usr/bin/env python
"""Bind a two-target slice of the official n3fit EKO to its actual fit boundary."""

import argparse
from dataclasses import replace
from hashlib import sha256 as hash_bytes
import json
import math
from pathlib import Path

from eko import EKO
from evolven3fit.evolve import ExportGrid
import lhapdf
import numpy as np
from ruamel.yaml import YAML

from physics_agent.state.records import sha256, write_json
from physics_agent.tools.pdf_derived import Ensemble
from physics_agent.tools.pdf_evolution import EvolutionOperator, _card_text, _versions
from physics_agent.tools.pdf_evolution_results import BoundaryEnsemble, apply_operator


def restrict_operator(source, path, requested):
    """Copy exact official matrices, with only the target list restricted."""
    with EKO.read(source) as full:
        original = full.operator_card
        theory = full.theory_card
        with path.with_name("operator-official.yaml").open("x") as stream:
            stream.write(_card_text(original))
        with path.with_name("theory.yaml").open("x") as stream:
            stream.write(_card_text(theory))
        points = [tuple(point) for point in original.mugrid if tuple(point) in requested]
        if points != requested:
            raise ValueError("official archive does not have the expected benchmark targets")
        operator = replace(original, mugrid=points)
        with EKO.create(path) as builder:
            compact = builder.load_cards(theory, operator).build()
            for key in operator.evolgrid:
                compact[key] = full[key]
                del full[key]
    normalized = [_card_text(theory), _card_text(operator)]
    path.with_name("operator-slice.yaml").write_text(normalized[1])
    versions = _versions()
    identity = hash_bytes(json.dumps([versions, *normalized], sort_keys=True).encode()).hexdigest()
    checksum = sha256(path)
    manifest = {"identity": identity, "archive_sha256": checksum, "versions": versions,
                "archive_bytes": path.stat().st_size, "source": str(source.resolve()),
                "source_archive_sha256": sha256(source), "source_archive_bytes": source.stat().st_size,
                "selected_targets": requested, "archive_history": "unchanged official matrices",
                "archived_matching_order": theory.matching_order,
                "card_operator_source_sha256": sha256(path.with_name("operator-official.yaml")),
                "card_theory_sha256": sha256(path.with_name("theory.yaml")),
                "card_operator_subset_sha256": sha256(path.with_name("operator-slice.yaml")),
                "pid_basis": "PDG", "scheme": "historical official NLO-EKO for NNPDF theory 40000001"}
    write_json(path.with_name("manifest.json"), manifest)
    return EvolutionOperator(path, identity, checksum, True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("fit", type=Path)
    parser.add_argument("archive", type=Path)
    parser.add_argument("native_theory", type=Path)
    parser.add_argument("archive_sha256")
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    args.output.mkdir()
    if sha256(args.archive) != args.archive_sha256:
        raise ValueError("official EKO archive does not match its verified digest")
    q0 = 1.65
    targets = [(q0, 4), (10.941378, 5)]
    artifact = restrict_operator(args.archive, args.output / "operator.tar", targets)
    loader = YAML(typ="safe")
    native_theory = loader.load(args.native_theory)
    with EKO.read(artifact.path) as saved:
        theory = saved.theory_card
        assert tuple(saved.operator_card.init) == (q0, 4)
        assert set(saved.evolgrid) == set(saved.operator_card.evolgrid)
        assert tuple(theory.order) == (int(native_theory["PTO"]) + 1, int(native_theory["QED"]))
        assert native_theory["IC"] == 1 and native_theory["FNS"] == "FONLL-B"
        assert native_theory["Q0"] == q0
        assert theory.couplings.alphas == native_theory["alphas"]
        assert math.isclose(theory.couplings.ref[0], native_theory["Qref"])
        assert theory.heavy.masses_scheme.value.lower() == native_theory["HQ"].lower()
        np.testing.assert_allclose([m[0] for m in theory.heavy.masses],
                                   [native_theory[k] for k in ("mc", "mb", "mt")], rtol=0, atol=0)
        np.testing.assert_allclose(theory.heavy.matching_ratios,
                                   [native_theory[k] for k in ("kcThr", "kbThr", "ktThr")], rtol=0, atol=0)
        xnodes = saved.xgrid.raw.copy()
    fit = args.fit.resolve()
    postfit = fit / "postfit"
    mapping = {
        int(p.name.rsplit("_", 1)[1]): int(p.resolve().name.rsplit("_", 1)[1])
        for p in sorted(postfit.glob("replica_*")) if p.is_symlink()
    }
    assert mapping.keys() == {1, 2}
    exports = [fit / "nnfit" / f"replica_{r}" / f"{fit.name}.exportgrid" for r in mapping.values()]
    raw = [ExportGrid(**loader.load(path)) for path in exports]
    for (selected, original), export in zip(mapping.items(), raw, strict=True):
        assert export.replica == original and export.q20 == q0*q0
        np.testing.assert_array_equal(export.xgrid, xnodes)
        assert export.pids == raw[0].pids
    values = np.stack([member.pdfgrid for member in raw])
    boundaries = np.concatenate([values.mean(axis=0, keepdims=True), values])
    pids = tuple(int(pid) for pid in raw[0].pids)
    columns = {pid: i for i, pid in enumerate(pids)}
    nodes = {x: i for i, x in enumerate(xnodes)}

    def evaluate(member, pid, x):
        return boundaries[member, nodes[x], columns[pid]]

    provenance = {"training_card_sha256": sha256(fit / "filter.yml"), "mapping": mapping,
                  "members": [{"file": str(p), "sha256": sha256(p)} for p in exports]}
    ident = hash_bytes(json.dumps(provenance, sort_keys=True).encode()).hexdigest()
    boundary = BoundaryEnsemble(Ensemble("n3fit-export:" + ident, 3, "replicas"), q0, 4,
                               (xnodes[0], xnodes[-1]), pids, evaluate, provenance, (4,))
    evolved = apply_operator(artifact, boundary)
    lhapdf.pathsPrepend(str(postfit))
    pdfset = lhapdf.getPDFSet(fit.name)
    assert len(pdfset.mkPDFs()) == 3
    tests = []
    for q, nf in targets:
        snapshot = evolved.at(q, nf)
        for member in range(3):
            mpdf = pdfset.mkPDF(member)
            adapter_values = np.array([[snapshot.xfxQ(member, pid, float(x), q)
                                        for pid in snapshot.flavours] for x in xnodes])
            readback = np.array([[mpdf.xfxQ(pid, float(x), q)
                                  for pid in snapshot.flavours] for x in xnodes])
            np.testing.assert_allclose(adapter_values, readback, atol=3e-6, rtol=3e-6)
            tests.append({"Q_GeV": q, "nf": nf, "member": member,
                          "native_lhapdf_flavours": list(mpdf.flavors()),
                          "points": len(xnodes) * len(snapshot.flavours),
                          "max_abs_difference": float(np.max(np.abs(adapter_values-readback))),
                          "alpha_s_lhapdf": mpdf.alphasQ(q)})
    write_json(args.output / "readback.json", {"checks": tests, "evolved_provenance": evolved.provenance})


if __name__ == "__main__":
    main()
