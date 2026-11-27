"""Isolate published deuteron modes and make matched native runcards."""

import argparse
from copy import deepcopy
import json
from pathlib import Path
from shutil import copy2

import nnpdf_data
import numpy as np
import pandas as pd
from ruamel.yaml import YAML

from physics_agent.state.records import sha256


def prepare(study, template, run, cache, output):
    y = YAML(typ="safe")
    installed = Path(nnpdf_data.__file__).parent / "commondata"
    overlay = output / "experimental_commondata"
    original = output / "published_commondata"
    overlay.mkdir(parents=True, exist_ok=False)
    original.mkdir()
    rows, factors, records = [], [], []
    nfactor = study["deuteron_factors"]
    for dataset in study["datasets"]:
        folder, observable = dataset.rsplit("_", 1)
        src, dst, record = installed / folder, overlay / folder, original / folder
        dst.mkdir()
        record.mkdir()
        meta = y.load(src / "metadata.yaml")
        (spec,) = [item for item in meta["implemented_observables"]
                   if item["observable_name"] == observable]
        variant = spec["variants"][study["variant"]]
        (uncertainties,) = variant["data_uncertainties"]
        for file in ("metadata.yaml", spec["data_central"], spec["kinematics"]["file"]):
            copy2(src / file, dst / file)
            copy2(src / file, record / file)
        copy2(src / uncertainties, record / uncertainties)
        data = y.load(src / uncertainties)
        names = {}
        for key, definition in data["definitions"].items():
            label = definition["type"]
            if label.startswith(study["source_prefix"]):
                assert definition["treatment"] == "ADD"
                ident = int(label[len(study["source_prefix"]):])
                assert 0 <= ident < nfactor and ident not in names
                names[ident] = key
        assert not names or set(names) == set(range(nfactor))
        definitions = {k: v for k, v in data["definitions"].items() if k not in names.values()}
        assert all(not item["type"].startswith("THEORY") for item in definitions.values())
        reduced = {"definitions": definitions, "bins": []}
        for i, row in enumerate(data["bins"]):
            reduced["bins"].append({k: row[k] for k in definitions})
            rows.append((study["process"], dataset, i))
            factors.append([row[names[j]] if names else 0.0 for j in range(nfactor)])
        y.dump(reduced, dst / uncertainties)
        records.append({"dataset": dataset, "source_variant": study["variant"],
                        "published_uncertainty_sha256": sha256(src / uncertainties),
                        "removed_only": [names[j] for j in sorted(names)],
                        "experimental_definitions": definitions})
    b = np.asarray(factors)
    index = pd.MultiIndex.from_tuples(rows, names=["process", "dataset", "id"])
    source = output / "deuteron.csv"
    pd.DataFrame(b @ b.T, index=index, columns=index).to_csv(source, sep="\t")
    np.savez_compressed(output / "published_factors.npz",
        process=index.get_level_values(0).to_numpy(dtype=str),
        dataset=index.get_level_values(1).to_numpy(dtype=str),
        point_id=index.get_level_values(2).to_numpy(dtype=int), factors=b)
    vpcache = run / "share/vp-cache"
    vpcache.mkdir(exist_ok=True)
    local = vpcache / "pa45a_deuteron.csv"
    if local.exists():
        raise FileExistsError(local)
    copy2(source, local)
    (output / "source.json").write_text(json.dumps(records, indent=2) + "\n")
    (run / "profile.yml").write_text(json.dumps(
        {"nnpdf_share": str(run / "share"), "theories_path": str(cache / "share/theories"),
         "ekos_path": str(cache / "share/ekos"), "data_path": [str(overlay)]}, indent=2)+"\n")
    base = y.load(template)
    base.update(description="SLAC proton and deuteron F2; matched theory-covariance diagnostic",
                genrep=True, diagonal_basis=False, data_grouping="thcovmat_fit")
    base.update(study["seeds"])
    base["parameters"]["epochs"] = study["epochs"]
    base["dataset_inputs"] = [{"dataset": d, "variant": study["variant"], "frac": .75} for d in study["datasets"]]
    base["datacuts"] = {**study["cuts"], "t0pdfset": study["t0"]}
    base["theory"] = {"theoryid": study["theoryid"], "t0theoryid": study["theoryid"]}
    for active, name in zip((False, True), study["names"], strict=True):
        card = deepcopy(base)
        flags = {"use_thcovmat_in_fitting": active, "use_thcovmat_in_sampling": active}
        if active:
            card["theorycovmatconfig"] = {**flags, "user_covmat_path": local.name}
        else:
            # The native setup adds a covariance-table action for any present
            # theorycovmatconfig, even when its switches are both false.
            card.update(flags)
        y.dump(card, output / f"{name}.yml")
    print(f"Read {len(rows)} uncut records and {b.shape[1]} released deuteron columns")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("study","template","run","cache","output"):
        p.add_argument(key,type=Path)
    a=p.parse_args()
    prepare(json.loads(a.study.read_text()),a.template,a.run.resolve(),a.cache.resolve(),a.output.resolve())


if __name__ == "__main__":
    main()
