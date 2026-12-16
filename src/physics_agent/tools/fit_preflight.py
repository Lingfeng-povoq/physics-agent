"""Record the prepared real-data axes, t0 covariance and native replica plans."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from reportengine.api import API as ReportAPI
from ruamel.yaml import YAML
from validphys.app import providers
from validphys.config import Config, Environment
from validphys.convolution import central_predictions
from validphys.core import DataGroupSpec
from validphys.n3fit_data import (
    group_replica_mcseed,
    replica_mcseed,
    replica_nnseed,
    replica_trvlseed,
    standard_masks,
)
from validphys.pseudodata import make_replica

from physics_agent.state.records import sha256

API = ReportAPI(providers, Config, Environment, net=False)


def yaml(path):
    return YAML(typ="safe").load(path)


def dataset_args(card):
    return {
        "theoryid": card["theory"]["theoryid"],
        "use_cuts": "internal",
        "filter_defaults": {k: card["datacuts"][k] for k in ("q2min", "w2min")},
        "added_filter_rules": card.get("added_filter_rules", []),
        "diagonal_basis": False,
    }


def datasets_for(card):
    return [API.dataset(dataset_input=item, **dataset_args(card)) for item in card["dataset_inputs"]]


def member_seeds(card, replica):
    return {
        "nnseed": int(replica_nnseed(replica, card["nnseed"])),
        "trvlseed": int(replica_trvlseed(replica, card["trvlseed"], card["same_trvl_per_replica"])),
        "mcseed": int(replica_mcseed(replica, card["mcseed"], card["genrep"])),
    }


def record_fit(fit, study, dest):
    card = yaml(fit / "filter.yml")
    if not __debug__:
        raise RuntimeError("native data checks require Python assertions enabled")
    assert not card.get("closuretest", {}).get("fakedata", False)
    assert card["genrep"] and not card["diagonal_basis"] and card["use_t0_sampling"]
    assert not (
        card.get("theorycovmatconfig")
        or card.get("separate_multiplicative")
        or card.get("resample_negative_pseudodata")
    )
    datasets = datasets_for(card)
    (cov_file,) = (fit / "tables").glob("*fitting_covmat_table.csv")
    saved = pd.read_csv(cov_file, sep="\t", header=[0, 1, 2], index_col=[0, 1, 2])
    keys = [(group, dataset, int(point)) for group, dataset, point in saved.index]
    columns = [(group, dataset, int(point)) for group, dataset, point in saved.columns]
    assert keys == columns and len(keys) == len(set(keys))
    (group,) = {row[0] for row in keys}
    c = saved.to_numpy()
    if not np.isfinite(c).all() or not np.allclose(c, c.T, atol=1e-15, rtol=1e-11):
        raise ValueError("invalid fitting covariance")
    np.linalg.cholesky(c)

    tname = card["datacuts"]["t0pdfset"]
    t0pdf = API.pdf(pdf=tname)
    t0member = t0pdf.load_t0().central_member
    assert t0member.memberID == 0
    names, point_ids, data, theory, details = [], [], [], [], []
    for dataset in datasets:
        name = dataset.name
        folder = fit / "filter" / name
        ids = np.loadtxt(folder / f"FKMASK_{name}.dat", dtype=int, ndmin=1)
        raw = dataset.load_commondata()
        np.testing.assert_array_equal(raw.central_values.index.to_numpy() - 1, ids)
        np.testing.assert_allclose(
            raw.central_values,
            yaml(folder / f"filtered_data_{name}.yaml")["data_central"],
            rtol=1e-14,
            atol=1e-15,
        )
        fv = central_predictions(dataset, t0pdf)
        np.testing.assert_array_equal(fv.index, ids)
        names.extend([name] * len(ids))
        point_ids.extend(ids.tolist())
        data.extend(raw.central_values.tolist())
        theory.extend(fv[0].tolist())
        errors = yaml(folder / f"filtered_uncertainties_{name}.yaml")["definitions"]
        details.append(
            {
                "name": name,
                "count": len(ids),
                "weight": float(dataset.weight),
                "source_error_definitions": errors,
            }
        )
    assert keys == list(zip([group] * len(data), names, point_ids, strict=True))

    cv_native = API.dataset_inputs_t0_exp_covmat(
        dataset_inputs=card["dataset_inputs"],
        t0pdfset=tname,
        t0theoryid=card["theory"]["t0theoryid"],
        use_t0=True,
        **dataset_args(card),
    )
    np.testing.assert_allclose(c, cv_native, rtol=1e-11, atol=1e-15)
    grp = DataGroupSpec(group, datasets)
    group_cd = [ds.load_commondata() for ds in datasets]
    generated, masks, seed_rows = [], [], []
    for r in study["replicas"]:
        seed = member_seeds(card, r)
        seed["group_mcseed"] = int(group_replica_mcseed(seed["mcseed"], group_cd))
        mask = np.concatenate(standard_masks(grp, seed["trvlseed"]).tr_masks)
        pseudo = make_replica(np.asarray(data), seed["group_mcseed"], np.asarray(cv_native))
        generated.append(pseudo)
        masks.append(mask)
        seed_rows.append(
            {"replica": r, **seed, "training": int(mask.sum()), "validation": int((~mask).sum())}
        )
    if not all(np.isfinite(a).all() for a in (generated, data, theory)):
        raise ValueError("non-finite pseudodata, experimental data or predictions")
    for k in ("nnseed", "mcseed", "group_mcseed"):
        if len({row[k] for row in seed_rows}) != len(seed_rows):
            raise ValueError(f"duplicate {k}")
    dest.mkdir(parents=True, exist_ok=False)
    np.savez_compressed(
        dest / "pretrain.npz",
        dataset=names,
        point_id=point_ids,
        experiment=[group] * len(data),
        experimental_data=data,
        t0_prediction=theory,
        fitting_covariance=c,
        replica_id=study["replicas"],
        expected_pseudodata=generated,
        training_mask=masks,
    )
    report = {
        "fit": fit.name,
        "dataset_records": details,
        "total_points": len(keys),
        "source": "native filtered experimental centres",
        "t0": {
            "pdf": tname,
            "member": 0,
            "info_sha256": sha256(t0pdf.infopath),
            "grid_sha256": sha256(t0pdf.infopath.parent / f"{tname}_0000.dat"),
        },
        "theory": datasets[0].thspec.get_description(),
        "cuts": card["datacuts"],
        "covariance": {
            "provider": "dataset_inputs_t0_exp_covmat",
            "csv_sha256": sha256(cov_file),
            "sampling": "same t0 experimental covariance; joint Gaussian replicas",
            "theory_covariance": False,
        },
        "seeds": seed_rows,
        "network": card["parameters"],
        "preprocessing": card["fitting"]["basis"],
        "postfit": study["postfit"],
        "predeclared_stability": study.get("stability_limits"),
    }
    (dest / "pretrain.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    print(f"{fit.name}: {len(data)} native experimental points; recorded {len(masks)} replica plans")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("fit", type=Path)
    p.add_argument("study", type=Path)
    p.add_argument("out", type=Path)
    args = p.parse_args()
    record_fit(args.fit, json.loads(args.study.read_text()), args.out)


if __name__ == "__main__":
    main()
