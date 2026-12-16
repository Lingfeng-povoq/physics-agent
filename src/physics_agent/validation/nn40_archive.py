"""Read-only adapter for the two nn40-local50 v1 ZIPs. No extraction or archived code."""

from collections import defaultdict
from contextlib import contextmanager
import csv
from hashlib import file_digest, sha256
import io
import json
import math
from zipfile import ZipFile

import numpy as np

from physics_agent.tools.dataset_comparison import ExperimentalData
from physics_agent.tools.pdf_derived import Ensemble
from physics_agent.tools.replica_replay import PredictionBlock, combine_independent_blocks, score_block

CASE = "nn40-local50"
REVISION = "0906d562fb12c40bf4fe5c8568bf26c289c20eb2c1ff758c30d71528b3733254"
ARCHIVE_SHA = "4da31795be60578aa3019739e351514884327a9da99a5118cb14312e45eaecb9"
SUPPLEMENT_SHA = "986447ab169c34dffeae439828a8eb7bb33620cc8004cd80317cf7bf9917cb8d"
P = "pdf-agent-phase2-global-fit-v1/"
F = "nnpdf40-final-v1/"
S = "pdf-agent-phase2-supplement-v1/"
RUN = P + "table18/run-v1/"
PRODUCTION = "nnpdf40-production-dual-v5/inputs/"
SET = "NNPDF40_local_nnlo_as_0118"
T0 = "210713-n3fit-001/0"


def require(ok, label):
    if not ok:
        raise ValueError(f"{CASE}: {label}")


def digest(data):
    return sha256(data).hexdigest()


def rows(z, path):
    return list(csv.DictReader(io.StringIO(z.read(path).decode("utf-8"))))


def keyed(records, field):
    result = {r[field]: r for r in records}
    require(len(result) == len(records), f"duplicate {field}")
    return result


@contextmanager
def _pinned(path, expected):
    with open(path, "rb") as stream:
        require(file_digest(stream, "sha256").hexdigest() == expected,
                f"{path}: expected v1 ZIP SHA-256 {expected}")
        stream.seek(0)
        with ZipFile(stream) as z:
            yield z


def _inventory(z, prefix):
    lines = z.read(prefix + "CHECKSUMS.txt").decode().splitlines()
    files = {line[66:]: line[:64] for line in lines}
    names = z.namelist()
    require(len(lines) == len(files) == len(names) - 1 and
            set(names) == {prefix + "CHECKSUMS.txt"} | {prefix + k for k in files},
            "missing or duplicate ZIP entries")
    for name, expected in files.items():
        require(digest(z.read(prefix + name)) == expected, f"checksum {name}")
    return files


@contextmanager
def open_case(archive, supplement):
    with _pinned(archive, ARCHIVE_SHA) as base, _pinned(supplement, SUPPLEMENT_SHA) as extra:
        files = _inventory(base, "")
        more = _inventory(extra, S)
        require(set(files.values()).isdisjoint(more.values()), "duplicate payload between ZIPs")
        refs = rows(extra, S + "workflow/crosswalk.csv")
        for r in refs:
            index = {"base": files, "supplement": more}[r["archive"]]
            require(index[r["archive_path"]] == r["sha256"], r["archive_path"])
        stages = rows(extra, S + "workflow/stages.csv")
        ids = set(keyed(stages, "id"))
        for step in stages:
            require(set(filter(None, step["requires"].split("|"))) <= ids, step["id"])
            for key in ("implementation", "observed_evidence"):
                require(step[key] in files or step[key] in more, step[key])
        acceptance = base.read(F + "ACCEPTANCE.sha256")
        require(digest(acceptance) == REVISION, "unknown acceptance revision")
        for line in acceptance.decode().splitlines():
            require(files[F + line[66:]] == line[:64], f"acceptance {line[66:]}")
        study = base.read(P + "learning/STUDY_RECORD.md").decode()
        require(CASE in study and REVISION in study, "study revision differs")
        pilot = extra.read(S + "evidence/pilot-native/nnpdf40_stage1_pilot_r1001.exportgrid")
        require(pilot.replace(b"replica: 1001\n", b"replica: 1\n") ==
                base.read(P + f"candidates/1/{SET}.exportgrid"), "pilot to candidate 1")
        yield base, extra, {
            "case": CASE, "acceptance_sha256": REVISION, "archive_sha256": ARCHIVE_SHA,
            "supplement_sha256": SUPPLEMENT_SHA, "payloads": [len(files), len(more)],
            "cross_references": len(refs), "workflow_nodes": len(ids),
        }


def _points(base):
    stage0 = P + "inputs-v1/nnpdf40-global-reproduction-stage0-v1/"
    counts = keyed(rows(base, stage0 + "DATASET_POINT_COUNTS.csv"), "dataset")
    datasets = keyed(rows(base, P + "table18/datasets.csv"), "dataset")
    require(set(counts) == set(datasets) | {"TOTAL"}, "stage 0 datasets")
    axes = defaultdict(list)
    groups = {}
    totals = defaultdict(int)
    for ds, row in counts.items():
        if ds == "TOTAL":
            continue
        info = datasets[ds]
        mask = base.read(P + f"inputs-v1/prepared/filter/{ds}/FKMASK_{ds}.dat")
        selected = list(map(int, mask.split()))
        excluded = set(map(int, row["excluded_point_ids_zero_based"].split()))
        raw = int(row["raw_points"])
        require(digest(mask) == info["mask_sha256"] and
                len(selected) == len(set(selected)) == int(info["n"]) == int(row["retained_points"])
                and len(excluded) == int(row["excluded_points"]) == raw - len(selected)
                and set(selected) == set(range(raw)) - excluded, f"{ds}: cuts or mask")
        require(int(row["train_points"]) + int(row["validation_points"]) == len(selected),
                f"{ds}: train and validation counts")
        for key in ("raw", "retained", "excluded", "train", "validation"):
            totals[key] += int(row[key + "_points"])
        for i in selected:
            point = f"{ds}/{i}"
            axes[info["experiment"]].append(point)
            groups[point] = info["process_key"]
    require(len(datasets) == 77 and len(axes) == 10 and len(groups) == totals["retained"] == 4618,
            "dataset, experiment or global point count")
    return axes, groups, dict(totals, datasets=len(datasets))


def _compare(value, expected, context):
    require(math.isclose(value, float(expected), rel_tol=2e-7, abs_tol=1e-8),
            f"{context}: computed {value}, archived {expected}")


def _read_predictions(name, npz, points, ensemble):
    observed = [f"{ds}/{i}" for ds, i in zip(npz["dataset"], npz["point_id0"], strict=True)]
    require(len(observed) == len(points), f"{name}: point count")
    for i, (expected, actual) in enumerate(zip(points, observed, strict=True)):
        require(expected == actual, f"{name} point {i}: expected {expected}, got {actual}")
    return PredictionBlock(name, ensemble, points, range(1, ensemble.size),
                           npz["T_members"], npz["T"])


def _checked_covariance(name, npz, rec, kind):
    """Bind each prescription to its original matrix before any linear algebra."""
    cov = npz["C_" + kind]
    require(digest(cov.tobytes()) == rec["C" + kind + "_sha"], f"{name}: C_{kind} fingerprint")
    return cov


def replay_scores(base, extra, selected):
    """Recompute statistics, using reference tables only as checks."""
    axes, groups, counts = _points(base)
    run = json.loads(base.read(RUN + "verified.json"))
    require(run["pdf"] == SET and run["theory"] == 200 and run["member_map"] == selected,
            "prediction roster or theory")
    card = base.read(PRODUCTION + "execution-runcard.yml")
    require(digest(card) == run["card_sha256"], "execution card")
    declared = [line.split("#")[0].strip() for line in card.decode().splitlines()]
    require("t0pdfset: " + T0.split("/")[0] in declared, "fixed t0 reference")
    index = json.loads(base.read(RUN + "index_check.json"))
    ensemble = Ensemble(SET + "@" + REVISION, 1 + len(selected), "replicas")
    require(index["native_index0_to_lha"] == list(range(1, ensemble.size))
            and index["status"] == "PASS", "archived LHAPDF index probes")
    records = keyed([json.loads(line) for line in base.read(RUN + "experiments.jsonl").splitlines()],
                    "experiment")
    require(records.keys() == axes.keys(), "experiment coverage")
    controls = {(r["cov"], r["experiment"]): r for r in rows(extra, S + "science/results/blocks.csv")}
    results = {"exp": [], "t0": []}
    receipts = {}
    for name, points in axes.items():
        rec = records[name]
        require(rec["ndata"] == len(points), f"{name}: experimental point count")
        path = RUN + name + ".npz"
        with np.load(io.BytesIO(base.read(path)), allow_pickle=False) as npz:
            block = _read_predictions(name, npz, points, ensemble)
            receipts[name] = {
                "source": path, "point_ids_sha256": digest(json.dumps(points).encode()),
                "column_sha256": block.column_hashes(), "dtype": npz["T_members"].dtype.str,
                "central_dtype": npz["T"].dtype.str, "central_sha256": digest(npz["T"].tobytes()),
                "data_sha256": digest(npz["D"].tobytes()), "covariance_sha256": {},
            }
            for kind, label in (("exp", "experimental"), ("t0", "fixed t0 " + T0)):
                cov = _checked_covariance(name, npz, rec, kind)
                receipts[name]["covariance_sha256"][kind] = rec["C" + kind + "_sha"]
                data = ExperimentalData(name, points, npz["D"], points, cov, label)
                score = score_block(data, block, {k: groups[k] for k in points})
                _compare(score["chi2"], rec["chi2_" + kind], f"{name} {kind} full")
                control = controls[kind, name]
                _compare(score["zero_cross_process_chi2"], control["zero_cross_process"], name)
                _compare(score["delta_chi2"], control["delta"], f"{name} {kind} delta")
                results[kind].append(score)
    table = keyed(rows(base, F + "table18.csv"), "key")
    totals = {}
    for kind, blocks in results.items():
        total = combine_independent_blocks(blocks)
        require(set(total["groups"]) | {"TOTAL"} == set(table), "process keys")
        for key, row in dict(total["groups"], TOTAL=total).items():
            require(row["n"] == int(table[key]["n"]), f"{key} point count")
            _compare(row["per_point"], table[key]["local_" + kind], f"{key} {kind}")
        total["weighted_from_display_4dp"] = sum(
            float(f"{row['per_point']:.4f}") * row["n"] for row in total["groups"].values()
        ) / total["n"]
        totals[kind] = total
    return {"points": counts, "totals": totals, "experiments": results,
            "card_sha256": run["card_sha256"], "observation": "unfluctuated_data",
            "denominator": "retained_experimental_points", "prescriptions": ["exp", "t0"],
            "statistic_rtol": 2e-7, "statistic_atol": 1e-8}, receipts


def review_inputs(base, directory):
    """Project an already verified case onto just the common axes and numerical inputs."""
    axes, groups, _ = _points(base)
    for name, points in axes.items():
        with np.load(io.BytesIO(base.read(RUN + name + ".npz")), allow_pickle=False) as npz:
            path = directory / (name + ".npz")
            np.savez(path, point_id=np.array(points), process=[groups[p] for p in points],
                     D=npz["D"], T=npz["T"], C_exp=npz["C_exp"], C_t0=npz["C_t0"])
            yield path
