"""Audit selection, publication and measured cost of the nn40-local50 release."""

from collections import defaultdict
import io
import json
import math
import statistics

import numpy as np

from .nn40_archive import F, P, PRODUCTION, SET, digest, keyed, require, rows


def passing_candidates(pool):
    """The order of the native pool, not numerical candidate order, indexes masks."""
    order, masks = pool["order"], pool["veto"]
    require(order and len(order) == len(set(order)) and
            all(type(i) is int and i > 0 for i in order), "candidate order")
    require("Total" in masks and len(masks) > 1, "missing veto masks")
    for key, mask in masks.items():
        require(len(mask) == len(order) and all(type(v) is bool for v in mask), f"veto {key}")
    passing = []
    for pos, candidate in enumerate(order):
        accepted = all(mask[pos] for key, mask in masks.items() if key != "Total")
        require(masks["Total"][pos] == accepted, f"candidate {candidate}: inconsistent total veto")
        if accepted:
            passing.append(candidate)
    require(passing == pool["passing"], "selection differs from ordered veto masks")
    return passing


def selection(base):
    plan = json.loads(base.read(PRODUCTION + "plan.json"))
    pool = json.loads(base.read(F + "native/pool.json"))
    passing = passing_candidates(pool)
    require(len(passing) == plan["target"] == 50 and set(pool["order"]) == set(range(1, 52)),
            "candidate pool or target size")
    final = json.loads(base.read(F + "native/veto_count.json"))
    thresholds = {k: v for k, v in final.items() if k.endswith("_threshold")}
    require(thresholds == {"chi2_threshold": 4, "arclength_threshold": 4, "integrability_threshold": .5}
            and final == dict(pool["veto"], **thresholds), "native postfit criteria or masks")
    history = []
    for path in sorted(n for n in base.namelist() if n.startswith(P + "pool-history/")
                       and n.endswith(".json")):
        snapshot = json.loads(base.read(path))
        accepted = passing_candidates(snapshot)
        n = len(snapshot["order"])
        require(set(snapshot["order"]) == set(range(1, n + 1)), f"{path} pool identity")
        if n == len(pool["order"]):
            require(snapshot == pool, "last snapshot differs from release pool")
        history.append({"size": n, "passing": len(accepted), "source": path,
                        "rejected": [i for i in snapshot["order"] if i not in accepted]})
    require([r["size"] for r in history] == list(range(33, 52)), "pool snapshot coverage")
    candidates = keyed(rows(base, F + "candidates.csv"), "candidate")
    require(set(candidates) == {str(i) for i in pool["order"]}, "candidate ledger")
    all_seeds = set()
    for j, candidate in enumerate(pool["order"]):
        row = candidates[str(candidate)]
        name = P + f"candidates/{candidate}/{SET}."
        fit = base.read(name + "fitinfo").decode().splitlines()[0].split()
        require(row["export_sha256"] == digest(base.read(name + "exportgrid")), name + "exportgrid")
        require(int(fit[0]) == int(row["best_epoch_index0"]) and fit[4] == row["pos_state"]
                and list(map(float, fit[1:4])) == [float(row[k]) for k in
                                                  ("erf_vl", "erf_tr", "chi2_t0_candidate")],
                name + "fitinfo")
        seeds = {k: int(row[k]) for k in ("trvlseed", "nnseed", "mcseed")}
        key = tuple(seeds.values())
        require(seeds == plan["draws"][str(candidate)] and key not in all_seeds,
                f"candidate {candidate}: random draws")
        all_seeds.add(key)
        flags = [k for k, mask in pool["veto"].items() if k != "Total" and not mask[j]]
        member = str(passing.index(candidate) + 1) if candidate in passing else "NOT_SELECTED"
        require(row["pool_pass"] == str(not flags) and row["veto_flags"] == ",".join(flags)
                and row["final_member"] == member, f"candidate {candidate}: publication or veto flags")
    early = [int(k) for k, v in candidates.items() if int(v["stop_epoch_count"]) < 17000]
    return candidates, {"order": pool["order"], "selected": passing, "veto": pool["veto"],
                        "thresholds": thresholds, "history": history, "early_stops": len(early),
                        "accepted_early_stops": len(set(early) & set(passing))}


def parse_grid(raw, candidate):
    """Check LHAPDF text layout without invoking interpolation or external code."""
    header, *blocks, end = raw.decode("ascii").split("---")
    expected = ["PdfType: central", "Format: lhagrid1"] if candidate == 0 else [
        "PdfType: replica", "Format: lhagrid1", f"FromMCReplica: {candidate}"]
    require(header.strip().splitlines() == expected and blocks and not end.strip(),
            f"grid header or origin for candidate {candidate}")
    axes, data = [], []
    for block in blocks:
        lines = block.strip().splitlines()
        axis = tuple(tuple(map(float, line.split())) for line in lines[:3])
        values = np.fromstring(" ".join(lines[3:]), sep=" ")
        require(len(axis) == 3 and all(axis) and all(np.isfinite(a).all() for a in axis)
                and values.size == math.prod(map(len, axis)) and np.isfinite(values).all(),
                f"grid dimensions or values for candidate {candidate}")
        axes.append(axis)
        data.append(values)
    return axes, np.concatenate(data)


def publication(base, selected):
    native = json.loads(base.read(F + "native/verified.json"))
    roster = json.loads(base.read(F + "native/members.json"))
    evolutions = json.loads(base.read(F + "native/evolution_checks.json"))
    evolved = keyed(evolutions, "replica")
    members = rows(base, F + "member-map.csv")
    require(set(evolved) == set(range(1, 52)) and native["selected"] == selected and
            len(members) == len(roster) == native["size"] == len(selected) + 1, "release roster")
    info = base.read(F + f"{SET}/{SET}.info")
    original = base.read(F + f"native/{SET}.info")
    require(digest(original) == native["sha256_info"] and
            info.splitlines()[4:] == original.splitlines()[4:] and
            b"Independent local proton fit" in info.splitlines()[0] and
            b"NumMembers: 51" in info.splitlines() and b"ErrorType: replicas" in info.splitlines(),
            "release metadata or changed scientific fields")
    for m, candidate in enumerate([0] + selected):
        record, row = roster[m], members[m]
        name = f"{SET}_{m:04d}.dat"
        require(record["member"] == int(row["member"]) == m and record["replica"] == candidate
                and row["candidate"] == (str(candidate) if m else "mean") and row["file"] == name,
                f"published member {m}: wrong candidate or filename")
        raw = base.read(F + f"{SET}/{name}")
        body = raw.partition(b"---\n")[2]
        require(record["sha256"] == row["sha256_original"] and digest(raw) == row["sha256_local"]
                and digest(body) == row["sha256_grid_body"], f"{name} hashes")
        axes, grid = parse_grid(raw, candidate)
        if m == 0:
            source = base.read(F + "native/" + name)
            require(source.partition(b"---\n")[2] == body and digest(source) == record["sha256"],
                    "centre label edit changed the grid")
            expected_axes, center = axes, grid
            summed = np.zeros_like(center)
        else:
            require(axes == expected_axes and digest(raw) == evolved[candidate]["sha256"]
                    == record["sha256"], f"member {m}: evolved grid identity")
            summed += grid
    avg = summed / len(selected)
    require(np.allclose(center, avg, rtol=1e-6, atol=1e-10), "member 0 grid differs from replica mean")
    return members, {"finite_values": int(center.size * len(members)),
                     "max_abs_center_difference": float(np.max(np.abs(center - avg))),
                     "grid_rtol": 1e-6, "grid_atol": 1e-10, "native_label_corrected": True,
                     "info_sha256": digest(info), "native_lhapdf_readback": "archived_only"}


def check_curves(points, table):
    """Recompute the two scales and seven plotted combinations, preserving g/10."""
    members, x, scales = points["members"], points["x"], points["Q"]
    flavours = ("g/10", "u_{v}", "d_{v}", "s", r"\bar{u}", r"\bar{d}", "c")
    require(members.shape == (51, 2, 7, 601) and np.isfinite(members).all()
            and np.array_equal(scales, [3.2, 100]) and x.shape == (601,) and np.all(np.diff(x) > 0),
            "curve axes or values")
    labels = [(float(r["Q_GeV"]), r["flavour"], float(r["x"])) for r in table]
    require(labels == [(q, f, i) for q in scales for f in flavours for i in x], "curve CSV axes")
    replicas = members[1:]
    lower, upper = np.quantile(replicas, [.1587, .8413], axis=0)
    mean = replicas.mean(axis=0)
    require(np.allclose(members[0], mean, rtol=1e-6, atol=1e-10), "curve centre")
    for field, key, computed in [
        ("central_xf", None, members[0]), ("replica_mean", "mean", mean),
        ("p15_87", "low", lower), ("p84_13", "high", upper),
        ("population_std", "std", replicas.std(axis=0, ddof=0)),
    ]:
        if key:
            require(points[key].shape == computed.shape and
                    np.allclose(points[key], computed, rtol=1e-12, atol=1e-14), f"curve {key}")
        require(np.allclose([float(r[field]) for r in table], computed.ravel(),
                            rtol=1e-12, atol=1e-14), f"curve CSV {field}")
    gluon = 10 * replicas[:, :, 0, :]
    delta = gluon[:, 1] - gluon[:, 0]
    return {"rows": len(table), "quantiles": [.1587, .8413], "ddof": 0, "Q_GeV": scales.tolist(),
            "paired_xg": [{"x": float(x[i]), "increasing": int((delta[:, i] > 0).sum()),
                           "change_quantiles": np.quantile(delta[:, i], [.1587, .5, .8413]).tolist()}
                          for i in (0, 200, 400, 500)]}


def audit_costs(ledger, candidates):
    """Count unique process observations, including failed and vetoed work."""
    keyed(ledger, "source")
    attempts, completed = set(), set()
    hours = defaultdict(float)
    times = []
    trained, vetoed = 0.0, 0.0
    for row in ledger:
        key = tuple(row[k] for k in ("phase", "stage", "candidate", "attempt"))
        require(key not in attempts, f"duplicate attempt {key}")
        attempts.add(key)
        cpu = float(row["cpu_s"])
        require(math.isfinite(cpu) and cpu >= 0, f"invalid CPU record {key}")
        hours[row["category"]] += cpu / 3600
        if row["stage"] == "n3fit" and row["category"] == "completed":
            i = row["candidate"]
            c = candidates[i]
            require(i not in completed and row["exit"] == "0" and
                    row["attempt"] == c["attempt"].removeprefix("stage1-") and
                    all(row[f] == c[f] for f in ("start_utc", "end_utc")), f"training attempt {i}")
            completed.add(i)
            trained += cpu / 3600
            elapsed = float(row["calendar_less_pause_s"])
            require(math.isfinite(elapsed) and elapsed >= 0, f"invalid elapsed time {key}")
            times.append(elapsed / 60)
            if c["pool_pass"] == "False":
                vetoed += cpu / 3600
    require(completed == set(candidates), "unaccounted candidate training")
    return {"records": len(ledger), "cpu_hours_lower_bound": sum(hours.values()),
            "by_category_cpu_hours": dict(hours), "vetoed_training_cpu_hours": vetoed,
            "trained_cpu_hours": trained,
            "median_training_minutes_without_pause": statistics.median(times),
            "missing_costs": "Some early interruptions and wrappers lack complete CPU records."}


def audit_release(base):
    candidates, pool = selection(base)
    members, grids = publication(base, pool["selected"])
    with np.load(io.BytesIO(base.read(F + "points.npz")), allow_pickle=False) as points:
        curves = check_curves(points, rows(base, F + "curves.csv"))
    ledger = rows(base, F + "costs.csv")
    require(ledger == rows(base, P + "costs-final/consolidated.csv"), "cost ledger copies")
    costs = audit_costs(ledger, candidates)
    v6 = json.loads(base.read("nnpdf40-global-reproduction-stage1-v6/PILOT_RESOURCE_RECORDS/n3fit.json"))
    require(v6["exit_status"] == 0 and v6["status"] == "failed" and v6["monitor_error"],
            "pilot monitor record")
    costs["pilot"] = {"native_exit": v6["exit_status"], "monitor": v6["status"],
                      "error": v6["monitor_error"], "adopted_as_candidate": 1}
    return {"selection": pool, "grids": grids, "curves": curves, "costs": costs}, candidates, members
