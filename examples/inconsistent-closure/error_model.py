"""Read labelled CommonData uncertainties and reconstruct this study's covariance."""

import numpy as np
import yaml


def read(path):
    return yaml.load(path.read_bytes(), Loader=getattr(yaml, "CSafeLoader", yaml.SafeLoader))


LOCAL_TYPES = {"UNCORR", "CORR", "THEORYUNCORR", "THEORYCORR"}


def components(raw_data, raw_errors, point_ids, t0, dataset, selector):
    published = read(raw_errors)
    original = np.asarray(read(raw_data)["data_central"])[point_ids]
    definitions = published["definitions"]
    selected = []
    absolute = {}
    variance = np.zeros(len(point_ids))
    modes = {}
    rows = [published["bins"][int(i)] for i in point_ids]
    for key, definition in definitions.items():
        treatment, kind = definition["treatment"], definition["type"]
        if treatment not in {"ADD", "MULT"} or kind.startswith("THEORY") or kind == "SKIP":
            raise ValueError(f"Unhandled source type {treatment}:{kind} in {dataset}")
        values = np.array([row[key] for row in rows])
        absolute[key] = values
        with_reference = values if treatment == "ADD" else values / original * t0
        if kind == "UNCORR":
            variance += with_reference**2
            continue
        identity = f"{dataset}/{key}" if kind in LOCAL_TYPES else kind
        if identity in modes:
            raise ValueError(f"Repeated correlated source identity within {dataset}: {identity}")
        modes[identity] = with_reference
        if (dataset in selector["inconsistent_datasets"] and treatment in selector["treatment_names"]
                and (kind in selector["names_uncertainties"]
                     or ("SPECIAL" in selector["names_uncertainties"] and kind not in LOCAL_TYPES))):
            selected.append((key, identity))
    return original, definitions, absolute, variance, modes, selected


def joint(parts, scale):
    names = sorted(set().union(*(part[4] for part in parts)))
    mode_blocks = []
    for part in parts:
        modes, selected = part[4], {identity for _, identity in part[5]}
        zeros = np.zeros(len(part[0]))
        mode_blocks.append(np.stack([modes.get(name, zeros) * (scale if name in selected else 1)
                                     for name in names], axis=1))
    mode_matrix = np.concatenate(mode_blocks)
    variance = np.concatenate([part[3] for part in parts])
    return np.diag(variance) + mode_matrix @ mode_matrix.T, mode_matrix, names


def check_export(raw, path, ids, l1, scale):
    original, definitions, absolute, variance, modes, selected = raw
    saved = read(path)
    src_sys = [(key, value) for key, value in definitions.items() if key != "stat"]
    sorted_sys = sorted(enumerate(src_sys, start=1), key=lambda item: item[1][1]["treatment"])
    expected = [(key, f"sys_{i}", desc) for i, (key, desc) in sorted_sys]
    expected.append(("stat", "stat", definitions["stat"]))
    if set(saved["definitions"]) != {new for _, new, _ in expected}:
        raise ValueError("Native filtered uncertainty export changed ADD/MULT ordering")
    selected_keys = {key for key, _ in selected}
    for source, exported, definition in expected:
        got = saved["definitions"][exported]
        for field in ("type", "treatment"):
            if got[field] != definition[field]:
                raise ValueError(f"Uncertainty identity changed: {source} -> {exported}")
        values = absolute[source]
        if definition["treatment"] == "MULT":
            values = values / original * l1
        if source in selected_keys:
            values = values * scale
        np.testing.assert_allclose([saved["bins"][int(i)][exported] for i in ids],
                                   values, rtol=1e-10, atol=5e-13)
