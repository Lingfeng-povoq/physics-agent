"""Generate the next card with the installed non-interactive native CLI."""

import argparse
from difflib import unified_diff
import json
import math
from pathlib import Path
import random
import sys

from ruamel.yaml import YAML
from validphys.scripts.vp_nextfitruncard import main as next_fit


def changes(left, right, path=()):
    if isinstance(left, dict) and isinstance(right, dict):
        for key in sorted(left.keys() | right.keys()):
            yield from changes(left.get(key), right.get(key), (*path, key))
    elif left != right:
        yield {"path": list(path), "round1": left, "round2": right}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("fit", type=Path, help="prepared, published source fit directory")
    p.add_argument("study", type=Path)
    p.add_argument("output", type=Path)
    args = p.parse_args()
    study = json.loads(args.study.read_text())
    args.output.mkdir(parents=True, exist_ok=False)
    random.seed(study["iteration_rng_seed"])
    sys.argv = ["vp-nextfitruncard", args.fit.name, str(args.output.resolve()), "--no-interactive"]
    next_fit()
    native_cfg = args.output/f"{args.fit.name}_iterated.yaml"
    original = args.fit/"filter.yml"
    yaml = YAML(typ="safe")
    before, after = yaml.load(original), yaml.load(native_cfg)
    delta = list(changes(before, after))
    seed_keys = ("seed", "nnseed", "trvlseed", "mcseed")
    expected = {("datacuts","t0pdfset"), ("fitting","basis")}
    expected.update((key,) for key in seed_keys if key in before)
    expected.update(("fitting", key) for key in seed_keys if key in before["fitting"])
    paths = {tuple(item["path"]) for item in delta}
    assert paths <= expected
    assert {("datacuts","t0pdfset"), ("fitting","basis")} <= paths
    assert after["datacuts"]["t0pdfset"] == args.fit.name
    for old, new in zip(before["fitting"]["basis"], after["fitting"]["basis"], strict=True):
        assert old["fl"] == new["fl"]
        for key in ("smallx","largex"):
            low, high = new[key]
            assert math.isfinite(low) and math.isfinite(high) and low <= high, (new["fl"], key, new[key])
    (args.output/"card-diff.json").write_text(json.dumps({"iteration_rng_seed":study["iteration_rng_seed"],
         "native_action":"vp-nextfitruncard --no-interactive", "changes":delta},indent=2,allow_nan=False)+"\n")
    text = unified_diff(original.read_text().splitlines(keepends=True),
                        native_cfg.read_text().splitlines(keepends=True),
                        fromfile="round1-filter.yml", tofile="round2-native.yml")
    (args.output/"runcard.diff").write_text("".join(text))


if __name__ == "__main__":
    main()
