"""Apply a named dataset-to-group scheme using native runcard custom_group."""

import argparse
import json
from pathlib import Path

from reportengine.utils import yaml_safe


def render(card, assignments):
    datasets = card["dataset_inputs"]
    names = [entry["dataset"] for entry in datasets]
    if len(set(names)) != len(names):
        raise ValueError("Each dataset must appear once in dataset_inputs")
    missing = sorted(set(names) - assignments.keys())
    if missing:
        raise ValueError("Missing group assignment for " + ", ".join(missing))
    if any(not isinstance(assignments[name], str) or not assignments[name].strip() for name in names):
        raise ValueError("Group labels must be nonempty strings")
    return {
        **card,
        "metadata_group": "custom_group",
        "dataset_inputs": [{**entry, "custom_group": assignments[entry["dataset"]]} for entry in datasets],
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("schemes", type=Path)
    parser.add_argument("scheme")
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    schemes = json.loads(args.schemes.read_text())
    if args.scheme not in schemes:
        parser.error(f"unknown grouping scheme {args.scheme!r}; choose from {', '.join(schemes)}")
    try:
        card = render(yaml_safe.load(args.source.read_text()), schemes[args.scheme])
        with args.output.open("x") as stream:
            yaml_safe.dump(card, stream)
    except (ValueError, TypeError, KeyError, OSError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
