"""Retain the original example CLI and imports for the analysis scripts."""

from physics_agent.tools.fit_preflight import (
    dataset_args,
    datasets_for,
    main,
    member_seeds,
    record_fit,
    yaml,
)

__all__ = ["dataset_args", "datasets_for", "main", "member_seeds", "record_fit", "yaml"]


if __name__ == "__main__":
    main()
