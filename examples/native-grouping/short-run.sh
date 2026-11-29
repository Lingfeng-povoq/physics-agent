#!/usr/bin/env bash
# Replay the 4.8 native reports and one archived TSR member, serially.
set -euo pipefail
if [[ $# -ne 3 ]]; then
    echo "Usage: $0 EVIDENCE_ROOT LHAPDF_ROOT NEW_OUTPUT" >&2
    exit 2
fi
here=$(cd -- "$(dirname -- "$0")" && pwd)
repo=$(realpath "$here/../..")
evidence=$(realpath "$1")
pdfs=$(realpath "$2")
output=$(realpath -m "$3")
mkdir -- "$output"
mkdir -- "$output/share" "$output/share/results" "$output/reports" "$output/logs"
ln -s -- "$evidence/inputs/theories" "$output/share/theories"

export PYTHONPATH="$repo/src" PYTHONDONTWRITEBYTECODE=1 PYTHONNOUSERSITE=1
export LHAPDF_DATA_PATH="$pdfs" NNPDF_PROFILE_PATH="$output/share/profile.json"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 RAYON_NUM_THREADS=1 BLIS_NUM_THREADS=1
export TF_NUM_INTRAOP_THREADS=1 TF_NUM_INTEROP_THREADS=1 CUDA_VISIBLE_DEVICES=-1 MALLOC_ARENA_MAX=2
export KERAS_BACKEND=tensorflow MPLBACKEND=Agg MPLCONFIGDIR="$output/mpl"

python - "$output" "$evidence" "$pdfs" <<'PY' > "$output/logs/inputs.log"
import json
from pathlib import Path
import sys

import nnpdf_data
import physics_agent
from physics_agent.state.records import sha256

output, evidence, pdfs = map(Path, sys.argv[1:])
share = output / "share"
(share / "profile.json").write_text(json.dumps({"nnpdf_share": str(share)}))
inputs = evidence / "inputs"
root = Path(nnpdf_data.__file__).parent
files = {
    root / relative: expected
    for relative, expected in json.loads((inputs / "commondata-sha256.json").read_text()).items()
}
for row in json.loads((inputs / "fk-files.json").read_text()):
    files[inputs / "theories" / row["path"]] = row["sha256"]
files[root / "theory_cards/41100010.yaml"] = sha256(inputs / "41100010.yaml")
name = "NNPDF40_nlo_pch_as_01180"
wanted = {f"{name}/{name}.info", f"{name}/{name}_0000.dat"}
for row in (inputs / "reference-pdf-files.sha256").read_text().splitlines():
    expected, relative = row.split(maxsplit=1)
    if relative in wanted:
        files[pdfs / relative] = expected
        wanted.remove(relative)
if wanted:
    raise ValueError(f"Missing LHAPDF member identity in manifest: {wanted}")
for path, expected in files.items():
    actual = sha256(path)
    if actual != expected:
        raise ValueError(f"Input differs from the archived hash: {path}")
    print(actual, path)
print("project import", physics_agent.__file__)
print("NNPDF data import", nnpdf_data.__file__)
PY

bounded() {
    local stage=$1
    shift
    python "$evidence/inputs/run-bounded-worker.py" --rss-kib 2097152 --as-kib 4194304 \
        --log "$output/logs/$stage.log" --result "$output/logs/$stage.resources.json" -- "$@"
}

python "$here/render-card.py" "$here/report.yml" "$here/schemes.json" target "$output/target.yml"
python "$here/render-card.py" "$here/alternate.yml" "$here/schemes.json" observable "$output/observable.yml"
provider=physics_agent.tools.native_grouping
bounded experiment validphys "$here/report.yml" --no-net -o "$output/reports/experiment" -x "$provider"
bounded target validphys "$output/target.yml" --no-net -o "$output/reports/target" -x "$provider"
bounded observable validphys "$output/observable.yml" --no-net -o "$output/reports/observable" -x "$provider"
bounded verify python "$here/verify-reports.py" "$output/reports" \
    "$evidence/results/networks/inputs.npz" "$evidence/results/publication/publication.npz" "$output/validation"
bounded restore python "$repo/examples/polarized-fitting/replay-member.py" "$evidence" "$output/tsr-replay" --replica 1
printf 'Reports and validation: %s\n' "$output"
