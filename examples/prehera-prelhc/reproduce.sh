#!/usr/bin/env bash
# Recompute with an already installed scientific environment and the public fit grids.
set -euo pipefail
if [[ $# -lt 3 || $# -gt 4 || ( $# -eq 4 && $4 != --short ) ]]; then
    echo "Usage: $0 LHAPDF_ROOT PRIOR_4_6A_OR_PACKED_INPUTS NEW_OUTPUT [--short]" >&2
    exit 2
fi
here=$(cd -- "$(dirname -- "$0")" && pwd)
repo=$(realpath "$here/../..")
pdfs=$(realpath "$1")
prior=$(realpath "$2")
out=$(realpath -m "$3")
mkdir "$out"
mkdir "$out/logs"
export PYTHONPATH="$repo/src" PYTHONDONTWRITEBYTECODE=1 PYTHONNOUSERSITE=1
export LHAPDF_DATA_PATH="$pdfs" MPLBACKEND=Agg MPLCONFIGDIR="$out/mpl"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
export RAYON_NUM_THREADS=1 BLIS_NUM_THREADS=1 TF_NUM_INTRAOP_THREADS=1 TF_NUM_INTEROP_THREADS=1
(
    cd "$prior"
    test -f SHA256SUMS
    checksum_pattern='(inputs/(training-membership.json|run-bounded-worker.py)|results/(checks.json|native/native.npz))$'
    manifest=$(awk -v pattern="$checksum_pattern" '$0 ~ pattern' SHA256SUMS)
    test "$(wc -l <<< "$manifest")" -eq 4
    sha256sum -c <<< "$manifest"
) > "$out/logs/prior-inputs.log"
python -c 'import lhapdf, physics_agent; print(lhapdf.version(), physics_agent.__file__, sep="\n")' > "$out/logs/imports.log"
run() {
    local stage=$1
    shift
    python "$prior/inputs/run-bounded-worker.py" --rss-kib 2097152 --as-kib 4194304 \
        --log "$out/logs/$stage.log" --result "$out/logs/$stage.resources.json" -- "$@"
}
scope=()
if [[ $# -eq 4 ]]; then
    scope=(--short)
fi
run calculate python "$here/calculate.py" "$here/study.json" "$prior/inputs/training-membership.json" "$pdfs" "$out/calculation" "${scope[@]}"
run analyze python "$here/analyze.py" "$here/study.json" "$out/calculation" "$prior" "$out/tables"
run plot python "$here/plot.py" "$here/study.json" "$out/tables" "$out/figures"
printf 'Study outputs: %s\n' "$out"
