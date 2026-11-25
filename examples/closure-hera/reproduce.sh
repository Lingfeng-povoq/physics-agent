#!/usr/bin/env bash
# The input bundle includes the pinned Level-0 point axis and covariance.
set -euo pipefail
if (($# != 7)); then
    echo "Usage: bash reproduce.sh NEW_OUTPUT PDF_AGENT_REPO NNPDF_ENV THEORIES EKOS LAW_PDFSETS INPUT_BUNDLE"
    exit 2
fi
out=$(realpath -m -- "$1")
repo=$(realpath -- "$2")
venv=$(realpath -- "$3")
theories=$(realpath -- "$4")
ekos=$(realpath -- "$5")
law=$(realpath -- "$6")
inputs=$(realpath -- "$7")
( cd "$inputs" && sha256sum -c frozen.sha256 )
printf '%s  %s\n' 0218b17cdcd9089eea389ab0c3eef436a9cfac007a135da6af6323761d909944 \
    "$ekos/eko_40000001.tar" | sha256sum -c
test -d "$theories/theory_40000001"
test -f "$law/NNPDF40_nlo_as_01180/NNPDF40_nlo_as_01180.info"
mkdir -- "$out"
mkdir -- "$out/share" "$out/share/results" "$out/results"
ln -s "$inputs" "$out/inputs"
export PATH="$venv/bin:$PATH" PYTHONPATH="$repo/src"
export NNPDF_PROFILE_PATH="$out/profile.yml" LHAPDF_DATA_PATH="$law"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
export TF_NUM_INTRAOP_THREADS=1 TF_NUM_INTEROP_THREADS=1 KERAS_BACKEND=tensorflow
export MPLBACKEND=Agg PYTHONNOUSERSITE=1 MALLOC_ARENA_MAX=2 CUDA_VISIBLE_DEVICES=-1
export MPLCONFIGDIR="$out/mplconfig"
python - "$NNPDF_PROFILE_PATH" "$out/share" "$theories" "$ekos" <<'PY'
from pathlib import Path
import json, sys
profile, shared, theories, ekos = sys.argv[1:]
Path(profile).write_text(json.dumps(
    {"nnpdf_share": shared, "theories_path": theories, "ekos_path": ekos}, indent=2)+"\n")
PY
runner="$repo/examples/run-native-fit.py"
worker="$inputs/run-bounded-worker.py"
analysis="$repo/examples/analyse-noisy-closure.py"
for level in 1 2; do
    native="hera_level$level"
    python "$runner" "$out/level$level" prepare --worker "$worker" --name "$native" \
        --runcard "$inputs/$native.yml"
    ln -s "$out/level$level/$native" "$out/share/results/$native"
done
python "$worker" --rss-kib 2097152 --as-kib 4194304 --log "$out/prepare.log" \
    --result "$out/prepare.resources.json" -- python "$repo/examples/prepare-noisy-closure.py" \
    "$out/level1/hera_level1" "$out/level2/hera_level2" "$inputs" "$inputs/level2.json" \
    "$out/results/pretrain"
for level in 1 2; do
    run="$out/level$level"
    study="$out/inputs/level$level.json"
    mapfile -t replicas < <(python -c 'import json,sys; print(*json.load(open(sys.argv[1]))["replicas"], sep="\n")' "$study")
    args=( "$run" --worker "$worker" )
    for replica in "${replicas[@]}"; do
        code=0
        python "$runner" "${args[@]}" train --replica "$replica" || code=$?
        printf 'level=%d member=%d launch_exit=%d\n' "$level" "$replica" "$code"
    done
    actual="$run/evolution-members.json"
    python - "$study" "$run" "$actual" <<'PY'
from pathlib import Path
import json, sys
plan, run, out = map(Path, sys.argv[1:])
study = json.loads(plan.read_text())
successful = [replica for replica in study["replicas"] if
              json.loads((run / f"train-{replica}.json").read_text())["status"] == "completed"]
with out.open("x") as destination:
    json.dump({**study, "replicas": successful}, destination, indent=2)
PY
    python "$runner" "${args[@]}" evolve --study "$actual"
    python "$runner" "${args[@]}" postfit --study "$actual"
    python "$runner" "${args[@]}" analyse --study "$study" --analysis "$analysis"
done
python "$repo/examples/verify-noisy-closure.py" "$inputs" "$out/results/pretrain" \
    "$out/level1/analysis" "$out/level2/analysis"
