#!/usr/bin/env bash
set -euo pipefail

root="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
python="${PYTHON:-$root/.venv/bin/python}"
model="${1:-hybrid}"

case "$model" in
    hybrid|roi|improved)
        ;;
    *)
        echo 'Usage: train.sh [hybrid|roi|improved]' >&2
        exit 2
        ;;
esac

cd "$root"
"$root/scripts/build.sh"
"$python" scripts/verify_baselines.py
"$python" scripts/prepare_data.py

export OMP_NUM_THREADS=4 OMP_DYNAMIC=FALSE
case "$model" in
    hybrid)
        "$python" src/train_hybrid.py --threads 4 train --epochs 12 --batch 16
        ;;
    roi)
        "$python" src/train_roi.py train
        ;;
    improved)
        "$python" src/improve.py
        ;;
esac

"$python" scripts/verify_baselines.py
