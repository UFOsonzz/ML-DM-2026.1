#!/usr/bin/env bash
set -euo pipefail
root="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
python="${PYTHON:-$root/.venv/bin/python}"
"$root/scripts/build.sh"
ctest --test-dir "$root/build/release" --output-on-failure
export OMP_NUM_THREADS=4 OMP_DYNAMIC=FALSE
export HELMET_ENHANCED_BINARY="$root/build/release/enhanced_cli"
export HELMET_HYBRID_BINARY="$root/build/release/hybrid_features_cli"
"$python" -m unittest discover -s "$root/tests" -p 'test_*.py' -v
if "$python" -c 'import importlib.util as u; raise SystemExit(not (u.find_spec("torch") and u.find_spec("torchvision")))' 2>/dev/null; then
  "$python" -m unittest discover -s "$root/tests/hybrid" -p 'test_*.py' -v
else
  echo 'Optional hybrid tests require requirements-hybrid.txt.'
fi
"$python" "$root/scripts/verify_baselines.py" --metrics
