#!/usr/bin/env bash
set -euo pipefail
root="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
cmake -S "$root" -B "$root/build/release" -DCMAKE_BUILD_TYPE=Release \
  -DHELMET_NATIVE=ON -DHELMET_FAST_ANGLE=ON -DHELMET_OPENMP=ON
cmake --build "$root/build/release" -j "${BUILD_JOBS:-2}"
