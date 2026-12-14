#!/usr/bin/env bash
set -euo pipefail
root="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$root"
mapfile -t sources < <(rg --files include src tests -g '*.hpp' -g '*.tpp' -g '*.cpp')
clang-format -i "${sources[@]}"
uv tool run --from ruff==0.17.7 ruff format src scripts tests
