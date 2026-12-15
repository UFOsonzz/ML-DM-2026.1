#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")"
mkdir -p build
for pass in 1 2 3; do
    xelatex -interaction=nonstopmode -halt-on-error -output-directory=build main.tex > build/console.log
done
cp build/main.pdf report.pdf
if command -v pdfinfo >/dev/null 2>&1; then
    pdfinfo report.pdf | sed -n '1,18p'
fi
