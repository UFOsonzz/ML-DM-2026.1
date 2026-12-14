"""Recreate the frozen source split and the <=3-head classical subset."""

import gzip
import hashlib
import json
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from improve import prepare


def main():
    data = ROOT / "data/processed"
    if not (data / "dataset.json").exists():
        subprocess.run(
            [
                sys.executable,
                str(ROOT / "src/preprocess.py"),
                "--raw",
                str(ROOT / "data/raw/hello-og-helmet-safety"),
                "--output",
                str(data),
                "--groups",
                str(ROOT / "reports/data_audit/groups.csv"),
                "--inferred-groups",
                "--negatives",
                "4",
            ],
            check=True,
        )
    expected = gzip.decompress((ROOT / "reports/data_audit/dataset.json.gz").read_bytes())
    if (
        hashlib.sha256((data / "dataset.json").read_bytes()).digest()
        != hashlib.sha256(expected).digest()
    ):
        raise ValueError(
            "Processed manifest differs from the retained experiment; use the original dataset export and split"
        )
    subset = ROOT / "data/processed_top3"
    prepare(data, subset)
    expected_subset = json.loads((ROOT / "models/roi/config.json").read_text())["dataset_sha256"]
    if hashlib.sha256((subset / "dataset.json").read_bytes()).hexdigest() != expected_subset:
        raise ValueError("Classical subset manifest differs from the retained experiment")
    print("Prepared original split and classical subset; scene identity remains inferred.")


if __name__ == "__main__":
    main()
