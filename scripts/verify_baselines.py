"""Verify immutable model/result hashes, optionally recompute frozen metrics."""

import argparse
import gzip
import hashlib
import json
import math
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]


def check_values(actual, expected, path="metrics"):
    if isinstance(expected, dict):
        for key, value in expected.items():
            check_values(actual[key], value, path + "." + key)
    elif isinstance(expected, (int, float)):
        if not math.isclose(float(actual), float(expected), rel_tol=1e-8, abs_tol=1e-9):
            raise ValueError("Frozen metric mismatch: " + path)
    elif actual != expected:
        raise ValueError("Frozen metric mismatch: " + path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--metrics", action="store_true")
    args = parser.parse_args()
    hashes = json.loads((ROOT / "models/SHA256.json").read_text())
    for name, expected in hashes.items():
        path = (ROOT / name).resolve()
        if (
            not path.is_relative_to(ROOT)
            or hashlib.sha256(path.read_bytes()).hexdigest() != expected
        ):
            raise ValueError("Frozen baseline changed: " + name)
    print("Frozen hashes verified:", len(hashes))
    if not args.metrics:
        return
    sys.path.insert(0, str(ROOT / "src"))
    from pipeline import evaluate

    records = json.loads(
        gzip.decompress((ROOT / "reports/data_audit/dataset.json.gz").read_bytes())
    )
    test = [r for r in records if r["split"] == "test"]
    bounded = [r for r in test if len(r["objects"]) <= 3]
    jobs = [("improved", "plain"), ("roi", "plain"), ("hybrid", "hog")]
    count = 0
    for name, descriptor in jobs:
        folder = ROOT / "reports" / name
        suffix = "_" + descriptor if name == "hybrid" else ""
        for scope, rows in [("test", bounded), ("all_test", test)]:
            prediction = folder / (
                "predictions_"
                + ("test" if name == "hybrid" else scope)
                + "_"
                + descriptor
                + ".json.gz"
            )
            if not prediction.exists():
                if name == "improved" and scope == "all_test":
                    continue
                raise FileNotFoundError(prediction)
            pred = json.loads(gzip.decompress(prediction.read_bytes()))
            keys = {r["image"] for r in rows}
            pred = {k: v for k, v in pred.items() if k in keys}
            if set(pred) != keys:
                raise ValueError("Prediction scope differs: " + str(prediction))
            expected = json.loads((folder / ("metrics_" + scope + suffix + ".json")).read_text())
            check_values(evaluate(rows, pred), expected)
            count += 1
    print("Frozen metric scopes recomputed:", count, "(no raw dataset or neural dependency needed)")


if __name__ == "__main__":
    main()
