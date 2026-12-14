"""Compare public inference with frozen predictions on two real test images."""

import argparse
import gzip
import json
import os
from pathlib import Path
import subprocess
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]


def read_predictions(name, descriptor="plain"):
    filename = (
        "predictions_test_" + descriptor + ".json.gz"
        if name in ["improved", "hybrid"]
        else "predictions_all_test_plain.json.gz"
    )
    return json.loads(gzip.decompress((ROOT / "reports" / name / filename).read_bytes()))


def verify_hog_scores(processed, output):
    predictions = read_predictions("hybrid", "hog")
    keys = sorted(predictions)
    lines = []
    expected = []
    for i, key in enumerate(keys):
        boxes = predictions[key]
        values = [json.dumps(str(processed / key)), str(len(boxes))]
        values.extend(str(v) for box in boxes for v in box["box"])
        lines.append(" ".join(values))
        expected.extend((i, j, box["helmet_score"]) for j, box in enumerate(boxes))
    manifest = output / "all_hog.rois"
    scores = output / "all_hog.scores"
    manifest.write_text("\n".join(lines) + "\n")
    subprocess.run(
        [
            str(ROOT / "build/release/hybrid_features_cli"),
            "score",
            str(manifest),
            str(ROOT / "models/hybrid/helmet_hog.svm"),
            str(scores),
        ],
        check=True,
        capture_output=True,
        text=True,
    )
    actual = np.loadtxt(scores)
    expected = np.asarray(expected)
    np.testing.assert_array_equal(actual[:, :2], expected[:, :2])
    np.testing.assert_allclose(actual[:, 2], expected[:, 2], rtol=0, atol=1e-5)
    return {
        "frames": len(keys),
        "boxes": len(expected),
        "max_score_error": float(np.max(np.abs(actual[:, 2] - expected[:, 2]))),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw", type=Path, default=ROOT / "data/raw/hello-og-helmet-safety")
    parser.add_argument("--output", type=Path, default=ROOT / "artifacts/runtime_verification")
    parser.add_argument("--all-hog-scores", action="store_true")
    parser.add_argument("--processed", type=Path, default=ROOT / "data/processed")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    records = json.loads(
        gzip.decompress((ROOT / "reports/data_audit/dataset.json.gz").read_bytes())
    )
    by_image = {r["image"]: r for r in records}
    predictions = {
        name: read_predictions(name, "hog" if name == "hybrid" else "plain")
        for name in ["improved", "roi", "hybrid"]
    }
    joint = set.intersection(*(set(p) for p in predictions.values()))
    crowded = next(
        k
        for k in sorted(joint)
        if len(predictions["hybrid"][k]) > 3 and all(predictions[n][k] for n in ["improved", "roi"])
    )
    empty = next(k for k in sorted(joint) if not predictions["hybrid"][k])
    rows = []
    env = {**os.environ, "OMP_NUM_THREADS": "4", "OMP_DYNAMIC": "FALSE"}
    for key in [crowded, empty]:
        source = args.raw / by_image[key]["source"]
        for name in ["improved", "roi", "hybrid"]:
            output = args.output / (Path(key).stem + "_" + name + ".png")
            command = [
                sys.executable,
                str(ROOT / "src/pipeline.py"),
                "--threads",
                "4",
                "predict",
                str(source),
                "--models",
                str(ROOT / "models" / name),
                "--output",
                str(output),
            ]
            expected = predictions[name][key]
            subprocess.run(command, env=env, check=True, capture_output=True, text=True)
            actual = json.loads(output.with_suffix(".json").read_text())["detections"]
            if len(actual) != len(expected):
                raise ValueError(
                    f"{name}: box count differs for {key}: {len(actual)} != {len(expected)}"
                )
            for a, b in zip(actual, expected):
                if a["label"] != b["label"] or not np.allclose(
                    a["box"], b["box"], atol=0.02, rtol=0
                ):
                    raise ValueError(f"{name}: geometry/labels differ for {key}")
                if not np.allclose(
                    [a["head_score"], a["helmet_score"]],
                    [b["head_score"], b["helmet_score"]],
                    atol=0.002,
                    rtol=0,
                ):
                    raise ValueError(f"{name}: scores differ for {key}")
            row = {
                "image": key,
                "model": name,
                "boxes": len(actual),
                "matches_frozen_predictions": True,
            }
            rows.append(row)
            print(json.dumps(row), flush=True)
    result = {
        "runs": rows,
        "box_tolerance_pixels": 0.02,
        "score_tolerance": 0.002,
        "scope": "Public commands, local frozen weights, CPU; two previously evaluated test images. No training or quality improvement claim.",
    }
    if args.all_hog_scores:
        result["all_hog_scores"] = verify_hog_scores(args.processed, args.output)
        print(json.dumps(result["all_hog_scores"]), flush=True)
    (args.output / "verification.json").write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    main()
