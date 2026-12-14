"""Refresh the three retained benchmark rows from frozen metrics."""

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def main():
    models = [
        ("improved", "Sliding Window + HOG/SVM", "", "3"),
        ("roi", "ROI + HOG/SVM", "", "3"),
        ("hybrid", "Hybrid + pure HOG/SVM", "_hog", "unlimited"),
    ]
    lines = [
        "# Retained benchmarks",
        "",
        "Same 688 test images and 897 heads; previously inspected test, exploratory comparison.",
        "",
        "| Configuration | Max boxes | Head precision | Head recall | Head F1 | mAP50 | mAP50:95 |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for folder, name, suffix, cap in models:
        path = ROOT / "reports" / folder / ("metrics_test" + suffix + ".json")
        metric = json.loads(path.read_text())
        head = metric["head"]
        values = [
            head["precision"],
            head["recall"],
            head["f1"],
            metric["map50"],
            metric["map50_95"],
        ]
        lines.append(f"| {name} | {cap} | " + " | ".join(f"{v:.2%}" for v in values) + " |")
    lines += [
        "",
        "Classical training uses the <=3-head subset (4,708 images; ROI samples 1,600). "
        "Hybrid head training uses all 5,924 images and ImageNet pretraining. "
        "The HOG classifier remains frozen; training scopes and output caps differ.",
        "",
        "No models were retrained during cleanup. Original PDFs and latency JSON files are "
        "historical benchmark evidence; use README.md for current commands. "
        "No-helmet AP and localization remain weak.",
        "",
    ]
    (ROOT / "reports/benchmark.md").write_text("\n".join(lines))
    print("Saved reports/benchmark.md")


if __name__ == "__main__":
    main()
