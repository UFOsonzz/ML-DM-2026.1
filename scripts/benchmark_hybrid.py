"""Warm-model, end-to-end per-image hybrid latency with explicit startup timing."""

import json
from pathlib import Path
import statistics
import sys
import time
from PIL import Image
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
import train_hybrid as hy


def main():
    records = sorted(
        (r for r in json.loads((hy.DATA / "dataset.json").read_text()) if r["split"] == "val"),
        key=lambda r: r["image"],
    )[:3]
    # Include the exact three frames from the previous CPU benchmark.
    old = json.loads((ROOT / "reports/hybrid/benchmark.json").read_text())
    keys = list(dict.fromkeys(r["image"] for r in old["runs"]))
    by_image = {r["image"]: r for r in json.loads((hy.DATA / "dataset.json").read_text())}
    records = [by_image[k] for k in keys]
    config = json.loads((hy.MODELS / "config.json").read_text())
    start = time.monotonic()
    model = hy.load_model()
    load_seconds = time.monotonic() - start
    rows = []
    for threads in [1, 4]:
        hy.setup(threads)
        for r in records:

            def run():
                with Image.open(hy.RAW / r["source"]) as image:
                    im = image.convert("RGB")
                return hy.infer_image(model, im, config)

            run()
            times = []
            for _ in range(5):
                start = time.monotonic()
                run()
                times.append((time.monotonic() - start) * 1000)
            row = {
                "image": r["image"],
                "threads": threads,
                "median_ms": statistics.median(times),
                "times_ms": times,
            }
            print(json.dumps(row), flush=True)
            rows.append(row)
    cpu = next(
        line.split(":", 1)[1].strip()
        for line in Path("/proc/cpuinfo").read_text().splitlines()
        if line.startswith("model name")
    )
    hy.dump(
        ROOT / "artifacts/benchmark_hybrid.json",
        {
            "cpu": cpu,
            "device": "cpu",
            "model_load_seconds_excluding_imports": load_seconds,
            "torch": torch.__version__,
            "runs": rows,
            "mean_of_image_medians_ms": {
                str(t): statistics.mean(r["median_ms"] for r in rows if r["threads"] == t)
                for t in [1, 4]
            },
            "scope": "Same three validation images as the retained hybrid benchmark; warm model, one warmup and five runs each. Includes JPEG decoding, Pillow letterbox, neural decode/NMS, temporary PGM write, C++ process startup and pure spatial HOG/SVM. Excludes rendering and Python imports. Historical latency also included unused RGB/HSV/LBP work; kept unchanged and not treated as the timing of this streamlined runtime. Not sustained FPS.",
        },
    )


if __name__ == "__main__":
    main()
