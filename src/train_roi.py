"""ROI-first experiment. All selection uses validation; final test is exploratory."""

import argparse
from collections import Counter
import hashlib
import json
import os
from pathlib import Path
import shutil
import time
import numpy as np
from PIL import Image
from improve import dump, sampled
from pipeline import evaluate, ap_metrics, invoke
from preprocess import overlap
from svm_training import fit, merge_negative

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "artifacts/roi"
DATA = ROOT / "data/processed_top3"
CLI = ROOT / "build/release/roi_cli"
BIN = CLI.parent / "helmet_cli"


def digest(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def manifest(records, path):
    rows = []
    for r in records:
        ppm = ROOT / "data/roi_rgb" / Path(r["image"]).with_suffix(".ppm")
        if not ppm.exists():
            ppm.parent.mkdir(parents=True, exist_ok=True)
            with Image.open(ROOT / "data/raw/hello-og-helmet-safety" / r["source"]) as im:
                w, h = im.size
                scale = min(1, 320 / max(w, h))
                im.convert("RGB").resize(
                    (round(w * scale), round(h * scale)), Image.Resampling.BILINEAR
                ).save(ppm)
        row = [json.dumps(str(DATA / r["image"])), json.dumps(str(ppm)), str(len(r["objects"]))]
        row.extend(str(v) for o in r["objects"] for v in [*o["box"], o["label"]])
        rows.append(" ".join(row) + "\n")
    path.write_text("".join(rows))


def cached(command, manifest_path, output, *models):
    identity = hashlib.sha256(
        (
            "".join(digest(p) for p in [CLI, manifest_path, *[m for m in models if str(m) != "-"]])
            + command
        ).encode()
    ).hexdigest()
    receipt = output.with_suffix(output.suffix + ".receipt.json")
    if (
        output.exists()
        and receipt.exists()
        and json.loads(receipt.read_text())["identity"] == identity
    ):
        return json.loads(receipt.read_text())["statistics"]
    start = time.monotonic()
    print(command, manifest_path.name, flush=True)
    tmp = output.with_suffix(".tmp")
    result = invoke(CLI, command, manifest_path, tmp, *models)
    tmp.replace(output)
    stats = {
        "seconds": time.monotonic() - start,
        "result": json.loads(result) if result.strip() else None,
    }
    dump(receipt, {"identity": identity, "statistics": stats})
    print(stats, flush=True)
    return stats


def ranked(records, tsv):
    # C++ emits contiguous frame groups; keep only one frame's raw proposals in RAM.
    predictions = {r["image"]: [] for r in records}
    counts = []
    coverage50 = coverage75 = total = 0
    by_size = {k: [0, 0] for k in ["small_lt32", "medium_32_96", "large_ge96"]}
    current = -1
    rows = []
    seen = set()

    def flush(index, ds):
        nonlocal coverage50, coverage75, total
        r = records[index]
        seen.add(index)
        counts.append(len(ds))
        for o in r["objects"]:
            best = max((overlap(d["box"], o["box"]) for d in ds), default=0)
            coverage50 += best >= 0.5
            coverage75 += best >= 0.75
            total += 1
            size = max(o["box"][2:])
            name = "small_lt32" if size < 32 else "medium_32_96" if size < 96 else "large_ge96"
            by_size[name][0] += best >= 0.5
            by_size[name][1] += 1
        # Stable sort preserves C++ tie behavior and proposal order.
        kept = []
        for d in sorted(ds, key=lambda d: -d["head_score"]):
            if all(overlap(d["box"], k["box"]) <= 0.3 for k in kept):
                kept.append(d)
            if len(kept) == 3:
                break
        predictions[r["image"]] = kept

    with tsv.open() as f:
        for line in f:
            v = list(map(float, line.split()))
            index = int(v[0])
            if index != current:
                if current >= 0:
                    flush(current, rows)
                rows = []
                current = index
            rows.append(
                {
                    "box": v[1:5],
                    "head_score": float(np.float32(v[5])),
                    "helmet_score": float(np.float32(v[6])),
                    "label": int(v[7]),
                }
            )
    if current >= 0:
        flush(current, rows)
    for index in range(len(records)):
        if index not in seen:
            flush(index, [])
    return predictions, {
        "gt": total,
        "gt_covered_iou50": coverage50,
        "gt_covered_iou75": coverage75,
        "recall_iou50": coverage50 / max(1, total),
        "recall_iou75": coverage75 / max(1, total),
        "proposal_mean": sum(counts) / max(1, len(records)),
        "proposal_median": float(np.median(counts)) if counts else 0,
        "proposal_max": max(counts, default=0),
        "by_size_hits_total": by_size,
        "definition": "Per-GT geometric coverage before SVM; not one-to-one detection recall",
    }


def filtered(raw, threshold):
    threshold = float(np.float32(threshold))
    return {
        k: [d for d in ds if float(np.float32(d["head_score"])) >= threshold]
        for k, ds in raw.items()
    }


def choose(records, raw):
    scores = [d["head_score"] for ds in raw.values() for d in ds]
    thresholds = sorted(
        set(
            np.quantile(scores, np.linspace(0, 1, 151)).tolist()
            + [-2.0, -1.0, 0.0, 1.0, 2.0, max(scores, default=0) + 0.001]
        )
    )
    curve = [
        {"threshold": float(np.float32(t)), **ap_metrics(records, filtered(raw, t))}
        for t in thresholds
    ]
    return curve, max(curve, key=lambda r: (r["f1"], r["precision"]))


def fit_roi(cache, model, cost):
    return fit(cache, model, cost, BIN)


def train():
    OUT.mkdir(parents=True, exist_ok=True)
    os.environ.update(OMP_NUM_THREADS="4", OMP_DYNAMIC="FALSE")
    all_records = json.loads((ROOT / "data/processed/dataset.json").read_text())
    bounded = json.loads((DATA / "dataset.json").read_text())
    train_records = sampled([r for r in bounded if r["split"] == "train"], 1600)
    mining = sampled(train_records, 640, 43)
    val = [r for r in bounded if r["split"] == "val"]
    subset = sampled(val, 128)
    test = [r for r in all_records if r["split"] == "test"]
    log = []
    protocol = {
        "architecture": "RGB graph segmentation + adjacent region merging -> ROI crop HOG -> Head/background SVM -> Helmet SVM -> NMS -> at most 3 boxes",
        "sliding_window": False,
        "proposal_variant": "Compact Selective Search-inspired: 3 segmentation k values; color, size, fill merge similarities; no texture similarity; raw region, 20% padding, tall-region top crops",
        "proposal_side": 320,
        "k": [40, 120, 300],
        "min_component_pixels": 20,
        "training_frames": len(train_records),
        "training_frame_ids": [r["image"] for r in train_records],
        "mining_frames": len(mining),
        "selection_subset": len(subset),
        "full_validation_frames": len(val),
        "positive_iou_min": 0.5,
        "negative_iou_max_exclusive": 0.2,
        "positive_gt_fallback": True,
        "partial_head_negatives": True,
        "negative_per_image": 24,
        "mined_negative_per_image": 32,
        "positive_roi_per_image": 12,
        "costs": [0.001, 0.01, 0.1],
        "max_detections": 3,
        "no_detection_allowed": True,
        "helmet_classifier": "Frozen models/improved/helmet_plain.svm",
        "test_policy": "No test-driven tuning. Previously seen test, exploratory comparison. Same 688-frame scope and secondary original 847-frame scope.",
        "scene_split_verified": False,
        "dataset_sha256": digest(DATA / "dataset.json"),
        "baseline_snapshot": "models/SHA256.json",
        "training_sampling": "1600 group-balanced train frames, seed42, bounded for CPU/RAM; not all4708trainframes",
    }
    dump(OUT / "protocol.json", protocol)
    for name, rs in [
        ("train", train_records),
        ("mining", mining),
        ("selection", subset),
        ("val", val),
        ("test", test),
    ]:
        manifest(rs, OUT / f"{name}.frames")
    helmet = OUT / "helmet_plain.svm"
    if not helmet.exists():
        shutil.copy2(ROOT / "models/improved/helmet_plain.svm", helmet)
    stats = cached("extract", OUT / "train.frames", OUT / "train.hog", "-")
    log.append({"stage": "extract", "statistics": stats})
    dump(OUT / "training_log.json", log)
    candidates = []
    for i, c in enumerate(protocol["costs"]):
        model = OUT / f"head_candidate{i}.svm"
        fitting = fit_roi(OUT / "train.hog", model, c)
        cached("score", OUT / "selection.frames", OUT / f"selection{i}.tsv", model, helmet)
        raw, coverage = ranked(subset, OUT / f"selection{i}.tsv")
        curve, best = choose(subset, raw)
        dump(OUT / f"selection{i}_curve.json", curve)
        log.append(
            {"stage": "initial", "c": c, "fit": fitting, "validation": best, "coverage": coverage}
        )
        dump(OUT / "training_log.json", log)
        candidates.append((best["f1"], model, c))
        print("CANDIDATE", model.name, best, flush=True)
    _, initial, c = max(candidates, key=lambda x: x[0])
    cached("extract", OUT / "mining.frames", OUT / "mined.hog", initial)
    merge_key = digest(OUT / "train.hog") + digest(OUT / "mined.hog")
    merge_receipt = OUT / "augmented.receipt.json"
    if (
        not (OUT / "augmented.hog").exists()
        or not merge_receipt.exists()
        or json.loads(merge_receipt.read_text()).get("identity") != merge_key
    ):
        merge_negative(OUT / "train.hog", OUT / "mined.hog", OUT / "augmented.hog")
        dump(merge_receipt, {"identity": merge_key})
    mined = OUT / "head_mined.svm"
    fitting = fit_roi(OUT / "augmented.hog", mined, c)
    cached("score", OUT / "selection.frames", OUT / "selection_mined.tsv", mined, helmet)
    raw, coverage = ranked(subset, OUT / "selection_mined.tsv")
    curve, best = choose(subset, raw)
    dump(OUT / "selection_mined_curve.json", curve)
    candidates.append((best["f1"], mined, c))
    log.append({"stage": "mined", "c": c, "fit": fitting, "validation": best})
    dump(OUT / "training_log.json", log)
    _, winner, c = max(candidates, key=lambda x: x[0])
    head = OUT / "head.svm"
    shutil.copy2(winner, head)
    cached("score", OUT / "val.frames", OUT / "val.tsv", head, helmet)
    raw, coverage = ranked(val, OUT / "val.tsv")
    curve, best = choose(val, raw)
    dump(OUT / "validation_curve.json", curve)
    dump(OUT / "coverage_val.json", coverage)
    config = {
        "schema": 4,
        "roi": True,
        "proposal_side": 320,
        "max_detections": 3,
        "nms_iou": 0.3,
        "unknown_margin": 0.15,
        "modes": {"plain": {"head_threshold": best["threshold"]}},
        "head_c": c,
        "head_candidate": winner.name,
        "validation_head_f1": best["f1"],
        "scene_split_verified": False,
        "binary_sha256": digest(CLI),
        "dataset_sha256": digest(DATA / "dataset.json"),
    }
    dump(OUT / "config.json", config)
    dump(OUT / "metrics_val.json", evaluate(val, filtered(raw, best["threshold"])))
    print("FROZEN", config, flush=True)
    cached("score", OUT / "test.frames", OUT / "test.tsv", head, helmet)
    raw, coverage = ranked(test, OUT / "test.tsv")
    dump(OUT / "coverage_all_test.json", coverage)
    pred = filtered(raw, best["threshold"])
    bounded_test = [r for r in bounded if r["split"] == "test"]
    keys = {r["image"] for r in bounded_test}
    bounded_pred = {k: ds for k, ds in pred.items() if k in keys}
    dump(OUT / "predictions_all_test_plain.json", pred)
    dump(OUT / "predictions_test_plain.json", bounded_pred)
    metrics = evaluate(bounded_test, bounded_pred)
    all_metrics = evaluate(test, pred)
    dump(OUT / "metrics_test.json", metrics)
    dump(OUT / "metrics_all_test.json", all_metrics)
    old_all = json.loads((ROOT / "reports/improved/metrics_all_test.json").read_text())
    dump(OUT / "comparison_all_test.json", {"improved": old_all, "roi": all_metrics})
    dump(
        OUT / "comparison.json",
        {
            "improved": json.loads((ROOT / "reports/improved/metrics_test.json").read_text()),
            "roi": metrics,
            "box_histogram": dict(Counter(map(len, bounded_pred.values()))),
        },
    )
    print("COMPLETE", json.dumps(metrics), flush=True)


def predict(args):
    from PIL import ImageDraw
    import tempfile

    config = json.loads((args.models / "config.json").read_text())
    im = Image.open(args.image).convert("RGB")
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        gray = tmp / "input.pgm"
        ppm = tmp / "input.ppm"
        im.convert("L").save(gray)
        scale = min(1, config["proposal_side"] / max(im.size))
        im.resize(tuple(round(v * scale) for v in im.size), Image.Resampling.BILINEAR).save(ppm)
        result = invoke(
            args.binary,
            "detect",
            gray,
            ppm,
            args.models / "head.svm",
            args.models / "helmet_plain.svm",
            config["modes"]["plain"]["head_threshold"],
        )
    detections = []
    draw = ImageDraw.Draw(im)
    for line in result.splitlines():
        v = list(map(float, line.split()))
        x, y, w, h = v[:4]
        label = int(v[6])
        detections.append({"box": v[:4], "head_score": v[4], "helmet_score": v[5], "label": label})
        draw.rectangle(
            [x, y, x + w, y + h], outline={1: "lime", -1: "red", 0: "yellow"}[label], width=2
        )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    im.save(args.output)
    dump(
        args.output.with_suffix(".json"),
        {"rider_context_verified": False, "detections": detections},
    )
    print("Saved", args.output)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    sub = p.add_subparsers(dest="command", required=True)
    sub.add_parser("train")
    q = sub.add_parser("predict")
    q.add_argument("--image", type=Path, required=True)
    q.add_argument("--output", type=Path, required=True)
    q.add_argument("--models", type=Path, default=ROOT / "models/roi")
    q.add_argument("--binary", type=Path, default=CLI)
    args = p.parse_args()
    train() if args.command == "train" else predict(args)
