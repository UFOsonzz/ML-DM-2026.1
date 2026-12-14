"""Bounded-head experiment: geometry-aware HOG, iterative mining, validation detection selection."""

import argparse
from collections import Counter, defaultdict
import hashlib
import json
import os
from pathlib import Path
import random
import shutil
import numpy as np
from PIL import Image
import pipeline
from preprocess import save_crop

ROOT = Path(__file__).resolve().parents[1]


def dump(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, indent=2))
    tmp.replace(path)


def sampled(records, count, seed=42):
    rng = random.Random(seed)
    groups = defaultdict(list)
    for r in sorted(records, key=lambda r: r["image"]):
        groups[r["group"]].append(r)
    keys = sorted(groups)
    rng.shuffle(keys)
    for batch in groups.values():
        rng.shuffle(batch)
    out = []
    while len(out) < min(count, len(records)):
        for k in keys:
            if groups[k] and len(out) < count:
                out.append(groups[k].pop())
    return out


def background(box, objects):
    x, y, w, h = box
    for o in objects:
        a, b, c, d = o["box"]
        intersection = max(0, min(x + w, a + c) - max(x, a)) * max(0, min(y + h, b + d) - max(y, b))
        # Reject partial-head crops too, even when their full-box IoU is small.
        if intersection / max(1e-9, min(w * h, c * d)) > 0.05:
            return False
    return True


def prepare(source, target):
    if (target / "summary.json").exists():
        return
    target.mkdir(parents=True, exist_ok=True)
    records = json.loads((source / "dataset.json").read_text())
    kept = [r for r in records if len(r["objects"]) <= 3]
    for split in ["train", "val", "test"]:
        if not (target / split).exists():
            (target / split).symlink_to((source / split).resolve(), target_is_directory=True)
    rng = random.Random(42)
    manifests = {s: {k: [] for k in ["head", "helmet"]} for s in ["train", "val", "test"]}
    for index, r in enumerate(kept):
        if index % 500 == 0:
            print("Prepare", index, len(kept), flush=True)
        split = r["split"]
        folder = target / "crops" / split
        folder.mkdir(parents=True, exist_ok=True)
        with Image.open(source / r["image"]) as opened:
            im = opened.convert("L")
        for j, o in enumerate(r["objects"]):
            p = folder / f"{Path(r['image']).stem}_positive{j}.pgm"
            save_crop(im, o["box"], p)
            manifests[split]["head"].append(f'1 "{p.resolve()}"\n')
            manifests[split]["helmet"].append(f'{o["label"]} "{p.resolve()}"\n')
        negatives = 0
        for attempt in range(160):
            h = rng.uniform(32, min(512, im.height))
            ratio = rng.choice([0.4, 0.65, 1.0])
            w = h * ratio
            if w > im.width:
                continue
            box = [rng.uniform(0, im.width - w), rng.uniform(0, im.height - h), w, h]
            if not background(box, r["objects"]):
                continue
            p = folder / f"{Path(r['image']).stem}_negative{negatives}.pgm"
            save_crop(im, box, p)
            manifests[split]["head"].append(f'-1 "{p.resolve()}"\n')
            negatives += 1
            if negatives == 4:
                break
    for s, kinds in manifests.items():
        for kind, rows in kinds.items():
            (target / f"{s}_{kind}.txt").write_text("".join(rows))
    dump(target / "dataset.json", kept)
    dump(
        target / "summary.json",
        {
            "source": str(source),
            "scope": "Images with 0..3 annotated heads; original source groups and split retained",
            "scene_split_verified": False,
            "kept": dict(Counter(r["split"] for r in kept)),
            "excluded_gt_over3": dict(
                Counter(r["split"] for r in records if len(r["objects"]) > 3)
            ),
            "samples": {s: {k: len(v) for k, v in kinds.items()} for s, kinds in manifests.items()},
            "geometry": {"min_head": 32, "max_head": 512, "aspect_ratios": [0.4, 0.65, 1.0]},
            "crop_policy": "Exact annotation rectangle, resized by C++; no synthetic relabeling or torso labels",
        },
    )


def proposals(binary, frame, head, geometry, cache):
    identity = hashlib.sha256()
    for p in [binary.parent / "propose_cli", head, frame]:
        identity.update(hashlib.sha256(p.read_bytes()).digest())
    identity.update(json.dumps(geometry, sort_keys=True).encode())
    path = cache / (identity.hexdigest() + ".json")
    if path.exists():
        return json.loads(path.read_text())
    raw = pipeline.invoke(
        binary.parent / "propose_cli",
        frame,
        head,
        -1,
        geometry["min_head"],
        geometry["max_head"],
        ",".join(map(str, geometry["aspect_ratios"])),
    )
    result = []
    for line in raw.splitlines():
        v = list(map(float, line.split()))
        result.append({"box": v[:4], "head_score": v[4], "helmet_score": 0.0, "label": 0})
    dump(path, result)
    return result


def limited(rows, threshold):
    return sorted(
        (d for d in rows if d["head_score"] >= threshold), key=lambda d: -d["head_score"]
    )[:3]


def threshold_curve(records, predictions):
    # Dense score quantiles include both zero-output and low-threshold endpoints.
    scores = [d["head_score"] for ds in predictions.values() for d in ds[:3]]
    thresholds = sorted(
        set(
            [-1.0, 0.0, 0.5, 1.0, 2.0, 3.0, 4.0, 6.0, 8.0]
            + (np.quantile(scores, np.linspace(0, 1, 101)).tolist() if scores else [])
        )
    )
    if scores:
        thresholds.append(max(scores) + 1e-5)
    rows = []
    for t in thresholds:
        m = pipeline.ap_metrics(records, {k: limited(v, t) for k, v in predictions.items()})
        rows.append({"threshold": float(t), **m})
    return rows, max(rows, key=lambda r: (r["f1"], r["precision"], r["threshold"]))


def scan(records, data, binary, head, geometry, cache, label):
    out = {}
    for i, r in enumerate(records):
        if i % 25 == 0:
            print(label, i, len(records), flush=True)
        out[r["image"]] = proposals(binary, data / r["image"], head, geometry, cache)
    return out


def classify_predictions(records, data, binary, head, model, raw, threshold):
    output = {}
    work = model.parent / "rescore_input.txt"
    for i, r in enumerate(records):
        ds = limited(raw[r["image"]], threshold)
        if not ds:
            output[r["image"]] = []
            continue
        work.write_text(
            "".join(" ".join(map(str, [*d["box"], d["head_score"]])) + "\n" for d in ds)
        )
        text = pipeline.invoke(binary, "rescore", data / r["image"], head, model, "plain", work)
        output[r["image"]] = []
        for line in text.splitlines():
            v = list(map(float, line.split()))
            output[r["image"]].append(
                {"box": v[:4], "head_score": v[4], "helmet_score": v[5], "label": int(v[6])}
            )
    return output


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data", type=Path, default=ROOT / "data/processed_top3")
    p.add_argument("--output", type=Path, default=ROOT / "artifacts/improved")
    p.add_argument("--binary", type=Path, default=ROOT / "build/release/helmet_cli")
    p.add_argument("--selection-frames", type=int, default=128)
    p.add_argument("--mining-frames", type=int, default=240)
    a = p.parse_args()
    os.environ["OMP_NUM_THREADS"] = "4"
    os.environ["OMP_DYNAMIC"] = "FALSE"
    data = a.data.resolve()
    out = a.output.resolve()
    binary = a.binary.resolve()
    out.mkdir(parents=True, exist_ok=True)
    prepare(ROOT / "data/processed", data)
    records = json.loads((data / "dataset.json").read_text())
    geometry = json.loads((data / "summary.json").read_text())["geometry"]
    train = [r for r in records if r["split"] == "train"]
    val = [r for r in records if r["split"] == "val"]
    test = [r for r in records if r["split"] == "test"]
    subset = sampled(val, a.selection_frames)
    cache = out / "proposals"
    logs = []
    candidates = []
    dump(
        out / "protocol.json",
        {
            "selection_images": [r["image"] for r in subset],
            "mining_frames_per_round": a.mining_frames,
            "rounds": 2,
            "costs": [0.001, 0.01, 0.1],
            "max_detections": 3,
            "selection": "Head detection F1 on fixed group-round-robin validation subset; final threshold on all validation",
            "test_policy": "Used only after freezing selection; previously inspected test, exploratory comparison not fresh independent test",
            "geometry": geometry,
        },
    )
    for i, cost in enumerate([0.001, 0.01, 0.1]):
        head = out / f"head_initial_{i}.svm"
        fit = pipeline.fit_cached(binary, data / "train_head.txt", head, cost)
        raw = scan(subset, data, binary, head, geometry, cache, f"Head C={cost} validation")
        curve, best = threshold_curve(subset, raw)
        entry = {"stage": "initial", "model": head.name, "c": cost, "fit": fit, "validation": best}
        logs.append(entry)
        candidates.append((best["f1"], head, cost))
        dump(out / f"{head.stem}_thresholds.json", curve)
        dump(out / "training_log.json", logs)
    _, head, cost = max(candidates, key=lambda row: row[0])
    manifest = out / "train_head_mined.txt"
    manifest.write_text((data / "train_head.txt").read_text())
    seen = set()
    for round_index in range(1, 3):
        mining = sampled(train, a.mining_frames, 42 + round_index)
        count = 0
        for i, r in enumerate(mining):
            if i % 25 == 0:
                print("Mining round", round_index, i, len(mining), flush=True)
            rows = proposals(binary, data / r["image"], head, geometry, cache)
            with Image.open(data / r["image"]) as im:
                local = 0
                for d in rows:
                    if d["head_score"] < 0:
                        continue
                    key = (r["image"], *map(lambda x: round(x, 1), d["box"]))
                    if key in seen or not background(d["box"], r["objects"]):
                        continue
                    seen.add(key)
                    path = out / "mined" / f"r{round_index}_{count}.pgm"
                    path.parent.mkdir(exist_ok=True)
                    save_crop(im, d["box"], path)
                    with manifest.open("a") as f:
                        f.write(f'-1 "{path}"\n')
                    count += 1
                    local += 1
                    if local == 12:
                        break
        head = out / f"head_round{round_index}.svm"
        fit = pipeline.fit_cached(binary, manifest, head, cost)
        raw = scan(subset, data, binary, head, geometry, cache, f"Round {round_index} validation")
        curve, best = threshold_curve(subset, raw)
        candidates.append((best["f1"], head, cost))
        logs.append(
            {
                "stage": "mining",
                "round": round_index,
                "model": head.name,
                "negatives": count,
                "fit": fit,
                "validation": best,
            }
        )
        dump(out / f"{head.stem}_thresholds.json", curve)
        dump(out / "training_log.json", logs)
    _, winner, cost = max(candidates, key=lambda row: row[0])
    head = out / "head.svm"
    shutil.copy2(winner, head)
    val_raw = scan(val, data, binary, head, geometry, cache, "Full validation")
    curve, best = threshold_curve(val, val_raw)
    dump(out / "validation_thresholds.json", curve)
    # Classifier selection also uses full-frame detections, not crop F1.
    classifiers = []
    for i, c in enumerate([0.001, 0.01, 0.1]):
        model = out / f"helmet_plain_candidate{i}.svm"
        fit = pipeline.fit_cached(binary, data / "train_helmet.txt", model, c)
        predictions = classify_predictions(
            val, data, binary, head, model, val_raw, best["threshold"]
        )
        metrics = pipeline.evaluate(val, predictions)
        score = (metrics["helmet"]["f1"] + metrics["no_helmet"]["f1"]) / 2
        classifiers.append((score, model, c))
        logs.append(
            {"stage": "classifier_detection_selection", "c": c, "fit": fit, "validation": metrics}
        )
        dump(out / "training_log.json", logs)
    score, model, c = max(classifiers, key=lambda row: row[0])
    shutil.copy2(model, out / "helmet_plain.svm")
    config = {
        "schema": 2,
        **geometry,
        "max_detections": 3,
        "max_gt_heads": 3,
        "head_c": cost,
        "head_selected_candidate": winner.name,
        "scene_split_verified": False,
        "binary_sha256": hashlib.sha256(binary.read_bytes()).hexdigest(),
        "dataset_sha256": hashlib.sha256((data / "dataset.json").read_bytes()).hexdigest(),
        "modes": {
            "plain": {
                "c": c,
                "head_threshold": best["threshold"],
                "val_head_f1": best["f1"],
                "val_detection_macro_f1": score,
            }
        },
        "scope": "At most three annotated heads; plain HOG + SVM; no torso labels",
    }
    dump(out / "config.json", config)
    test_raw = scan(test, data, binary, head, geometry, cache, "Frozen test")
    pred = classify_predictions(
        test, data, binary, head, out / "helmet_plain.svm", test_raw, best["threshold"]
    )
    metrics = pipeline.evaluate(test, pred)
    dump(out / "predictions_test_plain.json", pred)
    dump(out / "metrics_test.json", metrics)
    dump(out / "comparison.json", {"improved": metrics})
    print("COMPLETE", json.dumps(config), flush=True)


if __name__ == "__main__":
    main()
