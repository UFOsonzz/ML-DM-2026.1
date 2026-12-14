"""Audit labels and conservatively group known source/video filename families."""

import argparse
from collections import Counter, defaultdict
import csv
import hashlib
import json
from pathlib import Path
import re
from PIL import Image
import numpy as np
import yaml
from preprocess import parse_yolo


def source_group(name):
    stem = name.split(".rf.")[0]
    if re.match(r"frame_\d+_\d+", stem):
        return "camera_frame_collection"
    m = re.match(r"(.+?)(?:_mp4|_mov)[-_]\d+", stem)
    if m:
        return "video:" + m[1]
    m = re.match(r"(.+?)_out\d+", stem)
    if m:
        return "video:" + m[1]
    m = re.match(r"(.+?(?:hd|uhd)_\d+_\d+_\d+fps)_\d+", stem)
    if m:
        return "video:" + m[1]
    if re.match(r"\d+(?:__flip)?_jpg", stem):
        return "numeric_image_collection"
    stem = re.sub(r"\d+", "#", stem)
    return "family:" + stem


def audit(raw, output):
    output.mkdir(parents=True, exist_ok=True)
    files = sorted(raw.glob("*/images/*"))
    groups = defaultdict(list)
    hash_group = {}
    parent = {}
    class_counts = Counter()
    sizes = []
    invalid = []

    def root(k):
        parent.setdefault(k, k)
        if parent[k] != k:
            parent[k] = root(parent[k])
        return parent[k]

    original_groups = defaultdict(set)
    for i, path in enumerate(files):
        if i % 1000 == 0:
            print(f"Auditing {i}/{len(files)}", flush=True)
        group = source_group(path.name)
        root(group)
        original_groups[group].add(path.parent.parent.name)
        with Image.open(path) as im:
            gray = im.convert("L")
            digest = hashlib.sha256(gray.tobytes()).hexdigest()
            width, height = gray.size
        if digest in hash_group:
            parent[root(group)] = root(hash_group[digest])
        else:
            hash_group[digest] = group
        objects = []
        for line in (path.parent.parent / "labels" / (path.stem + ".txt")).read_text().splitlines():
            cls, x, y, w, h, polygon = parse_yolo(line)
            class_counts[int(cls)] += 1
            if int(cls) in (1, 2):
                sizes.append(max(w * width, h * height))
            if not (0 <= x <= 1 and 0 <= y <= 1 and 0 < w <= 1 and 0 < h <= 1):
                invalid.append(str(path))
            objects.append(int(cls))
        groups[group].append(
            {"image": path.relative_to(raw).as_posix(), "sha256": digest, "classes": objects}
        )
    merged = defaultdict(list)
    for group, rows in groups.items():
        merged[root(group)].extend(rows)
    targets = {"train": 0.7 * len(files), "val": 0.2 * len(files), "test": 0.1 * len(files)}
    counts = Counter()
    rows = []
    for group, items in sorted(merged.items(), key=lambda t: (-len(t[1]), t[0])):
        split = max(targets, key=lambda s: targets[s] - counts[s])
        counts[split] += len(items)
        rows.extend({"image": item["image"], "group": group, "split": split} for item in items)
    with (output / "groups.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["image", "group", "split"])
        writer.writeheader()
        writer.writerows(rows)
    report = {
        "images": len(files),
        "unique_pixel_images": len(hash_group),
        "exact_duplicates": len(files) - len(hash_group),
        "classes": yaml.safe_load((raw / "data.yaml").read_text())["names"],
        "class_counts": dict(class_counts),
        "source_groups": len(merged),
        "original_groups_crossing_splits": sum(len(s) > 1 for s in original_groups.values()),
        "new_split_counts": dict(counts),
        "head_max_side_quantiles": dict(
            zip(
                ["min", "p05", "p50", "p95", "max"],
                np.quantile(sizes, [0, 0.05, 0.5, 0.95, 1]).tolist(),
            )
        ),
        "invalid_boxes": len(invalid),
        "scene_split_verified": False,
        "group_policy": "Conservative inferred filename source families + exact pixel duplicates. frame_N_* grouped together as one camera collection. Not verified camera/video metadata.",
        "largest_groups": sorted([(g, len(v)) for g, v in merged.items()], key=lambda x: -x[1])[
            :20
        ],
    }
    (output / "audit.json").write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--raw", type=Path, default=Path("data/raw/hello-og-helmet-safety"))
    p.add_argument("--output", type=Path, default=Path("reports/data_audit"))
    a = p.parse_args()
    audit(a.raw, a.output)
