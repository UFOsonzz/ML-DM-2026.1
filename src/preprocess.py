"""Validate YOLO labels, preserve scene splits, export PGM frames and SVM crops."""

import argparse
import csv
import hashlib
import json
import math
from pathlib import Path
import random
import tempfile
from PIL import Image
import yaml

ROOT = Path(__file__).resolve().parents[1]
ALIASES = {"helmet": 1, "withhelmet": 1, "nohelmet": -1, "withouthelmet": -1}


def parse_yolo(line):
    parts = list(map(float, line.split()))
    if len(parts) < 5 or not all(math.isfinite(v) for v in parts) or parts[0] != int(parts[0]):
        raise ValueError("Malformed YOLO annotation")
    cls = int(parts[0])
    polygon = None
    if len(parts) == 5:
        cx, cy, w, h = parts[1:]
    elif len(parts) >= 7 and len(parts) % 2 == 1:
        polygon = list(zip(parts[1::2], parts[2::2]))
        if any(not (0 <= x <= 1 and 0 <= y <= 1) for x, y in polygon):
            raise ValueError("Polygon coordinates outside [0,1]")
        xs, ys = zip(*polygon)
        x0, x1, y0, y1 = min(xs), max(xs), min(ys), max(ys)
        cx, cy, w, h = (x0 + x1) / 2, (y0 + y1) / 2, x1 - x0, y1 - y0
    else:
        raise ValueError("Expected box or polygon YOLO annotation")
    if not (0 <= cx <= 1 and 0 <= cy <= 1 and 0 < w <= 1 and 0 < h <= 1):
        raise ValueError("Invalid YOLO box")
    return cls, cx, cy, w, h, polygon


def overlap(a, b):
    x, y = max(a[0], b[0]), max(a[1], b[1])
    area = max(0, min(a[0] + a[2], b[0] + b[2]) - x) * max(0, min(a[1] + a[3], b[1] + b[3]) - y)
    return area / max(1e-12, a[2] * a[3] + b[2] * b[3] - area)


def square(box, width, height):
    x, y, w, h = box
    side = min(max(w, h), width, height)
    return [
        max(0, min(width - side, x + w / 2 - side / 2)),
        max(0, min(height - side, y + h / 2 - side / 2)),
        side,
        side,
    ]


def save_crop(im, box, path):
    x, y, w, h = box
    # Preserve native pixels. All resizing and feature extraction happen in C++.
    bounds = (
        max(0, math.floor(x)),
        max(0, math.floor(y)),
        min(im.width, math.ceil(x + w)),
        min(im.height, math.ceil(y + h)),
    )
    im.crop(bounds).save(path)


def prepare(raw, output, groups=None, allow_publisher_split=False, negatives=8, seed=42):
    if output.exists():
        raise ValueError("Output already exists; choose a fresh directory")
    if negatives < 1:
        raise ValueError("At least one negative per image is required")
    names = yaml.safe_load((raw / "data.yaml").read_text())["names"]
    if isinstance(names, list):
        names = dict(enumerate(names))
    id_map = {
        int(k): ALIASES.get("".join(c for c in name.lower() if c.isalnum()))
        for k, name in names.items()
    }
    if set(id_map.values()) - {None} != {-1, 1}:
        raise ValueError(f"Need helmet and no-helmet labels, got {names}")
    grouping = {}
    if groups:
        with groups.open(newline="") as f:
            for row in csv.DictReader(f):
                if row["split"] not in ("train", "val", "test") or not row["group"]:
                    raise ValueError("Each group row needs group and train/val/test split")
                if row["image"] in grouping:
                    raise ValueError("Duplicate image in group CSV")
                grouping[row["image"]] = (row["group"], row["split"])
        group_splits = {}
        for group, split in grouping.values():
            if group in group_splits and group_splits[group] != split:
                raise ValueError(f"Scene/video group crosses splits: {group}")
            group_splits[group] = split
    elif not allow_publisher_split:
        raise ValueError(
            "Provide --groups CSV (image,group,split), or explicitly --allow-publisher-split for exploratory runs"
        )
    output.parent.mkdir(parents=True, exist_ok=True)
    rng = random.Random(seed)
    with tempfile.TemporaryDirectory(dir=output.parent) as tmp:
        staging = Path(tmp) / "processed"
        staging.mkdir()
        manifests = {s: {"head": [], "helmet": []} for s in ("train", "val", "test")}
        records, hashes = [], {}
        for folder, default_split in (
            ("train", "train"),
            ("valid", "val"),
            ("val", "val"),
            ("test", "test"),
        ):
            for source in sorted((raw / folder / "images").glob("*")):
                if source.suffix.lower() not in (".jpg", ".jpeg", ".png", ".bmp", ".pgm"):
                    continue
                relative = source.relative_to(raw).as_posix()
                if groups and relative not in grouping:
                    raise ValueError(f"Missing group metadata: {relative}")
                group, split = grouping.get(relative, (relative, default_split))
                label = raw / folder / "labels" / (source.stem + ".txt")
                if not label.exists():
                    raise ValueError(f"Missing label file (empty file is allowed): {label}")
                with Image.open(source) as opened:
                    im = opened.convert("L")
                digest = hashlib.sha256(f"{im.size}".encode() + im.tobytes()).hexdigest()
                if digest in hashes:
                    if hashes[digest] != split:
                        raise ValueError(f"Duplicate image across splits: {relative}")
                    continue
                hashes[digest] = split
                boxes = []
                for line in label.read_text().splitlines():
                    if not line.strip():
                        continue
                    cls, cx, cy, w, h, polygon = parse_yolo(line)
                    if cls not in id_map:
                        raise ValueError(f"Unknown class: {label}")
                    if id_map[cls] is None:
                        continue
                    x0, y0 = max(0, (cx - w / 2) * im.width), max(0, (cy - h / 2) * im.height)
                    x1, y1 = (
                        min(im.width, (cx + w / 2) * im.width),
                        min(im.height, (cy + h / 2) * im.height),
                    )
                    if x1 - x0 < 2 or y1 - y0 < 2:
                        continue
                    boxes.append(
                        {
                            "box": [x0, y0, x1 - x0, y1 - y0],
                            "label": id_map[cls],
                            "polygon": [[x * im.width, y * im.height] for x, y in polygon]
                            if polygon
                            else None,
                        }
                    )
                stem = digest[:20]
                directory = staging / split
                directory.mkdir(exist_ok=True)
                frame = f"{split}/{stem}.pgm"
                im.save(staging / frame)
                records.append(
                    {
                        "image": frame,
                        "source": relative,
                        "group": group,
                        "split": split,
                        "width": im.width,
                        "height": im.height,
                        "objects": boxes,
                    }
                )
                for index, item in enumerate(boxes):
                    path = f"{split}/{stem}_head{index}.pgm"
                    save_crop(im, square(item["box"], im.width, im.height), staging / path)
                    manifests[split]["head"].append((1, path))
                    manifests[split]["helmet"].append((item["label"], path))
                added = 0
                for _ in range(negatives * 100):
                    if added >= negatives:
                        break
                    side = rng.randint(min(24, min(im.size)), min(160, min(im.size)))
                    box = [
                        rng.randint(0, im.width - side),
                        rng.randint(0, im.height - side),
                        side,
                        side,
                    ]
                    # Reject any intersection with heads, including tiny heads inside large windows.
                    if any(
                        max(box[0], b["box"][0]) < min(box[0] + side, b["box"][0] + b["box"][2])
                        and max(box[1], b["box"][1]) < min(box[1] + side, b["box"][1] + b["box"][3])
                        for b in boxes
                    ):
                        continue
                    path = f"{split}/{stem}_bg{added}.pgm"
                    save_crop(im, box, staging / path)
                    manifests[split]["head"].append((-1, path))
                    added += 1
        for split, tasks in manifests.items():
            for task, rows in tasks.items():
                if {y for y, _ in rows} != {-1, 1}:
                    raise ValueError(
                        f"{split}/{task} requires both classes; check labels and split size"
                    )
                (staging / f"{split}_{task}.txt").write_text(
                    "".join(f'{y} "{name}"\n' for y, name in rows)
                )
        summary = {
            "seed": seed,
            "scene_split_verified": bool(groups),
            "publisher_split_only": not bool(groups),
            "frames": len(records),
            "samples": {s: {t: len(r) for t, r in ts.items()} for s, ts in manifests.items()},
        }
        (staging / "dataset.json").write_text(json.dumps(records, indent=2))
        (staging / "summary.json").write_text(json.dumps(summary, indent=2))
        staging.rename(output)
    return summary


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--raw", type=Path, default=ROOT / "data/raw/hello-og-helmet-safety")
    p.add_argument("--output", type=Path, default=ROOT / "data/processed")
    p.add_argument("--groups", type=Path)
    p.add_argument("--allow-publisher-split", action="store_true")
    p.add_argument("--negatives", type=int, default=8)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument(
        "--inferred-groups",
        action="store_true",
        help="Groups were inferred, not verified scene metadata",
    )
    a = p.parse_args()
    try:
        summary = prepare(a.raw, a.output, a.groups, a.allow_publisher_split, a.negatives, a.seed)
        if a.inferred_groups:
            summary["scene_split_verified"] = False
            summary["group_policy"] = "inferred source groups; see reports/data_audit/audit.json"
            (a.output / "summary.json").write_text(json.dumps(summary, indent=2))
        print(json.dumps(summary, indent=2))
    except ValueError as e:
        p.error(str(e))


if __name__ == "__main__":
    main()
