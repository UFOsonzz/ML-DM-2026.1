"""Classical helmet detector: multiscale windows + HOG/color features + XGBoost.

Labels use the standard YOLO format (class, cx, cy, width, height), normalized.
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import cv2
import numpy as np
import yaml
from sklearn.metrics import average_precision_score
from xgboost import XGBClassifier

ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = ROOT / "data" / "processed"
RUN_DIR = ROOT / "runs" / "xgboost"
SCALES = (0.06, 0.08, 0.10, 0.13)  # window width as fraction of image width
HOG = cv2.HOGDescriptor((64, 64), (16, 16), (8, 8), (8, 8), 9)


def split_paths(split: str) -> tuple[Path, Path]:
    # Support both layouts used by this repository's scripts.
    candidates = [(DATA_DIR / "images" / split, DATA_DIR / "labels" / split),
                  (DATA_DIR / split / "images", DATA_DIR / split / "labels")]
    for images, labels in candidates:
        if images.is_dir() and labels.is_dir():
            return images, labels
    raise FileNotFoundError(f"No {split} images/labels below {DATA_DIR}; run src/preprocess.py first")


def read_boxes(label_path: Path, width: int, height: int) -> list[tuple[int, int, int, int, int]]:
    boxes = []
    if not label_path.exists():
        return boxes
    for row in label_path.read_text(encoding="utf-8").splitlines():
        values = row.split()
        if len(values) != 5:
            continue
        cls, cx, cy, bw, bh = map(float, values)
        x1, y1 = int((cx - bw / 2) * width), int((cy - bh / 2) * height)
        x2, y2 = int((cx + bw / 2) * width), int((cy + bh / 2) * height)
        boxes.append((int(cls), max(0, x1), max(0, y1), min(width, x2), min(height, y2)))
    return boxes


def proposals(width: int, height: int) -> list[tuple[int, int, int, int]]:
    result = []
    for fraction in SCALES:
        ww = max(32, int(width * fraction))
        hh = max(32, int(ww * 2.0))
        if ww > width or hh > height:
            continue
        # A 75% window stride keeps proposal overlap useful while limiting HOG
        # extraction cost on the full dataset.
        sx, sy = max(12, 3 * ww // 4), max(12, 3 * hh // 4)
        xs = list(range(0, width - ww + 1, sx))
        ys = list(range(0, height - hh + 1, sy))
        if not xs or xs[-1] != width - ww:
            xs.append(width - ww)
        if not ys or ys[-1] != height - hh:
            ys.append(height - hh)
        result.extend((x, y, x + ww, y + hh) for y in ys for x in xs)
    return result


def features(image: np.ndarray, box: tuple[int, int, int, int]) -> np.ndarray:
    x1, y1, x2, y2 = box
    crop = image[y1:y2, x1:x2]
    if crop.size == 0:
        return np.zeros(1864, dtype=np.float32)
    patch = cv2.resize(crop, (64, 64), interpolation=cv2.INTER_AREA)
    hog = HOG.compute(cv2.cvtColor(patch, cv2.COLOR_BGR2GRAY)).reshape(-1)
    hsv = cv2.cvtColor(patch, cv2.COLOR_BGR2HSV)
    hist = cv2.calcHist([hsv], [0, 1], None, [12, 8], [0, 180, 0, 256]).reshape(-1)
    hist = hist / (hist.sum() + 1e-6)
    geometry = np.array([x1 / image.shape[1], y1 / image.shape[0],
                         (x2-x1) / image.shape[1], (y2-y1) / image.shape[0]], dtype=np.float32)
    return np.concatenate((hog.astype(np.float32), hist.astype(np.float32), geometry))


def iou(a: tuple[int, int, int, int], b: tuple[int, int, int, int]) -> float:
    x1, y1 = max(a[0], b[0]), max(a[1], b[1])
    x2, y2 = min(a[2], b[2]), min(a[3], b[3])
    intersection = max(0, x2-x1) * max(0, y2-y1)
    union = (a[2]-a[0])*(a[3]-a[1]) + (b[2]-b[0])*(b[3]-b[1]) - intersection
    return intersection / union if union else 0.0


def collect(split: str, training: bool):
    image_dir, label_dir = split_paths(split)
    rows, targets = [], []
    for image_path in sorted(p for p in image_dir.iterdir() if p.suffix.lower() in {".jpg", ".jpeg", ".png"}):
        image = cv2.imread(str(image_path))
        if image is None:
            continue
        h, w = image.shape[:2]
        gt = read_boxes(label_dir / f"{image_path.stem}.txt", w, h)
        candidates = proposals(w, h)
        if training:
            # Preserve annotations as positive examples; sample hard-ish window negatives.
            positive, positive_classes, negative = [], [], []
            for window in candidates:
                overlaps = [iou(window, b[1:]) for b in gt]
                overlap = max(overlaps, default=0.0)
                if overlap >= 0.5:
                    positive.append(window)
                    positive_classes.append(gt[int(np.argmax(overlaps))][0])
                elif overlap < 0.1:
                    negative.append(window)
            positive.extend(b[1:] for b in gt)
            positive_classes.extend(b[0] for b in gt)
            rng = np.random.default_rng(abs(hash(image_path.name)) % (2**32))
            if len(negative) > max(40, 3 * len(positive)):
                negative = [negative[i] for i in rng.choice(len(negative), max(40, 3 * len(positive)), replace=False)]
            candidates = positive + negative
            y = positive_classes + [-1] * len(negative)
        else:
            y = None
        feats = [features(image, b) for b in candidates]
        rows.append((image_path.name, (w, h), gt, candidates, np.asarray(feats, dtype=np.float32), y))
        if training:
            targets.extend(zip(feats, y))
        print(f"\r{split}: {len(rows)} images", end="", flush=True)
    print()
    if training:
        return np.stack([r[0] for r in targets]), np.asarray([r[1] for r in targets], dtype=np.int32)
    return rows


def nms(boxes, scores, threshold=0.35):
    order = np.argsort(scores)[::-1]
    keep = []
    while len(order):
        idx = order[0]
        keep.append(idx)
        order = np.asarray([j for j in order[1:] if iou(boxes[idx], boxes[j]) < threshold], dtype=int)
    return keep


def evaluate(model, rows, class_count: int):
    thresholds = np.arange(0.5, 0.96, 0.05)
    # Predict and run NMS once per image/class, then reuse detections for each AP threshold.
    detections_by_class = [[] for _ in range(class_count)]
    gt_counts = [0] * class_count
    for name, size, gt, boxes, feats, _ in rows:
        probabilities = model.predict_proba(feats) if len(feats) else np.empty((0, class_count + 1))
        for cls in range(class_count):
            gt_boxes = [b[1:] for b in gt if b[0] == cls]
            gt_counts[cls] += len(gt_boxes)
            if not len(probabilities):
                continue
            scores = probabilities[:, cls]
            for i in nms(boxes, scores, 0.35):
                # Keep low-confidence detections for ranking; AP should not be
                # truncated by a high deployment confidence threshold.
                if scores[i] >= 0.001:
                    detections_by_class[cls].append((float(scores[i]), name, boxes[i], gt_boxes))
    per_class = {}
    for cls in range(class_count):
        detections = sorted(detections_by_class[cls], key=lambda x: x[0], reverse=True)
        gt_count = gt_counts[cls]
        aps = []
        for threshold in thresholds:
            tp, fp, matched = [], [], set()
            for _, name, box, gt_boxes in detections:
                best, best_i = 0, -1
                for j, target in enumerate(gt_boxes):
                    if (name, j) not in matched and iou(box, target) > best:
                        best, best_i = iou(box, target), j
                hit = best >= threshold
                tp.append(int(hit)); fp.append(int(not hit))
                if hit:
                    matched.add((name, best_i))
            if gt_count == 0:
                continue
            if not tp:
                aps.append(0.0); continue
            tp_c, fp_c = np.cumsum(tp), np.cumsum(fp)
            recall, precision = tp_c / gt_count, tp_c / (tp_c + fp_c + 1e-9)
            # VOC-style interpolated AP.
            recall = np.r_[0, recall, 1]; precision = np.r_[0, precision, 0]
            for i in range(len(precision)-2, -1, -1):
                precision[i] = max(precision[i], precision[i+1])
            changes = np.where(recall[1:] != recall[:-1])[0]
            aps.append(float(np.sum((recall[changes+1]-recall[changes]) * precision[changes+1])))
        per_class[str(cls)] = float(np.mean(aps)) if aps else 0.0
    return per_class


def proposal_recall(rows, thresholds=(0.25, 0.5)):
    best_ious = []
    for _, _, gt, boxes, _, _ in rows:
        for target in gt:
            best_ious.append(max((iou(box, target[1:]) for box in boxes), default=0.0))
    if not best_ious:
        return {str(t): 0.0 for t in thresholds}
    values = np.asarray(best_ious)
    return {str(t): float(np.mean(values >= t)) for t in thresholds}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--benchmark", action="store_true", help="train then score held-out test split")
    parser.add_argument("--eval-only", action="store_true", help="score test split using the saved model")
    args = parser.parse_args()
    config = yaml.safe_load((DATA_DIR / "data.yaml").read_text(encoding="utf-8"))
    names = config.get("names", [])
    if isinstance(names, dict):
        names = [names[k] for k in sorted(names, key=lambda x: int(x))]
    class_count = len(names)
    RUN_DIR.mkdir(parents=True, exist_ok=True)
    model_path = RUN_DIR / "helmet_xgb.json"
    summary_path = RUN_DIR / "train_summary.json"
    if args.eval_only:
        model = XGBClassifier()
        model.load_model(str(model_path))
        training = json.loads(summary_path.read_text(encoding="utf-8")) if summary_path.exists() else {}
        train_windows = training.get("train_windows")
        train_seconds = training.get("train_seconds")
    else:
        t0 = time.perf_counter()
        X, y = collect("train", True)
        y = np.where(y < 0, class_count, y)
        model = XGBClassifier(n_estimators=80, max_depth=4, learning_rate=0.08,
                              subsample=0.85, colsample_bytree=0.8,
                              objective="multi:softprob", num_class=class_count + 1,
                              eval_metric="mlogloss", tree_method="hist", max_bin=64,
                              n_jobs=-1, random_state=42)
        model.fit(X, y)
        train_seconds = time.perf_counter() - t0
        train_windows = int(X.shape[0])
        model.save_model(str(model_path))
        summary_path.write_text(json.dumps({"train_windows": train_windows,
                                            "train_seconds": train_seconds}, indent=2), encoding="utf-8")
        print(f"Training: {train_windows} windows, {train_seconds:.1f}s")
    if args.benchmark or args.eval_only:
        start = time.perf_counter()
        rows = collect("test", False)
        feature_seconds = time.perf_counter() - start
        proposal_recalls = proposal_recall(rows)
        evaluation_start = time.perf_counter()
        scores = evaluate(model, rows, class_count)
        evaluation_seconds = time.perf_counter() - evaluation_start
        report = {"method": "HOG + HSV histogram + multiscale windows + XGBoost",
                  "classes": names, "train_windows": train_windows, "train_seconds": train_seconds,
                  "test_images": len(rows), "proposal_count": int(sum(len(r[3]) for r in rows)),
                  "proposal_recall_by_iou": proposal_recalls,
                  "test_feature_seconds": feature_seconds, "evaluation_seconds": evaluation_seconds,
                  "mAP50_95": float(np.mean(list(scores.values()))) if scores else 0,
                  "AP50_95_by_class": scores}
        (RUN_DIR / "benchmark.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
        print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
