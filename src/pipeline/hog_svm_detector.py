"""Classical multiscale HOG + linear SVM helmet detector."""
from __future__ import annotations

import json
import time
from pathlib import Path

import cv2
import joblib
import numpy as np
import yaml
from sklearn.svm import LinearSVC

import haar_adaboost_detector as base

ROOT = Path(__file__).resolve().parents[2]
RUN_DIR = ROOT / "runs" / "hog_svm"
PATCH_SIZE = 24
HOG = cv2.HOGDescriptor((PATCH_SIZE, PATCH_SIZE), (12, 12), (6, 6), (6, 6), 9)


def extract_hog(image: np.ndarray, boxes: list[tuple[int, int, int, int]]) -> np.ndarray:
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    h, w = gray.shape
    matrix = np.empty((len(boxes), HOG.getDescriptorSize()), dtype=np.float32)
    for i, (x1, y1, x2, y2) in enumerate(boxes):
        patch = cv2.resize(gray[max(0, y1):min(h, y2), max(0, x1):min(w, x2)],
                           (PATCH_SIZE, PATCH_SIZE), interpolation=cv2.INTER_AREA)
        patch = cv2.equalizeHist(patch)
        matrix[i] = HOG.compute(patch).reshape(-1)
    return matrix


def collect_train():
    image_dir, label_dir = base.split_paths("train")
    features, labels = [], []
    for image_path in sorted(image_dir.glob("*.jpg")):
        image = cv2.imread(str(image_path))
        if image is None:
            continue
        h, w = image.shape[:2]
        gt = base.read_boxes(label_dir / f"{image_path.stem}.txt", w, h)
        positive, positive_y, negative = [], [], []
        for box in base.proposals(w, h):
            overlaps = [base.iou(box, item[1:]) for item in gt]
            best = max(overlaps, default=0.0)
            if best >= 0.5:
                positive.append(box)
                positive_y.append(gt[int(np.argmax(overlaps))][0])
            elif best < 0.1:
                negative.append(box)
        positive.extend(item[1:] for item in gt)
        positive_y.extend(item[0] for item in gt)
        rng = np.random.default_rng(sum(image_path.name.encode("utf-8")))
        limit = max(20, len(positive))
        if len(negative) > limit:
            negative = [negative[i] for i in rng.choice(len(negative), limit, replace=False)]
        boxes = positive + negative
        y = np.asarray(positive_y + [base.BACKGROUND] * len(negative), dtype=np.int32)
        features.append(extract_hog(image, boxes))
        labels.append(y)
        print(f"\rtrain: {len(features)} images", end="", flush=True)
    print()
    return np.vstack(features), np.concatenate(labels)


def collect_test(model, class_count):
    image_dir, label_dir = base.split_paths("test")
    rows = []
    for image_path in sorted(image_dir.glob("*.jpg")):
        image = cv2.imread(str(image_path))
        if image is None:
            continue
        h, w = image.shape[:2]
        boxes = base.proposals(w, h)
        features = extract_hog(image, boxes)
        margins = model.decision_function(features)
        # Compare each class margin against the background margin and map the
        # result to (0, 1); sigmoid preserves within-class ranking for AP.
        logits = margins[:, :class_count] - margins[:, [base.BACKGROUND]]
        scores = 1.0 / (1.0 + np.exp(-np.clip(logits, -30, 30)))
        gt = base.read_boxes(label_dir / f"{image_path.stem}.txt", w, h)
        rows.append((image_path.name, gt, boxes, scores.astype(np.float32)))
        print(f"\rtest: {len(rows)} images", end="", flush=True)
    print()
    return rows


def main():
    RUN_DIR.mkdir(parents=True, exist_ok=True)
    model_path = RUN_DIR / "hog_linear_svm.joblib"
    names = yaml.safe_load((base.DATA_DIR / "data.yaml").read_text(encoding="utf-8"))["names"]
    if isinstance(names, dict):
        names = [names[key] for key in sorted(names, key=lambda key: int(key))]

    start = time.perf_counter()
    x, y = collect_train()
    train_windows = int(len(y))
    model = LinearSVC(C=0.1, class_weight="balanced", dual="auto", max_iter=3000,
                      random_state=42)
    model.fit(x, y)
    train_seconds = time.perf_counter() - start
    joblib.dump(model, model_path)
    del x, y
    print(f"Training: {len(model.classes_)} classes, {train_seconds:.1f}s")

    start = time.perf_counter()
    rows = collect_test(model, len(names))
    inference_seconds = time.perf_counter() - start
    recalls = base.proposal_recall(rows)
    start = time.perf_counter()
    aps = base.evaluate(rows, len(names))
    evaluation_seconds = time.perf_counter() - start
    report = {
        "method": "HOG descriptors + linear SVM (one-vs-rest) + multiscale sliding windows",
        "classes": names,
        "train_windows": train_windows,
        "train_seconds": train_seconds,
        "hog_features": int(HOG.getDescriptorSize()),
        "test_images": len(rows),
        "proposal_count": int(sum(len(row[2]) for row in rows)),
        "proposal_recall_by_iou": recalls,
        "test_inference_seconds": inference_seconds,
        "evaluation_seconds": evaluation_seconds,
        "mAP50_95": float(np.mean(list(aps.values()))),
        "AP50_95_by_class": aps,
    }
    (RUN_DIR / "benchmark.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
