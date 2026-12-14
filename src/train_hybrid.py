"""Neural head boxes followed by the existing, frozen C++ HOG/SVM classifiers."""

import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
import os
from pathlib import Path
import random
import shutil
import subprocess
import sys
import tempfile
import time

import numpy as np
from PIL import Image, ImageDraw
import torch

from head_network import HeadLocalizer, VERSION, letterbox, targets, loss, decode, nms
from pipeline import evaluate, ap_metrics

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data/processed"
RAW = ROOT / "data/raw/hello-og-helmet-safety"
OUT = ROOT / "artifacts/hybrid"
MODELS = ROOT / "models/hybrid"
CLI = ROOT / "build/release/hybrid_features_cli"
SIDE = 384


def digest(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def dump(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")
    temporary.replace(path)


def setup(threads=4):
    if threads < 1:
        raise ValueError("threads must be positive")
    torch.set_num_threads(threads)
    random.seed(42)
    np.random.seed(42)
    torch.manual_seed(42)
    os.environ["OMP_NUM_THREADS"] = str(threads)
    os.environ["OMP_DYNAMIC"] = "FALSE"


def prepare():
    OUT.mkdir(parents=True, exist_ok=True)
    subprocess.run([sys.executable, str(ROOT / "scripts/verify_baselines.py")], check=True)
    records = json.loads((DATA / "dataset.json").read_text())
    splits = {
        s: sorted((r for r in records if r["split"] == s), key=lambda r: r["image"])
        for s in ["train", "val", "test"]
    }
    groups = {s: {r["group"] for r in rows} for s, rows in splits.items()}
    assert not (
        groups["train"] & groups["val"]
        or groups["train"] & groups["test"]
        or groups["val"] & groups["test"]
    )
    source_stats = []
    for record in records:
        st = (RAW / record["source"]).stat()
        source_stats.append(
            {"source": record["source"], "size": st.st_size, "mtime_ns": st.st_mtime_ns}
        )
    prepared = OUT / "prepared.json"
    cached = json.loads(prepared.read_text()) if prepared.exists() else {}
    reusable = (
        cached.get("dataset_sha256") == digest(DATA / "dataset.json")
        and cached.get("source_stats") == source_stats
        and (OUT / "input_identities.json").exists()
        and cached.get("identities_sha256") == digest(OUT / "input_identities.json")
    )

    def identity(record):
        return {"image": record["image"], "sha256": digest(RAW / record["source"])}

    if reusable:
        identities = json.loads((OUT / "input_identities.json").read_text())
        print("PREPARED CACHE HIT: all source sizes and modification times unchanged", flush=True)
    else:
        with ThreadPoolExecutor(max_workers=4) as pool:
            identities = []
            for value in pool.map(identity, records):
                identities.append(value)
                if len(identities) % 1024 == 0:
                    print("HASH", len(identities), "/", len(records), flush=True)
    dump(OUT / "input_identities.json", identities)
    dump(
        prepared,
        {
            "dataset_sha256": digest(DATA / "dataset.json"),
            "identities_sha256": digest(OUT / "input_identities.json"),
            "source_stats": source_stats,
            "reuse_policy": "Reuse source SHA256 only when every source path, byte size and mtime matches the previous completed preparation; changing any of them rehashes all images.",
        },
    )
    classifier = OUT / "helmet_hog.svm"
    original = MODELS / "helmet_hog.svm"
    if classifier.exists():
        assert digest(classifier) == digest(original)
    else:
        shutil.copy2(original, classifier)
    dump(
        OUT / "protocol.json",
        {
            "architecture": VERSION,
            "input_side": SIDE,
            "seed": 42,
            "max_detections": 0,
            "counts": {
                s: {"images": len(rs), "heads": sum(len(r["objects"]) for r in rs)}
                for s, rs in splits.items()
            },
            "training": "All 5924 original train images, including frames with >3 heads. Head labels collapsed to one object class; helmet labels never used by the neural loss. Frozen ImageNet MobileNetV3-Small backbone; self-implemented top-down neck and CenterNet-style heat/size/offset heads. Cached frozen features, no test features used in training.",
            "initialization": "torchvision MobileNet_V3_Small_Weights.IMAGENET1K_V1, not pretrained on this helmet dataset. External pretraining is additional data; its overlap with internet-derived test images has not been audited.",
            "selection": "Checkpoint, head confidence and NMS IoU chosen on all 1693 original validation images. Frozen pure spatial-HOG SVM. SVM decision thresholds chosen on validation detections only. Configuration and hashes frozen before test.",
            "classifier": "Frozen C++ spatial HOG64/cell8 SVM, trained on 4708 old train frames; features normalized by 7. Neural model outputs only head boxes and objectness, never helmet class.",
            "comparison": "Compare the common 688-frame subset and all 847 test images. Hybrid is unlimited; classical baselines allow up to three boxes. Training scopes differ.",
            "limits": "Inference can produce zero or many boxes; no count cap or top-k truncation. A fixed .01 heatmap decoding floor is an efficiency floor, followed by validation confidence threshold and NMS. Training uses original source-export 640x640 images; existing aspect stretch cannot be undone. Existing test was repeatedly inspected in earlier experiments, so comparison is exploratory, not a new independent holdout.",
            "scene_split_verified": False,
            "inferred_group_overlap": False,
            "dataset_sha256": digest(DATA / "dataset.json"),
            "input_identities_sha256": digest(OUT / "input_identities.json"),
            "torch": torch.__version__,
            "device": "cpu",
            "sources": {
                "mobilenet": "https://docs.pytorch.org/vision/stable/models/generated/torchvision.models.mobilenet_v3_small.html",
                "centernet": "https://arxiv.org/abs/1904.07850",
            },
            "implementation": "PyTorch/torchvision CPU for backbone and autograd; custom detector neck, targets, focal/regression loss, decoder and NumPy NMS. Backbone outputs round through float16 before the trainable neck in both cache and live inference. Contiguous minibatches shuffled as blocks each epoch to reduce HDD seeks; sorted hashed image names mix source groups. C++23 spatial HOG/LinearSVM for classifying PGM head crops; no OpenCV.",
        },
    )
    return splits


def cache_features(model, records, name):
    folder = OUT / "features" / name
    folder.mkdir(parents=True, exist_ok=True)
    backbone = OUT / "imagenet_backbone.pt"
    if not backbone.exists():
        torch.save(model.backbone.state_dict(), backbone)
    identity = hashlib.sha256(
        (
            digest(backbone)
            + digest(OUT / "input_identities.json")
            + str(SIDE)
            + torch.__version__
            + digest(ROOT / "src/head_network.py")
            + json.dumps([r["image"] for r in records])
        ).encode()
    ).hexdigest()
    receipt = folder / "receipt.json"
    paths = [folder / f"level{i}.npy" for i in range(4)]
    if (
        receipt.exists()
        and json.loads(receipt.read_text())["identity"] == identity
        and all(p.exists() for p in paths)
    ):
        print("CACHE HIT", name, len(records), flush=True)
        return [np.load(p, mmap_mode="r") for p in paths]
    arrays = None
    started = time.monotonic()
    model.eval()
    with torch.inference_mode(), ThreadPoolExecutor(max_workers=4) as pool:

        def load(record):
            with Image.open(RAW / record["source"]) as image:
                return letterbox(image, SIDE)[0]

        for begin in range(0, len(records), 16):
            images = torch.stack(list(pool.map(load, records[begin : begin + 16])))
            features = model.features(images)
            if arrays is None:
                arrays = [
                    np.lib.format.open_memmap(
                        p.with_suffix(".tmp.npy"),
                        mode="w+",
                        dtype=np.float16,
                        shape=(len(records), *feature.shape[1:]),
                    )
                    for p, feature in zip(paths, features)
                ]
            for array, feature in zip(arrays, features):
                array[begin : begin + len(images)] = feature.numpy().astype(np.float16)
            if begin % 256 == 0 or begin + 16 >= len(records):
                print("CACHE", name, min(begin + 16, len(records)), "/", len(records), flush=True)
    for path, array in zip(paths, arrays):
        array.flush()
        path.with_suffix(".tmp.npy").replace(path)
    dump(
        receipt,
        {
            "identity": identity,
            "images": len(records),
            "shapes": [list(a.shape) for a in arrays],
            "seconds": time.monotonic() - started,
            "frozen_backbone_sha256": digest(backbone),
        },
    )
    del arrays
    return [np.load(p, mmap_mode="r") for p in paths]


def batch_targets(records):
    values = []
    for r in records:
        # Source images match the dimensions in the existing processed manifest.
        ratio = min(SIDE / r["width"], SIDE / r["height"])
        w, h = round(r["width"] * ratio), round(r["height"] * ratio)
        transform = (w / r["width"], h / r["height"], (SIDE - w) // 2, (SIDE - h) // 2)
        values.append(targets([o["box"] for o in r["objects"]], transform, SIDE))
    return tuple(torch.from_numpy(np.stack([v[i] for v in values])) for i in range(3))


def cached_batch(arrays, indices):
    return [torch.from_numpy(np.asarray(a[indices], dtype=np.float32)) for a in arrays]


def scan(model, records, arrays=None, batch=16):
    predictions = {}
    model.eval()
    with torch.inference_mode():
        for begin in range(0, len(records), batch):
            rows = records[begin : begin + batch]
            transforms, sizes, images = [], [], []
            for r in rows:
                ratio = min(SIDE / r["width"], SIDE / r["height"])
                w, h = round(r["width"] * ratio), round(r["height"] * ratio)
                transforms.append(
                    (w / r["width"], h / r["height"], (SIDE - w) // 2, (SIDE - h) // 2)
                )
                sizes.append((r["width"], r["height"]))
                if arrays is None:
                    with Image.open(RAW / r["source"]) as image:
                        images.append(letterbox(image, SIDE)[0])
            output = (
                model.neck(cached_batch(arrays, slice(begin, begin + len(rows))))
                if arrays is not None
                else model(torch.stack(images))
            )
            for r, boxes in zip(rows, decode(output, transforms, sizes)):
                predictions[r["image"]] = boxes
    return predictions


def filter_heads(predictions, confidence, nms_iou):
    return {
        key: nms([r for r in rows if r["head_score"] >= confidence], nms_iou)
        for key, rows in predictions.items()
    }


def select_head(records, raw):
    best, curve = None, []
    for iou in [0.3, 0.5]:
        for confidence in [0.02, 0.04, 0.06, 0.08, 0.1, 0.15, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8]:
            metric = ap_metrics(records, filter_heads(raw, confidence, iou))
            row = {"confidence": confidence, "nms_iou": iou, "head": metric}
            curve.append(row)
            if best is None or (metric["f1"], metric["precision"]) > (
                best["head"]["f1"],
                best["head"]["precision"],
            ):
                best = row
    return best, curve


def classifier_scores(records, proposals, name, binary=CLI, models=OUT, gray_root=DATA):
    OUT.mkdir(parents=True, exist_ok=True)
    manifest = OUT / (name + ".rois")
    output = OUT / (name + ".scores.tsv")
    lines = []
    for r in records:
        boxes = proposals[r["image"]]
        values = [json.dumps(str(gray_root / r["image"])), str(len(boxes))]
        values += [str(v) for d in boxes for v in d["box"]]
        lines.append(" ".join(values) + "\n")
    manifest.write_text("".join(lines))
    with (OUT / (name + ".features.log")).open("w") as log:
        subprocess.run(
            list(map(str, [binary, "score", manifest, models / "helmet_hog.svm", output])),
            check=True,
            stderr=log,
        )
    result = {key: [dict(d) for d in ds] for key, ds in proposals.items()}
    seen = set()
    for line in output.read_text().splitlines():
        image, index, hog = line.split()
        i, j = int(image), int(index)
        if (i, j) in seen:
            raise ValueError("Duplicate classifier score")
        seen.add((i, j))
        row = result[records[i]["image"]][j]
        row["hog_score"] = float(hog)
    assert len(seen) == sum(map(len, result.values()))
    return result


def classify(rows, descriptor, threshold):
    return {
        key: [
            {
                **d,
                "helmet_score": d[descriptor + "_score"],
                "label": 1 if d[descriptor + "_score"] >= threshold else -1,
            }
            for d in values
        ]
        for key, values in rows.items()
    }


def select_classifiers(records, rows):
    selected, curve = {}, []
    for descriptor in ["hog"]:
        scores = np.array([d[descriptor + "_score"] for values in rows.values() for d in values])
        thresholds = (
            np.unique(np.r_[0, np.quantile(scores, np.linspace(0, 1, 31))])
            if len(scores)
            else [0.0]
        )
        best = None
        for threshold in thresholds:
            pred = classify(rows, descriptor, float(threshold))
            a, b = ap_metrics(records, pred, 1), ap_metrics(records, pred, -1)
            row = {
                "descriptor": descriptor,
                "threshold": float(threshold),
                "macro_detection_f1": (a["f1"] + b["f1"]) / 2,
                "map50": (a["ap"] + b["ap"]) / 2,
            }
            curve.append(row)
            if best is None or (row["macro_detection_f1"], row["map50"]) > (
                best["macro_detection_f1"],
                best["map50"],
            ):
                best = row
        selected[descriptor] = best
    return selected, curve


def load_model(folder=MODELS):
    checkpoint = torch.load(folder / "head.pt", map_location="cpu", weights_only=True)
    if checkpoint["architecture"] != VERSION:
        raise ValueError("Unknown neural head architecture")
    model = HeadLocalizer()
    model.load_state_dict(checkpoint["state_dict"])
    return model.eval()


def save_model(model, path, epoch):
    torch.save(
        {"architecture": VERSION, "epoch": epoch, "side": SIDE, "state_dict": model.state_dict()},
        path,
    )


def check_training_recipe(epochs, batch):
    recipe = {
        "schema": "HYBRID_FROZEN_BACKBONE_BLOCKS_V1",
        "dataset_sha256": digest(DATA / "dataset.json"),
        "input_identities_sha256": digest(OUT / "input_identities.json"),
        "network_source_sha256": digest(ROOT / "src/head_network.py"),
        "trainer_source_sha256": digest(ROOT / "src/train_hybrid.py"),
        "epochs": epochs,
        "batch": batch,
        "torch": torch.__version__,
    }
    path = OUT / "training_recipe.json"
    if path.exists():
        if json.loads(path.read_text()) != recipe:
            raise ValueError(
                "Resume inputs/source/schedule differ. Preserve the existing experiment and start in a fresh artifacts/hybrid directory."
            )
    elif (OUT / "last.pt").exists():
        raise ValueError(
            "Checkpoint has no input/source recipe receipt; preserve it and start a fresh experiment."
        )
    else:
        dump(path, recipe)


def train(epochs=12, batch=16):
    splits = prepare()
    check_training_recipe(epochs, batch)
    # Select on validation only.
    model = HeadLocalizer(pretrained=True)
    arrays = cache_features(model, splits["train"], "train")
    validation = cache_features(model, splits["val"], "val")
    optimizer = torch.optim.AdamW(model.neck.parameters(), lr=0.001, weight_decay=0.0001)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs, eta_min=0.00005)
    start_epoch, history, best = 0, [], None
    resume = OUT / "last.pt"
    if resume.exists():
        state = torch.load(resume, map_location="cpu", weights_only=True)
        if state["epochs"] != epochs or state["dataset_sha256"] != digest(DATA / "dataset.json"):
            raise ValueError(
                "Existing neural run uses different schedule/data; use a separate output directory"
            )
        model.load_state_dict(state["model"])
        optimizer.load_state_dict(state["optimizer"])
        scheduler.load_state_dict(state["scheduler"])
        start_epoch, history, best = state["epoch"], state["history"], state["best"]
        torch.set_rng_state(state["torch_rng"])
    for epoch in range(start_epoch, epochs):
        model.train()
        length = len(splits["train"])
        starts = np.random.default_rng(42 + epoch).permutation(np.arange(0, length, batch))
        totals = Counter()
        started = time.monotonic()
        for step, begin in enumerate(starts):
            end = min(length, begin + batch)
            ids = range(begin, end)
            optimizer.zero_grad(set_to_none=True)
            value, parts = loss(
                model.neck(cached_batch(arrays, slice(begin, end))),
                batch_targets([splits["train"][i] for i in ids]),
            )
            if not torch.isfinite(value):
                raise RuntimeError("Nonfinite neural training loss")
            value.backward()
            torch.nn.utils.clip_grad_norm_(model.neck.parameters(), 10.0)
            optimizer.step()
            totals.update({k: v * len(ids) for k, v in parts.items()})
            if step % 64 == 0:
                print(
                    "TRAIN",
                    epoch + 1,
                    min((step + 1) * batch, length),
                    "/",
                    length,
                    "loss",
                    float(value.detach()),
                    flush=True,
                )
        scheduler.step()
        record = {
            "epoch": epoch + 1,
            "seconds": time.monotonic() - started,
            "loss": {k: v / length for k, v in totals.items()},
            "lr": scheduler.get_last_lr()[0],
        }
        # Full validation every three epochs.
        if (epoch + 1) % 3 == 0 or epoch + 1 == epochs:
            predictions = scan(model, splits["val"], validation)
            selected, curve = select_head(splits["val"], predictions)
            record["validation"] = selected
            dump(OUT / f"validation_epoch{epoch + 1}.json", curve)
            if best is None or (selected["head"]["f1"], selected["head"]["precision"]) > (
                best["head"]["f1"],
                best["head"]["precision"],
            ):
                best = {**selected, "epoch": epoch + 1}
                save_model(model, OUT / "head.pt", epoch + 1)
                dump(OUT / "proposals_val_raw.json", predictions)
        history.append(record)
        torch.save(
            {
                "model": model.state_dict(),
                "optimizer": optimizer.state_dict(),
                "scheduler": scheduler.state_dict(),
                "epoch": epoch + 1,
                "epochs": epochs,
                "history": history,
                "best": best,
                "torch_rng": torch.get_rng_state(),
                "dataset_sha256": digest(DATA / "dataset.json"),
            },
            resume,
        )
        dump(OUT / "training_log.json", history)
        print("EPOCH", json.dumps(record), flush=True)
    print("HEAD SELECTED", json.dumps(best), flush=True)
    raw = json.loads((OUT / "proposals_val_raw.json").read_text())
    proposals = filter_heads(raw, best["confidence"], best["nms_iou"])
    rows = classifier_scores(splits["val"], proposals, "val")
    classifiers, curve = select_classifiers(splits["val"], rows)
    dump(OUT / "classifier_selection.json", {"selected": classifiers, "curve": curve})
    config = {
        "hybrid": True,
        "architecture": VERSION,
        "side": SIDE,
        "max_detections": 0,
        "head": best,
        "classifiers": classifiers,
        "primary_descriptor": "hog",
        "dataset_sha256": digest(DATA / "dataset.json"),
        "scene_split_verified": False,
    }
    dump(OUT / "config.json", config)
    dump(
        OUT / "validation_selection_frozen.json",
        {
            "config_sha256": digest(OUT / "config.json"),
            "head_sha256": digest(OUT / "head.pt"),
            "hog_sha256": digest(OUT / "helmet_hog.svm"),
            "frozen_at_utc": __import__("datetime")
            .datetime.now(__import__("datetime").timezone.utc)
            .isoformat(),
            "test_not_evaluated_in_selection": True,
        },
    )
    for descriptor in ["hog"]:
        pred = classify(rows, descriptor, classifiers[descriptor]["threshold"])
        dump(OUT / f"predictions_val_{descriptor}.json", pred)
        dump(OUT / f"metrics_val_{descriptor}.json", evaluate(splits["val"], pred))
    del arrays, validation
    evaluate_test(splits["test"])


def evaluate_test(records=None):
    config = json.loads((OUT / "config.json").read_text())
    frozen = json.loads((OUT / "validation_selection_frozen.json").read_text())
    assert digest(OUT / "config.json") == frozen["config_sha256"]
    assert digest(OUT / "head.pt") == frozen["head_sha256"]
    if records is None:
        records = sorted(
            (r for r in json.loads((DATA / "dataset.json").read_text()) if r["split"] == "test"),
            key=lambda r: r["image"],
        )
    started = time.monotonic()
    raw = scan(load_model(OUT), records)
    dump(OUT / "proposals_test_raw.json", raw)
    proposals = filter_heads(raw, config["head"]["confidence"], config["head"]["nms_iou"])
    rows = classifier_scores(records, proposals, "test")
    bounded_keys = {
        r["image"]
        for r in json.loads((ROOT / "data/processed_top3/dataset.json").read_text())
        if r["split"] == "test"
    }
    bounded = [r for r in records if r["image"] in bounded_keys]
    comparison = {
        name: json.loads((ROOT / "reports" / name / "metrics_test.json").read_text())
        for name in ["improved", "roi"]
    }
    old_all = json.loads((ROOT / "reports/roi/comparison_all_test.json").read_text())
    comparison_all = {name: old_all[name] for name in ["improved", "roi"]}
    for descriptor in ["hog"]:
        pred = classify(rows, descriptor, config["classifiers"][descriptor]["threshold"])
        limited = {key: ds for key, ds in pred.items() if key in bounded_keys}
        metric = evaluate(bounded, limited)
        allmetric = evaluate(records, pred)
        dump(OUT / f"predictions_test_{descriptor}.json", pred)
        dump(OUT / f"metrics_test_{descriptor}.json", metric)
        dump(OUT / f"metrics_all_test_{descriptor}.json", allmetric)
        comparison["hybrid_" + descriptor] = metric
        comparison_all["hybrid_" + descriptor] = allmetric
        print("TEST", descriptor, json.dumps(metric), flush=True)
    dump(OUT / "comparison.json", comparison)
    dump(OUT / "comparison_all_test.json", comparison_all)
    dump(
        OUT / "box_histogram.json",
        {
            "bounded": dict(Counter(len(proposals[r["image"]]) for r in bounded)),
            "all": dict(Counter(map(len, proposals.values()))),
        },
    )
    dump(
        OUT / "test_run.json",
        {
            "images": len(records),
            "bounded_images": len(bounded),
            "seconds": time.monotonic() - started,
            "configuration_frozen_before_test": True,
        },
    )
    subprocess.run([sys.executable, str(ROOT / "scripts/verify_baselines.py")], check=True)
    print("HYBRID COMPLETE", flush=True)


def infer_image(model, original, config, models=MODELS, binary=CLI):
    original = original.convert("RGB")
    scale = min(1.0, 640 / max(original.size))
    working = (
        original.resize(
            tuple(max(1, round(v * scale)) for v in original.size), Image.Resampling.BILINEAR
        )
        if scale < 1
        else original.copy()
    )
    tensor, transform = letterbox(working, SIDE)
    with torch.inference_mode():
        proposals = decode(model(tensor[None]), [transform], [working.size])[0]
    proposals = nms(
        [d for d in proposals if d["head_score"] >= config["head"]["confidence"]],
        config["head"]["nms_iou"],
    )
    with tempfile.TemporaryDirectory() as temporary:
        folder = Path(temporary)
        working.convert("L").save(folder / "input.pgm")
        manifest = folder / "input.rois"
        manifest.write_text(
            " ".join(
                [
                    json.dumps(str(folder / "input.pgm")),
                    str(len(proposals)),
                    *[str(v) for row in proposals for v in row["box"]],
                ]
            )
            + "\n"
        )
        subprocess.run(
            list(
                map(
                    str,
                    [binary, "score", manifest, models / "helmet_hog.svm", folder / "scores.tsv"],
                )
            ),
            check=True,
            capture_output=True,
        )
        scores = (folder / "scores.tsv").read_text().splitlines()
        assert len(scores) == len(proposals)
        descriptor = "hog"
        threshold = config["classifiers"][descriptor]["threshold"]
        sx, sy = original.width / working.width, original.height / working.height
        for row, line in zip(proposals, scores):
            _, _, hog = line.split()
            score = float(hog)
            row["helmet_score"], row["label"] = score, 1 if score >= threshold else -1
            row["box"] = [v * (sx if i % 2 == 0 else sy) for i, v in enumerate(row["box"])]
    return proposals


def predict(args):
    config = json.loads((args.models / "config.json").read_text())
    model = load_model(args.models)
    with Image.open(args.image) as opened:
        original = opened.convert("RGB")
    descriptor = "hog"
    binary = args.binary if args.binary.name == "hybrid_features_cli" else CLI
    proposals = infer_image(model, original, config, args.models, binary)
    draw = ImageDraw.Draw(original)
    for row in proposals:
        x, y, w, h = row["box"]
        draw.rectangle(
            [x, y, x + w, y + h], outline="lime" if row["label"] == 1 else "red", width=2
        )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    original.save(args.output)
    dump(
        args.output.with_suffix(".json"),
        {
            "detections": proposals,
            "architecture": VERSION,
            "max_detections": 0,
            "descriptor": descriptor,
            "threshold": config["classifiers"][descriptor]["threshold"],
        },
    )
    print("Saved", args.output)


def evaluate_config(args):
    config = json.loads((args.models / "config.json").read_text())
    records = sorted(
        (
            r
            for r in json.loads((args.data / "dataset.json").read_text())
            if r["split"] == args.split
        ),
        key=lambda r: r["image"],
    )
    raw = scan(load_model(args.models), records)
    proposals = filter_heads(raw, config["head"]["confidence"], config["head"]["nms_iou"])
    rows = classifier_scores(
        records,
        proposals,
        "public_" + args.split,
        binary=args.binary,
        models=args.models,
        gray_root=args.data,
    )
    descriptor = config["primary_descriptor"]
    pred = classify(rows, descriptor, config["classifiers"][descriptor]["threshold"])
    dump(args.output / f"predictions_{args.split}_plain.json", pred)
    dump(
        args.output / f"metrics_{args.split}.json",
        {
            "split": args.split,
            "scene_split_verified": False,
            "metrics": {"plain": evaluate(records, pred)},
        },
    )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--threads", type=int, default=4)
    subs = parser.add_subparsers(dest="command", required=True)
    p = subs.add_parser("train")
    p.add_argument("--epochs", type=int, default=12)
    p.add_argument("--batch", type=int, default=16)
    subs.add_parser("test")
    p = subs.add_parser("predict")
    p.add_argument("--image", type=Path, required=True)
    p.add_argument("--models", type=Path, default=MODELS)
    p.add_argument("--binary", type=Path, default=CLI)
    p.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    setup(args.threads)
    if args.command == "train":
        if args.epochs < 1 or args.batch < 1:
            parser.error("epochs and batch must be positive")
        train(args.epochs, args.batch)
    elif args.command == "test":
        evaluate_test()
    else:
        predict(args)


if __name__ == "__main__":
    main()
