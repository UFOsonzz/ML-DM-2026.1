"""C++ training, train-only mining, validation selection and held-out evaluation."""
import argparse
import hashlib
import json
import os
import shlex
from pathlib import Path
import subprocess
import tempfile
import time
from PIL import Image, ImageDraw
import numpy as np
from preprocess import overlap, save_crop

ROOT = Path(__file__).resolve().parents[1]
DETECTION_CACHE = None


def invoke(binary, *args):
    result = subprocess.run([str(binary), *map(str, args)], text=True, capture_output=True)
    if result.returncode:
        raise RuntimeError(f"C++ {args[0]} failed: {result.stderr.strip()}")
    return result.stdout


def detections(binary, frame, head, classifier, mode, threshold=0, max_detections=0, geometry=None, rgb_path=None):
    if max_detections < 0:
        raise ValueError("Detection cap must be nonnegative")
    if geometry is not None and geometry.get("enhanced"):
        if mode != "plain" or rgb_path is None:
            raise ValueError("Enhanced model requires plain mode and RGB input")
        from train_enhanced import detect
        executable = Path(binary) if Path(binary).name == "enhanced_cli" else Path(binary).parent/"enhanced_cli"
        result = detect(executable, Path(frame), Path(rgb_path), Path(head).parent)
        return result[:max_detections] if max_detections else result
    if geometry is not None and geometry.get("roi"):
        if mode != "plain":
            raise ValueError("ROI model uses plain classifier features")
        if rgb_path is None:
            raise ValueError("ROI detection requires the RGB PPM input, not grayscale alone")
        text = invoke(Path(binary).parent/"roi_cli", "detect", frame, rgb_path, head, classifier, threshold)
        result=[]
        for row in text.splitlines():
            values=list(map(float,row.split()))
            result.append({"box":values[:4],"head_score":values[4],"helmet_score":values[5],"label":int(values[6])})
        return result[:max_detections] if max_detections else result
    if geometry is not None:
        text = invoke(binary, "detect", frame, head, classifier, mode, threshold, geometry["min_head"], geometry["max_head"], max_detections, ",".join(map(str, geometry["aspect_ratios"])))
        result = []
        for row in text.splitlines():
            values = list(map(float, row.split()))
            result.append({"box": values[:4], "head_score": values[4], "helmet_score": values[5], "label": int(values[6])})
        return result
    cache = None
    if DETECTION_CACHE is not None:
        identity = hashlib.sha256()
        for path in (binary, frame, head, classifier):
            identity.update(hashlib.sha256(Path(path).read_bytes()).digest())
        identity.update(f"{mode}:{threshold}".encode())
        cache = DETECTION_CACHE / (identity.hexdigest()+".json")
        if cache.exists():
            return sorted(json.loads(cache.read_text()), key=lambda d: -d["head_score"])[:max_detections or None]
    if DETECTION_CACHE is None:
        text = invoke(binary, "detect", frame, head, classifier, mode, threshold)
    else:
        head_key = hashlib.sha256()
        for path in (binary, frame, head):
            head_key.update(hashlib.sha256(Path(path).read_bytes()).digest())
        head_key.update(str(threshold).encode())
        proposal = DETECTION_CACHE / (head_key.hexdigest()+".proposals")
        if not proposal.exists():
            proposer = Path(binary).parent / "propose_cli"
            if proposer.exists():
                raw = invoke(proposer, frame, head, threshold)
            else:
                raw = invoke(binary, "detect", frame, head, head, "plain", threshold)
            proposal.parent.mkdir(parents=True, exist_ok=True)
            proposal.write_text("".join(" ".join(row.split()[:5])+"\n" for row in raw.splitlines()))
        if mode == "plain" and Path(head).resolve() == Path(classifier).resolve():
            text = "".join(line+" 0 0\n" for line in proposal.read_text().splitlines())
        else:
            text = invoke(binary, "rescore", frame, head, classifier, mode, proposal)
    result = []
    for row in text.splitlines():
        values = list(map(float, row.split()))
        result.append({"box": values[:4], "head_score": values[4], "helmet_score": values[5], "label": int(values[6])})
    if cache is not None:
        cache.parent.mkdir(parents=True, exist_ok=True)
        cache.write_text(json.dumps(result))
    return sorted(result, key=lambda d: -d["head_score"])[:max_detections or None]


def cached_features(binary, manifest, mode, head, directory):
    key = hashlib.sha256(Path(manifest).read_bytes() + str(Path(manifest).resolve()).encode() + mode.encode() + (Path(head).read_bytes() if mode != "plain" else b"") + hashlib.sha256(Path(binary).read_bytes()).digest()).hexdigest()
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / f"{key}.hog"
    if not path.exists():
        temporary = path.with_suffix(".tmp")
        invoke(binary, "extract", manifest, temporary, mode, head)
        temporary.replace(path)
    return path


def fit_cached(binary, manifest, model, cost, mode="plain", head="unused"):
    print(f"Training {Path(model).name}: C={cost}, mode={mode}", flush=True)
    cache = cached_features(binary, manifest, mode, head, Path(model).parent / "features")
    receipt = Path(str(model)+".fit.json")
    identity = {"features": cache.name, "cost": cost}
    if Path(model).exists() and receipt.exists():
        previous = json.loads(receipt.read_text())
        if previous["identity"] == identity and previous.get("model_sha256") == hashlib.sha256(Path(model).read_bytes()).hexdigest():
            return previous["result"]
    result = json.loads(invoke(binary, "fit", cache, model, cost))
    receipt.write_text(json.dumps({"identity": identity, "result": result, "model_sha256": hashlib.sha256(Path(model).read_bytes()).hexdigest()}, indent=2))
    print(json.dumps(result), flush=True)
    return result


def classification(binary, manifest, model, mode, head):
    rows = [list(map(float, row.split())) for row in invoke(binary, "score", cached_features(binary, manifest, mode, head, Path(model).parent / "features"), model).splitlines()]
    scores = np.asarray(rows)
    y, pred = scores[:, 0] > 0, scores[:, 1] >= 0
    tp, fp, fn = int((y & pred).sum()), int((~y & pred).sum()), int((y & ~pred).sum())
    return {"accuracy": float((y == pred).mean()), "f1": 2*tp/max(1, 2*tp+fp+fn), "samples": len(rows)}


def ap_metrics(records, predictions, label=None, threshold=.5, size=None):
    truths = {}
    ignored = {}
    for record in records:
        relevant = [o for o in record["objects"] if label is None or o["label"] == label]
        truths[record["image"]] = [o for o in relevant if size is None or size[0] <= max(o["box"][2:]) < size[1]]
        ignored[record["image"]] = [o for o in relevant if size is not None and not size[0] <= max(o["box"][2:]) < size[1]]
    count = sum(map(len, truths.values()))
    scored = [(d["head_score"], key, d) for key, ds in predictions.items() for d in ds if label is None or d["label"] == label]
    scored.sort(key=lambda row: row[0], reverse=True)
    used = {key: set() for key in truths}
    tp, fp, matched_ious = [], [], []
    for _, key, detection in scored:
        eligible = [(overlap(detection["box"], obj["box"]), i) for i, obj in enumerate(truths[key]) if i not in used[key]]
        best_iou, index = max(eligible, default=(0, -1))
        hit = best_iou >= threshold
        if not hit and any(overlap(detection["box"], obj["box"]) >= threshold for obj in ignored[key]):
            continue
        tp.append(int(hit)); fp.append(int(not hit))
        if hit:
            used[key].add(index); matched_ious.append(best_iou)
    ctp, cfp = np.cumsum(tp), np.cumsum(fp)
    recall = ctp/max(count, 1)
    precision = ctp/np.maximum(ctp+cfp, 1)
    ap = None if count == 0 else float(np.mean([max(precision[recall >= level], default=0) for level in np.linspace(0, 1, 101)]))
    total_tp, total_fp = sum(tp), sum(fp)
    return {"ap": ap, "precision": total_tp/max(1, total_tp+total_fp), "recall": total_tp/max(1, count), "f1": 2*total_tp/max(1, count+total_tp+total_fp), "tp": total_tp, "fp": total_fp, "fn": count-total_tp, "gt": count, "mean_matched_iou": float(np.mean(matched_ious)) if matched_ious else None}


def evaluate(records, predictions):
    report = {"head": ap_metrics(records, predictions), "helmet": ap_metrics(records, predictions, 1), "no_helmet": ap_metrics(records, predictions, -1)}
    report["map50"] = float(np.mean([report[k]["ap"] for k in ("helmet", "no_helmet") if report[k]["ap"] is not None])) if any(report[k]["ap"] is not None for k in ("helmet", "no_helmet")) else None
    aps = [ap_metrics(records, predictions, label, threshold)["ap"] for threshold in np.arange(.5, .96, .05) for label in (1, -1)]
    report["map50_95"] = float(np.mean([v for v in aps if v is not None])) if any(v is not None for v in aps) else None
    report["head_by_size"] = {name: ap_metrics(records, predictions, size=limits) for name, limits in {"small_lt32": (0, 32), "medium_32_96": (32, 96), "large_ge96": (96, float("inf"))}.items()}
    by_image = {r["image"]: r for r in records}
    report["background_false_positives_iou_lt_0_1"] = sum(max((overlap(d["box"], o["box"]) for o in by_image[k]["objects"]), default=0) < .1 for k, ds in predictions.items() for d in ds)
    report["unknown"] = sum(d["label"] == 0 for ds in predictions.values() for d in ds)
    return report


def absolute_manifest(source, destination):
    lines = []
    for row in source.read_text().splitlines():
        label, filename = shlex.split(row)
        path = (source.parent / filename).resolve()
        lines.append(f'{label} "{path}"\n')
    destination.write_text("".join(lines))


def train(args):
    global DETECTION_CACHE
    DETECTION_CACHE = args.output.resolve()/"detection_cache"
    data, out, binary = args.data.resolve(), args.output.resolve(), args.binary.resolve()
    if out.exists() and not args.resume:
        raise ValueError("Training output exists; use --resume or a fresh directory")
    out.mkdir(parents=True, exist_ok=True)
    records = json.loads((data / "dataset.json").read_text())
    logs = []
    best = None
    for index, cost in enumerate(args.costs):
        candidate = out / f"head_candidate{index}.svm"
        fitting = fit_cached(binary, data / "train_head.txt", candidate, cost)
        metrics = classification(binary, data / "val_head.txt", candidate, "plain", candidate)
        logs.append({"stage": "head_selection", "c": cost, "fit": fitting, "validation": metrics})
        if best is None or metrics["f1"] > best[0]:
            best = metrics["f1"], cost, candidate
    head = out / "head.svm"
    head.write_bytes(best[2].read_bytes())
    head_manifest, helmet_manifest = out / "train_head.txt", out / "train_helmet.txt"
    absolute_manifest(data / "train_head.txt", head_manifest)
    absolute_manifest(data / "train_helmet.txt", helmet_manifest)
    # All mining and detector ROI augmentation use training frames only.
    # Ground-truth crops remain as fallback for heads missed by the detector.
    mined = out / "mined"
    mined.mkdir(exist_ok=True)
    train_records = [r for r in records if r["split"] == "train"]
    groups = sorted({r["group"] for r in train_records})
    folds = min(args.folds, len(groups))
    if folds < 2:
        raise ValueError("At least two training groups/folds are required for OOF proposals")
    group_fold = {group: index % folds for index, group in enumerate(groups)}
    stem_fold = {Path(r["image"]).stem: group_fold[r["group"]] for r in train_records}
    fold_models = []
    original_rows = [shlex.split(line) for line in head_manifest.read_text().splitlines()]
    for fold in range(folds):
        fold_manifest = out / f"head_fold{fold}.txt"
        rows = [(label, name) for label, name in original_rows if stem_fold[Path(name).stem.split("_")[0]] != fold]
        fold_manifest.write_text("".join(f'{label} "{name}"\n' for label, name in rows))
        fold_model = out / f"head_fold{fold}.svm"
        fitting = fit_cached(binary, fold_manifest, fold_model, best[1])
        logs.append({"stage": "oof_head", "fold": fold, "fit": fitting})
        fold_models.append(fold_model)
    negatives, matched = 0, 0
    mining_records = train_records
    if args.mining_limit and len(train_records) > args.mining_limit:
        import random
        rng = random.Random(42)
        grouped = {g: [r for r in train_records if r["group"] == g] for g in groups}
        for batch in grouped.values(): rng.shuffle(batch)
        mining_records = []
        while len(mining_records) < args.mining_limit:
            for group in groups:
                if grouped[group] and len(mining_records) < args.mining_limit:
                    mining_records.append(grouped[group].pop())
    for record_index, record in enumerate(mining_records):
        if record_index % 50 == 0:
            print(f"OOF mining {record_index}/{len(mining_records)} frames", flush=True)
        proposer = fold_models[group_fold[record["group"]]]
        candidates = detections(binary, data / record["image"], proposer, proposer, "plain", 0)
        with Image.open(data / record["image"]) as source:
            im = source.convert("L")
        local_negatives = 0
        for d in candidates:
            overlaps = [(overlap(d["box"], o["box"]), o) for o in record["objects"]]
            score, target = max(overlaps, key=lambda item: item[0], default=(0, None))
            if score < .1 and local_negatives < args.hard_negatives:
                path = mined / f"negative{negatives}.pgm"
                save_crop(im, d["box"], path)
                with head_manifest.open("a") as f:
                    f.write(f'-1 "{path}"\n')
                negatives += 1; local_negatives += 1
            elif score >= .5:
                path = mined / f"matched{matched}.pgm"
                save_crop(im, d["box"], path)
                with helmet_manifest.open("a") as f:
                    f.write(f'{target["label"]} "{path}"\n')
                matched += 1
    refit = fit_cached(binary, head_manifest, head, best[1])
    logs.append({"stage": "head_hard_negative_refit", "mining_frames": len(mining_records), "mined": negatives, "matched_classifier_rois": matched, "fit": refit})
    config = {"schema": 1, "hog": {"window": 64, "cell": 8, "bins": 9, "block": 2, "features": 1764, "normalization": "L2-Hys", "spatial_interpolation": False}, "head_c": best[1], "attention_epsilon": .2, "hard_threshold": .5, "hard_expand": .15, "unknown_margin": .15, "min_head": 24, "max_head": 256, "pyramid_step": 1.2, "nms_iou": .3, "scene_split_verified": json.loads((data / "summary.json").read_text())["scene_split_verified"], "roi_training": f"ground truth plus {folds}-fold group OOF matched detector ROIs; attention uses final frozen head", "modes": {}}
    validation = [r for r in records if r["split"] == "val"]
    print("Selecting detector threshold on validation", flush=True)
    val_proposals = {r["image"]: detections(binary, data/r["image"], head, head, "plain", min(args.thresholds)) for r in validation}
    threshold_scores = [(ap_metrics(validation, {key: [d for d in ds if d["head_score"] >= t] for key, ds in val_proposals.items()})["f1"], t) for t in args.thresholds]
    best_threshold = max(threshold_scores, key=lambda row: row[0])
    for mode in args.modes:
        best_classifier = None
        for index, cost in enumerate(args.costs):
            model = out / f"helmet_{mode}_candidate{index}.svm"
            fitting = fit_cached(binary, helmet_manifest, model, cost, mode, head)
            metrics = classification(binary, data / "val_helmet.txt", model, mode, head)
            logs.append({"stage": "helmet_selection", "mode": mode, "c": cost, "fit": fitting, "validation": metrics})
            if best_classifier is None or metrics["f1"] > best_classifier[0]:
                best_classifier = metrics["f1"], cost, model
        model = out / f"helmet_{mode}.svm"
        model.write_bytes(best_classifier[2].read_bytes())
        config["modes"][mode] = {"c": best_classifier[1], "head_threshold": best_threshold[1], "val_head_f1": best_threshold[0], "val_crop_f1": best_classifier[0]}
    config["dataset_sha256"] = hashlib.sha256((data / "dataset.json").read_bytes()).hexdigest()
    config["binary_sha256"] = hashlib.sha256(binary.read_bytes()).hexdigest()
    (out / "config.json").write_text(json.dumps(config, indent=2))
    (out / "training_log.json").write_text(json.dumps(logs, indent=2))
    print(json.dumps(config, indent=2))


def run_evaluation(args):
    global DETECTION_CACHE
    DETECTION_CACHE = args.output.resolve()/"detection_cache"
    data, models = args.data.resolve(), args.models.resolve()
    config = json.loads((models / "config.json").read_text())
    if config["dataset_sha256"] != hashlib.sha256((data / "dataset.json").read_bytes()).hexdigest():
        raise ValueError("Dataset manifest differs from the training run")
    if config.get("hybrid"):
        from train_hybrid import evaluate_config
        return evaluate_config(args)
    if config.get("enhanced"):
        from train_enhanced import evaluate_config
        return evaluate_config(args)
    records = [r for r in json.loads((data / "dataset.json").read_text()) if r["split"] == args.split]
    reports = {}
    args.output.mkdir(parents=True, exist_ok=True)
    for mode, setting in config["modes"].items():
        predictions = {}
        start = time.perf_counter()
        for index, record in enumerate(records):
            if index % 50 == 0:
                print(f"Evaluate {mode}: {index}/{len(records)}", flush=True)
            with tempfile.TemporaryDirectory() as folder:
                rgb_path = None
                if config.get("roi"):
                    rgb_path = Path(folder)/"input.ppm"
                    with Image.open(ROOT/"data/raw/hello-og-helmet-safety"/record["source"]) as opened:
                        color = opened.convert("RGB")
                    scale = min(1, config["proposal_side"]/max(color.size))
                    color.resize(tuple(max(1, round(v*scale)) for v in color.size), Image.Resampling.BILINEAR).save(rgb_path)
                predictions[record["image"]] = detections(args.binary, data/record["image"], models/"head.svm", models/f"helmet_{mode}.svm", mode, setting["head_threshold"], config.get("max_detections", 0), config if "aspect_ratios" in config or config.get("roi") else None, rgb_path=rgb_path)
        reports[mode] = evaluate(records, predictions)
        reports[mode]["process_wall_seconds"] = time.perf_counter()-start
        reports[mode]["crop_classification"] = classification(args.binary, data/f"{args.split}_helmet.txt", models/f"helmet_{mode}.svm", mode, models/"head.svm")
        (args.output/f"predictions_{args.split}_{mode}.json").write_text(json.dumps(predictions, indent=2))
    (args.output/f"metrics_{args.split}.json").write_text(json.dumps({"split": args.split, "scene_split_verified": config["scene_split_verified"], "metrics": reports}, indent=2))
    print(json.dumps(reports, indent=2))


def predict(args):
    config = json.loads((args.models / "config.json").read_text())
    if config.get("hybrid"):
        if args.mode != "plain":
            raise ValueError("Hybrid model supports plain mode")
        from train_hybrid import predict as hybrid_predict
        return hybrid_predict(args)
    if config.get("enhanced"):
        if args.mode != "plain":
            raise ValueError("Enhanced model supports plain mode")
        from train_enhanced import predict as enhanced_predict
        args.binary = args.binary if args.binary.name == "enhanced_cli" else args.binary.parent/"enhanced_cli"
        return enhanced_predict(args)
    setting = config["modes"][args.mode]
    with Image.open(args.image) as opened:
        original = opened.convert("RGB")
    with tempfile.TemporaryDirectory() as tmp:
        pgm = Path(tmp)/"input.pgm"
        original.convert("L").save(pgm)
        rgb_path=None
        if config.get("roi"):
            rgb_path=Path(tmp)/"input.ppm"
            scale=min(1,config["proposal_side"]/max(original.size))
            original.resize(tuple(round(v*scale) for v in original.size),Image.Resampling.BILINEAR).save(rgb_path)
        boxes = detections(args.binary, pgm, args.models/"head.svm", args.models/f"helmet_{args.mode}.svm", args.mode, setting["head_threshold"], config.get("max_detections", 0), config if "aspect_ratios" in config or config.get("roi") else None, rgb_path=rgb_path)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    draw = ImageDraw.Draw(original)
    for d in boxes:
        x, y, w, h = d["box"]
        color = {1: "lime", -1: "red", 0: "yellow"}[d["label"]]
        label = {1: "Helmet", -1: "No Helmet", 0: "Unknown"}[d["label"]]
        draw.rectangle((x, y, x+w, y+h), outline=color, width=2)
        draw.text((x, max(0, y-12)), f'{label} {d["helmet_score"]:.2f}', fill=color)
    original.save(args.output)
    args.output.with_suffix(".json").write_text(json.dumps({"rider_context_verified": False, "detections": boxes}, indent=2))
    print(f"Saved {args.output}")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--binary", type=Path, default=None)
    p.add_argument("--threads", type=int, default=4)
    subs = p.add_subparsers(dest="command", required=True)
    t = subs.add_parser("train")
    t.add_argument("--data", type=Path, default=ROOT/"data/processed")
    t.add_argument("--output", type=Path, default=ROOT/"artifacts/model")
    t.add_argument("--costs", type=float, nargs="+", default=[.01, .1, 1])
    t.add_argument("--thresholds", type=float, nargs="+", default=[-.5, 0, .5])
    t.add_argument("--modes", nargs="+", choices=["plain", "soft", "hard"], default=["plain", "soft", "hard"])
    t.add_argument("--hard-negatives", type=int, default=10)
    t.add_argument("--folds", type=int, default=3)
    t.add_argument("--resume", action="store_true")
    t.add_argument("--mining-limit", type=int, default=0, help="0 scans all train frames; positive limit samples groups round-robin")
    e = subs.add_parser("evaluate")
    e.add_argument("--data", type=Path, default=ROOT/"data/processed_top3")
    e.add_argument("--models", type=Path, default=ROOT/"models/enhanced")
    e.add_argument("--output", type=Path, default=ROOT/"artifacts/evaluation")
    e.add_argument("--split", choices=["val", "test"], default="test")
    d = subs.add_parser("predict")
    d.add_argument("image", type=Path)
    d.add_argument("--models", type=Path, default=ROOT/"models/enhanced")
    d.add_argument("--mode", choices=["plain", "soft", "hard"], default="plain")
    d.add_argument("--output", type=Path, default=ROOT/"artifacts/prediction.png")
    args = p.parse_args()
    if args.binary is None:
        model_config = getattr(args, "models", ROOT/"artifacts/model")/"config.json"
        settings = json.loads(model_config.read_text()) if model_config.exists() else {}
        executable = "hybrid_features_cli" if settings.get("hybrid") else "enhanced_cli" if settings.get("enhanced") else "helmet_cli"
        candidates = [ROOT/"build/release"/executable]
        args.binary = next((path for path in candidates if path.exists()), candidates[0])
    if args.threads < 1:
        p.error("threads must be positive")
    os.environ["OMP_NUM_THREADS"] = str(args.threads)
    os.environ["OMP_DYNAMIC"] = "FALSE"
    {"train": train, "evaluate": run_evaluation, "predict": predict}[args.command](args)


if __name__ == "__main__":
    main()
