import argparse
from pathlib import Path

import torch
from ultralytics import YOLO

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_DATA = ROOT / "data" / "processed" / "data.yaml"


def detect_device() -> str:
    """Select CUDA GPU if available, else Apple MPS, else CPU."""
    if torch.cuda.is_available():
        return "0"
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def resolve_weights(name: str, explicit: Path | None) -> Path:
    """Resolve model weights from explicit path, run output, or weights/ backup."""
    if explicit is not None:
        if not explicit.exists():
            raise FileNotFoundError(f"Weights file not found: {explicit}")
        return explicit

    candidates = [
        ROOT / "runs" / "pipeline" / name / "weights" / "best.pt",
        ROOT / "weights" / f"{name}_best.pt",
    ]
    for path in candidates:
        if path.exists():
            return path
    searched = ", ".join(str(p) for p in candidates)
    raise FileNotFoundError(f"Best weights not found for run '{name}'. Searched: {searched}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate trained YOLOv8 helmet model.")
    parser.add_argument("--name", default="yolov8s_helmet", help="Training run name")
    parser.add_argument("--weights", type=Path, default=None, help="Explicit path to .pt weights")
    parser.add_argument("--data", type=Path, default=DEFAULT_DATA, help="Path to data.yaml")
    parser.add_argument("--split", default="test", choices=["val", "test"], help="Dataset split to evaluate")
    parser.add_argument("--imgsz", type=int, default=640, help="Input image size")
    parser.add_argument("--batch", type=int, default=16, help="Batch size")
    parser.add_argument("--device", default=detect_device(), help="Compute device (e.g. mps, 0, cpu)")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    data_yaml = args.data.resolve()
    if not data_yaml.exists():
        raise FileNotFoundError(f"Dataset config not found: {data_yaml}. Run src/pipeline/preprocess.py first.")

    weights_path = resolve_weights(args.name, args.weights)
    print(f"Evaluating {weights_path} on split='{args.split}' (device={args.device})")

    model = YOLO(str(weights_path))
    metrics = model.val(
        data=str(data_yaml),
        split=args.split,
        imgsz=args.imgsz,
        batch=args.batch,
        device=args.device,
        project=str(ROOT / "runs" / "pipeline" / "eval"),
        name=f"{args.name}_{args.split}",
        exist_ok=True,
    )

    print(f"\n=== {args.split.upper()} RESULTS ({args.name}) ===")
    print(f"Precision   : {metrics.box.mp:.4f}")
    print(f"Recall      : {metrics.box.mr:.4f}")
    print(f"mAP@0.5     : {metrics.box.map50:.4f}")
    print(f"mAP@0.5:0.95: {metrics.box.map:.4f}")
    for i, class_name in model.names.items():
        p, r, ap50, ap = metrics.box.class_result(i)
        print(f"  [{i}] {class_name:<12} | P={p:.3f} R={r:.3f} AP50={ap50:.3f} AP={ap:.3f}")


if __name__ == "__main__":
    main()
