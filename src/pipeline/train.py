import argparse
import shutil
from pathlib import Path

import torch
from ultralytics import YOLO

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_DATA = ROOT / "data" / "processed" / "data.yaml"
OUT_DIR = ROOT / "runs" / "pipeline"
PRETRAINED_DIR = ROOT / "weights" / "pretrained"


def detect_device() -> str:
    """Select CUDA GPU if available, else Apple MPS, else CPU."""
    if torch.cuda.is_available():
        return "0"
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train YOLOv8 for helmet detection.")
    parser.add_argument("--model", default="yolov8s.pt", help="Pretrained model or checkpoint path (e.g. yolov8n.pt, yolov8s.pt, yolov8m.pt)")
    parser.add_argument("--data", type=Path, default=DEFAULT_DATA, help="Path to data.yaml")
    parser.add_argument("--epochs", type=int, default=50, help="Number of training epochs")
    parser.add_argument("--imgsz", type=int, default=640, help="Input image size")
    parser.add_argument("--batch", type=int, default=16, help="Batch size")
    parser.add_argument("--patience", type=int, default=15, help="Early stopping patience")
    parser.add_argument("--workers", type=int, default=4, help="DataLoader worker count")
    parser.add_argument("--cache", default="", choices=["", "ram", "disk"], help="Dataset caching mode")
    parser.add_argument("--device", default=detect_device(), help="Compute device (e.g. mps, 0, cpu)")
    parser.add_argument("--name", default=None, help="Run name under runs/pipeline/")
    parser.add_argument("--resume", action="store_true", help="Resume training from last.pt of the run")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    data_yaml = args.data.resolve()
    if not data_yaml.exists():
        raise FileNotFoundError(f"Dataset config not found: {data_yaml}. Run src/pipeline/preprocess.py first.")

    run_name = args.name or f"{Path(args.model).stem}_helmet"
    run_dir = OUT_DIR / run_name

    if args.resume:
        last_pt = run_dir / "weights" / "last.pt"
        if not last_pt.exists():
            raise FileNotFoundError(f"Cannot resume; checkpoint not found: {last_pt}")
        model_path = last_pt
    else:
        PRETRAINED_DIR.mkdir(parents=True, exist_ok=True)
        model_arg = Path(args.model)
        model_path = PRETRAINED_DIR / model_arg if model_arg.parent == Path(".") else model_arg.resolve()

    print(f"Training {model_path} -> {run_dir} (device={args.device}, data={data_yaml})")
    model = YOLO(str(model_path))

    train_kwargs = {
        "data": str(data_yaml),
        "epochs": args.epochs,
        "imgsz": args.imgsz,
        "batch": args.batch,
        "device": args.device,
        "patience": args.patience,
        "workers": args.workers,
        "cache": args.cache if args.cache else False,
        "project": str(OUT_DIR),
        "name": run_name,
        "exist_ok": True,
        "resume": args.resume,
    }
    if args.device == "mps":
        train_kwargs["deterministic"] = False

    model.train(**train_kwargs)

    best_pt = run_dir / "weights" / "best.pt"
    if best_pt.exists():
        exported_best = ROOT / "weights" / f"{run_name}_best.pt"
        exported_best.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(best_pt, exported_best)
        print("\n=== TRAINING COMPLETE ===")
        print(f"Best checkpoint : {best_pt}")
        print(f"Copied weights  : {exported_best}")
        print(f"Next evaluation : .venv/bin/python src/pipeline/eval.py --name {run_name}")
    else:
        print(f"\nTraining finished, but best checkpoint was not found at {best_pt}")


if __name__ == "__main__":
    main()
