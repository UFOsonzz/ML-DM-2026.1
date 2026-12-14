import argparse
from pathlib import Path

import cv2
import torch
from ultralytics import YOLO

ROOT = Path(__file__).resolve().parents[2]
TEST_IMAGES = ROOT / "data" / "processed" / "images" / "test"
IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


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
    parser = argparse.ArgumentParser(description="Run YOLOv8 inference and save annotated predictions.")
    parser.add_argument("--name", default="yolov8s_helmet", help="Training run name")
    parser.add_argument("--weights", type=Path, default=None, help="Explicit path to .pt weights")
    parser.add_argument("--source", type=Path, default=TEST_IMAGES, help="Image file or directory")
    parser.add_argument("--conf", type=float, default=0.25, help="Confidence threshold")
    parser.add_argument("--imgsz", type=int, default=640, help="Input image size")
    parser.add_argument("--limit", type=int, default=20, help="Max images to process (0 = all)")
    parser.add_argument("--device", default=detect_device(), help="Compute device (e.g. mps, 0, cpu)")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    weights_path = resolve_weights(args.name, args.weights)

    source = args.source.resolve()
    if not source.exists():
        raise FileNotFoundError(f"Source path not found: {source}")

    if source.is_file():
        image_paths = [source]
    else:
        image_paths = [p for p in sorted(source.iterdir()) if p.suffix.lower() in IMAGE_EXTS]
        if args.limit > 0:
            image_paths = image_paths[: args.limit]

    if not image_paths:
        raise FileNotFoundError(f"No images found in {source}")

    save_dir = ROOT / "runs" / "pipeline" / "predictions" / args.name
    save_dir.mkdir(parents=True, exist_ok=True)

    model = YOLO(str(weights_path))
    for img_path in image_paths:
        img = cv2.imread(str(img_path))
        if img is None:
            continue
        results = model.predict(img, imgsz=args.imgsz, conf=args.conf, device=args.device, verbose=False)[0]

        for box in results.boxes:
            x1, y1, x2, y2 = map(int, box.xyxy[0])
            cls_id = int(box.cls[0])
            conf = float(box.conf[0])
            label = model.names[cls_id]

            color = (0, 0, 255) if label in ("no helmet", "no-helmet") else (0, 200, 0)
            cv2.rectangle(img, (x1, y1), (x2, y2), color, 2)
            cv2.putText(
                img,
                f"{label} {conf:.2f}",
                (x1, max(y1 - 6, 15)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.55,
                color,
                2,
            )

        cv2.imwrite(str(save_dir / img_path.name), img)

    print(f"Saved {len(image_paths)} predictions to {save_dir}")


if __name__ == "__main__":
    main()
