#!/usr/bin/env python3
"""Unified live-demo CLI for helmet detection (TinyYOLO v2 C++20 and YOLOv8s)."""

from __future__ import annotations

import argparse
import platform
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent
TINY_PREDICT_BIN = ROOT / "src" / "yolo_cpp" / "build" / "predict"
TINY_WEIGHT_CANDIDATES = (
    ROOT / "weights" / "tiny_yolo_v2_best.bin",
    ROOT / "runs" / "yolo_cpp" / "tiny_yolo_v2_helmet" / "best.bin",
)
V8S_WEIGHT_CANDIDATES = (
    ROOT / "weights" / "yolov8s_helmet_best.pt",
    ROOT / "runs" / "pipeline" / "yolov8s_helmet" / "weights" / "best.pt",
)
IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def parse_args() -> argparse.Namespace:
    """Parse CLI arguments supporting both positional paths and named flags."""
    parser = argparse.ArgumentParser(
        prog="demo.sh",
        description="Run live helmet-detection inference with TinyYOLO v2 (C++20) and/or YOLOv8s.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=(
            "Examples:\n"
            "  ./demo.sh --tinyyolov2 image/ output_v2/\n"
            "  ./demo.sh --yolov8s image/ output_v8s/ --conf 0.25\n"
            "  ./demo.sh --both image/IMG_5045.JPG output_demo/ --open\n"
        ),
    )

    model_grp = parser.add_argument_group("Model selection (choose at least one)")
    model_grp.add_argument(
        "--tinyyolov2", "--v2", action="store_true",
        help="Run TinyYOLO v2 C++20 inference engine",
    )
    model_grp.add_argument(
        "--yolov8s", "--v8s", action="store_true",
        help="Run YOLOv8s PyTorch/Ultralytics baseline",
    )
    model_grp.add_argument(
        "--both", "--all", action="store_true",
        help="Run both TinyYOLO v2 and YOLOv8s and save side-by-side comparisons",
    )

    io_grp = parser.add_argument_group("Input / Output")
    io_grp.add_argument("pos_input", nargs="?", help="Input image file or directory")
    io_grp.add_argument("pos_output", nargs="?", help="Output directory")
    io_grp.add_argument("-i", "--input", "--source", dest="opt_input", help="Input image file or directory")
    io_grp.add_argument("-o", "--output", "--out", dest="opt_output", help="Output directory")

    cfg_grp = parser.add_argument_group("Inference options")
    cfg_grp.add_argument("--conf", type=float, default=0.25, help="Confidence threshold (default: 0.25)")
    cfg_grp.add_argument("--iou", type=float, default=0.45, help="NMS IoU threshold (default: 0.45)")
    cfg_grp.add_argument("--limit", type=int, default=0, help="Max images if input is a directory (0 = all)")
    cfg_grp.add_argument("--threads", type=int, default=0, help="CPU threads for TinyYOLO v2 (0 = auto)")
    cfg_grp.add_argument("--imgsz", type=int, default=640, help="Input size for YOLOv8s (default: 640)")
    cfg_grp.add_argument("--device", default="auto", help="Device for YOLOv8s: auto, mps, 0, cpu")
    cfg_grp.add_argument("--weights", type=Path, default=None, help="Explicit weights path (single-model mode only)")
    cfg_grp.add_argument("--no-compare", action="store_true", help="Skip side-by-side images when running both")
    cfg_grp.add_argument("--open", action="store_true", help="Open output directory in Finder when done (macOS)")

    args = parser.parse_args()

    if args.both:
        args.tinyyolov2 = True
        args.yolov8s = True
    if not (args.tinyyolov2 or args.yolov8s):
        parser.error("Select a model: --tinyyolov2, --yolov8s, or --both.")

    raw_input = args.opt_input or args.pos_input
    raw_output = args.opt_output or args.pos_output
    if not raw_input or not raw_output:
        parser.error("Both input path and output directory are required (positional or -i/-o).")
    if args.weights is not None and (args.tinyyolov2 and args.yolov8s):
        parser.error("--weights can only be used when running a single model.")

    args.input_path = Path(raw_input).expanduser().resolve()
    args.output_dir = Path(raw_output).expanduser().resolve()
    return args


def resolve_weights(explicit: Path | None, candidates: tuple[Path, ...], label: str) -> Path:
    """Resolve an explicit weight file or fall back to standard repo locations."""
    if explicit is not None:
        resolved = explicit.expanduser().resolve()
        if not resolved.is_file():
            raise FileNotFoundError(f"{label} weights not found: {resolved}")
        return resolved
    for path in candidates:
        if path.is_file():
            return path
    searched = ", ".join(str(p) for p in candidates)
    raise FileNotFoundError(f"Default {label} weights not found. Searched: {searched}")


def collect_images(source: Path, limit: int) -> list[Path]:
    """Collect single image or sorted images inside a directory."""
    if not source.exists():
        raise FileNotFoundError(f"Input path not found: {source}")
    if source.is_file():
        return [source]
    paths = [p for p in sorted(source.iterdir()) if p.is_file() and p.suffix.lower() in IMAGE_EXTS]
    if limit > 0:
        paths = paths[:limit]
    if not paths:
        raise FileNotFoundError(f"No supported images found in {source}")
    return paths


def run_tinyyolov2(source: Path, out_dir: Path, image_count: int, args: argparse.Namespace) -> float:
    """Run TinyYOLO v2 C++20 predict binary and return elapsed wall time in seconds."""
    if not TINY_PREDICT_BIN.is_file():
        raise FileNotFoundError(
            f"C++ binary not found: {TINY_PREDICT_BIN}\n"
            "Build it with: cmake -S src/yolo_cpp -B src/yolo_cpp/build -DCMAKE_BUILD_TYPE=Release && "
            "cmake --build src/yolo_cpp/build -j"
        )
    weights = resolve_weights(args.weights if not args.yolov8s else None, TINY_WEIGHT_CANDIDATES, "TinyYOLO v2")
    out_dir.mkdir(parents=True, exist_ok=True)

    cmd = [
        str(TINY_PREDICT_BIN),
        "--weights", str(weights),
        "--source", str(source),
        "--out", str(out_dir),
        "--conf", str(args.conf),
        "--iou", str(args.iou),
        "--limit", str(args.limit),
    ]
    if args.threads > 0:
        cmd.extend(["--threads", str(args.threads)])

    print(f"\n[TinyYOLO v2 C++20] weights={weights.relative_to(ROOT) if weights.is_relative_to(ROOT) else weights}")
    t0 = time.perf_counter()
    res = subprocess.run(cmd, cwd=ROOT, check=False)
    elapsed = time.perf_counter() - t0
    if res.returncode != 0:
        raise RuntimeError(f"TinyYOLO v2 predict exited with code {res.returncode}")

    ms_per_img = (elapsed * 1000.0) / max(image_count, 1)
    print(f"[TinyYOLO v2 C++20] Done {image_count} image(s) in {elapsed:.2f}s (~{ms_per_img:.1f} ms/img incl. I/O) -> {out_dir}")
    return elapsed


def select_torch_device(requested: str) -> str:
    """Resolve PyTorch compute device automatically when requested='auto'."""
    if requested != "auto":
        return requested
    import torch

    if torch.cuda.is_available():
        return "0"
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def run_yolov8s(image_paths: list[Path], out_dir: Path, args: argparse.Namespace) -> float:
    """Run YOLOv8s inference and save annotated <stem>.png outputs."""
    import cv2
    from ultralytics import YOLO

    weights = resolve_weights(args.weights if not args.tinyyolov2 else None, V8S_WEIGHT_CANDIDATES, "YOLOv8s")
    device = select_torch_device(args.device)
    out_dir.mkdir(parents=True, exist_ok=True)

    print(f"\n[YOLOv8s] weights={weights.relative_to(ROOT) if weights.is_relative_to(ROOT) else weights} | device={device}")
    model = YOLO(str(weights))

    t0 = time.perf_counter()
    saved = 0
    for img_path in image_paths:
        img = cv2.imread(str(img_path))
        if img is None:
            print(f"Skipping unreadable image: {img_path.name}", file=sys.stderr)
            continue

        result = model.predict(
            img, imgsz=args.imgsz, conf=args.conf, iou=args.iou, device=device, verbose=False
        )[0]

        counts = {"helmet": 0, "no-helmet": 0}
        thickness = max(2, min(img.shape[:2]) // 300)
        font_scale = max(0.5, min(img.shape[:2]) / 1200.0)
        for box in result.boxes:
            x1, y1, x2, y2 = map(int, box.xyxy[0])
            cls_id = int(box.cls[0])
            conf = float(box.conf[0])
            raw_name = model.names[cls_id]
            is_no_helmet = raw_name in ("no helmet", "no-helmet")
            label = "no-helmet" if is_no_helmet else "helmet"
            counts[label] += 1
            color = (40, 40, 255) if is_no_helmet else (60, 210, 30)
            cv2.rectangle(img, (x1, y1), (x2, y2), color, thickness)
            cv2.putText(
                img, f"{label} {conf:.2f}",
                (x1, max(y1 - 6, 18)), cv2.FONT_HERSHEY_SIMPLEX,
                font_scale, color, max(1, thickness - 1), cv2.LINE_AA,
            )

        out_file = out_dir / f"{img_path.stem}.png"
        cv2.imwrite(str(out_file), img)
        saved += 1
        print(f"{out_file.name} | helmet={counts['helmet']} no-helmet={counts['no-helmet']}")

    elapsed = time.perf_counter() - t0
    ms_per_img = (elapsed * 1000.0) / max(saved, 1)
    print(f"[YOLOv8s] Done {saved} image(s) in {elapsed:.2f}s (~{ms_per_img:.1f} ms/img incl. I/O) -> {out_dir}")
    return elapsed


def add_banner(img, title: str, bg_bgr: tuple[int, int, int]):
    """Prepend a crisp header banner above an OpenCV BGR image."""
    import cv2
    import numpy as np

    h, w = img.shape[:2]
    banner_h = max(36, int(round(h * 0.065)))
    banner = np.full((banner_h, w, 3), bg_bgr, dtype=np.uint8)
    font_scale = max(0.55, banner_h / 46.0)
    cv2.putText(
        banner, title, (12, int(banner_h * 0.72)),
        cv2.FONT_HERSHEY_SIMPLEX, font_scale, (255, 255, 255), 2, cv2.LINE_AA,
    )
    return cv2.vconcat([banner, img])


def make_side_by_side(image_paths: list[Path], v2_dir: Path, v8s_dir: Path, cmp_dir: Path) -> int:
    """Create side-by-side TinyYOLO v2 vs YOLOv8s comparison PNGs."""
    import cv2
    import numpy as np

    cmp_dir.mkdir(parents=True, exist_ok=True)
    created = 0
    for img_path in image_paths:
        p_v2 = v2_dir / f"{img_path.stem}.png"
        p_v8s = v8s_dir / f"{img_path.stem}.png"
        if not p_v2.is_file() or not p_v8s.is_file():
            continue
        im_v2 = cv2.imread(str(p_v2))
        im_v8s = cv2.imread(str(p_v8s))
        if im_v2 is None or im_v8s is None:
            continue

        target_h = min(im_v2.shape[0], 960)
        def resize_to_h(im):
            h, w = im.shape[:2]
            if h == target_h:
                return im
            new_w = max(1, int(round(w * (target_h / h))))
            return cv2.resize(im, (new_w, target_h), interpolation=cv2.INTER_AREA)

        left = add_banner(resize_to_h(im_v2), "TinyYOLO v2 (C++20)", (22, 50, 92)[::-1])
        right = add_banner(resize_to_h(im_v8s), "YOLOv8s (Pretrained)", (15, 118, 110)[::-1])
        divider = np.full((left.shape[0], 6, 3), (220, 220, 220), dtype=np.uint8)
        combined = cv2.hconcat([left, divider, right])
        out_file = cmp_dir / f"{img_path.stem}_compare.png"
        cv2.imwrite(str(out_file), combined)
        created += 1

    print(f"[Compare] Saved {created} side-by-side image(s) -> {cmp_dir}")
    return created


def main() -> int:
    args = parse_args()
    image_paths = collect_images(args.input_path, args.limit)
    both = args.tinyyolov2 and args.yolov8s

    v2_out = args.output_dir / "tinyyolov2" if both else args.output_dir
    v8s_out = args.output_dir / "yolov8s" if both else args.output_dir

    if args.tinyyolov2:
        run_tinyyolov2(args.input_path, v2_out, len(image_paths), args)
    if args.yolov8s:
        run_yolov8s(image_paths, v8s_out, args)
    if both and not args.no_compare:
        make_side_by_side(image_paths, v2_out, v8s_out, args.output_dir / "compare")

    if args.open and platform.system() == "Darwin":
        subprocess.run(["open", str(args.output_dir)], check=False)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
