#!/usr/bin/env bash
set -euo pipefail

# Train Tiny-YOLO (C++20 from-scratch) with hyperparameters aligned to YOLOv8s
# (see runs/pipeline/yolov8s_helmet/args.yaml: epochs=50, batch=16, patience=15,
# lrf=0.01, weight_decay=0.0005, seed=0).
#
# Usage:
#   ./src/yolo_cpp/run_train.sh
#   IMGSZ=640 ./src/yolo_cpp/run_train.sh        # match YOLOv8s 640x640 input resolution
#   RESUME=runs/yolo_cpp/tiny_yolo_helmet/last.bin ./src/yolo_cpp/run_train.sh

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/../.." && pwd)"
cd "$REPO_ROOT"

DATA_DIR="${DATA_DIR:-data/processed}"
OUT_DIR="${OUT_DIR:-runs/yolo_cpp/tiny_yolo_helmet}"
BUILD_DIR="${BUILD_DIR:-src/yolo_cpp/build}"

EPOCHS="${EPOCHS:-50}"
BATCH="${BATCH:-16}"
IMGSZ="${IMGSZ:-320}"
PATIENCE="${PATIENCE:-15}"
LR="${LR:-1e-3}"
MIN_LR="${MIN_LR:-1e-5}"
WEIGHT_DECAY="${WEIGHT_DECAY:-5e-4}"
SEED="${SEED:-0}"
THREADS="${THREADS:-12}"
RESUME="${RESUME:-}"

if [[ ! -f "$DATA_DIR/data.yaml" ]]; then
    echo "Dataset not found at $DATA_DIR. Run .venv/bin/python src/preprocess.py first." >&2
    exit 1
fi

echo "=== [1/5] Configuring & Building C++20 Tiny-YOLO (Release) ==="
cmake -S src/yolo_cpp -B "$BUILD_DIR" -DCMAKE_BUILD_TYPE=Release
cmake --build "$BUILD_DIR" -j

echo "=== [2/5] Pre-flight Numerical Gradient Check ==="
"$BUILD_DIR/grad_check"

mkdir -p "$OUT_DIR"

TRAIN_ARGS=(
    --data "$DATA_DIR"
    --epochs "$EPOCHS"
    --batch "$BATCH"
    --imgsz "$IMGSZ"
    --patience "$PATIENCE"
    --lr "$LR"
    --min-lr "$MIN_LR"
    --weight-decay "$WEIGHT_DECAY"
    --seed "$SEED"
    --out "$OUT_DIR"
)
if [[ "$THREADS" -gt 0 ]]; then
    TRAIN_ARGS+=(--threads "$THREADS")
fi
if [[ -n "$RESUME" ]]; then
    TRAIN_ARGS+=(--resume "$RESUME")
fi

echo "=== [3/5] Training Tiny-YOLO (epochs=$EPOCHS, batch=$BATCH, imgsz=$IMGSZ, patience=$PATIENCE, wd=$WEIGHT_DECAY, seed=$SEED, threads=${THREADS:-auto}) ==="
"$BUILD_DIR/train" "${TRAIN_ARGS[@]}" | tee "$OUT_DIR/train.log"

echo "=== [4/5] Evaluating Best Checkpoint on Test Split ==="
EVAL_ARGS=(--weights "$OUT_DIR/best.bin" --data "$DATA_DIR" --split test --batch "$BATCH")
if [[ "$THREADS" -gt 0 ]]; then
    EVAL_ARGS+=(--threads "$THREADS")
fi
"$BUILD_DIR/eval" "${EVAL_ARGS[@]}" | tee "$OUT_DIR/eval_test.log"

echo "=== [5/5] Generating Sample Test Predictions ==="
"$BUILD_DIR/predict" --weights "$OUT_DIR/best.bin" --source "$DATA_DIR/images/test" --out "$OUT_DIR/predictions" --limit 20

echo ""
echo "Done! Artifacts saved under: $OUT_DIR"
echo "  Best weights : $OUT_DIR/best.bin (and weights/tiny_yolo_cpp_best.bin)"
echo "  CSV metrics  : $OUT_DIR/results.csv"
echo "  Test log     : $OUT_DIR/eval_test.log"
echo "  Predictions  : $OUT_DIR/predictions/"
