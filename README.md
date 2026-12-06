# Motorcycle Helmet Detection (YOLOv8)

## Dataset (`hello-og-helmet-safety`)

Downloaded from Roboflow via `src/download_data.py` and filtered into 2 classes (`helmet`, `no-helmet`) via `src/preprocess.py`.

```text
=== TRAIN (5793 images, 0 empty, 18377 boxes) ===
  [0] helmet      : 12832 ( 69.8%)
  [1] no-helmet   :  5545 ( 30.2%)
  Avg box size (w x h): 0.065 x 0.103

=== VAL (1647 images, 0 empty, 5172 boxes) ===
  [0] helmet      :  3489 ( 67.5%)
  [1] no-helmet   :  1683 ( 32.5%)
  Avg box size (w x h): 0.065 x 0.102

=== TEST (834 images, 0 empty, 2603 boxes) ===
  [0] helmet      :  1786 ( 68.6%)
  [1] no-helmet   :   817 ( 31.4%)
  Avg box size (w x h): 0.065 x 0.101
```

## YOLOv8s Test Evaluation (`yolov8s_helmet`)

Trained for 50 epochs (`imgsz=640`, `batch=16`, `device=mps`). Best weights saved at `weights/yolov8s_helmet_best.pt`.

- **Precision**: `0.9179` | **Recall**: `0.8949`
- **mAP@0.5**: `0.9402` | **mAP@0.5:0.95**: `0.6808`
- `[0] helmet`: `P=0.917`, `R=0.909`, `AP50=0.944`, `AP=0.683`
- `[1] no-helmet`: `P=0.918`, `R=0.881`, `AP50=0.936`, `AP=0.678`

## Usage

```bash
.venv/bin/python src/download_data.py
.venv/bin/python src/preprocess.py
.venv/bin/python src/eda.py
.venv/bin/python src/pipeline/train.py --model yolov8s.pt --epochs 50 --batch 16
.venv/bin/python src/pipeline/eval.py --name yolov8s_helmet --split test
.venv/bin/python src/pipeline/predict.py --name yolov8s_helmet --limit 20
```
