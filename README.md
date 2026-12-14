# Phát hiện Không đội Mũ bảo hiểm với YOLOv8

Pipeline phát hiện người đi xe máy đội mũ bảo hiểm (`helmet`) và không đội mũ bảo hiểm (`no-helmet`) sử dụng **Ultralytics YOLOv8s** trên bộ dữ liệu Roboflow `hello-og-helmet-safety`.

---

## 1. Dữ liệu (`hello-og-helmet-safety`)

- **Nguồn dữ liệu**: Roboflow (`hello-og/helmet-and-number-plate-detection-for-motorbike-safety-iityz-9ttcn`, version `1`), tải qua `src/download_data.py`.
- **Tiền xử lý (`src/preprocess.py`)**: Lọc giữ lại 2 nhãn mục tiêu `helmet` (`0`) và `no-helmet` (`1`), loại bỏ các nhãn `bike`, `number-plate` và ảnh không có nhãn tương ứng.

| Tập dữ liệu | Số ảnh | Ảnh rỗng | Tổng số boxes | `[0] helmet` | `[1] no-helmet` | Kích thước box TB (`w x h`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **`train`** | `5.793` | `0` | `18.377` | `12.832` (`69.8%`) | `5.545` (`30.2%`) | `0.065 x 0.103` |
| **`val`** | `1.647` | `0` | `5.172` | `3.489` (`67.5%`) | `1.683` (`32.5%`) | `0.065 x 0.102` |
| **`test`** | `834` | `0` | `2.603` | `1.786` (`68.6%`) | `817` (`31.4%`) | `0.065 x 0.101` |

---

## 2. Cấu hình Mô hình & Huấn luyện (`yolov8s_helmet`)

- **Kiến trúc**: `YOLOv8s` pretrained COCO (`72` fused layers, **`11,126,358`** tham số, **`28.4 GFLOPs`**)
- **Tham số huấn luyện** (`runs/pipeline/yolov8s_helmet/args.yaml`):
  - `epochs=50`, `imgsz=640`, `batch=16`, `patience=15`
  - `optimizer=auto`, `lr0=0.01`, `close_mosaic=10`, `workers=4`
  - `device=mps` (Apple M5 Pro)
- **Tổng thời gian train**: **`11.543,6s`** (~`3,21` giờ) cho 50 epochs
- **Checkpoint tốt nhất**: `weights/yolov8s_helmet_best.pt` (~21.5 MB)

---

## 3. Kết quả Huấn luyện & Đánh giá

### Kết quả trên tập `val` (trong quá trình train)
- **Best `mAP@0.5` (Epoch 46)**: `0.9362` (`Precision = 0.9222`, `Recall = 0.8814`, `mAP@0.5:0.95 = 0.6663`)
- **Best `mAP@0.5:0.95` (Epoch 49)**: `0.6693` (`Precision = 0.9186`, `Recall = 0.8831`, `mAP@0.5 = 0.9347`)
- **Loss cuối tại Epoch 50**: `train/box_loss = 0.8657`, `train/cls_loss = 0.4199` | `val/box_loss = 0.9578`, `val/cls_loss = 0.4877`

### Kết quả trên tập `test` (834 ảnh, 2.603 boxes)
- **Tốc độ inference (CPU Apple M5 Pro)**: `2.6 ms` preprocess, `147.9 ms` inference, `0.6 ms` postprocess / ảnh
- **Tổng hợp**: **`Precision = 0.9179`** | **`Recall = 0.8949`** | **`mAP@0.5 = 0.9402`** | **`mAP@0.5:0.95 = 0.6808`**

| Class ID | Tên nhãn | Số ảnh | Số box (Instances) | Precision (`P`) | Recall (`R`) | `AP@0.5` | `AP@0.5:0.95` |
| :---: | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **All** | **Tất cả** | **834** | **2.603** | **0.918** | **0.895** | **0.940** | **0.681** |
| `0` | `helmet` | 654 | 1.786 | 0.917 | 0.909 | 0.944 | 0.683 |
| `1` | **`no-helmet`** | **424** | **817** | **0.918** | **0.881** | **0.936** | **0.678** |

### Nhận xét
- **Tổng quát hóa rất tốt, không bị overfitting**: `mAP@0.5` trên tập `test` (`0.9402`) tương đồng và thậm chí nhỉnh hơn tập `val` (`0.9362`), mất mát train và val giảm đều và tiệm cận nhau.
- **Hiệu năng cân bằng trên cả 2 lớp**: Nhờ bộ dữ liệu mới lớn và phân bố nhãn cân đối (~`69%` `helmet` / `31%` `no-helmet`), lớp mục tiêu `no-helmet` đạt **`AP@0.5 = 0.936`** (`Precision = 0.918`, `Recall = 0.881`), tiệm cận lớp `helmet` (`AP@0.5 = 0.944`).

---

## 4. Trực quan hóa Kết quả

### Quá trình huấn luyện (Loss & Metrics theo Epoch)
![Training Results](runs/pipeline/yolov8s_helmet/results.png)

### Ma trận nhầm lẫn & Đường cong PR / F1 trên tập `test`
| Confusion Matrix (Normalized) | Precision-Recall Curve | F1-Confidence Curve |
| :---: | :---: | :---: |
| ![Confusion Matrix](runs/pipeline/eval/yolov8s_helmet_test/confusion_matrix_normalized.png) | ![PR Curve](runs/pipeline/eval/yolov8s_helmet_test/BoxPR_curve.png) | ![F1 Curve](runs/pipeline/eval/yolov8s_helmet_test/BoxF1_curve.png) |

### Ảnh dự đoán mẫu trên tập `test` (`conf >= 0.25`)
| Mẫu 1 | Mẫu 2 |
| :---: | :---: |
| ![Sample 1](runs/pipeline/predictions/yolov8s_helmet/1010_jpg.rf.13698bf767e3810ffa35399916322e5a.jpg) | ![Sample 2](runs/pipeline/predictions/yolov8s_helmet/1031_jpg.rf.cf1cb6bbc4b469e97fc36ad8916ae34e.jpg) |

---

## 5. Cấu trúc & Hướng dẫn chạy

```text
ML-DM-2026.1/
├── src/
│   ├── download_data.py         # Tải dataset từ Roboflow
│   ├── preprocess.py            # Lọc 2 classes (helmet, no-helmet) -> data/processed/
│   ├── eda.py                   # Thống kê phân bố nhãn & kích thước box
│   └── pipeline/
│       ├── train.py             # Huấn luyện YOLOv8 (hỗ trợ mps / cuda / cpu)
│       ├── eval.py              # Đánh giá trên tập test / val
│       └── predict.py           # Dự đoán & vẽ bounding box cảnh báo no-helmet
├── weights/
│   └── yolov8s_helmet_best.pt   # Trọng số tốt nhất sau train
└── runs/pipeline/               # Log train, biểu đồ eval & ảnh predict mẫu
```

```bash
# 1. Tải và tiền xử lý dữ liệu
.venv/bin/python src/download_data.py
.venv/bin/python src/preprocess.py
.venv/bin/python src/eda.py

# 2. Huấn luyện YOLOv8s
.venv/bin/python src/pipeline/train.py --model yolov8s.pt --epochs 50 --batch 16

# 3. Đánh giá trên tập test
.venv/bin/python src/pipeline/eval.py --name yolov8s_helmet --split test

# 4. Dự đoán trên ảnh test mẫu
.venv/bin/python src/pipeline/predict.py --name yolov8s_helmet --limit 20
```
