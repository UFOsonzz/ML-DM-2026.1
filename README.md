# Phát hiện Mũ bảo hiểm Xe máy (`helmet` / `no-helmet`)

Dự án thực hiện bài toán phát hiện người đi xe máy đội mũ bảo hiểm (`helmet`) và không đội mũ bảo hiểm (`no-helmet`) trên bộ dữ liệu Roboflow `hello-og-helmet-safety`, triển khai và đối chiếu đầy đủ ba hướng tiếp cận từ cổ điển đến học sâu:
1. **Ultralytics YOLOv8s (PyTorch)**: Mô hình pretrained COCO làm baseline chuẩn hiệu năng cao.
2. **TinyYOLO v1 & v2 (C++20 From Scratch)**: Tự xây dựng toàn bộ động cơ học sâu và phát hiện vật thể từ đầu (`Tensor 4D`, `ThreadPool`, `im2col`/`sgemm`, `ResNet-FPN`, `CIoU`, `AdamW`, `Mosaic`, `NMS`, `mAP@0.5`) — không dùng PyTorch, LibTorch, ONNX Runtime hay OpenCV.
3. **HOG + Linear SVM & Hybrid (C++23 + Python)**: Tự cài đặt HOG, resize, SVM tuyến tính, region proposals và NMS theo ba biến thể cổ điển/lai.

---

## 1. Tổng quan & Bảng so sánh toàn dự án

### Nhánh YOLO (`834` ảnh test / `2,603` boxes, nguồn 2 lớp `helmet` & `no-helmet`)

| Mô hình | Đầu vào | Tham số | FLOPs | `grad_check` | `test mAP@0.5` | `Precision / Recall` | Tốc độ CPU |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`YOLOv8s`** (PyTorch, COCO) | `640×640` | `11,126,358` (`11.13M`) | `28.4 GFLOPs` | Autograd | **`0.9402`** *(mAP50-95: `0.6808`)* | **`0.9179 / 0.8949`** | `147.9 ms/img` infer (`~151.1 ms` tổng; MPS: `0.8 ms`) |
| **`TinyYOLO v2`** (C++20, 3-scale FPN) | `320×320` | `2,953,359` (`2.95M`) | `1.9965 GFLOPs` | `11/11 PASS` | **`0.7719`** *(`c=0.05`)* | `0.2591 / 0.8383` *(`c=0.05`)*<br>`0.8512 / 0.7144` *(`c=0.55`, `F1=0.777`)* | **`4.07 ms/img`** (`245.47 FPS`, `b=16`)<br>`12.30 ms/img` (`81.32 FPS`, `b=1`) |
| **`TinyYOLO v1`** (C++20, 1-scale `10×10`) | `320×320` | `986,524` (`0.99M`) | `1.1508 GFLOPs` | `7/7 PASS` | `0.3125` *(`c=0.05`)* | `0.3704 / 0.4221` *(`c=0.05`)*<br>`0.4718 / 0.3998` *(`c=0.25`)* | **`3.34 ms/img`** (`299.24 FPS`, `b=16`)<br>`7.73 ms/img` (`129.30 FPS`, `b=1`) |

### Nhánh HOG + SVM (`688` ảnh test / `897` đầu, protocol khám phá cổ điển trong [reports/benchmark.md](reports/benchmark.md))

| Cấu hình | Pipeline | Head `Precision / Recall` | `Head F1` | `mAP@0.5` | `mAP@0.5:0.95` | Max box |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| **`Hybrid + HOG thuần`** | MobileNetV3-Small khoanh đầu → spatial HOG/SVM | `28.58% / 51.84%` | `36.85%` | `9.39%` | `2.55%` | Không giới hạn |
| **`ROI + HOG/SVM`** | Graph segmentation / region merging → HOG/SVM | `31.98% / 26.31%` | `28.87%` | `6.38%` | `3.09%` | `3` |
| **`Sliding Window (improved)`** | HOG pyramid → head SVM → HOG/SVM | `12.00% / 23.08%` | `15.79%` | `3.37%` | `1.51%` | `3` |

> Lưu ý: Hai nhánh đánh giá trên tập kiểm thử khác nhau (`834` ảnh chuẩn YOLO vs `688` ảnh protocol lịch sử HOG/SVM). Không xem accuracy phân loại crop của HOG là chất lượng detection toàn ảnh; `no-helmet` và localization của nhóm cổ điển còn yếu. Chi tiết đầy đủ xem tại [reports/benchmark.md](reports/benchmark.md) và [src/yolo_cpp/REPORT.md](src/yolo_cpp/REPORT.md).

---

## 2. Dữ liệu (`hello-og-helmet-safety`)

- **Nguồn dữ liệu**: Roboflow (`hello-og/helmet-and-number-plate-detection-for-motorbike-safety-iityz-9ttcn`, version `1`), tải qua [src/download_data.py](src/download_data.py).
- **Tiền xử lý cho YOLO ([src/pipeline/preprocess.py](src/pipeline/preprocess.py))**: Lọc giữ lại 2 nhãn mục tiêu `helmet` (`0`) và `no-helmet` (`1`), loại bỏ các nhãn `bike`, `number-plate` và ảnh không có nhãn tương ứng.

| Tập dữ liệu | Số ảnh | Ảnh rỗng | Tổng số boxes | `[0] helmet` | `[1] no-helmet` | Kích thước box TB (`w × h`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **`train`** | `5,793` | `0` | `18,377` | `12,832` (`69.8%`) | `5,545` (`30.2%`) | `0.065 × 0.103` |
| **`val`** | `1,647` | `0` | `5,172` | `3,489` (`67.5%`) | `1,683` (`32.5%`) | `0.065 × 0.102` |
| **`test`** | `834` | `0` | `2,603` | `1,786` (`68.6%`) | `817` (`31.4%`) | `0.065 × 0.101` |

*(Tiền xử lý cho nhánh HOG/SVM sử dụng [src/preprocess.py](src/preprocess.py) và [scripts/prepare_data.py](scripts/prepare_data.py) với split cố định tại [reports/data_audit/groups.csv](reports/data_audit/groups.csv).)*

---

## 3. Nhánh YOLOv8s (Ultralytics PyTorch Baseline)

- **Cấu hình**: `YOLOv8s` pretrained COCO (`72` fused layers, `11,126,358` tham số, `28.4 GFLOPs`), huấn luyện `50` epochs (`imgsz=640`, `batch=16`, `patience=15`, `lr0=0.01`, `close_mosaic=10`, `device=mps` trên Apple M5 Pro) hết `11,543.60 s` (`~3.21 giờ`), checkpoint tại `weights/yolov8s_helmet_best.pt` (`21.48 MiB`).
- **Tập `val`**: Best `mAP@0.5 = 0.9362` (Epoch 46, `P=0.9222`, `R=0.8814`, `mAP@0.5:0.95 = 0.6663`); Best `mAP@0.5:0.95 = 0.6693` (Epoch 49).
- **Tập `test` (`834` ảnh, `2,603` boxes)**:

| Class ID | Tên nhãn | Số ảnh | Số box (Instances) | Precision (`P`) | Recall (`R`) | `AP@0.5` | `AP@0.5:0.95` |
| :---: | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **All** | **Tất cả** | **834** | **2,603** | **0.918** | **0.895** | **0.940** | **0.681** |
| `0` | `helmet` | 654 | 1,786 | 0.917 | 0.909 | 0.944 | 0.683 |
| `1` | **`no-helmet`** | **424** | **817** | **0.918** | **0.881** | **0.936** | **0.678** |

| Confusion Matrix (Normalized) | Precision-Recall Curve | F1-Confidence Curve |
| :---: | :---: | :---: |
| ![Confusion Matrix](runs/pipeline/eval/yolov8s_helmet_test/confusion_matrix_normalized.png) | ![PR Curve](runs/pipeline/eval/yolov8s_helmet_test/BoxPR_curve.png) | ![F1 Curve](runs/pipeline/eval/yolov8s_helmet_test/BoxF1_curve.png) |

```bash
.venv/bin/python src/download_data.py
.venv/bin/python src/pipeline/preprocess.py
.venv/bin/python src/eda.py
.venv/bin/python src/pipeline/train.py --model yolov8s.pt --epochs 50 --imgsz 640 --batch 16
.venv/bin/python src/pipeline/eval.py --name yolov8s_helmet --split test
.venv/bin/python src/pipeline/predict.py --name yolov8s_helmet --source data/processed/images/test
```

---

## 4. Nhánh TinyYOLO v1 & v2 (C++20 From Scratch)

Toàn bộ động cơ học sâu và phát hiện vật thể được tự cài đặt từ con số `0` trong `src/yolo_cpp/` (`3,777` dòng C++20 thuần, chỉ dùng `stb_image`/`stb_image_write` để đọc/ghi ảnh):
- **Tối ưu đa luồng CPU**: Xây dựng `ThreadPool` C++20 (`parallel_for` / `parallel_for_chunks`) kết hợp `cblas_sgemm` qua Apple Accelerate (có nhánh Pure C++ fallback cho Windows/Linux). Khảo sát `5..12` threads trên `TinyYOLO v1` (`batch=16`, `320×320`) giảm thời gian từ `587.8 ms/batch` (trước tối ưu) xuống `531.5 ms` (`1t`) và **`122.26 ms/batch`** (`12t`, nhanh hơn **~4.8×**).
- **Nâng cấp kiến trúc `TinyYOLO v1 → v2`**:
  - `v1` (`986,524` params, `1.1508 GFLOPs`, `3.77 MiB`): 1 tầng `10×10`, `LeakyReLU`, MSE box $\to$ `grad_check` `7/7 PASS`, `test mAP@0.5 = 0.3125` (`helmet AP50 = 0.355`, `no-helmet AP50 = 0.270`), mất `15.2%` GT box do va chạm ô lưới.
  - `v2` (`2,953,359` params, `1.9965 GFLOPs`, `11.28 MiB`): nâng lên **3-scale ResNet-FPN (`40×40`, `20×20`, `10×10`)** + **9 K-Means anchors** (chỉ còn `2.15%` va chạm trên `test`), **CIoU Loss**, **IoU-aware objectness**, **Mosaic 4 ảnh + Random Scale/Translate + Jitter**, **Warmup Cosine LR** $\to$ **`grad_check` 11/11 PASS**, `val_loss` giảm đơn điệu `6.5444 → 3.7428`, **`test mAP@0.5 = 0.7719`** (`+0.4594`, `Recall = 0.8383`; `helmet AP50 = 0.800`, `no-helmet AP50 = 0.743`).
- Chi tiết toán học và benchmark xem tại [src/yolo_cpp/REPORT.md](src/yolo_cpp/REPORT.md).

```bash
# Build & kiểm tra đạo hàm số (11/11 PASS)
cmake -S src/yolo_cpp -B src/yolo_cpp/build -DCMAKE_BUILD_TYPE=Release
cmake --build src/yolo_cpp/build -j
./src/yolo_cpp/build/grad_check

# Train + eval + predict TinyYOLO v2 (80 epochs, 12 threads)
./src/yolo_cpp/run_train.sh

# Đánh giá hoặc suy luận lẻ với weights đã train
./src/yolo_cpp/build/eval --weights weights/tiny_yolo_v2_best.bin --data data/processed --split test --batch 16 --conf 0.05 --threads 12
./src/yolo_cpp/build/predict --weights weights/tiny_yolo_v2_best.bin --source data/processed/images/test --out runs/yolo_cpp/tiny_yolo_v2_helmet/predictions --conf 0.25 --limit 20
```

---

## 5. Nhánh HOG + SVM (C++23 + Python)

Ba cấu hình được cài đặt bằng C++23 thuần (OpenMP + buffer liên tiếp, không dùng OpenCV) và Python/Pillow:
- **`Hybrid + HOG thuần`**: MobileNetV3-Small (PyTorch CPU) đề xuất vùng đầu $\to$ HOG/SVM phân loại.
- **`ROI`**: Graph segmentation / region merging $\to$ HOG/SVM (tối đa `3` box/ảnh).
- **`Sliding Window (improved)`**: HOG pyramid $\to$ head SVM $\to$ HOG/SVM (tối đa `3` box/ảnh).

Trọng số sẵn trong `models/` đủ để predict mà không cần tải lại dataset hay API key. Chi tiết giao thức và benchmark lịch sử xem tại [reports/benchmark.md](reports/benchmark.md) và [reports/branch_verification.json](reports/branch_verification.json).

```bash
# Build C++23 + chạy unit tests & verify baselines
./scripts/build.sh            # hoặc cmake với -DHELMET_NATIVE=OFF cho binary portable
./scripts/tests.sh
.venv/bin/python scripts/verify_baselines.py --metrics

# Suy luận với các model trong models/
.venv/bin/python src/pipeline.py --threads 4 predict photo.jpg --models models/hybrid --output artifacts/hybrid.png
.venv/bin/python src/pipeline.py --threads 4 predict photo.jpg --models models/roi --output artifacts/roi.png
.venv/bin/python src/pipeline.py --threads 4 predict photo.jpg --models models/improved --output artifacts/sliding.png

# Chuẩn bị dữ liệu & train / evaluate lại nhánh HOG/SVM
.venv/bin/python scripts/prepare_data.py
./scripts/train.sh hybrid     # hoặc roi, improved
.venv/bin/python src/pipeline.py --threads 4 evaluate --models models/hybrid --data data/processed --output artifacts/evaluation_hybrid
```

---

## 6. Cấu trúc thư mục & Cài đặt chung

```text
ML-DM-2026.1/
├── include/, scripts/, models/, tests/, doc/  # Thư viện C++23 & pipeline HOG/SVM + Hybrid
├── src/
│   ├── download_data.py                       # Tải dataset Roboflow
│   ├── preprocess.py, pipeline.py, ...        # Tiền xử lý & pipeline HOG/SVM
│   ├── eda.py                                 # Thống kê dataset
│   ├── pipeline/                              # Tiền xử lý, train, eval, predict YOLOv8s
│   └── yolo_cpp/                              # Động cơ TinyYOLO v1/v2 C++20 From Scratch + REPORT.md
├── weights/                                   # Checkpoint tốt nhất (yolov8s, tiny_yolo_v1, tiny_yolo_v2)
├── runs/                                      # Kết quả log, biểu đồ, predictions của YOLOv8s & TinyYOLO
├── reports/benchmark.md                       # Bảng tổng hợp benchmark toàn bộ các mô hình
├── CMakeLists.txt, requirements.txt, requirements-hybrid.txt
└── README.md
```

### Cài đặt môi trường
```bash
python3 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python -m pip install -r requirements-hybrid.txt  # Nếu chạy Hybrid HOG/SVM
```
