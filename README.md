# Motorbike helmet detection — HOG + SVM

Nhánh này giữ ba cấu hình, không dùng OpenCV:

| Cấu hình | Pipeline | Head F1 | mAP50 | Max box |
|---|---|---:|---:|---:|
| Hybrid + HOG thuần | CNN khoanh đầu → spatial HOG/SVM | 36.85% | 9.39% | Không giới hạn |
| ROI | Graph segmentation/region merging → HOG/SVM | 28.87% | 6.38% | 3 |
| Sliding Window (`improved`) | HOG pyramid → head SVM → HOG/SVM | 15.79% | 3.37% | 3 |

Cùng 688 ảnh test, 897 đầu. Đây là test đã được xem ở các lượt trước, nhóm scene
suy từ tên file chưa được xác minh. Hybrid dùng 5.924 ảnh train và pretrained
ImageNet; hai baseline dùng subset ≤3 đầu (4.708 ảnh, riêng ROI lấy 1.600).
Các phạm vi train và chính sách cap khác nhau. Xem [benchmark](reports/benchmark.md).
Không xem accuracy phân loại crop là chất lượng detection; no-helmet và localization
vẫn yếu. Không cấu hình nào bị ép phải trả đủ số box.

C++23 tự cài HOG, resize, linear SVM, region proposals và NMS; dùng OpenMP và buffer
liên tiếp. Python/Pillow chuẩn bị dữ liệu và điều phối. Hybrid dùng PyTorch/torchvision
CPU cho MobileNetV3-Small và autograd; neck, target, loss, decoder và NMS tự cài.
Hybrid thuần HOG chỉ trích đặc trưng từ grayscale, không chạy HSV/LBP hoặc đọc RGB ở tầng SVM.

## Cài đặt và build

Cần CMake ≥3.25, compiler C++23 và OpenMP. Môi trường đã kiểm tra: GCC 16.2.1,
Python 3.14. Dependencies hybrid CPU được pin trong `requirements-hybrid.txt`.

```bash
sudo pacman -S --needed base-devel cmake  # Arch Linux
# Ubuntu/Debian: sudo apt install build-essential cmake
python3 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python -m pip install -r requirements-hybrid.txt  # Khi dùng hybrid
./scripts/build.sh
```

Script build dùng `-march=native` và HOG angle lookup như cấu hình đã giữ.
Dùng CMake với `-DHELMET_NATIVE=OFF` nếu cần binary portable; kiểm tra lại trên CPU đích.

## Predict

Trọng số trong `models/` đủ để predict, không cần dataset/API key hay tải pretrained
weights lúc chạy. CLI mặc định chọn ROI. Mỗi lệnh ghi ảnh và JSON cùng tên.

```bash
.venv/bin/python src/pipeline.py --threads 4 predict photo.jpg \
  --models models/hybrid --output artifacts/hybrid.png
.venv/bin/python src/pipeline.py --threads 4 predict photo.jpg \
  --models models/roi --output artifacts/roi.png
.venv/bin/python src/pipeline.py --threads 4 predict photo.jpg \
  --models models/improved --output artifacts/sliding.png
```

Nhãn: `1` helmet, `-1` no-helmet, `0` unknown. Box là vùng đầu; chưa xác minh người đó
có đang lái xe hay không. Hybrid có thể trả 0 hoặc nhiều box; ROI/Sliding trả 0–3.

## Dữ liệu, train và evaluate

Dataset cũ: `hello-og/helmet-and-number-plate-detection-for-motorbike-safety-iityz-9ttcn`,
version 1, Roboflow. Xem [attribution](reports/hybrid/dataset_attribution.txt) và
[proposal](doc/motorbike_helmet_detection_proposal_HOGSVM.pdf). Ảnh publisher đã stretch
về 640×640; nhãn và nguồn ảnh còn nhiễu.

```bash
cp .env.example .env  # Chỉ khi chưa có .env; điền ROBOFLOW_API_KEY
.venv/bin/python src/download_data.py  # Bỏ qua nếu dataset đã tồn tại
.venv/bin/python scripts/prepare_data.py
./scripts/train.sh hybrid  # Hoặc roi, improved
```

Split cố định ở `reports/data_audit/groups.csv`. Trainer ghi vào `artifacts/`, không
ghi đè `models/`; có thể tạo nhiều GB cache. Hybrid train head 12 epochs trên CPU,
backbone frozen, chọn checkpoint và ngưỡng bằng validation. Classifier spatial HOG/SVM
đã chọn từ lượt trước được giữ nguyên trong `models/hybrid/helmet_hog.svm`.
Thư viện SVM C++ vẫn dùng để train các baseline cổ điển.

```bash
.venv/bin/python src/pipeline.py --threads 4 evaluate --models models/hybrid \
  --data data/processed --output artifacts/evaluation_hybrid
.venv/bin/python src/pipeline.py --threads 4 evaluate --models models/roi \
  --data data/processed_top3 --output artifacts/evaluation_roi
```

Đổi `--models` sang `artifacts/<baseline>` để chấm lần train mới. Trainer hiện cố định
protocol dataset cũ; đổi DATA/RAW/OUT và dùng thư mục riêng khi thử dataset/split khác.

Kiểm chứng sau dọn: [branch_verification.json](reports/branch_verification.json).

## Kiểm tra và format

```bash
./scripts/tests.sh
.venv/bin/python scripts/verify_baselines.py --metrics
.venv/bin/python scripts/verify_runtime.py --all-hog-scores  # Cần dữ liệu local
.venv/bin/python scripts/report.py
.venv/bin/python scripts/benchmark_hybrid.py  # Timing mới ghi vào artifacts/
./scripts/format.sh  # Cần clang-format, rg và uv
```

Format C++ theo `.clang-format`, Python theo `pyproject.toml`. `PYTHON` và `BUILD_JOBS`
có thể override trong shell scripts. Kiểm tra hash/metrics không cần dataset hoặc PyTorch;
kiểm tra hybrid chỉ chạy khi đã cài dependencies tương ứng.

- `include/`, `src/`: thư viện C++ và dữ liệu/train/inference cho ba cấu hình.
- `models/`: model runtime, config và SHA-256; không thay trọng số khi dọn.
- `reports/`: metrics, predictions nén, PDF và benchmark lịch sử.
- `scripts/`, `tests/`: các lệnh tái lập và kiểm tra.
- `data/`, `artifacts/`, `build/`, `.venv/`, `.env`: giữ cục bộ, không đưa lên Git.

Các PDF và JSON latency của ba cấu hình được giữ làm benchmark lịch sử; có thể
có phần so sánh với các lượt thử trước. Model và code chỉ còn ba pipeline ở trên.

Các file thực thi và phụ thuộc chính:

- Sliding Window: `src/improve.py`, `src/main.cpp`, `src/propose.cpp`, `include/detector.hpp`.
- ROI: `src/train_roi.py`, `src/roi.cpp`, `include/region_proposal.hpp`.
- Hybrid + HOG: `src/train_hybrid.py`, `src/head_network.py`, `src/hybrid_features.cpp`, `include/hybrid.hpp`.
- Dùng chung: `src/pipeline.py`, dữ liệu/download/preprocess/audit, HOG/SVM và image I/O.
