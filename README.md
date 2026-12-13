# Motorbike helmet detection — HOG + SVM

Project Machine Learning trên nhánh `feature/hog_svm`. C++23 tự cài resize, HOG,
HSV/LBP, linear SVM, region proposals và NMS; dùng OpenMP, buffer liên tiếp và
batch để chạy CPU. Không dùng OpenCV. libjpeg chỉ giải mã JPEG; Python/Pillow
chuẩn bị dữ liệu và điều phối. Hybrid dùng PyTorch/torchvision cho CNN và autograd.

## Các baseline giữ lại

| Baseline | Khoanh vùng → phân loại | Head F1 | mAP50 | Số box tối đa |
|---|---|---:|---:|---:|
| `improved` | Sliding HOG pyramid → HOG/SVM | 15.79% | 3.37% | 3 |
| `roi` | Graph/region merging → HOG/SVM | 28.87% | 6.38% | 3 |
| `enhanced` | ROI + head SVM theo kích thước → HOG/HSV/LBP SVM | 26.37% | 8.04% | 3 |
| `hybrid` (HOG) | MobileNetV3-Small + head detector → HOG/SVM | 36.85% | 9.39% | Không giới hạn |
| `hybrid` (rich) | Cùng head detector → HOG/HSV/LBP SVM | 36.85% | 11.39% | Không giới hạn |

Cùng 688 ảnh test, 897 đầu. Hybrid có thể trả 0 hoặc nhiều box, không ép đủ box.
Hybrid head train trên 5.924 ảnh; baseline cổ điển dùng subset ≤3 đầu (4.708 ảnh,
riêng ROI lấy 1.600). Hybrid có pretrained ImageNet và khác chính sách cap.
Test đã được xem ở các lượt trước, nhóm scene suy từ tên file chưa được xác minh;
đây là so sánh thăm dò. Hybrid còn nhiều false positive, AP no-helmet thấp và
localization chưa tốt. Không suy detection accuracy từ accuracy phân loại crop.

Xem [bảng so sánh](reports/comparison.md), báo cáo
[hybrid](reports/hybrid/report.pdf), [enhanced](reports/enhanced/report.pdf),
[ROI](reports/roi/report.pdf), [sliding](reports/improved/report.pdf).
Các PDF là kết quả đóng băng của từng lượt; hướng dẫn lệnh hiện hành nằm ở README này.

## Cài đặt và build

Linux, compiler hỗ trợ C++23 (đã kiểm tra GCC 16.2.1), CMake ≥3.25, OpenMP và libjpeg.
Python 3.14 là môi trường hybrid đã kiểm tra; xem pin CPU trong
`requirements-hybrid.txt` nếu dùng phiên bản Python khác.

```bash
sudo pacman -S --needed base-devel cmake libjpeg-turbo  # Arch Linux
# Ubuntu/Debian: sudo apt install build-essential cmake libjpeg-dev
python3 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
# Chỉ cần khi dùng hybrid:
.venv/bin/python -m pip install -r requirements-hybrid.txt
./scripts/build.sh
```

Build mặc định dùng `-march=native` và HOG angle lookup như lượt train đã giữ.
Binary chỉ dùng trên CPU tương thích. Khi cần binary portable, dùng CMake trực tiếp
với `-DHELMET_NATIVE=OFF`; kiểm tra lại sai số/tốc độ trên máy đích.

## Predict bằng model có sẵn

Trọng số nhỏ và config được lưu trong `models/`, clone repository là có thể predict;
không cần dataset hay API key, hybrid không tải pretrained weights lúc predict.
`pipeline.py predict` mặc định dùng enhanced.

```bash
.venv/bin/python src/pipeline.py --threads 4 predict photo.jpg \
  --models models/hybrid --output artifacts/hybrid_prediction.png
.venv/bin/python src/train_hybrid.py --threads 4 predict --image photo.jpg \
  --models models/hybrid --descriptor rich --output artifacts/hybrid_rich.png
.venv/bin/python src/pipeline.py --threads 4 predict photo.jpg \
  --models models/enhanced --output artifacts/enhanced_prediction.png
# --models models/roi hoặc --models models/improved để đối chiếu.
```

Mỗi lệnh ghi ảnh và JSON cùng tên. Nhãn: `1` helmet, `-1` no-helmet, `0` unknown.
Khoanh vùng là head/helmet, chưa xác minh người đó có đang điều khiển xe hay không.

## Dữ liệu, train và evaluate

Dùng dataset Roboflow cũ `hello-og/helmet-and-number-plate-detection-for-motorbike-safety-iityz-9ttcn`,
version 1. [Attribution](reports/hybrid/dataset_attribution.txt) và
[proposal gốc](doc/motorbike_helmet_detection_proposal_HOGSVM.pdf).
Ảnh đã được publisher stretch về 640×640, nhãn và nguồn ảnh còn nhiễu.

```bash
cp .env.example .env  # Điền ROBOFLOW_API_KEY; không commit .env.
.venv/bin/python src/download_data.py
.venv/bin/python scripts/prepare_data.py
./scripts/train.sh hybrid       # Hoặc enhanced, roi, improved.
```

Nếu dataset đã tồn tại, bỏ qua bước download. Script chuẩn bị dùng split cố định ở
`reports/data_audit/groups.csv`, kiểm tra manifest và tạo subset ≤3 đầu. Dữ liệu và
cache giữ cục bộ trong `data/`, `artifacts/`; train có thể tạo nhiều GB feature cache.
Hybrid train 12 epochs CPU, backbone frozen; checkpoint/head threshold/NMS chọn trên
validation, sau đó chọn ngưỡng SVM trên proposals validation. HOG/SVM được giữ từ
enhanced để tách ảnh hưởng của head detector. Trọng số runtime đã chọn nằm trong
`models/`; các lần train mới chỉ ghi vào `artifacts/<baseline>/`, không ghi đè baseline.
Checkpoint/cache cũ trước cleanup đã được bỏ khỏi working tree; lần train đầu tạo lại.

```bash
# Chấm model hybrid đã giữ trên toàn bộ 847 test:
.venv/bin/python src/pipeline.py --threads 4 evaluate --models models/hybrid \
  --data data/processed --output artifacts/evaluation_hybrid
# Chấm classical trên cùng subset 688 test:
.venv/bin/python src/pipeline.py --threads 4 evaluate --models models/enhanced \
  --data data/processed_top3 --output artifacts/evaluation_enhanced
```

Đổi `--models` sang `artifacts/<baseline>` để chấm model vừa train.
Không tự chọn lại config bằng test. Để thử dữ liệu/split khác, dùng thư mục riêng và
điều chỉnh các hằng DATA/RAW/OUT trong trainer; script hiện cố định protocol dataset cũ.

Kiểm chứng sau dọn: [cleanup_verification.json](reports/cleanup_verification.json).

## Kiểm tra và bố cục

```bash
./scripts/tests.sh
.venv/bin/python scripts/verify_baselines.py --metrics
# So khớp inference 2 ảnh thật với predictions cũ, cần dataset local:
.venv/bin/python scripts/verify_runtime.py
.venv/bin/python scripts/report.py
# Benchmark hybrid, cần dataset local; kết quả mới ghi vào artifacts/:
.venv/bin/python scripts/benchmark_hybrid.py
```

`verify_baselines.py` kiểm tra SHA-256 model/config/metrics và tính lại metrics từ
predictions nén, không cần ảnh dataset hoặc PyTorch. `tests.sh` build và chạy CTest,
Python tests; phần hybrid chạy thêm khi đã cài dependencies tùy chọn.
`PYTHON=/path/to/python` và `BUILD_JOBS=2` có thể override trong các shell scripts.

- `include/`, `src/`: thư viện C++ và pipeline dữ liệu/train/inference.
- `models/`: chỉ trọng số runtime đã chọn, config và SHA-256.
- `reports/`: bốn baseline, dự đoán test nén, split, bảng so sánh và kiểm chứng sau dọn.
- `scripts/`: build, test, chuẩn bị dữ liệu, train, kiểm tra baseline và benchmark.
- `tests/`: kiểm tra số học, geometry, features, SVM và hybrid.
- `data/`, `.venv/`, `artifacts/`, `build/`: dữ liệu/môi trường/output cục bộ, Git bỏ qua.

Không giữ cascade/top1/attention reports, candidate models, cache nhiều vòng,
ZIP đóng gói trùng lặp và các script báo cáo cũ trong working tree.
Model và metrics đã chọn không được train lại khi dọn project.
