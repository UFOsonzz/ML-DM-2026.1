# Tiny-YOLO C++20 From Scratch — Lộ trình vừa học vừa code

## 1. Mục tiêu kiến trúc
Xây dựng hoàn chỉnh một mạng **Tiny-YOLO** bằng **C++20 thuần** (không dùng PyTorch/LibTorch/OpenCV), chỉ sử dụng:
- `stb_image.h` & `stb_image_write.h` để đọc/ghi ảnh `.jpg`/`.png`.
- Apple `Accelerate` (`cblas_sgemm`) có sẵn trên macOS để tăng tốc phép nhân ma trận trong `Conv2d`.

Thông số mạng mục tiêu cho bài toán nhận diện mũ bảo hiểm (`helmet`, `no-helmet`):
- **Đầu vào**: `[N, 3, 320, 320]` (chuẩn hóa về `[0, 1]`).
- **Backbone + Head**: 5 lần `MaxPool2d(2x2)` (giảm kích thước 32 lần) + `Conv2d 1x1` ở cuối.
- **Đầu ra**: `[N, 12, 10, 10]` (lưới `S = 10`, mỗi ô dự đoán `B = 2` bounding boxes và `C = 2` classes → `2 * 5 + 2 = 12` kênh):
  `[tx1, ty1, tw1, th1, c1, tx2, ty2, tw2, th2, c2, p_helmet, p_no_helmet]`.

---

## 2. Cấu trúc thư mục

```text
src/yolo_cpp/
├── CMakeLists.txt
├── architecture.md               # Tài liệu lộ trình này
├── third_party/
│   ├── stb_image.h               # Header đọc ảnh
│   └── stb_image_write.h         # Header ghi ảnh
├── include/
│   ├── tensor.hpp                # Bài 1: Tensor 4D (NCHW) + grad + khởi tạo He/Xavier
│   ├── layers.hpp                # Bài 2: Conv2d (im2col+BLAS), BatchNorm2d, LeakyReLU, MaxPool2d
│   ├── model.hpp                 # Bài 3: Kiến trúc TinyYOLO + save/load weights (.bin)
│   ├── loss.hpp                  # Bài 4: YoloLoss (Forward + Backward giải tích)
│   ├── optimizer.hpp             # Bài 5: AdamW + Gradient Clipping
│   ├── dataset.hpp               # Bài 6: Đọc data/processed/ + resize + flip + grid target
│   └── metrics.hpp               # Bài 7: Decode box, IoU, NMS, mAP@0.5
└── src/
    ├── stb_impl.cpp              # Biên dịch stb_image một lần vào thư viện tĩnh yolo_stb
    ├── grad_check.cpp            # Bài 2 & 4: Kiểm tra đạo hàm số trước khi train
    ├── train.cpp                 # Bài 8: Overfit 16 ảnh -> Train 5.793 ảnh
    ├── eval.cpp                  # Bài 8: Đánh giá trên 834 ảnh test
    └── predict.cpp               # Bài 8: Chạy inference & vẽ khung đỏ/xanh
```

---

## 3. Lộ trình 8 bài học & thực hành

1. **Bài 1 — `include/tensor.hpp`**:
   - Hiểu bộ nhớ phẳng `NCHW`, `data` vs `grad`, hàm truy cập `at(n, c, h, w)` và khởi tạo trọng số Kaiming/He, Xavier.
2. **Bài 2 — `include/layers.hpp` + `src/grad_check.cpp`**:
   - Hiểu cơ chế `forward()` và `backward()` (Chain Rule) của `LeakyReLU`, `MaxPool2d`, `BatchNorm2d`, và `Conv2d` (`im2col`/`col2im` + `cblas_sgemm`).
   - Kiểm chứng từng layer bằng đạo hàm số (sai số tương đối `< 1e-3`).
3. **Bài 3 — `include/model.hpp`**:
   - Ghép các layer thành mạng `TinyYOLO`, đếm tổng tham số, lưu/nạp file trọng số nhị phân `.bin`.
4. **Bài 4 — `include/loss.hpp` + `src/grad_check.cpp`**:
   - Viết `YoloLoss` (gồm Localization Loss, Objectness/No-object Confidence Loss, Classification Loss) và đạo hàm trực tiếp theo logits.
   - Chạy `grad_check` cho toàn bộ hàm loss.
5. **Bài 5 — `include/optimizer.hpp`**:
   - Cài đặt thuật toán `AdamW` (moment bậc 1, bậc 2, bias correction, weight decay) và gradient norm clipping.
6. **Bài 6 — `include/dataset.hpp`**:
   - Đọc ảnh từ `data/processed/images/{train,val,test}`, resize bilinear về `320x320`, random horizontal flip, và encode nhãn `.txt` vào lưới `10x10`.
7. **Bài 7 — `include/metrics.hpp`**:
   - Cài `compute_iou`, `decode_predictions`, `nms` và `compute_map50`.
8. **Bài 8 — `src/train.cpp`, `src/eval.cpp`, `src/predict.cpp`**:
   - Cột mốc 1: Overfit thành công trên 16 ảnh (loss tiến về 0).
   - Cột mốc 2: Train đầy đủ trên 5.793 ảnh train, đánh giá trên 834 ảnh test và xuất ảnh dự đoán để so sánh trực tiếp với `YOLOv8s`.

---

## 4. Lệnh biên dịch & chạy

```bash
cmake -S src/yolo_cpp -B src/yolo_cpp/build
cmake --build src/yolo_cpp/build -j

./src/yolo_cpp/build/grad_check
./src/yolo_cpp/build/train
./src/yolo_cpp/build/eval
./src/yolo_cpp/build/predict
```
