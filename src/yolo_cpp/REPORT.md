# Báo cáo Kỹ thuật: Tự cài đặt Tiny-YOLO từ đầu bằng C++20 (From Scratch)

Tài liệu này tổng hợp toàn bộ kiến thức toán học, kiến trúc phần mềm và kỹ thuật tối ưu hiệu năng được dùng để tự xây dựng từ đầu (*from scratch*) toàn bộ động cơ học sâu và phát hiện vật thể (`TinyYOLO v1 → v2`) bằng **C++20 thuần** tại `src/yolo_cpp/` (**3,777 dòng** trên `8` tệp header cốt lõi + `4` chương trình CLI) — **không phụ thuộc PyTorch, LibTorch, ONNX Runtime, OpenCV hay OpenMP**.

| Module / Tệp | Số dòng | Vai trò cốt lõi |
| :--- | :---: | :--- |
| [include/tensor.hpp](file:///Users/nguyenphong/HUST/2026.1/IT3190_IntroML/ML-DM-2026.1/src/yolo_cpp/include/tensor.hpp) | `87` | Tensor 4D layout `NCHW` (`data` + `grad`), khởi tạo Kaiming/Xavier |
| [include/thread_pool.hpp](file:///Users/nguyenphong/HUST/2026.1/IT3190_IntroML/ML-DM-2026.1/src/yolo_cpp/include/thread_pool.hpp) | `188` | Bộ lập lịch đa luồng `ThreadPool` C++20 (`parallel_for`, `parallel_for_chunks`) |
| [include/layers.hpp](file:///Users/nguyenphong/HUST/2026.1/IT3190_IntroML/ML-DM-2026.1/src/yolo_cpp/include/layers.hpp) | `732` | Wrapper `sgemm`, `Conv2d` (`im2col`/`col2im`), `BatchNorm2d`, `LeakyReLU`, `MaxPool2d`, `Upsample2x`, concat/add |
| [include/model.hpp](file:///Users/nguyenphong/HUST/2026.1/IT3190_IntroML/ML-DM-2026.1/src/yolo_cpp/include/model.hpp) | `423` | `YoloConfig`, `ConvBNAct`, `ResBlock`, kiến trúc `TinyYOLO v2` (ResNet-FPN 3 tầng) & lưu/nạp `.bin` |
| [include/loss.hpp](file:///Users/nguyenphong/HUST/2026.1/IT3190_IntroML/ML-DM-2026.1/src/yolo_cpp/include/loss.hpp) | `362` | `ciou_loss_and_grad`, `bce_with_logits`, ghép anchor (`anchor_t=4.0`), `YoloLoss` 3 tầng |
| [include/optimizer.hpp](file:///Users/nguyenphong/HUST/2026.1/IT3190_IntroML/ML-DM-2026.1/src/yolo_cpp/include/optimizer.hpp) | `128` | `AdamW`, Global $L_2$ Gradient Clipping, `warmup_cosine_lr` |
| [include/dataset.hpp](file:///Users/nguyenphong/HUST/2026.1/IT3190_IntroML/ML-DM-2026.1/src/yolo_cpp/include/dataset.hpp) | `370` | Đọc `stb_image`, bilinear resize, `Mosaic` 4 ảnh, Random Scale/Translate, RGB/Contrast Jitter |
| [include/metrics.hpp](file:///Users/nguyenphong/HUST/2026.1/IT3190_IntroML/ML-DM-2026.1/src/yolo_cpp/include/metrics.hpp) | `302` | `decode_predictions`, `NMS`, `compute_map50` |
| `src/{grad_check,train,eval,predict,stb_impl}.cpp` + `CMakeLists.txt` + `run_train.sh` | `1,185` | 4 tệp CLI kiểm chứng, huấn luyện, đánh giá, dự đoán & cấu hình build đa nền tảng |

---

## 1. Tổng quan bài toán & Dữ liệu

- **Mục tiêu**: Xây dựng mô hình **Tiny-YOLO** thuần C++ (từ cấu trúc dữ liệu `Tensor`, phép tích chập `Conv2d`, lan truyền ngược `Backward`, hàm mất mát `YoloLoss`, bộ tối ưu `AdamW`, bộ nạp ảnh, đến `NMS` & `mAP@0.5`) để đối chiếu trực tiếp với pipeline chuẩn **Ultralytics YOLOv8s** và nhánh **HOG + SVM** trên cùng repo.
- **Bộ dữ liệu**: `hello-og-helmet-safety` (Roboflow), sau tiền xử lý cho YOLO bởi [src/pipeline/preprocess.py](file:///Users/nguyenphong/HUST/2026.1/IT3190_IntroML/ML-DM-2026.1/src/pipeline/preprocess.py) gồm 2 lớp: `[0] helmet`, `[1] no-helmet`:
  - `train`: `5.793` ảnh (`18.377` boxes: `69.8%` helmet, `30.2%` no-helmet)
  - `val`: `1.647` ảnh (`5.172` boxes: `67.5%` helmet, `32.5%` no-helmet)
  - `test`: `834` ảnh (`2.603` boxes: `68.6%` helmet, `31.4%` no-helmet)
  - Kích thước box trung bình: `0.065 × 0.102` (vật thể nhỏ).
- **Thư viện bên thứ 3 tối thiểu**:
  - `third_party/stb_image.h` & `stb_image_write.h` (single-header C/C++ để đọc/ghi ảnh, biên dịch 1 lần thành `libyolo_stb.a` qua `src/stb_impl.cpp`).
  - `Accelerate` framework (tùy chọn có sẵn trên macOS để tăng tốc nhân ma trận BLAS, có nhánh fallback **Pure C++** để chạy trên mọi hệ điều hành).

---

## 2. Cấu trúc Tensor & Khởi tạo Trọng số ([include/tensor.hpp](file:///Users/nguyenphong/HUST/2026.1/IT3190_IntroML/ML-DM-2026.1/src/yolo_cpp/include/tensor.hpp))

### 2.1. Layout bộ nhớ `NCHW` phẳng
Thay vì lồng nhiều `std::vector` gây phân mảnh RAM và lỡ CPU cache, toàn bộ tensor 4D `(N, C, H, W)` được lưu vào **một mảng phẳng `std::vector<float>` liên tiếp** song song hai trường:
- `data`: giá trị tiến (pixel, feature map, trọng số).
- `grad`: đạo hàm $\frac{\partial L}{\partial x}$ tích lũy trong bước lan truyền ngược.

Công thức ánh xạ tọa độ `(ni, ci, hi, wi)` theo Horner (ép `std::size_t` sớm để chống tràn số nguyên):
$$\text{index}(n_i, c_i, h_i, w_i) = (((n_i \cdot C + c_i) \cdot H + h_i) \cdot W + w_i)$$

### 2.2. Khởi tạo trọng số Kaiming (He) & Xavier (Glorot)
Để tránh *Symmetry Breaking failure* (khởi tạo 0), *Vanishing* hoặc *Exploding Gradients* khi train từ đầu:
- **Kaiming / He Init** (dùng cho `Conv2d` đi sau bởi `LeakyReLU`): giữ phương sai tín hiệu ổn định bằng
  $$W \sim \mathcal{N}\!\left(0,\; \sqrt{\frac{2}{\text{fan\_in}}}\right), \quad \text{fan\_in} = C_{\text{in}} \cdot K \cdot K$$
- **Xavier / Glorot Init** (dùng cho tầng Detection Head `1×1` tuyến tính xuất logits):
  $$W \sim \mathcal{N}\!\left(0,\; \sqrt{\frac{2}{\text{fan\_in} + \text{fan\_out}}}\right)$$

---

## 3. Các tầng CNN & Lan truyền ngược ([include/layers.hpp](file:///Users/nguyenphong/HUST/2026.1/IT3190_IntroML/ML-DM-2026.1/src/yolo_cpp/include/layers.hpp))

Mọi tầng đều kế thừa lớp trừu tượng `Layer` với hai hàm đối xứng `forward(input)` và `backward(grad_output)`:

### 3.1. `Conv2d` với `im2col` / `col2im` + Wrapper `sgemm` đa nền tảng
Nếu cài tích chập bằng 6 vòng `for` lồng nhau, 1 epoch trên `5.793` ảnh sẽ cực chậm. Ta quy bài toán tích chập `(N, C_in, H_in, W_in)` → `(N, C_out, H_out, W_out)` về **phép nhân ma trận (GEMM)**:
- Đặt $M = C_{\text{out}}$, $K_{\text{col}} = C_{\text{in}} \cdot K^2$, $N_{\text{col}} = H_{\text{out}} \cdot W_{\text{out}}$.
- **`im2col`**: trải từng cửa sổ $C_{\text{in}} \times K \times K$ (có zero-padding ở biên) thành các cột của ma trận $X_{\text{col}} \in \mathbb{R}^{K_{\text{col}} \times N_{\text{col}}}$.
- **Forward**: $Y_n = W \cdot X_{\text{col}} + b$ (1 lời gọi `sgemm`).
- **Backward**:
  1. Đạo hàm bias: $db_c \mathrel{+}= \sum_{s} dY_n[c, s]$
  2. Đạo hàm trọng số (tích lũy qua batch với $\beta = 1$): $dW \mathrel{+}= dY_n \cdot X_{\text{col}}^T$
  3. Đạo hàm cột đầu vào: $dX_{\text{col}} = W^T \cdot dY_n$
  4. **`col2im`**: cộng dồn (`+=`) các cột của $dX_{\text{col}}$ về đúng tọa độ pixel trên `grad_input` (vì 1 pixel đầu vào tham gia vào nhiều cửa sổ trượt chồng lấp nhau).
- **Tính di động của `sgemm`**:
  - Trên **macOS** (`USE_ACCELERATE`): gọi `cblas_sgemm` của **Apple Accelerate** tận dụng bộ tăng tốc ma trận phần cứng AMX/NEON.
  - Trên **Windows / Linux** (`#else`): tự động chuyển sang nhánh **Pure C++** cài đủ cả 4 chế độ transpose, sử dụng thứ tự vòng lặp `i -> k -> j` thân thiện với CPU cache và auto-vectorization của trình biên dịch (`-O3`).

### 3.2. `BatchNorm2d` (Chuẩn hóa theo Batch)
Giúp mạng CNN 7 tầng train từ đầu không bị lệch phân phối (*Internal Covariate Shift*):
- **Train mode**: chuẩn hóa theo từng kênh $c$ trên $M = N \cdot H \cdot W$ phần tử ($\mu_c, \sigma_c^2$), lưu $\hat{x}$ và $\text{inv\_std}_c = (\sigma_c^2 + \epsilon)^{-1/2}$, đồng thời cập nhật `running_mean` và `running_var` theo EMA (`momentum = 0.1`).
- **Eval mode**: chuẩn hóa bằng `running_mean` & `running_var` cố định.
- **Backward**: tính $d\beta_c = \sum dy$, $d\gamma_c = \sum dy \cdot \hat{x}$, và lan truyền ngược chính xác qua cả thống kê $\mu_c, \sigma_c^2$:
  $$\frac{\partial L}{\partial x_i} = \frac{\gamma_c \cdot \text{inv\_std}_c}{M} \Big(M \cdot dy_i - d\beta_c - \hat{x}_i \cdot d\gamma_c\Big)$$

### 3.3. `LeakyReLU(0.1)` và `MaxPool2d(2×2, stride=2)`
- **`LeakyReLU(0.1)`**: $f(x) = \max(x, 0.1x)$, giữ gradient `0.1` ở miền âm để tránh chết nơ-ron.
- **`MaxPool2d`**: lưu `argmax_indices_` lúc `forward`; lúc `backward`, đẩy `grad_output` ngược về đúng vị trí `argmax` (dùng `+=`).

---

## 4. Kiến trúc mạng `TinyYOLO` & Checkpoint `.bin` ([include/model.hpp](file:///Users/nguyenphong/HUST/2026.1/IT3190_IntroML/ML-DM-2026.1/src/yolo_cpp/include/model.hpp))

Mạng được thiết kế hoàn toàn **Fully Convolutional** (không dùng tầng `Linear` nặng nề như YOLOv1), có **`986,524` tham số** (~`3.8 MB` khi lưu file nhị phân):

| Khối | Cấu trúc | Output Shape (`imgsz=320`) | Khởi tạo |
| :--- | :--- | :---: | :--- |
| **Block 1** | `Conv(3→16, 3×3, p=1, nobias) → BN(16) → LeakyReLU → MaxPool(2)` | `(N, 16, 160, 160)` | Kaiming |
| **Block 2** | `Conv(16→32, 3×3, p=1, nobias) → BN(32) → LeakyReLU → MaxPool(2)` | `(N, 32, 80, 80)` | Kaiming |
| **Block 3** | `Conv(32→64, 3×3, p=1, nobias) → BN(64) → LeakyReLU → MaxPool(2)` | `(N, 64, 40, 40)` | Kaiming |
| **Block 4** | `Conv(64→128, 3×3, p=1, nobias) → BN(128) → LeakyReLU → MaxPool(2)` | `(N, 128, 20, 20)` | Kaiming |
| **Block 5** | `Conv(128→256, 3×3, p=1, nobias) → BN(256) → LeakyReLU → MaxPool(2)` | `(N, 256, 10, 10)` | Kaiming |
| **Neck** | `Conv(256→256, 3×3, p=1, nobias) → BN(256) → LeakyReLU` | `(N, 256, 10, 10)` | Kaiming |
| **Head** | `Conv(256→12, 1×1, p=0, bias=true)` | **`(N, 12, 10, 10)`** | Xavier |

- Mỗi ô trên lưới $S \times S$ (`10×10` cho `imgsz=320`, hoặc `20×20` nếu chạy `--imgsz 640`) dự đoán $B = 2$ bounding box và $C = 2$ xác suất lớp (`2×5 + 2 = 12` kênh):
  `[tx1, ty1, tw1, th1, c1, tx2, ty2, tw2, th2, c2, p_helmet, p_no_helmet]`.
- **Định dạng Checkpoint nhị phân (`.bin`)**: gồm 20 byte header (`magic = 0x594F4C4F` `"YOLO"` + `img_size, grid_size, num_boxes, num_classes`), theo sau là toàn bộ `parameters()` **và cả `running_mean` / `running_var`** của các tầng `BatchNorm2d`. Hàm `TinyYOLO::peek_config()` cho phép `eval` và `predict` tự nhận diện `imgsz`/`grid_size` trực tiếp từ file `.bin`.

---

## 5. Hàm mất mát `YoloLoss` ([include/loss.hpp](file:///Users/nguyenphong/HUST/2026.1/IT3190_IntroML/ML-DM-2026.1/src/yolo_cpp/include/loss.hpp))

Hàm mất mát xử lý trực tiếp trên logits đầu ra (chia trung bình theo batch size $N$) và ghi gradient giải tích trực tiếp vào `pred.grad`:

1. **Ép miền bằng Sigmoid**: $(x, y, w, h) = \sigma(z_{x,y,w,h}) \in (0, 1)$, đảm bảo $w, h > 0$ không bao giờ gây `NaN` khi lấy căn bậc hai.
2. **Chọn Responsible Box ($b^*$)**: tại mỗi ô có vật thể (`has_obj = 1`), tính IoU giữa $B = 2$ box dự đoán với GT box → chỉ box $b^*$ có IoU cao nhất được giao nhiệm vụ học tọa độ.
3. **4 thành phần Loss**:
   - **Localization Loss** ($\lambda_{\text{coord}} = 5.0$, phạt mạnh sai số kích thước nhỏ qua $\sqrt{w + 10^{-6}}, \sqrt{h + 10^{-6}}$):
     $$L_{\text{coord}} = \lambda_{\text{coord}} \left[(x-\hat{x})^2 + (y-\hat{y})^2 + (\sqrt{w}-\sqrt{\hat{w}})^2 + (\sqrt{h}-\sqrt{\hat{h}})^2\right]$$
   - **Objectness Loss** (dùng **BCE with Logits** ổn định số học $\max(z,0) - zt + \ln(1 + e^{-|z|})$, đạo hàm chỉ là $\sigma(z) - t$): target $t = 1$ cho box $b^*$.
   - **No-Object Loss** ($\lambda_{\text{noobj}} = 0.5$): target $t = 0$ cho box còn lại trong ô có vật thể và cả $B = 2$ box tại ~95% ô nền, tránh gradient ô nền lấn át ô chứa người.
   - **Classification Loss**: BCE with Logits cho 2 lớp `helmet`, `no-helmet`.

---

## 6. Bộ tối ưu `AdamW`, Gradient Clipping & Lịch LR ([include/optimizer.hpp](file:///Users/nguyenphong/HUST/2026.1/IT3190_IntroML/ML-DM-2026.1/src/yolo_cpp/include/optimizer.hpp))

- **Global L2 Gradient Norm Clipping (`max_grad_norm = 5.0`)**: tính chuẩn $L_2$ toàn cục $\|g\|_2$, nếu vượt `5.0` thì thu nhỏ toàn bộ gradient cùng một tỷ lệ để giữ nguyên hướng dốc nhất và chống nổ gradient ở các epoch đầu.
- **AdamW (Decoupled Weight Decay)**: lưu 2 moment $m_t, v_t$ và hiệu chỉnh bias $\hat{m}_t, \hat{v}_t$ cho từng tham số; chỉ áp dụng `weight_decay` lên trọng số 4D của `Conv2d` (tự động bỏ qua bias và `gamma`/`beta` của `BatchNorm2d`).
- **Cosine Annealing LR** (`cosine_lr`): giảm mượt `lr` theo từng bước cập nhật từ `lr_max` xuống `lr_min = 0.01 * lr_max`.
- **Early Stopping**: dừng sớm khi `val mAP@0.5` không cải thiện sau `patience = 15` epochs.

---

## 7. Nạp dữ liệu, Augmentation & Mã hóa Grid Target ([include/dataset.hpp](file:///Users/nguyenphong/HUST/2026.1/IT3190_IntroML/ML-DM-2026.1/src/yolo_cpp/include/dataset.hpp))

- **Bilinear Resize 1-pass**: từ ảnh RGB của `stbi_load`, nội suy song tuyến tính về `(img_size, img_size)`, chuẩn hóa `[0, 1]` và chuyển thẳng từ layout `HWC` sang `NCHW`.
- **Data Augmentation (bật khi train thật)**:
  - **Random Horizontal Flip** (`p = 0.5`): lật ngang ảnh đồng thời đảo tâm $c_x \leftarrow 1 - c_x$ cho mọi GT box.
  - **Brightness Jitter**: nhân độ sáng ngẫu nhiên trong `[0.85, 1.15]` và kẹp về `[0, 1]`.
- **Grid Target Encoding**: ánh xạ $(c_x, c_y)$ vào ô `(row, col)` với độ lệch nội ô $t_x, t_y \in [0, 1)$. Khi nhiều vật thể rơi vào cùng 1 ô lưới, ưu tiên giữ box có diện tích `w * h` lớn hơn *(đặc trưng thiết kế 1-object-per-cell của lưới YOLO đơn tầng)*.

---

## 8. Giải mã, NMS & Tính `mAP@0.5` ([include/metrics.hpp](file:///Users/nguyenphong/HUST/2026.1/IT3190_IntroML/ML-DM-2026.1/src/yolo_cpp/include/metrics.hpp))

- **`decode_predictions`**: chuyển logits `(N, 12, S, S)` thành tọa độ góc chuẩn hóa `(x1, y1, x2, y2)` với điểm tin cậy $\text{score} = \sigma(z_c) \cdot \max_k \sigma(z_{p_k})$.
  - Khi **đánh giá (`eval`)**: dùng ngưỡng lọc thấp `conf = 0.05` để giữ toàn bộ phần đuôi của đường cong Precision–Recall.
  - Khi **dự đoán trực quan (`predict`)**: dùng ngưỡng `conf = 0.25` để hiển thị rõ ràng, ít nhiễu.
- **Class-aware `nms` (`iou_thresh = 0.45`)**: sắp xếp giảm dần theo `score`, loại các khung chồng lấp cùng lớp.
- **`compute_map50`**: thực hiện khớp tham lam 1–1 với GT theo ngưỡng `IoU >= 0.5`, tính đường bao Precision đơn điệu từ phải sang trái và tích phân toàn điểm (all-point VOC interpolation) để ra `AP@0.5` từng lớp và `mAP@0.5`.

---

## 9. Kiểm chứng kỹ thuật & Kịch bản đối chiếu với `YOLOv8s`

### 9.1. Kiểm tra đạo hàm số (`grad_check`)
Toàn bộ các tầng và hàm loss đã vượt qua kiểm tra sai số tương đối với đạo hàm số trung tâm ($\epsilon = 5\cdot 10^{-3}$) trên **cả 2 backend Apple Accelerate lẫn Pure C++**:

| Thành phần kiểm tra | Sai số lớn nhất (`Accelerate`) | Sai số lớn nhất (`Pure C++`) | Kết quả |
| :--- | :---: | :---: | :---: |
| `LeakyReLU(0.1)` | `1.59e-05` | `1.59e-05` | **PASS** |
| `MaxPool2d(k=2, s=2)` | `4.91e-07` | `4.91e-07` | **PASS** |
| `BatchNorm2d(C=3)` | `7.65e-03` | `7.65e-03` | **PASS** |
| `Conv2d(2->3, k=3, s=1, p=1, bias)` | `3.92e-04` | `3.92e-04` | **PASS** |
| `Conv2d(3->2, k=3, s=2, p=1, nobias)` | `5.36e-04` | `5.36e-04` | **PASS** |
| `Block(Conv->BN->LeakyReLU->MaxPool)` | `1.31e-03` | `1.31e-03` | **PASS** |
| `YoloLoss(S=2, B=2, C=2)` | `2.92e-03` | — | **PASS** |

### 9.2. Kiểm chứng Overfit 16 ảnh (`runs/yolo_cpp/overfit16`)
Chạy thử 60 epochs (`batch=8`, `lr=3e-3 -> 2e-4`, tắt augmentation, tổng thời gian `31 giây`):
- **Loss**: giảm từ `158.2589` → **`0.0195`** (`coord=0.0001`, `obj=0.0019`, `noobj=0.0157`, `cls=0.0017`).
- **`eval` trên 16 ảnh**: `mAP@0.5 = 0.8568` (`helmet AP@0.5 = 1.000`, `no-helmet AP@0.5 = 0.714`), `Precision = 0.9130`, `Recall = 0.9130`.
- **Tốc độ suy luận (CPU + Accelerate)**: **`22.59 ms/ảnh` (`44.26 FPS`)** (so với `147.9 ms/ảnh` trên CPU của `YOLOv8s`).

### 9.3. Đối chiếu cấu hình huấn luyện tương đương với `YOLOv8s` & Cách chạy
Script [src/yolo_cpp/run_train.sh](file:///Users/nguyenphong/HUST/2026.1/IT3190_IntroML/ML-DM-2026.1/src/yolo_cpp/run_train.sh) tự động build `Release`, chạy `grad_check`, train đầy đủ, đánh giá trên tập `test` (`834` ảnh) và xuất 20 ảnh dự đoán mẫu với cấu hình bám sát `runs/pipeline/yolov8s_helmet/args.yaml`:

| Siêu tham số | `YOLOv8s` (Ultralytics) | `TinyYOLO` (C++20 `run_train.sh`) |
| :--- | :---: | :---: |
| **Số epoch (`epochs`)** | `50` | `50` |
| **Batch size (`batch`)** | `16` | `16` |
| **Early stopping (`patience`)** | `15` | `15` |
| **Weight decay** | `0.0005` (`5e-4`) | `5e-4` |
| **Learning rate decay (`lrf`)** | `0.01` (`lr0 -> 0.01*lr0`) | `0.01` (`1e-3 -> 1e-5` Cosine) |
| **Seed** | `0` | `0` |
| **Kích thước ảnh (`imgsz`)** | `640` | `320` mặc định *(hỗ trợ `IMGSZ=640`)* |
| **Tập dữ liệu** | `data/processed` (`5.793 / 1.647 / 834`) | `data/processed` (`5.793 / 1.647 / 834`) |

**Cách chạy huấn luyện & đánh giá đầy đủ:**
```bash
# Chạy với cấu hình mặc định (imgsz=320, epochs=50, batch=16, patience=15)
./src/yolo_cpp/run_train.sh

# Hoặc chạy ở độ phân giải 640x640 (grid 20x20) giống hệt YOLOv8s
IMGSZ=640 ./src/yolo_cpp/run_train.sh
```

---

## 10. Kết quả thực nghiệm trên toàn bộ tập `test` & So sánh với `YOLOv8s`

Cả hai mô hình đều được đánh giá trên cùng toàn bộ tập `test` của bộ dữ liệu `hello-og-helmet-safety` (**`834` ảnh**, **`2.603` ground-truth boxes**: `1.786` `helmet` và `817` `no-helmet`) trên cùng máy Apple M5 Pro (`5` P-cores + `10` E-cores).

### 10.1. Bảng so sánh tổng hợp: Kiến trúc, Thời gian Train, Tốc độ Infer & Độ chính xác

| Tiêu chí | `TinyYOLO` (C++20 From Scratch) | `YOLOv8s` (Ultralytics / PyTorch) | Ghi chú / Tỷ lệ |
| :--- | :---: | :---: | :--- |
| **Framework & Backend** | C++20 thuần + Apple Accelerate (`cblas_sgemm`) + `ThreadPool` | PyTorch + Ultralytics (MPS / CPU) | Zero ML-framework dependency cho Tiny-YOLO |
| **Pretraining** | **Không** (khởi tạo Kaiming/Xavier từ đầu) | **Có** (Pretrained COCO) | Lợi thế cực lớn của YOLOv8s |
| **Input & Detection Head** | `320×320`, single-scale `10×10` (`2` boxes/cell) | `640×640`, multi-scale FPN/PANet + Anchor-free DFL | YOLOv8s có độ phân giải gấp 4× diện tích & 3 scale |
| **Số tham số** | **`986,524`** (~`0.99M`) | `11,126,358` (~`11.13M`, 72 fused layers) | Tiny-YOLO nhẹ hơn **11.3×** |
| **Chi phí tính toán (Forward)** | **`1.15 GFLOPs`** | `28.40 GFLOPs` | Tiny-YOLO ít hơn **24.7×** FLOPs |
| **Dung lượng Checkpoint** | **`3.77 MiB`** (`3.95 MB`, [best.bin](file:///Users/nguyenphong/HUST/2026.1/IT3190_IntroML/ML-DM-2026.1/runs/yolo_cpp/tiny_yolo_helmet/best.bin)) | `21.48 MiB` (`22.52 MB`, `yolov8s_helmet_best.pt`) | Nhỏ gọn hơn **5.7×** |
| **Phần cứng Train** | **CPU (`12` threads + AMX/Accelerate)** | **GPU Apple MPS (`device=mps`)** | Tiny-YOLO chạy hoàn toàn trên CPU |
| **Thời gian Train (50 epochs)** | **`2,703.56s` (~`45.06 phút`)** — TB **`54.07s/epoch`** | `11,543.60s` (~`3.21 giờ`) — TB `230.87s/epoch` | Tiny-YOLO nhanh hơn **4.27×** |
| **Best Val `mAP@0.5`** | `0.3081` (Epoch `49`, `P=0.3697`, `R=0.4164`) | `0.9362` (Epoch `46`, `P=0.9222`, `R=0.8814`) | `val_loss` Tiny-YOLO chạm đáy `6.6626` ở Ep 8 rồi tăng lên `10.2009` |
| **Test `Precision` (`n=834`)** | `0.3704` *(ở `conf=0.05`)* / `0.4718` *(ở `conf=0.25`)* | **`0.9179`** | — |
| **Test `Recall` (`n=834`)** | `0.4221` *(ở `conf=0.05`)* / `0.3998` *(ở `conf=0.25`)* | **`0.8949`** | — |
| **Test `mAP@0.5` (`n=834`)** | **`0.3125`** *(ở `conf=0.05`)* | **`0.9402`** (`mAP@0.5:0.95 = 0.6808`) | Chênh lệch từ pretrain + kiến trúc |
| **Infer CPU (`batch=16`)** | **`3.34 ms/img` (`299.24 FPS`)** *(eval: forward+decode+NMS)* | `147.9 ms/img` infer (`~151.1 ms` tổng; `README.md`) | Tiny-YOLO nhanh gấp **~44×** trên CPU |
| **Infer CPU (`batch=1`)** | **`7.73 ms/img` (`129.30 FPS`)** | — | Phù hợp real-time camera trên CPU |
| **Infer GPU MPS (`batch=16`)** | *(Không hỗ trợ MPS)* | `0.8 ms` infer (`+0.1 ms` pre + `6.8 ms` post ≈ `7.7 ms/img`) | Tốc độ batch trên GPU MPS tương đương Tiny-YOLO `batch=1` CPU |

### 10.2. Chi tiết theo từng lớp & ngưỡng `conf` trên tập `test` (`n=834`)

| Mô hình & Cấu hình | All `P` | All `R` | All `mAP@0.5` | `[0] helmet` (`P / R / AP@0.5`) | `[1] no-helmet` (`P / R / AP@0.5`) | Tốc độ đo |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **`TinyYOLO` (`conf=0.05, b=16`)** | `0.3704` | `0.4221` | `0.3125` | `0.386 / 0.459 / 0.355` | `0.355 / 0.386 / 0.270` | `3.34 ms/img` (`299.24 FPS`) |
| **`TinyYOLO` (`conf=0.05, b=1`)** | `0.3704` | `0.4221` | `0.3125` | `0.386 / 0.459 / 0.355` | `0.355 / 0.386 / 0.270` | `7.73 ms/img` (`129.30 FPS`) |
| **`TinyYOLO` (`conf=0.25, b=16`)** | `0.4718` | `0.3998` | `0.3033` | `0.500 / 0.443 / 0.348` | `0.444 / 0.356 / 0.259` | `3.12 ms/img` (`320.11 FPS`) |
| **`YOLOv8s` (`mps, b=16`)** | **`0.9179`** | **`0.8949`** | **`0.9402`** | `0.917 / 0.909 / 0.944` | `0.918 / 0.881 / 0.936` | `0.8 ms` infer + `6.9 ms` pre/post |

### 10.3. Phân tích kỹ thuật: Vì sao chênh lệch & Khi nào mỗi mô hình phù hợp?

1. **Nguyên nhân chênh lệch độ chính xác (`0.3125` vs `0.9402` `mAP@0.5`)**:
   - **Pretrained COCO vs Train from scratch**: YOLOv8s kế thừa đặc trưng thị giác tổng quát đã học từ hàng trăm nghìn ảnh COCO; Tiny-YOLO tự học mọi bộ lọc từ nhiễu ngẫu nhiên trên chỉ `5,793` ảnh.
   - **Độ phân giải & Đa tỷ lệ (Multi-scale)**: Kích thước box trung bình chỉ `0.065 × 0.102` (~`20×33 px` trên `320×320`). Tiny-YOLO chỉ có 1 lưới `10×10` (mỗi ô `32×32 px` chỉ gán tối đa 1 GT box), nên cảnh giao thông đông dễ bị đụng ô lưới (*grid cell collision*) và mất chi tiết mũ nhỏ; trong khi YOLOv8s chạy `640×640` với 3 feature pyramid (`80×80`, `40×40`, `20×20`).
   - **Dung lượng mô hình & Loss/Augmentation**: Tiny-YOLO có ít tham số hơn **11.3×**, ít FLOPs hơn **24.7×**, chỉ dùng flip + brightness jitter (so với Mosaic, HSV, Random Scale, Erasing của Ultralytics) và dùng MSE/sqrt đơn giản thay cho CIoU + DFL + Task-Aligned Assigner. Trên `results.csv`, `val_loss` của Tiny-YOLO bắt đầu tăng sau epoch 8 (`6.6626` → `10.2009`), cho thấy dấu hiệu overfitting nhẹ về cuối.
2. **Điểm mạnh nổi bật của `TinyYOLO` C++20**:
   - **Độc lập hoàn toàn**: chỉ 1 file nhị phân compiled + `3.77 MiB` weights, không cần Python, PyTorch hay CUDA/MPS runtime.
   - **Tốc độ CPU vượt trội**: `3.34 ms/img` (`batch=16`) và `7.73 ms/img` (`batch=1`) — nhanh hơn **~44×** so với `YOLOv8s` trên CPU (`147.9 ms/img`), thậm chí tổng thời gian mỗi ảnh ở `batch=1` ngang với tổng thời gian `pre+infer+post` (`~7.7 ms/img`) của YOLOv8s trên GPU MPS.
   - **Hướng cải thiện tiếp theo cho Tiny-YOLO (đã triển khai ở Mục 11–12)**: tối ưu đa luồng CPU bằng `ThreadPool`, nâng kiến trúc lên FPN 3 scale (`40×40`, `20×20`, `10×10`), dùng 9 K-Means anchors, **CIoU Loss**, và bổ sung **Mosaic / Random Scale** augmentation.

---

## 11. Tối ưu đa luồng C++20 (`ThreadPool`) & Benchmark `5..12` threads

### 11.1 Kiến trúc song song hóa CPU + Apple Accelerate
Trên CPU đa nhân (Apple M5 Pro với `hw.ncpu = 15`: `5` P-cores + `10` E-cores), song song hóa được triển khai theo 2 tầng kết hợp:
- **`ThreadPool` dùng chung (`parallel_for` / `parallel_for_chunks`)**: chia đều các tác vụ vòng lặp độc lập theo batch/kênh (`im2col`, `col2im`, `BatchNorm2d` forward/backward, `LeakyReLU`, `MaxPool2d`, `Upsample2x`, `add_tensors`, `concat_channels`, và tiền xử lý/augmentation batch ảnh), kèm vùng nhớ cục bộ `chunk_dw`/`chunk_db` trong `Conv2d::backward` để tránh tranh chấp khóa.
- **Nhân ma trận BLAS (`cblas_sgemm` qua Apple Accelerate)**: các phép `Conv2d` forward (`W · im2col(X)`) và backward (`dW = dY · im2col(X)^T`, `dCol = W^T · dY`) tận dụng trực tiếp đường ống AMX/NEON đa nhân của hệ thống, đồng thời loại bỏ bước copy dư thừa `cached_input_` giúp giảm áp lực băng thông bộ nhớ.

### 11.2 Kết quả benchmark `TinyYOLO v1` (`batch=16`, `320×320`, 5,793 ảnh train = 363 batches/epoch)
- **Trước tối ưu (có copy `cached_input_`)**: `587.8 ms/batch`.
- **Sau tối ưu với các mức số luồng cơ bản**: `1 thread` đạt `531.5 ms/batch`; `4 threads` đạt `193.7 ms/batch`; `8 threads` đạt `132.8 ms/batch`.
- **Khảo sát chi tiết `5 → 12` threads**:

| Số threads | `get_batch` (ms) | `forward` (ms) | `backward` (ms) | Tổng/batch (ms) | Ước lượng/epoch |
| :---: | :---: | :---: | :---: | :---: | :---: |
| `5` | `11.08` | `101.87` | `90.13` | `203.08` | `73.72 s` |
| `6` | `8.34` | `73.91` | `81.27` | `163.52` | `59.36 s` |
| `7` | `6.59` | `65.70` | `75.41` | `147.69` | `53.61 s` |
| `8` | `4.67` | `59.21` | `71.42` | `135.30` | `49.11 s` |
| `9` | `4.83` | `55.93` | `67.71` | `128.47` | `46.63 s` |
| `10` | `4.78` | `56.17` | `67.42` | `128.37` | `46.60 s` |
| `11` | `4.35` | `54.52` | `67.76` | `126.63` | `45.97 s` |
| **`12`** | **`4.48`** | **`52.65`** | **`65.13`** | **`122.26`** | **`44.38 s`** |

- Tại `12` threads, thời gian mỗi batch đạt `122.26 ms` — tăng tốc **~4.8×** so với mức trước tối ưu (`587.8 ms/batch`) và **~4.3×** so với `1 thread` (`531.5 ms`). Toàn bộ quá trình huấn luyện 50 epochs của `TinyYOLO v1` trên CPU hoàn tất trong `2,703.56 s` (`45.06 phút`, trung bình `54.07 s/epoch` tính cả validation).

---

## 12. Tiến hóa kiến trúc `TinyYOLO v1 → v2` & Đối chiếu toàn dự án

### 12.1 Chẩn đoán nguyên nhân `TinyYOLO v1` bị underfit + overfit kép
Kết quả `TinyYOLO v1` trên 50 epochs (`54.07 s/ep`): `train_loss` giảm từ `14.0181 → 1.0503`, trong khi `val_loss` chạm đáy `6.6626` ở Epoch 8 rồi tăng lên `10.2009` ở Epoch 50; `val mAP@0.5` tối đa đạt `0.3081` (Epoch 49). Trên `train (n=500)` đạt `mAP@0.5 = 0.5663`, còn trên `test (n=834, conf=0.05)` chỉ đạt `mAP@0.5 = 0.3125` (`P=0.3704`, `R=0.4221`; `helmet AP50=0.355`, `no-helmet AP50=0.270`). Nguyên nhân gốc rễ gồm 2 nhóm:
1. **Nút thắt cổ chai kiến trúc đơn tầng (`10×10`, 1 anchor/ô)**:
   - Phép thống kê trực tiếp trên tập dữ liệu cho thấy **47.9%** box trên tập `test` có diện tích `< 0.25%` khung hình (nhỏ hơn `< 16×16 px` ở độ phân giải `320×320`).
   - Do mỗi ô lưới `10×10` chỉ giữ tối đa 1 nhãn, **2,727 / 18,377** box trên `train` (**14.8%**) và **396 / 2,603** box trên `test` (**15.2%**) bị **xung đột ô lưới (cell collision)** và biến mất hoàn toàn khỏi ground truth. Ở lưới `20×20`, tỷ lệ mất trên `test` giảm xuống `5.5%`; khi chuyển sang **3 tầng FPN (`40×40`, `20×20`, `10×10`) + 9 anchors**, tỷ lệ xung đột trên `test` chỉ còn **56 / 2,603 (2.15%)**.
2. **Hàm mất mát MSE bbox và thiếu regularization/augmentation**:
   - L1/MSE trên `(x, y, w, h)` không phản ánh đúng IoU thực tế và kém ổn định với vật thể nhỏ.
   - Thiếu Mosaic / Scale / Color augmentation và weight decay phù hợp khiến mô hình vừa bị giới hạn trần biểu diễn (**underfit** trên hình học phức tạp), vừa học vẹt nền ảnh (**overfit** vào tập train).

### 12.2 Nâng cấp `TinyYOLO v1 → v2` (nhánh `algo/tinyyolo-v2`): ResNet-FPN 3 tầng + CIoU + Mosaic
- **Cải tiến kiến trúc (`2,953,359` tham số = `2.95M`, `1.9965 GFLOPs` @ `320×320`, `best.bin` = `11.28 MiB` / `11,829,780 B`)**:
  - Chuyển từ backbone tuần tự sang **ResNet-FPN 3 đầu ra** (`P3 = 40×40`, `P4 = 20×20`, `P5 = 10×10`) bằng các khối `ConvBNAct`, `ResBlock` (residual skip connection + `BatchNorm2d` + `LeakyReLU(0.1)`), nhánh top-down `p5_lat_`, `up_p5_`, `p4_fuse_`, `p4_lat_`, `up_p4_`, `p3_fuse_`, nhánh đỉnh `p5_out_conv_` và 3 đầu `head_p3_`, `head_p4_`, `head_p5_` (`3 × (5 + 2) = 21` kênh mỗi đầu).
  - Định dạng checkpoint mới `"YOL2"`, khởi tạo objectness bias `-4.5f` ($\sigma(-4.5) \approx 0.011$) giúp ổn định xác suất nền ở các epoch đầu.
- **9 K-Means Anchors theo 3 tầng** (mean best IoU = `0.7794`):
  - `P3 (40×40)`: `(0.0094, 0.0187)`, `(0.0156, 0.0312)`, `(0.0234, 0.0453)`
  - `P4 (20×20)`: `(0.0344, 0.0695)`, `(0.0430, 0.0984)`, `(0.0750, 0.1016)`
  - `P5 (10×10)`: `(0.0578, 0.1344)`, `(0.1484, 0.1770)`, `(0.5813, 0.6469)`
- **Cơ chế giải mã & hàm mất mát kiểu YOLOv5 + CIoU Loss**:
  - Giải mã tâm và kích thước: $p_x = 2\sigma(t_x) - 0.5$, $p_y = 2\sigma(t_y) - 0.5$, $p_w = a_w (2\sigma(t_w))^2$, $p_h = a_h (2\sigma(t_h))^2$.
  - **Complete IoU (`CIoU`) Loss** (`ciou_loss_and_grad`) thay cho MSE tọa độ; ghép anchor theo tỷ lệ kích thước (`anchor_t = 4.0`); objectness học mục tiêu **IoU-aware** với hệ số dương `kPosObjWeight = 10.0`; **label smoothing `0.05`** cho lớp.
- **Data Augmentation & Lịch huấn luyện**:
  - **Mosaic 4 ảnh** (`p = 0.5`, tắt trong 10 epoch cuối `close_mosaic = 10`), **Random Scale** `[0.70, 1.30]` + **Translate** `±0.15`, **RGB/Contrast Jitter** `[0.85, 1.15]`, lật ngang ngẫu nhiên; **3-epoch LR warmup**, `weight_decay = 1e-3`, huấn luyện **80 epochs**.

### 12.3 Kiểm chứng & Kết quả `TinyYOLO v2`
- **`grad_check`: 11/11 PASS** trên Apple Accelerate (`cblas_sgemm`):

| Thành phần kiểm tra | Sai số tương đối / `cos_sim` | Trạng thái |
| :--- | :--- | :---: |
| `LeakyReLU(0.1)` | `input_err = 1.59e-05` | `PASS` |
| `MaxPool2d(k=2, s=2)` | `input_err = 4.91e-07` | `PASS` |
| `BatchNorm2d(C=3)` | `input_err = 7.65e-03`, `p0_err = 2.77e-05`, `p1_err = 4.53e-06` | `PASS` |
| `Conv2d(2->3, k=3, s=1, p=1, bias)` | `input_err = 3.92e-04`, `p0_err = 2.15e-04`, `p1_err = 1.13e-06` | `PASS` |
| `Conv2d(3->2, k=3, s=2, p=1, nobias)` | `input_err = 5.36e-04`, `p0_err = 5.77e-05` | `PASS` |
| `Block(Conv->BN->LeakyReLU->MaxPool)` | `input_err = 4.40e-04`, `p0_err = 1.31e-03`, `p1_err = 1.28e-05`, `p2_err = 1.89e-05` | `PASS` |
| `Upsample2x(3x4->6x8)` | `input_err = 1.15e-05` | `PASS` |
| `ResBlock(C=4, smooth)` | `input_err = 4.97e-03`, `p0 = 1.08e-02`, `p1..p5 <= 3.43e-03` | `PASS` |
| `CIoU(box_loss_and_grad)` | `pred_err = 9.22e-04` | `PASS` |
| `YoloLoss(3-scale, CIoU, 9 anchors)` | `pred_err = 8.58e-04` | `PASS` |
| `TinyYOLO(3-scale ResNet-FPN e2e)` | `cos_sim = 0.99926`, `med_err = 5.31e-03` | `PASS` |

- **`overfit16_v2`**: hội tụ đạt `mAP@0.5 = 0.9991`, `Recall = 1.0000`.
- **Huấn luyện đầy đủ 80 epochs (`12` threads CPU)**: tổng thời gian `6,315.29 s` (`105.25 phút` / `1.75 giờ`, `78.94 s/ep`): `val_loss` giảm **đơn điệu** từ `6.5444 → 3.7428` (không còn phân kỳ overfit), `train_loss` cuối đạt `3.4540`, best `val mAP@0.5 = 0.7622` (Epoch 78).
- **Tập `train (n=500)`**: `mAP@0.5 = 0.7992`.
- **Tập `test (n=834)`**:
  - `conf = 0.05`: **`mAP@0.5 = 0.7719`** (`P = 0.2591`, `R = 0.8383`; `helmet AP50 = 0.800`, `no-helmet AP50 = 0.743`), tốc độ `4.47 ms/img`.
  - `conf = 0.25`: `P = 0.5277`, `R = 0.8078`, tốc độ `4.07 ms/img` (`245.47 FPS`, `batch=16`); ở `batch=1`: `12.30 ms/img` (`81.32 FPS`, `12 threads`) và `14.68 ms/img` (`1 thread`).
  - `conf = 0.55`: `P = 0.8512`, `R = 0.7144`, `F1 = 0.777`.

### 12.4 Bảng tổng kết so sánh các mô hình trong nhánh `main`

| Tiêu chí | `TinyYOLO v1` (C++20) | `TinyYOLO v2` (C++20) | `YOLOv8s` (PyTorch) | `Hybrid + HOG/SVM` *(688 ảnh)* |
| :--- | :---: | :---: | :---: | :---: |
| **Kích thước ảnh đầu vào** | `320×320` (resize trực tiếp) | `320×320` (resize trực tiếp) | `640×640` (`Letterbox`) | Crop vùng đầu (`MobileNetV3` + `HOG`) |
| **Kiến trúc & kích hoạt** | 1-scale `10×10`, `LeakyReLU` | 3-scale ResNet-FPN (`40,20,10`), `LeakyReLU` | CSPDarknet + SPPF + PAN-FPN (`80,40,20`), `SiLU` | C++23 HOG/SVM + PyTorch MobileNetV3 |
| **Hàm loss & gán nhãn** | MSE box + 1 anchor/cell | CIoU + 9 anchors + IoU obj (`10.0`) | CIoU + DFL + Task-Aligned Assigner (anchor-free) | Linear SVM + Head Network |
| **Pretrained / Từ đầu** | From scratch | From scratch | Pretrained COCO | ImageNet pretrain (backbone) |
| **Tham số / FLOPs** | `986,524` / `1.1508 GFLOPs` | `2,953,359` / `1.9965 GFLOPs` | `11,126,358` / `28.4 GFLOPs` | — |
| **File trọng số** | `3.77 MiB` | `11.28 MiB` | `21.48 MiB` | `models/hybrid/` |
| **Thời gian train** | `2,703.56 s` (`45.06m`, 50 ep CPU) | `6,315.29 s` (`105.25m`, 80 ep CPU) | `11,543.60 s` (`3.21h`, 50 ep MPS) | 12 ep CPU (head) |
| **Kiểm chứng `grad_check`** | `7/7 PASS` | **`11/11 PASS`** | PyTorch Autograd | — |
| **`test mAP@0.5`** | `0.3125` *(`c=0.05, n=834`)* | **`0.7719`** *(`+0.4594`, `c=0.05, n=834`)* | **`0.9402`** *(`mAP@0.5:0.95=0.6808`)* | `0.0939` (`9.39%` trên `688` ảnh; ROI `6.38%`, Sliding `3.37%`) |
| **`test Precision / Recall`** | `0.3704 / 0.4221` *(`c=0.05`)* | `0.2591 / 0.8383` *(`c=0.05`)* / `0.8512 / 0.7144` *(`c=0.55`)* | **`0.9179 / 0.8949`** | Head `P/R`: `28.58% / 51.84%` (`F1=36.85%`) |
| **`helmet / no-helmet AP50`** | `0.355 / 0.270` | `0.800 / 0.743` | `0.944 / 0.936` | — |
| **Suy luận CPU** | `3.34 ms/img` (`b=16`) | `4.07 ms/img` (`b=16, c=0.25`) / `12.30 ms` (`b=1`) | `147.9 ms/img` (`~151.1 ms` tổng) | — |
| **Suy luận MPS (GPU)** | — | — | `0.8 ms/img` (`~7.7 ms` tổng) | — |


