# Benchmark Summary — All Pipelines

## 1. Classical & Hybrid HOG/SVM Pipelines (Retained baselines)

Same 688 test images and 897 heads; previously inspected test, exploratory comparison.

| Configuration | Max boxes | Head precision | Head recall | Head F1 | mAP@0.5 | mAP@0.5:0.95 |
|---|---:|---:|---:|---:|---:|---:|
| Sliding Window + HOG/SVM | 3 | 12.00% | 23.08% | 15.79% | 3.37% | 1.51% |
| ROI + HOG/SVM | 3 | 31.98% | 26.31% | 28.87% | 6.38% | 3.09% |
| Hybrid + pure HOG/SVM | unlimited | 28.58% | 51.84% | 36.85% | 9.39% | 2.55% |

Classical training uses the `<=3`-head subset (4,708 images; ROI samples 1,600). Hybrid head training uses all 5,924 images and ImageNet pretraining. The HOG classifier remains frozen; training scopes and output caps differ.
No models were retrained during cleanup. Original PDFs and latency JSON files under `reports/{hybrid,improved,roi}/` are historical benchmark evidence; no-helmet AP and localization remain weak.

---

## 2. Deep Learning & From-Scratch C++20 YOLO Pipelines (`hello-og-helmet-safety`)

Evaluated on the full 2-class processed test split (`train = 5,793`, `val = 1,647`, **`test = 834` images / `2,603` boxes**; `[0] helmet`: `1,786`, `[1] no-helmet`: `817`).

| Tiêu chí | `TinyYOLO v1` (C++20) | `TinyYOLO v2` (C++20) | `YOLOv8s` (PyTorch) |
| :--- | :---: | :---: | :---: |
| **Đầu vào (`imgsz`)** | `320×320` (resize trực tiếp) | `320×320` (resize trực tiếp) | `640×640` (Letterbox) |
| **Kiến trúc** | 1-scale `10×10`, `LeakyReLU` | 3-scale ResNet-FPN (`40/20/10`), `LeakyReLU` | CSPDarknet + SPPF + PAN-FPN (`80/40/20`), `SiLU` |
| **Loss & Gán nhãn** | MSE box + 1 anchor/ô | CIoU + 9 K-Means anchors + IoU obj (`10.0`) + Mosaic | CIoU + DFL + Task-Aligned Assigner (anchor-free) |
| **Tiền huấn luyện** | From scratch | From scratch | Pretrained COCO |
| **Tham số / FLOPs** | `986,524` / `1.1508 GFLOPs` | `2,953,359` / `1.9965 GFLOPs` | `11,126,358` / `28.4 GFLOPs` |
| **Checkpoint (`best`)** | `3.77 MiB` (`tiny_yolo_cpp_best.bin`) | `11.28 MiB` (`tiny_yolo_v2_best.bin`) | `21.48 MiB` (`yolov8s_helmet_best.pt`) |
| **Kiểm chứng `grad_check`** | `7/7 PASS` | `11/11 PASS` | PyTorch Autograd |
| **Thời gian huấn luyện** | `2,703.56 s` (`45.06m`, 50 ep CPU 12t) | `6,315.29 s` (`105.25m`, 80 ep CPU 12t) | `11,543.60 s` (`3.21h`, 50 ep MPS) |
| **`val_loss` khi train** | `6.6626` (Ep 8) → `10.2009` (Ep 50) | Giảm đơn điệu `6.5444 → 3.7428` | Ổn định |
| **Best `val mAP@0.5`** | `0.3081` (Ep 49) | `0.7622` (Ep 78) | `0.9362` (Ep 46) |
| **`test mAP@0.5`** *(chuẩn `c=0.05`)* | `0.3125` | **`0.7719`** (`+0.4594`) | **`0.9402`** (`mAP@0.5:0.95 = 0.6808`) |
| **`test Precision / Recall`** | `0.3704 / 0.4221` (`c=0.05`) | `0.2591 / 0.8383` (`c=0.05`) | **`0.9179 / 0.8949`** |
| **`helmet AP@0.5`** | `0.355` | `0.800` | `0.944` |
| **`no-helmet AP@0.5`** | `0.270` | `0.743` | `0.936` |
| **CPU Inference (`batch=16`)** | `3.34 ms/img` (`299.24 FPS`) | `4.07 ms/img` (`245.47 FPS`, `c=0.25`) | `147.9 ms/img` infer (`~151.1 ms` tổng, `b=1`) |
| **CPU Inference (`batch=1`)** | `7.73 ms/img` (`129.30 FPS`) | `12.30 ms/img` (`81.32 FPS`, `12t`) | `147.9 ms/img` infer |
| **GPU MPS Inference** | — | — | `0.8 ms/img` infer (`~7.7 ms` tổng) |

### `TinyYOLO v2` Confidence Threshold Sweep (`test`, `n = 834`)

| Ngưỡng `conf` | `Precision` | `Recall` | `mAP@0.5` | Ghi chú tốc độ / F1 |
| :---: | :---: | :---: | :---: | :--- |
| **`0.05`** (chuẩn mAP) | `0.2591` | **`0.8383`** | **`0.7719`** | `helmet AP50 = 0.800`, `no-helmet AP50 = 0.743` (`4.47 ms/img`) |
| **`0.25`** | `0.5277` | `0.8078` | — | `4.07 ms/img` (`245.47 FPS`, `b=16`); `12.30 ms/img` (`81.32 FPS`, `b=1`, `12t`); `14.68 ms/img` (`b=1`, `1t`) |
| **`0.55`** | **`0.8512`** | `0.7144` | — | Điểm cân bằng `F1 = 0.777` |

### `ThreadPool` C++20 Multi-Threading CPU Benchmark (`TinyYOLO v1`, `batch=16`, `320×320`, `363` batches/epoch, Apple M5 Pro)

- **Trước tối ưu (còn copy `cached_input_`)**: `587.8 ms/batch`.
- **Sau tối ưu**: `1 thread = 531.5 ms/batch`, `4 threads = 193.7 ms/batch`, `8 threads = 132.8 ms/batch`.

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

---

## 3. Cross-Track Summary

1. **Test Protocol Difference**: Section 1 (`HOG/SVM` & `Hybrid`) evaluates head localization on a frozen `688`-image subset (`897` heads), whereas Section 2 (`TinyYOLO v1`, `TinyYOLO v2`, `YOLOv8s`) evaluates 2-class (`helmet` / `no-helmet`) detection on the full cleaned `834`-image test split (`2,603` boxes).
2. **Progression Across Approaches**: Classical sliding/ROI HOG+SVM baselines reach `3.37%–9.39%` `mAP@0.5`; moving to a pure C++20 from-scratch detector yields `0.3125` in single-scale `TinyYOLO v1` and jumps to **`0.7719` (`+0.4594`)** in 3-scale ResNet-FPN `TinyYOLO v2` (~`82.1%` of `YOLOv8s` without COCO pretraining while running **~36× faster** on CPU at `batch=16`); COCO-pretrained `YOLOv8s` remains the highest-accuracy baseline at **`0.9402`**.
