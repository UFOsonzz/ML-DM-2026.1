# Helmet detection with machine learning and YOLO

Báo cáo IT3190 — Nhóm 4, 24 trang. Mục 2 trình bày công thức HOG–SVM, ROI và Hybrid; mục 6.4 tổng hợp benchmark detection và CPU của cả sáu cấu hình.

`report.pdf` là bản báo cáo, biên soạn trên nhánh `report/it3190-group4` từ `main` (`476aabf`). Nguồn LaTeX ở `main.tex` và `chapters/`; bìa, khung đôi, logo và lề kế thừa template `bt3.zip` do người dùng cung cấp. Nội dung viết theo mã nguồn, checkpoint, log và prediction hiện có; không huấn luyện lại mô hình trong bước viết báo cáo.

Biên dịch bằng XeLaTeX, với font Liberation Serif và DejaVu Sans/Mono:

```bash
bash doc/it3190-report/build.sh
```

Dựng lại hình bằng môi trường Python có Pillow, NumPy và Matplotlib:

```bash
.venv/bin/python doc/it3190-report/make_figures.py
```

Bước dựng hình cần dữ liệu raw và `data/processed/dataset.json` của giao thức HOG. Các hình đã lưu đủ để biên dịch PDF mà không cần dữ liệu hoặc model. `figure_sources.json` ghi SHA-256 các tệp nguồn dùng dựng hình, `data_statistics.json` và `training_statistics.json` chứa thống kê tính lại từ nhãn/CSV. Số đo lịch sử bổ sung được dẫn từ `src/yolo_cpp/REPORT.md`, `reports/benchmark.md` và các báo cáo JSON.

Hai giao thức được giữ riêng: HOG/ROI/Hybrid đánh giá 688 ảnh, còn YOLO đánh giá 834 ảnh. Số đo CPU lịch sử dùng Apple M5 Pro; không đồng nhất với thời gian chạy trên máy biên soạn Linux. Các tên TinyYOLO v1/v2 chỉ hai kiến trúc của dự án.

Kiểm tra bản PDF và đối chiếu kết quả:

```bash
python3 doc/it3190-report/verify_report.py
```

`verification/` giữ log kiểm tra gradient bổ sung trên Linux: bản gốc đạt 10/11; khối Conv–BN–Act–Pool vượt kiểm tra khi thử bước sai phân 0,001 thay cho 0,005. Mã nguồn pipeline không thay đổi. Phần 5.4 của PDF trình bày kết quả này riêng với bảng gradient trên Apple Accelerate.
