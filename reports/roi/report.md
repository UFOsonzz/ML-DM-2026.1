# ROI trước, HOG + SVM sau — thí nghiệm CPU

Tự cài đặt C++23, không OpenCV, không mạng neural. Chạy trên bộ Roboflow hello-og cũ; giữ nguyên nhóm nguồn, chia train/val/test và model Helmet SVM để so sánh bước khoanh vùng. Ngày thí nghiệm theo phiên làm việc: 2026-12-12.

# Kết quả trên cùng 688 ảnh test

ROI: Head F1 28.87%, mAP50 6.38%. Baseline improved: 15.79%, 3.37%. Chênh lệch lần lượt +13.08 và +3.02 điểm phần trăm. Không suy ra độ chính xác trên 90% từ việc đổi kiến trúc.

# Kiến trúc và phạm vi ROI

RGB giảm cạnh lớn nhất xuống 320 bằng Pillow; graph segmentation trên pixel, khoảng cách màu RGB, cạnh 8-neighbor; union-find với ngưỡng internal+k/size, k=40/120/300, gộp component nhỏ hơn 20 pixel. Gộp vùng kề nhau bằng color histogram intersection + size + fill; lấy bounding boxes của toàn bộ cây phân cấp. Bổ sung padding 20% và phần trên của vùng cao. Đây là biến thể lấy ý tưởng từ Selective Search, không phải tái tạo đầy đủ paper: chưa có texture similarity, không gian màu đa dạng hoặc Gaussian smoothing. Không quét HOG pyramid, không dùng GT khi inference, không có tầng xác nhận rider/torso.

# Tầng HOG và học SVM

Train dùng 1600 ảnh từ 4.708 ảnh train, lấy round-robin theo nhóm nguồn seed42 để giới hạn RAM/CPU. Mỗi ảnh: tối đa 12 ROI positive IoU≥0.5, 24 ROI negative IoU<0.2, bỏ khoảng giữa; thêm GT crops làm positive fallback. Các vùng chỉ chứa mảnh đầu vẫn có thể là localization negatives. Một vòng mining trên 640 ảnh train bổ sung tối đa 32 negatives khó/ảnh. Cả train và inference gọi cùng crop_resize -> HOG 64×64, 1.764 chiều. Head/background là linear SVM squared hinge tự cài; Helmet SVM giữ nguyên baseline. Không coi GT fallback là ROI recall của hệ thống.

# Chọn model và chống rò rỉ

Thử C=0.001/0.01/0.1 bằng detection F1 trên 128 ảnh validation group-balanced. So checkpoint mining với ban đầu bằng cùng tiêu chí, chọn head_mined.svm, C=0.1. Chọn threshold 0.77168232 trên đủ 880 ảnh validation, đóng băng config trước khi chấm test. Không train hoặc chọn threshold bằng test. Test đã được xem ở các lượt trước, vì vậy đây là so sánh thăm dò; nhóm suy từ filename chưa xác minh là scene/camera thực tế. Không tự thay dataset hoặc gán lại nhãn. Đây là so sánh cấu hình tổng thể: số ảnh train, cách lấy mẫu và số negative mining cũng khác baseline; không quy toàn bộ chênh lệch riêng cho ROI.

# Mẫu chọn model lạc quan hơn validation đầy đủ

Trên 128 ảnh group-balanced dùng chọn C: F1 trước mining 28.33%, sau mining 49.43%; sau chọn ngưỡng trên toàn bộ 880 validation chỉ còn 12.86%. Mẫu cân bằng theo nhóm không đại diện tần suất ảnh/nguồn trong toàn split. Đây là giới hạn của protocol chọn model hiện tại, không dùng số 128 ảnh làm chất lượng cuối. Lượt sau có thể chọn mọi checkpoint trên validation đầy đủ và giữ một test mới độc lập.

# ROI có tìm thấy đầu không?

Validation: 1138/1392 GT có ít nhất một ROI IoU≥0.5 (81.75%); IoU≥0.75 đạt 34.48%. Trung bình 5000 proposals/ảnh, median 5265, tối đa 7893. Đây là coverage hình học trước SVM, không phải precision/recall của detector. Toàn bộ 847 ảnh test: coverage@0.5 82.11%. Hàng nghìn proposals nội bộ vẫn có thể tạo false positives dù đầu ra chỉ tối đa 3.

# Cải thiện tập trung ở đầu lớn

Trong 236 head true positives, 223 là đầu lớn ≥96px, 11 là 32–96px, chỉ 2 là <32px. Recall lần lượt 44.51%, 4.44%, 1.35%. Test có 501/897 GT đầu lớn, trong khi validation chỉ 317/1392. Khác biệt phân bố kích thước giải thích một phần chênh lệch validation/test; không coi mức tăng trên test là đã xử lý tốt camera giao thông hoặc đầu nhỏ.

# Phân loại mũ vẫn còn yếu

AP50 helmet 10.85%; no-helmet 1.92%. Precision no-helmet chỉ 5.43%, recall 10.00%. Có 120 outputs Unknown. Tầng Helmet SVM đang được giữ nguyên baseline để tách thí nghiệm; mức tăng Head F1 chủ yếu là ít false positives và định vị tốt hơn, không có nghĩa đã phân biệt helmet/no-helmet tốt.

# Số box cuối

Histogram trên 688 ảnh: {'1': 273, '2': 129, '0': 217, '3': 69}. Loại box dưới ngưỡng rồi NMS IoU 0.3; trả tối đa 3 box, có thể 0, 1 hoặc 2. Không bổ sung box để đủ 3. F1-optimal threshold có thể vẫn giữ nhiều box sai. Màu xanh: helmet; đỏ: no-helmet; vàng: unknown khi |helmet margin|<0.15.

# Phạm vi toàn bộ test và giới hạn

Chấm thêm cả 159 ảnh đông người, tổng 847 ảnh, cùng config đã đóng băng: Head F1 18.45%, mAP50 3.34%; baseline improved trên đúng phạm vi này có F1 14.86%, mAP50 2.33%. Max3 làm mất recall trên ảnh nhiều đầu. Hai phạm vi được báo riêng. Nhãn helmet/no-helmet có hình học khác nhau, ảnh rất nhỏ, ảnh chân dung và camera trộn lẫn vẫn là vấn đề. Chưa khẳng định giải quyết xong bài toán motorbike/rider.

# So với con số trên 90% trong paper

Phải kiểm tra paper báo classification accuracy trên crop/ROI đã có sẵn, image-level accuracy hay end-to-end detection AP/F1, và ROI sinh tự động hay lấy từ GT. Các chỉ số khác định nghĩa không so trực tiếp được. HOG gốc của Dalal–Triggs cũng khảo sát sliding-window detection; việc dùng HOG+SVM không bắt buộc một kiến trúc duy nhất. Kết quả ở đây báo localization đúng IoU và class trên toàn ảnh, không đổi thành crop accuracy để tạo số đẹp.

# Kiểm chứng kỹ thuật

Bốn CTest gồm đề xuất vùng màu tổng hợp, tọa độ/bounds và tính xác định; 17 Python tests gồm metric, routing RGB, threshold float32 và trường hợp không có proposal. ASan/UBSan kiểm tra ROI. So cache Python với detect C++ trên 4 validation +4 test, gồm output rỗng khi nâng ngưỡng, max3, đồng nhất threads1/4 và CLI dùng chung. SHA-256 kiểm tra snapshot và model/config/metrics baseline gốc. verification.json và optimization.json ghi bằng chứng thực thi.

# Phân loại crop GT — chỉ để chẩn đoán

Helmet SVM giữ nguyên đạt accuracy 65.77% trên 897 crop GT test, threshold margin 0. Crop đã được cung cấp vị trí đúng; đây không phải độ chính xác detector và không được so với mAP/F1 toàn ảnh.

# Tốc độ đo thực tế

Trung bình median từng ảnh (ms): {'improved/1 threads': 813.3, 'roi/1 threads': 600.3, 'improved/4 threads': 260.7, 'roi/4 threads': 307.9}. Đo 3 ảnh validation cố định, 5 lần/ảnh sau warmup, gồm khởi động process, đọc PGM/PPM, load model, proposals, HOG, SVM, NMS; không gồm giải mã JPEG, resize RGB bằng Python hay vẽ ảnh. Không phải throughput toàn dataset; tải nền và nhiệt CPU chưa kiểm soát. Proposal graph chủ yếu serial, descriptor mỗi ROI song song OpenMP.

# Baseline và tái lập

Snapshot bất biến ở artifacts/baselines/pre_roi_2026-12-12: cả improved và cascade, model/config/metrics/predictions, report đang dùng và SHA256.json. Các thư mục gốc cũng giữ nguyên. Chạy scripts/run_roi.sh; inference: .venv/bin/python src/train_roi.py predict --image IMAGE --output artifacts/roi_prediction.png. Báo cáo mới nằm riêng reports/roi, không ghi đè reports/final.

# Nguồn thuật toán

Felzenszwalb & Huttenlocher, Efficient Graph-Based Image Segmentation: https://cs.brown.edu/people/pfelzens/papers/seg-ijcv.pdf ; Uijlings et al., Selective Search for Object Recognition (IJCV2013): https://www.koen.me/research/selectivesearch/ ; Dalal & Triggs (CVPR2005): https://lear.inrialpes.fr/people/triggs/pubs/Dalal-cvpr05.pdf . Thuật toán được tự viết, không dùng code Matlab/OpenCV của tác giả.

| Model / max 3 | Head P | Head R | Head F1 | mAP50 | FP / image |
| --- | --- | --- | --- | --- | --- |
| improved | 0.1200 | 0.2308 | 0.1579 | 0.0337 | 2.2064 |
| cascade | 0.1129 | 0.2598 | 0.1574 | 0.0329 | 2.6613 |
| roi | 0.3198 | 0.2631 | 0.2887 | 0.0638 | 0.7297 |
