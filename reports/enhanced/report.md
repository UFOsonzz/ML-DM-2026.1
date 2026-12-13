## Cải tiến ROI → HOG/SVM trên CPU

Thí nghiệm mở rộng trên dataset hello-og cũ. Không OpenCV, không mạng neural; C++23 tự viết proposal, resize, spatial HOG, HSV, uniform LBP, SVM và NMS. libjpeg chỉ giải mã JPEG, Python điều phối dữ liệu và dựng báo cáo. Mọi baseline trước lượt này được chụp SHA-256 và giữ nguyên.

## Kết quả trên cùng phạm vi

Enhanced: Head F1 26.37%, mAP50 8.04%. ROI baseline: 28.87%, 6.38%. Chênh lệch -2.50 và +1.65 điểm phần trăm. Validation đã dùng để chọn cấu hình đạt Head F1 14.59%; không dùng chỉ số đó làm ước lượng test độc lập.

## Train và inference dùng cùng đặc trưng ROI

Dùng đủ 4.708 ảnh train thay vì 1.600 của lượt ROI trước. Positive lấy trên chính đề xuất vùng khi IoU≥0.55; Helmet SVM học ROI IoU≥0.6, cùng GT anchors. Negative IoU<0.2, vùng trung gian bỏ qua. Cùng hàm crop_resize và descriptor cho train/inference. Linear SVM squared-hinge dual coordinate descent tự viết, class-weight balanced, projected-gradient tolerance1e-3; tối đa 1000 epochs rồi retry 5000 nếu cần. Margin không phải xác suất. Augment GT bằng flip và brightness cho classifier; tiny-head positives có jitter 8x, ROI positives tiny lặp trọng số 4x. Không dùng GT sinh proposal ở inference.

## Spatial HOG và thử nghiệm descriptor

HOG mới chia magnitude vào 4 cell lân cận ×2 orientation bins, L2-Hys; bỏ Gaussian weighting, không khẳng định tái tạo đầy đủ chuẩn Dalal–Triggs. HOG 32×32/cell4 cho box≤96px; 64×64/cell8 cho box lớn, cùng 1.764 chiều. Descriptor classifier gồm legacy HOG, spatial HOG, spatial+HSV 2×2 và thêm uniform LBP59×4; HOG/HSV/LBP có group normalization. Chọn lbp, C=10, threshold=-0.45796227. *GT BA là balanced accuracy trên vị trí GT, đo tại cùng threshold tối ưu detection; không phải end-to-end accuracy. Cả legacy và spatial classifiers mới đều được retrain trên ROI, nên đây không phải so với old frozen classifier riêng lẻ.

## Hard-negative mining và chọn checkpoint

Hai vòng mining chỉ trên train; mỗi vòng lấy mẫu theo group và ưu tiên strata kích thước, số ảnh thực ghi trong training_log.json. Mỗi ảnh giữ tối đa 16 hard negatives cho từng head expert/bike. C=0.001/0.01/0.1 cho mỗi role và checkpoint; Helmet C=0.1/1/10 cho bốn descriptor. Tổng 39 ứng viên SVM. Chọn mọi checkpoint/C trên đủ 880 validation bằng detection toàn ảnh, không còn dùng mẫu 128 ảnh để chọn C. Bỏ 0 ứng viên chưa hội tụ khỏi lựa chọn cuối: []. Mining dùng middle C cố định, không chọn bằng test.

## Đề xuất đầu nhỏ và size expert

Nhánh graph/hierarchy RGB320 mới dùng resize C++ (baseline ROI dùng Pillow); thêm graph RGB640 cho component nhỏ và cặp vùng kề nhau, minsize8/k100, box≤96px, padding0/15%. Có nhánh Head SVM chuyên box≤96px. Validation quyết định cả hi-res và expert: hires=False, small_enabled=True. Nhánh hi-res chỉ xét component/pair, không xây toàn bộ hierarchy640 và không phải sliding-window HOG. Validation proposal coverage@IoU0.5=95.40%, coarse-only=82.54%; trung bình 21584 proposals/ảnh. Coverage là trần hình học trước SVM, không phải detector recall.

## Ngữ cảnh xe học từ annotation thực

Huấn luyện Bike SVM từ class bike trong raw YOLO; chỉ lấy bike negatives ở ảnh có nhãn bike, không coi ảnh không có nhãn là không có xe. Bike model/ngưỡng được chọn trên các validation frame có nhãn xe; head/bike ghép bằng vùng hình học rộng cố định. Thử soft penalty0/0.25/0.5/1/2, chỉ giữ nếu full-validation Head F1 cải thiện. F1 không context 14.59%; cấu hình chọn 14.59%, penalty=0. Không dùng GT bike ở inference. Đây chưa phải detector torso/person hay ràng buộc học từ cặp head–bike; không tuyên bố xác nhận người điều khiển hoặc vi phạm.

## Audit dữ liệu và giới hạn nhãn

Train chỉ 244/7.622 đầu dưới 32 px, trong khi validation 361/1.392 và toàn test 652/2.147. Nhãn bike: train4.463 box/3.054 ảnh, validation1.458/537, test65/47; sự thiếu nhãn/domain shift khiến không thể diễn giải AP bike toàn test. Export nguồn stretch toàn ảnh về640×640, làm thay đổi aspect ratio vật thể. Dataset trộn camera, xe đạp, chân dung và pedestrian; nhãn helmet có thể khoanh riêng mũ, no-helmet lại khoanh toàn đầu. Audit tự động đánh dấu aspect ratio và box khác class chồng IoU≥0.5; classifier bỏ mẫu train có xung đột/extreme aspect, không tự gán lại nhãn. Giữ nguyên GT validation/test. label_audit_examples.jpg là sheet kiểm tra, chưa phải toàn bộ dữ liệu đã được con người sửa nhãn.

## Số box và candidate budget

Mỗi head model giữ union NMS64 toàn ảnh và NMS64 đầu lớn nếu là global expert; bike NMS10. Chọn expert theo kích thước box, trừ ngưỡng riêng và soft context penalty nếu bật, loại score<0 rồi NMS IoU0.3/cap3. Chỉ classify tối đa3 vùng cuối khi detect trực tiếp. Histogram trên 688 test: {'2': 122, '1': 220, '0': 294, '3': 52}. Có thể trả0/1/2/3, không chèn box cho đủ3. Helmet threshold dùng để phân hai lớp; bản enhanced không bật lớp Unknown.

## Đánh giá classification riêng để tìm nút thắt

Trên đúng 897 GT crops của 688 test: accuracy=86.73%, balanced accuracy=77.62%, macroF1=78.06%. Đây là oracle vị trí đúng, không phải detector accuracy; báo thêm2147GT của847test ở oracle_classification_test.json. Full-image AP helmet=12.34%, no-helmet=3.73%. Không so accuracy crop với AP/F1 toàn ảnh hay hứa mức90%.

## Rò rỉ và tính công bằng khi so sánh

Cấu hình, threshold và SHA-256 model đã đóng băng sau880validation trước lần chấm test này. Giữ nhóm nguồn rời nhau như split cũ; group suy từ filename, chưa xác minh camera/scene thật. Test đã được xem qua nhiều lượt trước nên toàn bộ kết quả là thăm dò, không phải holdout mới. Chọn nhiều hyperparameter trên880val vẫn có nguy cơ overfit validation. Train count, augmentation và feature đều thay đổi so baseline, vì vậy không quy toàn bộ chênh lệch cho một kỹ thuật. Cần một bộ test mới độc lập để xác nhận tổng quát hóa.

## Tối ưu CPU và phạm vi kiểm chứng

Template spatial HOG giữ mặc định legacy để không đổi đặc trưng model cũ. Feature cache float32 row-major, mmap khi fit, ghi theo batch16 thay vì giữ toàn train trong RAM. Parallel OpenMP theo ảnh lúc extract/scan; theo proposal head/bike lúc detect một ảnh, tránh nested team. Tái dùng HOG mỗi proposal để score tất cả C/checkpoint trong một validation scan. Proposal graph/hierarchy còn nhiều phần serial; chưa khẳng định tốc độ tối ưu tuyệt đối. Kiểm tra C++/Python, sanitizer và direct/cache parity lưu ở verification.json và engineering_checks.json.

## Latency CPU thực đo

CPU Intel(R) Core(TM) i5-8250U CPU @ 1.60GHz. Trung bình median từng ảnh (ms): {'improved/1t': 806.5, 'roi/1t': 706.3, 'enhanced/1t': 502.1, 'improved/4t': 373.7, 'roi/4t': 313.3, 'enhanced/4t': 283.3}. Ba ảnh validation cố định, mỗi cấu hình warmup+5 process invocations. Gồm spawn, đọc model/PGM, proposal/HOG/SVM/NMS; enhanced còn decode JPEG C++, ROI dùng sẵn RGB320 PPM. Không tính Python resize/render. Không phải throughput ổn định; nhiệt/tải nền chưa kiểm soát.

## Artifact và tái lập

Bản mới: artifacts/enhanced, báo cáo reports/enhanced/report.pdf, source ZIP deliverables/helmet_hog_svm_enhanced.zip. Baseline snapshot: artifacts/baselines/pre_enhanced_2026-12-12, có210 checksum gồm model/config/metrics cũ và source/report ROI. Không thay reports/final hoặc reports/roi. Build cần compiler C++23, CMake, OpenMP và libjpeg development headers; xem README. Chạy scripts/run_enhanced.sh để build, test, train/mining, chọn validation, chấm test, benchmark và dựng report. ZIP không chứa .env, raw images hoặc feature caches; cần dataset cũ đúng manifest để train lại.

### 688 ảnh test, tối đa 3 GT/ảnh

| Model | Head P | Head R | Head F1 | mAP50 | TP / FP |
| --- | --- | --- | --- | --- | --- |
| improved | 12.00% | 23.08% | 15.79% | 3.37% | 207 / 1518 |
| roi | 31.98% | 26.31% | 28.87% | 6.38% | 236 / 502 |
| enhanced | 32.26% | 22.30% | 26.37% | 8.04% | 200 / 420 |

### 847 ảnh test, gồm cả ảnh đông người

| Model | Head F1 | mAP50 |
| --- | --- | --- |
| improved | 14.86% | 2.33% |
| roi | 18.45% | 3.34% |
| enhanced | 17.10% | 4.17% |

### Recall theo kích thước trên cùng 688 test

| Kích thước GT | GT | ROI TP / recall | Enhanced TP / recall |
| --- | --- | --- | --- |
| small_lt32 | 148 | 2 / 1.35% | 3 / 2.03% |
| medium_32_96 | 248 | 11 / 4.44% | 12 / 4.84% |
| large_ge96 | 501 | 223 / 44.51% | 185 / 36.93% |

### Ablation classifier trên đủ 880 validation

| Descriptor | C | Det. macroF1 | mAP50 | GT BA* |
| --- | --- | --- | --- | --- |
| legacy | 1 | 9.40% | 2.30% | 68.61% |
| hog | 10 | 10.25% | 2.83% | 68.94% |
| color | 10 | 12.11% | 4.13% | 71.77% |
| lbp | 10 | 12.57% | 4.48% | 66.39% |

### Ablation head trên đủ 880 validation, trước bike context

| RGB640 nhánh nhỏ | Expert ≤96px | Head F1 | P | R |
| --- | --- | --- | --- | --- |
| False | False | 13.64% | 15.12% | 12.43% |
| False | True | 14.59% | 17.67% | 12.43% |
| True | False | 12.59% | 11.04% | 14.66% |
| True | True | 14.29% | 19.06% | 11.42% |

### Mining checkpoint: global expert đơn, cùng 880 validation

| Mining rounds | Best F1 | Hi-res | C |
| --- | --- | --- | --- |
| 0 | 8.82% | False | 0.01 |
| 1 | 12.54% | False | 0.01 |
| 2 | 13.64% | False | 0.01 |
