## Deep head localizer → HOG + SVM

Baseline hybrid: MobileNetV3-Small pretrained ImageNet làm backbone, giữ cố định; neck top-down và head heatmap/log-size/offset tự viết bằng PyTorch theo ý tưởng CenterNet. Mạng chỉ học một lớp head (gộp helmet và no-helmet), không dự đoán nhãn mũ. Cắt các vùng dự đoán rồi dùng HOG + LinearSVM C++ để phân loại. Không dùng OpenCV.

## Kết quả và phạm vi so sánh

Trên 688 ảnh: hybrid HOG thuần Head F1=36.85%, mAP50=9.39%; enhanced cũ=26.37%/8.04%. Đây là kết quả end-to-end, không phải accuracy trên crop vị trí đúng. So thêm HOG+HSV/LBP và cap3 chẩn đoán từ cùng dự đoán đã đóng băng, không train/chọn ngưỡng lại bằng test.

## Dữ liệu và giới hạn tính công bằng

Hybrid dùng toàn split gốc 5.924 train /1.693 validation /847 test, có cả ảnh nhiều đầu. Các baseline cổ điển mới nhất dùng 4.708 train /880 validation và tối đa3box. Giữ nguyên đúng 688 ảnh test≤3GT của baseline để so cùng ảnh; báo riêng toàn847test. Chính sách train nhiều dữ liệu hơn và bỏ cap cũng thay đổi, nên không quy toàn bộ chênh lệch cho deep learning. Classifier HOG/SVM vẫn giữ nguyên trọng số từ lượt enhanced cũ; khác biệt còn có ngưỡng semantic mới chọn trên validation hybrid.

## Đánh đổi: recall tăng, phân loại no-helmet và box chặt còn yếu

Hybrid HOG tìm đúng 465 đầu so với 200 của enhanced, nhưng FP tăng 420→1162; precision 32.26%→28.58%. AP no-helmet giảm 3.73%→0.69%; thêm HSV/LBP đạt 1.27%, vẫn dưới enhanced. mAP50:95 cũng giảm 3.22%→2.55%; matched head IoU 0.724→0.645. Vì vậy không gọi hybrid tốt hơn mọi mặt. Backbone frozen và detector nhỏ là baseline CPU, không đại diện giới hạn của deep learning. Classifier cũ chưa học lại trên các ROI do CNN tạo ra; cần thí nghiệm train-only riêng trước khi kết luận nguyên nhân và cải thiện bước này.

## Mạng và loss tự cài đặt

Input letterbox384 với Pillow, chuẩn hóa ImageNet. Lấy backbone features ở stride4/8/16/32, channels16/24/48/576. Neck32channels gồm lateral1x1, top-down nearest upsample, depthwise+pointwise3x3/1x1 và GroupNorm. Output stride4: một heatmap tâm, log(width/height) và offset dưới1cell. Heatmap gaussian theo kích thước vật thể; focal loss cộng SmoothL1 log-size và L1 offset tại tâm GT. Gaussian target/loss/decode/NMS tự viết; đây là CenterNet-style detector nhỏ, không phải kết quả tái lập CenterNet chính thức. Không tự viết autograd, convolution kernels hay toàn bộ pretrained MobileNet.

## Train CPU và cache

AdamW lr0.001→0.00005 cosine, weight_decay0.0001, batch16, seed42, 12epochs. Chỉ học neck/heads; backbone và BatchNorm pretrained ở eval. Feature cache float16 trên đĩa; live inference cũng round qua float16 rồi trảfloat32 trước neck, bảo đảm cùng kiểu đặc trưng. Batch liên tiếp được shuffle theo block để giảm HDD seeks; tên ảnh là hash nên không gom batch theo label. Không augment hình học trong cache train này. Thời gian train epochs cộng lại=39.4phút, chưa tính audit/extract/validation.

## Model và ngưỡng chọn trước test

Mỗi3epochs chấm toàn1.693validation. Chọn checkpoint và confidence/NMS theo Head F1 rồi precision. Cấu hình được chọn: epoch6, confidence=0.2, IoU NMS=0.5, val Head F1=20.49%. SVM giữ nguyên weights; ngưỡng phân hai lớp HOG và rich được chọn bằng mean-class detection F1 trên validation. config.json và SHA model đóng băng trước chấm test; xem validation_selection_frozen.json.

## Phân loại HOG + SVM thực sự

Bản chính dùng spatial HOG64x64/cell8, 1.764chiều chuẩn hóa /7, frozen helmet_hog_s0_c2 C=10 từ enhanced, threshold mới=-0.038944. Bản phụ thêm HSV64 và uniform LBP236, tổng2.064chiều với cùng HOG, frozen helmet_lbp_s0_c2 C=10, threshold=0.241130. C++ dùng chính rich_feature/crop_resize/LinearSVM của project, nên không chuyển bước phân loại sang mạng neural. Deep objectness là head_score dùng xếp hạng AP; margin SVM chỉ quyết định helmet/no-helmet. Không bật lớp Unknown.

## Số box không bị khóa

Không có top-k hoặc cap cuối. Tìm local maxima3x3 trên heatmap với floor0.01, lọc confidence đã chọn trên validation, rồi greedy NMS. Có thể trả0 hoặc nhiều box; số phần tử hữu hạn của heatmap không phải cap3. Histogram trên688test={'6': 23, '5': 30, '0': 53, '3': 84, '1': 251, '4': 46, '2': 165, '14': 2, '9': 2, '7': 14, '8': 7, '12': 3, '10': 6, '15': 1, '11': 1}; toàn847test={'6': 37, '5': 35, '10': 23, '0': 53, '3': 90, '1': 252, '4': 50, '15': 9, '9': 14, '13': 12, '2': 166, '12': 17, '25': 1, '14': 10, '8': 21, '20': 8, '7': 21, '19': 3, '11': 8, '22': 4, '16': 4, '18': 2, '17': 2, '23': 2, '21': 3}. Các baseline trước vẫn giữ chính sách cũ. Cap3 trong bảng chỉ là chẩn đoán hậu xử lý, không phải mặc định hybrid.

## Giới hạn còn lại

Dataset nguồn stretch640x640, trộn chân dung/xe đạp/đường phố và có nhãn head/mũ không đồng nhất. Model được học theo chính các box đó; không xác nhận người điều khiển xe hay vi phạm. Backbone chỉ pretrained phân loại ImageNet, không phải head detector pretrained; không kiểm toán được overlap ảnh internet với ImageNet. Group nguồn suy từ filename, chưa xác minh scene/camera thật. Test đã được xem nhiều lượt, nên kết quả là thăm dò và cần holdout mới để xác nhận.

## Bảo toàn baseline và kiểm chứng

Model/config/metrics/report/ZIP cũ được sao lưu cùng SHA256 ở artifacts/baselines/pre_hybrid_2026-12-13. Không thay báo cáo final/ROI/enhanced. Kiểm tra mới bao gồm transform/decode/loss/gradient/cache parity, C++ score nhiều hơn3ROI, ngưỡng có thể trả0box, suy luận ảnh thật so cache batch, CLI public và source ZIP giải nén sạch. Xem verification.json, package_verification.json và log CTest/Python/sanitizer đi kèm.

## Latency CPU thực đo

CPU Intel(R) Core(TM) i5-8250U CPU @ 1.60GHz. Trung bình median ba ảnh: {'1': 33.72917899893461, '4': 33.37711433353737}ms theo số luồng. Neural model đã load sẵn; thời gian load model (không tính import PyTorch)=0.078s. Bao gồm JPEG/Pillow, neural forward, decode/NMS, tempfiles và C++ process/HOG/SVM; không render. Cùng3ảnh cũ nhưng phạm vi timing khác baseline trước, không kết luận speedup tuyệt đối hay FPS liên tục. Điều kiện HDD/nhiệt/tải nền không kiểm soát.

## Chạy lại

Cài requirements.txt, requirements-report.txt và requirements-hybrid.txt (PyTorch CPU). Build CMake cần C++23/OpenMP/libjpeg. Chạy scripts/run_hybrid.sh để build/tests/train/evaluate/verify/report. Chạy pipeline.py predict --models artifacts/hybrid để chọn tường minh baseline này. Mặc định chung vẫn là enhanced; không tự chuyển baseline mặc định theo kết quả test. ZIP chứa source/model/report, không có .env, raw dataset, feature cache hay môi trường Python.

## Nguồn mô hình

MobileNetV3-Small weights: https://docs.pytorch.org/vision/stable/models/generated/torchvision.models.mobilenet_v3_small.html ; CenterNet/Objects as Points: https://arxiv.org/abs/1904.07850 . Dataset gốc: Roboflow hello-og helmet-and-number-plate-detection-for-motorbike-safety-iityz-9ttcn v1, export công bố CC BY4.0; xem dataset_attribution.txt từ báo cáo enhanced.

### 688 ảnh test giống baseline cũ

| Model | Head P | Head R | Head F1 | mAP50 |
| --- | --- | --- | --- | --- |
| improved | 12.00% | 23.08% | 15.79% | 3.37% |
| roi | 31.98% | 26.31% | 28.87% | 6.38% |
| enhanced | 32.26% | 22.30% | 26.37% | 8.04% |
| hybrid_hog | 28.58% | 51.84% | 36.85% | 9.39% |
| hybrid_rich | 28.58% | 51.84% | 36.85% | 11.39% |
| hybrid_hog_cap3_diagnostic | 34.73% | 47.94% | 40.28% | 9.00% |

### Toàn bộ 847 ảnh test

| Model | Head F1 | mAP50 | TP / FP |
| --- | --- | --- | --- |
| improved | 14.86% | 2.33% | 323 / 1877 |
| roi | 18.45% | 3.34% | 285 / 658 |
| enhanced | 17.10% | 4.17% | 253 / 559 |
| hybrid_hog | 33.96% | 7.17% | 945 / 2473 |
| hybrid_rich | 33.96% | 8.64% | 945 / 2473 |
| hybrid_hog_cap3_diagnostic | 33.17% | 5.79% | 640 / 1072 |

### Recall theo kích thước trên 688 test

| GT size | GT | Enhanced recall | Hybrid recall |
| --- | --- | --- | --- |
| small_lt32 | 148 | 2.03% | 50.00% |
| medium_32_96 | 248 | 4.84% | 48.39% |
| large_ge96 | 501 | 36.93% | 54.09% |

### Chọn checkpoint trên validation

| Epoch | Train heat loss | Train size loss | Val Head F1 | Confidence / NMS |
| --- | --- | --- | --- | --- |
| 3 | 0.9180 | 0.0794 | 18.40% | 0.3 / 0.5 |
| 6 | 0.7293 | 0.0530 | 20.49% | 0.2 / 0.5 |
| 9 | 0.6179 | 0.0463 | 20.10% | 0.3 / 0.5 |
| 12 | 0.5645 | 0.0439 | 20.14% | 0.3 / 0.5 |

### Chi tiết hai lớp và độ khít box trên 688 test

| Model | Helmet AP50 | No-helmet AP50 | mAP50:95 | Head matched IoU |
| --- | --- | --- | --- | --- |
| roi | 10.85% | 1.92% | 3.09% | 0.734 |
| enhanced | 12.34% | 3.73% | 3.22% | 0.724 |
| hybrid_hog | 18.08% | 0.69% | 2.55% | 0.645 |
| hybrid_rich | 21.51% | 1.27% | 2.99% | 0.645 |
