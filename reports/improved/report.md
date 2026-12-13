# HOG + SVM: cải tiến giới hạn 3 box

Thực nghiệm tiếp nối trên dataset Roboflow cũ. C++23 tự cài đặt HOG/SVM/resize/NMS, OpenMP, atan lookup; không OpenCV. Không dùng Helmet Wearing Image Dataset.

# Phạm vi dữ liệu

Giữ ảnh có 0–3 đầu theo annotation trước khi chạy; số ảnh: {'val': 880, 'train': 4708, 'test': 688}; loại ảnh trên 3 đầu: {'test': 159, 'train': 1216, 'val': 813}. Giữ nguyên split và nhóm nguồn cũ; chưa xác minh camera/scene. Test đã được xem ở lượt trước nên đây là so sánh thăm dò, không phải tập test độc lập mới.

# Thay đổi

Crop positive theo đúng box chữ nhật, resize về 64×64 trong C++. Quét tỷ lệ rộng/cao 0.4, 0.65, 1.0; chiều cao 32–512 px, stride 8 trên pyramid. NMS IoU 0.3, sau đó chỉ giữ tối đa 3 box vượt ngưỡng. Có thể trả về 0 box. Không sửa nhãn ngữ nghĩa hàng loạt hoặc tạo nhãn torso giả.

# Giới hạn hình học

Trên 7622 box train trong phạm vi mới, cửa sổ vuông cũ có 3819 box không thể đạt IoU 0.5; bộ tỷ lệ chữ nhật mới còn 49. Đây là bound khi biết tâm và cho phép scale liên tục, không phải recall thực đo; pyramid rời rạc có thể kém hơn.

# Chọn model và mining

Sweep C=0.001, 0.01, 0.1 cho Head SVM; chọn bằng head detection F1 trên 128 ảnh validation lấy round-robin theo group. Hai vòng mining, mỗi vòng 240 ảnh train, tối đa 12 negatives/ảnh. Không coi crop chứa một phần đầu là negative chỉ vì IoU thấp. Chọn checkpoint tốt nhất gồm cả trước mining; chọn lại threshold bằng toàn bộ 880 ảnh validation, hơn 100 ngưỡng theo phân vị score. Chọn C của Helmet SVM bằng macro-F1 detection trên validation, không dùng test.

# Cấu hình đã chọn

Head checkpoint: head_round2.svm; C head=0.1; C classifier=0.1; threshold=0.928160; validation head F1=0.1147. Chỉ chạy plain để tập trung sửa head detector; chưa thêm torso vì không có nhãn. Unknown vẫn dùng abs(margin)<0.15.

# Kết quả so sánh

Cả ba dòng bên dưới dùng cùng tập test đã lọc. Dòng chỉ giới hạn top 3 giúp tách tác dụng giảm số box khỏi tác dụng retrain. AP tính trên output đã threshold và cap; không so trực tiếp với mAP của toàn bộ 847 ảnh ở báo cáo cũ. Không suy ra khả năng xử lý ảnh đông người.

# Giới hạn

Cửa sổ chữ nhật khớp annotation tốt hơn nhưng không sửa nhãn thiếu/sai hoặc khác biệt miền dữ liệu. Chưa có rider verification. Giới hạn 3 box là ràng buộc sản phẩm, không chứng minh 3 box đó đúng. Unknown không được tính đúng cho hai lớp helmet/no-helmet. Cần tập test mới theo camera/scene trước khi tuyên bố khả năng tổng quát hóa.

# Hội tụ optimizer

Các lượt fit chưa hội tụ: không có. Xem training_log.json cho objective, duality gap, số epochs và projected gradient.

# Tái lập

Chạy scripts/run_improved.sh. Models/config nằm ở artifacts/improved; dữ liệu chuẩn bị ở data/processed_top3. Inference: .venv/bin/python src/pipeline.py --binary build/fast/helmet_cli predict IMAGE --models artifacts/improved --mode plain --output artifacts/prediction.png. API key và dữ liệu thô không nằm trong ZIP.

| Method | Head P | Head R | Head F1 | mAP50 | FP / image |
| --- | --- | --- | --- | --- | --- |
| Old / unlimited | 0.0015 | 0.1750 | 0.0031 | 0.0018 | 148.0669 |
| Old / top 3 | 0.0102 | 0.0234 | 0.0142 | 0.0017 | 2.9695 |
| Retrained / top 3 | 0.1200 | 0.2308 | 0.1579 | 0.0337 | 2.2064 |
