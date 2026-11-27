# Test case – Hệ thống ước lượng hư hỏng phương tiện

> Sinh tự động bởi `scripts/run_test_cases.py`. Kết quả là **kết quả chạy thực tế** của model `yolov8n_seg/best.pt` (hiển thị vùng từ confidence 0.15; vùng ≥ 0.25 là chắc chắn, thấp hơn là nghi ngờ). Ảnh hư hỏng được chọn **ngẫu nhiên** (seed cố định) từ tập validation theo nhãn thật, không chọn lọc.

**Tổng kết: 9/11 test case đạt, 2 đạt một phần.**

| Mã | Test case | Đầu vào | Kết quả mong đợi | Kết quả thực tế | Đánh giá |
|---|---|---|---|---|---|
| TC01 | Ảnh xe bị móp | `06012020_082651image242461.jpg` (nhãn thật: 1 vùng Dent) | Phát hiện ít nhất 1 vùng **Dent** chắc chắn | 2 vùng chắc chắn + 1 nghi ngờ (?): Dent 0.37 (1.4%, Nhẹ), Scratch 0.36 (1.3%, Nhẹ), ?Scratch 0.16 (0.4%, Nhẹ). Mức chính: **Nhẹ**; nếu tính cả vùng nghi ngờ: Nhẹ | ✅ Đạt |
| TC02 | Ảnh xe trầy xước | `02012020_102506image157881.jpg` (nhãn thật: 1 vùng Scratch) | Phát hiện ít nhất 1 vùng **Scratch** chắc chắn | 0 vùng chắc chắn + 1 nghi ngờ (?): ?Scratch 0.15 (0.2%, Nhẹ). Mức chính: **Không phát hiện hư hỏng**; nếu tính cả vùng nghi ngờ: Nhẹ | ⚠️ Đạt một phần |
| TC03 | Ảnh vỡ kính | `14102020_092741image226664.jpg` (nhãn thật: 1 vùng Broken glass) | Phát hiện ít nhất 1 vùng **Broken glass** chắc chắn | 1 vùng chắc chắn + 0 nghi ngờ (?): Broken glass 0.86 (23.7%, Nhẹ). Mức chính: **Nhẹ** | ✅ Đạt |
| TC04 | Ảnh có nhiều loại hư hỏng | `08022020_090048image657700.jpg` (nhãn thật: Lost part, Scratch, Torn) | Phát hiện chắc chắn ≥ 2 loại có trong nhãn thật | 1 vùng chắc chắn + 1 nghi ngờ (?): Torn 0.38 (5.7%, Nhẹ), ?Lost part 0.21 (1.3%, Nặng). Mức chính: **Nhẹ**; nếu tính cả vùng nghi ngờ: Nặng. Trùng nhãn thật (chắc chắn): Torn; kể cả nghi ngờ: Lost part, Torn | ⚠️ Đạt một phần |
| TC05 | Ảnh xe không hư hỏng | `bus.jpg` (ảnh mẫu Ultralytics, xe buýt nguyên vẹn) | Không có vùng hư hỏng CHẮC CHẮN → mức chính "Không phát hiện hư hỏng" | 0 vùng chắc chắn + 1 nghi ngờ (?): ?Lost part 0.21 (23.0%, Nặng). Mức chính: **Không phát hiện hư hỏng**; nếu tính cả vùng nghi ngờ: Nặng | ✅ Đạt |
| TC06a | Ảnh chất lượng thấp (nhỏ + mờ) | Ảnh TC01 thu nhỏ 240×180, làm mờ Gaussian 7×7 | Vẫn xử lý, có cảnh báo độ phân giải thấp và mờ | Cảnh báo: Ảnh độ phân giải thấp (240x180), kết quả có thể kém chính xác.; Ảnh có vẻ bị mờ (độ nét 16).. 0 vùng chắc chắn + 1 nghi ngờ (?): ?Dent 0.21 (69.1%, Nặng). Mức chính: **Không phát hiện hư hỏng**; nếu tính cả vùng nghi ngờ: Nặng | ✅ Đạt |
| TC06b | Ảnh chất lượng thấp (quá tối) | Ảnh TC01 giảm độ sáng còn 12% | Vẫn xử lý, có cảnh báo ảnh quá tối | Cảnh báo: Ảnh có vẻ bị mờ (độ nét 2).; Ảnh quá tối (độ sáng trung bình 16/255).. 0 vùng → Không phát hiện hư hỏng | ✅ Đạt |
| TC07 | Ảnh không hợp lệ | Tệp văn bản đổi đuôi `.jpg` và tệp rỗng `.jpg` | Không lỗi chương trình; mỗi tệp báo "không phải ảnh hợp lệ"; mức chung "Không phát hiện" | Lỗi từng ảnh: ['Tệp không phải ảnh hợp lệ hoặc ảnh bị hỏng.', 'Tệp không phải ảnh hợp lệ hoặc ảnh bị hỏng.']; mức chung: Không phát hiện hư hỏng | ✅ Đạt |
| TC08 | Nhiều ảnh cùng một trường hợp | 3 ảnh của TC01, TC02, TC03 trong 1 lần tải lên | Tổng số vùng = tổng các ảnh; mức chung = mức cao nhất; có ghi chú chưa loại trùng lặp | Mức từng ảnh: ['Nhẹ', 'Không phát hiện hư hỏng', 'Nhẹ']; mức chung: **Nhẹ**; 3 vùng; loại: Dent×1, Scratch×1, Broken glass×1 | ✅ Đạt |
| TC09 | Web demo (Flask test client) | Các request tới các route | Mọi route trả đúng mã HTTP | GET /: OK; POST không có ảnh → quay về trang chủ: OK; POST ảnh + tệp hỏng + .txt → trang kết quả: OK; GET trang kết quả: OK; Tải CSV: OK; Tải html (đã bỏ) → 404: OK; Tải json (đã bỏ) → 404: OK; Phân tích lại với ngưỡng 0.5: cùng mã trường hợp, không tạo phiên mới: OK; Phân tích lại mã sai → 404: OK; Mã trường hợp sai → 404: OK; Định dạng tải sai → 404: OK | ✅ Đạt |
| TC10 | Hợp nhất theo bộ phận (dữ liệu giả lập) | Vùng 60% trên Cản trước, 30% trên Nắp capo; Cản trước thấy ở 2 ảnh với mức Nhẹ và Nặng; 1 vùng nghi ngờ | Gán Cản trước; bể đèn/mất bộ phận không nằm trên đèn → "gần Cản trước"; bể đèn trên đèn → Đèn trước; gộp 2 ảnh vào Cản trước; bỏ vùng nghi ngờ; cờ kiểm tra vì chênh ≥ 2 mức | Cản trước: ảnh [1, 2], Nặng (mâu thuẫn); Nắp capo: ảnh [1], Trung bình | ✅ Đạt |

Ảnh kết quả (trái: ảnh gốc, phải: dự đoán): `results/test_cases/TCxx.jpg`. Báo cáo của TC07, TC08: `results/test_cases/cases/`.

Ghi chú:
- TC01–TC05 đánh giá **chất lượng model**: kết quả "Không đạt" phản ánh hạn chế thực tế của model (recall thấp với vùng nhỏ, báo nhầm), không phải lỗi chương trình.
- TC06–TC09 đánh giá **hành vi hệ thống** (cảnh báo, xử lý lỗi, tổng hợp, web).

<!-- PHAN TICH VIET TAY: noi dung ben duoi duoc giu nguyen khi chay lai -->

## Phân tích

Hệ thống hiển thị **2 tầng** (xem `confidence_tuning.md`): vùng có confidence ≥ 0,25 là **chắc chắn** và quyết định mức độ chính; vùng 0,15–0,25 là **nghi ngờ**, chỉ hiển thị (nét đứt) kèm mức độ tham khảo.

- **TC02 (trầy xước) – Đạt một phần:** nhãn thật chỉ có **1 vết trầy rất mảnh** (polygon 9 điểm). Model chỉ tìm thấy vết trầy ở dạng **nghi ngờ** (confidence 0,15), nên mức chính là "Không phát hiện" và mức tham khảo là "Nhẹ". Điều này khớp với `model_evaluation.md`: Scratch có recall thấp nhất (0,24).
- **TC04 (nhiều loại hư hỏng) – Đạt một phần:** nhãn thật gồm Torn, 2 vùng Scratch và Lost part. Model nhận chắc chắn **Torn**, còn **Lost part** chỉ ở dạng nghi ngờ (0,21) và bỏ sót các vết trầy nhỏ.
- **TC05 (xe nguyên vẹn) – Đạt, nhưng cần lưu ý:** không có vùng chắc chắn nên mức chính đúng là "Không phát hiện hư hỏng". Tuy vậy, model vẫn có **1 vùng nghi ngờ "Lost part" nằm trên hai người đi bộ**. Nếu tính cả vùng nghi ngờ, mức tham khảo là "Nặng". Đây là lý do vùng nghi ngờ **không được** dùng cho mức độ chính.
- **TC06a (ảnh nhỏ, mờ):** tương tự, có 1 vùng nghi ngờ Dent chiếm 69% ảnh, là báo nhầm do ảnh mờ. Hệ thống vẫn cảnh báo đúng chất lượng ảnh.

## Kết luận
- **Hành vi hệ thống** (TC05–TC09): đạt toàn bộ. Hệ thống không xếp mức hư hỏng cho xe nguyên vẹn, cảnh báo đúng ảnh chất lượng thấp, xử lý tệp lỗi không dừng chương trình, tổng hợp nhiều ảnh đúng luật, và các route web hoạt động đúng.
- **Chất lượng model** (TC01–TC04): 2 đạt, 2 đạt một phần. Model tốt với vùng lớn, rõ (kính vỡ, vết móp) và còn yếu với vết trầy nhỏ. Cơ chế vùng nghi ngờ giúp **không bỏ sót hoàn toàn** các hư hỏng này, đồng thời không làm sai mức độ chính.
