# Chỉnh luật mức độ theo nhãn của nhóm

> Sinh tự động bởi `scripts/tune_severity_rules.py`. Nhãn do các thành viên nhóm tự gán (chủ quan), không phải giám định viên.

- **Tập chỉnh:** `part1, part2, part3, part4` (383 ảnh); `train1, train2, train3, train4` (1962 ảnh). Các nhóm ảnh được tính **ngang nhau** (trọng số mẫu) dù số lượng khác nhau.
- **Tập kiểm tra:** `test`, `wide_test`, nhãn = ý kiến số đông các người gán. **Không dùng để chỉnh**, đo riêng từng tập.
- Chọn bộ tham số có Cohen's Kappa (trọng số tuyến tính) lớn nhất trên tập chỉnh, trong 78,732 tổ hợp. Kappa phạt việc đoán một mức cho mọi ảnh.

| Tập | Luật | Trùng khớp | Lệch ≤ 1 mức | Kappa | Đoán thấp hơn | Đoán cao hơn |
|---|---|---|---|---|---|---|
| Chỉnh (part1 + part2 + part3 + part4 + train1 + train2 + train3 + train4) | Luật cũ | 32.0% | 81.0% | 0.19 | 269 | 1326 |
| Chỉnh (part1 + part2 + part3 + part4 + train1 + train2 + train3 + train4) | Luật mới | 53.9% | 95.2% | 0.32 | 550 | 532 |
| Chỉnh (part1 + part2 + part3 + part4 + train1 + train2 + train3 + train4) | Luôn đoán "Nhẹ" | 57.7% | 92.2% | 0.00 | 868 | 123 |
| Kiểm tra (test) | Luật cũ | 34.0% | 86.0% | 0.23 | 14 | 52 |
| Kiểm tra (test) | Luật mới | 53.0% | 97.0% | 0.31 | 28 | 19 |
| Kiểm tra (test) | Luôn đoán "Nhẹ" | 63.0% | 94.0% | 0.00 | 35 | 2 |
| Kiểm tra (wide_test) | Luật cũ | 16.7% | 94.4% | -0.10 | 4 | 11 |
| Kiểm tra (wide_test) | Luật mới | 50.0% | 88.9% | 0.12 | 7 | 2 |
| Kiểm tra (wide_test) | Luôn đoán "Nhẹ" | 11.1% | 72.2% | 0.00 | 16 | 0 |

## Tham số

| Tham số | Luật cũ | Luật mới |
|---|---|---|
| Trọng số Scratch | 1 | 0 |
| Trọng số Dent | 2 | 1 |
| Trọng số Torn | 2 | 0 |
| Trọng số Punctured | 2 | 0 |
| Trọng số Broken light | 3 | 0 |
| Trọng số Broken glass | 3 | 1 |
| Trọng số Lost part | 3 | 2 |
| Hệ số ngưỡng diện tích (× p50, p90) | 1.0 | 2.0 |
| Điểm ≤ … là Nhẹ | 2 | 1 |
| Điểm ≤ … là Trung bình (lớn hơn là Nặng) | 3 | 2 |
| Tăng 1 mức khi hư hỏng lan rộng | True | False |
