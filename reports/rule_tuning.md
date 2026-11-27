# Chỉnh luật mức độ theo nhãn của nhóm

> Sinh tự động bởi `scripts/tune_severity_rules.py`. Nhãn do các thành viên nhóm tự gán (chủ quan), không phải giám định viên.

- **Tập chỉnh:** `labeling/part1`–`part4`, 383 ảnh, mỗi ảnh 1 người gán.
- **Tập kiểm tra:** `labeling/test`, 100 ảnh, 4 người gán, nhãn = ý kiến số đông. **Không dùng để chỉnh**, chỉ đo một lần.
- Chọn bộ tham số có Cohen's Kappa (trọng số tuyến tính) lớn nhất trên tập chỉnh, trong 78,732 tổ hợp. Kappa phạt việc đoán một mức cho mọi ảnh.

| Tập | Luật | Trùng khớp | Lệch ≤ 1 mức | Kappa | Đoán thấp hơn | Đoán cao hơn |
|---|---|---|---|---|---|---|
| Chỉnh (part1–4) | Luật cũ | 30.5% | 79.6% | 0.22 | 52 | 214 |
| Chỉnh (part1–4) | Luật mới | 52.0% | 94.5% | 0.36 | 95 | 89 |
| Chỉnh (part1–4) | Luôn đoán "Nhẹ" | 56.9% | 90.1% | 0.00 | 132 | 33 |
| Kiểm tra (test) | Luật cũ | 34.0% | 86.0% | 0.23 | 14 | 52 |
| Kiểm tra (test) | Luật mới | 53.0% | 97.0% | 0.31 | 28 | 19 |
| Kiểm tra (test) | Luôn đoán "Nhẹ" | 63.0% | 94.0% | 0.00 | 35 | 2 |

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
