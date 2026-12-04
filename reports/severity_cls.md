# Học mức độ trực tiếp từ ảnh (YOLOv8n-cls)

> Sinh tự động bởi `scripts/train_severity_cls.py`. Nhãn do nhóm tự gán (chủ quan).

- Train: `train1`–`train4`, 1962 ảnh có nhãn (ảnh tập train VehiDE, 1 người gán / ảnh).
- Chọn epoch tốt nhất: `part1`–`part4`, 383 ảnh.
- Đo: `test` (100 ảnh, ý kiến số đông 4 người, phân bố {'Không hư hỏng': 2, 'Nhẹ': 63, 'Trung bình': 29, 'Nặng': 6}) và `wide_test` (18 ảnh Internet, phân bố {'Không hư hỏng': 0, 'Nhẹ': 2, 'Trung bình': 11, 'Nặng': 5}). Không ảnh đo nào dùng để train.
- imgsz 320, tối đa 30 epoch, patience 10.

| Phương pháp | Thư mục model | test: trùng | test: lệch ≤ 1 | test: κ | wide: trùng | wide: lệch ≤ 1 | wide: κ |
|---|---|---|---|---|---|---|---|
| Luật hiện tại | – | 51.0% | 93.0% | 0.28 | 55.6% | 88.9% | 0.32 |
| YOLOv8n-cls, 500 ảnh | severity_cls_n500 | 68.0% | 95.0% | 0.39 | 50.0% | 100.0% | 0.31 |
| YOLOv8n-cls, 1000 ảnh | severity_cls_n1000 | 69.0% | 99.0% | 0.39 | 50.0% | 100.0% | 0.21 |
| YOLOv8n-cls, 1962 ảnh | severity_cls_n1962 | 65.0% | 97.0% | 0.29 | 55.6% | 100.0% | 0.32 |
