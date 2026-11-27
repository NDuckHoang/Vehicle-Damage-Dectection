# Chọn ngưỡng confidence cho Web demo

> Sinh tự động bởi `scripts/tune_confidence.py`, model `yolov8n_seg/best.pt`, tập validation 2324 ảnh. Ngưỡng được chọn theo số liệu toàn tập, không theo một ảnh riêng lẻ.

| Ngưỡng | Mask P | Mask R | Mask F1 | Ảnh không phát hiện | Mức độ trùng nhãn thật | Lệch ≤ 1 mức | Đánh giá thấp hơn* | Đánh giá cao hơn | Số vùng/ảnh |
|---|---|---|---|---|---|---|---|---|---|
| 0.25 | 0.541 | 0.426 | **0.470** | 302.0 (13.0%) | **66.5%** | 85.2% | 596.0 | 182.0 | 1.55 |
| 0.20 | 0.493 | 0.454 | **0.469** | 204.0 (8.8%) | **69.3%** | 89.7% | 490.0 | 224.0 | 1.90 |
| 0.15 | 0.428 | 0.485 | **0.454** | 106.0 (4.6%) | **71.3%** | 93.9% | 364.0 | 303.0 | 2.39 |
| 0.10 | 0.358 | 0.528 | **0.426** | 50.0 (2.2%) | **71.3%** | 95.6% | 234.0 | 433.0 | 3.28 |

\* Đánh giá thấp hơn: tính cả các ảnh không phát hiện được gì.

Ngưỡng cho **Mask F1 lớn nhất** trên đường cong: **0.213** (F1 = 0.472).

Biểu đồ: `results/confidence/confidence_tuning.png`. Chi tiết từng ảnh: `results/confidence/per_image.csv`.

<!-- PHAN TICH VIET TAY: noi dung ben duoi duoc giu nguyen khi chay lai -->

## Phân tích và quyết định

**Bối cảnh:** với một ảnh tai nạn chụp **toàn bộ xe từ xa** (ảnh Internet, ngoài phân bố VehiDE vốn chủ yếu là ảnh giám định chụp cận cảnh), hệ thống ở ngưỡng 0,25 chỉ phát hiện 3 vùng (khoảng 10% ảnh) và xếp mức "Trung bình". Phần lớn hư hỏng thật (đèn vỡ, cản bung, cửa móp) có confidence chỉ 0,10–0,21.

**Kết quả khảo sát trên tập val** (bảng trên):
- Hạ ngưỡng xuống **0,15** giúp mức độ trùng nhãn thật tăng từ 66,5% lên **71,3%**, số ảnh bị bỏ sót hoàn toàn giảm 65% (302 → 106), và số ảnh bị đánh giá thấp/cao gần cân bằng (364/303 so với 596/182). Mask F1 chỉ giảm nhẹ (0,470 → 0,454).
- Ngưỡng 0,10 không tăng độ trùng khớp thêm nữa, mà chuyển sang đánh giá quá nặng (433 ảnh) và F1 giảm rõ.

**Giới hạn của phép đo:** tập val của VehiDE **không có ảnh xe nguyên vẹn**, nên Precision ở đây không đo được báo nhầm trên xe lành. Khi thử với `bus.jpg` (xe buýt nguyên vẹn), ở ngưỡng 0,15 model khoanh **hai người đi bộ** thành "Lost part" (confidence 0,21) và xếp xe vào mức **Nặng**. Đây là lỗi nghiêm trọng hơn việc đánh giá thấp.

**Quyết định: hiển thị 2 tầng**
| Tầng | Confidence | Hiển thị | Dùng cho mức độ chính |
|---|---|---|---|
| Chắc chắn | ≥ 0,25 | tô màu, viền liền | ✅ |
| Nghi ngờ | 0,15 – 0,25 | viền nét đứt, nhãn có dấu "?" | ❌ (chỉ tính mức tham khảo "nếu tính cả vùng nghi ngờ") |

Mức độ chính giữ nguyên độ an toàn của ngưỡng 0,25 (66,5% trùng nhãn thật, không báo nhầm trên xe buýt). Người dùng vẫn **thấy** các hư hỏng confidence thấp và mức tham khảo tương ứng với ngưỡng 0,15 (71,3%). Với ảnh tai nạn ở trên, mức chính là "Trung bình" và mức tham khảo là "**Nặng**". Với xe buýt, mức chính là "Không phát hiện", còn vùng nghi ngờ nằm rõ trên người đi bộ nên người dùng tự loại được.

Cấu hình trong `app/services/detection.py`: `DEFAULT_CONF = 0.15` (ngưỡng hiển thị) và `CONFIRM_CONF = 0.25` (ngưỡng chắc chắn).
