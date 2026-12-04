# Nhật ký tiến độ dự án

**Đề tài:** Ước lượng mức độ hư hỏng phương tiện từ ảnh hiện trường. Dataset VehiDE, model YOLOv8n-Seg.

> Ngày giờ ghi trong nhật ký lấy từ thời gian sửa đổi thực tế của các file kết quả và từ lịch sử commit git, không điền ước lượng. Số liệu lấy từ các báo cáo trong thư mục `reports/`.

## Tóm tắt mốc thời gian

| Thời gian | Công việc | Kết quả chính |
|---|---|---|
| 19/11/2026 22:07 | GĐ1: Kiểm tra dataset | 11.621 ảnh train, 2.324 ảnh val, tên ảnh khớp 100%, 7 class |
| 19/11/2026 22:16 | GĐ2: Chuyển VIA JSON sang YOLO-Seg | 11.621 + 2.324 file label, số ảnh và số label khớp |
| 19/11/2026 22:20 | GĐ3: Trực quan hóa annotation | Ảnh minh họa trong `results/annotations/` |
| 19/11 22:46 → 20/11 04:22 | GĐ4: Train YOLOv8n-Seg | 100 epoch, 5,6 giờ, best ở epoch 94 |
| 20/11/2026 09:31 | GĐ5: Đánh giá model | Mask mAP50 0,430, mAP50-95 0,230 |
| trước 20/11/2026 14:38 | GĐ6–9: Mức độ, nhiều ảnh, Web, test, tài liệu | Commit đầu tiên `4fcc324` lên GitHub |
| 23/11/2026 10:23 | Chỉnh ngưỡng confidence, hiển thị 2 tầng | Vùng ≥ 0,25: chắc chắn; 0,15–0,25: nghi ngờ |
| 26/11/2026 21:47–22:36 | Gán nhãn mức độ theo nhóm, chỉnh luật | Độ trùng với nhãn nhóm: 34% → 51% |
| 27/11/2026 00:49 | Phân tích lại không cần upload lại, bỏ xuất JSON/HTML, cờ "Cần kiểm tra thủ công" | Web cập nhật |
| 27/11/2026 01:43 | Train model bộ phận xe | Mask mAP50 0,691 |
| 27/11/2026 09:32 | Gán bộ phận theo loại hư hỏng, push | Commit `444e1ea` |

---

## Giai đoạn 1: Kiểm tra dataset (19/11)

**Mục tiêu:** hiểu cấu trúc VIA JSON, kiểm tra việc ghép ảnh với nhãn trước khi chuyển đổi.

**Đã làm:** viết `scripts/inspect_dataset.py`, xuất báo cáo `reports/dataset_analysis.txt` và 3 biểu đồ (`chart_class_distribution.png`, `chart_regions_per_image.png`, `chart_area_ratio.png`).

**Kết quả:**
- Train: 11.621 bản ghi, 11.621 ảnh, 30.046 polygon. Val: 2.324 bản ghi, 2.324 ảnh, 6.035 polygon.
- Mỗi region có `all_x`, `all_y` và trường **`class`** (chuỗi tiếng Việt không dấu). Có 7 class: `tray_son`, `mop_lom`, `rach`, `mat_bo_phan`, `be_den`, `thung`, `vo_kinh`.
- **Không có lớp "Non-damaged"**: mọi ảnh đều có ít nhất 1 vùng hư hỏng, nên dataset không có ảnh negative.
- **Không có nhãn mức độ (severity)** trong metadata.

**Vấn đề và cách xử lý:**
- *Tên ảnh dạng hash:* có 933 ảnh train và 175 ảnh val mang tên dạng hash. Kiểm tra cho thấy tên này **khớp chính xác** với key trong JSON (11.621/11.621 và 2.324/2.324). Không cần ghép theo thứ tự hay theo tên gần giống.
- *Polygon lỗi:* 1.064 polygon (train) và 239 polygon (val) có tọa độ âm hoặc vượt kích thước ảnh. Phần lớn chỉ lệch 1–2 pixel (trung vị 2 px). Xử lý ở GĐ2 bằng cách cắt tọa độ về trong khung ảnh.
- *JPEG bị cắt cụt:* 268 ảnh train và 54 ảnh val thiếu marker cuối file, nhưng OpenCV vẫn đọc được.

## Giai đoạn 2: Chuyển đổi annotation (19/11)

**Đã làm:** `scripts/convert_via_to_yolo.py` và `scripts/validate_dataset.py`. Tạo `dataset/data.yaml` với 7 class, đặt tên tiếng Anh theo mapping cố định: 0 Dent (`mop_lom`), 1 Scratch (`tray_son`), 2 Broken glass (`vo_kinh`), 3 Lost part (`mat_bo_phan`), 4 Punctured (`thung`), 5 Torn (`rach`), 6 Broken light (`be_den`).

**Cách làm:**
- Đọc kích thước ảnh bằng OpenCV, cắt tọa độ về trong ảnh, chuẩn hóa về khoảng 0–1, ghi mỗi ảnh một file `.txt`.
- Ảnh trong `dataset/images` là **hardlink** tới ảnh gốc, nên không tốn thêm dung lượng và không sửa ảnh gốc.
- Ảnh JPEG bị cắt cụt được ghi **bản sao mã hóa lại**, vì Ultralytics báo lỗi với các file này.
- Giữ nguyên cách chia train/val có sẵn của VehiDE.

**Kết quả:** `[train] 11621 ảnh, 11621 label: OK`, `[val] 2324 ảnh, 2324 label: OK`. Log chi tiết: `reports/conversion_log.txt`.

## Giai đoạn 3: Trực quan hóa annotation (19/11)

**Đã làm:** `scripts/visualize_annotations.py` vẽ lên ảnh gốc cả polygon từ JSON gốc lẫn polygon đọc lại từ file label YOLO, kèm tên class, để so sánh. Ảnh minh họa (34 ảnh) lưu trong `results/annotations/`.

**Kết quả:** polygon YOLO trùng với polygon gốc và khớp với vùng hư hỏng trên ảnh, xác nhận chuyển đổi đúng trước khi train.

## Giai đoạn 4: Huấn luyện YOLOv8n-Seg (19/11 22:46 → 20/11 04:22)

**Cấu hình:** `yolov8n-seg.pt` pretrained, 100 epoch, imgsz 640, batch 8, patience 20. GPU RTX 3050 Laptop 4 GB, PyTorch 2.11 + CUDA 12.8.

**Kết quả:** chạy đủ 100 epoch trong 5,6 giờ. Early stopping không kích hoạt. Epoch tốt nhất là 94. Model lưu tại `models/trained/yolov8n_seg/weights/best.pt` và `last.pt`. Log từng epoch: `results.csv`.

**Vấn đề:** trên Windows, gọi `model.train()` hoặc `model.val()` trong script phải đặt trong `if __name__ == "__main__":`, nếu không DataLoader nhiều tiến trình bị treo. Đã thêm vào `train.py` và `evaluate.py`. `train.py` có tùy chọn train tiếp (resume) và không ghi đè thư mục model cũ.

## Giai đoạn 5: Đánh giá model (20/11)

**Đã làm:** `scripts/evaluate.py` chạy `model.val()` trên 2.324 ảnh val và xuất `reports/model_evaluation.md`, biểu đồ, confusion matrix, ảnh dự đoán.

| | P | R | mAP50 | mAP50-95 |
|---|---|---|---|---|
| Box | 0,576 | 0,449 | 0,468 | 0,292 |
| Mask | 0,544 | 0,425 | **0,430** | **0,230** |

- Tốt nhất: Broken glass (Mask mAP50 0,74) và Lost part (0,64). Kém nhất: Scratch (0,23), Dent (0,24), Torn (0,26), là các vùng nhỏ, mảnh hoặc ranh giới không rõ.
- Khi đã phát hiện được vùng, model phân loại đúng loại 65–89% (đường chéo confusion matrix). Lỗi chính là **bỏ sót**, vì recall thấp hơn precision.
- Không so sánh với YOLOv8s-Seg (theo quyết định của nhóm, không train thêm).

## Giai đoạn 6: Ước lượng mức độ hư hỏng (trước 20/11)

**Vấn đề:** VehiDE không có nhãn mức độ. Không được coi loại hư hỏng là mức độ.

**Phương pháp (rule-based, `app/services/severity.py`):**
- Mỗi vùng có điểm = trọng số loại + mức diện tích (0/1/2). Mức diện tích được so với phân vị p50 và p90 của chính loại đó trong tập train.
- Điểm được quy đổi thành Nhẹ / Trung bình / Nặng. Mức của ảnh là mức cao nhất trong các vùng.
- Mọi kết quả đều kèm câu lưu ý: đây là ước lượng thử nghiệm, không phải giám định chuyên nghiệp.

**Bug đã sửa:** ban đầu diện tích tính từ `masks.xy` của Ultralytics, nhưng thuộc tính này nối tất cả mảnh rời của một mask thành một polygon, nên diện tích sai. Đã chuyển sang `retina_masks=True` và đếm pixel trên contour của từng mảnh.

Kết quả ban đầu: trùng 69,4% với mức tính từ vùng hư hỏng thật (`reports/severity_analysis.md`).

## Giai đoạn 7: Xử lý nhiều góc chụp (trước 20/11)

- Người dùng tự nhóm các ảnh thành một "trường hợp". Hệ thống **không** tự giả định các ảnh thuộc cùng một xe.
- Mỗi ảnh được phân tích riêng. Mức chung là mức cao nhất, và các loại hư hỏng được cộng dồn.
- Ghi rõ là **không** loại bỏ vùng trùng lặp giữa các góc chụp.

## Giai đoạn 8: Web demo Flask (trước 20/11)

- Trang chủ: upload nhiều ảnh, đặt tên trường hợp, chọn ngưỡng confidence, xem các trường hợp gần đây.
- Trang kết quả: ảnh gốc và ảnh vẽ mask; bảng vùng (loại, confidence, diện tích, mức độ, căn cứ); thông tin tổng hợp.
- Các ảnh lỗi hoặc không hợp lệ được báo riêng, các ảnh còn lại vẫn được xử lý.

## Giai đoạn 9: Kiểm thử và tài liệu (trước 20/11)

- `scripts/run_test_cases.py` chạy tự động 8 nhóm test case theo yêu cầu và ghi `reports/test_cases.md`.
- Viết README (cài đặt, chuẩn bị dữ liệu, train, đánh giá, chạy web) và `requirements.txt`.
- **20/11 14:38:** commit đầu tiên `4fcc324` lên GitHub, kèm `best.pt` để các thành viên dùng ngay, không cần train lại.

---

## Cải tiến sau khi hoàn thành 9 giai đoạn

### Ngưỡng confidence 2 tầng (23/11)
- **Vấn đề:** một ảnh xe tai nạn chụp từ xa bị xếp "Trung bình", vì model chỉ thấy vài vùng với confidence thấp.
- Thử nhiều ngưỡng (`scripts/tune_confidence.py`, `reports/confidence_tuning.md`). Ngưỡng 0,15 giảm bỏ sót, nhưng gây báo nhầm, ví dụ khoanh 2 người đi bộ thành "mất bộ phận".
- **Giải pháp:** hiển thị từ 0,15. Chỉ vùng ≥ 0,25 (chắc chắn) được tính vào mức chính. Vùng 0,15–0,25 vẽ nét đứt và chỉ dùng cho mức tham khảo.

### Đánh giá chủ quan và gán nhãn mức độ theo nhóm (đến 26/11)
- Làm công cụ gán nhãn chạy trên trình duyệt (`scripts/label_severity.py`), gồm phím tắt, tự lưu và tải CSV.
- **Bộ `test`:** 100 ảnh, cả 4 thành viên cùng gán, dùng để đo độ thống nhất và để kiểm tra.
- **Bộ `part1`–`part4`:** mỗi người 100 ảnh khác nhau (383 ảnh hợp lệ), dùng để học luật.
- **Bộ `wide_test`:** 18 ảnh xe tai nạn lấy từ Internet, 4 người cùng gán.
- Độ thống nhất giữa các thành viên: κ khoảng 0,35 với ảnh VehiDE và 0,56 với ảnh Internet. Nhãn mức độ vốn mang tính chủ quan.

### Chỉnh luật mức độ theo nhãn nhóm (26/11)
- `scripts/tune_severity_rules.py` dò các tham số của luật trên bộ `part` và kiểm tra trên bộ `test` (`reports/rule_tuning.md`).
- Chỉnh tay theo tiêu chí của nhóm: **Mất bộ phận = Nặng** (trọng số 3), và **quy tắc bổ sung**: ≥ 4 loại hư hỏng và có mất bộ phận thì Nặng.

| Bộ kiểm tra | Luật ban đầu | Luật hiện tại |
|---|---|---|
| `test` (100 ảnh) | 34% | **51%** (κ 0,28) |
| `wide_test` (18 ảnh) | – | **55,6%** (κ 0,32) |

- **Đã thử nhưng không dùng:**
  - Random Forest học từ nhãn: chỉ 34% trên `test`, kém luật.
  - imgsz 960: mAP giảm còn 0,382.
  - TTA: Ultralytics không áp dụng TTA cho model phân đoạn.
- **Giới hạn trên:** nếu model phát hiện hoàn hảo, luật hiện tại cũng chỉ đạt 62% trên `test`. Giới hạn chính là nhãn mức độ không thống nhất (`reports/limitations.md`, mục 2.8).

### Cải tiến Web (27/11)
- **Phân tích lại:** đổi ngưỡng confidence ngay trên trang kết quả, chạy lại trên ảnh đã lưu, không cần tạo phiên mới hay upload lại.
- Bỏ xuất báo cáo JSON/HTML, chỉ giữ bảng CSV, theo yêu cầu của nhóm.
- **"Cần kiểm tra thủ công":** liệt kê lý do cụ thể, ví dụ không có vùng chắc chắn, vùng nghi ngờ làm đổi kết luận, vùng chiếm > 50% ảnh, confidence thấp, mức Nặng, ảnh kém chất lượng, các góc chụp chênh nhau ≥ 2 mức.

### Nhận diện bộ phận xe (27/11)
- Train model thứ hai, YOLOv8n-Seg trên dataset **carparts-seg** của Ultralytics (23 lớp bộ phận). 50 epoch, best ở epoch 22, kết thúc lúc 01:43.
- **Mask mAP50 0,691, mAP50-95 0,549** trên 401 ảnh val. Tốt với kính chắn gió, capo, cản (0,93–0,98); kém với cửa sau phải, gương, đèn sau (0,38–0,46).
- Mỗi vùng hư hỏng được gán vào bộ phận chồng lấn nhiều nhất (≥ 20%). Kết quả được gộp theo bộ phận qua các góc chụp, và đánh dấu khi một bộ phận bị đánh giá chênh nhau ≥ 2 mức.
- **Vấn đề khi thử trên 38 ảnh thật:**
  - Bể đèn hay bị gán vào cản hoặc nắp cốp. Đã sửa: bể đèn chỉ gán vào đèn, vỡ kính chỉ gán vào kính hoặc gương, nếu không thì ghi "gần <bộ phận>". Mất bộ phận luôn ghi "gần <bộ phận>".
  - 26% vùng không xác định được bộ phận, chủ yếu ảnh cận cảnh.
  - Dataset không có lớp tai xe (chắn bùn). Đã ghi vào hạn chế.
- **27/11 09:32:** commit `444e1ea` lên GitHub.

---

## Trạng thái hiện tại

- Test case: **9/11 đạt, 2 đạt một phần** (TC02 vết trầy nhỏ, TC04 nhiều loại hư hỏng), không có ca nào không đạt.
- Đã có đầy đủ 10 tiêu chí hoàn thành trong CLAUDE.md.
- **Hạn chế chính** (chi tiết trong `reports/limitations.md`):
  - recall thấp với vết trầy và rách nhỏ;
  - ảnh chụp toàn xe khác với ảnh cận cảnh của VehiDE;
  - diện tích tính so với ảnh chứ không so với xe;
  - nhãn mức độ mang tính chủ quan.

## Hướng phát triển
1. Bổ sung ảnh chụp toàn xe có polygon để train lại; thử YOLOv8s-Seg hoặc imgsz lớn hơn.
2. Tính diện tích hư hỏng so với chiếc xe thay vì so với khung ảnh.
3. Lấy nhãn mức độ từ người giám định, mỗi ảnh nhiều người gán.
4. Dùng dataset bộ phận có đủ lớp (tai xe, nóc), và đối chiếu vị trí để loại vùng trùng lặp giữa các góc chụp.
