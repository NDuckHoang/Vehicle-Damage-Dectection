# Hạn chế và hướng phát triển

> Bản nháp cho phần cuối báo cáo. Số liệu lấy từ `reports/model_evaluation.md`, `confidence_tuning.md`,
> `rule_tuning.md` và lệnh `scripts/label_severity.py score`. Ảnh Internet dùng để đo: `labeling/wide_images/` (18 ảnh).

## 1. Kết quả hiện tại

| Hạng mục | Kết quả |
|---|---|
| Phân đoạn hư hỏng (YOLOv8n-Seg, tập val VehiDE) | Mask mAP50 = 0,430; tốt với Broken glass (0,74), yếu với Scratch (0,23) |
| **Hệ thống làm đúng theo định nghĩa mức độ**: mức tính từ dự đoán so với mức tính từ vùng hư hỏng thật (2.324 ảnh val) | Trùng 69,4%; 13% ảnh model không phát hiện gì |
| Mức độ so với nhãn của nhóm, **ảnh VehiDE** (100 ảnh `test`, 4 người gán) | Trùng 51%, lệch ≤ 1 mức 93%, Kappa 0,28 (các thành viên với nhau: 0,35) |
| Mức độ so với nhãn của nhóm, **ảnh tai nạn từ Internet** (18 ảnh `wide_test`, 4 người gán) | Trùng 55,6%, lệch ≤ 1 mức 88,9%, Kappa 0,32 (các thành viên với nhau: 0,56) |
| Mốc so sánh: luôn đoán mức phổ biến nhất | VehiDE: "Nhẹ" trùng 63%; Internet: "Trung bình" trùng 61% (Kappa = 0 ở cả hai) |

Tỉ lệ trùng của hệ thống **vẫn thấp hơn** mốc "luôn đoán mức phổ biến nhất". Tuy vậy, mốc này có Kappa = 0 (không phân biệt được ảnh nặng và nhẹ), còn hệ thống thì có. Chính các thành viên cũng chỉ đồng ý với nhau ở mức thấp đến trung bình (Kappa 0,35–0,56). **Mức độ hư hỏng vốn mang tính chủ quan**, nên một hệ thống đạt Kappa 0,28 so với ý kiến số đông là hợp lý, nhưng chưa đủ để thay thế người giám định.

## 2. Các hạn chế chính

### 2.1. Model học trên ảnh cận cảnh, kém với ảnh chụp toàn xe
VehiDE chủ yếu là ảnh giám định chụp **cận cảnh** từng vết hư hỏng. Thử với ảnh tai nạn lấy từ Internet, chụp **toàn bộ xe**:

Ví dụ (các ảnh thử trên web demo):

| Ảnh | Lỗi của model | Hệ quả |
|---|---|---|
| Đầu xe bẹp (ảnh tai nạn đầu tiên) | Chỉ **chắc chắn** 3 vùng nhỏ (khoảng 10% ảnh); đèn vỡ, cản bung chỉ ở dạng nghi ngờ (confidence 0,16–0,21) | Ban đầu bị xếp "Trung bình". Đã thêm quy tắc chuyên gia (mục 3) |
| Đầu xe mất cản, đèn, tai xe | Nhận đúng "mất bộ phận" nhưng **tô thiếu** (13% ảnh) | Ban đầu "Trung bình"; nay "Nặng" nhờ đặt trọng số mất bộ phận = 3 |
| Hai cánh cửa bị móp (`April-5-automotive-training.webp`, nhóm chấm Nhẹ) | **Tô thừa** vùng móp lên gần hết hông xe (70% ảnh) | Bị xếp "Nặng", trong khi đúng ra có thể là Trung bình. **Luật không sửa được**, vì lỗi nằm ở model |

Mức độ được tính từ vùng mà model phát hiện, nên **model tô sai thì mức độ sai theo**. Đây là giới hạn lớn nhất của hệ thống.

### 2.2. Diện tích tính theo khung ảnh, không theo chiếc xe
Cùng một vết móp, chụp gần thì chiếm nhiều phần ảnh, chụp xa thì chiếm ít. Vì vậy mức độ **phụ thuộc khoảng cách chụp**.

### 2.3. Báo nhầm ở ngưỡng confidence thấp
Ở ngưỡng 0,15, model khoanh **hai người đi bộ** thành "mất bộ phận" trên ảnh xe buýt nguyên vẹn (`results/test_cases/TC05.jpg`). Đã xử lý bằng cách hiển thị 2 tầng: vùng < 0,25 chỉ là "nghi ngờ" và không tính vào mức độ chính (`confidence_tuning.md`). Tập val của VehiDE **không có ảnh xe nguyên vẹn**, nên không đo được tỉ lệ báo nhầm trên xe lành.

### 2.4. Nhãn mức độ là chủ quan và ít
- VehiDE **không có nhãn mức độ**. Nhãn do 4 sinh viên tự gán: 483 ảnh, trong đó 383 ảnh chỉ có 1 người gán.
- Nhóm thường chấm "Nhẹ" cho ảnh có kính vỡ hoặc đèn vỡ (24/56 và 33/51 ảnh), nên luật học được coi các loại này là nhẹ. Điều này có thể khác ý kiến của người giám định chuyên nghiệp.
- Ảnh VehiDE có **chữ giám định viên viết trên xe** (ví dụ "móp", "rách"), có thể ảnh hưởng người gán.

### 2.5. Một số tham số được đặt bằng tay
Hai điều chỉnh không học từ nhãn, mà đặt theo tiêu chí của nhóm và các ảnh thử nghiệm:
- **Mất bộ phận luôn Nặng** (trọng số 3, luật học được là 2): tập kiểm tra giảm từ 53% xuống 51%.
- **Quy tắc chuyên gia:** ≥ 4 loại hư hỏng (kể cả vùng nghi ngờ) và có mất bộ phận thì Nặng. Kích hoạt ở 8/383 ảnh `part`, 0/100 ảnh `test`.

Kiểm tra trên 18 ảnh Internet (đo **sau** khi đặt hai điều chỉnh, không chỉnh thêm theo tập này): luật có chỉnh tay đạt 55,6% / Kappa 0,32, còn luật học thuần đạt 50,0% / Kappa 0,12. Trên ảnh VehiDE, cái giá là 53% → 51%. Hai điều chỉnh **có ích cho ảnh thực tế**, nhưng 18 ảnh còn ít, và có thể có 1–2 ảnh trùng với ảnh đã dùng khi đặt điều chỉnh.

### 2.6. Nhiều góc chụp
Hệ thống cộng dồn kết quả các ảnh do người dùng nhóm lại, **không nhận biết** hai ảnh có chụp cùng một vết hư hỏng hay không.

### 2.7. Đã thử cải thiện ở bước suy luận (không train lại): không hiệu quả rõ
| Cách | Mask mAP50 (val) | Mức độ `part` (383) | Mức độ `test` (100) | Mức độ `wide_test` (18) |
|---|---|---|---|---|
| Hiện tại (imgsz 640) | 0,430 | 52,0%, κ 0,37 | 51%, κ 0,28 | 55,6%, κ 0,32 |
| imgsz 960 | 0,382 | 51,4%, κ 0,34 | 55%, κ 0,32 | 55,6%, κ 0,41 |
| TTA (lật, đổi tỉ lệ) | 0,430 | – | 51%, κ 0,28 | 55,6%, κ 0,32 |

- **TTA không có tác dụng**: Ultralytics bỏ qua TTA với model phân đoạn, nên kết quả giống hệt.
- **imgsz 960**: sửa đúng một số ảnh (cửa móp bị tô thừa, đèn pha vỡ), nhưng làm sai ảnh khác. Chênh lệch nằm trong mức dao động ngẫu nhiên, trong khi mAP giảm rõ, vì model train ở 640 nhưng chạy ở 960. **Giữ imgsz 640.**
- Kết luận: muốn vùng tô chính xác hơn phải **train lại**, ví dụ train ở imgsz 960 hoặc dùng YOLOv8s-Seg, chứ không chỉ đổi cách suy luận.

### 2.8. Giới hạn trên của bài toán mức độ
**Nếu model phát hiện hoàn hảo** (tính mức độ thẳng từ vùng hư hỏng thật do VehiDE vẽ, với luật hiện tại):

| | Model hiện tại | Model hoàn hảo | Các thành viên với nhau |
|---|---|---|---|
| `test` (100 ảnh) | 51%, κ 0,28 | 62%, κ 0,33 | κ 0,35 |
| `part` (383 ảnh) | 52%, κ 0,37 | 55%, κ 0,34 | – |

**Thay luật bằng model học từ nhãn nhóm**: thử 7 model (hồi quy logistic, cây quyết định, random forest), học trên 383 ảnh `part`, chọn bằng kiểm tra chéo 5 phần. Model tốt nhất (Random Forest) đạt κ 0,38 khi kiểm tra chéo, nhưng trên `test` chỉ đạt 34%, κ 0,23, **kém hơn luật** (51%, κ 0,28). Trên `wide_test`: 55,6%, κ 0,36 (luật: κ 0,32; 18 ảnh, chưa đủ kết luận). Vì vậy **không dùng**.

Kết luận: cải thiện model phát hiện hoặc thay luật bằng model học **chỉ tăng được rất ít**. Giới hạn chính là **nhãn mức độ không thống nhất** (κ giữa người với người khoảng 0,35) và **thông tin đầu vào hạn chế** (chỉ có loại và diện tích vùng). Muốn tiến xa hơn cần nhãn tốt hơn: tiêu chí rõ ràng, nhiều người gán mỗi ảnh, lý tưởng là người giám định.

### 2.9. Gán bộ phận xe
Model bộ phận (YOLOv8n-Seg, dataset *carparts-seg*): Mask mAP50 **0,69**, mAP50-95 0,55 trên 401 ảnh val. Nhận tốt kính chắn gió, capo, cản trước/sau (0,93–0,98), kém với cửa sau phải, gương, đèn sau (0,38–0,46). Thử trên 38 ảnh thật (18 ảnh Internet + 20 ảnh VehiDE val), 72 vùng chắc chắn (`results/parts_check/summary.md`):
- **26% vùng "Không xác định"**, chủ yếu ảnh VehiDE chụp cận cảnh: không thấy cả bộ phận nên model bộ phận không nhận ra.
- **Cụm đèn vỡ thường bị tô vào cản hoặc nắp cốp**, vì đèn đã vỡ không còn giống đèn. Đã thêm ràng buộc: bể đèn chỉ gán vào đèn, vỡ kính chỉ gán vào kính/gương, nếu không thì ghi "gần <bộ phận>"; mất bộ phận luôn ghi "gần <bộ phận>". Sau khi sửa: 15/72 vùng ghi "gần …" (ví dụ "Bể đèn → gần Cản trước" thay vì "Bể đèn → Cản trước").
- **Dataset carparts-seg không có lớp tai xe (chắn bùn), nóc xe và sườn dưới (bậc cửa)**: vết hư hỏng ở các vị trí này bị "Không xác định" hoặc gán vào bộ phận bên cạnh (ví dụ vết móp cửa gán vào cản sau khi model chỉ thấy cản sau). Muốn sửa phải có dataset bộ phận đầy đủ lớp hơn.
- Gán dựa trên chồng lấn mask trong **từng ảnh**; hợp nhất các góc chụp theo tên bộ phận **không** chứng minh là cùng một vết hư hỏng.

## 3. Hướng phát triển

| Ưu tiên | Hướng | Giải quyết hạn chế |
|---|---|---|
| 1 | Bổ sung ảnh **chụp toàn xe** có vẽ polygon để train lại; thử YOLOv8s-Seg hoặc `imgsz` lớn hơn | 2.1 (gốc của phần lớn lỗi) |
| 2 | Tính diện tích hư hỏng **so với chiếc xe**: dùng model phát hiện xe có sẵn (YOLOv8 COCO, lớp "car") | 2.2 |
| 3 | Thu thêm ảnh xe **nguyên vẹn** vào tập kiểm tra để đo tỉ lệ báo nhầm | 2.3 |
| 4 | Nhãn mức độ do **người giám định** gán, mỗi ảnh nhiều người; khi đủ dữ liệu (vài trăm đến hơn một nghìn ảnh), thay luật bằng **model phân loại mức độ** | 2.4, 2.5 |
| 5 | Đã gộp theo tên bộ phận; còn thiếu: đối chiếu vị trí để loại vùng trùng lặp thật sự, dataset bộ phận có tai xe | 2.6, 2.9 |
