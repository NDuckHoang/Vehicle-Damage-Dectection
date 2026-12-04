# Ước lượng mức độ hư hỏng phương tiện từ ảnh hiện trường

Bài tập lớn môn Xử lý ảnh. Hệ thống nhận ảnh xe tại hiện trường và:

1. **Phát hiện và phân đoạn** vùng hư hỏng (segmentation mask) bằng **YOLOv8n-Seg** fine-tune trên dataset **VehiDE**.
2. **Phân loại** 7 loại hư hỏng: Móp/lõm (Dent), Trầy sơn (Scratch), Vỡ kính (Broken glass), Mất bộ phận (Lost part), Thủng (Punctured), Rách (Torn), Bể đèn (Broken light).
3. **Ước lượng mức độ** Nhẹ / Trung bình / Nặng bằng luật (rule-based), có giải thích căn cứ.
4. **Nhận diện bộ phận xe** (cản, cửa, đèn, capo…) và **hợp nhất kết quả theo bộ phận** giữa nhiều góc chụp của cùng một trường hợp do người dùng nhóm; xuất bảng các vùng hư hỏng (CSV).
5. **Cảnh báo cần kiểm tra thủ công** kèm lý do (vùng nghi ngờ làm đổi kết luận, vùng tô quá lớn, độ tin cậy thấp, mức Nặng, ảnh kém, các góc chụp mâu thuẫn).
6. Cung cấp **Web demo** bằng Flask.

> ⚠ Mức độ hư hỏng là **ước lượng theo tiêu chí thử nghiệm**, không phải kết luận giám định chuyên nghiệp. Dataset VehiDE không có nhãn mức độ.

---

## 🚀 Dùng nhanh: chạy Web demo, KHÔNG cần train, KHÔNG cần dataset

Model đã train có sẵn trong repo (`models/trained/yolov8n_seg/weights/best.pt`, khoảng 7MB).

Cần **Python 3.12 trở lên**. Nếu nhận file zip, giải nén rồi `cd VehicleDamageProject`. Nếu lấy từ GitHub:
```powershell
git clone https://github.com/NDuckHoang/Vehicle-Damage-Dectection.git
cd Vehicle-Damage-Dectection
```
Tạo môi trường ảo:
```powershell
python -m venv .venv
```

**Cài thư viện.** Chọn **một** trong hai cách:
```powershell
# (a) Máy có GPU NVIDIA: cài theo requirements.txt (PyTorch CUDA, tải khoảng 2,5GB)
.venv\Scripts\python.exe -m pip install -r requirements.txt

# (b) Máy KHÔNG có GPU NVIDIA: cài PyTorch bản CPU (nhẹ hơn nhiều) rồi cài phần còn lại
.venv\Scripts\python.exe -m pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
.venv\Scripts\python.exe -m pip install ultralytics opencv-python numpy pandas matplotlib scikit-learn Flask
```

**Chạy Web.** Mọi lệnh phải chạy **trong thư mục repo**:
```powershell
.venv\Scripts\python.exe app\app.py
```
Mở trình duyệt tại **http://127.0.0.1:5000**, kéo thả ảnh xe rồi bấm **Phân tích**. Chạy bằng CPU thì mỗi ảnh mất khoảng 1 giây.

Chỉ khi muốn **train lại hoặc đánh giá lại** mới cần dataset VehiDE (xem các bước 4–7 bên dưới).

---

## Kết quả chính

| Hạng mục | Kết quả |
|---|---|
| Dataset | 11.621 ảnh train, 2.324 ảnh val, 36.081 polygon, 7 class; ảnh và nhãn ghép khớp 100% theo tên file |
| Model | YOLOv8n-Seg, 100 epoch, imgsz 640, batch 8, train 5,6 giờ trên RTX 3050 Laptop 4GB |
| Mask mAP50 / mAP50-95 (val) | **0,430 / 0,230** (Box: 0,468 / 0,292) |
| Class tốt nhất / kém nhất | Broken glass 0,74 / Scratch 0,23 (Mask mAP50) |
| Tốc độ suy luận | khoảng 5 ms/ảnh (GPU) |
| Mức độ so với nhãn của nhóm (18 ảnh tai nạn từ Internet) | Trùng 55,6%, lệch ≤ 1 mức 88,9%, Kappa 0,32 |
| Mức độ so với nhãn của nhóm (100 ảnh kiểm tra) | Trùng 51% (luật ban đầu 34%; luật học thuần 53%), lệch ≤ 1 mức 93%, Kappa 0,28 (các thành viên với nhau: 0,35) |
| Test case | 8/10 đạt, 2 đạt một phần, 0 không đạt |
| Ngưỡng confidence | Hiển thị 2 tầng: ≥ 0,25 chắc chắn (tính mức độ), 0,15–0,25 nghi ngờ (chỉ hiển thị); chọn theo khảo sát trên tập val |

Chi tiết xem trong thư mục [reports/](reports/) (hạn chế: [limitations.md](reports/limitations.md)). Thư mục này có trên GitHub, không kèm trong file zip nộp bài:
- [dataset_analysis.txt](reports/dataset_analysis.txt)
- [model_evaluation.md](reports/model_evaluation.md)
- [severity_analysis.md](reports/severity_analysis.md)
- [confidence_tuning.md](reports/confidence_tuning.md)
- [rule_tuning.md](reports/rule_tuning.md)
- [test_cases.md](reports/test_cases.md)

---

## Cấu trúc project

```
VehicleDamageProject/
├── dataset/                  # dữ liệu YOLO (tạo bởi convert_via_to_yolo.py)
│   ├── images/{train,val}/   #   hardlink tới ảnh gốc ở D:\Dataset (không tốn thêm dung lượng)
│   ├── labels/{train,val}/   #   file .txt YOLO-Seg
│   └── data.yaml
├── models/
│   ├── pretrained/           # yolov8n-seg.pt (tự tải)
│   └── trained/
│       ├── yolov8n_seg/          # model hư hỏng: best.pt, results.csv, biểu đồ
│       ├── parts_yolov8n_seg/    # model bộ phận xe (carparts-seg)
│       └── severity_cls_n*/      # thử nghiệm học mức độ từ ảnh (YOLOv8n-cls), không dùng trong app
├── labeling/                 # nhãn mức độ nhóm tự gán (test, wide_test, part1-4, train1-4) + TIEU_CHI_GAN_NHAN.md
├── subjective/               # mẫu phiếu và kết quả đánh giá chủ quan
├── scripts/
│   ├── inspect_dataset.py        # GĐ1: kiểm tra dataset, thống kê, biểu đồ
│   ├── convert_via_to_yolo.py    # GĐ2: VIA JSON → YOLOv8-Seg
│   ├── validate_dataset.py       # GĐ2/4: kiểm tra dataset YOLO (cả đổi ngược tọa độ)
│   ├── visualize_annotations.py  # GĐ3: vẽ polygon gốc và YOLO cạnh nhau
│   ├── train.py                  # GĐ4: fine-tune, có hỗ trợ resume
│   ├── evaluate.py               # GĐ5: chỉ số, confusion matrix, ảnh dự đoán, báo cáo
│   ├── analyze_severity.py       # GĐ6: phân tích luật ước lượng mức độ
│   ├── run_test_cases.py         # GĐ9: chạy test case, ghi kết quả thực tế
│   ├── tune_confidence.py        # khảo sát ngưỡng confidence trên tập val
│   ├── subjective_prepare.py     # tạo phiếu đánh giá chủ quan
│   ├── subjective_analyze.py     # phân tích phiếu chấm (MOS, Kappa)
│   ├── label_severity.py         # tạo phiếu gán nhãn mức độ (gan_nhan.html)
│   ├── tune_severity_rules.py    # chỉnh tham số luật mức độ theo nhãn nhóm
│   └── train_severity_cls.py     # thử nghiệm YOLOv8n-cls học mức độ, so sánh với luật
├── app/
│   ├── app.py                    # GĐ8: Flask web demo
│   ├── services/
│   │   ├── detection.py          # chạy model, tính diện tích mask, vẽ kết quả, cảnh báo chất lượng ảnh
│   │   ├── severity.py           # luật ước lượng mức độ + hiệu chỉnh ngưỡng
│   │   ├── severity_config.json  # ngưỡng p50/p90 tính từ tập train
│   │   └── report.py             # xử lý nhiều ảnh, tổng hợp, xuất báo cáo
│   ├── templates/                # base, index, result; label_form, subjective_form (phiếu gán nhãn)
│   └── static/{css,js,results}/
├── results/                  # ảnh minh họa, đánh giá, test case
├── reports/                  # các báo cáo .md/.txt, báo cáo Word/PDF, latex_report/ (Overleaf)
├── DATASETS.md               # mô tả các bộ dữ liệu và link Google Drive
├── requirements.txt
└── README.md
```

> Ghi chú: `inspect_dataset.py` đã gồm cả phần thống kê và phân tích dataset, nên không tạo thêm `analyze_dataset.py`.

---

## Hướng dẫn cài đặt và chạy (Windows)

### 1. Cài Python
- Tải Python **3.12 trở lên** (numpy trong `requirements.txt` yêu cầu tối thiểu 3.12) từ https://www.python.org/downloads/. Project đã được kiểm thử với **Python 3.14.5**.
- Khi cài, tick **"Add python.exe to PATH"**.
- Kiểm tra: `python --version`.
- Nếu có GPU NVIDIA: cập nhật driver mới, rồi kiểm tra bằng `nvidia-smi`.

### 2. Tạo virtual environment
```powershell
cd D:\Dataset\VehicleDamageProject
python -m venv .venv
```
Tất cả các lệnh bên dưới đều gọi trực tiếp `.venv\Scripts\python.exe`, nên **không cần** kích hoạt venv. Cách này cũng tránh lỗi Execution Policy của PowerShell.

### 3. Cài thư viện
```powershell
.venv\Scripts\python.exe -m pip install --upgrade pip
.venv\Scripts\python.exe -m pip install -r requirements.txt
```
`requirements.txt` cài PyTorch bản **CUDA 12.8**. Kiểm tra GPU:
```powershell
.venv\Scripts\python.exe -c "import torch; print(torch.cuda.is_available(), torch.cuda.get_device_name(0))"
```
Nếu kết quả là `False`: kiểm tra driver NVIDIA. Máy không có GPU vẫn chạy được Web demo bằng CPU (chậm hơn), nhưng **không nên train** bằng CPU.

### 4. Chuẩn bị dataset
Các bộ dữ liệu đã đóng gói trên Google Drive, mô tả từng bộ trong [DATASETS.md](DATASETS.md).

Đặt dataset VehiDE gốc tại `D:\Dataset` theo cấu trúc:
```
D:\Dataset
├── image\image\*.jpg            (11.621 ảnh train)
├── validation\validation\*.jpg  (2.324 ảnh val)
├── 0Train_via_annos.json
└── 0Val_via_annos.json
```
Nếu đặt ở chỗ khác, sửa biến `DATASET_ROOT` trong các script.

Kiểm tra dataset (khoảng 5 phút). Kết quả ghi vào `reports/dataset_analysis.txt` cùng các biểu đồ:
```powershell
.venv\Scripts\python.exe scripts\inspect_dataset.py
```

### 5. Chuyển đổi annotation
```powershell
.venv\Scripts\python.exe scripts\convert_via_to_yolo.py      # khoảng 2,5 phút; log ghi vào reports/conversion_log.txt
.venv\Scripts\python.exe scripts\validate_dataset.py         # phải in "KET QUA: HOP LE"
.venv\Scripts\python.exe scripts\visualize_annotations.py    # ảnh minh họa ghi vào results/annotations/
```
Cách xử lý dữ liệu:
- Ảnh và nhãn được ghép theo **tên file chính xác** (kể cả ảnh có tên dạng hash).
- Polygon vượt biên được clip vào khung ảnh; polygon dưới 3 điểm hoặc có diện tích bằng 0 bị bỏ qua và ghi log.
- Giữ nguyên cách chia train/val gốc. **Không sửa** file JSON và ảnh gốc.

### 6. Huấn luyện
Nên chạy trong một cửa sổ PowerShell riêng, máy cắm sạc. 100 epoch mất khoảng 5–6 giờ trên RTX 3050.
```powershell
.venv\Scripts\python.exe scripts\train.py                                    # yolov8n-seg, 100 epoch, batch 8
.venv\Scripts\python.exe scripts\train.py --epochs 1 --fraction 0.1 --name smoke_test   # chạy thử nhanh
.venv\Scripts\python.exe scripts\train.py --resume models\trained\yolov8n_seg\weights\last.pt   # train tiếp khi bị gián đoạn
.venv\Scripts\python.exe scripts\train.py --model yolov8s-seg.pt --batch 4  # thử model lớn hơn
```
- Gặp lỗi `CUDA out of memory`: giảm `--batch` xuống 4.
- Nếu tên thư mục kết quả đã tồn tại, Ultralytics tự tạo `yolov8n_seg2`, `yolov8n_seg3`… nên **không ghi đè** model cũ.
- Script **không tự chuyển sang CPU**. Muốn train bằng CPU phải chỉ định `--device cpu`.

### 7. Đánh giá
```powershell
.venv\Scripts\python.exe scripts\evaluate.py                     # đánh giá best.pt trên tập val
.venv\Scripts\python.exe app\services\severity.py --calibrate    # tính ngưỡng diện tích cho luật mức độ (đã có sẵn)
.venv\Scripts\python.exe scripts\analyze_severity.py             # phân tích luật mức độ trên tập val
.venv\Scripts\python.exe scripts\run_test_cases.py               # chạy test case
.venv\Scripts\python.exe scripts\tune_confidence.py              # khảo sát ngưỡng confidence (khoảng 10 phút)
```
Kết quả được ghi vào `results/evaluation/`, `results/severity/`, `results/test_cases/` và `reports/`.

### 8. Chạy Web demo
> ⚠ Mọi lệnh trong README phải chạy **từ thư mục project** (`D:\Dataset\VehicleDamageProject`). Nếu đứng ở `D:\Dataset`, PowerShell sẽ báo lỗi *"The module '.venv' could not be loaded"*.

```powershell
cd D:\Dataset\VehicleDamageProject
.venv\Scripts\python.exe app\app.py
```
Mở trình duyệt tại **http://127.0.0.1:5000**, kéo thả một hoặc nhiều ảnh của cùng một trường hợp rồi bấm **Phân tích**. Trang kết quả có nút tải bảng các vùng hư hỏng (CSV), và có thanh trượt **ngưỡng confidence + nút "Phân tích lại"** để chạy lại ngay trên ảnh đã tải lên (không cần tạo phiên mới hay upload lại). Mỗi trường hợp được lưu tại `app/static/results/<mã>/`.

- Cổng 5000 đang bị chiếm (ví dụ đã có một server khác chạy): thêm `--port 5001`.
- Cho máy khác cùng mạng Wi-Fi/LAN truy cập: thêm `--host 0.0.0.0`, rồi mở `http://<IP-máy-bạn>:5000`.
- **Sau khi sửa code phải tắt server cũ (Ctrl+C) rồi chạy lại**, nếu không trình duyệt vẫn dùng phiên bản cũ.

Có thể xử lý từ dòng lệnh mà không cần web:
```powershell
# Thay bằng đường dẫn ảnh thật, ví dụ 2 ảnh trong tập val:
.venv\Scripts\python.exe -m app.services.report dataset\images\val\21012020_104903image172712.jpg dataset\images\val\02012020_141718image85820.jpg --name "Xe ABC"
```

### 9. Đánh giá chủ quan (người chấm)
Mức độ hư hỏng không có nhãn thật, nên hệ thống được đánh giá thêm bằng **ý kiến của người chấm**:
```powershell
.venv\Scripts\python.exe scripts\subjective_prepare.py   # chọn 10 ảnh val, tạo subjective\phieu_danh_gia.html
```
1. Gửi file `subjective\phieu_danh_gia.html` (khoảng 3,4MB) cho từng người chấm. Họ mở bằng Chrome hoặc Edge, chấm 10 ảnh rồi bấm **Tải file kết quả (CSV)**.
2. Nhận các file `danh_gia_<tên>.csv` và chép vào `subjective\responses\`.
3. Phân tích:
```powershell
.venv\Scripts\python.exe scripts\subjective_analyze.py   # tạo reports\subjective_evaluation.md
```
Các chỉ số được tính: MOS chất lượng phát hiện (1–5); tỉ lệ đồng ý giữa hệ thống và người chấm về mức độ, kèm Cohen's Kappa có trọng số; Fleiss' Kappa giữa các người chấm.

> Không chạy lại `subjective_prepare.py` sau khi đã gửi phiếu. Script sẽ từ chối ghi đè `sample.json`, để danh sách ảnh luôn khớp với phiếu đã gửi.

---

## Phương pháp ước lượng mức độ (tóm tắt)

**Định nghĩa mức độ** (tiêu chí rút ra từ cách nhóm thực sự gán nhãn; hệ thống thực hiện đúng bảng này):

| Mức | Tiêu chí |
|---|---|
| Nhẹ | Trầy, rách, thủng, đèn vỡ (trừ khi vùng hư hỏng lớn); móp nhỏ; kính vỡ chiếm tới khoảng một nửa khung ảnh |
| Trung bình | Móp vừa; kính vỡ lớn hơn (kính vỡ tối đa là Trung bình); trầy, rách, thủng, đèn vỡ trên diện tích lớn |
| Nặng | Mất bộ phận; móp trên diện tích lớn; ≥ 4 loại hư hỏng cùng lúc và có mất bộ phận |

"Nhỏ, vừa, lớn" là so với phân vị diện tích của chính loại hư hỏng đó trong tập train (chi tiết bên dưới).

Tham số luật được **chỉnh theo nhãn mức độ do nhóm tự gán** (483 ảnh val), lưu ở khóa `rules` trong `app/services/severity_config.json`. Chi tiết trong [rule_tuning.md](reports/rule_tuning.md). Khi chỉnh lại trên 2.345 nhãn (`part1`–`part4` và `train1`–`train4`), bộ tham số tốt nhất **không đổi**, nghĩa là luật ổn định. Xem [rule_tuning_v2.md](reports/rule_tuning_v2.md).

1. **Từng vùng:** `điểm = trọng số loại + bậc diện tích`.
   - Trọng số loại (học từ nhãn nhóm): Dent, Broken glass = 1; Scratch, Torn, Punctured, Broken light = 0. **Lost part = 3** (chỉnh tay theo tiêu chí "thay bộ phận lớn là Nặng"; giá trị học được là 2).
   - Bậc diện tích: so tỉ lệ diện tích mask/ảnh với **2 × p50** và **2 × p90** của chính class đó trong tập train. Kết quả là 0 (nhỏ), 1 (vừa) hoặc 2 (lớn).
   - Điểm ≤ 1 là Nhẹ, bằng 2 là Trung bình, ≥ 3 là Nặng.
2. **Từng ảnh:** lấy mức cao nhất trong các vùng (luật cũ có thêm bước tăng 1 mức khi hư hỏng lan rộng; bộ tham số tốt nhất tìm được không dùng bước này).
   - **Quy tắc bổ sung** (đặt bằng tay, không học từ nhãn): ảnh có **≥ 4 loại hư hỏng khác nhau (tính cả vùng nghi ngờ) và có mất bộ phận** thì xếp **Nặng**. Quy tắc này dành cho ảnh chụp toàn xe bị đâm nặng mà model chỉ chắc chắn được vài vùng nhỏ. Trên nhãn của nhóm, quy tắc kích hoạt ở 8/383 ảnh `part` (độ trùng giảm 0,6 điểm) và 0/100 ảnh `test`. Tắt bằng cách xóa khóa `rules.expert_heavy` trong `severity_config.json`.
3. **Nhiều ảnh:** lấy mức cao nhất trong các ảnh. Số vùng được cộng dồn, **không** loại bỏ trùng lặp giữa các góc chụp.
4. **Hai tầng độ tin cậy:** chỉ các vùng có confidence ≥ 0,25 (**chắc chắn**) được dùng để tính mức độ chính. Vùng 0,15–0,25 (**nghi ngờ**) được vẽ nét đứt, kèm mức tham khảo "nếu tính cả vùng nghi ngờ". Cách này giảm bỏ sót (ví dụ ảnh chụp toàn xe từ xa) mà không xếp mức hư hỏng cho xe nguyên vẹn do báo nhầm. Xem [confidence_tuning.md](reports/confidence_tuning.md).
5. **Theo bộ phận xe:** model thứ hai (YOLOv8n-Seg train trên dataset *carparts-seg* của Ultralytics, 23 bộ phận) tìm các bộ phận trong ảnh. Mỗi vùng hư hỏng được gán vào bộ phận chồng lấn nhiều nhất (≥ 20% diện tích vùng, nếu không thì "Không xác định"). Ràng buộc theo loại: **bể đèn** chỉ gán vào bộ phận đèn, **vỡ kính** chỉ gán vào kính hoặc gương; nếu vùng không nằm trên bộ phận đúng loại thì ghi vị trí "gần <bộ phận>". **Mất bộ phận** luôn ghi "gần <bộ phận>", vì bộ phận đó đã mất. Các vùng chắc chắn được gộp theo bộ phận qua mọi góc chụp; bộ phận bị đánh giá chênh nhau ≥ 2 mức giữa các ảnh sẽ được đánh dấu cần kiểm tra. Train lại model bộ phận: `.venv\Scripts\python.exe scripts\train.py --data carparts-seg.yaml --epochs 50 --name parts_yolov8n_seg`.
6. **Cần kiểm tra thủ công:** mỗi ảnh và cả trường hợp có danh sách lý do cụ thể (xem `review_reasons` trong `app/services/detection.py`).

## Hạn chế
- Recall còn thấp với vết trầy, rách nhỏ (Mask mAP50 của Scratch là 0,23). Ở ngưỡng chắc chắn 0,25, mô hình bỏ sót khoảng 13% ảnh val (còn 4,6% nếu tính cả vùng nghi ngờ).
- Ảnh **chụp toàn bộ xe từ xa** (khác với ảnh cận cảnh của VehiDE) thường có confidence thấp và diện tích hư hỏng nhỏ so với khung ảnh, nên mức chính dễ bị đánh giá thấp. Khi đó nên xem thêm mức tham khảo của vùng nghi ngờ.
- Mức độ dựa trên tỉ lệ diện tích trong ảnh, nên phụ thuộc khoảng cách chụp. Trọng số theo loại hư hỏng chưa được chuyên gia kiểm chứng.
- Hệ thống không nhận biết hai ảnh có cùng chụp một vết hư hỏng hay không.
- Đã thử cho YOLOv8n-cls học mức độ trực tiếp từ ảnh, với 500, 1.000 và 1.962 nhãn của nhóm. Model không ổn định hơn luật: thêm nhãn không giúp tăng độ chính xác, và model dần nghiêng về đoán "Nhẹ". Vì vậy app vẫn dùng luật. Xem [severity_cls.md](reports/severity_cls.md).
- Hướng cải thiện: dùng YOLOv8s-Seg, tăng `imgsz`, thu thập nhãn mức độ từ chuyên gia để học có giám sát (ordinal classification).
