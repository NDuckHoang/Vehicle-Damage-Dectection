# Mô tả các bộ dữ liệu

Project dùng 3 bộ dữ liệu. File nén của từng bộ nằm trên Google Drive: https://drive.google.com/drive/folders/1kl9ftlEZSyrFZILUDGuGv777Gnz-ZYZg?usp=sharing

| # | File trên Drive | Nguồn | Dung lượng | Dùng cho |
|---|---|---|---|---|
| 1 | `01_VehiDE_goc.zip` | Dataset công khai VehiDE | khoảng 2,2 GB | Huấn luyện và đánh giá model phân đoạn hư hỏng |
| 2 | `02_carparts-seg.zip` | Dataset công khai của Ultralytics | khoảng 145 MB | Huấn luyện model nhận diện bộ phận xe |
| 3 | `03_nhan_muc_do_nhom.zip` | **Nhóm tự thu thập và gán nhãn** | khoảng 2 MB | Hiệu chỉnh và đánh giá luật ước lượng mức độ |

---

## 1. VehiDE: ảnh hư hỏng xe có nhãn polygon

- **Nguồn:** dataset VehiDE (Vehicle Damage Evaluation), giữ nguyên bản gốc, không chỉnh sửa.
- **Nội dung:**

| Tập | Số ảnh | Số polygon | File annotation |
|---|---|---|---|
| Train | 11.621 | 30.046 | `0Train_via_annos.json` |
| Validation | 2.324 | 6.035 | `0Val_via_annos.json` |

- **Định dạng nhãn:** VIA JSON. Mỗi ảnh có danh sách `regions`, mỗi region gồm `all_x`, `all_y` (đỉnh polygon) và `class`.
- **7 loại hư hỏng:**

| Mã trong JSON | Tên dùng trong project |
|---|---|
| `mop_lom` | Dent |
| `tray_son` | Scratch |
| `vo_kinh` | Broken glass |
| `mat_bo_phan` | Lost part |
| `thung` | Punctured |
| `rach` | Torn |
| `be_den` | Broken light |

- **Cấu trúc sau khi giải nén:** đặt vào `D:\Dataset` như README mục 4.
  ```
  image\image\*.jpg
  validation\validation\*.jpg
  0Train_via_annos.json
  0Val_via_annos.json
  ```
- **Chuyển sang YOLOv8-Seg:** chạy `scripts/convert_via_to_yolo.py` để sinh `dataset/images`, `dataset/labels` và `dataset/data.yaml`. Dataset dạng YOLO không được upload vì sinh lại được từ bộ gốc.
- **Kết quả kiểm tra:**
  - Toàn bộ tên ảnh trong JSON khớp chính xác với file ảnh.
  - Có 1.064 polygon lỗi trong tập train, ví dụ vượt kích thước ảnh; các polygon này được cắt hoặc loại khi chuyển đổi.
  - Chi tiết trong `reports/dataset_analysis.txt`.

## 2. carparts-seg: bộ phận xe

- **Nguồn:** Ultralytics, https://docs.ultralytics.com/datasets/segment/carparts-seg/. Ultralytics tự tải dataset này khi train với `carparts-seg.yaml`.
- **Nội dung:** 3.516 ảnh train, 276 ảnh val và 401 ảnh test, có nhãn YOLO segmentation cho 23 lớp bộ phận (cản trước/sau, cửa, capo, đèn, kính, gương, bánh xe…).
- **Dùng cho:** model `models/trained/parts_yolov8n_seg` (Mask mAP50 0,691). Model này xác định vùng hư hỏng nằm trên bộ phận nào.

## 3. Nhãn mức độ hư hỏng do nhóm gán

VehiDE **không có nhãn mức độ**. Nhóm đã tự gán mức độ cho một phần ảnh VehiDE và cho 18 ảnh lấy từ Internet. Các nhãn này dùng để hiệu chỉnh và kiểm tra luật ước lượng mức độ.

- **Tiêu chí:** xem `labeling/TIEU_CHI_GAN_NHAN.md`.
  - Thang 0 = Không hư hỏng, 1 = Nhẹ, 2 = Trung bình, 3 = Nặng, S = không đánh giá được.
  - Mức được đánh giá theo việc phải làm để sửa vết nặng nhất trong ảnh.
- **Các bộ nhãn:**

| Bộ | Ảnh | Người gán | Vai trò |
|---|---|---|---|
| `test` | 100 ảnh val VehiDE | 4 người, mỗi người gán toàn bộ | Tập kiểm tra chính. Nhãn chung lấy theo đa số: `labels_test.csv` |
| `wide_test` | 18 ảnh Internet (`wide_images/`) | 4 người | Kiểm tra trên ảnh toàn cảnh, khác phân bố VehiDE: `labels_wide_test.csv` |
| `part1`–`part4` | 383 ảnh val VehiDE (không trùng `test`) | Mỗi bộ 1 người | Hiệu chỉnh tham số luật: `labels_part1_part2_part3_part4.csv` |
| `train1`–`train4` | 1.962 ảnh train VehiDE | Mỗi bộ 1 người | Rà soát lại luật và thử huấn luyện YOLOv8n-cls |

- **Cách dùng:** giải nén `03_nhan_muc_do_nhom.zip` vào thư mục gốc của project, sẽ ra `labeling/` và `subjective/`. Các script `label_severity.py`, `tune_severity_rules.py` và `train_severity_cls.py` cần thư mục này.
- **Định dạng:**
  - Mỗi thư mục có `images.json` (danh sách tên ảnh).
  - `image_dir.txt`, nếu có, chỉ thư mục chứa ảnh.
  - `responses/*.csv` gồm các cột `rater,image,label`.
  - Ảnh VehiDE không chép lại, tra theo tên file trong bộ 1.
- **Ghi chú:**
  - 18 ảnh trong `wide_images/` lấy từ Internet, chỉ dùng để kiểm thử học thuật.
  - `subjective/sample.json` là mẫu phiếu đánh giá chủ quan, dùng để so sánh kết quả hệ thống với người chấm.
  - Dataset phân loại `datasets/severity_cls` (dùng cho `scripts/train_severity_cls.py`) **không upload** vì script tự tạo lại từ bộ 1 và bộ 3.
