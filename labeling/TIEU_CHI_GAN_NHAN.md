# Tiêu chí gán nhãn mức độ hư hỏng (bộ train1–train4)

Mỗi người gán **một bộ 500 ảnh** của tập train VehiDE. Các bộ không trùng ảnh với nhau và không trùng với các tập `test`, `wide_test`, `part1`–`part4`.

| Bộ | Người gán |
|---|---|
| `train1` | Đinh Ngọc Hải |
| `train2` | Phạm Việt Hoàn |
| `train3` | Nguyễn Đức Hoàng |
| `train4` | Nguyễn Mạnh Tân |

## Cách làm
1. Mở `labeling/trainN/gan_nhan.html` bằng Chrome hoặc Edge (file khoảng 50 MB, mở hơi lâu).
2. Nhập tên, xem ảnh, bấm phím **0 / 1 / 2 / 3 / S**. Mũi tên trái/phải để quay lại hoặc bỏ qua.
3. Nhãn tự lưu trong trình duyệt: tắt máy rồi mở lại vẫn còn. **Không xóa dữ liệu trình duyệt** khi chưa xong.
4. Xong thì bấm **tải CSV**, gửi file CSV về để chép vào `labeling/trainN/responses/`.

Khoảng 5–7 giây mỗi ảnh, tức 45–60 phút cho 500 ảnh. Nên chia làm 2–3 lần, mỗi lần đừng quá 30 phút vì mệt sẽ gán ẩu.

## Tiêu chí
Đánh giá theo **việc phải làm để sửa** hư hỏng thấy trong ảnh, dựa vào **vết nặng nhất** trên ảnh.

| Phím | Mức | Khi nào chọn | Ví dụ |
|---|---|---|---|
| **0** | Không hư hỏng | Không thấy hư hỏng nào | Ảnh chụp phần xe còn nguyên |
| **1** | Nhẹ | Chỉ cần đánh bóng, dặm sơn, sơn lại | Trầy xước sơn; móp nhỏ nông; rách hoặc nứt nhỏ ở mép nhựa |
| **2** | Trung bình | Phải gò, hàn, sơn lại cả mảng, hoặc thay chi tiết nhỏ | Móp rõ trên cửa hoặc capo; cản nứt lớn; đèn hoặc gương vỡ; kính nứt một phần |
| **3** | Nặng | Phải thay bộ phận lớn, hoặc xe không an toàn để chạy | Mất hoặc rơi bộ phận; cản, capo bẹp nặng; kính chắn gió vỡ nát; nhiều bộ phận hư cùng lúc ở một vùng va chạm |
| **S** | Không đánh giá được | Ảnh quá mờ, quá tối, quá cận, không nhận ra là phần nào của xe | |

## Quy ước để thống nhất
- **Không nhìn kết quả của hệ thống web** khi gán: nhãn phải là đánh giá độc lập của người.
- Phân vân giữa hai mức thì chọn **mức thấp hơn**. Chỉ chọn mức cao hơn khi thấy rõ.
- Chữ viết tay hoặc ký hiệu của giám định viên trên xe **không phải** hư hỏng.
- Không chắc thì chọn **S**, đừng đoán.
- Chỉ đánh giá phần nhìn thấy trong ảnh, không đoán phần bị che hoặc hư hỏng bên trong.
