# Báo cáo Day 19 · Active learning

Giữ các đề mục và điền nội dung vào từng chỗ trống. Nếu chưa có dữ liệu, điền `N/A` và lý do. Giữ thông tin cá nhân ngoài báo cáo.

## 1. Dữ liệu

- **Weight khởi tạo** `yolo26n.pt` (cấu hình cố định cho các vòng so sánh: 50 epoch, `imgsz=640`, `batch=8`, `freeze=23`, optimizer `AdamW`, `lr0=0.001`).
- **Số ảnh test và số box theo từng lớp** (`car`, `truck`, `pedestrian`) 30 ảnh (gồm 3 đoạn ghi `R04`, `R05`, `R06`, mỗi đoạn 10 ảnh), tổng cộng 97 box: `car`: 78, `truck`: 10, `pedestrian`: 9.
- **Cách tôi chọn 20 ảnh vòng 0 và lý do** Dùng `tools/al.py init` để chọn rải đều trên 7 đoạn ghi (`R01`, `R02`, `R03`, `R07`, `R08`, `R09` mỗi đoạn 3 ảnh, `R10` 2 ảnh), các ảnh cùng đoạn cách nhau ít nhất 3 giây. Mục đích là phủ nhiều kiểu ánh sáng và giao thông, tránh ảnh gần như trùng nhau. Kết quả: 42 box (29 `car`, 6 `truck`, 7 `pedestrian`).
- **Quy ước tôi tự thêm khi gán nhãn** (kèm ID ảnh nếu có) Làm theo [docs/GUIDELINE.md](docs/GUIDELINE.md), thêm vài quy ước:
  - Bỏ qua vật bị che gần hết hoặc xe đỗ xa, chồng lấp trong bóng tối ở mép ảnh mà không chắc lớp (ví dụ mép trái `d19_129.jpg`).
  - Bán tải có thùng/khung cao hơn cabin → `truck`; bán tải thùng thấp thường → `car`.

## 2. Kết quả từng phase

Dán bảng từ `results/summary.md` sau khi chạy `python3 tools/al.py summary`.

**AP50** đo chất lượng phát hiện của từng lớp ở ngưỡng [IoU](docs/GUIDELINE.md#2-cách-vẽ-box) 0,50. **mAP50** là trung bình AP50 của các lớp có nhãn trong bộ test. Dấu `–` nghĩa là chỉ số chưa xác định, chẳng hạn AP50 của một lớp không có nhãn test.

| Model | Ảnh train | mAP50 | Precision | Recall | F1 | AP50 car | AP50 truck | AP50 pedestrian |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| baseline | 0 | 0.620 | 0.786 | 0.794 | 0.790 | 0.878 | 0.354 | 0.628 |
| round0 | 20 | 0.613 | 0.862 | 0.773 | 0.815 | 0.884 | 0.443 | 0.513 |
| round1 | 35 | 0.671 | 0.821 | 0.804 | 0.812 | 0.907 | 0.630 | 0.477 |
| round2 | 50 | 0.669 | 0.825 | 0.825 | 0.825 | 0.932 | 0.441 | 0.633 |

## 3. Từng vòng active learning

Dùng số ảnh trong `selections/roundN.txt` làm mẫu số. Lấy số box từ `labels/roundN.edits.json`. Nếu còn ảnh chưa duyệt, ghi lý do.

| Vòng | Số ảnh đã duyệt / số ảnh được chọn | Số box giữ / chỉnh / đổi lớp / thêm / xóa | ID ảnh bất định tiêu biểu và vì sao model phân vân |
|---|---:|---|---|
| round1 | 15 / 15 | 62 / 2 / 1 / 9 / 7 | `d19_129.jpg` (`uncertainty = 0.9541`, 7 box ở ngưỡng 0,05): ảnh ngược sáng, dãy xe đỗ bên trái chìm trong bóng râm. Model lúng túng với xe bị cắt ở mép trái (gợi ý sai 1 `truck`, đã xóa) và các xe đỗ sát nhau trong vùng tối. |
| round2 | 15 / 15 | 25 / 3 / 3 / 5 / 6 | `d19_238.jpg` (`uncertainty = 0.7419`, 10 box ở ngưỡng 0,05): ngã tư đông, một người đi bộ đứng sát cột đèn bên phải, lẫn vào dãy xe phía sau. Model bỏ sót người này và vẽ nhiều box `car` chồng nhau, lệch biên quanh cột đèn. |

Nếu đã hoàn thành vòng 3, thêm một dòng vào bảng.

## 4. Phân tích

- **So sánh model sau train với baseline COCO** (dùng AP50 theo từng lớp nếu có) Baseline đạt `mAP50 = 0.620`, `F1 = 0.790`. Sau vòng 0, mAP50 hơi giảm còn `0.613` vì mới có 20 ảnh train (`pedestrian` tụt từ `0.628` xuống `0.513`). Từ `round1` trở đi model vượt baseline rõ; `round2` đạt `mAP50 = 0.669` (+0.049) và `F1 = 0.825` (+0.035). Theo lớp, từ baseline đến `round2`:
  - `car`: `0.878` → `0.932` (+0.054), tăng đều.
  - `truck`: `0.354` → `0.441` (+0.087), từng lên `0.630` ở `round1`.
  - `pedestrian`: `0.628` → `0.633` (+0.005), sau khi tụt xuống `0.477` ở `round1`.
- **Lớp nào cải thiện nhiều nhất, lớp nào kém nhất và vì sao?** `truck` tăng nhiều nhất (+0.087, có lúc +0.276 ở `round1`). `car` tăng ổn định nhất (+0.054 qua cả 3 vòng) vì chiếm tới 77% box train (117/152). Dù vậy, `truck` vẫn là lớp yếu nhất ở `round2` (`AP50 = 0.441`, `TP = 5`, `FP = 6`, `FN = 5`). Lý do: chỉ có 20 box train, dễ nhầm với xe buýt/rơ-moóc (guideline bỏ qua) hoặc bán tải, và test chỉ có 10 box nên lệch 1–2 dự đoán là AP50 dao động mạnh. `pedestrian` giảm ở `round0`–`round1` vì chỉ có 9 box train, rồi hồi lại `0.633` khi `round2` thêm 6 box.
- **Lỗi theo ID ảnh** (một ví dụ bỏ sót và một ví dụ nhận nhầm nếu có, kèm giả thuyết cho từng lỗi)
  - *Bỏ sót (FN):* `d19_042.jpg` — bỏ sót 1 `pedestrian` (GT `[368, 133, 381, 166]`) đứng dưới tán cây tối, cạnh biển báo bên phải. *Giả thuyết:* người mặc đồ tối, gần như hòa vào bóng cây; tập train lại chỉ có 15 box `pedestrian`, quá ít để học người đi bộ ở chỗ thiếu sáng.
  - *Nhận nhầm (FP):* `d19_084.jpg` — nhận nhầm 2 xe buýt/shuttle thành `truck` (`conf = 0.63` tại `[245, 69, 424, 187]`, `conf = 0.61` tại `[1, 55, 108, 209]`). *Giả thuyết:* guideline không gán nhãn xe buýt, nhưng xe buýt trông như khối hộp lớn, rất giống xe tải thùng kín; 50 ảnh train có quá ít ảnh chứa xe buýt để model học cách bỏ qua.
- **Ảnh model chọn khác gì so với ảnh tôi tự chọn ở vòng 0?** Vòng 0 tôi chọn rải đều 7 đoạn ghi, ảnh khá thưa (42 box / 20 ảnh ≈ 2,1 box/ảnh). Model thì dồn vào các đoạn khó hơn (`R07`, `R08`, `R03`, `R01`) và ảnh đông xe (vòng 1: 74 box / 15 ảnh ≈ 4,9 box/ảnh): ngược sáng, bóng râm, xe đỗ chồng nhau, người đi bộ gần cột đèn, xe lưng chừng giữa `car` và `truck`.

Tìm dự đoán theo ID trong `results/roundN/test_predictions.csv`. Trong `preview.jpg`, box xanh là nhãn test và box đỏ là dự đoán. CSV và preview chỉ hiện dự đoán có độ tin cậy từ 0,25. AP50 còn tính dự đoán dưới ngưỡng này.

Nếu `fn = 0` (bỏ sót) hoặc `fp = 0` (nhận nhầm) trong `metrics.json`, ghi `N/A` cho loại lỗi tương ứng, ví dụ `N/A (FP = 0)`.

## 5. Giới hạn

- **Bộ test 30 ảnh từ ba đoạn ghi giới hạn cách tôi diễn giải kết quả như thế nào?** Test chỉ có 10 box `truck` và 9 box `pedestrian`, nên AP50 rất nhạy: lệch 1–2 box là AP50 `truck` rơi từ `0.630` xuống `0.441`. Ba đoạn `R04`, `R05`, `R06` cũng chỉ phủ một phần nhỏ điều kiện ánh sáng, thời tiết, mật độ xe và góc nhìn. Vì vậy tôi chỉ xem kết quả là xu hướng, chưa đủ để kết luận model chạy tốt ngoài thực tế.
- **Tôi dừng ở vòng nào, vì sao và sẽ làm gì nếu có thêm hai giờ?** Dừng ở `round2`: đã xong 2 vòng bắt buộc (50 ảnh train, `mAP50 = 0.669`, `F1 = 0.825`) và kết quả đã ổn định so với `round1`. Nếu có thêm 2 giờ, tôi sẽ:
  - Chạy `round3` với `selections/round3.txt` đã sinh sẵn.
  - Rà lại nhãn `car`/`truck` cho nhất quán, nhất là pickup và van.
  - Thêm ảnh có xe buýt, rơ-moóc để giảm FP `truck`.
  - Thêm ảnh người đi bộ ở xa hoặc trong bóng râm để tăng recall `pedestrian`.
