# Báo cáo Day 16 · Buổi 1 Track 4

**Mã số:** `2A202603904`   **Seed (in từ `set_student`):** `362202664` (phiên `351b05ab`)

## 0. Kết quả
Accuracy val của bản nộp **91.40%** (macro-F1 **89.19%**) · Số lần chạy trong `runs.csv`: **24** (gồm bản `final`).

## 1. Vì sao bản khởi điểm (thí nghiệm A) học kém?
- **Loss bước 0:** bằng `3.76`, khớp với $\ln 43 = 3.76$. Điều này chứng tỏ trọng số khởi tạo cân bằng, hàm loss và việc đọc nhãn hoạt động đúng — **loại trừ** nguyên nhân lỗi code khởi tạo hay sai lệch nhãn/logit.
- **Overfit 1 batch (16 ảnh, 200 bước):** cấu hình A (`normalize=False`) chỉ giảm loss từ `3.7434` xuống `1.8096` (không học thuộc nổi 16 ảnh); khi bật `normalize=True` thì loss tụt nhanh từ `3.8155` xuống `0.0172`. Điều này **loại trừ** lỗi code huấn luyện hay thiếu dung lượng mạng, chỉ ra nguyên nhân nằm ở **thang đo đầu vào**.
- **Thống kê đặc trưng (`feature_stats`):** HOG (1764 cột) có mean `0.019…0.318`, std `0.047…0.205`; lưới màu (48 cột) có mean `0.267…0.390`, std `0.186…0.275`. Các đặc trưng đều lệch dương và chênh lệch phương sai giữa các cột, làm bề mặt loss bị méo khiến SGD cập nhật chậm.
- **So sánh trước/sau:** A (`normalize=False`) chỉ đạt `train 51.7% · val 45.2%`; B (`normalize=True`) tăng vọt lên `train 97.7% · val 89.56%` (`+44.4` điểm % trên `val`).

## 2. Bảng thí nghiệm (mỗi lần chỉ đổi một thứ)
| Mã | Lượt tham chiếu | Tham số thay đổi | Dự đoán val (%) | Kết quả val (%) | Hiện tượng | Vì sao |
|---|---|---|---:|---:|---|---|
| **A** | Khởi điểm | — | 50.0 | 45.17 | Underfit | Chưa chuẩn hoá đầu vào, SGD không momentum học chậm trong 10 epoch |
| **B** | A | `normalize=True` | 60.0 | 89.56 | Ổn | Chuẩn hoá train về mean 0, std 1 giúp SGD hội tụ nhanh hơn hẳn |
| **C** | B | `momentum=0.9` | 92.0 | 91.40 | Ổn | Momentum tích luỹ quán tính, đường loss mượt và hội tụ sâu hơn |
| **D** | C | `lr=1e-5` | 50.0 | 14.37 | Underfit | Learning rate quá nhỏ, trọng số hầu như chưa kịp cập nhật |
| **D** | C | `lr=1e-4` | 93.0 | 52.84 | Underfit | Learning rate nhỏ, đường cong còn đang đi lên sau 10 epoch |
| **D** | C | `lr=1e-3` | 93.0 | 89.59 | Ổn | Học ổn định nhưng chậm hơn mốc `lr=0.01` |
| **D** | C | `lr=0.1` | 93.0 | 83.44 | Mất ổn định / Overfit | Bước quá lớn làm `val_loss` vọt từ `0.70` lên `7.15` |
| **D** | C | `lr=0.5` | 75.0 | 15.89 | Phân kỳ & Gradient nổ | Loss thành `Infinity`, `grad_max = 3.27e+18` |
| **E** | C | `optimizer="adam"` (`lr=0.01`) | 92.0 | 87.52 | Overfit / Quá đà | `lr=0.01` quá lớn đối với Adam, `val_loss` tăng lên `10.40` |
| **E-lr** | E | `lr=1e-3` (giữ `adam`) | 93.0 | 91.65 | Ổn | Mức `lr` phù hợp cho Adam, `val_loss` ổn định ở `0.308` |
| **F** | C | `batch_size=32` | 92.0 | 91.45 | Ổn | Nhiều bước cập nhật hơn mỗi epoch, chạy chậm hơn (~12s) |
| **F-lr** | F | `lr=0.003` (giữ `bs=32`) | 93.0 | 91.32 | Ổn | `val_loss` thấp hơn chút (`0.286`), accuracy tương đương |
| **G** | C | `hidden=(512, 256)` | 91.7 | 91.27 | Ổn | Mạng rộng/sâu hơn đạt `train 100%` sớm từ epoch 5 |
| **H** | G | `epochs=30` | 70.0 | 91.40 | Overfit | `val_loss` chạm đáy ở epoch 5 (`0.314`) rồi tăng lại lên `0.346` |
| **M** | C | `hidden=(256,)*6, act="relu"` | 92.0 | 81.03 | Overfit | Mạng sâu 6 lớp học chậm hơn và chênh train–val `+17.8` điểm |
| **M** | M (relu) | `activation="tanh"` | 92.0 | 86.25 | Ổn / Overfit nhẹ | `tanh'(0)=1` truyền gradient qua 6 lớp tốt hơn ReLU trong 10 epoch |
| **M** | M (relu) | `activation="sigmoid"` | 92.0 | 4.65 | Gradient biến mất | Tích đạo hàm $\le 0.25^6$ làm `L1=4e-5` so với `L7=0.549`, không học nổi |
| **I** | C | `dropout=0.2` | 91.3 | **91.96** | Ổn | Giảm học vẹt, `val_loss` hạ xuống `0.2725` (tốt nhất) |
| **J** | C | `weight_decay=1e-4` | 92.0 | 91.42 | Ổn | Phạt trọng số lớn giúp `val` nhỉnh nhẹ so với C |
| **K** | C | `scheduler="cosine"` | 92.0 | 91.37 | Ổn | Giảm `lr` mượt ở cuối, kết quả tương đương C ở 10 epoch |
| **L** | C | `input_noise=0.05` | 91.0 | 91.42 | Ổn | Thêm nhiễu nhỏ vào đầu vào, giữ ổn định ngang C |
| **X** | C | `weight_decay=1e-4` | 92.0 | 91.42 | Ổn | Thử nghiệm tự do kiểm chứng lại mức `1e-4` |
| **final** | C | Cấu hình nộp (`seed_offset=0`) | 92.0 | 91.40 | Ổn | Tái lập từ cấu hình C, đạt > 90% để lưu bài nộp |

### 2b. Ba hình đã chọn để trình chiếu
1. **Underfit — Thí nghiệm `A` (`train 51.7% · val 45.2%`):** Đường loss và accuracy còn đang đi xuống chưa chạm đáy vì đặc trưng đầu vào chưa chuẩn hoá khiến SGD học quá chậm trong 10 epoch → sửa bằng `normalize=True` (thí nghiệm B).
2. **Phân kỳ & gradient nổ — Thí nghiệm `D (lr=0.5)` (`val 15.89%`, `grad_max = 3.27e+18`):** Learning rate quá lớn cộng thêm `momentum=0.9` làm bước nhảy vượt quá đáy loss, loss thành `Infinity` → sửa bằng cách giảm `lr` xuống vùng `0.01`.
3. **Gradient biến mất — Thí nghiệm `M (sigmoid, 6 lớp)` (`val 4.65%`):** Biểu đồ `L.viz.gradients` phân tầng rõ rệt (`L7 = 0.549` tụt dần xuống `L1 = 4e-5`) vì đạo hàm sigmoid $\le 0.25$ nhân qua 6 tầng → sửa bằng dùng `relu`/`tanh`, khởi tạo He/Xavier hoặc skip connection.

## 3. Cấu hình cuối
- **Thành phần cấu hình nộp (`submission/config.json`):** `hidden=[128]`, `activation="relu"`, `optimizer="sgd"`, `lr=0.01`, `momentum=0.9`, `batch_size=128`, `epochs=10`, `normalize=True`, `dropout=0.0`, `weight_decay=0.0`, đạt `val = 91.40%` (macro-F1 `89.19%`).
- **Phân tích theo lớp:** Lớp yếu nhất là **lớp 37 (`Go straight or left`)** (`precision = 1.00`, `recall = 0.30`, `F1 = 0.46`), do đây là lớp hiếm (ít dữ liệu train) và có hình dạng mũi tên trắng trên nền xanh dễ nhầm với các biển chỉ hướng khác; biển **STOP (lớp 14)** đạt `precision = 1.00`, `recall = 0.99`.
- **3 lần chạy tốt nhất:** `I` (`91.96%`), `E-lr` (`91.65%`), `F` (`91.45%`).
- **3 lần chạy tệ nhất:** `M (sigmoid)` (`4.65%`), `D (lr=1e-5)` (`14.37%`), `D (lr=0.5)` (`15.89%`, phân kỳ).

## 4. Điều tôi KHÔNG chắc
- **Nhiễu theo seed:** Đã kiểm tra ô *Xổ số seed* trên cấu hình `CC` (3 seed `0, 1, 2`), các cấu hình chênh nhau dưới ~`0.3–0.5` điểm % có thể chỉ do ngẫu nhiên của seed khởi tạo.
- **Giới hạn của `val`:** Tập `val` chỉ có `3 870` ảnh và một số lớp hiếm (như lớp 37) có rất ít mẫu nên `recall`/`F1` của từng lớp lẻ có thể biến động mạnh trên tập `test`.
- **Điều chưa thử:** Chưa chạy `final` với cấu hình `I` (`dropout=0.2`, đạt `91.96%` val) hoặc kết hợp `dropout=0.2` với `adam (lr=1e-3)` và `scheduler="cosine"`.

## 5. Nếu có thêm 30 phút, tôi sẽ thử gì và dự đoán kết quả
Tôi sẽ lấy cấu hình **I (`dropout=0.2`, `val = 91.96%`)** làm mốc, thử kết hợp thêm `scheduler="cosine"` và tăng nhẹ `epochs=15` (mỗi lần đổi 1 tham số), dự đoán `val` có thể đạt khoảng **92.2%–92.5%** nhờ mô hình vừa giảm overfit bằng dropout vừa hội tụ mịn hơn ở các epoch cuối.

