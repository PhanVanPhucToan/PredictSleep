# Dự đoán mức độ nợ ngủ từ thói quen dùng điện thoại buổi tối

Ứng dụng desktop viết bằng **pygame** cho phép nhập thói quen hằng ngày (dùng điện thoại trước khi ngủ, độ sáng màn hình, caffeine, vận động, nghề nghiệp...) và dự đoán người dùng đang ở mức **nợ ngủ** nào. Mô hình học máy được huấn luyện bằng **scikit-learn** trên bộ dữ liệu 8.500 người.

**Nhóm tác giả:**

- Phan Văn Phúc Toàn - 2551070056
- Huỳnh Hoàng Minh - 2551070033
- Bùi Quốc Thiên - 2551070050

## 1. Mục tiêu

- Xây dựng mô hình phân loại 4 mức độ nợ ngủ từ 10 thông tin dễ thu thập.
- Làm giao diện trực quan: người dùng kéo thanh trượt hoặc bấm chọn, kết quả cập nhật ngay.

Bốn mức dự đoán:

| Nhãn trong dữ liệu | Hiển thị trong app |
|---|---|
| Optimal Recovery | Phục hồi tối ưu |
| Mild Deficit | Thiếu hụt nhẹ |
| Moderate Debt | Nợ ngủ trung bình |
| Severe Sleep Debt | Nợ ngủ nghiêm trọng |

## 2. Dữ liệu

- Nguồn: Kaggle, [Sleep Debt & Screen Time: Late Night Phone Habits](https://www.kaggle.com/datasets/samartalwar/sleep-debt-and-screen-time-late-night-phone-habits) (tác giả samartalwar).
- Quy mô: 8.500 dòng, 18 cột, không có giá trị thiếu.
- Biến mục tiêu: `sleep_debt_category`.
- Phân bố lớp không đều: lớp "Nợ ngủ trung bình" chiếm khoảng một nửa, lớp "Nợ ngủ nghiêm trọng" chỉ khoảng 8%.

**10 đặc trưng đầu vào** (chỉ chọn thói quen mà người dùng tự biết trước khi ngủ):

| Nhóm | Đặc trưng | Khoảng giá trị trong dữ liệu |
|---|---|---|
| Số | `age` | 18 – 65 |
| Số | `bedtime_phone_minutes` | 1 – 180 phút |
| Số | `screen_brightness_pct` | 10 – 100 % |
| Số | `blue_light_filter_active` | 0 / 1 |
| Số | `caffeine_post_5pm_mg` | 0 – 250 mg |
| Số | `physical_activity_min` | 0 – 112 phút |
| Phân loại | `gender`, `occupation_type`, `chronotype`, `primary_bedtime_app` | – |

Các cột kết quả đo sau khi ngủ như `total_sleep_hours`, `sleep_latency_min`, `next_day_fatigue_score` **không** được dùng làm đầu vào, để tránh rò rỉ thông tin từ nhãn.

## 3. Mô hình

Toàn bộ nằm trong một `Pipeline` của scikit-learn:

1. `StandardScaler` cho các cột số.
2. `OneHotEncoder(drop='first')` cho các cột phân loại.
3. Bộ phân loại.

Dữ liệu chia 80% train / 20% test (`stratify`, `random_state=42`). Bốn mô hình được so sánh bằng cross-validation 5 fold, thang đo **F1 macro** (công bằng hơn accuracy vì các lớp mất cân bằng):

| Mô hình | CV F1 macro | Test accuracy | Test F1 macro |
|---|---|---|---|
| **Logistic Regression** | **0.677** | 0.731 | 0.683 |
| Logistic Regression (cân bằng lớp) | 0.653 | 0.695 | 0.676 |
| Random Forest | 0.581 | 0.711 | 0.624 |
| Gradient Boosting | 0.659 | 0.733 | 0.687 |

Mô hình tốt nhất được chọn theo **CV F1 macro** (không chọn theo tập test, để tập test còn khách quan): **Logistic Regression**, độ chính xác **73,12%** trên 1.700 mẫu test.

Kết quả theo từng lớp:

| Lớp | Precision | Recall | F1 |
|---|---|---|---|
| Mild Deficit | 0.54 | 0.54 | 0.54 |
| Moderate Debt | 0.81 | 0.86 | 0.84 |
| Optimal Recovery | 0.70 | 0.65 | 0.68 |
| Severe Sleep Debt | 0.75 | 0.62 | 0.68 |

Mô hình nhận ra tốt lớp "Nợ ngủ trung bình"; lớp "Thiếu hụt nhẹ" khó nhất vì dễ bị nhầm với lớp bên cạnh.

## 4. Giao diện (pygame)

- **Cột trái:** 5 thanh trượt (tuổi, thời gian dùng điện thoại, độ sáng, caffeine, vận động) và công tắc bộ lọc ánh sáng xanh. Khoảng giá trị khớp với dữ liệu huấn luyện.
- **Cột giữa:** nút chọn giới tính, nghề nghiệp, nhịp sinh học, ứng dụng hay dùng trước khi ngủ.
- **Cột phải:** mức nợ ngủ dự đoán, độ tin cậy, xác suất của cả 4 mức dạng thanh động và một gợi ý ngắn.
- Kết quả tự cập nhật khi đổi giá trị. Phím tắt: `R` đặt lại mặc định, `ESC` thoát.
- Nếu thiếu file model hoặc sai phiên bản thư viện, app hiện thông báo lỗi ngay trong cửa sổ.

## 5. Cấu trúc thư mục

```
.
├── README.md              # tài liệu này
├── train_model.ipynb      # huấn luyện, so sánh mô hình, lưu model
├── best_sleep_model.pkl   # pipeline đã huấn luyện (do notebook tạo ra)
├── model_meta.json        # tên model, độ chính xác, phiên bản sklearn, khoảng giá trị
├── all_charts.png         # biểu đồ phân bố lớp và ma trận nhầm lẫn
└── sleep_app.py           # ứng dụng pygame
```

## 6. Cài đặt và chạy

Cần **Python 3.12 hoặc 3.13** (Python quá mới có thể không cài được pygame và scikit-learn bằng pip).

```bash
python -m venv venv
venv\Scripts\activate          # Windows
# source venv/bin/activate     # macOS / Linux

pip install pygame pandas joblib scikit-learn==1.6.1
python sleep_app.py
```

Lưu ý: cài **đúng phiên bản scikit-learn** ghi ở trường `sklearn_version` trong `model_meta.json` (khi phát triển là 1.6.1). Lệch phiên bản có thể khiến không tải được file `.pkl`.

Muốn dùng file model ở chỗ khác: `python sleep_app.py duong_dan/model.pkl`.

Để huấn luyện lại: tải dữ liệu từ Kaggle, đổi tên thành `data.csv`, rồi chạy lần lượt các ô trong `train_model.ipynb` (viết cho Google Colab, đường dẫn `/content/`).

## 7. Hạn chế

- Độ chính xác khoảng 73%, nên kết quả chỉ mang tính **tham khảo**, không thay thế tư vấn y tế.
- Dữ liệu có tính chất khảo sát và lớp "Nợ ngủ nghiêm trọng" ít mẫu nên dự đoán lớp này kém ổn định hơn.
- Mô hình chỉ học trong khoảng giá trị của dữ liệu huấn luyện; vì vậy thanh trượt bị giới hạn trong khoảng đó.
- Phần "Gợi ý" trong app là lời khuyên chung đi kèm mỗi mức, không do mô hình sinh ra.
