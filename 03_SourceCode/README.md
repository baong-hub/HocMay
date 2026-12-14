# Dự báo Nhu cầu Thuê Xe đạp Công cộng Đô thị – Nhóm 10

Bài tập lớn môn Học máy (608807) – Khoa CNTT, Trường Đại học Xây dựng Hà Nội.

| STT | Thành viên | MSSV | Vai trò | Công việc chính | Đóng góp |
|---|---|---|---|---|---|
| 1 | Hoàng Tuấn Hưng | 1500168 | Thành viên | EDA, làm sạch dữ liệu, biểu đồ (notebook 01); viết Chương 2 | 20% |
| 2 | Nguyễn Gia Bảo | 0002768 | Thành viên | Kỹ nghệ đặc trưng, FeatureEngineer, Pipeline / ColumnTransformer; viết mục 2.7–2.9, 3.9 | 20% |
| 3 | Bùi Ngọc Khanh | 0014968 | **Nhóm trưởng** | Điều phối, chiến lược chia dữ liệu / CV, tinh chỉnh siêu tham số; viết Chương 1, 5, tổng hợp báo cáo | 20% |
| 4 | Đỗ Tiến Lộc | 0016968 | Thành viên | Mô hình tuyến tính, kNN, cây quyết định; viết Chương 3 | 20% |
| 5 | Hoàng Đức Việt | 0028868 | Thành viên | Ensemble / Boosting, phân tích lỗi, predict.py, web demo; viết Chương 4, slide, video | 20% |

Giảng viên hướng dẫn: Thầy Đào Việt Cường – Lớp học phần 68PM2.

**Bài toán:** hồi quy – dự báo số xe đạp được thuê mỗi giờ (`Rented Bike Count`) từ thời gian, ngày lễ và thời tiết.
**Dữ liệu:** Seoul Bike Sharing Demand (UCI) – xem [data/README.md](data/README.md).

## Cấu trúc thư mục
```
03_SourceCode/
├── data/                       # Dữ liệu gốc + file mẫu cho predict.py
├── notebooks/
│   ├── 01_EDA_Preprocessing.ipynb   # Khám phá & tiền xử lý dữ liệu
│   └── 02_Modeling_Evaluation.ipynb # Huấn luyện, tuning, so sánh, phân tích lỗi
├── src/                        # Mã dùng chung (notebook + script đều import)
│   ├── config.py               # Đường dẫn, tên cột, hằng số
│   ├── data.py                 # Đọc dữ liệu, chia train/test THEO NGÀY
│   ├── features.py             # FeatureEngineer (transformer stateless)
│   ├── pipeline.py             # FeatureEngineer → ColumnTransformer → √y → mô hình
│   └── evaluate.py             # Chỉ số đánh giá, biểu đồ phần dư, lỗi theo nhóm
├── models/best_model.joblib    # Pipeline tối ưu đã huấn luyện
├── reports/figures/            # 16 hình tiếng Việt xuất từ notebook (dùng trong báo cáo, slide)
├── reports/results/            # Bảng kết quả CSV/JSON của notebook 02
├── train.py                    # Huấn luyện lại & lưu mô hình cuối
├── predict.py                  # Suy luận cho dữ liệu mới (CLI + hàm Python)
├── app.py                      # Web demo Gradio
└── requirements.txt
```

## Cài đặt
```bash
python -m venv .venv
.venv\Scripts\activate          # Windows  (Linux/macOS: source .venv/bin/activate)
pip install -r requirements.txt
```

## Chạy
```bash
# 1. Phân tích & thử nghiệm: mở 2 notebook trong thư mục notebooks/ (chạy từ trong thư mục đó)

# 2. Huấn luyện lại mô hình cuối và lưu models/best_model.joblib
#    (ghi đè mô hình có sẵn; kết quả test ≈ RMSE 173,7 so với 173,1 của mô hình trong notebook
#     vì best_params.json làm tròn learning_rate / l2_regularization của HGB đến 5 chữ số)
python train.py

# 3. Dự báo cho file CSV mới (cùng định dạng cột với dữ liệu gốc, không cần cột mục tiêu)
python predict.py --input data/sample_new_data.csv --output predictions.csv

# 4. Dự báo cho một giờ cụ thể
python predict.py --date 15/06/2018 --hour 18 --temperature 24 --humidity 55 --season Summer

# 5. Web demo
python app.py                   # mở http://127.0.0.1:7860

# 6. Kiểm tra định dạng mã nguồn theo PEP 8 (cấu hình trong setup.cfg)
pip install pycodestyle && python -m pycodestyle *.py src/*.py
```

## Triển khai web demo public (Docker + Tailscale Funnel)
Web demo chạy 24/24 tại: **https://dubao-xedap.olm-cirius.ts.net**

Cấu hình nằm trong `deploy/`:
- `Dockerfile`, `requirements-web.txt`: image `python:3.14-slim`, chỉ cài thư viện cần để suy luận và chép `src/`, `models/`, `predict.py`, `app.py`;
- `docker-compose.yml` (`name: bike-demo`, mọi service `restart: always`):
  - `web`: web demo Gradio, cổng 7860;
  - `tailscale`: máy Tailscale riêng tên `dubao-xedap`, bật Funnel theo `tailscale/serve.json`, chuyển HTTPS :443 → `http://web:7860`;
- `.env`: chứa `TS_AUTHKEY`, **không commit**; mẫu ở `.env.example`.

Vận hành (chạy trong thư mục `03_SourceCode`):
```bash
docker compose -f deploy/docker-compose.yml up -d --build    # lần đầu / cập nhật mô hình hoặc mã nguồn
docker compose -f deploy/docker-compose.yml logs -f web      # xem log web
docker compose -f deploy/docker-compose.yml stop tailscale   # tạm tắt public (web vẫn chạy nội bộ)
docker compose -f deploy/docker-compose.yml start tailscale  # bật public lại
```

## Các quyết định thiết kế chính
- **Chống rò rỉ dữ liệu:**
  - Mọi bước có học tham số (imputer, scaler, one-hot) đều nằm trong `Pipeline`, nên được fit lại trong từng fold CV.
  - Train/test và CV được **chia theo ngày** (`GroupShuffleSplit` / `GroupKFold`, groups = `date`), vì các giờ trong cùng một ngày tương quan rất mạnh với nhau.
- **Functioning Day = No:** những giờ này luôn có 0 xe, nên được loại khỏi huấn luyện; `predict.py` trả về 0 cho các giờ này.
- **Độ ẩm 0% (17 giờ, lỗi cảm biến):** khôi phục từ nhiệt độ và điểm sương bằng công thức Magnus ngay trong `FeatureEngineer` (không học tham số → không rò rỉ).
- **Biến mục tiêu lệch phải:** mô hình học trên `√y` (qua `TransformedTargetRegressor`), dự báo được cắt về ≥ 0 rồi bình phương và làm tròn. `√y` được **chọn bằng đánh giá chéo** – RMSE thấp hơn cả `log1p(y)` và không biến đổi (notebook 02, mục 4).
- **Stacking:** dùng `DayGroupKFold` (GroupKFold tự lấy nhóm từ cột `date`) vì `StackingRegressor` không truyền `groups` vào CV bên trong.
- **Mô hình lưu dạng nén** (`compress=3`, ≈ 43 MB) để nằm dưới giới hạn 100 MB/tệp của GitHub; `joblib.load` tự giải nén.

## Kết quả
Huấn luyện trên 282 ngày (6.761 giờ), kiểm thử một lần trên 71 ngày (1.704 giờ) chưa dùng. CV = GroupKFold 5 fold theo ngày.

| Mô hình (đã tinh chỉnh) | CV RMSE | RMSE test | MAE test | R² test |
|---|---:|---:|---:|---:|
| **Stacking (RF + HGB + Ridge)** | **164,2** | **173,1** | **105,1** | **0,928** |
| Gradient Boosting (HGB) | 168,2 | 177,8 | 108,4 | 0,924 |
| Rừng ngẫu nhiên | 171,5 | 181,5 | 113,2 | 0,921 |
| Cây quyết định | 230,5 | 224,3 | 144,8 | 0,879 |
| kNN | 223,8 | 233,5 | 148,6 | 0,869 |
| Ridge / Lasso | 269,4 | 291,0 | 195,3 | 0,797 |
| Ridge trên y gốc (mốc bài thực hành) | 320,3 | 312,4 | 226,4 | 0,766 |
| Dummy (luôn đoán trung bình) | 641,3 | 648,6 | 509,3 | −0,009 |

Mô hình cuối (Stacking) giảm RMSE 44,6% so với Ridge của bài thực hành. Yếu tố quan trọng nhất: giờ trong ngày và nhiệt độ.
Chi tiết: `reports/results/*.csv` và báo cáo trong `01_Report/`.
