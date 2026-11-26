# Dự báo Nhu cầu Thuê Xe đạp Công cộng Đô thị – Nhóm 10

Bài tập lớn môn Học máy (608807) – Khoa CNTT, Trường Đại học Xây dựng Hà Nội.

| Thành viên | MSSV | Vai trò |
|---|---|---|
| Hoàng Tuấn Hưng | 1500168 | TODO |
| Nguyễn Gia Bảo | 0002768 | TODO |
| Bùi Ngọc Khanh | 0014968 | TODO |
| Đỗ Tiến Lộc | 0016968 | TODO |
| Hoàng Đức Việt | 0028868 | TODO |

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
│   ├── pipeline.py             # FeatureEngineer → ColumnTransformer → log1p(y) → mô hình
│   └── evaluate.py             # Chỉ số đánh giá, biểu đồ phần dư, lỗi theo nhóm
├── models/best_model.joblib    # Pipeline tối ưu đã huấn luyện
├── reports/figures/            # Hình xuất từ notebook (chèn vào báo cáo)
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
python train.py

# 3. Dự báo cho file CSV mới (cùng định dạng cột với dữ liệu gốc, không cần cột mục tiêu)
python predict.py --input data/sample_new_data.csv --output predictions.csv

# 4. Dự báo cho một giờ cụ thể
python predict.py --date 15/06/2018 --hour 18 --temperature 24 --humidity 55 --season Summer

# 5. Web demo
python app.py                   # mở http://127.0.0.1:7860
```

## Các quyết định thiết kế chính
- **Chống rò rỉ dữ liệu:**
  - Mọi bước có học tham số (imputer, scaler, one-hot) đều nằm trong `Pipeline`, nên được fit lại trong từng fold CV.
  - Train/test và CV được **chia theo ngày** (`GroupShuffleSplit` / `GroupKFold`, groups = `date`), vì các giờ trong cùng một ngày tương quan rất mạnh với nhau.
- **Functioning Day = No:** những giờ này luôn có 0 xe, nên được loại khỏi huấn luyện; `predict.py` trả về 0 cho các giờ này.
- **Biến mục tiêu lệch phải:** mô hình học trên `log1p(y)` (qua `TransformedTargetRegressor`), sau đó kết quả dự báo được cắt về ≥ 0 và làm tròn thành số nguyên.

## Kết quả
TODO – bảng so sánh các mô hình (CV và test) sau khi hoàn thành notebook 02.
