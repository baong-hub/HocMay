# Kịch bản video demo (≈ 3 phút) – Nhóm 10

Video sẽ lưu tại `04_Video_Demo/Video_Demo_Nhom10.mp4`. Nếu tệp lớn hơn 100 MB (giới hạn của GitHub), hãy tải video lên Google Drive hoặc YouTube (chế độ không công khai) và ghi đường link vào cuối tệp này.

**Chuẩn bị trước khi quay:**
- mở terminal tại `03_SourceCode/`;
- đã chạy `pip install -r requirements.txt`;
- phóng to cỡ chữ terminal;
- dùng phần mềm quay màn hình có thu tiếng: OBS, Xbox Game Bar (Win + G) hoặc PowerPoint → Insert → Screen Recording.

| Thời gian | Màn hình | Lời thoại (gợi ý) |
|---|---|---|
| 0:00 – 0:20 | Slide 1 | "Nhóm 10 lớp 68PM2 trình bày đề tài *Dự báo nhu cầu thuê xe đạp công cộng đô thị* trên dữ liệu Seoul Bike Sharing: dự báo số xe được thuê mỗi giờ từ thời gian và thời tiết." |
| 0:20 – 0:45 | Cấu trúc thư mục `03_SourceCode` trong VS Code | "Mã nguồn gồm 2 notebook, thư mục `src/` chứa FeatureEngineer và Pipeline dùng chung, tệp mô hình `models/best_model.joblib`, `predict.py` và web demo `app.py`." |
| 0:45 – 1:10 | Notebook 02: sơ đồ Pipeline, bảng kết quả test | "Toàn bộ tiền xử lý nằm trong Pipeline, CV chia theo ngày để tránh rò rỉ. Mô hình Stacking đạt RMSE 173 xe/giờ, R² 0,928 trên 71 ngày kiểm thử." |
| 1:10 – 1:40 | Terminal: `python predict.py --input data/sample_new_data.csv --output predictions.csv`, mở `predictions.csv` | "predict.py nạp mô hình .joblib và dự báo trực tiếp từ dữ liệu thô, không cần tiền xử lý thủ công." |
| 1:40 – 2:00 | Terminal: `python predict.py --date 15/06/2018 --hour 18 --temperature 24 --humidity 55 --season Summer` | "Dự báo cho một giờ cụ thể: 18h một ngày hè làm việc là giờ cao điểm." |
| 2:00 – 2:45 | Trình duyệt mở https://dubao-xedap.olm-cirius.ts.net (hoặc chạy `python app.py` → http://127.0.0.1:7860) | Trang tự dự báo ngay khi mở: 18h ngày làm việc mùa hè ≈ 3.110 xe, nhãn "Rất cao". Chỉ vào biểu đồ 24 giờ có hai đỉnh 8h và 18h. Bấm tình huống mẫu "Trời mưa – 18h": "Khi mưa, số xe giảm mạnh, đúng như phân tích EDA." Bấm "Chủ nhật mùa hè – 15h": "Cuối tuần chỉ còn một đỉnh vào buổi chiều." Kéo thanh nhiệt độ để thấy kết quả cập nhật tức thì. |
| 2:45 – 3:00 | Slide 15 | "Mô hình giải thích 93% biến động nhu cầu và có thể dùng để điều phối xe giữa các trạm. Cảm ơn thầy và các bạn đã theo dõi." |

<!-- Link video (nếu tải lên ngoài GitHub): -->
