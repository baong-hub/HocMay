# Dữ liệu: Seoul Bike Sharing Demand

- **Nguồn chính thức:** UCI Machine Learning Repository – *Seoul Bike Sharing Demand*
  https://archive.ics.uci.edu/dataset/560/seoul+bike+sharing+demand
- **Giấy phép:** CC BY 4.0
- **Mô tả:** 8.760 bản ghi theo giờ (01/12/2017 – 30/11/2018) về số xe đạp công cộng được thuê ở Seoul, kèm điều kiện thời tiết và thông tin ngày.
- **Bảng mã file:** `cp1252` (tên cột có ký tự `°`) – đọc bằng `pd.read_csv(path, encoding="cp1252")`.

## Các file
| File | Nội dung |
|---|---|
| `SeoulBikeData.csv` | Dữ liệu gốc, không chỉnh sửa |
| `sample_new_data.csv` | 8 dòng mẫu (không có cột mục tiêu) để thử `predict.py`; dòng đầu có `Functioning Day = No` |

## Các cột
| Cột | Ý nghĩa |
|---|---|
| Date | Ngày (dd/mm/yyyy) |
| **Rented Bike Count** | **Biến mục tiêu** – số xe thuê trong giờ |
| Hour | Giờ trong ngày (0–23) |
| Temperature(°C), Humidity(%), Wind speed (m/s), Visibility (10m), Dew point temperature(°C), Solar Radiation (MJ/m2), Rainfall(mm), Snowfall (cm) | Thời tiết |
| Seasons | Winter / Spring / Summer / Autumn |
| Holiday | Holiday / No Holiday |
| Functioning Day | Yes / No – hệ thống có hoạt động hay không |

## Trích dẫn
1. Sathishkumar V E, Jangwoo Park, Yongyun Cho. *Using data mining techniques for bike sharing demand prediction in metropolitan city.* Computer Communications, 153, 2020, 353–366.
2. Sathishkumar V E, Yongyun Cho. *A rule-based model for Seoul Bike sharing demand prediction using weather data.* European Journal of Remote Sensing, 2020, 1–18.
