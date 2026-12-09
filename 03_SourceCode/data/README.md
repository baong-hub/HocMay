# Dữ liệu: Seoul Bike Sharing Demand

| Thông tin | Giá trị (theo trang UCI) |
|---|---|
| Kho lưu trữ | UCI Machine Learning Repository |
| Trang dữ liệu | https://archive.ics.uci.edu/dataset/560/seoul+bike+sharing+demand |
| DOI | [10.24432/C5F62R](https://doi.org/10.24432/C5F62R) |
| Ngày công bố | 29/02/2020 |
| Tác giả | Sathishkumar Veerappampalayam Easwaramoorthy (Sunway University, Malaysia) |
| Giấy phép | Creative Commons Attribution 4.0 International (CC BY 4.0) |
| Quy mô | 8.760 bản ghi, 13 đặc trưng + 1 biến mục tiêu, không có giá trị khuyết thiếu |
| Bài toán gợi ý | Hồi quy |
| Tệp | `SeoulBikeData.csv` (~590 KB), bảng mã `cp1252` (tên cột có ký tự `°`) |

Dữ liệu ghi số xe đạp công cộng được thuê **theo giờ** ở Seoul từ 01/12/2017 đến 30/11/2018, kèm thời tiết (nhiệt độ, độ ẩm, tốc độ gió, tầm nhìn, điểm sương, bức xạ mặt trời, lượng mưa, lượng tuyết) và thông tin ngày (mùa, ngày lễ, hệ thống có hoạt động hay không). Trang UCI không ghi nguồn gốc ban đầu của số liệu thuê xe và thời tiết.

Đọc file:
```python
pd.read_csv("data/SeoulBikeData.csv", encoding="cp1252")
```

## Các file
| File | Nội dung |
|---|---|
| `SeoulBikeData.csv` | Dữ liệu gốc tải từ UCI, không chỉnh sửa |
| `sample_new_data.csv` | 8 dòng mẫu (không có cột mục tiêu) để thử `predict.py`; dòng đầu có `Functioning Day = No` |

## Các cột
| Cột | Ý nghĩa |
|---|---|
| Date | Ngày (dd/mm/yyyy) |
| **Rented Bike Count** | **Biến mục tiêu**: số xe thuê trong giờ |
| Hour | Giờ trong ngày (0–23) |
| Temperature(°C), Humidity(%), Wind speed (m/s), Visibility (10m), Dew point temperature(°C), Solar Radiation (MJ/m2), Rainfall(mm), Snowfall (cm) | Thời tiết |
| Seasons | Winter / Spring / Summer / Autumn |
| Holiday | Holiday / No Holiday |
| Functioning Day | Yes / No: hệ thống có hoạt động hay không |

## Trích dẫn
- **Bộ dữ liệu** (định dạng APA, theo trang UCI): Easwaramoorthy, S. (2020). *Seoul Bike Sharing Demand* [Dataset]. UCI Machine Learning Repository. https://doi.org/10.24432/C5F62R
- **Bài báo giới thiệu** (trang UCI liệt kê): Sathishkumar V E, Jangwoo Park, Yongyun Cho. *Using data mining techniques for bike sharing demand prediction in metropolitan city.* Computer Communications, 2020.
