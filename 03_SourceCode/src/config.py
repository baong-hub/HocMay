"""Cấu hình chung cho toàn dự án: đường dẫn, tên cột, hằng số.

Mọi notebook / script đều import từ đây để tránh "hard-code" lặp lại.
"""
from pathlib import Path

# ----------------------------------------------------------------------------
# Đường dẫn
# ----------------------------------------------------------------------------
ROOT_DIR = Path(__file__).resolve().parents[1]          # .../03_SourceCode
DATA_DIR = ROOT_DIR / "data"
MODELS_DIR = ROOT_DIR / "models"
FIGURES_DIR = ROOT_DIR / "reports" / "figures"

RAW_DATA_PATH = DATA_DIR / "SeoulBikeData.csv"
RAW_ENCODING = "cp1252"          # file gốc chứa ký tự '°' nên không đọc được bằng utf-8
BEST_MODEL_PATH = MODELS_DIR / "best_model.joblib"

RANDOM_STATE = 42
# Phép biến đổi biến mục tiêu mặc định – chọn bằng đánh giá chéo ở notebook 02 (mục 4):
# √y cho RMSE thấp nhất ở cả Ridge và Gradient Boosting (so với log(1+y) và không biến đổi).
TARGET_TRANSFORM = "sqrt"
TEST_SIZE = 0.2                  # tỷ lệ số NGÀY giữ lại làm tập test
N_SPLITS = 5                     # số fold cho GroupKFold

# ----------------------------------------------------------------------------
# Tên cột: đổi tên cột gốc (có dấu cách, ký tự đặc biệt) sang snake_case
# ----------------------------------------------------------------------------
RENAME_MAP = {
    "Date": "date",
    "Rented Bike Count": "rented_bike_count",
    "Hour": "hour",
    "Temperature(°C)": "temperature",
    "Humidity(%)": "humidity",
    "Wind speed (m/s)": "wind_speed",
    "Visibility (10m)": "visibility",
    "Dew point temperature(°C)": "dew_point_temperature",
    "Solar Radiation (MJ/m2)": "solar_radiation",
    "Rainfall(mm)": "rainfall",
    "Snowfall (cm)": "snowfall",
    "Seasons": "seasons",
    "Holiday": "holiday",
    "Functioning Day": "functioning_day",
}

TARGET = "rented_bike_count"
DATE_COL = "date"
DATE_FORMAT = "%d/%m/%Y"

# Các cột đầu vào thô mà mô hình (và predict.py) nhận vào
RAW_FEATURES = [
    "date", "hour", "temperature", "humidity", "wind_speed", "visibility",
    "dew_point_temperature", "solar_radiation", "rainfall", "snowfall",
    "seasons", "holiday", "functioning_day",
]

SEASONS = ["Winter", "Spring", "Summer", "Autumn"]
HOLIDAY_VALUES = ["No Holiday", "Holiday"]

# ----------------------------------------------------------------------------
# Nhãn tiếng Việt cho biểu đồ / báo cáo
# ----------------------------------------------------------------------------
VI_LABELS = {
    "rented_bike_count": "Số xe thuê",
    "hour": "Giờ",
    "temperature": "Nhiệt độ (°C)",
    "humidity": "Độ ẩm (%)",
    "wind_speed": "Tốc độ gió (m/s)",
    "visibility": "Tầm nhìn (×10 m)",
    "dew_point_temperature": "Nhiệt độ điểm sương (°C)",
    "solar_radiation": "Bức xạ mặt trời (MJ/m²)",
    "rainfall": "Lượng mưa (mm)",
    "snowfall": "Lượng tuyết (cm)",
    "seasons": "Mùa",
    "holiday": "Ngày lễ",
    "functioning_day": "Hệ thống hoạt động",
    "date": "Ngày",
}
# Nhãn ngắn (cho ma trận tương quan, biểu đồ importance)
VI_SHORT = {
    "rented_bike_count": "Số xe thuê", "hour": "Giờ", "temperature": "Nhiệt độ", "humidity": "Độ ẩm",
    "wind_speed": "Tốc độ gió", "visibility": "Tầm nhìn", "dew_point_temperature": "Điểm sương",
    "solar_radiation": "Bức xạ MT", "rainfall": "Lượng mưa", "snowfall": "Lượng tuyết",
    "seasons": "Mùa", "holiday": "Ngày lễ", "functioning_day": "Hệ thống hoạt động", "date": "Ngày (lịch)",
}
# Tên tiếng Việt của các đặc trưng sau FeatureEngineer (để gộp importance theo biến gốc)
FEATURE_VI = {
    "temperature": "Nhiệt độ", "humidity": "Độ ẩm", "wind_speed": "Tốc độ gió", "visibility": "Tầm nhìn",
    "dew_point_temperature": "Điểm sương", "solar_radiation": "Bức xạ mặt trời",
    "rainfall_log": "Lượng mưa (log)", "snowfall_log": "Lượng tuyết (log)",
    "hour_sin": "sin(giờ)", "hour_cos": "cos(giờ)",
    "is_weekend": "Cuối tuần", "is_holiday": "Ngày lễ", "is_workday": "Ngày làm việc",
    "rush_hour": "Giờ cao điểm", "is_rain": "Có mưa", "is_snow": "Có tuyết",
    "seasons": "Mùa", "month": "Tháng", "day_of_week": "Thứ trong tuần",
    "hour_workday": "Giờ × loại ngày", "hour": "Giờ (one-hot)",
}
SEASON_VI = {"Winter": "Đông", "Spring": "Xuân", "Summer": "Hè", "Autumn": "Thu"}
DOW_VI = ["T2", "T3", "T4", "T5", "T6", "T7", "CN"]

# ----------------------------------------------------------------------------
# Nhóm đặc trưng SAU khi qua FeatureEngineer (xem src/features.py)
# Khi thêm / bớt đặc trưng trong FeatureEngineer phải cập nhật 3 danh sách dưới đây.
# ----------------------------------------------------------------------------
NUMERIC_FEATURES = [
    "temperature", "humidity", "wind_speed", "visibility",
    "dew_point_temperature", "solar_radiation",
    "rainfall_log", "snowfall_log",
    "hour_sin", "hour_cos",
]
BINARY_FEATURES = ["is_weekend", "is_holiday", "is_workday", "rush_hour", "is_rain", "is_snow"]
CATEGORICAL_FEATURES = ["seasons", "month", "day_of_week", "hour", "hour_workday"]
