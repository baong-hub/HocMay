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
# Nhóm đặc trưng SAU khi qua FeatureEngineer (xem src/features.py)
# TODO(nhóm): cập nhật danh sách khi thêm / bớt đặc trưng.
# ----------------------------------------------------------------------------
NUMERIC_FEATURES = [
    "temperature", "humidity", "wind_speed", "visibility",
    "dew_point_temperature", "solar_radiation",
    "rainfall_log", "snowfall_log",
    "hour_sin", "hour_cos",
]
BINARY_FEATURES = ["is_weekend", "is_holiday", "is_workday", "rush_hour", "is_rain", "is_snow"]
CATEGORICAL_FEATURES = ["seasons", "month", "day_of_week", "hour", "hour_workday"]
