"""Kỹ nghệ đặc trưng (Feature Engineering).

FeatureEngineer là transformer KHÔNG HỌC THAM SỐ (stateless): mỗi dòng được biến
đổi độc lập, không dùng thống kê của tập dữ liệu → không gây rò rỉ dữ liệu.
Nó được đặt làm bước đầu tiên trong Pipeline để predict.py dùng lại y hệt.

Lưu ý: class phải nằm trong module import được (src.features) thì file .joblib
mới load lại được ở predict.py / app.py.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin

from . import config

RUSH_HOURS = {7, 8, 9, 17, 18, 19}


def humidity_from_dew_point(temperature, dew_point):
    """Độ ẩm tương đối (%) từ nhiệt độ và điểm sương – công thức Magnus.

    Kiểm chứng trên các dòng hợp lệ của bộ dữ liệu: sai số tuyệt đối trung bình ≈ 0.24 %,
    tương quan 0.999 → dùng để khôi phục các giá trị humidity = 0 (lỗi cảm biến).
    """
    a, b = 17.625, 243.04
    return 100 * np.exp(a * dew_point / (b + dew_point)) / np.exp(a * temperature / (b + temperature))


class FeatureEngineer(BaseEstimator, TransformerMixin):
    """Tạo đặc trưng lịch, chu kỳ giờ, cờ thời tiết và tương tác Hour × ngày làm việc.

    Parameters
    ----------
    drop_dew_point : bool
        Bỏ 'dew_point_temperature' (tương quan rất cao với temperature) – hữu ích
        cho mô hình tuyến tính. Đã thử ở notebook 02 (mục 3): bỏ không cải thiện
        (CV RMSE Ridge 289,5 → 291,8) nên mặc định giữ lại.
    """

    def __init__(self, drop_dew_point: bool = False):
        self.drop_dew_point = drop_dew_point

    def fit(self, X, y=None):
        return self                                    # không học gì

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        X = X.copy()

        # --- Sửa giá trị bất khả thi: humidity = 0 % (17 giờ rạng sáng cuối 5/2018) ---
        # Khôi phục bằng công thức Magnus từ temperature & dew point; nếu không tính
        # được thì để NaN cho SimpleImputer trong Pipeline xử lý.
        bad = X["humidity"] <= 0
        if bad.any():
            est = humidity_from_dew_point(X.loc[bad, "temperature"], X.loc[bad, "dew_point_temperature"])
            X["humidity"] = X["humidity"].astype(float)
            X.loc[bad, "humidity"] = est.clip(1, 100)

        date = pd.to_datetime(X[config.DATE_COL], format=config.DATE_FORMAT)

        # --- Lịch ---------------------------------------------------------
        # pyrefly: ignore[missing-attribute]
        X["month"] = date.dt.month
        # pyrefly: ignore[missing-attribute]
        X["day_of_week"] = date.dt.dayofweek                     # 0 = Thứ Hai
        X["is_weekend"] = (X["day_of_week"] >= 5).astype(int)
        X["is_holiday"] = (X["holiday"] == "Holiday").astype(int)
        X["is_workday"] = ((X["is_weekend"] == 0) & (X["is_holiday"] == 0)).astype(int)

        # --- Giờ: mã hóa chu kỳ + tương tác ------------------------------
        hour = X["hour"].astype(int)
        X["hour_sin"] = np.sin(2 * np.pi * hour / 24)
        X["hour_cos"] = np.cos(2 * np.pi * hour / 24)
        X["rush_hour"] = (hour.isin(RUSH_HOURS) & (X["is_workday"] == 1)).astype(int)
        X["hour_workday"] = hour.astype(str) + np.where(X["is_workday"] == 1, "_work", "_off")

        # --- Thời tiết ----------------------------------------------------
        X["is_rain"] = (X["rainfall"] > 0).astype(int)
        X["is_snow"] = (X["snowfall"] > 0).astype(int)
        X["rainfall_log"] = np.log1p(X["rainfall"])
        X["snowfall_log"] = np.log1p(X["snowfall"])

        drop_cols = [config.DATE_COL, "holiday", "functioning_day", "rainfall", "snowfall"]
        if self.drop_dew_point:
            drop_cols.append("dew_point_temperature")
        return X.drop(columns=[c for c in drop_cols if c in X.columns])

    def get_feature_names_out(self, input_features=None):
        # Đủ dùng cho set_output / permutation importance theo tên cột
        sample = pd.DataFrame([{
            "date": "01/01/2018", "hour": 0, "temperature": 0, "humidity": 0,
            "wind_speed": 0, "visibility": 0, "dew_point_temperature": 0,
            "solar_radiation": 0, "rainfall": 0, "snowfall": 0,
            "seasons": "Winter", "holiday": "No Holiday", "functioning_day": "Yes",
        }])
        return np.array(self.transform(sample).columns, dtype=object)
