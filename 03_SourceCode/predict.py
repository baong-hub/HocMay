"""Suy luận số xe đạp được thuê cho dữ liệu mới.

Cách dùng:
    # 1) Dự báo cho cả file CSV (cùng định dạng cột với dữ liệu gốc, không cần cột y)
    python predict.py --input data/sample_new_data.csv --output predictions.csv

    # 2) Dự báo cho một giờ cụ thể
    python predict.py --date 15/06/2018 --hour 18 --temperature 24 --humidity 55 \
                      --season Summer

    # 3) Dùng trong Python
    from predict import predict
    predict(df_new)   # trả về numpy array số xe (số nguyên, >= 0)
"""
from __future__ import annotations

import argparse
import sys
from functools import lru_cache
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))   # để joblib tìm thấy src.features
from src import config  # noqa: E402


@lru_cache(maxsize=1)
def load_model(path: str | Path = config.BEST_MODEL_PATH):
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"Chưa có mô hình tại {path}. Hãy chạy `python train.py` trước.")
    return joblib.load(path)


def _prepare(df: pd.DataFrame) -> pd.DataFrame:
    """Chấp nhận cả tên cột gốc (CSV UCI) lẫn tên snake_case; kiểm tra đủ cột."""
    df = df.rename(columns=config.RENAME_MAP).copy()
    if "functioning_day" not in df.columns:
        df["functioning_day"] = "Yes"
    missing = [c for c in config.RAW_FEATURES if c not in df.columns]
    if missing:
        raise ValueError(f"Thiếu cột đầu vào: {missing}")
    return df[config.RAW_FEATURES]


def predict(df: pd.DataFrame, model=None) -> np.ndarray:
    """Dự báo số xe thuê theo giờ.

    - Giờ hệ thống ngừng hoạt động (functioning_day == 'No') → trả 0 (quy tắc nghiệp vụ).
    - Kết quả được cắt về >= 0 và làm tròn thành số nguyên.
    """
    if model is None:
        model = load_model()
    X = _prepare(df)
    y_pred = np.clip(model.predict(X), 0, None)
    y_pred[(X["functioning_day"] == "No").to_numpy()] = 0
    return np.rint(y_pred).astype(int)


def _parse_args():
    p = argparse.ArgumentParser(description="Dự báo nhu cầu thuê xe đạp theo giờ (Nhóm 10)")
    p.add_argument("--input", help="File CSV dữ liệu mới")
    p.add_argument("--output", help="Nơi lưu kết quả CSV (mặc định: in ra màn hình)")
    p.add_argument("--model", default=str(config.BEST_MODEL_PATH))
    # Chế độ một giờ
    p.add_argument("--date", help="dd/mm/yyyy")
    p.add_argument("--hour", type=int)
    p.add_argument("--temperature", type=float, default=15.0)
    p.add_argument("--humidity", type=float, default=60.0)
    p.add_argument("--wind_speed", type=float, default=1.5)
    p.add_argument("--visibility", type=float, default=2000.0)
    p.add_argument("--dew_point_temperature", type=float, default=5.0)
    p.add_argument("--solar_radiation", type=float, default=0.5)
    p.add_argument("--rainfall", type=float, default=0.0)
    p.add_argument("--snowfall", type=float, default=0.0)
    p.add_argument("--season", choices=config.SEASONS, default="Spring")
    p.add_argument("--holiday", action="store_true")
    p.add_argument("--not_functioning", action="store_true")
    return p.parse_args()


def main():
    # pyrefly: ignore[missing-attribute]
    sys.stdout.reconfigure(encoding="utf-8")      # in tiếng Việt trên console Windows
    args = _parse_args()
    model = load_model(args.model)

    if args.input:
        df = pd.read_csv(args.input, encoding=config.RAW_ENCODING)
    elif args.date is not None and args.hour is not None:
        df = pd.DataFrame([{
            "date": args.date, "hour": args.hour, "temperature": args.temperature,
            "humidity": args.humidity, "wind_speed": args.wind_speed,
            "visibility": args.visibility, "dew_point_temperature": args.dew_point_temperature,
            "solar_radiation": args.solar_radiation, "rainfall": args.rainfall,
            "snowfall": args.snowfall, "seasons": args.season,
            "holiday": "Holiday" if args.holiday else "No Holiday",
            "functioning_day": "No" if args.not_functioning else "Yes",
        }])
    else:
        sys.exit("Cần --input <file.csv> hoặc cặp --date và --hour. Xem: python predict.py -h")

    out = df.copy()
    out["predicted_rented_bike_count"] = predict(df, model)
    if args.output:
        out.to_csv(args.output, index=False, encoding="utf-8-sig")
        print(f"Đã lưu {len(out)} dự báo vào {args.output}")
    else:
        print(out.to_string(index=False))


if __name__ == "__main__":
    main()
