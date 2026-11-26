"""Huấn luyện lại mô hình cuối cùng và lưu ra models/best_model.joblib.

Notebook 02 dùng để THỬ NGHIỆM / TUNING; script này để TÁI LẬP kết quả cuối:
sau khi chọn được mô hình + siêu tham số tốt nhất trong notebook 02, cập nhật
hàm `make_best_regressor()` bên dưới rồi chạy:

    python train.py
"""
from __future__ import annotations

import json
import sys

import joblib
from sklearn.ensemble import HistGradientBoostingRegressor

from src import config
from src.data import drop_non_functioning, load_raw, split_X_y, train_test_split_by_day
from src.evaluate import regression_metrics
from src.pipeline import build_pipeline


def make_best_regressor():
    # TODO(nhóm): thay bằng mô hình + siêu tham số tốt nhất tìm được ở notebook 02.
    return HistGradientBoostingRegressor(random_state=config.RANDOM_STATE)


def main():
    sys.stdout.reconfigure(encoding="utf-8")      # in tiếng Việt trên console Windows
    df =drop_non_functioning(load_raw())
    df_train, df_test = train_test_split_by_day(df)
    X_train, y_train = split_X_y(df_train)
    X_test, y_test = split_X_y(df_test)

    model = build_pipeline(make_best_regressor(), log_target=True, scale=False)
    model.fit(X_train, y_train)

    metrics = {k: round(float(v), 4) for k, v in
               regression_metrics(y_test, model.predict(X_test)).items()}
    print("Kết quả trên tập test (theo ngày):", json.dumps(metrics, ensure_ascii=False))

    config.MODELS_DIR.mkdir(exist_ok=True)
    joblib.dump(model, config.BEST_MODEL_PATH)
    print(f"Đã lưu mô hình: {config.BEST_MODEL_PATH}")


if __name__ == "__main__":
    main()
