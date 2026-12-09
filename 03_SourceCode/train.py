"""Huấn luyện lại mô hình cuối cùng và lưu ra models/best_model.joblib.

Notebook 02 dùng để THỬ NGHIỆM / TINH CHỈNH và ghi kết quả vào reports/results/:
  - best_model_info.json : tên mô hình được chọn (theo RMSE đánh giá chéo)
  - best_params.json     : siêu tham số tốt nhất của từng mô hình
Script này đọc hai tệp đó để TÁI LẬP đúng mô hình đã chọn:

    python train.py

Lưu ý: best_params.json làm tròn tham số liên tục của HGB (learning_rate, l2_regularization)
đến 5 chữ số, nên mô hình tái lập lệch rất nhỏ so với mô hình lưu từ notebook
(RMSE test 173,7 so với 173,1; R² 0,9276 so với 0,9281).
"""
from __future__ import annotations

import json
import sys

import joblib
from sklearn.ensemble import HistGradientBoostingRegressor, RandomForestRegressor, StackingRegressor
from sklearn.linear_model import Lasso, Ridge
from sklearn.neighbors import KNeighborsRegressor
from sklearn.tree import DecisionTreeRegressor

from src import config
from src.data import DayGroupKFold, drop_non_functioning, load_raw, split_X_y, train_test_split_by_day
from src.evaluate import regression_metrics
from src.pipeline import build_pipeline

RESULTS = config.ROOT_DIR / "reports" / "results"

# tên trong notebook → (lớp mô hình, có chuẩn hóa không, tham số cố định)
REGISTRY = {
    "Ridge": (Ridge, True, {}),
    "Lasso": (Lasso, True, {"max_iter": 20000}),
    "kNN": (KNeighborsRegressor, True, {}),
    "Cây quyết định": (DecisionTreeRegressor, False, {"random_state": config.RANDOM_STATE}),
    "Rừng ngẫu nhiên": (RandomForestRegressor, False, {"random_state": config.RANDOM_STATE, "n_jobs": -1}),
    "Gradient Boosting (HGB)": (HistGradientBoostingRegressor, False, {"random_state": config.RANDOM_STATE}),
}


def _coerce(v):
    """best_params.json lưu số nguyên numpy dưới dạng chuỗi → đổi lại thành số."""
    if isinstance(v, str):
        for cast in (int, float):
            try:
                return cast(v)
            except ValueError:
                pass
    return v


def make_model(name: str, params: dict):
    cls, scale, fixed = REGISTRY[name]
    p = {k: _coerce(v) for k, v in params.get(name, {}).items()}
    return build_pipeline(cls(**fixed, **p), scale=scale)


def make_best_model():
    info = json.loads((RESULTS / "best_model_info.json").read_text(encoding="utf-8"))
    params = json.loads((RESULTS / "best_params.json").read_text(encoding="utf-8"))
    name = info["model"]
    if name.startswith("Stacking"):
        model = StackingRegressor(
            estimators=[("rf", make_model("Rừng ngẫu nhiên", params)),
                        ("hgb", make_model("Gradient Boosting (HGB)", params)),
                        ("ridge", make_model("Ridge", params))],
            final_estimator=Ridge(), cv=DayGroupKFold(n_splits=config.N_SPLITS))
    else:
        model = make_model(name, params)
    return name, model


def main():
    sys.stdout.reconfigure(encoding="utf-8")      # in tiếng Việt trên console Windows
    df = drop_non_functioning(load_raw())
    df_train, df_test = train_test_split_by_day(df)
    X_train, y_train = split_X_y(df_train)
    X_test, y_test = split_X_y(df_test)

    name, model = make_best_model()
    print(f"Huấn luyện mô hình: {name}")
    model.fit(X_train, y_train)

    metrics = {k: round(float(v), 4) for k, v in
               regression_metrics(y_test, model.predict(X_test)).items()}
    print("Kết quả trên tập kiểm thử (theo ngày):", json.dumps(metrics, ensure_ascii=False))

    config.MODELS_DIR.mkdir(exist_ok=True)
    joblib.dump(model, config.BEST_MODEL_PATH, compress=3)   # nén: 165 MB → ~43 MB (GitHub giới hạn 100 MB/tệp)
    print(f"Đã lưu mô hình: {config.BEST_MODEL_PATH}")


if __name__ == "__main__":
    main()
