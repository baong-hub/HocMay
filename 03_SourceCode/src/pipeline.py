"""Xây dựng Pipeline: FeatureEngineer → ColumnTransformer → (biến đổi y) → mô hình.

Mọi bước có fit (imputer, scaler, encoder) đều nằm TRONG pipeline, nên khi chạy
cross-validation chúng được fit lại trên từng fold train → không rò rỉ dữ liệu.

Tên siêu tham số khi tuning:  reg__regressor__<tham_số>
    ví dụ: {"reg__regressor__alpha": [0.1, 1, 10]}
"""
from __future__ import annotations

import numpy as np
from sklearn.compose import ColumnTransformer, TransformedTargetRegressor
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from . import config
from .features import FeatureEngineer


def build_preprocessor(numeric=None, binary=None, categorical=None, scale=True):
    numeric = list(config.NUMERIC_FEATURES if numeric is None else numeric)
    binary = list(config.BINARY_FEATURES if binary is None else binary)
    categorical = list(config.CATEGORICAL_FEATURES if categorical is None else categorical)

    num_steps = [("imputer", SimpleImputer(strategy="median"))]
    if scale:                          # kNN / tuyến tính cần scale; cây thì không bắt buộc
        # pyrefly: ignore[bad-argument-type]
        num_steps.append(("scaler", StandardScaler()))

    return ColumnTransformer(
        transformers=[
            ("num", Pipeline(num_steps), numeric),
            ("bin", SimpleImputer(strategy="most_frequent"), binary),
            ("cat", Pipeline([
                ("imputer", SimpleImputer(strategy="most_frequent")),
                ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
            ]), categorical),
        ],
        remainder="drop",
        verbose_feature_names_out=False,
    )


def square_nonneg(g):
    """Hàm ngược của √y: cắt giá trị dự báo âm về 0 trước khi bình phương
    (nếu không, ĝ = −3 sẽ thành ŷ = 9). Khai báo ở cấp module để joblib lưu được."""
    return np.square(np.clip(g, 0, None))


TARGET_TRANSFORMS = {
    "log1p": (np.log1p, np.expm1),
    "sqrt": (np.sqrt, square_nonneg),
}


def build_pipeline(regressor, target_transform=None, scale=True, drop_dew_point=False,
                   numeric=None, binary=None, categorical=None) -> Pipeline:
    """Đóng gói toàn bộ luồng xử lý + mô hình vào một Pipeline duy nhất.

    target_transform: "sqrt", "log1p" hoặc "none"; None = dùng config.TARGET_TRANSFORM.
    """
    if drop_dew_point:   # cột đã bị FeatureEngineer loại → bỏ khỏi danh sách biến số
        numeric = [c for c in (config.NUMERIC_FEATURES if numeric is None else numeric)
                   if c != "dew_point_temperature"]
    if target_transform is None:
        target_transform = config.TARGET_TRANSFORM
    if target_transform == "none":
        reg = regressor
    else:
        func, inv = TARGET_TRANSFORMS[target_transform]
        reg = TransformedTargetRegressor(regressor=regressor, func=func, inverse_func=inv,
                                         check_inverse=False)
    return Pipeline([
        ("fe", FeatureEngineer(drop_dew_point=drop_dew_point)),
        ("pre", build_preprocessor(numeric, binary, categorical, scale=scale)),
        ("reg", reg),
    ])
