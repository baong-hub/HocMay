"""Xây dựng Pipeline: FeatureEngineer → ColumnTransformer → (log1p y) → mô hình.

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
    numeric = list(numeric or config.NUMERIC_FEATURES)
    binary = list(binary or config.BINARY_FEATURES)
    categorical = list(categorical or config.CATEGORICAL_FEATURES)

    num_steps = [("imputer", SimpleImputer(strategy="median"))]
    if scale:                          # kNN / tuyến tính cần scale; cây thì không bắt buộc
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


def build_pipeline(regressor, log_target=True, scale=True, drop_dew_point=False,
                   numeric=None, binary=None, categorical=None) -> Pipeline:
    """Đóng gói toàn bộ luồng xử lý + mô hình vào một Pipeline duy nhất."""
    reg = (TransformedTargetRegressor(regressor=regressor, func=np.log1p, inverse_func=np.expm1)
           if log_target else regressor)
    return Pipeline([
        ("fe", FeatureEngineer(drop_dew_point=drop_dew_point)),
        ("pre", build_preprocessor(numeric, binary, categorical, scale=scale)),
        ("reg", reg),
    ])
