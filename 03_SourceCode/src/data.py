"""Đọc dữ liệu và chia train/test THEO NGÀY (chống rò rỉ do tự tương quan theo giờ)."""
from __future__ import annotations

import pandas as pd
from sklearn.model_selection import GroupKFold, GroupShuffleSplit

from . import config


class DayGroupKFold(GroupKFold):
    """GroupKFold tự lấy cột 'date' trong X làm nhóm khi không truyền `groups`.

    Nhờ vậy có thể dùng làm `cv` cho cả những estimator không chuyển tiếp `groups`
    xuống bộ chia nội bộ (vd. StackingRegressor) mà vẫn bảo đảm chia THEO NGÀY.
    """

    def split(self, X, y=None, groups=None):
        if groups is None:
            groups = X[config.DATE_COL]
        return super().split(X, y, groups)


def load_raw(path=config.RAW_DATA_PATH) -> pd.DataFrame:
    """Đọc file CSV gốc, đổi tên cột sang snake_case. KHÔNG biến đổi giá trị."""
    df = pd.read_csv(path, encoding=config.RAW_ENCODING)
    df = df.rename(columns=config.RENAME_MAP)
    missing = set(config.RENAME_MAP.values()) - set(df.columns)
    if missing:
        raise ValueError(f"Thiếu cột sau khi đổi tên: {missing}")
    return df


def drop_non_functioning(df: pd.DataFrame) -> pd.DataFrame:
    """Bỏ các giờ hệ thống ngừng hoạt động (Functioning Day = 'No').

    Ở các giờ này y luôn = 0 (quy tắc nghiệp vụ, không cần mô hình học).
    predict.py sẽ trả thẳng 0 cho các dòng này.
    """
    return df[df["functioning_day"] == "Yes"].reset_index(drop=True)


def split_X_y(df: pd.DataFrame):
    return df[config.RAW_FEATURES].copy(), df[config.TARGET].copy()


def train_test_split_by_day(df: pd.DataFrame, test_size=config.TEST_SIZE,
                            random_state=config.RANDOM_STATE):
    """Giữ trọn 24 giờ của một ngày trong CÙNG một tập (train hoặc test).

    Trả về (df_train, df_test). Dùng cột 'date' làm groups.
    """
    gss = GroupShuffleSplit(n_splits=1, test_size=test_size, random_state=random_state)
    train_idx, test_idx = next(gss.split(df, groups=df[config.DATE_COL]))
    return df.iloc[train_idx].reset_index(drop=True), df.iloc[test_idx].reset_index(drop=True)
