"""Hàm đánh giá & vẽ biểu đồ phân tích lỗi cho bài toán hồi quy."""
from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

# Scoring dùng chung cho cross_validate / GridSearchCV (sklearn quy ước "càng lớn càng tốt")
CV_SCORING = {
    "rmse": "neg_root_mean_squared_error",
    "mae": "neg_mean_absolute_error",
    "r2": "r2",
}


def regression_metrics(y_true, y_pred) -> dict:
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.clip(np.asarray(y_pred, dtype=float), 0, None)   # số xe không âm
    return {
        "RMSE": np.sqrt(mean_squared_error(y_true, y_pred)),
        "MAE": mean_absolute_error(y_true, y_pred),
        "R2": r2_score(y_true, y_pred),
        "RMSLE": np.sqrt(mean_squared_error(np.log1p(y_true), np.log1p(y_pred))),
    }


def cv_summary(cv_result: dict, name: str) -> dict:
    """Tóm tắt kết quả sklearn.cross_validate (đổi dấu các metric 'neg_')."""
    row = {"model": name}
    for key in CV_SCORING:
        scores = cv_result[f"test_{key}"]
        if key in ("rmse", "mae"):
            scores = -scores
        row[f"CV_{key.upper()}_mean"] = scores.mean()
        row[f"CV_{key.upper()}_std"] = scores.std()
    row["fit_time_s"] = cv_result["fit_time"].mean()
    return row


def plot_residuals(y_true, y_pred, title="", save_path=None):
    """4 biểu đồ: Residual vs Predicted, Actual vs Predicted, Histogram, Q-Q plot."""
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    resid = y_true - y_pred
    fig, ax = plt.subplots(2, 2, figsize=(12, 9))

    ax[0, 0].scatter(y_pred, resid, s=6, alpha=0.4)
    ax[0, 0].axhline(0, color="red", lw=1)
    ax[0, 0].set(xlabel="Số xe dự báo", ylabel="Phần dư (thực tế − dự báo)", title="(a) Phần dư theo giá trị dự báo")

    lim = [0, max(y_true.max(), y_pred.max())]
    ax[0, 1].scatter(y_true, y_pred, s=6, alpha=0.4)
    ax[0, 1].plot(lim, lim, color="red", lw=1, label="Dự báo hoàn hảo (y = ŷ)")
    ax[0, 1].legend()
    ax[0, 1].set(xlabel="Số xe thực tế", ylabel="Số xe dự báo", title="(b) Thực tế so với dự báo")

    ax[1, 0].hist(resid, bins=50)
    ax[1, 0].set(xlabel="Phần dư (xe)", ylabel="Số giờ", title="(c) Phân bố phần dư")

    stats.probplot(resid, dist="norm", plot=ax[1, 1])
    ax[1, 1].set(title="(d) Biểu đồ Q-Q của phần dư (so với phân phối chuẩn)",
                 xlabel="Phân vị lý thuyết", ylabel="Phân vị của phần dư")

    fig.suptitle(title)
    fig.tight_layout()
    if save_path:
        fig.savefig(save_path, dpi=150, bbox_inches="tight")
    return fig


def error_by_group(df: pd.DataFrame, y_true, y_pred, by: str) -> pd.DataFrame:
    """MAE / RMSE / bias theo từng nhóm (giờ, mùa, ngày làm việc, có mưa...)."""
    tmp = df[[by]].copy()
    tmp["err"] = np.asarray(y_true) - np.asarray(y_pred)
    # pyrefly: ignore[bad-return]
    return (tmp.groupby(by)["err"]
               .agg(MAE=lambda e: e.abs().mean(),
                    RMSE=lambda e: np.sqrt((e ** 2).mean()),
                    bias="mean", n="size")
               .round(2))
