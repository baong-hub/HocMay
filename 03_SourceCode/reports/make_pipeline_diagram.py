"""Vẽ sơ đồ luồng dữ liệu Pipeline (Hình 3.1 trong báo cáo) – bố cục dọc cho trang A4.

Chạy:  python reports/make_pipeline_diagram.py   (từ thư mục 03_SourceCode)
"""
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

OUT = Path(__file__).resolve().parent / "figures" / "08_pipeline_diagram.png"

fig, ax = plt.subplots(figsize=(8, 8.8))
ax.set_xlim(0, 10)
ax.set_ylim(0, 10.6)
ax.axis("off")


def box(x, y, w, h, title, body, color):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.06", fc=color, ec="#404040", lw=1.2))
    ax.text(x + w / 2, y + h - 0.16, title, ha="center", va="top", fontsize=12, weight="bold")
    ax.text(x + w / 2, y + (h - 0.45) / 2, body, ha="center", va="center", fontsize=10)


def arrow(x1, y1, x2, y2):
    ax.add_patch(FancyArrowPatch((x1, y1), (x2, y2), arrowstyle="-|>", mutation_scale=16, lw=1.3, color="#404040"))


box(1.5, 9.35, 7.0, 1.05, "Dữ liệu thô X (13 cột)",
    "ngày, giờ, 8 biến thời tiết, mùa, ngày lễ, trạng thái hoạt động", "#E8EEF7")
arrow(5, 9.3, 5, 8.85)
box(0.25, 7.25, 9.5, 1.55, "① Tạo đặc trưng – FeatureEngineer (không học tham số)",
    "sửa độ ẩm = 0 % (công thức Magnus) · tháng, thứ, cuối tuần, ngày lễ, ngày làm việc\n"
    "sin/cos của giờ · giờ cao điểm · giờ × loại ngày · cờ mưa/tuyết · log(1 + lượng mưa/tuyết)", "#FFF2CC")

# Khối tiền xử lý theo cột
ax.add_patch(FancyBboxPatch((0.25, 4.2), 9.5, 2.5, boxstyle="round,pad=0.06", fc="none", ec="#548235", lw=1.3, ls="--"))
ax.text(3.45, 6.45, "② Tiền xử lý theo cột – ColumnTransformer", ha="center", fontsize=11.5, weight="bold",
        color="#548235", bbox=dict(fc="white", ec="none", pad=1))
for x, title, body in ((0.45, "Biến số (10 cột)", "Điền khuyết: trung vị\n→ Chuẩn hóa z-score*"),
                       (3.55, "Biến nhị phân (6 cột)", "Điền khuyết:\ngiá trị phổ biến nhất"),
                       (6.65, "Biến phân loại (5 cột)", "Điền khuyết:\ngiá trị phổ biến nhất\n→ Mã hóa one-hot")):
    box(x, 4.4, 2.9, 1.75, title, body, "#E2F0D9")
    arrow(x + 1.45, 7.2, x + 1.45, 6.2)
    arrow(x + 1.45, 4.35, 5, 3.75)
ax.text(5, 3.95, "111 đặc trưng", ha="center", fontsize=10, style="italic", color="#548235",
        bbox=dict(fc="white", ec="none", pad=1))

box(0.8, 2.05, 8.4, 1.6, "③ Mô hình hồi quy trên biến mục tiêu đã biến đổi",
    "học trên g = √y  →  dự báo ŷ = (max(ĝ, 0))²\n"
    "Ridge / kNN / Cây quyết định / Rừng ngẫu nhiên / Gradient Boosting / Stacking", "#FCE4D6")
arrow(5, 2.0, 5, 1.55)
box(2.3, 0.55, 5.4, 0.95, "Dự báo số xe thuê ŷ ≥ 0", "(giờ hệ thống ngừng hoạt động → trả về 0)", "#E8EEF7")

ax.text(5, 0.08, "Khối ①–③ là một Pipeline duy nhất, được huấn luyện lại trên phần train của từng fold → không rò rỉ dữ liệu.\n"
        "* Chuẩn hóa chỉ bật cho mô hình tuyến tính và kNN.", ha="center", va="center", fontsize=9.5,
        color="#2F5597", style="italic")

fig.tight_layout()
OUT.parent.mkdir(parents=True, exist_ok=True)
fig.savefig(OUT, dpi=200, bbox_inches="tight")
print("Đã lưu", OUT)
