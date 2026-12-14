"""Web demo bằng Gradio: nhập thời gian + thời tiết → số xe dự báo và biểu đồ 24 giờ.

Chạy:  python app.py      (mở http://127.0.0.1:7860)
Bản public: https://dubao-xedap.olm-cirius.ts.net (xem mục "Triển khai" trong README).
"""
from __future__ import annotations

from datetime import datetime

import gradio as gr
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.ticker import FuncFormatter  # noqa: E402
import pandas as pd  # noqa: E402

from predict import load_model, predict  # noqa: E402
from src import config  # noqa: E402

MONTH_TO_SEASON = {12: "Winter", 1: "Winter", 2: "Winter", 3: "Spring", 4: "Spring", 5: "Spring",
                   6: "Summer", 7: "Summer", 8: "Summer", 9: "Autumn", 10: "Autumn", 11: "Autumn"}
SEASON_VI = {"Winter": "Mùa đông", "Spring": "Mùa xuân", "Summer": "Mùa hè", "Autumn": "Mùa thu"}
WEEKDAY_VI = ["Thứ Hai", "Thứ Ba", "Thứ Tư", "Thứ Năm", "Thứ Sáu", "Thứ Bảy", "Chủ nhật"]

# Bảng màu dịu mắt: vàng đồng nhạt + xám trung tính (cùng tông với dự án HR)
GOLD, GOLD_DARK, GOLD_SOFT = "#C9A961", "#8C6B28", "#F9F6EF"
INK, MUTED, BORDER, BAR_LIGHT = "#1E2130", "#6B7280", "#E5E7EB", "#D9C28A"
# Mức nhu cầu: (nền nhạt, chữ đậm) cho nhãn dạng viên thuốc
LEVELS = {"very_high": ("#FEE2E2", "#B91C1C"), "high": ("#FEF3C7", "#B45309"),
          "mid": ("#D1FAE5", "#047857"), "low": ("#DBEAFE", "#1D4ED8")}
# Phân vị 25 / 75 / 90 của số xe thuê mỗi giờ (8.465 giờ hệ thống hoạt động, notebook 01)
Q25, Q75, Q90 = 214, 1084, 1697


def _make_rows(date_str, hours, temperature, humidity, wind_speed, visibility, dew_point,
               solar_radiation, rainfall, snowfall, holiday):
    d = datetime.strptime(date_str.strip(), config.DATE_FORMAT)
    return pd.DataFrame([{
        "date": date_str.strip(), "hour": h, "temperature": temperature, "humidity": humidity,
        "wind_speed": wind_speed, "visibility": visibility, "dew_point_temperature": dew_point,
        "solar_radiation": solar_radiation, "rainfall": rainfall, "snowfall": snowfall,
        "seasons": MONTH_TO_SEASON[d.month],
        "holiday": "Holiday" if holiday else "No Holiday", "functioning_day": "Yes",
    } for h in hours])


def _vn(n: int) -> str:
    """1234 → '1.234' (dấu chấm phân cách nghìn kiểu Việt Nam)."""
    return f"{n:,}".replace(",", ".")


def _card(date_str, hour, holiday, rainfall, one, day) -> str:
    """Thẻ kết quả: số xe cỡ lớn + mức nhu cầu + bối cảnh ngày."""
    d = datetime.strptime(date_str.strip(), config.DATE_FORMAT)
    peak_h = int(day.argmax())
    peak = int(day.max())
    # Mức nhu cầu so với 8.465 giờ hoạt động trong dữ liệu Seoul (phân vị 25 / 75 / 90 của y)
    if one >= Q90:
        level, key = "Rất cao (top 10% số giờ)", "very_high"
    elif one >= Q75:
        level, key = "Cao", "high"
    elif one >= Q25:
        level, key = "Trung bình", "mid"
    else:
        level, key = "Thấp", "low"
    bg, fg = LEVELS[key]
    day_type = "Ngày lễ" if holiday else ("Cuối tuần" if d.weekday() >= 5 else "Ngày làm việc")
    notes = [f"Cao nhất trong ngày lúc <b>{peak_h}h</b> (≈ {_vn(peak)} xe)",
             f"Tổng cả ngày ≈ <b>{_vn(int(day.sum()))}</b> lượt thuê"]
    if rainfall > 0:
        notes.append("Đang có mưa: nhu cầu giảm mạnh so với giờ khô ráo")
    items = "".join(f"<li>{n}</li>" for n in notes)
    scale = (f"Mức so với dữ liệu Seoul: thấp &lt; {_vn(Q25)} · trung bình &lt; {_vn(Q75)} · "
             f"cao &lt; {_vn(Q90)} · rất cao ≥ {_vn(Q90)} xe/giờ")
    return f"""
<div class="kq-card">
  <div class="kq-top">
    <div class="kq-main">
      <div class="kq-head">{WEEKDAY_VI[d.weekday()]}, {date_str.strip()} · {int(hour)}h ·
           {SEASON_VI[MONTH_TO_SEASON[d.month]]} · {day_type}</div>
      <div class="kq-num">{_vn(one)} <span>xe / giờ</span></div>
      <div class="kq-level" style="background:{bg};color:{fg}">{level}</div>
    </div>
    <ul class="kq-notes">{items}</ul>
  </div>
  <div class="kq-scale">{scale}</div>
</div>"""


def _chart(date_str, hour, day):
    hour = int(hour)
    fig, ax = plt.subplots(figsize=(9, 4.2))
    # Nền trong suốt để biểu đồ hợp cả chế độ sáng lẫn tối
    fig.patch.set_alpha(0)
    ax.set_facecolor("none")
    for a, b in ((7, 9), (17, 19)):                        # khung giờ cao điểm đi làm / tan tầm
        ax.axvspan(a - 0.5, b + 0.5, color=MUTED, alpha=0.08, lw=0)
    # Cùng một tông vàng đồng: giờ khác màu nhạt, giờ đang chọn màu đậm
    colors = [GOLD_DARK if h == hour else BAR_LIGHT for h in range(24)]
    ax.bar(range(24), day, color=colors, width=0.72)
    # Nhãn dạng thẻ nền đậm chữ trắng, cách đỉnh cột một khoảng để dễ đọc
    ax.annotate(f"{_vn(int(day[hour]))} xe", (hour, day[hour]), xytext=(0, 9), textcoords="offset points",
                ha="center", va="bottom", fontsize=9.5, color="white", fontweight="bold",
                bbox=dict(boxstyle="round,pad=0.35", fc=GOLD_DARK, ec="none"))
    ax.set_ylim(0, max(float(day.max()), 1.0) * 1.22)      # chừa khoảng trống phía trên cho nhãn
    ax.set_xticks(range(0, 24, 2))
    ax.set_xlim(-0.6, 23.6)
    ax.set_xlabel("Giờ trong ngày (vùng tô nhạt: giờ cao điểm 7–9h, 17–19h)", color=MUTED)
    ax.set_ylabel("Số xe dự báo", color=MUTED)
    ax.set_title(f"Dự báo 24 giờ ngày {date_str.strip()} (giữ nguyên thời tiết)", fontsize=11,
                 color=MUTED, loc="left")
    ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: _vn(int(v))))
    ax.tick_params(colors=MUTED, length=0)
    for s in ("top", "right", "left"):
        ax.spines[s].set_visible(False)
    ax.spines["bottom"].set_color(MUTED)
    ax.grid(axis="y", color=MUTED, alpha=0.2)
    ax.set_axisbelow(True)
    fig.tight_layout()
    return fig


def run(date_str, hour, temperature, humidity, wind_speed, visibility, dew_point,
        solar_radiation, rainfall, snowfall, holiday):
    """Trả về (thẻ kết quả HTML, biểu đồ 24 giờ)."""
    try:
        weather = (temperature, humidity, wind_speed, visibility, dew_point,
                   solar_radiation, rainfall, snowfall, holiday)
        # Giữ nguyên thời tiết, dự báo cả 24 giờ để thấy hình dạng nhu cầu trong ngày
        day = predict(_make_rows(date_str, range(24), *weather))
    except ValueError as e:
        raise gr.Error(f"Dữ liệu không hợp lệ (ngày phải có dạng dd/mm/yyyy): {e}")
    one = int(day[int(hour)])
    plt.close("all")
    return _card(date_str, hour, holiday, rainfall, one, day), _chart(date_str, hour, day)


THEME = gr.themes.Soft(
    primary_hue=gr.themes.Color(c50=GOLD_SOFT, c100="#F1E9D6", c200="#E5D5AF", c300="#D9C28A",
                                c400="#CFB271", c500=GOLD, c600="#B08F45", c700=GOLD_DARK,
                                c800="#6E5420", c900="#523F18", c950="#3A2C10", name="hr-gold"),
    secondary_hue="blue", neutral_hue="gray",
    font=[gr.themes.GoogleFont("Be Vietnam Pro"), "Arial", "sans-serif"],
).set(
    body_background_fill="#F3F4F6", body_background_fill_dark="#15171F",
    block_background_fill="#FFFFFF", block_background_fill_dark=INK,
    block_border_color=BORDER, block_border_color_dark="#2E3245",
    block_radius="12px", block_shadow="0 1px 2px rgba(17, 24, 39, 0.04)",
    block_title_background_fill="transparent", block_title_background_fill_dark="transparent",
    block_title_text_color="#4B5563", block_title_text_color_dark="#C9CDD6",
    block_title_padding="0", block_label_background_fill="transparent",
    block_label_background_fill_dark="transparent",
    block_label_text_color=MUTED, block_label_text_color_dark="#9CA3AF",
    slider_color=GOLD, slider_color_dark=GOLD,
    checkbox_background_color_selected=GOLD, checkbox_background_color_selected_dark=GOLD,
    checkbox_border_color_selected=GOLD, checkbox_border_color_selected_dark=GOLD,
)

CSS = f"""
.gradio-container {{max-width: 100% !important; padding: 0 20px !important;}}
#banner {{background: {INK}; border-radius: 12px; padding: 16px 24px; border-left: 5px solid {GOLD};}}
#banner h1 {{color: #FFFFFF; margin: 0 0 4px 0; font-size: 1.5rem; font-weight: 700;}}
#banner p {{color: #C9CDD6; margin: 0; font-size: 0.92rem;}}
#banner b {{color: {GOLD};}}
#inputs {{background: var(--block-background-fill) !important;}}
#inputs > .row, #inputs > div > .row {{border-bottom: 1px solid var(--border-color-primary);}}
.panel-title {{font-weight: 700; color: #374151; font-size: 0.95rem; padding: 2px 4px 0 4px;}}
.kq-card {{border-radius: 12px; padding: 16px 22px; background: {GOLD_SOFT}; border: 1px solid #EFE6D2;}}
.kq-top {{display: flex; flex-wrap: wrap; gap: 8px 32px; align-items: center;}}
.kq-main {{flex: 0 1 auto;}}
.kq-head {{color: #4B5563; font-weight: 600; font-size: 0.92rem;}}
.kq-num {{font-size: 3rem; font-weight: 800; color: #111827; line-height: 1.15; margin: 4px 0 6px 0;}}
.kq-num span {{font-size: 1.05rem; font-weight: 500; color: {MUTED};}}
.kq-level {{display: inline-block; font-weight: 700; border-radius: 999px; padding: 3px 14px;
            font-size: 0.88rem;}}
.kq-notes {{flex: 1 1 260px; margin: 0; padding-left: 18px; color: #374151; line-height: 1.7;}}
.kq-scale {{margin-top: 10px; font-size: 0.78rem; color: {MUTED};}}
#footer {{text-align: center; color: {MUTED}; font-size: 0.85rem; margin-top: 4px;}}
/* Chế độ tối (Settings → Theme → Dark) */
.dark .panel-title {{color: #D1D5DB;}}
.dark .kq-card {{background: #262A3B; border-color: #3A3F55;}}
.dark .kq-head {{color: #C9CDD6 !important;}}
.dark .kq-num {{color: #F9FAFB !important;}}
.dark .kq-num span {{color: #9CA3AF !important;}}
.dark .kq-notes {{color: #D1D5DB;}}
.dark .kq-scale, .dark #footer {{color: #9CA3AF;}}
"""

# (nhãn, ngày, giờ, nhiệt độ, độ ẩm, gió, tầm nhìn, điểm sương, bức xạ, mưa, tuyết, ngày lễ)
EXAMPLES = [
    ("Ngày làm việc mùa hè – 18h", "15/06/2018", 18, 24, 55, 1.5, 2000, 14, 0.5, 0, 0, False),
    ("Chủ nhật mùa hè – 15h", "17/06/2018", 15, 27, 50, 2.0, 2000, 15.5, 2.0, 0, 0, False),
    ("Trời mưa – 18h", "15/06/2018", 18, 22, 90, 2.5, 800, 20, 0.1, 5, 0, False),
    ("Mùa đông – 8h sáng", "10/01/2018", 8, -8, 40, 1.5, 2000, -19, 0.0, 0, 0, False),
    ("Ngày lễ (03/10) – 14h", "03/10/2018", 14, 18, 55, 1.5, 2000, 9, 1.5, 0, 0, True),
]

with gr.Blocks(title="Dự báo thuê xe đạp – Nhóm 10", fill_width=True) as demo:
    gr.HTML("<h1>🚲 Dự báo nhu cầu thuê xe đạp công cộng theo giờ</h1>"
            "<p>Mô hình <b>Stacking</b> (Rừng ngẫu nhiên + Gradient Boosting + Ridge) huấn luyện trên dữ liệu "
            "Seoul Bike Sharing (UCI) · RMSE <b>173</b> xe/giờ, R² <b>0,928</b> trên tập kiểm thử</p>",
            elem_id="banner")

    # Ô kết quả tạo trước (render=False) để phần "Tình huống mẫu" ở cột trái tham chiếu được
    out_card = gr.HTML(render=False)
    out_plot = gr.Plot(show_label=False, render=False)

    # Hai cột cao bằng nhau: trái = toàn bộ thông số (lưới 2 cột), phải = kết quả + biểu đồ
    with gr.Row(equal_height=True):
        with gr.Column(scale=5, min_width=360):
            with gr.Group(elem_id="inputs"):
                gr.HTML("<div class='panel-title'>⚙️ Thông số đầu vào</div>")
                with gr.Row():
                    date_in = gr.Textbox(label="Ngày (dd/mm/yyyy)", value="15/06/2018")
                    hour_in = gr.Slider(0, 23, value=18, step=1, label="Giờ")
                with gr.Row():
                    temp_in = gr.Slider(-20, 40, value=24, step=0.5, label="Nhiệt độ (°C)")
                    hum_in = gr.Slider(0, 100, value=55, step=1, label="Độ ẩm (%)")
                with gr.Row():
                    rain_in = gr.Slider(0, 35, value=0, step=0.5, label="Lượng mưa (mm)")
                    snow_in = gr.Slider(0, 9, value=0, step=0.1, label="Lượng tuyết (cm)")
                with gr.Row():
                    wind_in = gr.Slider(0, 8, value=1.5, step=0.1, label="Tốc độ gió (m/s)")
                    vis_in = gr.Slider(0, 2000, value=2000, step=10, label="Tầm nhìn (đơn vị 10 m)")
                with gr.Row():
                    dew_in = gr.Slider(-30, 30, value=14, step=0.5, label="Nhiệt độ điểm sương (°C)")
                    solar_in = gr.Slider(0, 3.6, value=0.5, step=0.05, label="Bức xạ mặt trời (MJ/m²)")
                holiday_in = gr.Checkbox(label="Ngày lễ (ngày nghỉ lễ chính thức của Hàn Quốc)")
            inputs = [date_in, hour_in, temp_in, hum_in, wind_in, vis_in, dew_in,
                      solar_in, rain_in, snow_in, holiday_in]
            outputs = [out_card, out_plot]
            gr.Examples(examples=[list(e[1:]) for e in EXAMPLES], example_labels=[e[0] for e in EXAMPLES],
                        inputs=inputs, outputs=outputs, fn=run, run_on_click=True, cache_examples=False,
                        label="Tình huống mẫu – bấm để xem ngay")
        with gr.Column(scale=7, min_width=360):
            out_card.render()
            out_plot.render()

    gr.HTML("Nhóm 10 – Lớp 68PM2 · Học phần Học máy (608807) · Trường Đại học Xây dựng Hà Nội · "
            "GVHD: Thầy Đào Việt Cường", elem_id="footer")

    # Tự dự báo khi mở trang và mỗi khi thay đổi đầu vào (không cần nút bấm)
    triggers = [date_in.submit, date_in.blur, holiday_in.change] + \
               [s.release for s in (hour_in, temp_in, hum_in, rain_in, wind_in, vis_in, dew_in, solar_in, snow_in)]
    gr.on(triggers=triggers, fn=run, inputs=inputs, outputs=outputs, trigger_mode="always_last",
          show_progress="minimal")
    demo.load(run, inputs=inputs, outputs=outputs)

if __name__ == "__main__":
    load_model()          # báo lỗi sớm nếu chưa có file .joblib
    demo.launch(theme=THEME, css=CSS, footer_links=["api", "gradio", "settings"])
