"""Web demo bằng Gradio: nhập thời tiết + thời gian → số xe dự báo và biểu đồ 24 giờ.

Chạy:  python app.py      (mở http://127.0.0.1:7860)
"""
from __future__ import annotations

from datetime import datetime

import gradio as gr
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402

from predict import load_model, predict  # noqa: E402
from src import config  # noqa: E402

MONTH_TO_SEASON = {12: "Winter", 1: "Winter", 2: "Winter", 3: "Spring", 4: "Spring", 5: "Spring",
                   6: "Summer", 7: "Summer", 8: "Summer", 9: "Autumn", 10: "Autumn", 11: "Autumn"}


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


def run(date_str, hour, temperature, humidity, wind_speed, visibility, dew_point,
        solar_radiation, rainfall, snowfall, holiday):
    try:
        weather = (temperature, humidity, wind_speed, visibility, dew_point,
                   solar_radiation, rainfall, snowfall, holiday)
        one = predict(_make_rows(date_str, [int(hour)], *weather))[0]
        # Giữ nguyên thời tiết, quét 24 giờ để thấy hình dạng nhu cầu trong ngày
        day = predict(_make_rows(date_str, range(24), *weather))
    except ValueError as e:
        raise gr.Error(f"Dữ liệu không hợp lệ: {e}")

    fig, ax = plt.subplots(figsize=(8, 3.5))
    ax.plot(range(24), day, marker="o")
    ax.axvline(int(hour), color="red", ls="--", lw=1)
    ax.set(xlabel="Giờ trong ngày", ylabel="Số xe dự báo", xticks=range(0, 24, 2),
           title=f"Dự báo theo giờ ngày {date_str} (giữ nguyên thời tiết)")
    fig.tight_layout()
    return f"{one:,} xe".replace(",", "."), fig   # dấu chấm phân cách nghìn kiểu Việt Nam


with gr.Blocks(title="Dự báo thuê xe đạp – Nhóm 10") as demo:
    gr.Markdown("## Dự báo nhu cầu thuê xe đạp công cộng theo giờ\n"
                "Mô hình huấn luyện trên dữ liệu Seoul Bike Sharing (UCI). Nhóm 10 – Học máy.")
    with gr.Row():
        with gr.Column():
            date_in = gr.Textbox(label="Ngày (dd/mm/yyyy)", value="15/06/2018")
            hour_in = gr.Slider(0, 23, value=18, step=1, label="Giờ")
            holiday_in = gr.Checkbox(label="Ngày lễ")
            temp_in = gr.Slider(-20, 40, value=24, step=0.5, label="Nhiệt độ (°C)")
            hum_in = gr.Slider(0, 100, value=55, step=1, label="Độ ẩm (%)")
            wind_in = gr.Slider(0, 8, value=1.5, step=0.1, label="Tốc độ gió (m/s)")
            vis_in = gr.Slider(0, 2000, value=2000, step=10, label="Tầm nhìn (10m)")
            dew_in = gr.Slider(-30, 30, value=14, step=0.5, label="Nhiệt độ điểm sương (°C)")
            solar_in = gr.Slider(0, 3.6, value=0.5, step=0.05, label="Bức xạ mặt trời (MJ/m2)")
            rain_in = gr.Slider(0, 35, value=0, step=0.5, label="Lượng mưa (mm)")
            snow_in = gr.Slider(0, 9, value=0, step=0.1, label="Tuyết (cm)")
            btn = gr.Button("Dự báo", variant="primary")
        with gr.Column():
            out_num = gr.Label(label="Số xe dự báo trong giờ đã chọn")
            out_plot = gr.Plot(label="Biểu đồ 24 giờ")

    btn.click(run, inputs=[date_in, hour_in, temp_in, hum_in, wind_in, vis_in, dew_in,
                           solar_in, rain_in, snow_in, holiday_in],
              outputs=[out_num, out_plot])

if __name__ == "__main__":
    load_model()          # báo lỗi sớm nếu chưa có file .joblib
    demo.launch()
