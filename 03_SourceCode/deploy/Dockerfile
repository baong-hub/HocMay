# Web demo Gradio – Dự báo nhu cầu thuê xe đạp (Nhóm 10)
# Build từ thư mục 03_SourceCode:  docker compose -f deploy/docker-compose.yml up -d --build
FROM python:3.14-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    MPLBACKEND=Agg \
    GRADIO_SERVER_NAME=0.0.0.0 \
    GRADIO_SERVER_PORT=7860 \
    GRADIO_ANALYTICS_ENABLED=False

WORKDIR /app
COPY deploy/requirements-web.txt .
RUN pip install --no-cache-dir -r requirements-web.txt

# chỉ chép phần cần cho suy luận: mã nguồn + mô hình đã huấn luyện
COPY src/ src/
COPY models/ models/
COPY predict.py app.py ./

RUN useradd --create-home appuser && chown -R appuser /app
USER appuser

EXPOSE 7860
HEALTHCHECK --interval=30s --timeout=5s --start-period=60s --retries=3 \
  CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:7860/', timeout=4)"
CMD ["python", "app.py"]
