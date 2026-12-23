FROM python:3.12-slim
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 STREAMLIT_BROWSER_GATHER_USAGE_STATS=false TESSDATA_DIR=/usr/share/tesseract-ocr/5/tessdata
WORKDIR /app
RUN apt-get update && apt-get install -y --no-install-recommends fonts-dejavu-core libgomp1 tesseract-ocr-eng tesseract-ocr-vie && rm -rf /var/lib/apt/lists/*
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt && useradd -m -u 10001 gluco
COPY . .
RUN test ! -e .env && test ! -e data/processed && test ! -e data/pdf && test ! -e .streamlit/secrets.toml && mkdir -p logs data/processed models && chown gluco logs data/processed
USER gluco
CMD ["streamlit","run","app.py","--server.address=0.0.0.0","--server.headless=true"]
