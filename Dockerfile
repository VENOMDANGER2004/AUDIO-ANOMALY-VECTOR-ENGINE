FROM python:3.12-slim
RUN apt-get update && apt-get install -y --no-install-recommends ffmpeg && rm -rf /var/lib/apt/lists/*
WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
COPY main.py worker.py ./
COPY engine engine
COPY web web
RUN useradd --create-home app && mkdir -p /models /uploads && chown app /models /uploads
USER app
