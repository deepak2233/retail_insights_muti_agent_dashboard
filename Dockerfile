FROM python:3.12-slim
WORKDIR /app
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 \
    STREAMLIT_SERVER_ADDRESS=0.0.0.0 STREAMLIT_SERVER_HEADLESS=true \
    AUTH_REQUIRED=true

COPY requirements.txt .
RUN python -m pip install --no-cache-dir -r requirements.txt && \
    python -m pip check && \
    useradd --create-home --uid 10001 retail && mkdir /app/data

COPY agents/ agents/
COPY utils/ utils/
COPY app.py config.py ./
COPY .streamlit/config.toml .streamlit/config.toml
USER retail
EXPOSE 8501
HEALTHCHECK --interval=30s --timeout=5s --start-period=30s --retries=3 \
    CMD ["python", "-c", "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8501/_stcore/health',timeout=3).close()"]
CMD ["python", "-m", "streamlit", "run", "app.py", "--server.port=8501"]
