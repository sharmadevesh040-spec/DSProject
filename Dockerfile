FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    HF_HOME=/app/.cache/huggingface \
    STREAMLIT_SERVER_HEADLESS=true

WORKDIR /app

# System libraries needed for OpenCV / Pillow / build tools
RUN apt-get update && apt-get install -y --no-install-recommends \
    libgl1 \
    libglib2.0-0 \
    git \
    && rm -rf /var/lib/apt/lists/*

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY . .

# Create writable directories for runtime DB, cache, and Hugging Face Space user ID (1000)
RUN mkdir -p /app/db /app/data/cache /app/data/artifacts /app/.cache/huggingface \
    && chmod -R 777 /app/db /app/data /app/.cache

EXPOSE 7860

CMD ["sh", "-c", "uvicorn app.api:app --host 127.0.0.1 --port 8000 & exec streamlit run app/streamlit_app.py --server.port 7860 --server.address 0.0.0.0 --server.headless true"]
