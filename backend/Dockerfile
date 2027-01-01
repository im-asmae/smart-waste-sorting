FROM python:3.12-slim

WORKDIR /app

RUN apt-get update && apt-get install -y --no-install-recommends \
    libgomp1 \
    && rm -rf /var/lib/apt/lists/*

COPY backend/requirements.txt .

RUN pip install --no-cache-dir --only-binary=:all: \
    -r requirements.txt

RUN pip install --no-cache-dir --only-binary=:all: \
    torch==2.14.1 torchvision==0.29.1 \
    --index-url https://download.pytorch.org/whl/cpu
    
# Copy application and model
COPY backend/ ./backend/
COPY ml/models/best_mobilenetv3.pth ./ml/models/best_mobilenetv3.pth

RUN useradd --create-home --uid 10001 appuser
USER appuser

# Expose API port
EXPOSE 8000

# Start FastAPI
CMD ["uvicorn", "backend.app.main:app", "--host", "0.0.0.0", "--port", "8000"]
