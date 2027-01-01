
FROM python:3.12-slim

WORKDIR /app

# Install frontend dependencies
COPY frontend/requirements.txt .
RUN pip install --no-cache-dir --only-binary=:all: \
    -r requirements.txt
# Copy Streamlit application
COPY frontend/ .

# Expose Streamlit port
EXPOSE 8501

# Start Streamlit
CMD ["streamlit", "run", "app.py", "--server.address=0.0.0.0", "--server.port=8501"]
