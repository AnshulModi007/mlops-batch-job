# ---------- Stage: build & run ----------
FROM python:3.9-slim

LABEL maintainer="Anshul Modi"
LABEL description="MLOps batch job — rolling mean signal generator"

# Prevent .pyc files and enable unbuffered output for real-time logs
ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1

WORKDIR /app

# Install dependencies first (layer caching)
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Copy application and data files
COPY run.py .
COPY config.yaml .
COPY data.csv .

# Default command — matches the required CLI signature
CMD ["python", "run.py", \
     "--input",    "data.csv", \
     "--config",   "config.yaml", \
     "--output",   "metrics.json", \
     "--log-file", "run.log"]
