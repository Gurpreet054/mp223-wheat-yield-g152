FROM python:3.12-slim

WORKDIR /app

# Prevent Python from writing .pyc files to disc and enable unbuffered logging
ENV PYTHONDONTWRITEBYTECODE=1
ENV PYTHONUNBUFFERED=1

# Copy requirements file first to take advantage of Docker layer caching
COPY requirements.txt .

# Install dependencies before copying application code
RUN pip install --no-cache-dir -r requirements.txt

# Copy application code, trained champion model, and src modules
COPY app/ ./app/
COPY models/ ./models/
COPY src/ ./src/

# Expose port 8000
EXPOSE 8000

# Run Uvicorn on 0.0.0.0:8000
CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000"]
