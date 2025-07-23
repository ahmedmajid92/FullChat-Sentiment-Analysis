# Use Python 3.10 slim image as base
FROM python:3.10-slim

# Set environment variables
ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    TRANSFORMERS_CACHE=/app/cache \
    HF_HOME=/app/cache \
    TORCH_DEVICE=cpu

# Set work directory
WORKDIR /app

# Install system dependencies
RUN apt-get update && apt-get install -y \
    gcc \
    g++ \
    && rm -rf /var/lib/apt/lists/*

# Create cache directory
RUN mkdir -p /app/cache

# Copy requirements first for better caching
COPY requirements.txt .

# Install Python dependencies
RUN pip install --no-cache-dir -r requirements.txt

# Copy the entire application
COPY . .

# Create necessary directories
RUN mkdir -p logs feedback

# Expose ports for different services
EXPOSE 7860 8000

# Create a startup script
RUN echo '#!/bin/bash\n\
echo "🐳 Starting Chat Sentiment Analysis System in Docker..."\n\
echo "Available services:"\n\
echo "  - CLI: python src/main.py"\n\
echo "  - Web Interface: python web_interface.py (port 7860)"\n\
echo "  - REST API: python api/main.py (port 8000)"\n\
echo ""\n\
if [ "$1" = "web" ]; then\n\
    echo "🌐 Starting Web Interface on port 7860..."\n\
    python web_interface.py\n\
elif [ "$1" = "api" ]; then\n\
    echo "🔗 Starting REST API on port 8000..."\n\
    python api/main.py\n\
elif [ "$1" = "cli" ]; then\n\
    echo "🖥️ Running CLI analysis..."\n\
    python src/main.py\n\
elif [ "$1" = "test" ]; then\n\
    echo "🧪 Running tests..."\n\
    python -m pytest tests/ -v\n\
else\n\
    echo "Please specify a service: web, api, cli, or test"\n\
    echo "Example: docker run -p 8000:8000 sentiment-analysis api"\n\
fi' > /app/start.sh && chmod +x /app/start.sh

# Default command
CMD ["/app/start.sh", "api"]