# Start from a lightweight official Python 3.12 image ("slim" removes extra OS clutter).
FROM python:3.12-slim

# PYTHONDONTWRITEBYTECODE=1 -> avoids writing extra __pycache__/*.pyc files inside the container.
# PYTHONUNBUFFERED=1        -> prints logs immediately to `docker compose logs` instead of buffering.
# NLP_PIPELINE_PATH         -> points our backend service directly to the core NLP script.
ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    NLP_PIPELINE_PATH=/app/Cleaning&Normalizing.py

# Set /app as the active working folder for all commands below.
WORKDIR /app

# Copy ONLY requirements.txt first and install packages BEFORE copying our Python code.
# Why? Docker caches each step! If our Python code changes later, Docker skips reinstalling FastAPI.
COPY backend/requirements.txt /app/backend/requirements.txt
RUN pip install --no-cache-dir -r /app/backend/requirements.txt

# Now copy the core NLP pipeline and our backend API folder into /app.
COPY Cleaning&Normalizing.py /app/Cleaning&Normalizing.py
COPY backend /app/backend

# Security best practice: create a normal non-root user ("appuser") instead of running as root.
RUN useradd --create-home --shell /usr/sbin/nologin appuser && \
    chown -R appuser:appuser /app
USER appuser

# Document that the app listens on port 8000 inside the container.
EXPOSE 8000

# Built-in Docker health check (mirrors docker-compose.yml when running the image standalone).
HEALTHCHECK --interval=15s --timeout=5s --start-period=5s --retries=3 \
    CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/api/health')"

# Start the FastAPI app using Uvicorn. 0.0.0.0 means "accept connections from outside this container".
CMD ["uvicorn", "backend.app:app", "--host", "0.0.0.0", "--port", "8000"]
