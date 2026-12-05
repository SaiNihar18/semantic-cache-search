FROM python:3.12-slim

WORKDIR /app

# Copy requirement files first to leverage Docker build cache
COPY requirements.txt .

# Only the runtime libraries: no PyTorch, so the image and memory stay small
RUN pip install --no-cache-dir -r requirements.txt

# Download the model while building, so startup needs no network
COPY src/config.py src/
COPY pipeline/__init__.py pipeline/download_model.py pipeline/
RUN python -m pipeline.download_model

# Copy the rest of the application
COPY . .

# Expose default port
EXPOSE 8000

# Run the FastAPI app using Uvicorn (binds to Render's dynamic $PORT or 8000 locally)
CMD sh -c "uvicorn api.main:app --host 0.0.0.0 --port ${PORT:-8000}"
