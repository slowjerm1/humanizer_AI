FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1

WORKDIR /app

COPY pyproject.toml README.md LICENSE ./
COPY ai_engine ./ai_engine
COPY detection_engine ./detection_engine
COPY document_processing ./document_processing
COPY backend ./backend
COPY frontend ./frontend
COPY training ./training

RUN pip install -e '.[ml]'

RUN mkdir -p data storage models

EXPOSE 8000

CMD ["uvicorn", "backend.app.main:app", "--host", "0.0.0.0", "--port", "8000"]