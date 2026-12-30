FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    LT_CONFIG_FILE=/app/languagetool.config

WORKDIR /app

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY ti_languagetool ./ti_languagetool
COPY data ./data
COPY ui ./ui
COPY languagetool.config ./languagetool.config

EXPOSE 8080

CMD ["sh", "-c", "uvicorn ti_languagetool.api.main:app --host 0.0.0.0 --port ${PORT:-8010}"]
