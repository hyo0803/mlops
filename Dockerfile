FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1

WORKDIR /app

COPY requirements-service.txt .
RUN pip install -r requirements-service.txt

COPY estate/ estate/
COPY service/ service/
# Один процесс с потоками: счётчики Prometheus живут в памяти процесса
# Модель берётся из DVC: перед сборкой выполните `dvc pull`
COPY artifact/ artifact/

RUN useradd --create-home app && chown -R app /app
USER app

EXPOSE 8000
HEALTHCHECK --interval=30s --timeout=3s CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/health')"

CMD ["gunicorn", "--bind", "0.0.0.0:8000", "--workers", "1", "--threads", "4", "service.app:create_app()"]
