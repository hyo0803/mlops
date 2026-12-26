FROM python:3.12-slim
WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
COPY collector collector
ENV DATA_DIR=/data
EXPOSE 8100
CMD ["python", "-m", "collector", "serve", "--host", "0.0.0.0"]
