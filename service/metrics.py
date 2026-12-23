"""Метрики для Prometheus: /metrics.

- estate_http_requests_total{endpoint,status} — запросы по кодам ответа (доля 5xx);
- estate_request_latency_seconds{endpoint} — гистограмма времени ответа (p95);
- estate_predicted_price_rub — гистограмма прогнозов;
- estate_feature_psi{feature} — дрейф признака относительно train, считается при каждом сборе.
"""
import time

from flask import Response, g, request
from prometheus_client import (
    CONTENT_TYPE_LATEST, CollectorRegistry, Counter, Histogram, generate_latest,
)
from prometheus_client.core import GaugeMetricFamily

from service import monitoring

TRACKED = {"/api/numbers": "predict", "/api/numbers/batch": "batch", "/api/chat": "chat"}


class DriftCollector:
    def __init__(self, storage, reference):
        self.storage = storage
        self.reference = reference  # функция: эталон текущей модели (меняется при reload)

    def collect(self):
        gauge = GaugeMetricFamily("estate_feature_psi", "PSI признака относительно train", labels=["feature"])
        reference = self.reference()
        if reference:
            for row in monitoring.drift(self.storage.recent(limit=1000), reference):
                if row["psi"] is not None:
                    gauge.add_metric([row["feature"]], row["psi"])
        yield gauge


def init_metrics(app, storage, reference):
    registry = CollectorRegistry()
    requests = Counter(
        "estate_http_requests_total", "Запросы к API", ["endpoint", "status"], registry=registry,
    )
    latency = Histogram(
        "estate_request_latency_seconds", "Время ответа API", ["endpoint"], registry=registry,
        buckets=(0.005, 0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1, 2.5, 5),
    )
    price = Histogram(
        "estate_predicted_price_rub", "Прогнозы цены", registry=registry,
        buckets=(5e6, 8e6, 10e6, 12e6, 15e6, 20e6, 30e6, 50e6, 100e6),
    )
    registry.register(DriftCollector(storage, reference))

    @app.before_request
    def start_timer():
        g.started = time.perf_counter()

    @app.after_request
    def record(response):
        endpoint = TRACKED.get(request.path)
        if endpoint:
            requests.labels(endpoint, str(response.status_code)).inc()
            latency.labels(endpoint).observe(time.perf_counter() - g.started)
        return response

    @app.get("/metrics")
    def metrics():
        return Response(generate_latest(registry), mimetype=CONTENT_TYPE_LATEST)

    return price
