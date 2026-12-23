"""Flask-сервис оценки цены квартиры.

    python -m service.app            # локально, http://127.0.0.1:5050
    docker compose up --build        # сервис + PostgreSQL, http://127.0.0.1:8000
"""
import logging
import os
import secrets
import time
import uuid

import numpy as np
import pandas as pd
from dotenv import load_dotenv
from flask import Flask, jsonify, render_template, request
from flask_cors import CORS
from flask_httpauth import HTTPTokenAuth
from pydantic import ValidationError

from estate.data.schema import FEATURES
from service import chat, monitoring
from service.contracts import BatchRequest, Features
from service.metrics import init_metrics
from service.model import load_model
from service.storage import Storage

load_dotenv()
logging.basicConfig(level=logging.INFO, format="[%(asctime)s] %(levelname)s %(name)s: %(message)s")

DEFAULTS = {
    "APP_TOKEN": None,
    "MODEL_PATH": "artifact/model.joblib",
    "MLFLOW_MODEL_NAME": None,
    "MLFLOW_MODEL_ALIAS": "champion",
    "MLFLOW_TRACKING_URI": None,
    "DATABASE_URL": "sqlite:///service/predictions.db",
    "ORIGIN": "http://localhost:5050",
    "LISTINGS_CSV": "data/interim/cian.csv",
}


class ModelState:
    """Текущая модель; заменяется целиком при /admin/reload (атомарно для потоков)."""

    def __init__(self, bundle):
        self.bundle = bundle


def validation_message(exc):
    return "; ".join(
        f"{'.'.join(map(str, e['loc'])) or 'запрос'}: {e['msg']}" for e in exc.errors()
    )


def create_app(config=None, model_bundle=None, storage=None):
    app = Flask(__name__)
    app.config.update({k: os.getenv(k, v) for k, v in DEFAULTS.items()})
    app.config["MAX_CONTENT_LENGTH"] = 1_048_576
    app.config.update(config or {})

    token = app.config["APP_TOKEN"]
    if not token or token == "change_me":
        raise RuntimeError("задайте APP_TOKEN в .env (значение из .env.example не подходит)")

    CORS(app, resources={r"/api/*": {"origins": app.config["ORIGIN"]}})
    auth = HTTPTokenAuth(scheme="Bearer")

    @auth.verify_token
    def verify_token(value):
        return "user" if value and secrets.compare_digest(value, token) else None

    @auth.error_handler
    def auth_error(status):
        return jsonify({"status": "error", "data": "нужен заголовок Authorization: Bearer <token>"}), status

    def fresh_model():
        """Champion из MLflow, а если реестр недоступен — локальный artifact/model.joblib."""
        name = app.config["MLFLOW_MODEL_NAME"]
        if name:
            try:
                return load_model(None, name, app.config["MLFLOW_MODEL_ALIAS"],
                                  app.config["MLFLOW_TRACKING_URI"])
            except Exception as exc:  # noqa: BLE001
                app.logger.warning("MLflow недоступен (%s), беру локальную модель", exc)
        return load_model(app.config["MODEL_PATH"])

    state = ModelState(model_bundle or fresh_model())
    store = storage or Storage(app.config["DATABASE_URL"])
    app.logger.info("model %s loaded", state.bundle.version)
    price_metric = init_metrics(app, store, lambda: state.bundle.metadata.get("reference"))

    def predict_prices(rows):
        frame = pd.DataFrame(rows).reindex(columns=FEATURES)
        return np.expm1(state.bundle.pipeline.predict(frame)).astype(float)

    listings = chat.load_listings(app.config["LISTINGS_CSV"])
    app.logger.info("chat: %d объявлений Циана с координатами", len(listings))

    @app.post("/api/chat")
    @auth.login_required
    def chat_endpoint():
        body = request.get_json(silent=True) or {}
        question = str(body.get("question") or "").strip()
        if not question:
            return jsonify({"status": "error", "data": "пустой вопрос"}), 400
        if len(question) > 500:
            return jsonify({"status": "error", "data": "вопрос длиннее 500 символов"}), 400
        try:
            result = chat.ask(question, listings, predict_prices)
        except chat.ChatUnavailable as exc:
            app.logger.warning("chat unavailable: %s", exc)
            return jsonify({"status": "error", "data": str(exc)}), 503
        except Exception:
            app.logger.exception("chat failed")
            return jsonify({"status": "error", "data": "ошибка чата"}), 500
        return jsonify({"status": "success", "data": result})

    @app.get("/")
    def index():
        return render_template("index.html")

    @app.get("/health")
    def health():
        return {"status": "ok", "model_version": state.bundle.version}

    @app.get("/ready")
    def ready():
        if not callable(getattr(state.bundle.pipeline, "predict", None)):
            return {"status": "error", "data": "модель не загружена"}, 503
        return {"status": "ready", "model_version": state.bundle.version}

    @app.post("/api/numbers")
    @auth.login_required
    def predict():
        request_id = str(uuid.uuid4())
        body = request.get_json(silent=True)
        try:
            features = Features.model_validate(body).model_dump(mode="json")
        except ValidationError as exc:
            msg = validation_message(exc)
            store.save(request_id, "predict", state.bundle.version, 400,
                       features=body if isinstance(body, dict) else None, error=msg)
            return jsonify({"status": "error", "data": msg, "request_id": request_id}), 400

        started = time.perf_counter()
        try:
            price = float(predict_prices([features])[0])
        except Exception as exc:
            latency = (time.perf_counter() - started) * 1000
            app.logger.exception("prediction failed %s", request_id)
            store.save(request_id, "predict", state.bundle.version, 500, latency, features, error=str(exc))
            return jsonify({"status": "error", "data": "ошибка модели", "request_id": request_id}), 500

        latency = round((time.perf_counter() - started) * 1000, 2)
        store.save(request_id, "predict", state.bundle.version, 200, latency, features, price)
        price_metric.observe(price)
        return jsonify({"status": "success", "data": round(price), "model_version": state.bundle.version,
                        "request_id": request_id, "latency_ms": latency})

    @app.post("/api/numbers/batch")
    @auth.login_required
    def predict_batch():
        request_id = str(uuid.uuid4())
        try:
            batch = BatchRequest.model_validate(request.get_json(silent=True))
        except ValidationError as exc:
            msg = validation_message(exc)
            store.save(request_id, "batch", state.bundle.version, 400, error=msg)
            return jsonify({"status": "error", "data": msg, "request_id": request_id}), 400

        rows = [r.model_dump(mode="json") for r in batch.rows]
        started = time.perf_counter()
        try:
            prices = predict_prices(rows)
        except Exception as exc:
            app.logger.exception("batch prediction failed %s", request_id)
            store.save(request_id, "batch", state.bundle.version, 500, error=str(exc))
            return jsonify({"status": "error", "data": "ошибка модели", "request_id": request_id}), 500
        latency = round((time.perf_counter() - started) * 1000, 2)
        store.save(request_id, "batch", state.bundle.version, 200, latency, price=float(prices.mean()))
        for p in prices:
            price_metric.observe(p)
        return jsonify({"status": "success", "data": [round(p) for p in prices],
                        "model_version": state.bundle.version, "request_id": request_id,
                        "latency_ms": latency})

    @app.post("/admin/reload")
    @auth.login_required
    def reload_model():
        """Перечитать модель (вызывает estate.update после смены champion)."""
        old = state.bundle.version
        try:
            state.bundle = fresh_model()
        except Exception as exc:  # noqa: BLE001
            app.logger.exception("reload failed")
            return jsonify({"status": "error", "data": f"модель не перезагружена: {exc}",
                            "model_version": old}), 500
        app.logger.info("model reloaded: %s -> %s", old, state.bundle.version)
        return jsonify({"status": "success", "data": {"before": old, "after": state.bundle.version}})

    @app.get("/dashboard")
    def dashboard():
        records = store.recent(limit=1000)
        return render_template(
            "dash.html",
            stats=monitoring.summary(records),
            drift=monitoring.drift(records, state.bundle.metadata.get("reference")),
            records=records[:50],
            model_version=state.bundle.version,
            psi_warn=monitoring.PSI_WARN,
            psi_alert=monitoring.PSI_ALERT,
        )

    return app


if __name__ == "__main__":
    create_app().run(host="127.0.0.1", port=5050)
