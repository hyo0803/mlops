import pytest

from service.app import create_app
from tests.conftest import AUTH


def test_health_and_ready(client):
    assert client.get("/health").json == {"status": "ok", "model_version": "test-v1"}
    assert client.get("/ready").json["status"] == "ready"


def test_form_page(client):
    html = client.get("/").get_data(as_text=True)
    assert "Оценка стоимости квартиры" in html


def test_predict_requires_token(client, flat):
    assert client.post("/api/numbers", json=flat).status_code == 401
    wrong = {"Authorization": "Bearer wrong"}
    assert client.post("/api/numbers", json=flat, headers=wrong).status_code == 401


def test_predict_returns_price(client, flat, storage):
    resp = client.post("/api/numbers", json=flat, headers=AUTH)
    assert resp.status_code == 200
    body = resp.json
    assert body["status"] == "success"
    assert isinstance(body["data"], int)
    assert body["data"] == 15_000_000
    assert body["model_version"] == "test-v1"
    log = storage.recent()[0]
    assert log["status_code"] == 200
    assert log["features"]["area"] == 54.0


def test_kitchen_area_is_optional(client, flat):
    flat.pop("kitchen_area")
    assert client.post("/api/numbers", json=flat, headers=AUTH).status_code == 200


@pytest.mark.parametrize("change", [
    {"level": 20},                 # этаж выше этажности
    {"kitchen_area": 60.0},        # кухня больше квартиры
    {"geo_lat": 59.9},             # не Москва
    {"area": "много"},
    {"unknown_field": 1},
])
def test_invalid_input_returns_400_and_is_logged(client, flat, storage, change):
    resp = client.post("/api/numbers", json={**flat, **change}, headers=AUTH)
    assert resp.status_code == 400
    assert resp.json["status"] == "error"
    assert storage.recent()[0]["status_code"] == 400


def test_empty_body_returns_400(client):
    assert client.post("/api/numbers", data="not json", headers=AUTH).status_code == 400


def test_model_error_returns_500_and_is_logged(broken_client, flat, storage):
    resp = broken_client.post("/api/numbers", json=flat, headers=AUTH)
    assert resp.status_code == 500
    assert storage.recent()[0]["status_code"] == 500


def test_batch(client, flat):
    resp = client.post("/api/numbers/batch", json={"rows": [flat, flat]}, headers=AUTH)
    assert resp.status_code == 200
    assert resp.json["data"] == [15_000_000, 15_000_000]
    assert client.post("/api/numbers/batch", json={"rows": []}, headers=AUTH).status_code == 400


def test_dashboard_shows_metrics(client, flat):
    for _ in range(3):
        client.post("/api/numbers", json=flat, headers=AUTH)
    client.post("/api/numbers", json={**flat, "level": 99}, headers=AUTH)
    html = client.get("/dashboard").get_data(as_text=True)
    assert "latency p95" in html
    assert "Дрейф входных данных" in html
    assert "test-v1" in html


def test_default_token_is_rejected(storage):
    from tests.conftest import FixedPipeline
    from service.model import ModelBundle
    bundle = ModelBundle(FixedPipeline(), {}, "v")
    with pytest.raises(RuntimeError):
        create_app(config={"APP_TOKEN": "change_me"}, model_bundle=bundle, storage=storage)


def test_prometheus_metrics(client, flat):
    for _ in range(35):
        client.post("/api/numbers", json=flat, headers=AUTH)
    client.post("/api/numbers", json={**flat, "level": 99}, headers=AUTH)
    text = client.get("/metrics").get_data(as_text=True)
    assert 'estate_http_requests_total{endpoint="predict",status="200"} 35.0' in text
    assert 'estate_http_requests_total{endpoint="predict",status="400"} 1.0' in text
    assert "estate_request_latency_seconds_bucket" in text
    assert "estate_predicted_price_rub_count 35.0" in text
    assert 'estate_feature_psi{feature="area"}' in text


def test_reload_swaps_model(storage, flat, monkeypatch):
    import numpy as np

    from service import app as app_module
    from service.model import ModelBundle
    from tests.conftest import FixedPipeline, make_app

    class Cheaper:
        def predict(self, frame):
            return np.full(len(frame), np.log1p(9_000_000))

    client = make_app(storage, FixedPipeline()).test_client()
    monkeypatch.setattr(app_module, "load_model", lambda *a, **k: ModelBundle(Cheaper(), {}, "v-new"))
    assert client.post("/admin/reload").status_code == 401
    resp = client.post("/admin/reload", headers=AUTH)
    assert resp.json["data"] == {"before": "test-v1", "after": "v-new"}
    assert client.post("/api/numbers", json=flat, headers=AUTH).json["data"] == 9_000_000


def test_reload_failure_keeps_old_model(storage, flat, monkeypatch):
    from service import app as app_module
    from tests.conftest import FixedPipeline, make_app

    client = make_app(storage, FixedPipeline()).test_client()

    def boom(*a, **k):
        raise FileNotFoundError("нет модели")

    monkeypatch.setattr(app_module, "load_model", boom)
    assert client.post("/admin/reload", headers=AUTH).status_code == 500
    assert client.post("/api/numbers", json=flat, headers=AUTH).json["data"] == 15_000_000
