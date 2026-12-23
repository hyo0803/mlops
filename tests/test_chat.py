import pandas as pd

from service import chat
from tests.conftest import AUTH

DOC = {"id": "42", "url": "https://domclick.ru/card/sale__flat__42", "address": "Москва, Тверская ул., 1",
       "rooms": 2, "area": 54.0, "floor": 7, "total_floors": 17, "price": 12_000_000, "description": "ремонт"}


def listing():
    return {"source_id": "42", "date": "2026-12-20", "geo_lat": 55.76, "geo_lon": 37.61, "building_type": 0,
            "object_type": 1, "level": 7, "levels": 17, "rooms": 2, "area": 54.0, "kitchen_area": None}


def test_estimates_compare_listing_price_with_model():
    docs = chat.with_estimates([dict(DOC), {**DOC, "id": "unknown"}], {"42": listing()},
                               lambda rows: [15_000_000 for _ in rows])
    assert docs[0]["model_price"] == 15_000_000
    assert docs[0]["price_vs_model_pct"] == -20.0
    assert "model_price" not in docs[1]


def test_load_listings_skips_rows_without_coordinates(tmp_path):
    path = tmp_path / "domclick.csv"
    pd.DataFrame([listing(), {**listing(), "source_id": "7", "geo_lat": None}]).to_csv(path, index=False)
    assert list(chat.load_listings(str(path))) == ["42"]
    assert chat.load_listings(str(tmp_path / "missing.csv")) == {}


def test_chat_endpoint(client, monkeypatch):
    reply = {"answer": "Нашлась квартира.", "documents": [dict(DOC)]}
    monkeypatch.setattr(chat.llm_chat, "ask", lambda q: reply)
    assert client.post("/api/chat", json={"question": "двушка"}).status_code == 401
    assert client.post("/api/chat", json={"question": "  "}, headers=AUTH).status_code == 400
    resp = client.post("/api/chat", json={"question": "двушка с ремонтом"}, headers=AUTH)
    assert resp.status_code == 200
    assert resp.json["data"]["answer"] == "Нашлась квартира."
    assert resp.json["data"]["documents"][0]["id"] == "42"


def test_chat_reports_rag_errors(client, monkeypatch):
    def fail(question):
        raise chat.llm_chat.ChatError("Ollama недоступна")

    monkeypatch.setattr(chat.llm_chat, "ask", fail)
    resp = client.post("/api/chat", json={"question": "квартира"}, headers=AUTH)
    assert resp.status_code == 503
    assert "Ollama" in resp.json["data"]
