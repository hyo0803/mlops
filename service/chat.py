"""RAG-чат + модель цены: найденные объявления сравниваются с оценкой модели.

Поиск и генерацию ответа делает llm_chat (Haystack + Ollama). К каждому найденному
объявлению Domclick добавляется прогноз модели по тем же признакам и разница
с ценой в объявлении — видно, какие квартиры дешевле рынка.
"""
import os

import pandas as pd

from estate.data.schema import FEATURES

try:
    from service import llm_chat
    IMPORT_ERROR = None
except ImportError as exc:  # haystack/ollama не установлены — сервис работает без чата
    llm_chat = None
    IMPORT_ERROR = str(exc)


class ChatUnavailable(RuntimeError):
    pass


def load_listings(path):
    """Объявления Domclick с координатами (стадия domclick в dvc.yaml)."""
    if not path or not os.path.exists(path):
        return {}
    df = pd.read_csv(path, dtype={"source_id": str}).dropna(subset=["geo_lat", "geo_lon"])
    return {row["source_id"]: row for row in df.to_dict("records")}


def with_estimates(documents, listings, predict_prices):
    """Добавляет к документам оценку модели и отклонение цены объявления от неё."""
    rows, idx = [], []
    for i, doc in enumerate(documents):
        item = listings.get(str(doc.get("id")))
        if item and all(item.get(c) is not None and item.get(c) == item.get(c)
                        for c in FEATURES if c != "kitchen_area"):
            rows.append({c: item.get(c) for c in FEATURES})
            idx.append(i)
    if rows:
        frame = pd.DataFrame(rows)
        frame["kitchen_area"] = frame["kitchen_area"].astype(float)
        for i, estimate in zip(idx, predict_prices(frame.to_dict("records")), strict=True):
            documents[i]["model_price"] = round(float(estimate))
            price = documents[i].get("price")
            if price:
                documents[i]["price_vs_model_pct"] = round(float((price / estimate - 1) * 100), 1)
    return documents


def ask(question, listings, predict_prices):
    if llm_chat is None:
        raise ChatUnavailable(f"RAG-модуль недоступен: {IMPORT_ERROR}")
    try:
        result = llm_chat.ask(question)
    except llm_chat.ChatError as exc:
        raise ChatUnavailable(str(exc)) from exc
    result["documents"] = with_estimates(result["documents"], listings, predict_prices)
    return result



