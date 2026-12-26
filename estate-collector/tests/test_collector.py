import gzip
from datetime import datetime, timedelta, timezone

import httpx
import pytest
from fastapi.testclient import TestClient

from collector.app import create_app
from collector.config import Config
from collector.export import COLUMNS, build
from collector.inpars import InparsClient, InparsError, to_unix
from collector.storage import Storage, sanitize
from collector.sync import sync

T0 = datetime(2026, 12, 1, tzinfo=timezone(timedelta(hours=3)))
START = int(T0.timestamp())


def row(i, minutes=None, **extra):
    when = (T0 + timedelta(minutes=i if minutes is None else minutes)).isoformat()
    return {"id": i, "categoryId": 2, "title": "2-к", "address": f"Москва, Ленина, {i}", "floor": 3,
            "floors": 9, "sq": 50.0, "sqKitchen": 9, "cost": 15_000_000, "text": "Звоните 8 (900) 123-45-67",
            "lat": "55.70", "lng": str(37.4 + i / 1000), "url": f"https://x/{i}", "agent": 1,
            "source": "cian.ru", "created": when, "updated": when, "material": "Панельный", "isNew": False,
            "rooms": 2, "history": [{"date": T0.isoformat(), "cost": 16_000_000, "phones": [79001234567]}],
            "parseId": str(i), "isApartments": False, **extra}


class FakeApi:
    """Повторяет поведение inpars: фильтр по времени, сортировка, лимит, totalCount."""

    def __init__(self, rows, failures=()):
        self.rows, self.failures, self.requests = rows, list(failures), []

    def __call__(self, request):
        self.requests.append(request)
        if self.failures:
            failure = self.failures.pop(0)
            if failure:
                return httpx.Response(failure, headers={"X-Rate-Limit-Reset": "30"}, json={})
        q = request.url.params
        found = sorted((r for r in self.rows if int(q["timeStart"]) <= to_unix(r["updated"]) <= int(q["timeEnd"])),
                       key=lambda r: r["updated"])
        return httpx.Response(200, json={"data": found[:int(q["limit"])], "meta": {"totalCount": len(found)}})


def client(api, sleeps=None):
    return InparsClient("secret", httpx.MockTransport(api), sleep=(sleeps if sleeps is not None else []).append,
                        clock=lambda: 0)


def run(api, storage, **kw):
    return sync(client(api), storage, "77", 1, now=START + 86400, limit=10, **kw)


def test_all_pages_without_losses(tmp_path):
    storage = Storage(tmp_path)
    # 12 строк с одинаковым временем попадают на границу страниц
    api = FakeApi([row(i, minutes=i // 4) for i in range(95)])
    assert run(api, storage)["complete"]
    assert storage.stats()["listings"] == 95


def test_listing_updated_during_request_does_not_move_cursor(tmp_path):
    storage = Storage(tmp_path)
    api = FakeApi([row(i, minutes=i) for i in range(50)])
    late = row(999, minutes=60 * 24 * 30)  # обновилось позже конца окна, но попало на страницу

    def respond(request):
        response = api(request)
        body = response.json()
        if len(api.requests) == 1:
            body["data"][-1] = late
        return httpx.Response(200, json=body)

    assert run(respond, storage)["complete"]
    assert storage.stats()["listings"] == 51


def test_resume_after_interruption(tmp_path):
    storage = Storage(tmp_path)
    api = FakeApi([row(i) for i in range(50)])
    assert not run(api, storage, max_pages=2)["complete"]
    before = len(api.requests)
    run(api, storage)
    assert storage.stats()["listings"] == 50
    assert int(api.requests[before].url.params["timeStart"]) > START


def test_update_keeps_price_history(tmp_path):
    storage = Storage(tmp_path)
    run(FakeApi([row(1)]), storage)
    run(FakeApi([row(1, minutes=60, cost=14_000_000)]), storage)
    db = storage.connect()
    assert db.execute("SELECT price FROM listings").fetchall() == [(14_000_000,)]
    assert db.execute("SELECT price FROM price_history ORDER BY date").fetchall() == [
        (16_000_000,), (15_000_000,), (14_000_000,)]


def test_retries_and_rate_limit(tmp_path):
    sleeps = []
    api = FakeApi([row(1)], failures=[429, 503])
    list(client(api, sleeps).pages("77", START, START + 86400))
    assert 30 in sleeps          # ждём столько, сколько просит сервер
    assert sleeps.count(6.2) == 2  # пауза между запросами
    assert "secret" not in str(api.requests[0].url)
    with pytest.raises(InparsError, match="401"):
        client(FakeApi([], failures=[401])).subscriptions()
    with pytest.raises(InparsError, match="INPARS_TOKEN"):
        InparsClient("")


def test_all_sellers_requested():
    api = FakeApi([row(1)])
    list(client(api).pages("77", START, START + 86400))
    q = api.requests[0].url.params
    assert q["sellerType"] == "1,2,3"
    assert not {"phones", "name"} & set(q["fields"].split(","))


def test_no_phones_on_disk(tmp_path):
    storage = Storage(tmp_path)
    run(FakeApi([row(1, phones=[79001234567], name="Иван")]), storage)
    raw = gzip.open(next(tmp_path.glob("raw/*/*.gz")), "rt", encoding="utf-8").read()
    for secret in ("79001234567", "123-45-67", "Иван"):
        assert secret not in raw
    assert sanitize({"text": "Цена 15 000 000, 2024 год"})["text"] == "Цена 15 000 000, 2024 год"


def test_export_cleans_and_maps(tmp_path):
    storage = Storage(tmp_path)
    flat = {"lat": "55.71", "lng": "37.50"}
    run(FakeApi([
        row(1, **flat), row(2, source="avito.ru", cost=15_300_000, **flat),   # одна квартира на двух сайтах
        row(3, cost=25_000_000, **flat),                                      # другая цена — другая квартира
        row(4, categoryId=48, rooms=1, material="кирпично-монолитный", isNew=True),
        row(5, isApartments=True), row(6, lat="55.75222", lng="37.61556"), row(7, cost=100_000),
        row(8, floor=12),
    ]), storage)
    df, report = build(storage)
    assert list(df.columns) == COLUMNS
    assert sorted(df["source_id"]) == [2, 3, 4]
    studio = df[df["source_id"] == 4].iloc[0]
    assert (studio["rooms"], studio["building_type"], studio["object_type"]) == (0, 2, 11)
    assert (report["apartments_or_auction"], report["no_exact_location"], report["bad_values"],
            report["cross_posts"]) == (1, 1, 2, 1)


def test_api(tmp_path):
    config = Config("t", "api-token", tmp_path, "77", 364, 0)
    run(FakeApi([row(1)]), Storage(tmp_path))
    http = TestClient(create_app(config))
    auth = {"Authorization": "Bearer api-token"}
    assert http.get("/health").status_code == 200
    assert http.get("/v1/listings.csv").status_code == 401
    assert http.get("/v1/listings.csv", headers=auth).text.splitlines()[0] == ",".join(COLUMNS)
    assert http.get("/v1/status", headers=auth).json()["listings"] == 1
    assert http.get("/v1/quality?date_from=2027-01-01", headers=auth).json()["exported"] == 0
