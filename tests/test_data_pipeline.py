import pandas as pd

from estate.data import kaggle
from estate.data.build import build
from estate.data.geocode import Geocoder
from estate.data.schema import COLUMNS, validate


def listing(**kw):
    row = {
        "date": "2026-12-01", "geo_lat": 55.75, "geo_lon": 37.61, "building_type": 2,
        "object_type": 1, "level": 5, "levels": 9, "rooms": 2, "area": 54.0,
        "kitchen_area": 9.0, "price": 15_000_000, "source": "cian", "source_id": "1",
        "url": None, "address": "Москва, Тверская ул., 1",
    }
    row.update(kw)
    return row


def test_validate_drops_bad_rows():
    df = pd.DataFrame([
        listing(),
        listing(level=10, levels=9),          # этаж выше этажности
        listing(geo_lat=59.9),                # Петербург
        listing(price=-1_794_967_296),        # переполнение int32 в Kaggle
        listing(kitchen_area=60.0),           # кухня больше квартиры
        listing(kitchen_area=None),           # кухни может не быть — это нормально
    ])
    out, dropped = validate(df)
    assert len(out) == 2
    assert dropped == 4


def test_kaggle_keeps_only_moscow_and_fixes_studios():
    raw = pd.DataFrame([
        {**listing(rooms=-1), "region": kaggle.MOSCOW_REGION},
        {**listing(), "region": 81},
    ])
    out = kaggle.convert(raw)
    assert list(out.columns) == COLUMNS
    assert len(out) == 1
    assert out["rooms"].iloc[0] == 0
    assert out["source"].iloc[0] == "kaggle"


def test_build_removes_duplicate_listings():
    a = pd.DataFrame([listing(source_id="1"), listing(source_id="2")])
    b = pd.DataFrame([listing(source_id="2", price=16_000_000)])
    df, dups, dropped = build([a, b])
    assert len(df) == 2
    assert dups == 1
    assert df.loc[df["source_id"] == "2", "price"].iloc[0] == 15_000_000


def test_build_keeps_rows_without_id():
    rows = pd.DataFrame([listing(source="kaggle", source_id=None)] * 3)
    df, dups, _ = build([rows])
    assert len(df) == 3
    assert dups == 0


def test_geocoder_uses_cache(tmp_path):
    calls = []

    def fake_fetch(address):
        calls.append(address)
        return 55.76, 37.62

    path = tmp_path / "cache.csv"
    geo = Geocoder(cache_path=str(path), fetch=fake_fetch)
    assert geo("Москва, Тверская ул., 1") == (55.76, 37.62)
    assert geo("Москва, Тверская ул., 1") == (55.76, 37.62)
    assert geo("") == (None, None)
    assert len(calls) == 1

    # Кэш переживает перезапуск
    geo2 = Geocoder(cache_path=str(path), fetch=fake_fetch)
    assert geo2("Москва, Тверская ул., 1") == (55.76, 37.62)
    assert len(calls) == 1


def test_geocoder_caches_misses(tmp_path):
    calls = []

    def not_found(address):
        calls.append(address)
        return None, None

    geo = Geocoder(cache_path=str(tmp_path / "c.csv"), fetch=not_found)
    geo("несуществующий адрес")
    geo2 = Geocoder(cache_path=str(tmp_path / "c.csv"), fetch=not_found)
    assert geo2("несуществующий адрес") == (None, None)
    assert len(calls) == 1



def test_kaggle_drops_placeholder_coordinates():
    raw = pd.DataFrame([
        {**listing(geo_lat=55.75396, geo_lon=37.620393), "region": kaggle.MOSCOW_REGION},
        {**listing(), "region": kaggle.MOSCOW_REGION},
    ])
    assert len(kaggle.convert(raw)) == 1


def test_domclick_adapter_builds_common_format():
    from estate.data import domclick

    item = {"id": "42", "url": "u", "address": "Тверская ул., 1", "floor": 7, "total_floors": 17,
            "rooms": 2, "area": 54.0, "price": 12_000_000, "object_type": 11}
    df = domclick.convert([item], lambda address: (55.76, 37.61), "2026-12-20")
    assert list(df.columns) == COLUMNS
    row = df.iloc[0]
    assert row["address"] == "Москва, Тверская ул., 1"
    assert (row["geo_lat"], row["source"]) == (55.76, "domclick")
    assert (row["building_type"], row["object_type"]) == (0, 11)
    assert domclick.object_type_from_name("data/raw/domclick/novostroyki_1.xlsx") == 11
    assert domclick.object_type_from_name("data/raw/domclick/vtorichka.xlsx") == 1
