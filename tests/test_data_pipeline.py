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



def test_cian_parsers():
    from estate.data import cian

    assert cian.parse_rooms("2, Смежная") == 2
    assert cian.parse_rooms("Оба варианта") is None
    assert cian.parse_area("51.4/27.2/9.0") == (51.4, 9.0)
    assert cian.parse_area("103.5/30.0") == (103.5, None)
    assert cian.parse_house("7/9, Монолитно-кирпичный") == (7, 9, 2)
    assert cian.parse_house("24/41") == (24, 41, 0)
    assert cian.parse_price("46000000 руб., Свободная продажа") == 46_000_000
    assert cian.parse_price("5050000 $, Свободная продажа") is None


def test_cian_export_to_common_format():
    from estate.data import cian

    df = pd.DataFrame([{
        "ID": "1", "Количество комнат": "2, Изолированная", "Тип": "Продажа квартиры в новостройке",
        "Метро": "м. Сокол", "Адрес": "Москва, Ленинградский проспект, 1", "Площадь, м2": "54/30/10",
        "Дом": "7/17, Монолитный", "Цена": "20000000 руб.", "Описание": "ремонт",
        "Ссылка на объявление": "https://www.cian.ru/sale/flat/1", "source_file": "a.xlsx",
        "collected": "2026-12-23",
    }])
    items = cian.parse(df)
    assert items[0]["description"] == "ремонт"
    out = cian.to_common(items, lambda address: (55.8, 37.5))
    assert list(out.columns) == COLUMNS
    row = out.iloc[0]
    assert (row["object_type"], row["building_type"], row["kitchen_area"]) == (11, 2, 10.0)
    assert (row["level"], row["levels"], row["price"], row["source"]) == (7, 17, 20_000_000, "cian")


def test_geocoder_tries_simplified_address(tmp_path):
    from estate.data.geocode import variants

    long = "Москва, Новые Ватутинки жилрайон, Заречный мкр, ш. Калужское (12 км до МКАД), к6/5"
    assert variants(long)[1] == "Москва, Новые Ватутинки жилрайон, Заречный мкр, ш. Калужское, к6/5"
    asked = []

    def fetch(address):
        asked.append(address)
        return (55.5, 37.3) if "(" not in address else (None, None)

    assert Geocoder(str(tmp_path / "c.csv"), fetch=fetch)(long) == (55.5, 37.3)
    assert len(asked) == 2


LIMITS = {"min_geocoded_share": 0.7, "min_valid_share": 0.6, "median_price_range": [5e6, 2e8]}


def test_good_batch_passes():
    from estate.data.validate_batch import check

    report, problems = check(pd.DataFrame([listing(source_id=str(i)) for i in range(10)]), LIMITS)
    assert problems == []
    assert report["ok"] == 1


def test_batch_without_coordinates_is_rejected():
    from estate.data.validate_batch import check

    rows = [listing(geo_lat=None, geo_lon=None)] * 8 + [listing()] * 2
    report, problems = check(pd.DataFrame(rows), LIMITS)
    assert report["ok"] == 0
    assert any("координаты" in p for p in problems)


def test_broken_format_is_rejected():
    from estate.data.validate_batch import check

    rows = [listing(rooms=None, area=None, price=None)] * 9 + [listing()]
    _, problems = check(pd.DataFrame(rows), LIMITS)
    assert any("формат" in p for p in problems)
