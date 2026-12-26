"""Объявления -> CSV в формате estate (estate/data/schema.py) и отчёт о качестве."""
from contextlib import closing

import pandas as pd

COLUMNS = ["date", "geo_lat", "geo_lon", "building_type", "object_type", "level", "levels", "rooms",
           "area", "kitchen_area", "price", "source", "source_id", "url", "address"]
# Коды как в estate: 0 — неизвестно, 1 панель, 2 монолит, 3 кирпич, 4 блок, 5 дерево
MATERIALS = {"панельный": 1, "монолитный": 2, "монолитно-кирпичный": 2, "кирпично-монолитный": 2,
             "монолит": 2, "кирпичный": 3, "сталинский": 3, "блочный": 4, "деревянный": 5}
STUDIO = 48
RAW_COLUMNS = ["id", "updated", "lat", "lng", "material", "is_new", "floor", "floors", "rooms", "category_id",
               "area", "kitchen_area", "price", "source", "url", "address", "is_apartments", "is_auction"]
# «Просто Москва»: такие координаты геокодер ставит, когда точного адреса нет
PLACEHOLDERS = [(55.75222, 37.61556), (55.755864, 37.617698), (55.7540, 37.6204)]


def is_placeholder(df):
    mask = pd.Series(False, index=df.index)
    for lat, lon in PLACEHOLDERS:
        mask |= ((df["geo_lat"] - lat).abs() < 1e-4) & ((df["geo_lon"] - lon).abs() < 1e-4)
    return mask


def drop_cross_posts(df, tolerance=0.1):
    """Одна квартира на нескольких площадках: тот же дом, этаж, комнаты, площадь и цена ±10%.

    На входе строки по возрастанию updated; из каждой группы остаётся самое свежее объявление.
    Цена отличается от соседней больше чем на 10% — вероятно, это другая квартира.
    """
    key = [df["geo_lat"].round(4), df["geo_lon"].round(4), df["level"], df["levels"], df["rooms"],
           df["area"].round()]
    tmp = pd.DataFrame({"flat": df.groupby(key, dropna=False).ngroup(), "price": df["price"]})
    tmp = tmp.sort_values(["flat", "price"], kind="stable")
    tmp["other"] = (tmp["price"] > tmp.groupby("flat")["price"].shift() * (1 + tolerance)).cumsum()
    return df[~tmp.loc[df.index].duplicated(["flat", "other"], keep="last")]


def build(storage, date_from=None):
    """Датасет из локальной базы."""
    with closing(storage.connect()) as db:
        return build_frame(pd.read_sql_query(
            f"SELECT {', '.join(RAW_COLUMNS)} FROM listings WHERE updated >= ? ORDER BY updated, id",
            db, params=(date_from or "",)))


def build_frame(raw):
    """Возвращает (таблица, отчёт). Апартаменты и аукционы исключены: у них другой рынок.

    raw — колонки RAW_COLUMNS по возрастанию updated.
    """
    report = {"collected": len(raw), "apartments_or_auction": 0, "no_exact_location": 0,
              "bad_values": 0, "cross_posts": 0, "exported": 0}
    if raw.empty:
        return pd.DataFrame(columns=COLUMNS), report

    flats = raw[(raw["is_apartments"] == 0) & (raw["is_auction"] == 0)]
    report["apartments_or_auction"] = len(raw) - len(flats)
    df = pd.DataFrame({
        "date": flats["updated"].str[:10], "geo_lat": flats["lat"], "geo_lon": flats["lng"],
        "building_type": flats["material"].map(MATERIALS).fillna(0).astype(int),
        "object_type": flats["is_new"].map({1: 11, 0: 1}), "level": flats["floor"],
        "levels": flats["floors"], "rooms": flats["rooms"].mask(flats["category_id"] == STUDIO, 0),
        "area": flats["area"], "kitchen_area": flats["kitchen_area"].where(flats["kitchen_area"] > 0),
        "price": flats["price"], "source": "inpars:" + flats["source"].fillna("?"),
        "source_id": flats["id"], "url": flats["url"], "address": flats["address"],
    }, columns=COLUMNS)

    located = df["geo_lat"].notna() & df["geo_lon"].notna() & ~is_placeholder(df)
    report["no_exact_location"] = int((~located).sum())
    df = df[located]
    per_m2 = df["price"] / df["area"]
    good = (df["area"].between(10, 500) & df["level"].between(1, 100) & df["levels"].between(1, 100)
            & (df["level"] <= df["levels"]) & df["rooms"].between(0, 10)
            & per_m2.between(50_000, 5_000_000))  # доли в квартирах, аренда, опечатки
    report["bad_values"] = int((~good).sum())
    df = df[good]
    unique = drop_cross_posts(df)
    report["cross_posts"] = len(df) - len(unique)
    report["exported"] = len(unique)
    if len(unique):
        report.update({
            "date_from": unique["date"].min(), "date_to": unique["date"].max(),
            "median_price": float(unique["price"].median()), "median_area": float(unique["area"].median()),
            "median_price_per_m2": round(float((unique["price"] / unique["area"]).median())),
            "known_material_share": round(float((unique["building_type"] > 0).mean()), 3),
            "known_kitchen_share": round(float(unique["kitchen_area"].notna().mean()), 3),
            "by_month": unique["date"].str[:7].value_counts().sort_index().to_dict(),
            "by_rooms": {int(k): int(v) for k, v in unique["rooms"].value_counts().sort_index().items()},
            "by_source": unique["source"].value_counts().to_dict(),
        })
    return unique.reset_index(drop=True), report
