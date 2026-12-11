"""Общий формат записи объявления.

Каждый источник (Kaggle, Циан, Domclick) приводится к этим колонкам,
дальше пайплайн от источника не зависит.
"""

# Признаки модели
FEATURES = [
    "date", "geo_lat", "geo_lon", "building_type", "object_type",
    "level", "levels", "rooms", "area", "kitchen_area",
]
TARGET = "price"
# Откуда запись: не идут в модель, нужны для дедупликации и разбора ошибок
SOURCE_COLUMNS = ["source", "source_id", "url", "address"]

COLUMNS = FEATURES + [TARGET] + SOURCE_COLUMNS

# Кодировки как в Kaggle-датасете
BUILDING_TYPES = {
    "other": 0, "panel": 1, "monolith": 2, "brick": 3, "block": 4, "wood": 5,
}
OBJECT_TYPES = {"secondary": 1, "new": 11}

# Границы Москвы и ближайшего Подмосковья
LAT_RANGE = (55.1, 56.1)
LON_RANGE = (36.8, 38.2)


def validate(df):
    """Оставляет только строки с корректными значениями. Возвращает (df, отброшено)."""
    before = len(df)
    required = [c for c in FEATURES if c != "kitchen_area"] + [TARGET]
    df = df.dropna(subset=required)
    ok = (
        df["geo_lat"].between(*LAT_RANGE)
        & df["geo_lon"].between(*LON_RANGE)
        & df["area"].between(10, 500)
        & df["rooms"].between(0, 10)
        & df["levels"].between(1, 100)
        & df["level"].between(1, 100)
        & (df["level"] <= df["levels"])
        & df[TARGET].between(500_000, 2_000_000_000)
        & (df["kitchen_area"].isna() | (df["kitchen_area"] < df["area"]))
    )
    df = df[ok]
    return df.reset_index(drop=True), before - len(df)
