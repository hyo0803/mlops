"""Выгрузки Циана (кнопка «Сохранить в Excel» на странице выдачи) -> общий формат.

    python -m estate.data.cian --src data/raw/cian --out data/interim/cian.csv

Каждая выгрузка — одна страница выдачи (до 200 объявлений), файлов может быть сколько угодно.
Колонку «Телефоны» не читаем: контакты продавцов модели не нужны.
"""
import argparse
import glob
import os
import re
from datetime import date

import pandas as pd

from estate.data.geocode import Geocoder
from estate.data.schema import BUILDING_TYPES, COLUMNS, OBJECT_TYPES

USECOLS = ["ID", "Количество комнат", "Тип", "Метро", "Адрес", "Площадь, м2", "Дом", "Цена",
           "Описание", "Ссылка на объявление"]

MATERIALS = {
    "панельный": "panel", "монолитный": "monolith", "монолитно-кирпичный": "monolith",
    "кирпичный": "brick", "блочный": "block", "деревянный": "wood",
}


def num(text):
    try:
        return float(text)
    except (TypeError, ValueError):
        return None


def parse_rooms(text):
    m = re.match(r"\s*(\d+)", str(text))
    if m:
        return int(m.group(1))
    return 0 if "студ" in str(text).lower() else None


def parse_area(text):
    """«51.4/27.2/9.0» -> (общая, кухня). При двух числах кухню не угадываем."""
    parts = str(text).split("/")
    total = num(parts[0])
    kitchen = num(parts[2]) if len(parts) == 3 else None
    return total, kitchen


def parse_house(text):
    """«7/9, Монолитный» -> (этаж, этажность, код материала)."""
    m = re.match(r"\s*(\d+)\s*/\s*(\d+)", str(text))
    level, levels = (int(m.group(1)), int(m.group(2))) if m else (None, None)
    material = str(text).split(",", 1)[1].strip().lower() if "," in str(text) else ""
    return level, levels, BUILDING_TYPES[MATERIALS.get(material, "other")]


def parse_price(text):
    """Только цены в рублях: «46000000 руб., Свободная продажа» -> 46000000."""
    m = re.match(r"\s*(\d+)\s*руб", str(text))
    return int(m.group(1)) if m else None


def read_exports(src):
    frames = []
    for path in sorted(glob.glob(os.path.join(src, "*.xls*"))):
        df = pd.read_excel(path, usecols=USECOLS, dtype=str)
        df["source_file"] = os.path.basename(path)
        df["collected"] = date.fromtimestamp(os.path.getmtime(path)).isoformat()
        frames.append(df)
        print(f"  {os.path.basename(path)}: {len(df)} объявлений")
    if not frames:
        return pd.DataFrame(columns=USECOLS + ["source_file", "collected"])
    return pd.concat(frames, ignore_index=True).drop_duplicates(subset=["ID"])


def parse(df):
    """Строки выгрузки -> словари: признаки модели + поля для RAG-индекса."""
    items = []
    for _, r in df.iterrows():
        area, kitchen = parse_area(r["Площадь, м2"])
        level, levels, building = parse_house(r["Дом"])
        items.append({
            "id": str(r["ID"]), "url": r["Ссылка на объявление"], "address": r["Адрес"],
            "metro": r["Метро"] if isinstance(r["Метро"], str) else "",
            "description": str(r["Описание"] or "").strip(),
            "rooms": parse_rooms(r["Количество комнат"]), "area": area, "kitchen_area": kitchen,
            "floor": level, "total_floors": levels, "building_type": building,
            "object_type": OBJECT_TYPES["new" if "новострой" in str(r["Тип"]).lower() else "secondary"],
            "price": parse_price(r["Цена"]), "date": r["collected"], "source_file": r["source_file"],
        })
    return items


def to_common(items, geocoder):
    rows = []
    for it in items:
        lat, lon = geocoder(it["address"])
        rows.append({
            "date": it["date"], "geo_lat": lat, "geo_lon": lon, "building_type": it["building_type"],
            "object_type": it["object_type"], "level": it["floor"], "levels": it["total_floors"],
            "rooms": it["rooms"], "area": it["area"], "kitchen_area": it["kitchen_area"],
            "price": it["price"], "source": "cian", "source_id": it["id"], "url": it["url"],
            "address": it["address"],
        })
    return pd.DataFrame(rows, columns=COLUMNS)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", default="data/raw/cian")
    ap.add_argument("--out", default="data/interim/cian.csv")
    ap.add_argument("--cache", default="data/interim/geocode_cache.csv")
    args = ap.parse_args()

    items = parse(read_exports(args.src))
    df = to_common(items, Geocoder(args.cache))
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    df.to_csv(args.out, index=False)
    print(f"cian: {len(df)} объявлений, с координатами {df['geo_lat'].notna().sum()} -> {args.out}")


if __name__ == "__main__":
    main()
