"""Выгрузки Domclick (Instant Data Scraper, xlsx) -> общий формат с координатами.

Поля объявления разбирает extract_descriptions.extract_listings_from_file
(тот же разбор, что и для RAG-индекса), адрес переводится в координаты геокодером.
Материала дома и площади кухни в выгрузке нет: building_type = 0 (неизвестно),
kitchen_area пустая. Новостройка или вторичка — по имени файла (new / novostroyki).
"""
import argparse
import glob
import os
from datetime import date

import pandas as pd

from estate.data.geocode import Geocoder
from estate.data.schema import BUILDING_TYPES, COLUMNS, OBJECT_TYPES
from extract_descriptions import extract_listings_from_file


def object_type_from_name(path):
    name = os.path.basename(path).lower()
    return OBJECT_TYPES["new"] if ("new" in name or "novostro" in name) else OBJECT_TYPES["secondary"]


def full_address(address):
    address = (address or "").strip()
    if not address:
        return ""
    return address if "москва" in address.lower() else f"Москва, {address}"


def convert(listings, geocoder, collected):
    rows = []
    for item in listings:
        address = full_address(item["address"])
        lat, lon = geocoder(address)
        rows.append({
            "date": collected, "geo_lat": lat, "geo_lon": lon,
            "building_type": BUILDING_TYPES["other"], "object_type": item["object_type"],
            "level": item["floor"], "levels": item["total_floors"], "rooms": item["rooms"],
            "area": item["area"], "kitchen_area": None, "price": item["price"],
            "source": "domclick", "source_id": item["id"], "url": item["url"], "address": address,
        })
    return pd.DataFrame(rows, columns=COLUMNS)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", default="data/raw/domclick")
    ap.add_argument("--out", default="data/interim/domclick.csv")
    ap.add_argument("--cache", default="data/interim/geocode_cache.csv")
    args = ap.parse_args()

    listings = []
    for path in sorted(glob.glob(os.path.join(args.src, "*.xls*"))):
        found = extract_listings_from_file(path)
        for item in found:
            item["object_type"] = object_type_from_name(path)
        print(f"  {os.path.basename(path)}: {len(found)} объявлений")
        listings += found

    df = convert(listings, Geocoder(args.cache), date.today().isoformat())
    df = df.drop_duplicates(subset=["source_id"])
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    df.to_csv(args.out, index=False)
    print(f"domclick: {len(df)} объявлений, с координатами {df['geo_lat'].notna().sum()} -> {args.out}")


if __name__ == "__main__":
    main()
