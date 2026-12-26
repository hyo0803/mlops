"""Хранилище: неизменяемые сырые страницы (jsonl.gz) + SQLite с текущим состоянием и историей цен."""
import gzip
import json
import os
import re
import sqlite3
from contextlib import closing
from datetime import datetime, timezone

SCHEMA = """
CREATE TABLE IF NOT EXISTS listings (
    id INTEGER PRIMARY KEY, source TEXT, source_id TEXT, url TEXT, address TEXT,
    city TEXT, district TEXT, metro TEXT, lat REAL, lng REAL,
    category_id INTEGER, rooms INTEGER, floor INTEGER, floors INTEGER,
    area REAL, living_area REAL, kitchen_area REAL, material TEXT, build_year INTEGER,
    is_new INTEGER, is_apartments INTEGER, is_auction INTEGER, repair_type INTEGER, seller INTEGER,
    price INTEGER, description TEXT, created TEXT, updated TEXT, collected_at TEXT
);
CREATE INDEX IF NOT EXISTS listings_updated ON listings(updated);
CREATE TABLE IF NOT EXISTS price_history (
    listing_id INTEGER, date TEXT, price INTEGER, PRIMARY KEY (listing_id, date)
);
CREATE TABLE IF NOT EXISTS state (key TEXT PRIMARY KEY, value TEXT);
"""

# +7/8 и 10 цифр с любыми разделителями
PHONE = re.compile(r"(?<!\d)(?:\+?7|8)[\s\-().]*(?:\d[\s\-().]*){9}\d(?!\d)")


def sanitize(row):
    """Убирает контакты до записи на диск: телефоны есть и в history, и в тексте."""
    row = {k: v for k, v in row.items() if k not in ("name", "phones", "phoneProtected", "images")}
    row["history"] = [{"date": h.get("date"), "cost": h.get("cost")} for h in row.get("history") or []]
    for key in ("text", "title"):
        row[key] = PHONE.sub("[телефон]", row.get(key) or "")
    return row


def to_record(row, collected_at):
    house = row.get("house") or {}
    return {
        "id": row["id"], "source": row.get("source"), "source_id": row.get("parseId"),
        "url": row.get("url"), "address": row.get("address"), "city": row.get("city"),
        "district": row.get("district"), "metro": row.get("metro"),
        "lat": float(row["lat"]) if row.get("lat") else None,
        "lng": float(row["lng"]) if row.get("lng") else None,
        "category_id": row.get("categoryId"), "rooms": row.get("rooms"),
        "floor": row.get("floor"), "floors": row.get("floors"), "area": row.get("sq"),
        "living_area": row.get("sqLiving"), "kitchen_area": row.get("sqKitchen"),
        "material": (row.get("material") or "").lower(), "build_year": house.get("buildYear"),
        "is_new": int(bool(row.get("isNew"))), "is_apartments": int(bool(row.get("isApartments"))),
        "is_auction": int(bool(row.get("isAuction"))), "repair_type": row.get("repairType"),
        "seller": row.get("agent"), "price": row.get("cost"), "description": row.get("text"),
        "created": row.get("created"), "updated": row["updated"], "collected_at": collected_at,
    }


class Storage:
    def __init__(self, data_dir):
        self.raw_dir = data_dir / "raw"
        self.db_path = data_dir / "listings.db"
        self.raw_dir.mkdir(parents=True, exist_ok=True)
        with closing(self.connect()) as db:
            db.execute("PRAGMA journal_mode=WAL")
            db.executescript(SCHEMA)

    def connect(self):
        return sqlite3.connect(self.db_path, timeout=60)

    def get_state(self, key):
        with closing(self.connect()) as db:
            found = db.execute("SELECT value FROM state WHERE key = ?", (key,)).fetchone()
        return found[0] if found else None

    def set_state(self, key, value):
        with closing(self.connect()) as db, db:
            db.execute("INSERT OR REPLACE INTO state VALUES (?, ?)", (key, str(value)))

    def save_page(self, rows, start, cursor_key, cursor):
        """Сырьё, строки и курсор: после обрыва загрузка продолжится с этой страницы."""
        now = datetime.now(timezone.utc)
        rows = [sanitize(r) for r in rows]
        folder = self.raw_dir / f"{now:%Y-%m-%d}"
        folder.mkdir(exist_ok=True)
        path = folder / f"{start}_{now:%H%M%S%f}.jsonl.gz"
        temp = path.with_suffix(".tmp")
        with gzip.open(temp, "wt", encoding="utf-8") as f:
            f.writelines(json.dumps(r, ensure_ascii=False) + "\n" for r in rows)
        os.replace(temp, path)

        records = [to_record(r, now.isoformat(timespec="seconds")) for r in rows]
        history = [(r["id"], h["date"], h["cost"]) for r in rows for h in r["history"]
                   if h["date"] and h["cost"]]
        history += [(r["id"], r["updated"], r["cost"]) for r in rows if r.get("cost")]
        with closing(self.connect()) as db, db:
            if records:
                cols = list(records[0])
                db.executemany(f"INSERT OR REPLACE INTO listings ({', '.join(cols)}) "
                               f"VALUES ({', '.join(':' + c for c in cols)})", records)
            db.executemany("INSERT OR REPLACE INTO price_history VALUES (?, ?, ?)", history)
            db.execute("INSERT OR REPLACE INTO state VALUES (?, ?)", (cursor_key, str(cursor)))

    def stats(self):
        with closing(self.connect()) as db:
            total, first, last = db.execute(
                "SELECT count(*), min(updated), max(updated) FROM listings").fetchone()
            sources = dict(db.execute("SELECT source, count(*) FROM listings GROUP BY source"))
        return {"listings": total, "updated_from": first, "updated_to": last, "sources": sources}
