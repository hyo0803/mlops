"""Адрес -> координаты через Nominatim (OpenStreetMap) с кэшем в CSV.

Nominatim разрешает не больше 1 запроса в секунду, поэтому каждый адрес
запрашивается один раз, а результат сохраняется в кэш (он под DVC).
"""
import csv
import json
import os
import re
import time
import urllib.parse
import urllib.request

URL = "https://nominatim.openstreetmap.org/search"
USER_AGENT = "mlops-course-estate/0.1"
PAUSE_SEC = 1.1


def variants(address):
    """Полный адрес, затем упрощённые: без скобок, затем город + улица + дом.

    У новостроек адреса вида «Москва, Новые Ватутинки жилрайон, Заречный мкр, ш. Калужское
    (12 км до МКАД), ...» — Nominatim их целиком не находит.
    """
    out = [address]
    clean = re.sub(r"\s*\([^)]*\)", "", address).strip()
    parts = [p.strip() for p in clean.split(",") if p.strip()]
    for v in (clean, ", ".join(parts[:1] + parts[-2:]) if len(parts) > 3 else None):
        if v and v not in out:
            out.append(v)
    return out


class Geocoder:
    def __init__(self, cache_path="data/interim/geocode_cache.csv", fetch=None):
        self.cache_path = cache_path
        self.fetch = fetch or self._nominatim
        self.cache = {}
        if os.path.exists(cache_path):
            with open(cache_path, encoding="utf-8") as f:
                for row in csv.DictReader(f):
                    lat = float(row["lat"]) if row["lat"] else None
                    lon = float(row["lon"]) if row["lon"] else None
                    self.cache[row["address"]] = (lat, lon)

    def __call__(self, address):
        if not address:
            return None, None
        if address not in self.cache:
            found = (None, None)
            for variant in variants(address):
                found = self.fetch(variant)
                if found[0] is not None:
                    break
            self.cache[address] = found
            self._append(address, *found)
        return self.cache[address]

    def _append(self, address, lat, lon):
        new = not os.path.exists(self.cache_path)
        os.makedirs(os.path.dirname(self.cache_path) or ".", exist_ok=True)
        with open(self.cache_path, "a", encoding="utf-8", newline="") as f:
            w = csv.writer(f)
            if new:
                w.writerow(["address", "lat", "lon"])
            w.writerow([address, "" if lat is None else lat, "" if lon is None else lon])

    @staticmethod
    def _nominatim(address):
        query = urllib.parse.urlencode({"q": address, "format": "json", "limit": 1, "countrycodes": "ru"})
        req = urllib.request.Request(f"{URL}?{query}", headers={"User-Agent": USER_AGENT})
        time.sleep(PAUSE_SEC)
        try:
            with urllib.request.urlopen(req, timeout=20) as resp:
                found = json.load(resp)
        except OSError as exc:
            print(f"  geocode error for '{address}': {exc}")
            return None, None
        if not found:
            return None, None
        return float(found[0]["lat"]), float(found[0]["lon"])
