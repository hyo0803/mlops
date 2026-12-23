"""Kaggle Russia Real Estate 2018–2021 -> общий формат (только Москва)."""
import argparse
import os

import pandas as pd

from estate.data.schema import COLUMNS

MOSCOW_REGION = 3  # 81 в этом датасете — Московская область
# Координаты-заглушка «центр Москвы» у объявлений без точного адреса (~12 тыс. строк)
PLACEHOLDER = (55.7540, 37.6204)
PLACEHOLDER_RADIUS = 0.001  # ~100 м


def convert(raw: pd.DataFrame) -> pd.DataFrame:
    df = raw[raw["region"] == MOSCOW_REGION].copy()
    placeholder = ((df["geo_lat"] - PLACEHOLDER[0]).abs() < PLACEHOLDER_RADIUS) & (
        (df["geo_lon"] - PLACEHOLDER[1]).abs() < PLACEHOLDER_RADIUS)
    df = df[~placeholder]
    df["rooms"] = df["rooms"].replace(-1, 0)  # студии в датасете закодированы как -1
    df["source"] = "kaggle"
    df["source_id"] = None
    df["url"] = None
    df["address"] = None
    return df[COLUMNS]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", default="data/raw/kaggle/all_v2.csv")
    ap.add_argument("--out", default="data/interim/kaggle.csv")
    args = ap.parse_args()

    raw = pd.read_csv(args.src)
    df = convert(raw)
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    df.to_csv(args.out, index=False)
    print(f"kaggle: {len(raw)} строк всего, {len(df)} по Москве -> {args.out}")


if __name__ == "__main__":
    main()
