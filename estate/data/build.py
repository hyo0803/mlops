"""Сборка обучающего датасета из всех источников в data/interim."""
import argparse
import os

import pandas as pd

from estate.data.schema import COLUMNS, validate


def build(frames):
    df = pd.concat(frames, ignore_index=True)[COLUMNS]
    # Одно объявление может попасть в несколько выгрузок
    has_id = df["source_id"].notna()
    dup = has_id & df.duplicated(subset=["source", "source_id"], keep="first")
    df = df[~dup]
    df, dropped = validate(df)
    return df, int(dup.sum()), dropped


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("inputs", nargs="+")
    ap.add_argument("--out", default="data/processed/listings.csv")
    args = ap.parse_args()

    frames = [pd.read_csv(p) for p in args.inputs]
    df, dups, dropped = build(frames)
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    df.to_csv(args.out, index=False)
    print(f"build: {len(df)} строк, дублей {dups}, отброшено при проверке {dropped} -> {args.out}")
    print(df["source"].value_counts().to_string())


if __name__ == "__main__":
    main()
