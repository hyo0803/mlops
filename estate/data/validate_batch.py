"""Проверка партии выгрузок до обучения: плохие данные не должны запускать переобучение.

    python -m estate.data.validate_batch --src data/interim/cian.csv --report reports/cian_batch.json

Пороги — в params.yaml (секция validate). Если проверка не пройдена, команда завершается
с ошибкой и `dvc repro` останавливается до стадии build.
"""
import argparse
import json
import os
import sys

import pandas as pd
import yaml

from estate.data.schema import validate


def check(df, limits):
    n = len(df)
    report = {"rows": n}
    if n == 0:
        report["ok"] = 1
        return report, []

    valid, _ = validate(df)
    report["geocoded_share"] = float(df["geo_lat"].notna().mean())
    report["valid_share"] = len(valid) / n
    report["median_price"] = float(df["price"].median())
    report["median_area"] = float(df["area"].median())

    problems = []
    if report["geocoded_share"] < limits["min_geocoded_share"]:
        problems.append(f"координаты найдены у {report['geocoded_share']:.0%} адресов "
                        f"(нужно ≥ {limits['min_geocoded_share']:.0%})")
    if report["valid_share"] < limits["min_valid_share"]:
        problems.append(f"проверку прошли {report['valid_share']:.0%} строк "
                        f"(нужно ≥ {limits['min_valid_share']:.0%}) — возможно, Циан поменял формат выгрузки")
    lo, hi = limits["median_price_range"]
    if not lo <= report["median_price"] <= hi:
        problems.append(f"медианная цена {report['median_price']:,.0f} ₽ вне диапазона {lo:,}–{hi:,}")
    report["ok"] = int(not problems)
    return report, problems


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", default="data/interim/cian.csv")
    ap.add_argument("--report", default="reports/cian_batch.json")
    args = ap.parse_args()

    with open("params.yaml", encoding="utf-8") as f:
        limits = yaml.safe_load(f)["validate"]
    report, problems = check(pd.read_csv(args.src), limits)

    os.makedirs(os.path.dirname(args.report), exist_ok=True)
    with open(args.report, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2, ensure_ascii=False)
    if problems:
        print("ПАРТИЯ ОТКЛОНЕНА:\n  " + "\n  ".join(problems))
        sys.exit(1)
    print(f"партия в порядке: {report}")


if __name__ == "__main__":
    main()
