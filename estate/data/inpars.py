"""Датасет сборщика estate-collector из S3 -> data/interim/inpars.csv.

    python -m estate.data.inpars --out data/interim/inpars.csv   # скачать версию из params.yaml
    python -m estate.data.inpars --pin-latest                    # переключить params.yaml на новейшую

Сборщик кладёт каждый экспорт отдельным файлом и старые не меняет, поэтому ключ
в params.yaml однозначно задаёт данные, на которых обучена модель.
Доступ — переменные S3_* в .env.
"""
import argparse
import gzip
import io
import os
import re
import sys

import pandas as pd
import yaml
from dotenv import load_dotenv

from estate.data.schema import COLUMNS

PREFIX = "exports/listings-"


def connect():
    import boto3
    from botocore.config import Config

    missing = [n for n in ("S3_ENDPOINT", "S3_BUCKET", "S3_ACCESS_KEY", "S3_SECRET_KEY") if not os.getenv(n)]
    if missing:
        raise RuntimeError(f"в .env не заданы {', '.join(missing)}")
    s3 = boto3.client(
        "s3", endpoint_url=os.environ["S3_ENDPOINT"], region_name=os.getenv("S3_REGION") or None,
        aws_access_key_id=os.environ["S3_ACCESS_KEY"], aws_secret_access_key=os.environ["S3_SECRET_KEY"],
        config=Config(s3={"addressing_style": "path"}, retries={"max_attempts": 6, "mode": "standard"},
                      response_checksum_validation="when_required"))
    return s3, os.environ["S3_BUCKET"]


def latest(s3, bucket):
    """Самый новый экспорт: время в имени файла, поэтому хватает сортировки по ключу."""
    pages = s3.get_paginator("list_objects_v2").paginate(Bucket=bucket, Prefix=PREFIX)
    keys = [o["Key"] for page in pages for o in page.get("Contents", [])]
    if not keys:
        raise RuntimeError(f"в бакете нет {PREFIX}* — запустите cloud-export в estate-collector")
    return max(keys)


def pin(key, path="params.yaml"):
    """Меняет только значение inpars.export, комментарии в файле сохраняются."""
    with open(path, encoding="utf-8") as f:
        text = f.read()
    text, n = re.subn(r"(?m)^(inpars:\n(?:[ \t]+.*\n)*?[ \t]+export:[ \t]*)\S+", lambda m: m[1] + key, text)
    if n != 1:
        raise RuntimeError(f"в {path} нет inpars.export")
    with open(path, "w", encoding="utf-8") as f:
        f.write(text)


def fetch(s3, bucket, key):
    body = s3.get_object(Bucket=bucket, Key=key)["Body"].read()
    df = pd.read_csv(io.BytesIO(gzip.decompress(body)), low_memory=False)
    missing = [c for c in COLUMNS if c not in df]
    if missing or df.empty:
        raise RuntimeError(f"{key}: строк {len(df)}, нет колонок {missing}")
    return df[COLUMNS]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="data/interim/inpars.csv")
    ap.add_argument("--pin-latest", action="store_true", help="записать в params.yaml ключ нового экспорта")
    args = ap.parse_args()
    load_dotenv()

    try:
        s3, bucket = connect()
        if args.pin_latest:
            key = latest(s3, bucket)
            pin(key)
            print(f"params.yaml: inpars.export = {key}")
            return 0
        with open("params.yaml", encoding="utf-8") as f:
            key = yaml.safe_load(f)["inpars"]["export"]
        df = fetch(s3, bucket, key)
    except RuntimeError as exc:
        print(f"inpars: {exc}", file=sys.stderr)
        return 1
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    df.to_csv(args.out, index=False)
    print(f"inpars: {len(df)} объявлений {df['date'].min()} — {df['date'].max()} из {key} -> {args.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
