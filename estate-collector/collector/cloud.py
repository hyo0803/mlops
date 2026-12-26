"""Облачное хранилище (любое S3-совместимое): в нём живут данные, а не на компьютере.

    raw/<дата>/*.jsonl.gz        ответы API без контактов
    listings/*.parquet           пакеты объявлений; одно объявление может быть в нескольких
    price_history/*.parquet      пакеты истории цен
    exports/listings-<дата>...   готовые датасеты для estate и отчёты о качестве
    state/<регион>/<курсор>.json место остановки; пишется последним

Объекты только добавляются и не перезаписываются: хватает ключа без права удаления,
а оборванная загрузка ничего не портит.
"""
import base64
import gzip
import hashlib
import io
import json
import logging
import tempfile
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
from datetime import datetime, timedelta, timezone
from pathlib import Path

import boto3
import pandas as pd
from botocore.config import Config as BotoConfig
from botocore.exceptions import BotoCoreError, ClientError

from collector.export import RAW_COLUMNS, build_frame
from collector.storage import Storage
from collector.sync import sync

log = logging.getLogger("collector.cloud")

MOSCOW = timezone(timedelta(hours=3))  # в этом поясе inpars отдаёт updated
CHUNK_ROWS = 50_000
THREADS = 8


class CloudError(RuntimeError):
    pass


class Cloud:
    def __init__(self, endpoint, region, bucket, access_key, secret_key):
        missing = [name for name, value in (("S3_BUCKET", bucket), ("S3_ACCESS_KEY", access_key),
                                            ("S3_SECRET_KEY", secret_key)) if not value]
        if missing:
            raise CloudError(f"не заданы {', '.join(missing)} — впишите их в .env")
        self.bucket = bucket
        self.s3 = boto3.client(
            "s3", endpoint_url=endpoint or None, region_name=region, aws_access_key_id=access_key,
            aws_secret_access_key=secret_key,
            config=BotoConfig(s3={"addressing_style": "path"}, retries={"max_attempts": 6, "mode": "standard"},
                              max_pool_connections=THREADS, connect_timeout=20, read_timeout=120,
                              # новые контрольные суммы AWS понимают не все совместимые хранилища
                              request_checksum_calculation="when_required",
                              response_checksum_validation="when_required"))

    @classmethod
    def from_config(cls, c):
        return cls(c.s3_endpoint, c.s3_region, c.s3_bucket, c.s3_access_key, c.s3_secret_key)

    def _call(self, method, **kw):
        try:
            return getattr(self.s3, method)(Bucket=self.bucket, **kw)
        except ClientError as exc:
            raise CloudError(f"S3 {method}: {exc.response.get('Error', {}).get('Code')}") from exc
        except BotoCoreError as exc:
            raise CloudError(f"S3 {method}: {type(exc).__name__}") from exc

    def list(self, prefix):
        """{ключ: размер} всех объектов с префиксом."""
        found, token = {}, {}
        while True:
            page = self._call("list_objects_v2", Prefix=prefix, **token)
            found.update({o["Key"]: o["Size"] for o in page.get("Contents", [])})
            if not page.get("IsTruncated"):
                return found
            token = {"ContinuationToken": page["NextContinuationToken"]}

    def put(self, key, data):
        # Content-MD5: сервер сам отклонит объект, если он повредился по дороге
        digest = base64.b64encode(hashlib.md5(data).digest()).decode()
        self._call("put_object", Key=key, Body=data, ContentMD5=digest)

    def get(self, key):
        try:
            return self._call("get_object", Key=key)["Body"].read()
        except BotoCoreError as exc:
            raise CloudError(f"S3 чтение {key}: {type(exc).__name__}") from exc

    def put_parquet(self, key, df):
        buffer = io.BytesIO()
        df.to_parquet(buffer, index=False, compression="zstd")
        self.put(key, buffer.getvalue())

    def read_parquets(self, prefix, columns=None):
        keys = sorted(self.list(prefix))
        with ThreadPoolExecutor(THREADS) as pool:
            frames = list(pool.map(lambda k: pd.read_parquet(io.BytesIO(self.get(k)), columns=columns), keys))
        return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame(columns=columns)

    def cursor(self, region_id):
        cursors = [int(k.rsplit("/", 1)[1].removesuffix(".json")) for k in self.list(f"state/{region_id}/")]
        return max(cursors, default=None)


def check(cloud):
    """Запись, чтение и закрытость контейнера для посторонних."""
    import httpx
    key, body = "healthcheck/ping.txt", b"estate-collector"
    cloud.put(key, body)
    if cloud.get(key) != body or key not in cloud.list("healthcheck/"):
        raise CloudError("записанный объект прочитался неправильно")
    url = f"{cloud.s3.meta.endpoint_url.rstrip('/')}/{cloud.bucket}/{key}"
    public = httpx.get(url, timeout=30).status_code == 200
    return {"bucket": cloud.bucket, "write": "ok", "read": "ok", "public": public}


def push(storage, cloud, region_id):
    """Отправляет в облако всё, чего там ещё нет. Курсор — последним."""
    saved = storage.get_state(f"cursor:{region_id}")
    if saved is None:
        raise CloudError("локальных данных нет — сначала выполните sync")
    end, start = int(saved), cloud.cursor(region_id) or 0

    remote = cloud.list("raw/")
    files = [(p, f"raw/{p.parent.name}/{p.name}") for p in sorted(storage.raw_dir.glob("*/*.jsonl.gz"))]
    todo = [(p, k) for p, k in files if remote.get(k) != p.stat().st_size]
    with ThreadPoolExecutor(THREADS) as pool:
        list(pool.map(lambda item: cloud.put(item[1], item[0].read_bytes()), todo))
    log.info("сырьё: отправлено %d файлов, уже было %d", len(todo), len(files) - len(todo))

    since = datetime.fromtimestamp(start, MOSCOW).isoformat()
    rows = 0
    queries = {
        "listings": "SELECT * FROM listings WHERE updated >= ? ORDER BY updated, id",
        "price_history": "SELECT h.* FROM price_history h JOIN listings l ON l.id = h.listing_id "
                         "WHERE l.updated >= ?",
    }
    with closing(storage.connect()) as db:
        for name, query in queries.items():
            size = CHUNK_ROWS if name == "listings" else CHUNK_ROWS * 20
            for i, part in enumerate(pd.read_sql_query(query, db, params=(since,), chunksize=size)):
                if part.empty:
                    continue
                cloud.put_parquet(f"{name}/{start}-{end}-{i:04d}.parquet", part)
                rows += len(part) if name == "listings" else 0
                log.info("%s: пакет %d, %d строк", name, i + 1, len(part))
    if end != start:
        state = {"cursor": end, "rows": rows, "saved_at": datetime.now(timezone.utc).isoformat()}
        cloud.put(f"state/{region_id}/{end}.json", json.dumps(state).encode())
    return {"raw_files": len(todo), "listings": rows, "cursor": end}


def cloud_sync(client, cloud, region_id, backfill_days, max_pages=None, **kw):
    """Загрузка без локального хранилища: временная папка живёт только до конца запуска."""
    with tempfile.TemporaryDirectory() as folder:
        storage = Storage(Path(folder))
        cursor = cloud.cursor(region_id)
        if cursor is not None:
            storage.set_state(f"cursor:{region_id}", cursor)
        result = sync(client, storage, region_id, backfill_days, max_pages, **kw)
        return {**result, **(push(storage, cloud, region_id) if result["rows"] else {})}


def load(cloud, date_from=None):
    """Последняя версия каждого объявления."""
    df = cloud.read_parquets("listings/", RAW_COLUMNS)
    df = df.sort_values(["updated", "id"], kind="stable").drop_duplicates("id", keep="last")
    return df[df["updated"] >= (date_from or "")].reset_index(drop=True)


def cloud_export(cloud, date_from=None, now=None):
    """Датасет для estate: новый файл на каждый запуск, старые остаются для воспроизводимости."""
    df, report = build_frame(load(cloud, date_from))
    if df.empty:
        raise CloudError("в облаке нет подходящих объявлений — экспорт не создан")
    stamp = f"{now or datetime.now(timezone.utc):%Y%m%dT%H%M%SZ}"
    key = f"exports/listings-{stamp}.csv.gz"
    cloud.put(key, gzip.compress(df.to_csv(index=False).encode(), mtime=0))
    report["file"] = key
    cloud.put(f"exports/quality-{stamp}.json", json.dumps(report, ensure_ascii=False, indent=2).encode())
    return report


def verify(storage, cloud):
    """Всё ли локальное есть в облаке. Без этого локальные файлы удалять нельзя."""
    remote = cloud.list("raw/")
    files = list(storage.raw_dir.glob("*/*.jsonl.gz"))
    bad = [p.name for p in files if remote.get(f"raw/{p.parent.name}/{p.name}") != p.stat().st_size]
    with closing(storage.connect()) as db:
        local = pd.read_sql_query("SELECT id, updated, price FROM listings", db)
        local_history = pd.read_sql_query("SELECT * FROM price_history", db)
    there = cloud.read_parquets("listings/", ["id", "updated", "price"]).drop_duplicates()
    history = cloud.read_parquets("price_history/", list(local_history.columns)).drop_duplicates()
    lost = len(local) - len(local.merge(there, on=["id", "updated", "price"]))
    lost_history = len(local_history) - len(local_history.merge(history, on=list(local_history.columns)))
    return {"raw_files": len(files), "raw_missing": len(bad), "listings": len(local),
            "listings_missing": lost, "price_history": len(local_history),
            "price_history_missing": lost_history, "ok": not (bad or lost or lost_history)}
