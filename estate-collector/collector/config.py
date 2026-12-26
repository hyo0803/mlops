"""Настройки сервиса: переменные окружения или .env рядом с проектом."""
import os
from dataclasses import dataclass, field
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def load_env(path=ROOT / ".env"):
    if not path.exists():
        return
    for line in path.read_text(encoding="utf-8").splitlines():
        key, sep, value = line.partition("=")
        if sep and not key.lstrip().startswith("#"):
            os.environ.setdefault(key.strip(), value.strip().strip("'\""))


@dataclass(frozen=True)
class Config:
    inpars_token: str
    api_token: str
    data_dir: Path
    region_id: str
    backfill_days: int
    sync_interval_hours: float
    s3_endpoint: str = ""
    s3_region: str = ""
    s3_bucket: str = ""
    s3_access_key: str = ""
    s3_secret_key: str = field(default="", repr=False)


def get_config():
    load_env()
    env = os.environ.get
    return Config(
        inpars_token=env("INPARS_TOKEN", ""),
        api_token=env("COLLECTOR_TOKEN", ""),
        data_dir=Path(env("DATA_DIR") or ROOT / "data"),
        region_id=env("REGION_ID") or "77",
        backfill_days=int(env("BACKFILL_DAYS") or 364),
        sync_interval_hours=float(env("SYNC_INTERVAL_HOURS") or 0),
        s3_endpoint=env("S3_ENDPOINT") or "https://s3.buckets.ru",
        s3_region=env("S3_REGION") or "ru-1",
        s3_bucket=env("S3_BUCKET", ""),
        s3_access_key=env("S3_ACCESS_KEY", ""),
        s3_secret_key=env("S3_SECRET_KEY", ""),
    )
