"""Журнал запросов к модели: PostgreSQL в Docker Compose, SQLite локально и в тестах."""
import json
from datetime import UTC, datetime

from sqlalchemy import (
    Column, DateTime, Float, Integer, MetaData, String, Table, Text, create_engine, insert, select,
)

metadata = MetaData()

logs = Table(
    "prediction_logs", metadata,
    Column("id", Integer, primary_key=True, autoincrement=True),
    Column("request_id", String(36), nullable=False),
    Column("ts", DateTime(timezone=True), nullable=False),
    Column("endpoint", String(40), nullable=False),
    Column("model_version", String(80), nullable=False),
    Column("status_code", Integer, nullable=False),
    Column("latency_ms", Float),
    Column("features", Text),
    Column("price", Float),
    Column("error", Text),
)


class Storage:
    def __init__(self, url):
        self.engine = create_engine(url, pool_pre_ping=True)
        metadata.create_all(self.engine)

    def save(self, request_id, endpoint, model_version, status_code,
             latency_ms=None, features=None, price=None, error=None):
        with self.engine.begin() as conn:
            conn.execute(insert(logs).values(
                request_id=request_id, ts=datetime.now(UTC), endpoint=endpoint,
                model_version=model_version, status_code=status_code, latency_ms=latency_ms,
                features=json.dumps(features, ensure_ascii=False) if features is not None else None,
                price=price, error=error,
            ))

    def recent(self, limit=1000):
        query = select(logs).order_by(logs.c.id.desc()).limit(limit)
        with self.engine.connect() as conn:
            rows = [dict(r._mapping) for r in conn.execute(query)]
        for r in rows:
            r["features"] = json.loads(r["features"]) if r["features"] else None
        return rows
