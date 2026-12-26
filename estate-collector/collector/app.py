"""HTTP API сборщика. Его потребитель — ML-сервис estate."""
import logging
import secrets
import threading
from contextlib import asynccontextmanager

from fastapi import Depends, FastAPI, Header, HTTPException, Response

from collector.config import get_config
from collector.export import build
from collector.inpars import InparsClient, InparsError
from collector.storage import Storage
from collector.sync import SyncBusy, sync

log = logging.getLogger("collector.app")


def create_app(config=None, client_factory=InparsClient):
    config = config or get_config()
    if not config.api_token:
        raise RuntimeError("не задан COLLECTOR_TOKEN — впишите его в .env")
    storage = Storage(config.data_dir)
    stop = threading.Event()
    last = {"status": "never"}

    def run_sync():
        last.update(status="running", error=None)
        try:
            result = sync(client_factory(config.inpars_token), storage, config.region_id,
                          config.backfill_days)
            last.update(status="ok", **result)
        except SyncBusy:
            last.update(status="busy")
        except Exception as exc:  # noqa: BLE001 — ошибка загрузки не должна ронять API
            log.exception("загрузка не удалась")
            last.update(status="error", error=str(exc) if isinstance(exc, InparsError) else type(exc).__name__)

    def schedule():
        while not stop.is_set():
            run_sync()
            stop.wait(config.sync_interval_hours * 3600)

    @asynccontextmanager
    async def lifespan(_):
        if config.sync_interval_hours > 0:
            threading.Thread(target=schedule, daemon=True).start()
        yield
        stop.set()

    def auth(authorization: str = Header("")):
        if not secrets.compare_digest(authorization.encode(), f"Bearer {config.api_token}".encode()):
            raise HTTPException(401, "неверный токен")

    app = FastAPI(title="estate-collector", lifespan=lifespan)

    @app.get("/health")
    def health():
        return {"status": "ok"}

    @app.get("/v1/status", dependencies=[Depends(auth)])
    def status():
        return {"last_sync": last, **storage.stats()}

    @app.post("/v1/sync", status_code=202, dependencies=[Depends(auth)])
    def start_sync():
        if last["status"] == "running":
            raise HTTPException(409, "загрузка уже идёт")
        threading.Thread(target=run_sync, daemon=True).start()
        return {"status": "started"}

    @app.get("/v1/quality", dependencies=[Depends(auth)])
    def quality(date_from: str | None = None):
        return build(storage, date_from)[1]

    @app.get("/v1/listings.csv", dependencies=[Depends(auth)])
    def listings(date_from: str | None = None):
        return Response(build(storage, date_from)[0].to_csv(index=False), media_type="text/csv")

    return app
