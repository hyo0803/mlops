"""Инкрементальная загрузка: продолжает с updated последнего сохранённого объявления."""
import fcntl
import logging
import time

from collector.inpars import PAGE_SIZE

log = logging.getLogger("collector.sync")


class SyncBusy(RuntimeError):
    pass


def sync(client, storage, region_id, backfill_days, max_pages=None, now=None, limit=PAGE_SIZE):
    """Загружает всё новое. max_pages ограничивает пробный запуск. Возвращает итог."""
    lock = open(storage.raw_dir.parent / "sync.lock", "w")
    try:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        lock.close()
        raise SyncBusy("загрузка уже идёт") from None
    try:
        end = int(now or time.time())
        key = f"cursor:{region_id}"
        saved = storage.get_state(key)
        start = int(saved) if saved else end - backfill_days * 86400
        pages = rows_total = 0
        complete = True
        for page_start, cursor, rows, left in client.pages(region_id, start, end, limit):
            storage.save_page(rows, page_start, key, cursor)
            pages += 1
            rows_total += len(rows)
            log.info("страница %d: %d объявлений до %s, осталось %d", pages, len(rows),
                     rows[-1]["updated"], max(left - len(rows), 0))
            complete = left <= len(rows)
            if max_pages and pages >= max_pages:
                break
        return {"pages": pages, "rows": rows_total, "complete": complete}
    finally:
        lock.close()
