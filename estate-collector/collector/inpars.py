"""Клиент inpars.ru API v2: лимит запросов, повторы, обход объявлений по дате изменения."""
import logging
import time
from datetime import datetime

import httpx

log = logging.getLogger("collector.inpars")

URL = "https://inpars.ru/api/v2"
PAGE_SIZE = 1000
MIN_INTERVAL_SEC = 6.2  # лимит API — 10 запросов в минуту
MAX_ATTEMPTS = 6

# name, phones и images не запрашиваем: модели они не нужны, а контакты — персональные данные
FIELDS = ("id,regionId,cityId,districtId,metroId,categoryId,title,address,floor,floors,sq,sqLiving,"
          "sqKitchen,cost,text,lat,lng,url,agent,source,sourceId,created,updated")
EXPAND = ("city,district,metro,category,material,isNew,rooms,history,parseId,isApartments,house,"
          "sourceCreated,sourceUpdated,isAuction,repairType,cadastralNumber")
QUERY = {
    "typeAd": 2,                    # продам
    "sectionId": 1,                 # жилая недвижимость
    "categoryId": "1,2,3,4,48",     # квартиры и студии, без комнат (5)
    "sellerType": "1,2,3",          # по умолчанию API отдаёт только собственников
    "sortBy": "updated_asc",
    "fields": FIELDS,
    "expand": EXPAND,
}


class InparsError(RuntimeError):
    pass


def to_unix(text):
    return int(datetime.fromisoformat(text).timestamp())


class InparsClient:
    def __init__(self, token, transport=None, sleep=time.sleep, clock=time.monotonic):
        if not token:
            raise InparsError("не задан INPARS_TOKEN — впишите токен в .env")
        # Токен идёт в заголовке, а не в URL: так он не попадёт в логи
        self.http = httpx.Client(base_url=URL, auth=(token, ""), timeout=90, transport=transport,
                                 headers={"Accept": "application/json"})
        self.sleep, self.clock = sleep, clock
        self.last_request = None

    def get(self, path, params=None):
        for attempt in range(1, MAX_ATTEMPTS + 1):
            if self.last_request is not None:
                self.sleep(max(0.0, MIN_INTERVAL_SEC - (self.clock() - self.last_request)))
            self.last_request = self.clock()
            wait = min(5 * 2 ** (attempt - 1), 120)
            try:
                resp = self.http.get(path, params=params)
            except httpx.TransportError as exc:
                problem = type(exc).__name__
            else:
                if resp.status_code == 200:
                    try:
                        body = resp.json()
                    except ValueError:
                        body = None
                    if isinstance(body, dict) and "data" in body:
                        return body
                    problem = "ответ не похож на JSON API"
                elif resp.status_code == 429:
                    problem = "429"
                    reset = resp.headers.get("X-Rate-Limit-Reset", "")
                    wait = max(wait, int(reset) if reset.isdigit() else 0)
                elif resp.status_code >= 500:
                    problem = str(resp.status_code)
                else:
                    raise InparsError(f"inpars ответил {resp.status_code} на {path}: {resp.text[:200]}")
            if attempt < MAX_ATTEMPTS:
                log.warning("inpars: %s, попытка %d, жду %d с", problem, attempt, wait)
                self.sleep(wait)
        raise InparsError(f"inpars не ответил за {MAX_ATTEMPTS} попыток ({problem})")

    def subscriptions(self):
        return self.get("/user/subscribe")["data"]

    def pages(self, region_id, start, end, limit=PAGE_SIZE):
        """Страницы объявлений по возрастанию updated: (start, следующий start, строки, осталось всего).

        Следующая страница начинается с updated последней строки, поэтому строки
        на границе приходят дважды — хранилище их перезаписывает.
        """
        while start <= end:
            body = self.get("/estate", {**QUERY, "regionId": region_id, "timeStart": start,
                                        "timeEnd": end, "limit": limit})
            rows, total = body["data"], body["meta"]["totalCount"]
            if not rows:
                return
            # Объявление может обновиться прямо во время запроса и прийти с временем позже end.
            # Курсор по нему перескочил бы через всё, что ещё не загружено.
            last = max((t for t in (to_unix(r["updated"]) for r in rows) if t <= end), default=start)
            # Меньше лимита ещё не значит «конец»: сервер мог урезать limit (тестовый режим — 50)
            done = total <= len(rows)
            if not done and last <= start:
                log.warning("больше %d объявлений с одним временем %s, часть пропущена", len(rows), last)
                last = start + 1
            yield start, last, rows, total
            if done:
                return
            start = last
