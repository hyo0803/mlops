# estate-collector

Собирает объявления о продаже квартир через API inpars.ru (Циан, Авито, Домклик, Яндекс и др.)
и отдаёт их в формате ML-сервиса estate. С estate связан только форматом CSV.

## Запуск

```bash
python3 -m venv .venv && .venv/bin/pip install -r requirements-dev.txt
cp .env.example .env                       # вписать INPARS_TOKEN и COLLECTOR_TOKEN
.venv/bin/python -m collector check        # токен и подписка
.venv/bin/python -m collector sync --max-pages 3   # проба
.venv/bin/python -m collector sync         # всё; можно прервать и запустить снова
.venv/bin/python -m collector export       # CSV + отчёт о качестве
```

Сервис: `docker compose up -d --build` или `python -m collector serve` → http://127.0.0.1:8100

| Запрос | Что делает |
|---|---|
| `GET /health` | проверка живости, без токена |
| `GET /v1/status` | объём данных и последняя загрузка |
| `POST /v1/sync` | запустить загрузку |
| `GET /v1/quality?date_from=` | отчёт о качестве |
| `GET /v1/listings.csv?date_from=` | данные в формате estate |

Все запросы, кроме `/health`, требуют `Authorization: Bearer <COLLECTOR_TOKEN>`.

## Облако (S3)

Подходит любое S3-совместимое хранилище. В `.env` задайте `S3_BUCKET`, `S3_ACCESS_KEY`, `S3_SECRET_KEY`
(адрес по умолчанию — bucket.ru). Контейнер должен быть приватным.

```bash
.venv/bin/python -m collector cloud-check    # запись, чтение, закрыт ли контейнер
.venv/bin/python -m collector cloud-push     # отправить локальные данные
.venv/bin/python -m collector cloud-verify   # сверить; без "ok": true локальные файлы не удалять
.venv/bin/python -m collector cloud-export   # датасет для estate в exports/
.venv/bin/python -m collector cloud-sync     # новое из inpars сразу в S3, без локального хранилища
```

Объекты только добавляются: `raw/`, `listings/`, `price_history/`, `exports/`, `state/`.
Объявление может встретиться в нескольких пакетах `listings/`, актуальна строка с последним `updated`.

## Как устроено

`API → data/raw/*.jsonl.gz → data/listings.db → CSV`

- Загрузка идёт по возрастанию `updated`, место остановки сохраняется вместе со страницей.
- Лимит API — 10 запросов в минуту по 1000 объявлений.
- Имена и фото не запрашиваются, телефоны из истории и текста удаляются до записи на диск.
- `price_history` хранит все известные цены объявления.
- При экспорте исключаются апартаменты, аукционы, объявления без точных координат, выбросы
  и повторы одной квартиры на разных площадках. Сколько исключено, видно в отчёте.
- `date` в CSV — дата последнего обновления объявления, `price` — цена предложения, не сделки.

Тесты: `.venv/bin/pytest`
